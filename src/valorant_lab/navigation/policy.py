"""Goal-conditioned spatial ConvLSTM BC candidate; no privileged state input."""
from dataclasses import dataclass
import hashlib
import copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from ..sequence.keras_compat import SpatialEncoder,ConvLSTMCell
from ..sequence.policy import resize_rgb
from ..sequence.contract import ACTION_SIZES,NOOP

NAV_SIZES=(3,3,3,9)
B003_SHA='66a00c9d5461a9c2ec5af9ddce7f3c714e40c1e46bc00c76f45616768819908a'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


@dataclass
class NavigationOutput:
    logits:list
    actions:torch.Tensor
    state:tuple
    parking_logits:torch.Tensor|None=None
    loss_scope:str='standard'


class NavigationPolicy(nn.Module):
    schema='navigation-convlstm-v1'
    def __init__(self,architecture,*,input_channels='BGR',seed=626101):
        super().__init__();self.architecture=architecture;self.input_channels=input_channels;self.seed=seed
        self.conditioning=architecture.get('navigation_conditioning','raw-v1')
        if self.conditioning not in ('raw-v1','normalized-v2','direct-goal-v1'):raise ValueError('Unknown navigation conditioning')
        self.schema={'raw-v1':'navigation-convlstm-v1','normalized-v2':'navigation-convlstm-v2',
                     'direct-goal-v1':'navigation-direct-goal-v1'}[self.conditioning]
        residual=architecture.get('navigation_geometry_residual')
        if residual not in (None,'v1') or (residual and self.conditioning!='direct-goal-v1'):
            raise ValueError('Unsupported geometry residual protocol')
        if residual:self.schema='navigation-direct-goal-v2'
        representation=architecture.get('navigation_goal_representation')
        if representation not in (None,'raw-reinitialized-v1','relative-multiscale-v1'):
            raise ValueError('Unknown goal representation')
        if representation and (self.conditioning!='direct-goal-v1' or residual):
            raise ValueError('Goal representation requires unmodified direct policy')
        if representation=='relative-multiscale-v1':self.schema='navigation-direct-goal-v3'
        self.goal_representation=representation
        spatial=architecture.get('navigation_spatial_goal')
        if spatial not in (None,'public-goal-minimap-gaussian-v1'):
            raise ValueError('Unknown spatial goal protocol')
        if spatial and (self.conditioning!='direct-goal-v1' or residual or representation):
            raise ValueError('Spatial goal requires original direct policy')
        if spatial:self.schema='navigation-direct-goal-v4'
        current=architecture.get('navigation_current_frame')
        if current not in (None,'pooled-residual-v1'):
            raise ValueError('Unknown current-frame readout protocol')
        if current and (self.conditioning!='direct-goal-v1' or residual or representation or spatial):
            raise ValueError('Current-frame readout requires original direct policy')
        if current:self.schema='navigation-direct-goal-v5'
        parking=architecture.get('navigation_parking')
        from .parking import PARKING_VERSION,LearnedParking
        if parking not in (None,PARKING_VERSION):raise ValueError('Unknown parking output protocol')
        if parking and (self.conditioning!='direct-goal-v1' or residual or representation or spatial or current):
            raise ValueError('Parking output requires the original direct policy')
        if parking:self.schema='navigation-direct-goal-v6'
        travel=architecture.get('navigation_travel_conditioning')
        if travel not in (None,'frozen-memory-v1','forward-head-only-v1','output-heads-only-v1') or (travel and not parking):
            raise ValueError('Travel adaptation requires an explicit parking parent')
        if travel:self.schema={'frozen-memory-v1':'navigation-direct-goal-v7',
                              'forward-head-only-v1':'navigation-direct-goal-v8',
                              'output-heads-only-v1':'navigation-direct-goal-v9'}[travel]
        backward_initialization=architecture.get('navigation_backward_initialization')
        if backward_initialization is not None:
            from .travel import BACKWARD_INITIALIZATION,OUTPUT_VERSION
            if backward_initialization!=BACKWARD_INITIALIZATION or travel!=OUTPUT_VERSION:
                raise ValueError('Backward initialization requires its explicit output-only protocol')
            self.schema='navigation-direct-goal-v10'
        constraint=architecture.get('navigation_backward_constraint')
        if constraint is not None:
            from .backward_constraint import VERSION as ROW_VERSION
            if constraint!=ROW_VERSION or self.schema!='navigation-direct-goal-v10':
                raise ValueError('Isolated backward constraint requires explicit unseen-class protocol')
            self.schema='navigation-direct-goal-v11'
        backward_residual=architecture.get('navigation_backward_residual')
        if backward_residual is not None:
            from .backward_residual import VERSION as RESIDUAL_VERSION
            if backward_residual!=RESIDUAL_VERSION or self.schema!='navigation-direct-goal-v10':
                raise ValueError('Backward residual requires its explicit unconstrained output protocol')
            self.schema='navigation-direct-goal-v12'
        head_continuation=architecture.get('navigation_head_continuation')
        if head_continuation is not None:
            from .retained_heads import VERSION as HEAD_VERSION
            if head_continuation!=HEAD_VERSION or self.schema!='navigation-direct-goal-v12':
                raise ValueError('Retained head continuation requires explicit backward residual parent')
            self.schema='navigation-direct-goal-v13'
        condition_adaptation=architecture.get('navigation_condition_adaptation')
        if condition_adaptation is not None:
            from .condition_adaptation import VERSION as CONDITION_VERSION
            if condition_adaptation!=CONDITION_VERSION or self.schema!='navigation-direct-goal-v13':
                raise ValueError('Condition adaptation requires explicit retained head protocol')
            self.schema='navigation-direct-goal-v14'
        recalibration=architecture.get('navigation_backward_recalibration')
        if recalibration is not None:
            from .backward_recalibration import VERSION as RECALIBRATION_VERSION
            if recalibration!=RECALIBRATION_VERSION or self.schema!='navigation-direct-goal-v14':
                raise ValueError('Backward recalibration requires explicit condition adaptation parent')
            self.schema='navigation-direct-goal-v15'
        state_action_residual=architecture.get('navigation_state_action_residual')
        if state_action_residual is not None:
            from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
            if state_action_residual!=STATE_RESIDUAL_VERSION or self.schema!='navigation-direct-goal-v12':
                raise ValueError('State residual requires its frozen v12 parent protocol')
            self.schema='navigation-direct-goal-v16'
        forward_goal_residual=architecture.get('navigation_forward_goal_residual')
        if forward_goal_residual is not None:
            from .forward_goal_residual import SUPPORTED_VERSIONS as GOAL_FWD_VERSIONS
            if forward_goal_residual not in GOAL_FWD_VERSIONS or self.schema!='navigation-direct-goal-v16':
                raise ValueError('Forward-goal residual requires its frozen v16 parent protocol')
            self.schema='navigation-direct-goal-v17'
        steering_recal=architecture.get('navigation_steering_recalibration')
        if steering_recal is not None:
            from .steering_recalibration import SUPPORTED_VERSIONS as STEER_RECAL_VERSIONS
            if steering_recal not in STEER_RECAL_VERSIONS or self.schema!='navigation-direct-goal-v17':
                raise ValueError('Steering recalibration requires its frozen v17 parent protocol')
            self.schema='navigation-direct-goal-v18'
        non_cruise_steering=architecture.get('navigation_non_cruise_steering')
        self.non_cruise_steering=False
        if non_cruise_steering is not None:
            from .non_cruise_steering import VERSION as NON_CRUISE_VERSION
            if non_cruise_steering!=NON_CRUISE_VERSION or self.schema!='navigation-direct-goal-v17':
                raise ValueError('Non-cruise steering requires its frozen v17 parent protocol')
            self.schema='navigation-direct-goal-v19'
            self.non_cruise_steering=True
        goal_fwd_yaw=architecture.get('navigation_goal_forward_yaw_residual')
        if goal_fwd_yaw is not None:
            from .goal_forward_yaw_residual import SUPPORTED_VERSIONS as V20_VERSIONS
            if goal_fwd_yaw not in V20_VERSIONS or self.schema!='navigation-direct-goal-v16':
                raise ValueError('Goal forward-yaw residual requires its frozen v16 parent protocol')
            self.schema='navigation-direct-goal-v20'
        self.goal_size=16 if self.conditioning=='direct-goal-v1' else 12
        if input_channels not in ('BGR','RGB'):raise ValueError('Unknown channel order')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.vision=SpatialEncoder(architecture['vision'],None)
            self.memory=ConvLSTMCell()
            self.memory_readout=nn.Sequential(nn.AdaptiveAvgPool2d((2,4)),nn.Flatten(),nn.Linear(2048,512),nn.SiLU())
            self.minimap=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.SiLU(),nn.Conv2d(16,32,3,2,1),nn.SiLU(),
                nn.Conv2d(32,64,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(576,128),nn.SiLU())
            if self.conditioning in ('normalized-v2','direct-goal-v1'):
                # Explicit geometry has only 12 scalars versus 640 visual features.
                # Give it an encoded branch with controlled scale; do not inject
                # the rule's answer or privileged location into the logits.
                self.memory_norm=nn.LayerNorm(512)
                self.minimap_norm=nn.LayerNorm(128)
                self.goal_embedding=nn.Sequential(nn.Linear(self.goal_size,128),nn.SiLU(),nn.LayerNorm(128))
            else:
                self.memory_norm=nn.Identity();self.minimap_norm=nn.Identity();self.goal_embedding=nn.Identity()
            goal_width=128 if self.conditioning in ('normalized-v2','direct-goal-v1') else 12
            self.fusion=nn.Sequential(nn.Linear(512+128+goal_width+sum(ACTION_SIZES)+1,256),nn.SiLU())
            self.condition=nn.ModuleList(nn.Embedding(n,8) for n in NAV_SIZES)
            self.heads=nn.ModuleList(nn.Linear(256+8*i,n) for i,n in enumerate(NAV_SIZES))
            self.backward_residual=None
            if backward_residual:
                from .backward_residual import BackwardResidual
                self.backward_residual=BackwardResidual()
            self.state_action_residual=None
            if state_action_residual:
                from .state_action_residual import StateActionResidual
                self.state_action_residual=StateActionResidual()
            self.forward_goal_residual=None
            self.yaw_goal_residual=None
            self.sar_head3_corridor_envelope=False
            self.stat_turn_aligned_head0_gate=False
            self.corridor_yaw_gate=None
            if forward_goal_residual:
                from .forward_goal_residual import ForwardGoalResidual, LOCALIZED_VERSION as GOAL_FWD_LOCALIZED
                self.forward_goal_residual=ForwardGoalResidual(localized=(forward_goal_residual==GOAL_FWD_LOCALIZED))
            if goal_fwd_yaw:
                from .goal_forward_yaw_residual import BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION as V20_V15, BOUNDED_CRUISE_GATE_FLOOR, BOUNDED_CRUISE_GATE_INIT_BIAS, CONVEX_GATE_HEAD3_VERSION as V20_V6, CorridorResidualGate, DEADLOCK_NOOP_MODULATED_CLEAN_VERSION as V20_V10, DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION as V20_V9, HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION as V20_V11, INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION as V20_V12, INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION as V20_V14, NONCRUISE_BOUNDED_GATE_VERSION as V20_V7, P54_NOOP_MODULATED_GATE_VERSION as V20_V8, R54_CALIBRATED_HEAD3_VERSION as V20_V5, SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION as V20_V13, STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION as V20_V16, STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION as V20_V17, SmoothYawGoalResidual, V1_VERSION as V20_V1, build_v20_forward_module, yaw_cap_for_version
                self.forward_goal_residual=build_v20_forward_module(goal_fwd_yaw)
                if goal_fwd_yaw==V20_V5:
                    self.sar_head3_corridor_envelope=True
                elif goal_fwd_yaw==V20_V6:
                    self.corridor_yaw_gate=CorridorResidualGate()
                elif goal_fwd_yaw==V20_V7:
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,noncruise_full_release=True)
                elif goal_fwd_yaw==V20_V8:
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,r54_noop_modulated=True)
                elif goal_fwd_yaw==V20_V9:
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,deadlock_only_stat_release=True)
                elif goal_fwd_yaw==V20_V10:
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,deadlock_r54_noop_modulated=True)
                elif goal_fwd_yaw==V20_V11:
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,hemisphere_stat_release=True)
                elif goal_fwd_yaw in (V20_V12, V20_V13):
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,cruise_only_dual_deadlock_hemisphere=True)
                elif goal_fwd_yaw==V20_V14:
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,inv_noop_cruise_antiphase_hemisphere=True)
                elif goal_fwd_yaw in (V20_V15, V20_V16):
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,bounded_cruise_antiphase_hemisphere=True)
                    self.stat_turn_aligned_head0_gate=(goal_fwd_yaw==V20_V16)
                elif goal_fwd_yaw==V20_V17:
                    self.corridor_yaw_gate=CorridorResidualGate(init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,cruise_floor=BOUNDED_CRUISE_GATE_FLOOR,straight_cruise_antiphase_hemisphere=True)
                    self.stat_turn_aligned_head0_gate=True
                else:
                    self.yaw_goal_residual=SmoothYawGoalResidual(corridor_safe=(goal_fwd_yaw!=V20_V1),yaw_cap=yaw_cap_for_version(goal_fwd_yaw))
            self.geometry_residual=None
            if residual:
                # Learned connection, not an angle-to-command rule. Zero output
                # preserves the parent's predictions before any adaptation.
                self.geometry_residual=nn.Sequential(nn.Linear(self.goal_size,64),nn.SiLU(),nn.Linear(64,sum(NAV_SIZES)))
                nn.init.zeros_(self.geometry_residual[-1].weight);nn.init.zeros_(self.geometry_residual[-1].bias)
            # Keep the original RGB convolution arithmetic unchanged. A zero
            # parallel goal convolution adds exactly zero at initialization.
            self.spatial_goal=nn.Conv2d(1,16,5,2,2,bias=False) if spatial else None
            if self.spatial_goal is not None:nn.init.zeros_(self.spatial_goal.weight)
            self.current_frame=None
            if current:
                # Same current RGB feature used by memory; no second render,
                # future frame, hidden state label or new visual backbone.
                channels=self.memory.input_conv.in_channels
                self.current_frame=nn.Sequential(nn.AdaptiveAvgPool2d((2,4)),nn.Flatten(),
                    nn.Linear(channels*8,128),nn.SiLU(),nn.Linear(128,512))
                nn.init.zeros_(self.current_frame[-1].weight)
                nn.init.zeros_(self.current_frame[-1].bias)
            self.parking=LearnedParking() if parking else None
        self.vision.requires_grad_(False);self.vision.eval()
        if self.parking is not None:
            self.requires_grad_(False);self.parking.requires_grad_(True)
        if travel:
            from .travel import configure_trainable
            configure_trainable(self)

    def train(self,mode=True):
        super().train(mode);self.vision.eval();return self

    def encode(self,rgb):
        image=resize_rgb(rgb)
        if self.input_channels=='BGR':image=image[:,[2,1,0]]
        with torch.no_grad():return self.vision(image)

    def forward(self,rgb,minimap,goals,previous,dt,*,state=None,valid=None,reset=None,labels=None,encoded=False,travel_training=False):
        if travel_training and (self.schema not in ('navigation-direct-goal-v7','navigation-direct-goal-v8','navigation-direct-goal-v9','navigation-direct-goal-v10','navigation-direct-goal-v11','navigation-direct-goal-v12','navigation-direct-goal-v13','navigation-direct-goal-v14','navigation-direct-goal-v15','navigation-direct-goal-v16','navigation-direct-goal-v17','navigation-direct-goal-v18','navigation-direct-goal-v19','navigation-direct-goal-v20') or labels is None or not self.training):
            raise ValueError('Explicit versioned travel training mode and expert labels required')
        if self.parking is not None and labels is not None and not travel_training:
            raise ValueError('Parking uses its dedicated expert objective, not teacher-forced navigation BC')
        b,t=rgb.shape[:2]
        if (t<1 or minimap.shape!=(b,t,3,224,224) or goals.shape!=(b,t,self.goal_size)
                or previous.shape!=(b,t,8) or dt.shape!=(b,t,1)):
            raise ValueError('Navigation sequence shape mismatch')
        valid=torch.ones((b,t),dtype=torch.bool,device=rgb.device) if valid is None else valid.bool()
        reset=torch.zeros_like(valid) if reset is None else reset.bool()
        if valid.shape!=(b,t) or reset.shape!=(b,t):raise ValueError('Mask mismatch')
        # Frames and labels align at observation-before-action boundaries exactly
        # as recorded: current frame -> next actually executed action.
        logits=[[] for _ in NAV_SIZES];actions=[]
        for i in range(t):
            x=rgb[:,i] if encoded else self.encode(rgb[:,i])
            if state is not None:
                keep=(~(reset[:,i]&valid[:,i]))[:,None,None,None]
                state=tuple(s*keep for s in state)
            proposed=self.memory(x,state)
            prior=tuple(torch.zeros_like(s) for s in proposed) if state is None else state
            state=tuple(torch.where(valid[:,i,None,None,None],n,o) for n,o in zip(proposed,prior))
            prev=torch.cat([F.one_hot(previous[:,i,j],n) for j,n in enumerate(ACTION_SIZES)],-1).float()
            visual=self.memory_readout(state[0])
            if self.current_frame is not None:visual=visual+self.current_frame(x)
            z=self.fusion(torch.cat((self.memory_norm(visual),
                self.minimap_norm(self.encode_minimap(minimap[:,i],goals[:,i])),
                self.goal_embedding(self.encode_goal(goals[:,i])),prev,dt[:,i]),-1))
            conditions=[];chosen=[]
            geometry=(self.geometry_residual(goals[:,i]).split(NAV_SIZES,-1)
                      if self.geometry_residual is not None else None)
            for j,head in enumerate(self.heads):
                head_features=torch.cat([z,*conditions],-1)
                value=head(head_features)
                base_r54_0=value if j==0 else None
                if self.backward_residual is not None and j in (2,3):
                    value=value+self.backward_residual(j,head_features,chosen[0])
                if self.state_action_residual is not None:
                    res_delta=self.state_action_residual(j,head_features,forward_choice=chosen[0] if chosen else None)
                    if self.non_cruise_steering and j in (1,2,3):
                        res_delta=torch.where((chosen[0]!=1)[...,None],res_delta,torch.zeros_like(res_delta))
                    if self.sar_head3_corridor_envelope and j==3:
                        from .goal_forward_yaw_residual import public_corridor_yaw_envelope
                        res_delta=res_delta*public_corridor_yaw_envelope(goals[:,i])
                    if self.corridor_yaw_gate is not None and j==3:
                        from .goal_forward_yaw_residual import public_corridor_yaw_envelope
                        res_delta=res_delta*(self.corridor_yaw_gate(head_features,previous[:,i],goals[:,i],forward_choice=chosen[0],base3_logits=value,delta93_logits=res_delta)*public_corridor_yaw_envelope(goals[:,i]))
                    value=value+res_delta
                if j==0 and self.forward_goal_residual is not None:
                    value=value+self.forward_goal_residual(z,goals[:,i])
                    if self.stat_turn_aligned_head0_gate:
                        from .goal_forward_yaw_residual import compute_unaligned_same_side_stat_turn_head0_mask
                        gh0=compute_unaligned_same_side_stat_turn_head0_mask(self,z,previous[:,i],goals[:,i],base_r54_0)
                        value=torch.where(gh0[...,None],base_r54_0,value)
                if j==3 and self.yaw_goal_residual is not None:
                    value=value+self.yaw_goal_residual(head_features,goals[:,i],previous[:,i,3])
                if geometry is not None:value=value+geometry[j]
                logits[j].append(value)
                a=value.argmax(-1) if labels is None else labels[:,i,j]
                chosen.append(a);conditions.append(self.condition[j](a))
            output=torch.tensor(NOOP,device=rgb.device).expand(b,8).clone()
            output[:,:4]=torch.stack(chosen,-1);actions.append(output)
        actions=torch.stack(actions,1);parking_logits=None
        if self.parking is not None:
            from .parking import PARKING_LOGIT
            parking_logits=self.parking(goals[...,2]*25)
            park=(parking_logits>=PARKING_LOGIT)&valid
            actions=torch.where(park[...,None],torch.tensor(NOOP,device=rgb.device),actions)
        return NavigationOutput([torch.stack(x,1) for x in logits],actions,state,parking_logits,
                                'travel-v1' if travel_training else 'standard')

    def with_travel_conditioning(self,seed,*,scope='frozen-memory-v1'):
        """Adapt navigation heads separately; retain the learned parking boundary."""
        if self.schema!='navigation-direct-goal-v6':
            raise ValueError('Travel adaptation requires a verified v6 parking parent')
        if scope not in ('frozen-memory-v1','forward-head-only-v1'):raise ValueError('Unknown travel scope')
        architecture=copy.deepcopy(self.architecture)
        architecture['navigation_travel_conditioning']=scope
        candidate=NavigationPolicy(architecture,input_channels=self.input_channels,seed=seed)
        candidate.load_state_dict(self.state_dict(),strict=True)
        if any(not torch.equal(v,candidate.state_dict()[k]) for k,v in self.state_dict().items()):
            raise ValueError('Travel migration changed parent weights')
        from .travel import frozen_digest
        return candidate,dict(schema=candidate.schema,parent_parameters_identical=True,
            frozen_sha256=frozen_digest(candidate),
            trainable=[n for n,p in candidate.named_parameters() if p.requires_grad],
            initialized=[],runtime_action_override='unchanged learned v6 parking only')

    def with_parking(self,seed):
        """Freeze all inherited parameters; only the explicit terminal head learns."""
        if (self.schema!='navigation-direct-goal-v1' or self.goal_representation is not None):
            raise ValueError('Only original direct policy may gain learned parking')
        from .parking import PARKING_VERSION
        architecture=copy.deepcopy(self.architecture);architecture['navigation_parking']=PARKING_VERSION
        candidate=NavigationPolicy(architecture,input_channels=self.input_channels,seed=seed)
        receipt=candidate.load_state_dict(self.state_dict(),strict=False)
        if receipt.unexpected_keys or set(receipt.missing_keys)!={'parking.bias','parking.raw_slope'}:
            raise ValueError('Unexpected parking migration mismatch')
        if any(not torch.equal(v,candidate.state_dict()[k]) for k,v in self.state_dict().items()):
            raise ValueError('Parent parameters changed during parking upgrade')
        candidate.requires_grad_(False);candidate.parking.requires_grad_(True)
        return candidate,dict(schema=candidate.schema,new_parameters=2,
            parent_parameters_identical=True,initialized=sorted(receipt.missing_keys),
            output_semantics='learned parking probability >=0.9 releases; other actions unchanged',
            memory_update='unchanged, consumes real executed actions; no parking latch')

    def encode_minimap(self,minimap,goals):
        image=minimap.float()/255
        if self.spatial_goal is None:return self.minimap(image)
        from .spatial_goal import goal_heatmap
        x=self.minimap[0](image)+self.spatial_goal(goal_heatmap(goals))
        for i in range(1,len(self.minimap)):x=self.minimap[i](x)
        return x

    def with_current_frame(self,seed):
        """Explicit opt-in, exact parent output at zero initialization."""
        if (self.conditioning!='direct-goal-v1' or self.geometry_residual is not None
                or self.goal_representation is not None or self.spatial_goal is not None
                or self.current_frame is not None):
            raise ValueError('Only original direct policy may gain a current-frame readout')
        architecture=copy.deepcopy(self.architecture)
        architecture['navigation_current_frame']='pooled-residual-v1'
        candidate=NavigationPolicy(architecture,input_channels=self.input_channels,seed=seed)
        receipt=candidate.load_state_dict(self.state_dict(),strict=False)
        expected={k for k in candidate.state_dict() if k.startswith('current_frame.')}
        if receipt.unexpected_keys or set(receipt.missing_keys)!=expected:
            raise ValueError('Unexpected current-frame migration mismatch')
        if any(not torch.equal(v,candidate.state_dict()[k]) for k,v in self.state_dict().items()):
            raise ValueError('Parent parameters changed during current-frame upgrade')
        return candidate,dict(schema=candidate.schema,initialized=sorted(expected),
            new_parameters=sum(p.numel() for p in candidate.current_frame.parameters()),
            parent_parameters_identical=True,initial_output='exact zero before visual LayerNorm',
            runtime_action_override=False,memory_update='unchanged; current-frame readout is not recurrent')

    def with_spatial_goal(self,seed):
        if (self.conditioning!='direct-goal-v1' or self.geometry_residual is not None
                or self.goal_representation is not None or self.spatial_goal is not None):
            raise ValueError('Only original direct policy may gain a spatial goal branch')
        architecture=copy.deepcopy(self.architecture)
        architecture['navigation_spatial_goal']='public-goal-minimap-gaussian-v1'
        candidate=NavigationPolicy(architecture,input_channels=self.input_channels,seed=seed)
        receipt=candidate.load_state_dict(self.state_dict(),strict=False)
        if receipt.unexpected_keys or set(receipt.missing_keys)!={'spatial_goal.weight'}:
            raise ValueError('Unexpected spatial-goal migration mismatch')
        if any(not torch.equal(v,candidate.state_dict()[k]) for k,v in self.state_dict().items()):
            raise ValueError('Parent parameters changed during spatial-goal upgrade')
        return candidate,dict(schema=candidate.schema,new_parameters=400,initialized=['spatial_goal.weight'],
            initial_output='exact zero parallel convolution',parent_parameters_identical=True,
            conditioning='public user goal projected using pixel localization; separate from sensor RGB')

    def encode_goal(self,goals):
        if self.goal_representation=='relative-multiscale-v1':
            from .goal_encoding import relative_feedback_features
            return relative_feedback_features(goals)
        return goals

    def with_goal_representation(self,representation,seed):
        """Explicit paired branch reset; all other parent tensors are retained.

        The raw control resets the SAME branch with the SAME seed, so a gain
        cannot be credited merely to random reinitialization. Old checkpoints
        retain their original input semantics. No zero-update equivalence claim.
        """
        if (self.conditioning!='direct-goal-v1' or self.geometry_residual is not None
                or self.goal_representation is not None
                or representation not in ('raw-reinitialized-v1','relative-multiscale-v1')):
            raise ValueError('Explicit original direct parent and known representation required')
        architecture=copy.deepcopy(self.architecture)
        architecture['navigation_goal_representation']=representation
        architecture['navigation_goal_reinitialization_seed']=seed
        candidate=NavigationPolicy(architecture,input_channels=self.input_channels,seed=seed)
        loaded={k:v for k,v in self.state_dict().items() if not k.startswith('goal_embedding.')}
        receipt=candidate.load_state_dict(loaded,strict=False)
        expected={k for k in candidate.state_dict() if k.startswith('goal_embedding.')}
        if receipt.unexpected_keys or set(receipt.missing_keys)!=expected:
            raise ValueError('Unexpected goal migration mismatch')
        if any(not torch.equal(v,candidate.state_dict()[k]) for k,v in loaded.items()):
            raise ValueError('Non-goal parent parameters changed')
        return candidate,dict(version=representation,schema=candidate.schema,
            initialized=sorted(expected),retained=list(loaded),
            goal_branch_seed=seed,non_goal_parent_parameters_identical=True,
            runtime_action_override=False)

    @classmethod
    def from_b003(cls,path,*,expected_sha=B003_SHA,seed=626101,conditioning='raw-v1'):
        actual=sha256(path)
        if actual!=expected_sha:raise ValueError('Parent model identity mismatch')
        parent=torch.load(path,map_location='cpu',weights_only=True)
        if parent.get('schema')!='valorant-sequence-checkpoint-v1':raise ValueError('Wrong parent format')
        architecture=copy.deepcopy(parent['architecture']);architecture['navigation_conditioning']=conditioning
        model=cls(architecture,input_channels='BGR' if parent['config']['initialization']=='csgo' else 'RGB',seed=seed)
        loaded=[]
        for prefix,module in [('vision',model.vision),('memory',model.memory)]:
            values={k[len(prefix)+1:]:v for k,v in parent['model'].items() if k.startswith(prefix+'.')}
            module.load_state_dict(values,strict=True);loaded.extend(prefix+'.'+k for k in values)
        receipt={'parent_sha256':actual,'conditioning':conditioning,'loaded':loaded,'frozen':[n for n,p in model.named_parameters() if not p.requires_grad],
                 'trainable':[n for n,p in model.named_parameters() if p.requires_grad],
                 'initialized':[n for n in model.state_dict() if n not in loaded],
                 'excluded_parent_heads':[n for n in parent['model'] if n.startswith('decoder.')],
                 'head_reason':'new spatial pooling and explicit geometric goal fusion change decoder shape; no silent key skipping',
                 'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
        return model,receipt

    def with_geometry_residual(self,seed):
        if self.conditioning!='direct-goal-v1' or self.geometry_residual is not None:
            raise ValueError('Only an original direct policy can be explicitly upgraded')
        architecture=copy.deepcopy(self.architecture);architecture['navigation_geometry_residual']='v1'
        candidate=NavigationPolicy(architecture,input_channels=self.input_channels,seed=seed)
        receipt=candidate.load_state_dict(self.state_dict(),strict=False)
        expected={k for k in candidate.state_dict() if k.startswith('geometry_residual.')}
        if receipt.unexpected_keys or set(receipt.missing_keys)!=expected:raise ValueError('Unexpected partial migration')
        if any(not torch.equal(v,candidate.state_dict()[k]) for k,v in self.state_dict().items()):
            raise ValueError('Parent parameters changed during upgrade')
        return candidate,{'schema':candidate.schema,'new_parameters':sum(p.numel() for p in candidate.geometry_residual.parameters()),
            'initialized':sorted(expected),'parent_parameters_identical':True,'initial_residual':'exact zero'}


def masked_bc_loss(output,actions,expert,valid,family_weights=None,yaw_weights=None):
    if output.parking_logits is not None and output.loss_scope!='travel-v1':
        raise ValueError('Dedicated parking objective required')
    mask=expert.bool()&valid.bool()
    if not mask.any():raise ValueError('No approved expert labels')
    heads=[F.cross_entropy(logit.flatten(0,1),actions[:,:,j].reshape(-1),reduction='none').reshape(mask.shape)
           for j,logit in enumerate(output.logits)]
    weights=mask.float() if family_weights is None else mask.float()*family_weights
    if yaw_weights is not None:
        if yaw_weights.shape!=(9,) or not torch.isfinite(yaw_weights).all() or (yaw_weights<=0).any():
            raise ValueError('Positive finite nine-class yaw weights required')
        # Only yaw changes. Other heads keep the same expert/family objective.
        # Normalize the weighted yaw head separately, not a weighted mean over
        # whole clips. Automatic/handoff/padded frames remain unsupervised.
        yw=weights*yaw_weights[actions[:,:,3]]
        return (sum((h*weights).sum()/weights.sum() for h in heads[:3])+
                (heads[3]*yw).sum()/yw.sum())/4
    loss=torch.stack(heads).mean(0)
    return (loss*weights).sum()/weights.sum()
