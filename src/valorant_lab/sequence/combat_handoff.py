"""Explicit diagnostic hybrid: learned navigation/visibility + feedback combat.

This is not end-to-end learned gameplay. No state truth enters this module.
The recurrent policy observes every frame and its actual executed previous
action, including during feedback control. Loss of visibility never means kill.
"""
import numpy as np
from .contract import NOOP, ACTION_SIZES
from .visual_combat_probe import VisualCombatProbe


def _control_config(association,response):
    if type(association) is not bool:raise ValueError('Explicit association mode required')
    if response=='delayed-damped-associated-v1':
        if association:raise ValueError('Named combination must not be configured twice')
        return True,'delayed-damped-v1'
    if response not in ('legacy','delayed-damped-v1') or (association and response!='legacy'):
        raise ValueError('Use a single response or the explicit registered combination')
    return association,response


class CombatHandoff:
    def __init__(self, *, current_image_association=False, feedback_response='legacy', entry_confirmation=1, aim_stability='none'):
        if type(entry_confirmation) is not int or entry_confirmation not in (1,2):
            raise ValueError('Choose the legacy or registered two-observation entry contract')
        current_image_association,response=_control_config(current_image_association,feedback_response)
        if aim_stability not in ('none','actual-motion-two-observation-v1') or (aim_stability!='none' and feedback_response!='delayed-damped-associated-v1'):
            raise ValueError('Explicit isolated aim stability contract required')
        self.aim_filter=None;self.actual_since_previous=None;self.awaiting_actual=False
        if aim_stability!='none':
            from .aim_stability import TwoObservationAim
            self.aim_filter=TwoObservationAim()
        self.probe=VisualCombatProbe(shot_interval_frames=10,response=response)
        self.mode='navigation';self.missing=0;self.last={}
        self.entry_confirmation=entry_confirmation;self.pending_entry_box=None
        self.association=None
        if current_image_association:
            from .visual_association import CurrentImageAssociation
            self.association=CurrentImageAssociation()

    def act(self, rgb, visible_target, navigation_action, *, queued_look=(0., 0.), current_candidates=()):
        if self.aim_filter and self.awaiting_actual:
            raise ValueError('Acknowledge actual execution before the next aim observation')
        previous_mode=self.mode
        nav=np.asarray(navigation_action)
        if nav.shape!=(8,) or nav.dtype.kind not in 'iu' or np.any(nav<0) or np.any(nav>=ACTION_SIZES):
            raise ValueError('An actual-protocol navigation prediction is required')
        steering_target=self.association.select(visible_target,current_candidates) if self.association else visible_target
        raw_target=visible_target
        if self.aim_filter:
            visible_target=self.aim_filter.update(rgb.shape[:2],visible_target,self.actual_since_previous)
            self.actual_since_previous=None;self.awaiting_actual=True
        entry_pending=False
        if self.entry_confirmation==2 and self.mode=='navigation':
            from .visual_association import box_iou
            if visible_target is None:
                self.pending_entry_box=None
            elif self.pending_entry_box is None or box_iou(self.pending_entry_box,visible_target.box)<.5:
                self.pending_entry_box=visible_target.box;entry_pending=True
            else:
                self.pending_entry_box=None
        if entry_pending:
            # Stop immediately on current evidence, but do not turn/fire at a
            # single-frame false positive. No weak or stale target can confirm.
            action=list(NOOP);stage='entry_confirmation'
        elif visible_target is not None:
            if self.mode=='navigation':self.probe.reset()
            self.mode='combat';self.missing=0
            if self.aim_filter:
                from .aim_stability import raw_current_aligned
                action=self.probe.act_from_visible_target(rgb,visible_target,queued_look=queued_look,fire_evidence=raw_current_aligned(rgb.shape[:2],raw_target))
            else:
                action=self.probe.act_from_visible_target(rgb,visible_target,queued_look=queued_look)
            stage='combat'
        elif steering_target is not None and self.mode=='combat':
            self.missing+=1
            action=self.probe.act_from_visible_target(rgb,steering_target,queued_look=queued_look,fire_evidence=False)
            stage='visual_tracking_no_fire'
        elif self.mode=='combat':
            self.missing+=1
            self.probe.act_from_visible_target(rgb,None)
            if self.missing<=4:
                action=list(NOOP);stage='observation_hold'
            else:
                self.mode='navigation';self.probe.reset()
                action=nav.tolist();action[6]=0;stage='navigation'
        else:
            action=nav.tolist();action[6]=0;stage='navigation'
        self.last=dict(mode=stage,visible_target=visible_target is not None,
                       kill_inferred=False,navigation_prediction=nav.tolist(),
                       previous_mode=previous_mode,
                       transition_reason=('await_second_current_classification' if entry_pending else
                           'current_rgb_overlap_steering_only' if stage=='visual_tracking_no_fire' else
                           'current_visual_evidence' if stage=='combat' else
                           'missing_visual_evidence_grace' if stage=='observation_hold' else
                           'visual_grace_expired' if previous_mode=='combat' else 'navigation_no_current_visual_evidence'),
                       feedback=self.probe.last if stage in ('combat','visual_tracking_no_fire') else None)
        if self.entry_confirmation==2:
            self.last['entry_confirmation']=dict(required=2,pending=entry_pending,
                confirmed=visible_target is not None and not entry_pending,
                uses_current_classification_only=True)
        if self.association:self.last['association']=dict(self.association.last)
        if self.aim_filter:self.last['aim_stability']=dict(self.aim_filter.last)
        return action

    def acknowledge(self, actual_action, *, observation_windows=1):
        if type(observation_windows) is not int or observation_windows<1:
            raise ValueError('Positive actual observation-window interval required')
        if self.aim_filter:
            a=np.asarray(actual_action)
            if not self.awaiting_actual or a.shape!=(8,) or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>=ACTION_SIZES):
                raise ValueError('Exactly one canonical execution acknowledgement required')
            self.actual_since_previous=a.copy();self.awaiting_actual=False
            if observation_windows!=1:
                # Last canonical action is still the recurrent-policy input,
                # but cannot transport a point across several unseen windows.
                self.aim_filter.previous=None


class BatchedCombatActor:
    """One per-environment handoff owner; navigation memory never resets on mode."""
    def __init__(self,navigation,detector,*,current_image_association=False,feedback_response='legacy',entry_confirmation=1,aim_stability='none'):
        if type(entry_confirmation) is not int or entry_confirmation not in (1,2):
            raise ValueError('Choose the legacy or registered two-observation entry contract')
        self.navigation=navigation;self.detector=detector;self.controllers={};self.last={}
        self.entry_confirmation=entry_confirmation
        self.aim_stability=aim_stability
        self.requested_association=current_image_association
        self.current_image_association,_=_control_config(current_image_association,feedback_response)
        self.feedback_response=feedback_response
        if self.current_image_association:self.detector.retain_current_candidates=True
        if getattr(navigation,'share_visual',False) and detector.policy is not navigation.model:
            raise ValueError('Shared visual features must belong to the same frozen model')

    def reset(self,slot,**kwargs):
        self.navigation.reset(slot,**kwargs);self.controllers[slot]=CombatHandoff(current_image_association=self.requested_association,feedback_response=self.feedback_response,entry_confirmation=self.entry_confirmation,aim_stability=self.aim_stability);self.last.pop(slot,None)

    def act(self,slots,frames,*,queued_look=None):
        if queued_look is None:queued_look=[(0.,0.)]*len(slots)
        if len(queued_look)!=len(slots):raise ValueError('One own-command estimate per environment required')
        predictions,probabilities=self.navigation.act(slots,frames)
        if getattr(self.navigation,'share_visual',False):
            rgb,spatial=self.navigation.visual_context(slots)
            targets=self.detector.predict_batch(frames,encoded_rgb=rgb,encoded_spatial=spatial)
        else:
            targets=self.detector.predict_batch(frames)
        if len(targets)!=len(slots):raise ValueError('Matched RGB detector batch required')
        actions=[]
        for i,s in enumerate(slots):
            candidates=self.detector.current_candidates[i] if self.current_image_association else ()
            action=self.controllers[s].act(frames[i],targets[i],predictions[i],queued_look=queued_look[i],current_candidates=candidates)
            self.last[s]=dict(self.controllers[s].last,detector=self.detector.last[i])
            actions.append(action)
        return np.asarray(actions,dtype=np.int64),probabilities

    def acknowledge(self,slot,actual_action,*,observation_windows=1):
        # Never feed an unexecuted navigation proposal as previous action.
        if type(observation_windows) is not int or observation_windows<1:
            raise ValueError('Positive actual observation-window interval required')
        self.navigation.acknowledge(slot,actual_action)
        self.controllers[slot].acknowledge(actual_action,observation_windows=observation_windows)
