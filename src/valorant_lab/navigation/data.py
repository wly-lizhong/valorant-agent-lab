"""Approved whole-trajectory navigation data; automatic context is not expert."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np
from .observation import VERSION,HUD,NOOP,ACTION_SIZES


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


class NavigationDataset:
    def __init__(self,manifest,*,split='train',cache_mib=512):
        self.path=Path(manifest).resolve();self.manifest=json.loads(self.path.read_text(encoding='utf-8'))
        if (self.manifest['schema'] not in ('navigation-trajectories-v1','navigation-direct-trajectories-v1') or self.manifest['observation']!=VERSION
                or self.manifest['hud']!=HUD):raise ValueError('Dataset protocol mismatch')
        self.direct=self.manifest['schema']=='navigation-direct-trajectories-v1'
        self.goal_size=16 if self.direct else 12
        if self.direct and self.manifest.get('feature_version')!='direct-goal-features-v1':
            raise ValueError('Continuous goal feature identity missing')
        self.episodes=[x for x in self.manifest['episodes'] if x['split']==split]
        if not self.episodes:raise ValueError('Empty split')
        groups={};ids=set()
        for e in self.manifest['episodes']:
            if e['id'] in ids:raise ValueError('Duplicate episode')
            ids.add(e['id']);g=e['group_id']
            if g in groups and groups[g]!=e['split']:raise ValueError('Trajectory/source group leakage')
            groups[g]=e['split']
        for e in self.episodes:
            if split=='train' and (not e['approved'] or e['source'] not in ('verified_rule_A','human_correction')
                                  or not e['quality']['strict_success'] or e['quality']['false_arrival']):
                raise ValueError('Unapproved teacher/failure cannot enter expert learning')
            p=(self.path.parent/e['file']).resolve()
            if not p.is_relative_to(self.path.parent) or file_sha(p)!=e['sha256']:raise ValueError('Data identity/path mismatch')
        self.cache=OrderedDict();self.cache_bytes=0;self.cache_limit=cache_mib*1024**2

    def episode(self,index):
        if index in self.cache:
            self.cache.move_to_end(index);return self.cache[index]
        e=self.episodes[index];p=self.path.parent/e['file']
        with np.load(p,allow_pickle=False) as f:data={k:f[k] for k in f.files}
        n=len(data['actions'])
        required={'rgb':(n,150,280,3),'minimap':(n,224,224,3),'actions':(n,8),
                  'previous_actions':(n,8),'goals':(n,self.goal_size),'expert':(n,),'valid':(n,),'capture_time':(n,),
                  'frame_id':(n,),'dt':(n,),'phase':(n,)}
        if any(k not in data or data[k].shape!=shape for k,shape in required.items()):raise ValueError('Malformed aligned trajectory')
        if n!=e['frames'] or not np.array_equal(data['previous_actions'][0],NOOP):raise ValueError('Episode start/action mismatch')
        if n>1 and not np.array_equal(data['previous_actions'][1:],data['actions'][:-1]):raise ValueError('Action-before-next-observation alignment mismatch')
        if not np.all(np.diff(data['capture_time'])>0):raise ValueError('Stale observation in demonstration')
        if not np.all(np.diff(data['frame_id'])>0) or not np.allclose(data['dt'],.05):raise ValueError('Wrong observation/execution timing')
        if data['expert'].dtype!=bool or data['valid'].dtype!=bool:raise ValueError('Boolean masks required')
        phase=data['phase'] # 0=prefix,1=handoff,2=expert suffix
        if phase.shape!=(n,) or np.any(data['expert']&(phase!=2)):raise ValueError('Prefix/handoff mislabeled as expert')
        if int((data['expert']&data['valid']).sum())!=e['expert_frames']:raise ValueError('Expert budget identity mismatch')
        for name in ('actions','previous_actions'):
            if not np.issubdtype(data[name].dtype,np.integer) or np.any(data[name]<0) or np.any(data[name]>=ACTION_SIZES):raise ValueError('Illegal action categories')
        if np.any(data['actions'][:,4:]!=np.array([4,0,0,0])):raise ValueError('Non-navigation label')
        if self.direct:
            from types import SimpleNamespace
            from .task import GoalSpec,direct_goal_features
            if (data.get('public_pose',np.empty(0)).shape!=(n,5) or
                    data.get('goal_coordinates',np.empty(0)).shape!=(n,3) or
                    data.get('goal_revision',np.empty(0)).shape!=(n,)):
                raise ValueError('Direct features require their pixel/goal provenance')
            for i in range(n):
                pose=SimpleNamespace(x=data['public_pose'][i,0],z=data['public_pose'][i,1],
                    yaw=data['public_pose'][i,2],confidence=data['public_pose'][i,3],yaw_confidence=data['public_pose'][i,4],valid=True,layer=self.manifest['layer'])
                x,z,radius=data['goal_coordinates'][i]
                goal=GoalSpec(float(x),float(z),pose.layer,self.manifest['map_version'],int(data['goal_revision'][i]),float(radius))
                if not np.allclose(data['goals'][i],direct_goal_features(pose,goal,float(data['dt'][i])),atol=2e-6):
                    raise ValueError('Waypoint/hidden geometry or misaligned goal features')
        size=sum(v.nbytes for v in data.values())
        while self.cache and self.cache_bytes+size>self.cache_limit:
            _,old=self.cache.popitem(last=False);self.cache_bytes-=sum(v.nbytes for v in old.values())
        if size<=self.cache_limit:self.cache[index]=data;self.cache_bytes+=size
        return data

    def windows(self,length=40):
        for i,e in enumerate(self.episodes):
            # Prefix-only windows still warm later recurrent state, but must not
            # become an optimizer batch with no expert labels.
            with np.load(self.path.parent/e['file'],allow_pickle=False) as data:
                supervised=data['expert']&data['valid']
            for start in range(0,e['frames'],length):
                end=min(start+length,e['frames'])
                if supervised[start:end].any():yield i,start,end


def family_weights(dataset):
    """Equal task-family contribution per valid expert FRAME, never per short clip."""
    counts={}
    for e in dataset.episodes:counts[e['family']]=counts.get(e['family'],0)+e['expert_frames']
    total=sum(counts.values())
    return {k:total/(len(counts)*v) for k,v in counts.items() if v>0}


def verify_extension(data, original):
    """Explicit append-only TRAIN ancestry, not a bypass of checkpoint identity."""
    if data.manifest.get('parent_manifest_sha256')!=file_sha(original.path):
        raise ValueError('Missing exact parent data identity')
    for key in ('schema','observation','hud','feature_version','parent_sha256','map_version','layer','partition_identity'):
        if data.manifest.get(key)!=original.manifest.get(key):raise ValueError('Data protocol/partition changed')
    current={e['id']:e for e in data.manifest['episodes']}
    for old in original.manifest['episodes']:
        new=current.get(old['id'])
        # Relative storage paths may change; labels, SHA and group identity may not.
        if new is None or {k:v for k,v in old.items() if k!='file'}!={k:v for k,v in new.items() if k!='file'}:
            raise ValueError('Original trajectory was replaced or relabelled')
    old_ids={e['id'] for e in original.manifest['episodes']}
    extra=[e for e in data.manifest['episodes'] if e['id'] not in old_ids]
    def provenance(e):
        if e.get('admission_kind')=='qualified_teacher_rollout':
            return (e.get('source')=='verified_rule_A' and e.get('teacher_result_sha256') and
                e.get('source_task_sha256') and e.get('source_partition_sha256'))
        return e.get('raw_sha256') and e.get('source_context_sha256')
    if not extra or any(e['split']!='train' or not provenance(e) for e in extra):
        raise ValueError('Only audited train additions are accepted')
    return {'parent_manifest_sha256':file_sha(original.path),'new_episodes':len(extra),'original_episodes':len(old_ids)}


def cap_expert_mask(batch, remaining):
    """Bound paired experiments by actual expert presentations, not clip counts."""
    if remaining<0:raise ValueError('Negative remaining expert budget')
    mask=batch['expert']&batch['valid'];indices=np.flatnonzero(mask)
    if len(indices)>remaining:
        batch['expert']=batch['expert'].copy()
        batch['expert'].reshape(-1)[indices[remaining:]]=False
    return min(len(indices),remaining)


def verify_weight_reference(data, reference, intermediate=None):
    """Validate a fixed training-weight source through an explicit ancestry chain.

    A new collection may append to a snapshot that itself appended to the
    weighting reference. Both links retain every old SHA/label/group. There is
    no fallback to a subset-only check or to another data split.
    """
    if file_sha(data.path)==file_sha(reference.path):return 'same-manifest'
    if data.manifest.get('parent_manifest_sha256')==file_sha(reference.path):
        verify_extension(data,reference);return 'direct-parent'
    if intermediate is None:raise ValueError('Explicit weight-reference ancestry required')
    verify_extension(data,intermediate)
    verify_extension(intermediate,reference)
    return 'verified-two-link-ancestry'
