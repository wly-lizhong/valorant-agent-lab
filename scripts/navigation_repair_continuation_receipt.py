"""Repair one proven post-save accounting error without any learning update."""
import argparse,copy,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('failed-run','checkpoint','parent','resume','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('checkpoint-sha','parent-sha','resume-sha','source-sha'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh repair output required')
    import torch
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.residual_continuation import validate_stage_accounting
    started=time.monotonic()
    for path,sha in ((a.checkpoint,a.checkpoint_sha),(a.parent,a.parent_sha),(a.resume,a.resume_sha)):
        if file_sha(path)!=sha:raise ValueError('Frozen checkpoint identity changed')
    original=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    r=original['travel_training'];c=r['continuation'];cfg=original['config']
    last=json.loads((a.failed_run/'fit/history.json').read_text())[-1]
    failure=(a.failed_run/'fit/first-error.txt').read_text()
    if ('Unverified actual-state reference consistency recipe' not in failure
            or original['schema']!='navigation-direct-goal-v16'
            or c['source_checkpoint_sha256']!=a.resume_sha
            or cfg['parent_sha256']!=a.parent_sha or original['parent_sha256']!=a.parent_sha):
        raise ValueError('Not the audited post-save accounting failure')
    cumulative=original['updates'];stage=last['updates'];presented=last['presentations']
    if (r['updates']!=cumulative or r['stage_updates']!=stage or c['previous_updates']+stage!=cumulative
            or r['raw_expert_presentations']!=c['previous_expert_presentations']+presented
            or r['stage_expert_presentations']!=presented or stage!=cfg['max_updates']
            or r['state_reference']['actual_reference_presentations']!=32*stage
            or any(float(v['step'])!=cumulative for v in original['optimizer']['state'].values())):
        raise ValueError('Training completion/optimizer/reference evidence disagrees')
    parent=load_direct_policy(a.parent,a.parent_sha,'cpu')
    if any(not torch.equal(v,original['model'][n]) for n,v in parent.state_dict().items()):
        raise ValueError('Inherited parent tensors changed')
    resume=load_direct_policy(a.resume,a.resume_sha,'cpu');del resume,parent
    fixed=copy.deepcopy(r)
    fixed.update(updates=stage,raw_expert_presentations=presented,action_expert_presentations=presented,
        cumulative_updates=cumulative,cumulative_expert_presentations=r['raw_expert_presentations'])
    validate_stage_accounting(fixed)
    repair=dict(version='post-save-stage-accounting-repair-v1',original_checkpoint_sha256=a.checkpoint_sha,
        training_source_sha256=r['source_sha256'],repair_source_sha256=a.source_sha,
        changed_fields=['travel_training.updates','travel_training.raw_expert_presentations','travel_training.action_expert_presentations',
            'travel_training.cumulative_updates','travel_training.cumulative_expert_presentations'],
        learning_updates=0,weights_unchanged=True,optimizer_unchanged=True,first_error_preserved=True)
    payload={**original,'travel_training':fixed,'receipt_repair':repair};a.output.mkdir()
    path=a.output/'checkpoint-last-v16.pt';torch.save(payload,path);digest=file_sha(path)
    loaded=load_direct_policy(path,digest,'cpu')
    if any(not torch.equal(v,loaded.state_dict()[n]) for n,v in original['model'].items()):
        raise ValueError('Receipt repair changed weights')
    reloaded=torch.load(path,map_location='cpu',weights_only=True)
    if reloaded['optimizer']['param_groups']!=original['optimizer']['param_groups'] or any(
            not torch.equal(v,reloaded['optimizer']['state'][i][key]) for i,values in original['optimizer']['state'].items() for key,v in values.items()):
        raise ValueError('Receipt repair changed optimizer')
    if file_sha(a.checkpoint)!=a.checkpoint_sha:raise ValueError('Original evidence changed')
    result=dict(status='complete',updates=stage,cumulative_updates=cumulative,proposals=last['proposals'],
        raw_expert_presentations=presented,cumulative_expert_presentations=fixed['cumulative_expert_presentations'],
        old_presentations=last['old_presentations'],correction_presentations=last['correction_presentations'],
        receipt=fixed,continuation=c,checkpoint=path.name,checkpoint_sha256=digest,repair=repair,
        batch_plan_sha256=cfg['batch_plan_sha256'],stop='update_limit',
        stage_seconds={'training_to_last_status':last['elapsed_seconds'],'receipt_repair':time.monotonic()-started},
        timing_note='Original stage ledger retained; this recovery performs no optimization')
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'status':'complete','checkpoint_sha256':digest,'repair_updates':0,'cumulative_updates':cumulative}))


if __name__=='__main__':main()
