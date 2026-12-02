"""Summarize A with probabilities paired to BEFORE-action target diagnostics."""
import argparse,collections,json
from pathlib import Path

def summarize(directory):
    directory=Path(directory);s=json.loads((directory/'summary.json').read_text())
    out={'status':s['status'],'seconds':s['seconds'],'profiles':s['profiles'],'episodes':[],'aggregate':[],
         'alignment':'Each action probability uses the preceding observation state; effect counters use the following state.',
         'limits':['Single seed and fresh recurrent state, not previous dev panel.',
                   'Nominal offsets are relative to body position. Actual head offset is measured and differs with idle animation.',
                   'Changing distance also changes visible scenery. This is diagnostic evidence, not unique causal identification.']}
    for ep in s['episodes']:
        if not ep.get('valid'):out['episodes'].append(ep);continue
        case=directory/f"{ep['model']}-diagnostic-distance-{ep['distance']}-yaw-{ep['offset']}"
        rows=[json.loads(x) for x in (case/'trace.jsonl').read_text().splitlines()]
        previous=json.loads((case/'state-0000.json').read_text())['view'];pairs=[]
        for row in rows:
            if previous['targets']:
                target=previous['targets'][0]
                if target.get('exists') and not target.get('dead'):pairs.append((row,target))
            previous=row['view']
        aim=[r for r,t in pairs if abs(t['yaw_error'])<.5 and abs(t['pitch_error'])<.5]
        counts=collections.Counter(tuple(r['requested']) for r in rows)
        out['episodes'].append({**{k:ep[k] for k in ['model','distance','offset','steps','first_shot','zero_steps','stationary_steps']},
            'shots':ep['final']['shots'],'hits':ep['final']['hits'],'kills':ep['final']['kills'],'success':ep['final']['is_success'],
            'min_observed_head_angle':min((t['angular_head_error'] for r,t in pairs),default=None),'aligned_observations':len(aim),
            'aligned_fire_probability_mean':sum(r['probabilities'][6][1] for r in aim)/len(aim) if aim else None,
            'common_actions':counts.most_common(3)})
    for model in ('B003','B009'):
        for distance in (3,6,9,13):
            es=[x for x in out['episodes'] if x['model']==model and x['distance']==distance and 'shots' in x]
            out['aggregate'].append({'model':model,'distance':distance,'episodes':len(es),
                'shooting_episodes':sum(x['shots']>0 for x in es),'shots':sum(x['shots'] for x in es),
                'hits':sum(x['hits'] for x in es),'kills':sum(x['kills'] for x in es),'successes':sum(x['success'] for x in es)})
    out['completed_episodes_per_hour']=len(s['episodes'])/s['seconds']*3600
    out['effective_decision_frames_per_second']=sum(e.get('steps',0) for e in s['episodes'])/s['seconds']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);a=p.parse_args()
    output=Path(a.output)
    if output.exists():raise FileExistsError('Preserve prior summaries')
    output.write_text(json.dumps(summarize(a.directory),indent=2))
