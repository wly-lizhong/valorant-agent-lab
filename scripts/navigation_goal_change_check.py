"""One real episode with several goals; detect reset/teleport at each handover."""
import argparse,json,os,time,traceback
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--graph',required=True)
    p.add_argument('--seconds',type=int,default=180);a=p.parse_args()
    if not 1<=a.seconds<=240:raise ValueError('Bounded check only')
    import cv2
    cv2.setNumThreads(1)
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.compatibility import CompatibilitySession
    a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();rows=[];changes=[];error=None
    try:
        graph=CorridorGraph(a.root/a.graph)
        with ValorantNavigationEnv(a.root/'configs/navigation_preview_v1.json',root=a.root,timeout=10) as env:
            player=CompatibilitySession(env,graph,a.root,'a_site',seed=627800,
                spawn=graph.data['nodes']['a_tree']['point'],yaw=87,record=True)
            episode=player.response['nav']['episode_id']
            for i,goal in enumerate(['a_site','a_tree','a_entry']):
                if i:
                    before=player.response;previous_steps=player.samples
                    player.control('goal',goal)
                    after=player.response
                    shift=float(np.linalg.norm(np.asarray(after['info']['position'])-before['info']['position']))
                    assert after['nav']['episode_id']==episode and player.samples==previous_steps
                    assert shift<.08 and player.leg_samples==0
                    assert all(row['action'][:2]==[0,0] for row in after['nav_execution']['ticks'])
                    changes.append(dict(goal=goal,episode_unchanged=True,shift_metres=shift,
                        from_tick=after['nav_execution']['from_tick'],to_tick=after['nav_execution']['to_tick']))
                while player.actor.state not in ('arrived','failed'):
                    if time.monotonic()-began>a.seconds:raise TimeoutError('Continuous goal check wall budget')
                    player.advance()
                rows.append(player.save(a.output/f'leg-{i}-{goal}'))
                if not rows[-1]['strict_success']:raise RuntimeError('Goal did not complete: '+goal)
            player.control('cancel')
            assert player.closed and player.previous[:2]==(0,0)
            (a.output/'cancel.json').write_text(json.dumps(player.controls[-1]))
    except BaseException as exc:
        error=str(exc);(a.output/'first-error.txt').write_text(traceback.format_exc())
    result=dict(status='failed' if error else 'complete',error=error,episodes=1,goals=len(rows),
        success=sum(r['strict_success'] for r in rows),changes=changes,rows=rows,
        elapsed_seconds=time.monotonic()-began,learning_updates=0,realtime_passed=False)
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}));return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
