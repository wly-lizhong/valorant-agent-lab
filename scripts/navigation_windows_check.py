"""At most three native Windows compatibility tasks; zero model inference/update."""
import argparse,json,os,time,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=180);a=p.parse_args()
    if os.name!='nt' or not 1<=a.seconds<=300:raise ValueError('Bounded Windows compatibility check only')
    import cv2
    cv2.setNumThreads(1)
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.compatibility import CompatibilitySession
    from valorant_lab.navigation.planning import CorridorGraph
    tasks=json.loads(a.panel.read_text(encoding='utf-8'))['tasks']
    if not 1<=len(tasks)<=3:raise ValueError('At most three representative tasks')
    a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();rows=[];error=None
    try:
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root,timeout=10) as env:
            for task in tasks:
                graph=CorridorGraph(a.root/task['graph'])
                player=CompatibilitySession(env,graph,a.root,task['goal'],seed=task['seed'],spawn=task['start'],yaw=task['yaw'],record=True)
                events={e['at_step']:e for e in task.get('controls',[])};checks=[]
                while player.actor.state not in ('arrived','failed'):
                    if time.monotonic()-began>a.seconds:raise TimeoutError('Windows check wall limit')
                    event=events.pop(player.samples,None)
                    if event:
                        player.control(event['command'],event.get('value'))
                        if event['command']=='pause':
                            tick=player.response['nav_execution']['to_tick']
                            for _ in range(3):player.advance();time.sleep(.05)
                            assert player.response['nav_execution']['to_tick']==tick
                            assert player.previous[:2]==(0,0)
                            checks.append('pause_has_no_hidden_steps');player.control('resume')
                        else:checks.append('goal_replaced_after_factual_neutral_window')
                    player.advance()
                result=player.save(a.output/task['id']);result['controls_verified']=checks
                player.control('cancel');assert player.closed and player.previous[:2]==(0,0)
                result['cancel_verified']=True
                result['final_cancel_execution']=player.controls[-1]['execution']
                (a.output/task['id']/'result.json').write_text(json.dumps(result,indent=2))
                rows.append(result)
    except Exception as exc:
        error=str(exc);(a.output/'first-error.txt').write_text(traceback.format_exc(),encoding='utf-8')
    result=dict(status='failed' if error else 'complete',error=error,episodes=rows,completed=len(rows),
        success=sum(x['strict_success'] for x in rows),false_arrivals=sum(x['false_arrival'] for x in rows),
        seconds=time.monotonic()-began,learning_updates=0,clock='paced-lockstep',realtime_passed=False)
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'}));return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
