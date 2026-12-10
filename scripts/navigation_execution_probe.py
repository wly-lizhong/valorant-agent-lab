"""Bounded real-engine fault injection; not a game score or expert trajectory.

Injected client delay never stalls engine physics. A partial-stop observation is
attempted at most twice; inability to hit it stays an explicit unverified case.
The deterministic scheduler separately tests exact partial deadline expiration.
"""
import argparse,json,os,time,traceback
from pathlib import Path
from valorant_lab.env import ValorantNavigationEnv
from valorant_lab.navigation.realtime import NavigationRealtimeClient
from valorant_lab.sequence.realtime_client import NOOP
from valorant_lab.sequence.realtime_audit import append_pause_history,audit_execution
from valorant_lab.protocol import RpcClient


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);rows=[];began=time.monotonic();error=None
    def save():
        result=dict(status='failed' if error else 'complete',error=error,cases=rows,
            seconds=time.monotonic()-began,learning_updates=0,train_eligible=False,
            timing_mode='real_60hz_physics_no_catchup',max_partial_attempts=2)
        (a.output/'result.json').write_text(json.dumps(result,indent=2));return result
    try:
        os.environ['VALORANT_LAB_SEQUENCE_PIPELINE']='1'
        spawn=json.loads((a.root/'configs/navigation_graph_lotus_a_v3.json').read_text())['nodes']['a_root']['point']
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root,timeout=8,realtime=True) as env:
            port=env.client.socket.getpeername()[1];client=NavigationRealtimeClient(env.client)
            def reset():
                if time.monotonic()-began>65:raise TimeoutError('Fault injection time bound')
                client.reset_scenario(627209,spawn,0);return client.start()
            def submit(action):
                command=client.command(action)
                return command,env.client.call('realtime_submit',action=command)['receipt']
            def stop(frame,receipts):
                reply=client.pause();history,closure=append_pause_history(frame,frame['history'],reply)
                report=audit_execution(receipts,history,final_tick=closure['final_tick'],terminal=False,closure=closure)
                assert not report['unexplained_unexecuted']
                return dict(receipts=list(receipts.values()),history=history,closure=closure,audit=report)
            action=[1,0,0,5,4,0,0,0]
            for delay in [0.,.05,.12]:
                frame=reset();time.sleep(delay);command,receipt=submit(action);time.sleep(.13)
                row=dict(case='delay',delay_ms=delay*1000,**stop(frame,{command['action_id']:receipt}))
                if delay==.12:
                    assert receipt['disposition']=='late_whole_command'
                    assert not row['audit']['executed_whole'] and not row['audit']['accepted_partial']
                rows.append(row)
            frame=reset();command,receipt=submit(action);client.cancel()
            history,closure=append_pause_history(frame,frame['history'],dict(closure=client.last_closure))
            report=audit_execution({command['action_id']:receipt},history,final_tick=closure['final_tick'],terminal=False,closure=closure)
            # Preserve diagnostic facts BEFORE asserting a new-epoch RGB exists.
            (a.output/'cancel-boundary.json').write_text(json.dumps(dict(receipt=receipt,closure=closure,
                history=history,audit=report,old_epoch=frame['epoch'],new_epoch=client.frame['epoch']),indent=2))
            assert not report['unexplained_unexecuted'] and client.frame['epoch']!=frame['epoch']
            stale=env.client.call('realtime_submit',action=command)['receipt']
            assert stale['disposition']=='stale_generation'
            after=client.observe();assert all(e['action']==list(NOOP) for e in after['history'])
            rows.append(dict(case='cancel',receipts=[receipt],closure=closure,history=history,audit=report,
                new_epoch=after['epoch'],stale_receipt=stale,new_generation_neutral=True))
            client.pause()
            for attempt in range(2):
                frame=reset();command,receipt=submit(action);deadline=time.monotonic()+.4
                while time.monotonic()<deadline:
                    status=env.client.call('realtime_status')
                    if status['tick']>=command['start']+1:break
                    time.sleep(.001)
                row=dict(case='partial_stop',attempt=attempt,**stop(frame,{command['action_id']:receipt}))
                row['partial_observed']=bool(row['audit']['controller_stopped_after_partial'])
                rows.append(row)
                if row['partial_observed']:break
            frame=reset();old=client.command(action)
            client.reset_scenario(627210,spawn,0);client.start()
            rejected=env.client.call('realtime_submit',action=old)['receipt']
            assert rejected['disposition']=='stale_generation'
            rows.append(dict(case='reset_rejects_old',receipt=rejected));client.pause()
            reset();command,receipt=submit(action)
            env.client.close();time.sleep(.12)
            observer=RpcClient(port,8)
            try:status=observer.call('realtime_status')
            finally:observer.close()
            assert status['running'] is False and status['reset_required'] is True
            assert status['held_action']==list(NOOP) and status['error']=='controller_disconnected'
            rows.append(dict(case='disconnect',receipt=receipt,status={k:status[k]for k in
                ['running','reset_required','error','epoch','episode','tick','held_action','audit_only']}))
            env.client=None
    except Exception as exc:
        error=str(exc);(a.output/'first-error.txt').write_text(traceback.format_exc())
    result=save();print(json.dumps({k:v for k,v in result.items() if k!='cases'}));return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
