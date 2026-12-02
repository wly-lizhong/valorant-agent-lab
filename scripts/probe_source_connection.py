"""Focused real-socket disconnect/episode isolation probe; no policy/game score."""
import argparse,json,os,time
from pathlib import Path
from valorant_lab.cloud import gpu_display
from valorant_lab.protocol import RpcClient
from valorant_lab.sequence.full_source import FullSourceEnv
from valorant_lab.dataset import write_json

def run(a):
    with FullSourceEnv(a.scenario,root=a.root,realtime=True) as env:
        frame=env.reset(12042)
        c=dict(schema='csgo-full-v1',episode=frame['episode'],epoch=frame['epoch'],decision=0,
               observation=0,start=0,end=3,keys=[True,False,False,False,False,False,False],yaw=.11,pitch=0.)
        wrong={**c,'episode':'wrong-environment'}
        assert env.call('source_submit',action=wrong)['receipt']['disposition']=='stale_epoch'
        reply=env.call('source_submit',action=c)
        assert reply['receipt']['disposition']=='accepted'
        env.call('source_start')
        time.sleep(.04)  # inject an actual disconnect after at least one input tick
        port=env.env.client.socket.getpeername()[1];env.env.client.close();env.env.client=None
        time.sleep(.2)
        env.env.client=RpcClient(port)
        try:env.call('source_observe')
        except RuntimeError:pass
        else:raise AssertionError('Disconnected episode accepted an observation without reset')
        new=env.reset(12042)
        assert new['episode']!=frame['episode'] and new['epoch']!=frame['epoch']
        traces=list(env.env.run_dir.glob('source-ticks-*.jsonl'))
        rows=[json.loads(line) for path in traces for line in path.read_text().splitlines()]
        yaw=sum(x['requested_yaw'] for x in rows)
        assert 0<yaw<=.110000001,'Input was not applied, or repeated after disconnect'
        result={'passed':True,'actual_socket_disconnect':True,'cross_environment_rejected':True,
                'fresh_episode_required':True,'command_status':reply['receipt']['disposition'],
                'total_requested_yaw_consumed':yaw,'ticks':len(rows),'learning_updates':0}
        write_json(Path(a.output),result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--scenario',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    with gpu_display() as env:os.environ.update(env);run(a)
