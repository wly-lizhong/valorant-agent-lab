"""Attribute measured source-policy latency without excluding dropped commands."""
import argparse,json
from pathlib import Path
import numpy as np


def summarize(directory):
    root=Path(directory)
    rows=json.loads((root/'realtime-rows.json').read_text())
    events=json.loads((root/'realtime-events.json').read_text())
    first={}
    for e in events:
        if abs(e['requested_yaw'])>0 or any(e['keys']):
            first.setdefault(e['decision'],e['wall'])
    buckets={}
    for row in rows:
        if row['phase']!='healthy':continue
        f,r,t,c=row['frame_timing'],row['receipt'],row['frame_transport'],row['frame_rpc']
        points=[('render_wait',f['sample_wall'],f['draw_wall']),
                ('gpu_readback',f['draw_wall'],f['capture_wall']),
                ('encode',f['capture_wall'],f['encode_wall']),
                ('response_wait',f['encode_wall'],t['serialize_start_wall']),
                ('serialize',t['serialize_start_wall'],t['serialize_end_wall']),
                ('transfer',t['serialize_end_wall'],c['received_wall']),
                ('parse',c['received_wall'],c['parsed_wall']),
                ('transfer_and_parse',t['serialize_end_wall'],c['parsed_wall']),
                ('actor_wait',c['parsed_wall'],row['inference_start_wall']),
                ('policy',row['inference_start_wall'],row['inference_end_wall']),
                ('command_delivery',row['inference_end_wall'],r['received_wall']),
                ('main_thread_wait',r['received_wall'],r['handle_wall']),
                ('submit',r['handle_wall'],r['submit_wall']),
                ('sample_to_submit',f['sample_wall'],r['submit_wall'])]
        if row['decision'] in first:
            points.extend([('submitted_to_effect',r['submit_wall'],first[row['decision']]),
                           ('sample_to_effect',f['sample_wall'],first[row['decision']])])
        for name,start,end in points:
            # .NET Stopwatch and Python perf_counter are both CLOCK_MONOTONIC
            # on the measured Linux host. Refuse contradictory timestamps.
            if end-start < -1e-5:raise ValueError(f'Clock/order mismatch in {name}: {end-start}')
            buckets.setdefault(name,[]).append((end-start)*1000)
    def stats(v):
        return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.percentile(v,50)),
                    p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)),maximum=max(v))
    return dict(units='milliseconds',scope='healthy submissions, including late; effect only actually applied',
                realtime=json.loads((root/'report.json').read_text())['realtime'],
                segments={k:stats(v) for k,v in buckets.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--output',required=True);a=p.parse_args()
    Path(a.output).write_text(json.dumps(summarize(a.directory),indent=2)+'\n')
