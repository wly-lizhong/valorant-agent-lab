"""Six bounded engineering recipes, never human demonstrations or learning data."""
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from valorant_lab.dataset import write_json, sha256
from valorant_lab.native_source import record_source, source_identity
from valorant_lab.source_capture import load_clip, prepare_prefix, read_json, observation_sequence
from valorant_lab.source_replay import replay_clip
from valorant_lab.cloud import gpu_display


def run(root, output):
    output.mkdir(parents=True,exist_ok=False)
    summary=dict(schema='source-capture-engineering-v1',status='running',learning_updates=0,
                 source_identity=source_identity(root),recipes=[],started=time.time(),
                 purpose='scripted engineering only; Windows human feel remains unverified')
    write_json(output/'summary.json',summary)
    captures={}
    try:
        for trial in ('01','02','03','04','05','06'):
            prefix=prepare_prefix(captures['04'],output/'prefix',windows=32) if trial=='06' else None
            capture=record_source(trial,root=root,output=output/'clips',script_test=True,windows=64,prefix=prefix)
            captures[trial]=capture
            meta,rows=load_clip(capture)
            raw=read_json(capture/'native.json')
            assert raw['complete'] and not raw['quality_issues'], raw['quality_issues']
            assert meta['source']=='script_test' and not meta['accepted'] and not meta['train_eligible']
            assert raw['preparation']['reset_simulation_time']==0 and raw['preparation']['reset_shots']==0
            ticks=[t for r in rows for t in r['ticks']]
            buttons=np.asarray([t['keys'] for t in ticks])
            position=np.asarray([r['after']['position'] for r in rows])
            behavior=dict(nonzero_mouse_ticks=sum(bool(t['requested_yaw'] or t['requested_pitch']) for t in ticks),
                key_ticks=buttons.sum(axis=0).tolist(),final_keys=buttons[-1].tolist(),
                max_displacement=float(np.linalg.norm(position-position[0],axis=1).max()),
                final_shots=raw['final']['shots'],final_ammo=raw['final']['ammo'])
            if trial in ('01','02','04','06'):assert behavior['nonzero_mouse_ticks']>=8
            if trial in ('03','04','06'):assert behavior['max_displacement']>.3 and not buttons[-1].any()
            if trial=='03':assert buttons[:,3].any() and buttons[:,4].any()
            if trial=='05':assert behavior['final_shots']>=3 and buttons[:,5].any() and not buttons[-1].any()
            sample=list(observation_sequence(capture))
            assert len(sample)==64 and sum(x['reset'] for x in sample)==1
            if trial=='06':
                assert all(not x['expert_mask'].any() for x in sample[:32])
                assert all(x['role']=='human_correction' for x in sample[32:])
            item=dict(trial=trial,clip_id=meta['clip_id'],capture_sha256=sha256(capture/'capture.json'),
                      windows=len(rows),quality=meta['quality'],behavior=behavior,replays=[])
            summary['recipes'].append(item);write_json(output/'summary.json',summary)
            for mode,delay in (('raw',0),('derived',0),('derived',25)):
                result=replay_clip(capture,output/f'replay-{trial}-{mode}-{delay}',root=root,mode=mode,delay_ms=delay)
                item['replays'].append(result)
                write_json(output/'summary.json',summary)
            item['passed']=all(x['passed'] for x in item['replays'])
        summary.update(status='completed',passed=all(x['passed'] for x in summary['recipes']))
    except BaseException as error:
        summary.update(status='failed',error=repr(error),passed=False)
        raise
    finally:
        summary['finished']=time.time();summary['wall_seconds']=summary['finished']-summary['started']
        write_json(output/'summary.json',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if sys.platform=='linux':
        with gpu_display() as env:
            os.environ.update(env);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            run(args.root,args.output)
    else:run(args.root,args.output)
