"""Run bounded isolated work with explicit storage roots; no daemon/scheduler."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from valorant_lab.resources import process_environment, preflight, root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server',action='store_true')
    p.add_argument('--light',action='store_true',help='Explicitly acknowledge local lightweight work only')
    p.add_argument('--expected-peak-mib',type=int,required=True)
    p.add_argument('--timeout',type=int,required=True)
    p.add_argument('--pytest',action='store_true')
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    if not command or not 1 <= a.timeout <= 86400 or a.expected_peak_mib < 1:
        p.error('A command and finite time/space estimate are required')
    if not a.server and not a.light: p.error('Local execution requires --light; heavy work belongs on the server')
    env=process_environment(server=a.server)
    # Preflight uses child execution mode without changing the parent environment.
    prior=os.environ.get('VALAB_EXECUTION')
    try:
        os.environ['VALAB_EXECUTION']=env['VALAB_EXECUTION']
        check={kind:preflight(root(kind),a.expected_peak_mib*1024**2)
               for kind in ('tmp','run','cache')}
    finally:
        if prior is None: os.environ.pop('VALAB_EXECUTION',None)
        else: os.environ['VALAB_EXECUTION']=prior
    identity='work-'+uuid.uuid4().hex
    temp=root('tmp')/identity; temp.mkdir()
    receipt=root('run')/'resource-jobs'/identity; receipt.mkdir(parents=True)
    for key in ('TMPDIR','TEMP','TMP'): env[key]=str(temp)
    if a.pytest:
        if any(x.startswith('--basetemp') for x in command): p.error('Runner owns the unique pytest basetemp')
        command += ['--basetemp',str(temp/'pytest')]
    record={'id':identity,'started_at':time.time(),'command':command,'temporary':str(temp),
            'roots':{k:v for k,v in env.items() if k.startswith('VALAB_') or k in ('TMPDIR','TORCH_HOME','HF_HOME','PIP_CACHE_DIR')},'preflight':check}
    (receipt/'status.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    code=1
    try:
        with (receipt/'output.log').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   start_new_session=os.name!='nt')
            try: code=child.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                if os.name!='nt':
                    import signal
                    os.killpg(child.pid,signal.SIGTERM)
                    try: child.wait(timeout=5)
                    except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL); child.wait()
                else: child.kill(); child.wait()
                code=124
        if code == 0: shutil.rmtree(temp)
    finally:
        record.update(exit_code=code,finished_at=time.time(),temporary_cleaned=not temp.exists())
        (receipt/'status.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(json.dumps({'receipt':str(receipt),'exit_code':code,'temporary_cleaned':not temp.exists()}),flush=True)
    return code


if __name__=='__main__': raise SystemExit(main())
