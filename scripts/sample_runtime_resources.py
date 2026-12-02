"""Bounded Linux CPU/GPU/disk sampler with no optional Python dependency."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path

def cpu():
    values=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(values),values[3]+values[4]

def run(a):
    if not 0<a.seconds<=600 or not .5<=a.interval<=30:raise ValueError('Sampling bounds exceeded')
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    previous=cpu();deadline=time.monotonic()+a.seconds
    with output.open('x') as stream:
        while time.monotonic()<deadline:
            if a.pid:
                try:os.kill(a.pid,0)
                except ProcessLookupError:break
            current=cpu();total=current[0]-previous[0];idle=current[1]-previous[1];previous=current
            try:
                result=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
                memory={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
                row=dict(unix=time.time(),cpu_percent=None if total==0 else 100*(1-idle/total),
                    gpu=[list(map(float,line.split(','))) for line in result.stdout.strip().splitlines()],
                    ram_total_kib=memory['MemTotal'],ram_available_kib=memory['MemAvailable'],
                    disk_free_bytes=shutil.disk_usage(output.parent).free)
            except BaseException as error:
                stream.write(json.dumps({'unix':time.time(),'error':repr(error)})+'\n');stream.flush();raise
            stream.write(json.dumps(row)+'\n');stream.flush()
            time.sleep(min(a.interval,max(0,deadline-time.monotonic())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--interval',type=float,default=3);p.add_argument('--pid',type=int);run(p.parse_args())
