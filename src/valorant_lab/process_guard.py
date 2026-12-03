"""Linux-only ownership for an isolated, single-job experiment supervisor.

Call from a dedicated supervisor process: all of its descendants belong to the
job. A subreaper retains ownership even when nested watchdogs use setsid/exit.
No process-name matching, shared-session signalling, or unrelated PID cleanup.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def _stat(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text()
        fields=text[text.rfind(')')+2:].split()
        return dict(pid=int(pid),ppid=int(fields[1]),start=int(fields[19]),state=fields[0])
    except (FileNotFoundError,ProcessLookupError):
        return None


def _descendants():
    rows={int(p.name):_stat(int(p.name)) for p in Path('/proc').iterdir() if p.name.isdecimal()}
    found={os.getpid()}
    while True:
        extra={pid for pid,row in rows.items() if row and row['ppid'] in found}-found
        if not extra:break
        found.update(extra)
    return [rows[pid] for pid in found-{os.getpid()} if rows[pid]]


def _signal_owned(row,sig):
    current=_stat(row['pid'])
    if current and current['start']==row['start'] and current['state']!='Z':
        try:os.kill(row['pid'],sig)
        except ProcessLookupError:pass


def _reap():
    while True:
        try:pid,_=os.waitpid(-1,os.WNOHANG)
        except ChildProcessError:return
        if pid==0:return


def _cleanup():
    observed={}
    for sig,grace in ((signal.SIGTERM,1.),(signal.SIGKILL,1.)):
        rows=_descendants()
        for row in rows:
            observed[(row['pid'],row['start'])]=row
            _signal_owned(row,sig)
        deadline=time.monotonic()+grace
        while time.monotonic()<deadline:
            _reap()
            if not _descendants():break
            time.sleep(.025)
    _reap()
    return dict(observed=list(observed.values()),remaining=_descendants())


def run_owned(command,*,cwd,env,log_path,timeout,on_started=None):
    """Hard budget plus cleanup, including detached and reparented descendants."""
    if sys.platform!='linux':raise RuntimeError('Linux supervisor required')
    if not 0<float(timeout)<=43200:raise ValueError('Finite 12-hour-or-smaller stage required')
    if _descendants():raise RuntimeError('Supervisor already owns children; do not mix jobs')
    libc=ctypes.CDLL(None,use_errno=True);previous=ctypes.c_int()
    if libc.prctl(37,ctypes.byref(previous),0,0,0)!=0 or libc.prctl(36,1,0,0,0)!=0:
        raise OSError(ctypes.get_errno(),'Cannot establish child-subreaper ownership')
    began=time.monotonic();process=None;result=dict(returncode=None,timed_out=False)
    old_handlers={}
    def interrupted(sig,frame):raise InterruptedError(sig,'Supervisor interrupted')
    try:
        for sig in (signal.SIGTERM,signal.SIGINT):
            old_handlers[sig]=signal.signal(sig,interrupted)
        with Path(log_path).open('xb') as stream:
            process=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                                     stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            if on_started:on_started(process.pid)
            try:result['returncode']=process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:result.update(returncode=124,timed_out=True)
    except InterruptedError as error:
        result.update(returncode=128+error.errno,interrupted=True)
    finally:
        for sig in old_handlers:signal.signal(sig,signal.SIG_IGN)
        result['cleanup']=_cleanup()
        if process is not None:process.poll()
        if not result['cleanup']['remaining']:libc.prctl(36,previous.value,0,0,0)
        for sig,handler in old_handlers.items():signal.signal(sig,handler)
        result['elapsed_seconds']=time.monotonic()-began
    if result['cleanup']['remaining']:result.update(returncode=125,cleanup_failed=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args();command=args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:parser.error('A child command is required')
    if args.report.exists() or args.log.exists():raise FileExistsError('Preserve prior job evidence')
    result=run_owned(command,cwd=Path.cwd(),env=os.environ.copy(),log_path=args.log,timeout=args.seconds)
    args.report.write_text(json.dumps(result,indent=2))
    raise SystemExit(result['returncode'])


if __name__=='__main__':main()
