"""Linux process ownership: detached grandchildren must not outlive a job."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest

pytestmark=pytest.mark.skipif(sys.platform!='linux',reason='Server-only Linux ownership check')


def test_existing_children_are_refused_without_cleanup(tmp_path):
    from valorant_lab.process_guard import run_owned
    child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
    try:
        with pytest.raises(RuntimeError,match='already owns'):
            run_owned([sys.executable,'-c','pass'],cwd=tmp_path,env=os.environ.copy(),
                      log_path=tmp_path/'unused.log',timeout=1)
        assert child.poll() is None
    finally:child.terminate();child.wait(timeout=3)


@pytest.mark.parametrize('parent_exits',[False,True])
def test_detached_descendants_cleaned_without_touching_unrelated_process(tmp_path,parent_exits):
    marker=tmp_path/'detached.pid'
    leaf="import os,time;from pathlib import Path;Path(%r).write_text(str(os.getpid()));time.sleep(30)"%str(marker)
    child="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',%r],start_new_session=True);time.sleep(%s)"%(leaf,'0.2' if parent_exits else '30')
    unrelated=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
    report=tmp_path/'result.json'
    try:
        result=subprocess.run([sys.executable,'-m','valorant_lab.process_guard','--seconds','0.6',
            '--report',str(report),'--log',str(tmp_path/'job.log'),'--',sys.executable,'-c',child],timeout=8)
        assert marker.exists(),'Synthetic detached child did not start'
        pid=int(marker.read_text())
        assert not Path(f'/proc/{pid}').exists(),'Detached child/zombie survived job cleanup'
        assert unrelated.poll() is None,'Guard touched an unrelated process'
        receipt=json.loads(report.read_text())
        assert receipt['cleanup']['remaining']==[]
        assert receipt['timed_out'] is (not parent_exits)
        assert result.returncode==(0 if parent_exits else 124)
    finally:
        unrelated.terminate();unrelated.wait(timeout=3)
        if marker.exists():
            try:os.kill(int(marker.read_text()),9)
            except ProcessLookupError:pass
