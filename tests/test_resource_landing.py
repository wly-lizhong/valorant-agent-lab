"""Server-only landing check; do not manufacture model files on the recorder PC."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pytest


@pytest.mark.skipif(os.name=='nt' or os.environ.get('VALAB_EXECUTION')!='server',reason='Requires configured isolated server runner')
def test_actual_temp_and_dependency_cache_locations():
    import torch
    from valorant_lab.resources import root
    temp=Path(tempfile.gettempdir()).resolve()
    assert temp.is_relative_to(root('tmp')) and temp != root('tmp')
    canary=temp/'tiny-cache-canary.pth';torch.save({'x':torch.tensor([17])},canary)
    loaded=torch.hub.load_state_dict_from_url(canary.as_uri(),progress=False,weights_only=True)
    assert loaded['x'].item()==17
    cached=Path(torch.hub.get_dir())/'checkpoints'/canary.name
    assert cached.is_relative_to(root('cache')) and cached.is_file()
    pip=Path(subprocess.check_output([sys.executable,'-m','pip','cache','dir'],text=True).strip())
    assert pip.is_relative_to(root('cache'))
    evidence={'tempfile_actual':str(temp),'torch_download_actual':str(cached),
              'torch_cached_bytes':cached.stat().st_size,'pip_reported_cache':str(pip),
              'pip_new_download':'not needed; no dependency download performed',
              'huggingface_installed':importlib.util.find_spec('huggingface_hub') is not None,
              'hf_actual_download':'not used by this learner; environment configured only'}
    target=root('run')/'landing-receipt.json';target.write_text(json.dumps(evidence,indent=2))
