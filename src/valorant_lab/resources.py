"""Process-scoped storage, bounded local intermediates, no automatic data eviction."""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

GIB = 1024 ** 3
LOCAL_BUDGET = 2 * GIB


def root(kind, project=None):
    if kind not in ('data', 'run', 'cache', 'tmp'):
        raise ValueError('Unknown resource root')
    # Keep bootstrap/download preflight usable before NumPy/Gym/Torch exist.
    base = Path(project or Path(__file__).resolve().parents[2])
    defaults = {'data': base/'runs/recordings', 'run': base/'runs',
                'cache': base/'.cache/managed', 'tmp': base/'.cache/managed/tmp'}
    return Path(os.environ.get(f'VALAB_{kind.upper()}_ROOT', defaults[kind])).resolve()


def tree_bytes(directory):
    """Do not traverse links/junctions or assume apparent size is freed disk space."""
    total = 0
    if os.name == 'nt':
        # Roslyn analyzer caches can exceed MAX_PATH even in a valid build.
        # Count them, rather than silently skipping them or failing preflight.
        directory = os.path.abspath(directory)
        if not directory.startswith('\\\\?\\'):
            directory = ('\\\\?\\UNC\\'+directory[2:] if directory.startswith('\\\\')
                         else '\\\\?\\'+directory)
    if not Path(directory).exists(): return total
    for parent, dirs, files in os.walk(directory, followlinks=False):
        dirs[:] = [n for n in dirs if not Path(parent, n).is_symlink()
                   and not (hasattr(os.path, 'isjunction') and os.path.isjunction(Path(parent, n)))]
        for name in files:
            path = Path(parent, name)
            if not path.is_symlink(): total += path.stat().st_size
    return total


def preflight(path, additional_bytes, *, temporary=True, occupied_bytes=None):
    if type(additional_bytes) is not int or additional_bytes < 0:
        raise ValueError('Expected peak size must be known and nonnegative')
    path = Path(path).resolve()
    ancestor = path
    while not ancestor.exists(): ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    if additional_bytes + GIB > free:
        raise ValueError('Insufficient disk headroom: move heavy work to the server or reduce this batch')
    local = os.name == 'nt' or os.environ.get('VALAB_EXECUTION') != 'server'
    if temporary and local:
        budget = int(os.environ.get('VALAB_LOCAL_CACHE_BUDGET_BYTES', LOCAL_BUDGET))
        if budget <= 0: raise ValueError('Invalid local cache budget')
        used = tree_bytes(root('cache')) if occupied_bytes is None else occupied_bytes
        if used + additional_bytes > budget:
            raise ValueError('Local temporary/return cache peak exceeds budget (default 2 GiB); use server or a smaller batch')
    return {'expected_additional_bytes': additional_bytes, 'free_bytes': free, 'local': local}


def process_environment(*, server=False):
    """Build a child environment. Never mutate user/global environment variables."""
    if server and os.name == 'nt': raise ValueError('Heavy server work cannot run on Windows')
    if server and any(not os.environ.get(f'VALAB_{k}_ROOT') for k in ('DATA','RUN','CACHE','TMP')):
        raise ValueError('Configure all four VALAB roots after checking server mounts')
    env = os.environ.copy()
    env['VALAB_EXECUTION'] = 'server' if server else 'local'
    for kind in ('data','run','cache','tmp'):
        directory = root(kind); directory.mkdir(parents=True, exist_ok=True)
        env[f'VALAB_{kind.upper()}_ROOT'] = str(directory)
    cache = root('cache')
    for key, suffix in {'TORCH_HOME':'torch', 'HF_HOME':'huggingface',
                        'HF_HUB_CACHE':'huggingface/hub', 'HF_DATASETS_CACHE':'huggingface/datasets',
                        'PIP_CACHE_DIR':'pip', 'XDG_CACHE_HOME':'xdg'}.items():
        directory = cache/suffix; directory.mkdir(parents=True, exist_ok=True); env[key] = str(directory)
    for key in ('TMPDIR','TEMP','TMP'): env[key] = str(root('tmp'))
    return env


@contextlib.contextmanager
def temporary_workspace(label, expected_peak_bytes):
    """Only delete this new workspace after success. Originals are never eligible."""
    if not label.replace('-', '').isalnum(): raise ValueError('Invalid workspace label')
    base = root('cache')/'exchange'; base.mkdir(parents=True, exist_ok=True)
    preflight(base, expected_peak_bytes)
    path = Path(tempfile.mkdtemp(prefix=label+'-', dir=base))
    try:
        yield path
    except BaseException:
        # Partial downloads are useful for diagnosis; the next preflight counts them.
        raise
    else:
        shutil.rmtree(path)


def collect_small_artifacts(source, output, names, *, max_file_bytes=20*1024**2):
    """Explicit small outputs only. No recursive checkpoint/feature/video download."""
    source, output = Path(source).resolve(), Path(output)
    if output.exists(): raise FileExistsError(output)
    selected = []
    for name in names:
        relative = Path(name); file = source/relative
        if (relative.is_absolute() or '..' in relative.parts or file.is_symlink()
                or not file.resolve().is_relative_to(source) or not file.is_file()
                or file.suffix.lower() not in ('.json','.txt','.csv','.png','.webp','.svg')):
            raise ValueError('Select explicit summary/plot/compressed replay files, not models or raw data')
        if file.stat().st_size > max_file_bytes: raise ValueError('Artifact exceeds small-file limit')
        selected.append((file,relative))
    preflight(output, sum(p.stat().st_size for p,_ in selected))
    output.mkdir(parents=True)
    manifest = []
    for file,relative in selected:
        dst=output/relative; dst.parent.mkdir(parents=True,exist_ok=True)
        partial=dst.with_name(dst.name+'.partial'); shutil.copyfile(file,partial)
        def checksum(path):
            h=hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda:handle.read(1024**2),b''): h.update(block)
            return h.hexdigest()
        original=checksum(file); copied=checksum(partial)
        if original != copied: raise ValueError('Artifact changed while collecting')
        partial.replace(dst)
        manifest.append({'file':relative.as_posix(),'size':dst.stat().st_size,'sha256':copied})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest
