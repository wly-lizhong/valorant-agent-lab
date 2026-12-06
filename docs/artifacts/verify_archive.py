"""Verify one trusted catalog entry; optionally extract to a NEW directory.

python verify_archive.py catalog.json navigation-e8.tar.gz --extract restored
Uses only the Python standard library; never executes a checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(catalog, archive, destination=None):
    rows = json.loads(Path(catalog).read_text(encoding='utf-8'))['assets']
    path = Path(archive)
    matches = [row for row in rows if row['asset'] == path.name]
    if len(matches) != 1:
        raise ValueError('Select exactly one catalog asset')
    row = matches[0]
    if path.stat().st_size != row['asset_bytes'] or sha256(path) != row['asset_sha256']:
        raise ValueError('Archive size/SHA-256 mismatch')
    with tarfile.open(path, 'r:gz') as tar:
        members = tar.getmembers()
        seen = set()
        for member in members:
            relative = PurePosixPath(member.name)
            if (not member.isfile() or relative.is_absolute() or '..' in relative.parts
                    or '\\' in member.name or ':' in member.name or member.name in seen):
                raise ValueError('Unsafe or duplicate archive member')
            seen.add(member.name)
        if sum(member.size for member in members) > 2 * 1024**3:
            raise ValueError('Unpacked asset exceeds this tool 2 GiB limit')
        if destination is not None:
            target = Path(destination)
            target.mkdir(parents=True, exist_ok=False)
            # Manual regular-file copy avoids tar links and special file semantics.
            for member in members:
                output = target.joinpath(*PurePosixPath(member.name).parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, output.open('xb') as sink:
                    shutil.copyfileobj(source, sink, length=1024 * 1024)
    return {'asset': path.name, 'sha256': row['asset_sha256'], 'regular_files': len(members)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog')
    parser.add_argument('archive')
    parser.add_argument('--extract')
    args = parser.parse_args()
    print(json.dumps(verify(args.catalog, args.archive, args.extract), indent=2))
