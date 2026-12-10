"""Derive experiment data identity from approved receipts, before GPU work."""
import re
from ..scenario import digest

_SHA256 = re.compile(r'[0-9a-f]{64}\Z')


def approved_training_identity(admission, old_manifest, new_manifest, *, parent_sha256):
    """Validate both whole manifests first; return only approved train identities.

    This supplements, never replaces, SequenceDataset's raw file verification.
    It neither changes splits nor accepts a new hash just because a file exists.
    """
    identities = []
    for key in ('parent_sha256', 'old_dataset', 'new_dataset'):
        value = admission.get(key)
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(f'Invalid approved SHA256: {key}')
    if admission['parent_sha256'] != parent_sha256:
        raise ValueError('Parent differs from approved admission')
    train_groups = []
    for role, manifest in [('old_dataset',old_manifest),('new_dataset',new_manifest)]:
        actual = manifest.get('identity_sha256')
        if (actual != admission[role]
                or digest({k:v for k,v in manifest.items() if k!='identity_sha256'}) != actual):
            raise ValueError(f'Dataset differs from approved receipt: {role}')
        rows = manifest['episodes']
        if any(row.get('split') not in ('train','validation') for row in rows):
            raise ValueError('Development and final test are not learning sources')
        ids = [row['id'] for row in rows if row['split']=='train']
        if not ids or len(ids)!=len(set(ids)):
            raise ValueError('Empty or duplicated train identities')
        identities.append(actual);train_groups.append(ids)
    expected_new = admission.get('train_ids', [])
    if len(expected_new)!=len(set(expected_new)) or set(train_groups[1])!=set(expected_new):
        raise ValueError('New train episodes differ from approved episode list')
    all_ids = train_groups[0]+train_groups[1]
    if len(all_ids)!=len(set(all_ids)) or len(all_ids)!=admission.get('train_count'):
        raise ValueError('Combined approved train count/identity mismatch')
    return {'parent_sha256':parent_sha256,'dataset_identities':identities,
            'train_ids':all_ids,'train_count':len(all_ids),
            'new_train_ids':train_groups[1],
            'rule':'Approved train only; validation remains excluded; raw file hashes still required'}
