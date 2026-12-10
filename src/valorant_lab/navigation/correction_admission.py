"""Explicit, append-only identities for repeated TRAIN correction collections."""
import json
from types import SimpleNamespace
from pathlib import Path
from .data import file_sha, verify_extension


def correction_identity(episode):
    keys = ('id', 'sha256', 'group_id', 'frames', 'expert_frames', 'source',
            'raw_sha256', 'source_context_sha256', 'source_model_sha256')
    return {key: episode.get(key) for key in keys}


def verify_correction_admission(data, path, expected_sha):
    """Never infer additions from a prefix or silently accept a larger dataset.

    The caller freezes this specification before learning. Every ancestry link
    retains old labels and groups; the final dataset loader validates real files
    and expert masks. Intermediate manifests are evidence, not alternate data.
    """
    path = Path(path)
    if file_sha(path) != expected_sha:
        raise ValueError('Correction admission identity mismatch')
    spec = json.loads(path.read_text(encoding='utf-8'))
    if spec.get('schema') != 'navigation-correction-admission-v1':
        raise ValueError('Unsupported correction admission')
    links = spec.get('ancestry', [])
    if not 2 <= len(links) <= 8:
        raise ValueError('Bounded explicit ancestry required')
    ancestors = []
    for link in links:
        p = Path(link['path'])
        if file_sha(p) != link['sha256']:
            raise ValueError('Correction ancestry identity mismatch')
        manifest = json.loads(p.read_text(encoding='utf-8'))
        ids = [e['id'] for e in manifest['episodes']]
        if len(ids) != len(set(ids)) or any(e['split'] != 'train' for e in manifest['episodes']):
            raise ValueError('Correction ancestry must contain unique TRAIN episodes')
        ancestors.append(SimpleNamespace(path=p, manifest=manifest))
    if file_sha(data.path) != links[-1]['sha256']:
        raise ValueError('Admission does not identify the loaded dataset')
    for before, after in zip(ancestors, ancestors[1:]):
        verify_extension(after, before)
    old_ids = {e['id'] for e in ancestors[0].manifest['episodes']}
    new = [(i, e) for i, e in enumerate(data.episodes) if e['id'] not in old_ids]
    expected = spec.get('corrections', [])
    if not expected or len({e['id'] for e in expected}) != len(expected):
        raise ValueError('Exact nonempty correction inventory required')
    actual = sorted((correction_identity(e) for _, e in new), key=lambda e: e['id'])
    if actual != sorted(expected, key=lambda e: e['id']):
        raise ValueError('Correction inventory changed or unlisted data added')
    if (len(data.episodes) != spec['total_episodes'] or len(old_ids) != spec['retained_episodes']
            or sum(e['expert_frames'] for _, e in new) != spec['correction_expert_frames']):
        raise ValueError('Correction supervision budget identity changed')
    for _, e in new:
        if (e.get('source') not in ('verified_rule_A', 'human_correction') or
                not e.get('raw_sha256') or not e.get('source_context_sha256') or
                not e.get('source_model_sha256') or not e['approved'] or
                not e['quality']['strict_success'] or e['quality']['false_arrival']):
            raise ValueError('Only admitted real-state correction suffixes accepted')
    return {i for i, _ in new}, {
        'admission_sha256': expected_sha, 'ancestry_sha256': [r['sha256'] for r in links],
        'retained_episodes': len(old_ids), 'correction_episodes': len(new),
        'correction_expert_frames': spec['correction_expert_frames'],
        'correction_source_groups': sorted({e['group_id'] for _, e in new}),
    }
