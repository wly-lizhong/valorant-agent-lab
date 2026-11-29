"""Fixed worker allocation of compatible courses, with a frozen resume identity."""
from __future__ import annotations
import json
import math
from pathlib import Path
from .scenario import contract, digest, load_scenario


def allocate(weights, count):
    if type(count) is not int or count < len(weights) or not weights:
        raise ValueError('Use at least one environment per curriculum course')
    if any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError('Curriculum weights must be finite and positive')
    # Reserve one worker per course, then largest-remainder allocation. Actual
    # worker counts, not ideal weights, determine the sampled transition mix.
    quotas = [(count - len(weights)) * w / sum(weights) for w in weights]
    counts = [1 + math.floor(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda i: (-(quotas[i] % 1), i))
    for i in order[:count - sum(counts)]:
        counts[i] += 1
    return counts


def load_curriculum(path, count, reference):
    path = Path(path).resolve()
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    courses = value.get('courses', [])
    if value.get('schema') != 'valorant-curriculum-v1' or not 2 <= len(courses) <= 8:
        raise ValueError('Expected a versioned curriculum with 2–8 courses')
    counts = allocate([c.get('weight', 1) for c in courses], count)
    identities, assignments, ids = [], [], set()
    for item, workers in zip(courses, counts):
        name = item.get('id')
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError('Curriculum course IDs must be nonempty and unique')
        ids.add(name)
        scenario = (path.parent / item['scenario']).resolve()
        config = load_scenario(scenario)
        if contract(config) != contract(reference):
            raise ValueError('Curriculum changes the observation/action/task contract')
        identities.append({'id': name, 'scenario': config, 'scenario_hash': digest(config),
                           'weight': item.get('weight', 1), 'workers': workers})
        assignments.extend([scenario] * workers)
    identity = {'schema': value['schema'], 'allocation': 'fixed_workers_min_one_largest_remainder',
                'courses': identities, 'environments': count}
    return assignments, identity


def validate_resume_curriculum(parent, identity, config):
    if parent.get('curriculum') != identity:
        raise ValueError('Resume must preserve curriculum and worker allocation; use --init-policy for a new experiment')
    if identity is None and parent.get('scenario') != config:
        raise ValueError('Resume must preserve the training scenario; use --init-policy for a new experiment')
