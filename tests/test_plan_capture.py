"""Tiny synthetic formal records; no model, engine or large local artifacts."""
import gzip
import json
from pathlib import Path
import pytest
from valorant_lab.dataset import write_json, sha256
from valorant_lab.plan_capture import (make_request, finalize_plan_clip, load_plan_clip,
    derive_pairs, observation_sequence, trials, audit_operation, ENGINE, VISUAL_REVISION)
from valorant_lab.source_capture import read_json
from test_source_capture import row, raw_manifest, clip as old_clip


def formal_clip(tmp_path, *, trial='T01', source='human', complete=True):
    directory = tmp_path/'plan-1234567890abcdef'; directory.mkdir()
    request = make_request(Path(__file__).parents[1], trial, recording_session='synthetic-test')
    write_json(directory/'request.json', request)
    rows = [row(i, yaw=1.2 if i == 1 else 0) for i in range(6)]
    for tick in rows[1]['ticks']: tick['keys'][0] = True
    for r in rows:
        r['before']['is_success'] = False
        r['after']['is_success'] = False
    rows[-1]['after']['is_success'] = complete
    raw = raw_manifest(len(rows), source)
    raw.update(engine=ENGINE, visual_revision=VISUAL_REVISION, engine_seed=request['engine_seed'],
               recording_purpose=request['purpose'], request_sha256=sha256(directory/'request.json'),
               scenario_file_sha256=request['scenario_file_sha256'],
               horizontal_fov=103., width=640, height=360, physics_hz=60, decision_hz_average=16,
               final=rows[-1]['after'])
    write_json(directory/'native.json', raw)
    (directory/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    for i in range(len(rows)):
        with gzip.open(directory/f'frame-{i:06d}.rgb.gz', 'wb') as f:
            f.write(bytes([i])*640*360*3)
    finalize_plan_clip(directory)
    return directory


def test_predeclared_formal_identity_and_forecast_alignment(tmp_path):
    path = formal_clip(tmp_path)
    meta, rows = load_plan_clip(path, require_accepted=True, for_learning=True)
    assert meta['source'] == 'human' and meta['train_eligible']
    labels = read_json(path/'labels.json')
    assert labels[0]['observation_index'] == 0 and labels[0]['target_index'] == 1
    assert labels[0]['label']['requested_angles'][0] == pytest.approx(1.2)
    assert labels[1]['label']['requested_angles'][0] == 0
    assert labels[-1]['label'] is None and not labels[-1]['paired']
    samples = list(observation_sequence(path))
    assert [s['rgb'][0, 0, 0] for s in samples] == list(range(6))
    assert [s['reset'] for s in samples] == [True, False, False, False, False, False]
    assert not any(k in samples[0] for k in ('before', 'after', 'position', 'enemy_states'))


def test_validation_is_exchangeable_but_never_train(tmp_path):
    path = formal_clip(tmp_path, trial='V01')
    meta, _ = load_plan_clip(path, require_accepted=True)
    assert not meta['train_eligible'] and meta['split'] == 'validation'
    with pytest.raises(ValueError, match='Only approved train'):
        load_plan_clip(path, for_learning=True)


def test_context_and_handoff_boundary_do_not_supply_expert_targets():
    rows = [row(i, role='replay_context' if i < 4 else 'human_correction') for i in range(7)]
    for r in rows[4:]: r['control_generation'] = 2
    pairs = derive_pairs(rows)
    assert all(not p['paired'] for p in pairs[:4])
    assert pairs[4]['paired'] and pairs[4]['label']['role'] == 'human_correction'
    assert all(pairs[4]['label']['angle_mask'])
    assert pairs[4]['observation_index'] == 4 and pairs[4]['target_index'] == 5


@pytest.mark.parametrize('fault', ['request', 'labels', 'raw', 'scenario', 'frame'])
def test_integrity_checked_even_when_manifest_hashes_are_updated(tmp_path, fault):
    path = formal_clip(tmp_path)
    meta = read_json(path/'capture.json')
    name = {'request': 'request.json', 'labels': 'labels.json', 'raw': 'native.json', 'scenario': 'native.json', 'frame': 'frame-000000.rgb.gz'}[fault]
    if fault == 'request':
        request = read_json(path/name); request['recording_session'] = 'relabelled'; write_json(path/name, request)
    elif fault == 'labels':
        labels = read_json(path/name); labels[0]['target_index'] = 0; write_json(path/name, labels)
    elif fault == 'raw':
        native = read_json(path/name); native['recording_purpose'] = 'technical_qa'; write_json(path/name, native)
    elif fault == 'scenario':
        native = read_json(path/name); native['scenario_file_sha256'] = '0'*64; write_json(path/name, native)
    else:
        with gzip.open(path/name, 'wb') as f: f.write(b'bad')
    meta['files'][name] = sha256(path/name); write_json(path/'capture.json', meta)
    with pytest.raises(ValueError): load_plan_clip(path, for_learning=True)


def test_old_qa_rejected_without_reinterpreting_and_still_readable(tmp_path):
    from valorant_lab.source_capture import load_clip
    path = old_clip(tmp_path)
    load_clip(path, require_accepted=True)
    with pytest.raises(ValueError, match='QA/old'):
        load_plan_clip(path, for_learning=True)
    # An engine-issued declaration is necessary even if a caller invents v2 metadata.
    new = tmp_path/'plan-1111111111111111'; new.mkdir()
    request = make_request(Path(__file__).parents[1], 'T01')
    write_json(new/'request.json', request)
    write_json(new/'native.json', read_json(path/'native.json'))
    with pytest.raises(ValueError, match='technical QA cannot be promoted'):
        finalize_plan_clip(new)


@pytest.mark.parametrize('source,complete', [('script_test', True), ('human', False)])
def test_script_or_failed_task_is_retained_but_not_learning(tmp_path, source, complete):
    path = formal_clip(tmp_path, source=source, complete=complete)
    meta, _ = load_plan_clip(path)
    assert not meta['accepted'] and not meta['train_eligible']
    with pytest.raises(ValueError, match='failed task/input quality'):
        load_plan_clip(path, for_learning=True)


def test_plan_exchange_roundtrip_is_distinct_from_technical_kind(tmp_path, monkeypatch):
    from valorant_lab import exchange
    monkeypatch.setattr(exchange, 'preflight', lambda *a, **kw: None)
    inp = tmp_path/'input'; inp.mkdir(); path = formal_clip(inp)
    archive = exchange.pack(inp, 'source-plans', tmp_path/'formal.zip')
    assert exchange.unpack(archive, tmp_path/'output', 'source-plans')['imported'] == 1
    assert exchange.unpack(archive, tmp_path/'output', 'source-plans')['skipped'] == 1
    load_plan_clip(tmp_path/'output'/path.name, for_learning=True)
    with pytest.raises(ValueError): exchange.unpack(archive, tmp_path/'qa', 'source-clips')
    with pytest.raises(ValueError): exchange.validate_item(path, 'source-clips')


def test_starter_set_has_eight_train_four_validation_and_frozen_seeds():
    items = trials()
    assert len(items) == 12
    assert sum(x['split'] == 'train' for x in items.values()) == 8
    assert sum(x['split'] == 'validation' for x in items.values()) == 4
    assert len({x['engine_seed'] for x in items.values()}) == 12
    for trial in items:
        assert make_request(Path(__file__).parents[1], trial)['task'] == items[trial]['task']


def test_audit_requires_stopping_fire_then_resuming_movement():
    rows = [row(i) for i in range(12)]
    for i, r in enumerate(rows):
        for t in r['ticks']:
            t['keys'][0] = i == 1 or i >= 4
            t['keys'][6] = i == 3
        for k in ('shots', 'hits', 'kills'):
            r['before'][k] = int(i > 3); r['after'][k] = int(i >= 3)
        r['before']['is_success'] = False; r['after']['is_success'] = i == 11
    raw = raw_manifest(len(rows)); raw['final'] = rows[-1]['after']
    request = make_request(Path(__file__).parents[1], 'T02')
    assert not audit_operation(raw, rows, request)['issues']
    for r in rows[4:]:
        for t in r['ticks']: t['keys'][6] = True
    audit = audit_operation(raw, rows, request)
    assert {'post_kill_movement_missing', 'post_kill_fire_not_released', 'sustained_firing_while_moving'}.issubset(audit['issues'])
