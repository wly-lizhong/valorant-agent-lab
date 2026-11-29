import hashlib
import json
import zipfile
import numpy as np
import pytest
from valorant_lab import exchange
from valorant_lab.corrections import enqueue_failure, load_case
from valorant_lab.dataset import EpisodeWriter, load_episodes, split_seed, validate_seed_split, write_json, sha256
from valorant_lab.env import ROOT
from valorant_lab.native_capture import record_native
from valorant_lab.scenario import load_scenario, noop


@pytest.fixture
def config():
    return load_scenario(ROOT / 'configs/lotus_route.json')


@pytest.mark.parametrize('split,seed', [('train', 100000), ('train', 200042),
    ('validation', 42), ('dev', 300000), ('test', 299999), ('train', True), ('train', 1.0)])
def test_partition_violation_fails_before_creating_recording(tmp_path, config, split, seed):
    with pytest.raises(ValueError):
        EpisodeWriter(tmp_path, config, seed, split=split)
    assert not list(tmp_path.iterdir())


def test_all_partitions_have_exact_nonoverlapping_boundaries():
    for split in ('train', 'validation', 'dev', 'test'):
        for index in (0, 99999):
            validate_seed_split(split, split_seed(split, index))
    with pytest.raises(ValueError):
        split_seed('train', True)


def test_manually_relabelled_episode_cannot_reach_learning(tmp_path, config):
    writer = EpisodeWriter(tmp_path, config, 100042, split='validation')
    writer.append(np.zeros((144, 256, 3), np.uint8), noop(config), before={}, after={}, timing={})
    writer.finish({'is_success': True}, accepted=True)
    meta = writer.manifest.copy()
    meta['split'] = 'train'
    write_json(writer.directory / 'episode.json', meta)
    with pytest.raises(ValueError, match='Seed partition'):
        load_episodes(tmp_path, config)


def test_legacy_development_tasks_are_archived_without_relabelling(tmp_path, config):
    path = enqueue_failure(tmp_path / 'source', config, 42, [{'step': 4}],
                           np.zeros((144, 256, 3), np.uint8), split='train', model_hash='test')
    archive = exchange.pack(tmp_path / 'source', 'tasks', tmp_path / 'tasks.valab.zip')
    with zipfile.ZipFile(archive) as z:
        files = {name: z.read(name) for name in z.namelist()}
    case_name = 'items/' + path.parent.name + '/case.json'
    old = json.loads(files[case_name])
    old.update(schema='valorant-correction-v1', split='dev', engine_seed=200042)
    old.pop('origin_split'); old.pop('purpose')
    files[case_name] = json.dumps(old).encode()
    manifest = json.loads(files['bundle.json'])
    for entry in manifest['files']:
        if entry['path'] == case_name:
            entry.update(size=len(files[case_name]), sha256=hashlib.sha256(files[case_name]).hexdigest())
    files['bundle.json'] = json.dumps(manifest).encode()
    with zipfile.ZipFile(archive, 'w') as z:
        for name, data in files.items():
            z.writestr(name, data)
    archive.with_suffix('.zip.sha256').write_text(sha256(archive))
    destination = tmp_path / 'queue'
    result = exchange.unpack(archive, destination, 'tasks')
    assert result == {'kind': 'tasks', 'imported': 0, 'skipped': 0, 'archived': 1}
    archived = destination / '.development-archive' / path.parent.name / 'case.json'
    assert json.loads(archived.read_text()) == old
    assert not list(destination.glob('*/case.json'))
    assert load_case(archived, allow_legacy_readonly=True)['engine_seed'] == 200042
    with pytest.raises(ValueError):
        record_native(scenario=None, case=archived, root=tmp_path)
    assert not (tmp_path / 'runs').exists()
    assert exchange.unpack(archive, destination, 'tasks')['skipped'] == 1


def test_development_queue_rejected_before_torch_or_engine(tmp_path):
    from types import SimpleNamespace
    from valorant_lab.evaluation import evaluate
    with pytest.raises(ValueError, match='--split train'):
        evaluate(SimpleNamespace(queue=str(tmp_path), split='dev', case=None))
    assert not list(tmp_path.iterdir())
