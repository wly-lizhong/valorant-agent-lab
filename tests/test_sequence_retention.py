"""Small fixtures cover retention masks, state ownership and bounded resume."""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from valorant_lab.sequence.retention import recurrent_retention_chunk, check_train_sources
from valorant_lab.sequence.contract import NOOP, ACTION_SIZES


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = torch.nn.Linear(1, 1)
        self.decoder = torch.nn.ModuleList([torch.nn.Linear(1, n) for n in ACTION_SIZES])
        self.vision = torch.nn.Linear(1, 1)
        self.architecture = {'fixture': 'retention-tiny'}
        self.visual_trainable = False
        self.vision.requires_grad_(False)

    def set_visual_trainable(self, flag):
        self.visual_trainable = flag
        self.vision.requires_grad_(flag)

    def forward(self, frames, previous_actions, *, state=None, valid=None, reset=None, encoded=False, labels=None):
        b, t = frames.shape[:2]
        h = torch.zeros(b, 1, device=frames.device) if state is None else state[0]
        logits = [[] for _ in ACTION_SIZES]
        for i in range(t):
            keep = (~(reset[:, i] & valid[:, i]))[:, None]
            h = h * keep
            next_h = torch.tanh(self.memory(frames[:, i]) + .4 * h)
            h = torch.where(valid[:, i, None], next_h, h)
            for values, head in zip(logits, self.decoder):
                values.append(head(h))
        logits = [torch.stack(v, 1) for v in logits]
        return SimpleNamespace(logits=logits, actions=torch.stack([v.argmax(-1) for v in logits], -1), state=(h, h * 2))


def fixture_batch():
    return dict(frames=torch.randn(3, 5, 1, requires_grad=True),
                previous_actions=torch.tensor(NOOP).repeat(3, 5, 1),
                actions=torch.tensor(NOOP).repeat(3, 5, 1),
                valid=torch.tensor([[1,1,1,1,1],[1,1,1,1,0],[0,0,0,0,0]],dtype=torch.bool),
                expert=torch.tensor([[0,0,1,1,1],[1,1,1,1,0],[0,0,0,0,0]],dtype=torch.bool),
                reset=torch.tensor([[1,0,0,0,0]]*3,dtype=torch.bool))


@pytest.mark.parametrize('expert_weight', [0., 1.])
def test_teacher_has_no_gradient_and_prefix_padding_have_no_loss_gradient(expert_weight):
    torch.manual_seed(90)
    student, teacher = TinyPolicy(), TinyPolicy()
    data = fixture_batch()
    loss, state, teacher_state, count = recurrent_retention_chunk(student, teacher, data, expert_weight=expert_weight)
    assert count == 7 and loss > 0
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters())
    assert data['frames'].grad[0,:2].abs().sum() == 0
    assert data['frames'].grad[1,4].abs().sum() == 0
    assert data['frames'].grad[2].abs().sum() == 0
    assert data['frames'].grad[0,2:].abs().sum() > 0
    assert all(not x.requires_grad for x in (*state, *teacher_state))


def test_mixed_boundaries_match_individual_rows_and_identical_policies_have_zero_kl():
    torch.manual_seed(91)
    student, teacher = TinyPolicy(), TinyPolicy()
    data = fixture_batch()
    loss, state, old, count = recurrent_retention_chunk(student, teacher, data)
    terms = []
    for row in range(3):
        part = {k: v[row:row+1] for k,v in data.items()}
        value, after, target_after, n = recurrent_retention_chunk(student, teacher, part)
        for i in range(2):
            torch.testing.assert_close(after[i],state[i][row:row+1])
            torch.testing.assert_close(target_after[i],old[i][row:row+1])
        if n: terms.append(value*n/count)
    torch.testing.assert_close(loss,sum(terms))
    value, _, _, _ = recurrent_retention_chunk(student,copy.deepcopy(student),data)
    assert abs(value.item()) < 1e-6


def test_no_overlap_or_nontrain_source_can_supply_retention_targets():
    a=dict(id='new',split='train',source_fingerprint='new-fingerprint')
    b=dict(id='old',split='train',source_fingerprint='old-fingerprint')
    check_train_sources([a],[b])
    for bad in [dict(b,id=a['id']),dict(b,source_fingerprint=a['source_fingerprint']),dict(b,split='validation'),dict(b,split='dev')]:
        with pytest.raises(ValueError):check_train_sources([a],[bad])
    with pytest.raises(ValueError):check_train_sources([dict(a,split='validation')],[b])


@pytest.mark.parametrize('expert_weight', [0., 1.])
@pytest.mark.parametrize('minimum_frames', [0, 4])
def test_retention_resume_keeps_both_memories_cursors_budget_and_parent(tmp_path,monkeypatch,expert_weight,minimum_frames):
    import dataclasses
    from test_takeover_dataset import record
    from valorant_lab.scenario import load_scenario
    from valorant_lab.dataset import sha256
    from valorant_lab.sequence.data import build_shards
    from valorant_lab.sequence import training, cache
    torch.manual_seed(95);torch.set_num_threads(1)
    initial=TinyPolicy()
    cfg=training.TrainConfig(chunk_length=4,max_updates=3,max_epochs=5,max_expert_frames=9,
                             checkpoint_interval=99,validation_interval=99,max_seconds=60,
                             min_expert_frames_per_update=minimum_frames)
    parent=tmp_path/'parent.pt';parent.write_bytes(b'fixture parent bytes are immutable');identity=sha256(parent)
    monkeypatch.setattr(training,'load_policy',lambda *a:(copy.deepcopy(initial),dict(config=dataclasses.asdict(cfg),frozen_identity='fixture',progress={'updates':713})))
    class TinyCache:
        def __init__(self,directory,data,model):self.manifest={'identity_sha256':data.manifest['identity_sha256']}
        def chunk(self,item):return item['frames'].astype(np.float32).mean(axis=(1,2,3))[:,None]/255
    monkeypatch.setattr(training,'FeatureCache',TinyCache);monkeypatch.setattr(cache,'FeatureCache',TinyCache)
    scenario=load_scenario(Path(__file__).parents[1]/'configs/lotus_movement_combat.json');scenario.update(width=64,height=64)
    record(tmp_path/'correction-raw',scenario,seed=42,human_steps=3)
    record(tmp_path/'old-raw',scenario,seed=43,human_steps=8)
    record(tmp_path/'old-raw',scenario,seed=44,human_steps=9)
    build_shards([tmp_path/'correction-raw'],tmp_path/'correction')
    build_shards([tmp_path/'old-raw'],tmp_path/'old')
    options=dict(dataset=str(tmp_path/'old'),features='fixture',weight=1.,batch_size=2)
    if expert_weight: options['expert_weight'] = expert_weight
    common=dict(features='fixture',parent_checkpoint=parent,parent_sha256=identity,retention_options=options)
    whole=training.train(tmp_path/'correction','unused',tmp_path/'whole',cfg,**common)
    pause=training.train(tmp_path/'correction','unused',tmp_path/'split',cfg,stop_after_updates=1,**common)
    checkpoint=tmp_path/'split'/pause['checkpoint']['file'];before=sha256(checkpoint)
    resumed=training.train(tmp_path/'correction','unused',tmp_path/'split',cfg,resume=checkpoint,**common)
    assert resumed['deadline']==pause['deadline'] and resumed['updates']==whole['updates']==3
    assert resumed['expert_frames']==whole['expert_frames']<=9
    assert resumed['retention_expert_context_frames']==whole['retention_expert_context_frames']
    assert sha256(parent)==identity and sha256(checkpoint)==before
    x=torch.load(tmp_path/'whole'/whole['checkpoint']['file'],weights_only=True)
    y=torch.load(tmp_path/'split'/resumed['checkpoint']['file'],weights_only=True)
    for k in x['model']:torch.testing.assert_close(x['model'][k],y['model'][k],rtol=0,atol=0)
    assert x['retention_state']['progress']==y['retention_state']['progress']
    if expert_weight:
        assert x['retention_state']['progress']['expert_labels_presented'] == resumed['retention_expert_context_frames']
        assert x['retention_state']['identity']['expert_weight'] == expert_weight
    else:
        assert 'expert_labels_presented' not in x['retention_state']['progress']
        assert 'expert_weight' not in x['retention_state']['identity']
    for key in ('state','teacher_state'):
        if x['retention_state'][key] is not None:
            for v,w in zip(x['retention_state'][key],y['retention_state'][key]):torch.testing.assert_close(v,w,rtol=0,atol=0)
    with pytest.raises(ValueError,match='Resume inputs'):
        training.train(tmp_path/'correction','unused',tmp_path/'split',cfg,resume=checkpoint,**dict(common,retention_options=dict(options,weight=2.)))
    with pytest.raises(ValueError,match='Resume inputs'):
        training.train(tmp_path/'correction','unused',tmp_path/'split',cfg,resume=checkpoint,
                       **dict(common,retention_options=dict(options,expert_weight=1.-expert_weight)))


def test_human_ce_changes_only_expert_targets_and_zero_option_is_exact():
    torch.manual_seed(193)
    student = TinyPolicy(); teacher = copy.deepcopy(student)
    data = fixture_batch()
    base, _, _, n = recurrent_retention_chunk(student, teacher, data)
    zero, _, _, n0 = recurrent_retention_chunk(student, teacher, data, expert_weight=0.)
    assert torch.equal(base, zero) and n == n0 == 7
    supervised, _, _, _ = recurrent_retention_chunk(student, teacher, data, expert_weight=1.)
    mask=data['expert'] & data['valid']
    out=student(data['frames'],data['previous_actions'],valid=data['valid'],reset=data['reset'])
    expected=torch.stack([torch.nn.functional.cross_entropy(x[mask],data['actions'][...,i][mask])
                          for i,x in enumerate(out.logits)]).mean()
    torch.testing.assert_close(supervised,expected,rtol=1e-5,atol=1e-6)
    ignored={k:v.detach().clone() for k,v in data.items()}
    ignored['actions'][...,0][~mask] = 2
    ignored_value,_,_,_=recurrent_retention_chunk(student,teacher,ignored,expert_weight=1.)
    torch.testing.assert_close(ignored_value,supervised)
    changed={k:v.detach().clone() for k,v in data.items()}
    changed['actions'][...,0][mask] = 2
    new_value,_,_,_=recurrent_retention_chunk(student,teacher,changed,expert_weight=1.)
    assert abs(float(new_value-supervised)) > 1e-4
