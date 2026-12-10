"""Opt-in probabilistic look decoding has causal heads and isolated randomness."""
import copy
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from test_sequence_policy import model
from valorant_lab.sequence.policy import ActionDecoder
from valorant_lab.sequence.contract import NOOP, ACTION_SIZES
from valorant_lab.sequence.diagnostic_batch import BatchedSequenceActor


def test_sampled_look_is_used_by_later_fire_head():
    decoder = ActionDecoder(32).eval()
    with torch.no_grad():
        for p in decoder.parameters():
            p.zero_()
        decoder.current[3].weight[:, 0] = torch.arange(9)
        decoder.heads[6].weight[1, 128 + 3 * 8] = 1.
    memory = torch.zeros(2, 2, 4, 4); previous = torch.tensor(NOOP).repeat(2, 1)
    logits, actions = decoder(memory, previous, torch.zeros(2, dtype=torch.long),
                              look_uniforms=torch.tensor([[0., 0.5], [0.999, 0.5]]))
    assert actions[:, 3].tolist() == [0, 8]
    assert actions[:, 4].tolist() == [4, 4]
    assert logits[6][:, 1].tolist() == [0., 8.]
    assert actions[:, 6].tolist() == [0, 1]
    for i, n in enumerate(ACTION_SIZES):
        assert (actions[:, i] >= 0).all() and (actions[:, i] < n).all()


@pytest.mark.parametrize("uniforms", [[[1., 0.]], [[-0.1, 0.]], [[float("nan"), 0.]], [[0.]]])
def test_invalid_draws_rejected(uniforms):
    decoder = ActionDecoder(32)
    with pytest.raises(ValueError):
        decoder(torch.zeros(1, 2, 4, 4), torch.tensor(NOOP)[None], torch.zeros(1, dtype=torch.long),
                look_uniforms=torch.tensor(uniforms))


def test_sampling_cannot_consume_expert_current_labels():
    decoder = ActionDecoder(32)
    with pytest.raises(ValueError):
        decoder(torch.zeros(1, 2, 4, 4), torch.tensor(NOOP)[None], torch.zeros(1, dtype=torch.long),
                labels=torch.tensor(NOOP)[None], look_uniforms=torch.zeros(1, 2))


def test_default_actor_is_identical_to_policy_without_rng(model):
    frame = np.zeros((150, 280, 3), np.uint8)
    actor = BatchedSequenceActor(model, "cpu"); actor.reset(0)
    before = torch.get_rng_state().clone()
    chosen, probabilities = actor.act([0], [frame])
    # Match the legacy actor's memory layout and inference mode as well as its
    # values; comparing a different CPU kernel/layout is not a parity test.
    with torch.inference_mode():
        pixels = torch.from_numpy(np.stack([frame])).permute(0, 3, 1, 2)[:, None]
        previous = torch.from_numpy(np.stack([np.asarray(NOOP, dtype=np.int64)]))[:, None]
        state = tuple(torch.cat([torch.zeros(1, 256, 8, 16)], 0) for _ in range(2))
        expected = model(pixels, previous, state=state)
    np.testing.assert_array_equal(chosen, expected.actions[:, 0].numpy())
    assert torch.equal(before, torch.get_rng_state())
    for a, b in zip(actor.states[0], expected.state):
        assert torch.equal(a, b)


def test_per_episode_rng_is_order_independent_resettable_and_acknowledged(model):
    frame = np.zeros((150, 280, 3), np.uint8)
    a = BatchedSequenceActor(model, "cpu", look_sampling_seed=91)
    b = BatchedSequenceActor(copy.deepcopy(model), "cpu", look_sampling_seed=91)
    for actor in (a, b):
        actor.reset(0, sampling_key=100); actor.reset(1, sampling_key=101)
    first = None
    for i in range(3):
        left, _ = a.act([0, 1], [frame, frame]); right, _ = b.act([1, 0], [frame, frame])
        np.testing.assert_array_equal(left, right[::-1])
        if i == 0: first = left[0].copy()
        with pytest.raises(ValueError): a.act([0], [frame])
        for slot in (0, 1):
            a.acknowledge(slot, left[slot]); b.acknowledge(slot, right[1 - slot])
    a.reset(0, sampling_key=100)
    reset, _ = a.act([0], [frame]); np.testing.assert_array_equal(reset[0], first)
    assert not a.pending.intersection({1})


def test_active_first_uses_marginal_probability_and_selected_head_condition():
    decoder = ActionDecoder(32).eval()
    with torch.no_grad():
        for p in decoder.parameters(): p.zero_()
        decoder.heads[3].bias.copy_(torch.tensor([.001,.02,.04,.35,.49,.06,.02,.018,.001]).log())
        decoder.heads[4].bias.copy_(torch.tensor([.001]*4+[.992]+[.001]*4).log())
        decoder.current[3].weight[:, 0] = torch.arange(9)
        decoder.heads[6].weight[1, 128 + 3 * 8] = 1.
    memory = torch.zeros(1, 2, 4, 4); previous = torch.tensor(NOOP)[None]; goal = torch.zeros(1, dtype=torch.long)
    before = torch.get_rng_state().clone()
    plain, old = decoder(memory, previous, goal)
    logits, selected = decoder(memory, previous, goal, look_active_first=True)
    assert old[0, 3] == 4 and selected[0, 3] == 3 and selected[0, 4] == 4
    assert logits[6][0, 1] == 3 and plain[6][0, 1] == 4
    assert torch.equal(before, torch.get_rng_state())
    with torch.no_grad(): decoder.heads[3].bias[4] += 1.
    _, selected = decoder(memory, previous, goal, look_active_first=True)
    assert selected[0, 3] == 4
    with pytest.raises(ValueError): decoder(memory, previous, goal, labels=previous, look_active_first=True)
    with pytest.raises(ValueError): decoder(memory, previous, goal, look_uniforms=torch.zeros(1, 2), look_active_first=True)
