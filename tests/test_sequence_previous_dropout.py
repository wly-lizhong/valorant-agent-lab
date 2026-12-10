"""Training context regularization; runtime and expert supervision stay intact."""
import copy
import pytest
torch = pytest.importorskip("torch")
from valorant_lab.sequence.policy import ActionDecoder, NOOP
from valorant_lab.sequence.training import TrainConfig, _rng, _restore_rng


@pytest.mark.parametrize("value", [-.1, 1.1, float('nan'), float('inf'), True, '0.3'])
def test_invalid_probability(value):
    with pytest.raises(ValueError, match='dropout'):
        TrainConfig(previous_action_dropout=value).validate()
    with pytest.raises(ValueError, match='dropout'):
        ActionDecoder(4, previous_action_dropout=value)


def inputs(n=8):
    return torch.randn(n, 1, 2, 2), torch.tensor(NOOP).repeat(n, 1), torch.zeros(n, dtype=torch.long)


def test_default_and_eval_preserve_exact_outputs_rng_and_parameters():
    decoder = ActionDecoder(4)
    other = copy.deepcopy(decoder)
    other.previous_action_dropout = .3
    args = inputs()
    for mode in (False, True):
        decoder.train(mode)
        before = torch.get_rng_state().clone()
        expected = decoder(*args)
        assert torch.equal(before, torch.get_rng_state())
        # Mask is disabled in evaluation, even when the checkpoint enables it.
        other.eval()
        actual = other(*args)
        assert torch.equal(before, torch.get_rng_state())
        assert torch.equal(expected[1], actual[1])
        for a, b in zip(expected[0], actual[0]):
            assert torch.equal(a, b)
    assert decoder.state_dict().keys() == other.state_dict().keys()


def test_mask_is_whole_prior_only_without_rescaling_or_label_rewrite():
    torch.manual_seed(902)
    decoder = ActionDecoder(4, previous_action_dropout=.3).train()
    args = inputs(32)
    labels = args[1].clone()
    labels[:, 0] = 1
    old_previous, old_labels = args[1].clone(), labels.clone()
    expected_prior = torch.cat([e(args[1][:, i]) for i, e in enumerate(decoder.previous)], -1)
    context_inputs = []
    handle = decoder.context[0].register_forward_pre_hook(lambda _, x: context_inputs.append(x[0]))
    result = decoder(*args, labels=labels)
    handle.remove()
    context = context_inputs[0]
    masked = (context[:, 4:68] == 0).all(-1)
    assert masked.any() and (~masked).any()
    assert torch.equal(context[~masked, 4:68], expected_prior[~masked])
    assert torch.equal(context[:, :4], args[0].permute(0, 2, 3, 1).reshape(32, 4))
    assert torch.equal(context[:, 68:], decoder.goal(args[2]))
    assert torch.equal(args[1], old_previous) and torch.equal(labels, old_labels)
    assert torch.equal(result[1], labels)
    sum(x.square().mean() for x in result[0]).backward()
    assert decoder.context[0].weight.grad.abs().sum() > 0


def test_checkpoint_rng_restores_training_mask():
    torch.manual_seed(12)
    decoder = ActionDecoder(4, previous_action_dropout=.3).train()
    args = inputs()
    saved = _rng()
    expected = decoder(*args)
    torch.rand(123)
    _restore_rng(saved)
    actual = decoder(*args)
    assert torch.equal(expected[1], actual[1])
    for a, b in zip(expected[0], actual[0]):
        assert torch.equal(a, b)
