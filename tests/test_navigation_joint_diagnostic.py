import itertools
import torch
from torch import nn
from valorant_lab.navigation.joint_diagnostic import enumerate_joint


def test_joint_scores_match_exhaustive_conditionals_and_can_differ_from_greedy():
    heads = nn.ModuleList([nn.Linear(1, 2), nn.Linear(3, 2)])
    embeddings = nn.ModuleList([nn.Embedding(2, 2), nn.Embedding(2, 2)])
    with torch.no_grad():
        embeddings[0].weight.copy_(torch.eye(2))
        heads[0].weight.zero_(); heads[0].bias.copy_(torch.tensor([.55, .45]).log())
        heads[1].weight.zero_(); heads[1].bias.zero_()
        heads[1].weight[0, 2] = 5.
    z = torch.zeros(2, 1)
    choices, scores, _ = enumerate_joint(heads, embeddings, z)
    assert torch.allclose(scores.exp().sum(-1), torch.ones(2))
    for k, (a, b) in enumerate(itertools.product(range(2), repeat=2)):
        expected = heads[0](z).log_softmax(-1)[:, a]
        expected += heads[1](torch.cat([z, embeddings[0](torch.full((2,), a))], -1)).log_softmax(-1)[:, b]
        assert torch.allclose(scores[:, k], expected)
    assert heads[0](z).argmax(-1).tolist() == [0, 0]
    assert choices[scores.argmax(-1)].tolist() == [[1, 0], [1, 0]]


def test_diagnostic_does_not_mutate_parameters_or_fused_input():
    torch.manual_seed(71)
    heads = nn.ModuleList([nn.Linear(4, 3), nn.Linear(6, 9)])
    embeddings = nn.ModuleList([nn.Embedding(3, 2), nn.Embedding(9, 2)])
    z = torch.randn(3, 4); saved = z.clone()
    before = {k: v.clone() for k, v in heads.state_dict().items()}
    with torch.inference_mode():
        choices, scores, _ = enumerate_joint(heads, embeddings, z)
    assert choices.shape == (27, 2)
    assert torch.allclose(scores.exp().sum(-1), torch.ones(3), atol=1e-6)
    assert torch.equal(z, saved)
    assert all(torch.equal(v, heads.state_dict()[k]) for k, v in before.items())
