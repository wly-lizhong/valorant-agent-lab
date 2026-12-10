import pytest
import torch
from valorant_lab.navigation.local_residual import LocalHead, LocalStateActionResidual, support_digest


def test_isolated_center_does_not_expand_cluster_support():
    from valorant_lab.navigation.local_residual import support_radius
    assert support_radius(0., 10., 'nearest-center-v1') == 7.5
    assert support_radius(0., 10., 'cluster-cover-v2') == .08
    assert support_radius(.3, 10., 'cluster-cover-v2') == .6
    with pytest.raises(ValueError):
        support_radius(float('nan'), 0., 'cluster-cover-v2')


def test_zero_initialization_and_compact_support_after_learning():
    head = LocalHead(2, 2, 3)
    head.centers.copy_(torch.tensor([[0., 0.], [1., 1.]]))
    x = torch.tensor([[0., 0.], [.5, .5], [5., 5.]])
    assert torch.count_nonzero(head(x)) == 0
    with torch.no_grad():
        head.coefficients.weight.fill_(2)
    assert head(x)[0].min() > 0 and torch.count_nonzero(head(x)[-1]) == 0
    assert not list(head.named_parameters())[0][0].endswith('bias')


def test_support_boundary_and_only_coefficients_train():
    head = LocalHead(2, 1, 3)
    b = head.basis(torch.tensor([[0., 0.], [1., 1.], [1.001, 1.001]]))
    assert torch.equal(b[:, 0], torch.tensor([1., 0., 0.]))
    digest = support_digest(head)
    opt = torch.optim.AdamW(head.parameters(), lr=.03)
    torch.nn.functional.cross_entropy(head(torch.zeros(2, 2)), torch.ones(2, dtype=torch.long)).backward()
    opt.step()
    assert support_digest(head) == digest
    assert head.coefficients.weight.grad is not None
    assert [n for n, _ in head.named_parameters()] == ['coefficients.weight']


def test_invalid_support_rejected():
    with pytest.raises(ValueError):
        LocalHead(2, 65, 3)
    with pytest.raises(ValueError):
        LocalStateActionResidual([1, 2, 3])
    head = LocalHead(2, 1, 3)
    with pytest.raises(ValueError):
        head(torch.zeros(1, 3))
    head.radii.zero_()
    with pytest.raises(ValueError):
        support_digest(head)


def test_migration_and_support_tamper_roundtrip(monkeypatch, tmp_path):
    import copy
    import json
    from test_navigation_backward_residual import sources
    from valorant_lab.navigation.backward_residual import initialize_candidate as init_base, VERSION as BACKWARD
    from valorant_lab.navigation.local_residual import initialize_candidate, VERSION
    from valorant_lab.navigation.reference_retention import base_digest
    from valorant_lab.navigation.travel import frozen_digest, OUTPUT_VERSION
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS, HUD
    from valorant_lab.navigation.policy import sha256
    base, initial, args = sources(monkeypatch)
    parent, _ = init_base(base, 23)
    support_module = LocalStateActionResidual([2]*4)
    support = dict(version=VERSION,parent_sha256='a'*64,manifest_sha256='b'*64,
        base_sha256=base_digest(parent),split='train',runtime_expert_access=False,
        buffer_sha256=support_digest(support_module),heads=[dict(centers=h.centers.tolist(),
            scale=h.scale.tolist(),radii=h.radii.tolist()) for h in support_module.heads])
    path = tmp_path/'support.json';path.write_text(json.dumps(support))
    model, receipt = initialize_candidate(parent,23,path,sha256(path),parent_sha='a'*64,manifest_sha='b'*64)
    parent.eval();model.eval()
    x,y = parent(*args,encoded=True), model(*args,encoded=True)
    assert model.schema=='navigation-direct-goal-v17' and torch.equal(x.actions,y.actions)
    assert all(torch.equal(a,b) for a,b in zip(x.logits,y.logits))
    assert all(torch.equal(a,b) for a,b in zip(x.state,y.state))
    saved=dict(schema=model.schema,architecture=model.architecture,model=copy.deepcopy(model.state_dict()),
        seed=23,input_channels=model.input_channels,observation=OBS,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_sha256=frozen_digest(model),
            frozen_parameters_unchanged=True,parking_parent_verified=True,
            backward_initialization=initial['backward_initialization'],backward_residual=BACKWARD,
            all_parent_tensors_unchanged=True,state_action_residual=VERSION,local_support=receipt['local_support']))
    checkpoint=tmp_path/'local.pt';torch.save(saved,checkpoint)
    assert load_direct_policy(checkpoint,sha256(checkpoint),'cpu').schema==model.schema
    saved['model']['state_action_residual.heads.0.centers'][0,0]+=1
    torch.save(saved,checkpoint)
    with pytest.raises(ValueError,match='Unverified local support'):
        load_direct_policy(checkpoint,sha256(checkpoint),'cpu')
