"""Self-contained unit & mechanism tests for the v23 -> v24 -> v25 -> v26/v27 full tactical closed-loop stack."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from valorant_lab.navigation.observation import NOOP
from valorant_lab.navigation.task import GoalSpec, NavigationTask
from valorant_lab.navigation.hierarchical_v23 import (
    HIER_V23_FEAT_DIM,
    HIER_V23_SCHEMA,
    HierarchicalNavigationPolicyV23,
    LookSpec,
    POSTURE_CORNER_PREAIM,
    POSTURE_CRUISE,
    POSTURE_HOLD_OMNI,
    compute_public_look_intent,
    discrete_yaw_bin_for_error,
    egocentric_v23_features_np,
    octant_wasd_from_rel_angle,
)
from valorant_lab.navigation.hierarchical_v24 import (
    HIER_V24_SCHEMA,
    HierarchicalTacticalActorV24,
    HierarchicalTacticalPolicyV24,
    ProprioCombatTracker,
    PublicCombatObservation,
    build_combat_visual_inputs_torch,
    load_hierarchical_v24_policy,
    save_hierarchical_v24_checkpoint,
)
from valorant_lab.navigation.hierarchical_v25 import (
    HIER_V25_SCHEMA,
    PUBLIC_SITE_CENTERS,
    ROUND_NOOP,
    HierarchicalTacticalRoundActorV25,
    HierarchicalTacticalRoundPolicyV25,
    PublicRoundObservation,
    RoundTaskIntent,
    load_hierarchical_v25_policy,
    save_hierarchical_v25_checkpoint,
)
from valorant_lab.navigation.hierarchical_v26_ppo import (
    HIER_V26_SCHEMA,
    HierarchicalTacticalPPOActorV26,
    HierarchicalTacticalPPOPolicyV26,
    PublicVisualVitalityTracker,
    load_hierarchical_v26_policy,
    save_hierarchical_v26_checkpoint,
)

MAP_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"


@dataclass
class _DummyPose:
    x: float = 1.80
    z: float = 2.20
    yaw: float = 0.0
    layer: str = "lotus-full-ground"
    confidence: float = 0.96
    yaw_confidence: float = 0.95
    valid: bool = True
    reason: str = ""
    frame_id: int = 0
    capture_time: float = 0.0


class _DummyLocalizer:
    static_layer = "lotus-full-ground"

    def locate(self, obs):
        return _DummyPose(frame_id=obs.frame_id, capture_time=obs.capture_time), {"score": 0.96}


def _make_synthetic_v23() -> tuple[HierarchicalNavigationPolicyV23, dict]:
    vision_arch = {
        "config": {
            "layers": [
                {"class_name": "InputLayer", "config": {"name": "inp"}},
                {
                    "class_name": "Conv2D",
                    "config": {
                        "name": "conv_out",
                        "filters": 112,
                        "kernel_size": [3, 3],
                        "strides": [8, 8],
                        "padding": "same",
                        "activation": "swish",
                        "use_bias": True,
                    },
                    "inbound_nodes": [[["inp", 0, 0, {}]]],
                },
            ],
            "output_layers": [["conv_out", 0, 0]],
        }
    }
    static_map = torch.zeros((6, 160, 160), dtype=torch.float32)
    nav23 = HierarchicalNavigationPolicyV23(
        vision_arch,
        static_map,
        input_channels=112,
        map_bounds=(-76.0, 20.0, -23.0, 73.0),
        map_res=160,
        seed=628101,
    )
    raw23 = {
        "schema": HIER_V23_SCHEMA,
        "vision_arch": vision_arch,
        "input_channels": 112,
        "map_bounds": [-76.0, 20.0, -23.0, 73.0],
        "map_res": 160,
        "seed": 628101,
        "model": {k: v.detach().cpu() for k, v in nav23.state_dict().items()},
    }
    return nav23, raw23


def test_v23_octant_footwork_and_public_look_postures():
    assert octant_wasd_from_rel_angle(math.radians(0.0)) == (1, 0)
    assert octant_wasd_from_rel_angle(math.radians(45.0)) == (1, 2)
    assert octant_wasd_from_rel_angle(math.radians(90.0)) == (0, 2)
    assert octant_wasd_from_rel_angle(math.radians(135.0)) == (2, 2)
    assert octant_wasd_from_rel_angle(math.radians(180.0)) == (2, 0)
    assert octant_wasd_from_rel_angle(math.radians(-135.0)) == (2, 1)
    assert octant_wasd_from_rel_angle(math.radians(-90.0)) == (0, 1)
    assert octant_wasd_from_rel_angle(math.radians(-45.0)) == (1, 1)
    assert discrete_yaw_bin_for_error(0.05) == 4
    assert discrete_yaw_bin_for_error(25.0) == 8
    assert discrete_yaw_bin_for_error(-25.0) == 0

    p_cruise, _, _ = compute_public_look_intent(
        0.0, 10.0, 0.0,
        np.array([0.0, 8.5]), np.array([0.0, 6.5]), np.array([0.0, 2.4]), np.array([0.0, 0.0]),
        0.95, LookSpec(mode="auto"),
    )
    assert p_cruise == POSTURE_CRUISE

    p_preaim, _, lyaw = compute_public_look_intent(
        0.0, 10.0, 0.0,
        np.array([0.1, 8.5]), np.array([2.2, 8.2]), np.array([6.0, 8.2]), np.array([10.0, 8.2]),
        0.05, LookSpec(mode="auto"),
    )
    assert p_preaim == POSTURE_CORNER_PREAIM and 35.0 < lyaw < 105.0

    p_hold, _, hyaw = compute_public_look_intent(
        0.0, 10.0, 0.0,
        np.array([0.0, 8.5]), np.array([0.0, 6.5]), np.array([0.0, 2.4]), np.array([0.0, 0.0]),
        0.95, LookSpec(mode="hold_point", look_at_xz=(-5.0, 10.0)),
    )
    assert p_hold == POSTURE_HOLD_OMNI and abs(hyaw - (-90.0)) < 1e-3

    ego = egocentric_v23_features_np(
        1.40, 3.20, 180.0, 0.96,
        np.array([1.2, 4.0]), np.array([0.0, 4.2]), np.array([-1.8, 3.0]), np.array([-2.40, 2.20]),
        0.02, -90.0, POSTURE_HOLD_OMNI, 0.05, 0.5, 0.0,
    )
    assert ego.shape == (HIER_V23_FEAT_DIM,) and np.isfinite(ego).all()


def test_v24_counter_strafe_hud_mask_and_handoff(tmp_path: Path):
    tr = ProprioCombatTracker()
    for _ in range(10):
        tr.step_action((1, 0, 0, 4, 4, 0, 0, 0), dt=0.05)
    assert tr.RecommendedCounterStrafe() == (2, 0)
    for _ in range(2):
        tr.step_action((2, 0, 0, 4, 4, 0, 0, 0), dt=0.05)
    assert float(np.linalg.norm(tr.vel_body)) <= ProprioCombatTracker.ACCURATE_MAX

    a = torch.zeros((1, 3, 150, 280), dtype=torch.uint8)
    b = a.clone()
    b[:, 0, :68, :72] = 255
    b[:, 0, 135:, :] = 255
    fa, _ = build_combat_visual_inputs_torch(a, a)
    fb, _ = build_combat_visual_inputs_torch(b, b)
    assert torch.equal(fa, fb)

    nav23, raw23 = _make_synthetic_v23()
    pol24 = HierarchicalTacticalPolicyV24(nav23, seed=629101)
    ckpt24 = tmp_path / "v24.pt"
    sha24 = save_hierarchical_v24_checkpoint(ckpt24, pol24, raw23)
    loaded24 = load_hierarchical_v24_policy(ckpt24, sha24, "cpu")
    assert loaded24.schema == HIER_V24_SCHEMA
    with torch.no_grad():
        loaded24.combat_net.presence_head[-1].bias.fill_(-10.0)

    task = NavigationTask("ep_n3", GoalSpec(1.8, 2.2, "lotus-full-ground", MAP_SHA, 1))
    actor = HierarchicalTacticalActorV24(_DummyLocalizer(), task, loaded24, device="cpu")
    rgb = np.zeros((150, 280, 3), dtype=np.uint8)
    mm = np.zeros((224, 224, 3), dtype=np.uint8)
    act0, dec0 = actor.decide(PublicCombatObservation(rgb, mm, "ep_n3", 0, 0.0, NOOP, 0.05))
    assert dec0["control_owner"] == "navigation_v23" and act0[6] == 0


def test_v25_9d_spike_defuse_and_ambush_interrupt(tmp_path: Path):
    nav23, raw23 = _make_synthetic_v23()
    pol24 = HierarchicalTacticalPolicyV24(nav23, seed=629101)
    pol25 = HierarchicalTacticalRoundPolicyV25(nav23, pol24.combat_net, seed=630101)
    ckpt25 = tmp_path / "v25.pt"
    sha25 = save_hierarchical_v25_checkpoint(ckpt25, pol25, {"v23_base": raw23})
    loaded25 = load_hierarchical_v25_policy(ckpt25, sha25, "cpu")
    assert loaded25.schema == HIER_V25_SCHEMA

    task = NavigationTask("ep_n4", GoalSpec(1.8, 2.2, "lotus-full-ground", MAP_SHA, 1))
    actor = HierarchicalTacticalRoundActorV25(_DummyLocalizer(), task, RoundTaskIntent("defender_retake", "A"), loaded25, "cpu")
    rgb = np.zeros((150, 280, 3), dtype=np.uint8)
    mm = np.zeros((224, 224, 3), dtype=np.uint8)

    with torch.no_grad():
        loaded25.combat_net.presence_head[-1].bias.fill_(-10.0)
        loaded25.round_net.hud_state_head[-1].bias.copy_(torch.tensor([-5.0, 5.0, -5.0, 5.0, 5.0, 0.0]))
        loaded25.round_net.interact_head[-1].bias.copy_(torch.tensor([-2.0, 2.0]))
    act0, dec0 = actor.decide(PublicRoundObservation(rgb, mm, "ep_n4", 0, 0.0, ROUND_NOOP, 0.05))
    assert len(act0) == 9 and act0[8] == 1 and dec0["phase"] == "defusing"

    with torch.no_grad():
        loaded25.combat_net.presence_head[-1].bias.fill_(+10.0)
    act1, dec1 = actor.decide(PublicRoundObservation(rgb, mm, "ep_n4", 1, 0.05, act0, 0.05))
    assert act1[8] == 0 and dec1["phase"] == "combat_interrupt"


def test_v26_ppo_vitality_terracotta_immunity_and_roundtrip(tmp_path: Path):
    vt = PublicVisualVitalityTracker()
    prop = ProprioCombatTracker()

    terra = np.zeros((150, 280, 3), dtype=np.uint8)
    terra[:, :] = (200, 142, 96)
    terra[135:, :] = (terra[135:, :].astype(np.float32) * 0.35).astype(np.uint8)
    terra[139:146, 12:56] = (245, 245, 245)
    calm = vt.extract(terra, False, prop, ROUND_NOOP)
    assert calm[1] == 0.0 and calm[3] == 0.0

    rgb = terra.copy()
    hit_col = np.array([242.0, 31.0, 31.0], dtype=np.float32)
    for sl in ((slice(0, 4), slice(0, 280)), (slice(0, 150), slice(0, 4)), (slice(0, 150), slice(276, 280))):
        rgb[sl] = np.clip(0.68 * rgb[sl].astype(np.float32) + 0.32 * hit_col, 0, 255).astype(np.uint8)
    rgb[139:146, 12:56] = (255, 89, 89)
    rgb[50:90, 130:150] = (30, 215, 140)
    cues = vt.extract(rgb, True, prop, ROUND_NOOP)
    assert cues.shape == (12,) and cues[1] == 1.0 and cues[3] > 0.5 and cues[6] > 0.5

    nav23, raw23 = _make_synthetic_v23()
    pol24 = HierarchicalTacticalPolicyV24(nav23, seed=629101)
    pol25 = HierarchicalTacticalRoundPolicyV25(nav23, pol24.combat_net, seed=630101)
    pol26 = HierarchicalTacticalPPOPolicyV26(nav23, pol24.combat_net, pol25.round_net, seed=631101)
    ckpt26 = tmp_path / "v26.pt"
    sha26 = save_hierarchical_v26_checkpoint(ckpt26, pol26, {"v23_base": raw23})
    loaded26 = load_hierarchical_v26_policy(ckpt26, sha26, "cpu")
    assert loaded26.schema == HIER_V26_SCHEMA

    sc = PUBLIC_SITE_CENTERS["A"]
    task = NavigationTask("ep_n5", GoalSpec(sc[0], sc[1], "lotus-full-ground", MAP_SHA, 1))
    actor = HierarchicalTacticalPPOActorV26(_DummyLocalizer(), task, RoundTaskIntent("attacker", "A"), loaded26, "cpu")
    act9, dec = actor.decide(PublicRoundObservation(rgb, np.zeros((224, 224, 3), dtype=np.uint8), "ep_n5", 1, 0.05, ROUND_NOOP, 0.05), stochastic=True)
    assert len(act9) == 9 and dec["ppo_state"].shape == (356,)
