"""Self-contained unit & mechanism tests for Stage v28:
Continuous Human-Smooth USB-HID Mouse/Keyboard Control Chassis, 60Hz Sub-Tick Interpolation,
Kinematic Minimap Pose Filter, Biomechanical Anti-Jitter Envelope, and Zero-Privilege 2D Shadow-Frontier Pie-Slicing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from valorant_lab.navigation.observation import HUD, PublicObservation
from valorant_lab.navigation.hierarchical_v24 import ProprioCombatTracker
from valorant_lab.navigation.hierarchical_v26_ppo import TacticalDuelActorCriticNet
from valorant_lab.navigation.hierarchical_v28_smooth import (
    HIER_V28_SCHEMA,
    PPO_V28_STATE_DIM,
    ContinuousHIDMouseController,
    HumanInputStabilizer,
    KinematicMinimapPoseFilter,
    PublicShadowMapClearer,
    TacticalDuelActorCriticNetV28,
    audit_trajectory_smoothness_v28,
)


@dataclass
class _MockPose:
    x: float
    z: float
    yaw: float
    layer: str = "lotus-full-ground"
    confidence: float = 0.96
    yaw_confidence: float = 0.96
    valid: bool = True
    reason: str = ""
    frame_id: int = 1
    capture_time: float = 0.0


class _JumpingLocalizer:
    static_layer = "lotus-full-ground"

    def __init__(self, seq):
        self.seq = list(seq)
        self.idx = 0
        self.previous_match = None

    def reset(self):
        self.idx = 0

    def locate(self, obs):
        x, z, yaw = self.seq[min(self.idx, len(self.seq) - 1)]
        self.idx += 1
        return _MockPose(x=x, z=z, yaw=yaw, frame_id=obs.frame_id, capture_time=obs.capture_time), {"match_margin": 0.4}


def test_continuous_hid_mouse_and_60hz_subtick_cap():
    ctrl = ContinuousHIDMouseController(deg_per_count=0.0245)
    sub_dy, sub_dp = [], []
    weights = (0.32, 0.36, 0.32)
    cur_yaw = 0.0
    target_yaw = 42.37
    for _ in range(18):
        pkt = ctrl.track_gaze(target_yaw - cur_yaw, 0.0, fast_slice=True)
        for w in weights:
            sub_dy.append(pkt.dyaw_deg * w)
            sub_dp.append(pkt.dpitch_deg * w)
        cur_yaw += pkt.dyaw_deg

    assert abs(target_yaw - cur_yaw) < 0.08
    assert max(abs(d) for d in sub_dy) <= 4.50


def test_human_input_stabilizer_zero_twitch_and_instant_brake():
    stab = HumanInputStabilizer()
    acts9 = []
    # Adversarial 20Hz A <-> D and crouch spam
    for i in range(60):
        raw_stf = 1 if (i % 2 == 0) else 2
        raw_mod = 2 if (i % 3 == 0) else 0
        f, s, m = stab.stabilize(1, raw_stf, raw_mod)
        acts9.append((f, s, m, 4, 4, 0, 0, 0, 0))

    # Verify instant 0ms release-to-neutral (0, 0) brake when spotting an enemy
    f_stop, s_stop, _ = stab.stabilize(0, 0, 0)
    assert (f_stop, s_stop) == (0, 0)

    aud = audit_trajectory_smoothness_v28(acts9, [0.5] * (len(acts9) * 3), [0.0] * (len(acts9) * 3), [(0.0, 0.0)] * len(acts9))
    assert aud["twitch_rate"] == 0.0
    assert aud["dir_reversals_lt_150ms"] == 0
    assert aud["crouch_toggles_lt_250ms"] == 0


def test_kinematic_pose_filter_suppresses_corridor_teleport_jumps():
    # Inject a 1.35m single-frame texture glitch jump on step 3
    seq = [
        (0.0, 0.0, 90.0),
        (0.25, 0.0, 90.0),
        (0.50, 0.0, 90.0),
        (1.85, 0.90, 90.0),  # +1.62m raw outlier jump!
        (0.98, 0.0, 90.0),
    ]
    loc = _JumpingLocalizer(seq)
    prop = ProprioCombatTracker()
    prop.vel_body[:] = np.array([0.0, 5.0], dtype=np.float32)
    filt = KinematicMinimapPoseFilter(loc, proprio=prop, device="cpu")

    rgb = np.zeros((150, 280, 3), dtype=np.uint8)
    mm = np.zeros((224, 224, 3), dtype=np.uint8)
    trace = []
    for k in range(len(seq)):
        obs = PublicObservation(
            episode_id="ep_filt",
            frame_id=k + 1,
            capture_time=0.05 * (k + 1),
            dt=0.05,
            rgb=rgb,
            minimap=mm,
            hud=HUD,
            previous_action=(1, 0, 0, 4, 4, 0, 0, 0),
        )
        pose, _ = filt.locate(obs)
        trace.append((pose.x, pose.z))

    aud = audit_trajectory_smoothness_v28([(1, 0, 0, 4, 4, 0, 0, 0)] * len(trace), [0.0] * 15, [0.0] * 15, trace)
    assert aud["pose_jumps_gt_0p45m"] == 0
    assert aud["max_pose_step_m"] <= 0.45


def test_zero_privilege_shadow_map_far_wall_and_pie_slicing():
    # Build synthetic T-junction corridor with a perpendicular side blind alcove
    grid = torch.zeros((1, 1, 160, 160), dtype=torch.float32)
    # East-West main corridor around z index 80 (z ~ 18m)
    grid[:, :, 76:84, 40:120] = 1.0
    # Perpendicular blind alcove opening North at x index 80
    grid[:, :, 64:76, 78:84] = 1.0

    clearer = PublicShadowMapClearer(grid)
    # Convert grid index 80 -> world: -78 + 80/160*96 = -30.0, z: -30 + 80/160*96 = +18.0
    qs = np.array([-30.5, 18.0], dtype=np.float32)
    qn = np.array([-28.0, 18.0], dtype=np.float32)
    qm = np.array([-24.0, 18.0], dtype=np.float32)
    goal = np.array([-18.0, 18.0], dtype=np.float32)

    info = clearer.query_blind_corner_pie_slice(-32.2, 18.0, 90.0, qs, qn, qm, goal, is_first_step=True, enable_pie=True)
    assert info["pie_active"] is True
    assert info["pie_look_xz"] is not None
    # Blind alcove opens to North (-z < 18.0), so pie_look_xz[1] < 18.0 and far-wall qs_shifted[1] shifts South (>= 18.0)!
    assert info["pie_look_xz"][1] < 18.0
    assert float(info["qs_shifted"][1]) >= float(qs[1])


def test_v27_to_v28_duel_actor_critic_exact_warmstart():
    assert HIER_V28_SCHEMA == "navigation-tactical-smooth-lotus-v28"
    ac27 = TacticalDuelActorCriticNet(state_dim=356).eval()
    ac28 = TacticalDuelActorCriticNetV28(state_dim=PPO_V28_STATE_DIM).eval()
    ac28.load_from_v27_duel_ac(ac27.state_dict())

    s27 = torch.randn(2, 356)
    s28 = torch.cat([s27, torch.randn(2, 8)], dim=-1)
    priors = [torch.zeros(2, sz) for sz in TacticalDuelActorCriticNetV28.HEAD_SIZES]
    with torch.no_grad():
        l27, v27 = ac27(s27, priors)
        l28, v28 = ac28(s28, priors)
    assert torch.allclose(v27, v28, atol=1e-6)
    for a, b in zip(l27, l28):
        assert torch.allclose(a, b, atol=1e-6)
