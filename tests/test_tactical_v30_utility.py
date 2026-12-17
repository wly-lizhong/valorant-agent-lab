"""Self-contained unit, safety-gate & zero-privilege contract tests for Stage v30:
Shared Pure-Screen Perception Base + 3-Layer Tactical Utility, Anti-Flash Spinal Reflex & Autonomous BO24 Match Architecture
(`navigation-tactical-utility-match-lotus-v30`, `tactical-utility-match-public-v1`, 11D Action Space).
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from tests.test_tactical_v23_to_v26 import _make_synthetic_v23
from valorant_lab.navigation.hierarchical_v24 import VisualCombatControllerNet
from valorant_lab.navigation.hierarchical_v25 import RoundVisualSpikeAndHudNet
from valorant_lab.navigation.hierarchical_v28_smooth import (
    ContinuousHIDMouseController,
    HierarchicalTacticalSmoothPPOPolicyV28,
    HumanInputStabilizer,
    PublicShadowMapClearer,
)
from valorant_lab.navigation.hierarchical_v29_match import (
    HierarchicalAutonomousMatchPolicyV29,
    credits_to_bracket,
)
from valorant_lab.navigation.hierarchical_v30_utility import (
    BUY_V30_NAMES,
    HIER_V30_SCHEMA,
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    DecodedUtilityMatchScreenState,
    FirstPersonVisualUtilityDetector,
    HierarchicalAutonomousUtilityMatchActorV30,
    HierarchicalAutonomousUtilityMatchPolicyV30,
    Layer2SpatialLineupSafetyPlanner,
    PublicUtilityMatchObservation,
    UtilityComboMicroController,
    VisualAntiFlashReflexController,
    VisualFieldUtilityState,
    audit_trajectory_smoothness_v30,
    compute_optimal_v30_economy_and_utility_buy,
    load_hierarchical_v30_policy,
    save_hierarchical_v30_checkpoint,
    tactical_utility_match_action_11d,
)
from valorant_lab.navigation.observation import HUD


@dataclass
class _DummyPose:
    x: float = -14.2
    z: float = 12.0
    yaw: float = 0.0
    layer: str = "lotus-full-ground"
    confidence: float = 0.98
    yaw_confidence: float = 0.98
    valid: bool = True
    reason: str = ""
    frame_id: int = 1
    capture_time: float = 0.05


class _StaticLocalizer:
    static_layer = "lotus-full-ground"

    def __init__(self, x: float = -14.2, z: float = 12.0, yaw: float = 0.0):
        self.x = x
        self.z = z
        self.yaw = yaw
        self.previous_match = None

    def reset(self):
        pass

    def locate(self, obs):
        return _DummyPose(x=self.x, z=self.z, yaw=self.yaw, frame_id=obs.frame_id, capture_time=obs.capture_time), {"match_margin": 0.5}


def _make_v30_screen_state(
    side: str = "attacker",
    phase: str = "buy_phase",
    weapon: str = "classic",
    shield: str = "none",
    credits: int = 800,
    spike_status: str = "none",
    ally_alive: int = 3,
    enemy_alive: int = 3,
    is_force: bool = False,
    lt7s: bool = False,
    smoke_c: int = 0,
    molly_q: int = 0,
    flash_e: int = 1,
    in_hand: bool = False,
) -> DecodedUtilityMatchScreenState:
    b = credits_to_bracket(credits)
    return DecodedUtilityMatchScreenState(
        side=side,
        phase=phase,
        weapon=weapon,
        shield=shield,
        credits_bracket=b,
        min_credits_est=credits,
        spike_status=spike_status,
        ally_alive=ally_alive,
        enemy_alive=enemy_alive,
        is_force_round=is_force,
        spike_critical_lt7s=lt7s,
        smoke_charges=smoke_c,
        molly_charges=molly_q,
        flash_charges=flash_e,
        ability_in_hand=in_hand,
        probs_vec47=np.zeros((47,), dtype=np.float32),
    )


def _make_corridor_shadow_map() -> PublicShadowMapClearer:
    """Constructs a crisp 2D L-shaped choke & blind-corner wall grid around Site A for deterministic unit testing."""
    w20, h20 = 420, 260
    ox, oz, sp = -70.0, -22.0, 0.20
    g = np.zeros((h20, w20), dtype=bool)
    # Open Site A floor: x in [-18..+8], z in [1..8]
    for iz in range(h20):
        wz = oz + iz * sp
        for ix in range(w20):
            wx = ox + ix * sp
            in_site_a = (-18.0 <= wx <= 8.0) and (1.0 <= wz <= 8.0)
            # West A-Main choke corridor: x in [-16.5..-12.2], z in [8.0..20.0] (pillar wall blocks x > -12.2 for z > 8.0!)
            in_a_main = (-16.5 <= wx <= -12.2) and (8.0 <= wz <= 20.0)
            if in_site_a or in_a_main:
                g[iz, ix] = True

    free_rows = []
    for iz in range(h20):
        row = []
        in_seg = False
        s0 = 0
        for ix in range(w20):
            if g[iz, ix] and not in_seg:
                s0 = ix
                in_seg = True
            elif not g[iz, ix] and in_seg:
                row.append([s0, ix - 1])
                in_seg = False
        if in_seg:
            row.append([s0, w20 - 1])
        free_rows.append(row)

    return PublicShadowMapClearer({
        "origin": [ox, oz],
        "spacing": sp,
        "width": w20,
        "height": h20,
        "free_rows": free_rows,
    })


def test_v30_zero_external_intent_and_11d_action_contract():
    init_params = set(inspect.signature(HierarchicalAutonomousUtilityMatchActorV30.__init__).parameters.keys())
    decide_params = set(inspect.signature(HierarchicalAutonomousUtilityMatchActorV30.decide).parameters.keys())
    forbidden = {"intent", "round_intent", "role", "site", "plant_spot_xz", "credits", "info", "match_spec"}
    assert init_params.isdisjoint(forbidden)
    assert decide_params.isdisjoint(forbidden)
    assert UTILITY_MATCH_ACTION_SIZES == (3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)
    assert tactical_utility_match_action_11d(UTILITY_MATCH_NOOP) == (0, 0, 0, 4, 4, 0, 0, 0, 0, 0, 0)


def test_layer1_weapon_first_economy_and_surplus_utility_shop():
    # 1. Full buy ($4600): Vandal ($2900) -> Heavy Shield ($1000) -> Smoke C ($150) -> Molly Q ($200) -> 2nd Flash E ($250) -> None ($100 left)
    s1 = _make_v30_screen_state(weapon="classic", shield="none", credits=4600, smoke_c=0, molly_q=0, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s1)] == "vandal"

    s2 = _make_v30_screen_state(weapon="vandal", shield="none", credits=1700, smoke_c=0, molly_q=0, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s2)] == "heavy_shield"

    s3 = _make_v30_screen_state(weapon="vandal", shield="heavy", credits=700, smoke_c=0, molly_q=0, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s3)] == "buy_smoke_c"

    s4 = _make_v30_screen_state(weapon="vandal", shield="heavy", credits=550, smoke_c=1, molly_q=0, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s4)] == "buy_molly_q"

    s5 = _make_v30_screen_state(weapon="vandal", shield="heavy", credits=400, smoke_c=1, molly_q=1, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s5)] == "buy_flash_e"

    # 2. Exact $3300 rifle threshold: MUST buy Vandal + Light Shield and NEVER sacrifice Vandal for abilities!
    s_exact = _make_v30_screen_state(weapon="classic", shield="none", credits=3300, smoke_c=0, molly_q=0, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s_exact)] == "vandal"

    # 3. Survivor kept Vandal + Heavy Shield with full kit -> 0 redundant rebuy!
    s_kept = _make_v30_screen_state(weapon="vandal", shield="heavy", credits=5200, smoke_c=1, molly_q=1, flash_e=2)
    assert compute_optimal_v30_economy_and_utility_buy(s_kept) == 0

    # 4. Pistol round ($800): Light Shield ($400) first -> then Smoke C ($150) with $400 left!
    s_pistol1 = _make_v30_screen_state(weapon="classic", shield="none", credits=800, smoke_c=0, molly_q=0, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s_pistol1, allow_pistol_armor=True)] == "light_shield"
    s_pistol2 = _make_v30_screen_state(weapon="classic", shield="light", credits=400, smoke_c=0, molly_q=0, flash_e=1)
    assert BUY_V30_NAMES[compute_optimal_v30_economy_and_utility_buy(s_pistol2, allow_pistol_armor=True)] == "buy_smoke_c"

    # 5. Low-money Eco Save ($1450 Classic, non-force): preserves >= $1400 next-round full-buy reserve -> buys 0!
    s_eco = _make_v30_screen_state(weapon="classic", shield="none", credits=1400, is_force=False, smoke_c=0, molly_q=0, flash_e=1)
    assert compute_optimal_v30_economy_and_utility_buy(s_eco, allow_pistol_armor=False) == 0


def test_base0_visual_utility_detector_flash_smoke_molly_and_whiteout():
    # 1. Incoming Enemy FlashOrb on right side of corridor (x ~ 188 -> +17.6 deg)
    rgb = np.full((150, 280, 3), (78, 72, 64), dtype=np.uint8)
    rgb[58:72, 180:196] = (45, 215, 252)   # Electric-cyan additive halo
    rgb[63:67, 186:190] = (235, 250, 255)  # HDR white-cyan core
    det = FirstPersonVisualUtilityDetector.inspect_viewport(rgb)
    assert det.incoming_enemy_flash is True
    assert det.flash_yaw_offset_deg > 12.0
    assert det.flash_halo_pixels >= 10
    assert det.screen_blind_whiteout is False

    # 2. Friendly self-thrown flash cooldown suppresses false self-dodge
    det_self_cd = FirstPersonVisualUtilityDetector.inspect_viewport(rgb, self_flash_air_cooldown=8)
    assert det_self_cd.incoming_enemy_flash is False

    # 3. Full-screen post-pop BlindOverlay whiteout is recognized as whiteout, NOT a new projectile
    rgb_white = np.full((150, 280, 3), 238, dtype=np.uint8)
    det_w = FirstPersonVisualUtilityDetector.inspect_viewport(rgb_white)
    assert det_w.screen_blind_whiteout is True
    assert det_w.incoming_enemy_flash is False

    # 4. Volumetric Smoke & Ground Magma Molly visual presence
    rgb_sm_ml = np.full((150, 280, 3), (68, 66, 62), dtype=np.uint8)
    rgb_sm_ml[45:80, 100:170] = (146, 126, 192)  # Violet-slate SmokeVolume
    rgb_sm_ml[92:108, 115:165] = (242, 88, 14)   # Magma HotHands Molly disc
    det_sm = FirstPersonVisualUtilityDetector.inspect_viewport(rgb_sm_ml)
    assert det_sm.smoke_ahead_prob > 0.35
    assert det_sm.molly_ahead_prob > 0.35

    # 5. Floor-planted SpikeFx vertical cyan light beam / floor disc NEVER false-triggers anti-flash reflex!
    rgb_spike = np.full((150, 280, 3), (72, 68, 62), dtype=np.uint8)
    rgb_spike[38:124, 137:143] = (50, 220, 255)   # Tall floor-to-sky vertical SpikeFx pillar
    rgb_spike[108:116, 135:145] = (238, 250, 255) # Bright floor core
    det_spk = FirstPersonVisualUtilityDetector.inspect_viewport(rgb_spike)
    assert det_spk.incoming_enemy_flash is False


def test_layer2_three_safety_gates_l2a_l2b_l2c():
    sm = _make_corridor_shadow_map()
    sc_act = _make_v30_screen_state(side="attacker", phase="round_active", weapon="vandal", shield="heavy", credits=1200, smoke_c=1, molly_q=1, flash_e=2)
    vu_clear = VisualFieldUtilityState(False, 140.0, 0.0, 0, 0.0, 0.0, 0, False)
    pose_choke = {"valid": True, "x": -14.2, "z": 11.6, "yaw": 0.0}

    # Gate L2-A: Immediate veto when an enemy is visible on screen (`enemy_crimson_pixels >= 42` or `in_combat=True`)
    vu_enemy = VisualFieldUtilityState(False, 140.0, 0.0, 0, 0.0, 0.0, 48, False)
    p_l2a = Layer2SpatialLineupSafetyPlanner.plan_safe_utility_lineup(
        1, sc_act, vu_enemy, pose_choke, {"guard_allies_world": []}, sm,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.1, under_fire=False, is_planting_or_defusing=False,
    )
    assert p_l2a.approved is False
    assert p_l2a.veto_reason == "gate_l2a_live_threat_keep_rifle"

    # Gate L2-B: Safe Crossfire Smoke (`C`, slot=1) approved behind choke cover
    p_smoke = Layer2SpatialLineupSafetyPlanner.plan_safe_utility_lineup(
        1, sc_act, vu_clear, pose_choke, {"guard_allies_world": []}, sm,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.0, under_fire=False, is_planting_or_defusing=False,
    )
    assert p_smoke.approved is True
    assert p_smoke.utility_slot == 1

    # Gate L2-B & L2-C: Right-bending Curveball (`E`, slot=3) around the z=8.0 corner into blind pocket (-8.4, 6.8),
    # AND Gate L2-C vetoes immediately when a friendly teammate is already on Site A in LOS of the pop point!
    p_flash_ok = Layer2SpatialLineupSafetyPlanner.plan_safe_utility_lineup(
        2, sc_act, vu_clear, pose_choke, {"guard_allies_world": []}, sm,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.0, under_fire=False, is_planting_or_defusing=False,
    )
    assert p_flash_ok.approved is True
    assert p_flash_ok.utility_slot == 3  # Right-curving Curveball around East choke pillar!
    # Verify pop point has NO 2D LOS back to thrower's choke origin (0 self-flash!)
    assert not Layer2SpatialLineupSafetyPlanner._grid_los_2d(sm, (-14.2, 11.6), p_flash_ok.predicted_effect_xz)

    p_flash_ally_veto = Layer2SpatialLineupSafetyPlanner.plan_safe_utility_lineup(
        2, sc_act, vu_clear, pose_choke, {"guard_allies_world": [(-10.0, 5.5, False, "A")]}, sm,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.0, under_fire=False, is_planting_or_defusing=False,
    )
    assert p_flash_ally_veto.approved is False

    # Gate L2-C: Post-plant HotHands Molly (`Q`, slot=4) approved in 1vX clutch (`ally_alive=1`), VETOED when site allies alive (`ally_alive=2`) or ally within radius!
    sc_pp_solo = _make_v30_screen_state(side="attacker", phase="post_plant", weapon="vandal", shield="heavy", credits=1200, ally_alive=1, molly_q=1)
    pose_pp = {"valid": True, "x": 5.6, "z": 4.8, "yaw": -90.0}
    p_molly_ok = Layer2SpatialLineupSafetyPlanner.plan_safe_utility_lineup(
        3, sc_pp_solo, vu_clear, pose_pp, {"guard_allies_world": []}, sm,
        site="A", planted_spot_hint_xz=(0.6, 4.6), in_combat=False, enemy_prob=0.0, under_fire=False, is_planting_or_defusing=False,
    )
    assert p_molly_ok.approved is True
    assert p_molly_ok.utility_slot == 4

    sc_def_molly = _make_v30_screen_state(side="defender", phase="round_active", weapon="vandal", shield="heavy", credits=1200, ally_alive=2, molly_q=1)
    p_molly_ally_veto = Layer2SpatialLineupSafetyPlanner.plan_safe_utility_lineup(
        5, sc_def_molly, vu_clear, {"valid": True, "x": 4.2, "z": 4.4, "yaw": -90.0}, {"guard_allies_world": [(-11.5, 6.0, False, "A")]}, sm,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.0, under_fire=False, is_planting_or_defusing=False,
    )
    assert p_molly_ally_veto.approved is False
    assert p_molly_ally_veto.veto_reason == "gate_l2c_ally_in_molly_radius"


def test_layer3_spinal_antiflash_reflex_smooth_60hz_and_combo_abort():
    reflex = VisualAntiFlashReflexController()
    vu_flash = VisualFieldUtilityState(True, 185.0, 16.5, 42, 0.0, 0.0, 0, False)
    vu_none = VisualFieldUtilityState(False, 140.0, 0.0, 0, 0.0, 0.0, 0, False)

    total_yaw_delta = 0.0
    subtick_dyaws = []
    subtick_dpitchs = []
    dodge_flags = []
    step_acts = []

    for step_i in range(20):
        vis = vu_flash if step_i < 2 else vu_none
        on, act9, pkt, mode = reflex.step(vis, current_pitch_deg=0.0)
        if not on:
            break
        assert pkt is not None
        total_yaw_delta += pkt.dyaw_deg
        step_acts.append(act9)
        for w in (0.32, 0.36, 0.32):
            subtick_dyaws.append(pkt.dyaw_deg * w)
            subtick_dpitchs.append(pkt.dpitch_deg * w)
            dodge_flags.append(True)
        if step_i == 3:
            # After 4 windows (200ms), camera has turned > 130 deg away from the incoming FlashOrb!
            assert abs(total_yaw_delta) >= 130.0

    # After snap-back finishes, camera returns within 1.5 deg of pre-dodge pre-aim and reflex returns to idle!
    assert reflex.active is False
    assert abs(total_yaw_delta) <= 1.5

    aud = audit_trajectory_smoothness_v30(step_acts, subtick_dyaws, subtick_dpitchs, [(-14.2, 12.0)] * len(step_acts), dodge_flags)
    assert aud["twitch_rate"] == 0.0
    assert aud["non_dodge_subtick_jumps_gt_4p5_deg"] == 0
    assert aud["dodge_subtick_jumps_gt_14p0_deg"] == 0

    # Verify UtilityComboMicroController 0ms emergency abort when enemy peeks during lineup alignment!
    sm = _make_corridor_shadow_map()
    sc_act = _make_v30_screen_state(side="attacker", phase="round_active", weapon="vandal", shield="heavy", smoke_c=1)
    plan = Layer2SpatialLineupSafetyPlanner.plan_safe_utility_lineup(
        1, sc_act, vu_none, {"valid": True, "x": -14.2, "z": 11.6, "yaw": 0.0}, {"guard_allies_world": []}, sm,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.0, under_fire=False, is_planting_or_defusing=False,
    )
    combo = UtilityComboMicroController()
    combo.begin(plan)
    assert combo.active is True
    on_abort, _, u_slot, _, tag = combo.step(
        {"valid": True, "x": -14.2, "z": 11.6, "yaw": 0.0},
        0.0,
        (0.0, 0.0),
        ContinuousHIDMouseController(),
        HumanInputStabilizer(),
        live_enemy_seen=True,
    )
    assert on_abort is False and u_slot == 0 and tag == "aborted_enemy_peek"
    assert combo.active is False


def test_v30_checkpoint_roundtrip_and_zero_intent_actor_decide(tmp_path: Path):
    nav23, raw23 = _make_synthetic_v23()
    pol28 = HierarchicalTacticalSmoothPPOPolicyV28(nav23, VisualCombatControllerNet(), RoundVisualSpikeAndHudNet(), seed=681101)
    pol29 = HierarchicalAutonomousMatchPolicyV29(pol28, seed=691101)
    pol30 = HierarchicalAutonomousUtilityMatchPolicyV30(pol29, seed=701101)

    ckpt = tmp_path / "v30.pt"
    sha = save_hierarchical_v30_checkpoint(ckpt, pol30, raw23, {"round": "unit_test_v30"})
    loaded = load_hierarchical_v30_policy(ckpt, expected_sha=sha, device="cpu")
    assert loaded.schema == HIER_V30_SCHEMA

    actor = HierarchicalAutonomousUtilityMatchActorV30(_StaticLocalizer(), loaded, device="cpu")
    obs = PublicUtilityMatchObservation(
        episode_id="ep_v30_test",
        frame_id=1,
        capture_time=0.05,
        dt=0.05,
        rgb=np.zeros((150, 280, 3), dtype=np.uint8),
        minimap=np.full((224, 224, 3), 124, dtype=np.uint8),
        hud=HUD,
        previous_action=UTILITY_MATCH_NOOP,
    )
    act11, dec = actor.decide(obs)
    assert len(act11) == 11
    assert dec["controller"] == "three-layer-autonomous-utility-match-v30"
    assert "layer1_utility_intent" in dec and "layer2_veto_reason" in dec and "layer3_mode" in dec
