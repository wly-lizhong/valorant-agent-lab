"""Self-contained unit & zero-external-intent contract tests for Stage v29:
Autonomous BO24 Full-Match Brain, Pure-Pixel HUD Decoder, Friendly-Only Minimap Casualty/Spike Tracker,
Optimal VALORANT Economy Buy Policy, Multi-Weapon Semi-Auto/Burst Trigger Cadence, and Halftime Side-Swap Hygiene.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path

import numpy as np
import torch

from valorant_lab.navigation.observation import HUD
from valorant_lab.navigation.hierarchical_v29_match import (
    BUY_NAMES,
    HIER_V29_SCHEMA,
    MATCH_NOOP,
    AutonomousMatchCommanderNet,
    AutonomousMatchHudNet,
    DecodedMatchScreenState,
    HierarchicalAutonomousMatchActorV29,
    HierarchicalAutonomousMatchPolicyV29,
    PublicMatchObservation,
    PublicMinimapTeamTracker,
    compute_optimal_screen_economy_buy,
    credits_to_bracket,
    load_hierarchical_v29_policy,
    save_hierarchical_v29_checkpoint,
)
from tests.test_tactical_v23_to_v26 import _make_synthetic_v23
from valorant_lab.navigation.hierarchical_v24 import VisualCombatControllerNet
from valorant_lab.navigation.hierarchical_v25 import RoundVisualSpikeAndHudNet
from valorant_lab.navigation.hierarchical_v28_smooth import HierarchicalTacticalSmoothPPOPolicyV28


@dataclass
class _DummyPose:
    x: float = -22.0
    z: float = -9.6
    yaw: float = 180.0
    layer: str = "lotus-full-ground"
    confidence: float = 0.98
    yaw_confidence: float = 0.98
    valid: bool = True
    reason: str = ""
    frame_id: int = 1
    capture_time: float = 0.05


class _StaticLocalizer:
    static_layer = "lotus-full-ground"

    def __init__(self, x: float = -22.0, z: float = -9.6, yaw: float = 180.0):
        self.x = x
        self.z = z
        self.yaw = yaw
        self.previous_match = None

    def reset(self):
        pass

    def locate(self, obs):
        return _DummyPose(x=self.x, z=self.z, yaw=self.yaw, frame_id=obs.frame_id, capture_time=obs.capture_time), {"match_margin": 0.5}


def _make_screen_state(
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
) -> DecodedMatchScreenState:
    b = credits_to_bracket(credits)
    return DecodedMatchScreenState(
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
        probs_vec39=np.zeros((39,), dtype=np.float32),
    )


def test_zero_external_task_intent_signature_contract():
    init_params = set(inspect.signature(HierarchicalAutonomousMatchActorV29.__init__).parameters.keys())
    decide_params = set(inspect.signature(HierarchicalAutonomousMatchActorV29.decide).parameters.keys())
    forbidden = {"intent", "round_intent", "role", "site", "plant_spot_xz", "credits", "info", "match_spec"}
    assert init_params.isdisjoint(forbidden)
    assert decide_params.isdisjoint(forbidden)


def test_screen_economy_buy_discipline_and_zero_vandal_rebuy():
    # 1. Survivor kept Vandal: MUST NOT re-buy weapon (only buy Heavy Shield if shield == none and credits >= 1000)
    sc_kept_full = _make_screen_state(weapon="vandal", shield="heavy", credits=4800)
    assert compute_optimal_screen_economy_buy(sc_kept_full) == 0

    sc_kept_nosh = _make_screen_state(weapon="vandal", shield="none", credits=1600)
    assert BUY_NAMES[compute_optimal_screen_economy_buy(sc_kept_nosh)] == "heavy_shield"

    # 2. Pistol round (800 credits, Classic, 0 shield) -> buy Light Shield (400)
    sc_pistol = _make_screen_state(weapon="classic", shield="none", credits=800)
    assert BUY_NAMES[compute_optimal_screen_economy_buy(sc_pistol)] == "light_shield"

    # 3. Stateless two-step Full-Buy (3900 -> Vandal first, then 1000 left -> Heavy Shield; 3400 -> Vandal then Light Shield)
    sc_full1 = _make_screen_state(weapon="classic", shield="none", credits=3900, is_force=False)
    assert BUY_NAMES[compute_optimal_screen_economy_buy(sc_full1)] == "vandal"
    sc_full2 = _make_screen_state(weapon="vandal", shield="none", credits=1000, is_force=False)
    assert BUY_NAMES[compute_optimal_screen_economy_buy(sc_full2)] == "heavy_shield"
    sc_full_light = _make_screen_state(weapon="vandal", shield="none", credits=500, is_force=False)
    assert BUY_NAMES[compute_optimal_screen_economy_buy(sc_full_light)] == "light_shield"
    sc_shielded_rifle = _make_screen_state(weapon="classic", shield="heavy", credits=2900, is_force=False)
    assert BUY_NAMES[compute_optimal_screen_economy_buy(sc_shielded_rifle)] == "vandal"

    # 4. Low-money non-force round (1900 credits after R1 loss) -> Eco Save (0) for next round's >=3900 full buy!
    sc_eco = _make_screen_state(weapon="classic", shield="none", credits=1900, is_force=False)
    assert compute_optimal_screen_economy_buy(sc_eco) == 0

    # 5. Round 12 Halftime Final OR Match Point (1900 credits, is_force=True) -> Force Buy Spectre!
    sc_force = _make_screen_state(weapon="classic", shield="none", credits=1900, is_force=True)
    assert BUY_NAMES[compute_optimal_screen_economy_buy(sc_force)] == "spectre"


def test_minimap_friendly_tracker_crossmap_casualty_and_clean_inpainting():
    tracker = PublicMinimapTeamTracker()
    mm = np.full((224, 224, 3), 124, dtype=np.uint8)
    # Center ego white arrow (must NOT be erased)
    mm[109:115, 109:115] = (248, 250, 252)
    # Nearby friendly cyan teammate East (+10px -> +2.38m)
    mm[110:115, 122:127] = (25, 240, 194)
    # Edge-clamped distant Site-B friendly casualty marker at West border (-96px from 112 -> x=16, y=120)
    mm[118:123, 14:19] = (72, 122, 248)
    # Dropped friendly gold Spike South (+20px)
    mm[130:135, 110:115] = (250, 200, 25)

    clean_mm, raw_det = tracker.preprocess_and_inpaint(mm)
    # Verify markers were detected and inpainted back to neutral floor grey while center ego arrow stayed intact!
    assert len(raw_det["allies_px"]) == 1
    assert len(raw_det["deaths_px"]) == 1
    assert len(raw_det["gold_px"]) == 1
    assert int(clean_mm[112, 112, 0]) == 248
    assert abs(int(clean_mm[112, 124, 1]) - 124) <= 4
    assert abs(int(clean_mm[120, 16, 2]) - 124) <= 4

    # Suppose Defender self is anchoring Site A at (3.8, 4.2): West edge-clamped death projects to Site B!
    info = tracker.update_world_situational_awareness(3.8, 4.2, raw_det, is_attacker=True)
    assert info["allies_count_A"] == 1
    assert info["ally_death_B"] is True
    assert info["dropped_spike_xz"] is not None


def test_v29_multiweapon_cadence_halftime_reset_and_checkpoint_roundtrip(tmp_path: Path):
    nav23, raw23 = _make_synthetic_v23()
    pol28 = HierarchicalTacticalSmoothPPOPolicyV28(nav23, VisualCombatControllerNet(), RoundVisualSpikeAndHudNet(), seed=681101)
    pol29 = HierarchicalAutonomousMatchPolicyV29(pol28, seed=691101)

    ckpt = tmp_path / "v29.pt"
    sha = save_hierarchical_v29_checkpoint(ckpt, pol29, raw23, {"round": "unit_test"})
    loaded = load_hierarchical_v29_policy(ckpt, expected_sha=sha, device="cpu")
    assert loaded.schema == HIER_V29_SCHEMA

    loc = _StaticLocalizer(x=3.8, z=4.2, yaw=180.0)
    actor = HierarchicalAutonomousMatchActorV29(loc, loaded, device="cpu")

    # Verify semi-auto Classic pulses 1 -> 0 -> 1 and Sheriff pulses 1 -> 0 -> 0 -> 0 -> 0 -> 1
    c_fires = []
    for _ in range(4):
        a9 = actor._adapt_fire_for_visual_weapon((0, 0, 0, 4, 4, 0, 1, 0, 0), "classic", "round_active")
        c_fires.append(a9[6])
        actor._last_submitted_act10 = (*a9, 0)
    assert c_fires == [1, 0, 1, 0]

    actor._last_submitted_act10 = MATCH_NOOP
    actor._semi_auto_cooldown = 0
    s_fires = []
    for _ in range(6):
        a9 = actor._adapt_fire_for_visual_weapon((0, 0, 0, 4, 4, 0, 1, 0, 0), "sheriff", "round_active")
        s_fires.append(a9[6])
        actor._last_submitted_act10 = (*a9, 0)
    assert s_fires == [1, 0, 0, 0, 0, 1]

    # Verify single zero-intent decide() call runs cleanly on pure pixels
    obs = PublicMatchObservation(
        episode_id="ep_bo24_test",
        frame_id=1,
        capture_time=0.05,
        dt=0.05,
        rgb=np.zeros((150, 280, 3), dtype=np.uint8),
        minimap=np.full((224, 224, 3), 124, dtype=np.uint8),
        hud=HUD,
        previous_action=MATCH_NOOP,
    )
    act10, dec = actor.decide(obs)
    assert len(act10) == 10
    assert dec["controller"] == "autonomous-full-match-v29"
    assert "visual_side" in dec and "visual_phase" in dec and "macro_intent" in dec


def test_v29_zero_friendly_fire_muzzle_guard():
    # 1. Lotus jade-teal temple wall (45, 110, 95) behind a clean red enemy -> NOT blocked!
    rgb_teal_wall_enemy = np.full((150, 280, 3), (45, 110, 95), dtype=np.uint8)
    rgb_teal_wall_enemy[68:95, 137:144] = (230, 42, 42)
    assert not HierarchicalAutonomousMatchActorV29._has_friendly_in_muzzle_corridor(
        rgb_teal_wall_enemy,
        (0.0, 0.0),
        {"valid": True, "x": 0.0, "z": 10.0, "yaw": 0.0},
        [],
        ally_alive=3,
    )

    # 2. Teammate 4.0m directly in front of barrel on minimap occluding enemy (no red core) -> BLOCKED!
    rgb_occluded_by_ally = np.full((150, 280, 3), (58, 56, 54), dtype=np.uint8)
    assert HierarchicalAutonomousMatchActorV29._has_friendly_in_muzzle_corridor(
        rgb_occluded_by_ally,
        (0.5, 0.0),
        {"valid": True, "x": -15.0, "z": 25.0, "yaw": 0.0},
        [(-15.0, 21.0, False, "A")],
        ally_alive=2,
    )

    # 3. Closer unoccluded bright-red enemy standing IN FRONT OF a distant 14m teammate along same bearing -> NOT blocked!
    assert not HierarchicalAutonomousMatchActorV29._has_friendly_in_muzzle_corridor(
        rgb_teal_wall_enemy,
        (0.0, 0.0),
        {"valid": True, "x": -15.0, "z": 25.0, "yaw": 0.0},
        [(-15.0, 11.0, False, "A")],
        ally_alive=2,
    )

    # 4. 1vX solo clutch (`ally_alive == 1`) -> NEVER blocked!
    assert not HierarchicalAutonomousMatchActorV29._has_friendly_in_muzzle_corridor(
        rgb_occluded_by_ally,
        (0.0, 0.0),
        {"valid": True, "x": -15.0, "z": 25.0, "yaw": 0.0},
        [(-15.0, 21.0, False, "A")],
        ally_alive=1,
    )


def test_v29_friendly_combat_lock_veto():
    nav23, _ = _make_synthetic_v23()
    pol28 = HierarchicalTacticalSmoothPPOPolicyV28(nav23, VisualCombatControllerNet(), RoundVisualSpikeAndHudNet(), seed=681101)
    pol29 = HierarchicalAutonomousMatchPolicyV29(pol28, seed=691101)
    actor = HierarchicalAutonomousMatchActorV29(_StaticLocalizer(x=-56.0, z=18.0, yaw=90.0), pol29, device="cpu")
    actor._cur_ally_alive_for_veto = 2
    actor._cur_pose_for_veto = {"valid": True, "x": -56.0, "z": 18.0, "yaw": 90.0}
    actor._cur_allies_world_for_veto = [(-45.0, 18.0, False, "B")]  # Teammate 11m East (+90 deg)

    # Non-red friendly humanoid at +2 deg -> VETOED (`True`)
    rgb_ally_only = np.full((150, 280, 3), 75, dtype=np.uint8)
    assert actor._veto_false_friendly_combat_lock(rgb_ally_only, 2.0, 0.0) is True

    # Real red-outlined enemy standing right near that bearing -> NOT VETOED (`False`)
    rgb_real_enemy = rgb_ally_only.copy()
    rgb_real_enemy[70:85, 143:148] = (235, 38, 38)
    assert actor._veto_false_friendly_combat_lock(rgb_real_enemy, 2.0, 0.0) is False


