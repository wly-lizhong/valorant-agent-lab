"""Self-contained unit, Triple-Zero contract, 4-Agent pure-screen HUD, 4-Agent Weapon-First Economy,
12-Ability 3D Zero-Harm Safety Gate (`Gate L2-A/B/C`), and Unified Checkpoint roundtrip tests for Stage v32:
ONE Unified 4-Agent (`Phoenix`, `Omen`, `KAY/O`, `Sage`) × 4-Map (`Lotus`, `Ascent`, `Bind`, `Haven [A/B/C]`) Policy
(`navigation-tactical-4agent-multimap-v32`, `tactical-4agent-multimap-public-v1`, 11D Action Space).
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch

from tests.test_tactical_v23_to_v26 import _make_synthetic_v23
from tests.test_tactical_v31_multimap import _MockMultimapLocalizer, _make_screen_state
from valorant_lab.navigation.hierarchical_v24 import VisualCombatControllerNet
from valorant_lab.navigation.hierarchical_v25 import RoundVisualSpikeAndHudNet
from valorant_lab.navigation.hierarchical_v28_smooth import HierarchicalTacticalSmoothPPOPolicyV28
from valorant_lab.navigation.hierarchical_v29_match import HierarchicalAutonomousMatchPolicyV29
from valorant_lab.navigation.hierarchical_v30_utility import (
    HierarchicalAutonomousUtilityMatchPolicyV30,
    PublicUtilityMatchObservation,
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    VisualFieldUtilityState,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    HierarchicalAutonomousMultimap3DPolicyV31,
    MAP_NAMES_V31,
    PublicShadowMapClearer3D,
    PublicStaticMultimapLibraryV31,
    SITE_C_MACRO_INDICES,
)
from valorant_lab.navigation.hierarchical_v32_4agents import (
    AGENT_NAMES_V32,
    AGENT_SHOP_SPEC_V32,
    FOUR_AGENT_OBS_VERSION,
    HIER_V32_SCHEMA,
    MACRO_V32_STATE_DIM,
    Autonomous4AgentHudNetV32,
    DecodedFourAgentScreenStateV32,
    FourAgentMultimapCommanderNet,
    HierarchicalAutonomousFourAgentMultimapActorV32,
    HierarchicalAutonomousFourAgentMultimapPolicyV32,
    Layer1FourAgentMultimapMacroBrain,
    Layer2FourAgent3DSpatialSafetyPlanner,
    compute_optimal_v32_4agent_economy_and_utility_buy,
    load_hierarchical_v32_policy,
    save_hierarchical_v32_checkpoint,
)
from valorant_lab.navigation.observation import HUD


def _make_sc32(
    agent_key: str = "phoenix",
    *,
    hp_tier: int = 3,
    slot_c: int = 1,
    slot_q: int = 1,
    slot_e: int = 1,
    ally_injured: bool = False,
    kayo_supp: bool = False,
    **sc30_kwargs,
) -> DecodedFourAgentScreenStateV32:
    sc30 = _make_screen_state(smoke_c=min(slot_c, 1), molly_q=min(slot_q, 1), flash_e=min(slot_e, 2), **sc30_kwargs)
    ag_id = AGENT_NAMES_V32.index(agent_key)
    ag_p = np.eye(4, dtype=np.float32)[ag_id]
    hp_p = np.eye(4, dtype=np.float32)[hp_tier]
    return DecodedFourAgentScreenStateV32(
        base_sc30=sc30,
        agent_key=agent_key,
        agent_id=ag_id,
        agent_probs4=ag_p,
        self_hp_tier=hp_tier,
        self_hp_tier_probs4=hp_p,
        slot_c_charges=slot_c,
        slot_q_charges=slot_q,
        slot_e_charges=slot_e,
        ally_injured_hud=ally_injured,
        ally_injured_prob=1.0 if ally_injured else 0.0,
        kayo_suppressed_hud=kayo_supp,
        kayo_suppressed_prob=1.0 if kayo_supp else 0.0,
    )


def _render_synthetic_v32_hud_rgb(
    agent_key: str,
    hp_tier: int = 3,
    charges_cqe: tuple[int, int, int] = (1, 1, 1),
    ally_injured: bool = False,
    kayo_suppressed: bool = False,
) -> np.ndarray:
    rgb = np.full((150, 280, 3), 24, dtype=np.uint8)
    # 1. Self-HP 4-tier blocks in [135:140, 4:34]
    tier_cols = {
        0: (250, 36, 51),
        1: (255, 133, 20),
        2: (209, 245, 41),
        3: (26, 245, 133),
    }
    for b_idx in range(4):
        ix0 = int(round((14.0 + b_idx * 25.0) * 280.0 / 960.0))
        ix1 = int(round((14.0 + b_idx * 25.0 + 22.0) * 280.0 / 960.0))
        rgb[135:140, ix0:ix1] = tier_cols[hp_tier] if b_idx <= hp_tier else (30, 36, 46)
    rgb[135:140, 34:43] = (250, 71, 173) if ally_injured else (30, 36, 46)

    # 2. 4-Agent Emblem in [135:147, 155:169]
    ag_cols = {
        "phoenix": (255, 108, 16),
        "omen": (122, 46, 245),
        "kayo": (16, 133, 255),
        "sage": (10, 224, 163),
    }
    rgb[135:147, 155:169] = ag_cols[agent_key]

    # 3. Generalized 2-pip C/Q/E columns
    pip_cols = [(31, 214, 250), (250, 97, 31), (255, 204, 26)]
    for c_idx, chg in enumerate(charges_cqe):
        px0 = int(round((584.0 + c_idx * 22.0) * 280.0 / 960.0))
        px1 = int(round((584.0 + c_idx * 22.0 + 18.0) * 280.0 / 960.0))
        rgb[135:140, px0:px1] = pip_cols[c_idx] if chg >= 2 else (30, 36, 46)
        rgb[141:147, px0:px1] = pip_cols[c_idx] if chg >= 1 else (30, 36, 46)

    # 4. KAY/O Suppression badge [135:147, 190:197]
    rgb[135:147, 190:197] = (230, 56, 255) if kayo_suppressed else (30, 36, 46)
    return rgb


def _build_synthetic_v32_policy() -> tuple[HierarchicalAutonomousFourAgentMultimapPolicyV32, dict]:
    nav_v23, vb = _make_synthetic_v23()
    cnet = VisualCombatControllerNet()
    rnet = RoundVisualSpikeAndHudNet()
    pol28 = HierarchicalTacticalSmoothPPOPolicyV28(nav_v23, cnet, rnet, seed=101)
    pol29 = HierarchicalAutonomousMatchPolicyV29(pol28, seed=101)
    pol30 = HierarchicalAutonomousUtilityMatchPolicyV30(pol29, seed=101)
    lib = PublicStaticMultimapLibraryV31()
    pol31 = HierarchicalAutonomousMultimap3DPolicyV31(pol30, static_lib=lib, seed=101)
    pol32 = HierarchicalAutonomousFourAgentMultimapPolicyV32(pol31, seed=101).eval()
    return pol32, vb


def test_v32_triple_zero_external_agent_map_and_intent_contract():
    init_params = set(inspect.signature(HierarchicalAutonomousFourAgentMultimapActorV32.__init__).parameters.keys())
    decide_params = set(inspect.signature(HierarchicalAutonomousFourAgentMultimapActorV32.decide).parameters.keys())
    forbidden = {
        "agent_id",
        "agent_key",
        "agent_name",
        "player_agent",
        "player_agent_key",
        "role_archetype",
        "map_id",
        "map_key",
        "map_name",
        "active_map",
        "intent",
        "round_intent",
        "role",
        "site",
        "plant_spot_xz",
        "credits",
        "hp",
        "info",
        "match_spec",
    }
    assert init_params.isdisjoint(forbidden)
    assert decide_params.isdisjoint(forbidden)
    assert AGENT_NAMES_V32 == ("phoenix", "omen", "kayo", "sage")
    assert MAP_NAMES_V31 == ("lotus", "ascent", "bind", "haven")
    assert UTILITY_MATCH_ACTION_SIZES == (3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)


def test_base0_pure_screen_4agent_and_self_hp_tier_decoding():
    hud_net = Autonomous4AgentHudNetV32().eval()
    batch = torch.randint(0, 255, (4, 3, 150, 280), dtype=torch.uint8)
    out = hud_net(batch)
    assert out["agent_id_logits"].shape == (4, 4)
    assert out["self_hp_tier_logits"].shape == (4, 4)
    assert out["slot_c_logits"].shape == (4, 3)
    assert out["slot_q_logits"].shape == (4, 3)
    assert out["slot_e_logits"].shape == (4, 3)

    for idx, ag in enumerate(AGENT_NAMES_V32):
        hp_t = idx  # 0..3
        cqe = (min(2, idx), (idx + 1) % 3, (idx + 2) % 3)
        rgb = _render_synthetic_v32_hud_rgb(ag, hp_tier=hp_t, charges_cqe=cqe, ally_injured=(idx % 2 == 1), kayo_suppressed=(ag == "kayo"))
        ag_p, hp_p, pips, inj, sup = Autonomous4AgentHudNetV32.chromatic_emblem_prior_np(rgb)
        assert AGENT_NAMES_V32[int(np.argmax(ag_p))] == ag
        assert int(np.argmax(hp_p)) == hp_t
        assert pips == cqe
        assert inj is (idx % 2 == 1)
        assert sup is (ag == "kayo")


def test_layer1_4agent_commander_site_c_mask_and_weapon_first_economy():
    net = FourAgentMultimapCommanderNet(MACRO_V32_STATE_DIM).eval()
    st = torch.zeros((2, MACRO_V32_STATE_DIM), dtype=torch.float32)
    st[0, 51] = 0.0  # 2-site map -> mask Site C!
    st[1, 51] = 1.0  # 3-site Haven -> unlock Site C!
    buy_lg, macro_lg, util_lg, val = net(st)
    assert buy_lg.shape == (2, 9)
    assert macro_lg.shape == (2, 10)
    assert util_lg.shape == (2, 10)
    assert val.shape == (2,)
    for c_idx in SITE_C_MACRO_INDICES:
        assert float(macro_lg[0, c_idx].item()) <= -1e8
        assert float(macro_lg[1, c_idx].item()) > -1e5

    # 1. Weapon-first invariant: at $3900 bare Classic, EVERY agent buys Vandal (5) before any C/Q/E utility!
    for ag in AGENT_NAMES_V32:
        sc_gun_first = _make_sc32(ag, phase="buy_phase", weapon="classic", shield="none", credits=3900, slot_c=0, slot_q=0, slot_e=1)
        assert compute_optimal_v32_4agent_economy_and_utility_buy(sc_gun_first) == 5

    # 2. Role-specific surplus utility shop once Vandal+Heavy are equipped:
    # - Sage ($600 left, C=0, Q=0, E=1) -> buys Barrier Orb C ($400, slot 6) first, never buys E (max_e=1)!
    sc_sage = _make_sc32("sage", phase="buy_phase", weapon="vandal", shield="heavy", credits=800, slot_c=0, slot_q=0, slot_e=1)
    assert compute_optimal_v32_4agent_economy_and_utility_buy(sc_sage) == 6
    sc_sage_full_cq = _make_sc32("sage", phase="buy_phase", weapon="vandal", shield="heavy", credits=800, slot_c=1, slot_q=2, slot_e=1)
    assert compute_optimal_v32_4agent_economy_and_utility_buy(sc_sage_full_cq) == 0

    # - Omen ($800 left, C=1, Q=1, E=2) -> buys 2nd Shrouded Step C ($100, max_c=2 -> slot 6)!
    sc_omen_2nd_c = _make_sc32("omen", phase="buy_phase", weapon="vandal", shield="heavy", credits=800, slot_c=1, slot_q=1, slot_e=2)
    assert compute_optimal_v32_4agent_economy_and_utility_buy(sc_omen_2nd_c) == 6

    # - KAY/O ($800 left, C=1, Q=1, E=1) -> buys 2nd FLASH/drive Q ($250, max_q=2 -> slot 7), never buys E (max_e=1)!
    sc_kayo_2nd_q = _make_sc32("kayo", phase="buy_phase", weapon="vandal", shield="heavy", credits=800, slot_c=1, slot_q=1, slot_e=1)
    assert compute_optimal_v32_4agent_economy_and_utility_buy(sc_kayo_2nd_q) == 7

    # 3. Exhaustive 4-Agent x {attacker, defender} x {round_active, post_plant} Layer-1 strategic intent smoke check!
    from valorant_lab.navigation.hierarchical_v32_4agents import Layer1FourAgentMultimapMacroBrain
    for ag in AGENT_NAMES_V32:
        for side in ("attacker", "defender"):
            for ph in ("round_active", "post_plant"):
                brain = Layer1FourAgentMultimapMacroBrain()
                sc_test = _make_sc32(ag, side=side, phase=ph, ally_alive=1, slot_c=1, slot_q=1, slot_e=1)
                role = "attacker" if side == "attacker" else ("defender_retake" if ph == "post_plant" else "defender_hold")
                u_intent = brain.select_four_agent_utility_intent(
                    "ascent", sc_test, role, "A", (-16.6, 4.05), 30, pure_in_defuse=False,
                )
                assert 0 <= int(u_intent) <= 9


def test_layer2_all_4_agents_zero_harm_gates_and_3d_solvers():
    lib = PublicStaticMultimapLibraryV31()
    sm_ascent = PublicShadowMapClearer3D("ascent", lib)
    vis_calm = VisualFieldUtilityState(False, 140.0, 0.0, 0, 0.0, 0.0, 0, False)
    pose_choke = {"valid": True, "x": 4.4, "z": 6.05, "yaw": -58.0}
    empty_team = {"allies_world": [], "guard_allies_world": [], "allies_span_world": [], "allies_count_A": 0}

    # 1. Phoenix Blaze (C): approves solo crossfire flame wall, VETOES when an ally stands in the 20m flame wall corridor!
    sc_ph = _make_sc32("phoenix", ally_alive=1, slot_c=1, slot_q=1, slot_e=2)
    pl_blaze_ok = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_ph, 1, vis_calm, pose_choke, empty_team, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.05, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_blaze_ok.approved is True and pl_blaze_ok.utility_slot == 1

    team_in_corridor = {
        "allies_world": [(-6.0, 3.0, False, "A")],
        "guard_allies_world": [(-6.0, 3.0, False, "A")],
        "allies_span_world": [],
        "allies_count_A": 1,
    }
    sc_ph_team = _make_sc32("phoenix", ally_alive=2, slot_c=1)
    pl_blaze_veto = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_ph_team, 1, vis_calm, pose_choke, team_in_corridor, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.05, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_blaze_veto.approved is False and "blaze" in pl_blaze_veto.veto_reason

    # 2. Omen Dark Cover (E) onto +4.25m Ascent A Heaven & Paranoia (Q) Zero-Team-Hit Gate!
    sc_om = _make_sc32("omen", ally_alive=1, slot_c=2, slot_q=1, slot_e=2)
    pl_dc = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_om, 1, vis_calm, pose_choke, empty_team, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.05, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_dc.approved is True and pl_dc.utility_slot in (2, 3)

    pl_para_ok = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_om, 2, vis_calm, pose_choke, empty_team, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.05, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_para_ok.approved is True and pl_para_ok.utility_slot == 4

    sc_om_team = _make_sc32("omen", ally_alive=2, slot_q=1)
    pl_para_veto = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_om_team, 2, vis_calm, pose_choke, team_in_corridor, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.05, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_para_veto.approved is False and "paranoia" in pl_para_veto.veto_reason

    # 3. KAY/O ZERO/point (E) suppression blade & Gate L2-A live-threat veto!
    sc_ko = _make_sc32("kayo", ally_alive=1, slot_c=1, slot_q=2, slot_e=1)
    pl_zp = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_ko, 6, vis_calm, pose_choke, empty_team, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.05, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_zp.approved is True and pl_zp.utility_slot == 2

    pl_zp_under_fire = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_ko, 6, vis_calm, pose_choke, empty_team, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=True, enemy_prob=0.92, under_fire=True, is_planting_or_defusing=False,
    )
    assert pl_zp_under_fire.approved is False and pl_zp_under_fire.veto_reason == "gate_l2a_live_threat_keep_rifle"

    # 4. Sage Wall-Defuse Barrier (C) ally-trap veto & Safe-Cover Self-Heal (E)!
    pose_spike = {"valid": True, "x": -18.8, "z": -3.95, "yaw": -90.0}
    sc_sa_def = _make_sc32("sage", side="defender", phase="post_plant", ally_alive=1, slot_c=1, slot_q=2, slot_e=1, hp_tier=0)
    pl_wall_ok = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_sa_def, 9, vis_calm, pose_spike, empty_team, sm_ascent,
        site="A", planted_spot_hint_xz=(-19.6, -3.95), in_combat=False, enemy_prob=0.82, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_wall_ok.approved is True and pl_wall_ok.utility_slot == 1

    pl_heal_ok = Layer2FourAgent3DSpatialSafetyPlanner.plan_safe_4agent_3d_utility(
        "ascent", sc_sa_def, 7, vis_calm, pose_spike, empty_team, sm_ascent,
        site="A", planted_spot_hint_xz=None, in_combat=False, enemy_prob=0.05, under_fire=False, is_planting_or_defusing=False,
    )
    assert pl_heal_ok.approved is True and pl_heal_ok.utility_slot == 3


def test_v32_unified_actor_decide_across_4agents_and_checkpoint_roundtrip(tmp_path: Path):
    pol32, vb = _build_synthetic_v32_policy()
    ckpt_path = tmp_path / "checkpoint-tactical-4agent-multimap-v32.pt"
    sha = save_hierarchical_v32_checkpoint(ckpt_path, pol32, vb, metrics={"stage": "v32_unit_test"})
    loaded = load_hierarchical_v32_policy(ckpt_path, expected_sha=sha, device="cpu")
    assert loaded.schema == HIER_V32_SCHEMA

    for idx, (ag, mkey) in enumerate(zip(AGENT_NAMES_V32, MAP_NAMES_V31)):
        loc = _MockMultimapLocalizer(map_key=mkey, x=0.0, z=0.0, yaw=0.0)
        actor = HierarchicalAutonomousFourAgentMultimapActorV32(loc, loaded, device="cpu")
        rgb = _render_synthetic_v32_hud_rgb(ag, hp_tier=2, charges_cqe=(1, 1, 1))
        mm = np.full((224, 224, 3), 118, dtype=np.uint8)
        obs = PublicUtilityMatchObservation(
            episode_id=f"ep-{ag}-{mkey}-{idx}",
            frame_id=1,
            capture_time=0.05,
            dt=0.05,
            rgb=rgb,
            minimap=mm,
            hud=HUD,
            previous_action=UTILITY_MATCH_NOOP,
        )
        act11, meta = actor.decide(obs)
        assert len(act11) == 11
        assert all(0 <= v < n for v, n in zip(act11, UTILITY_MATCH_ACTION_SIZES))
        assert meta["recognized_agent"] == ag
        assert meta["recognized_map"] == mkey
        assert meta["observation_version"] if "observation_version" in meta else FOUR_AGENT_OBS_VERSION == "tactical-4agent-multimap-public-v1"
