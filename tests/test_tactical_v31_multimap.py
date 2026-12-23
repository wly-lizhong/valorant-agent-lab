"""Self-contained unit, 3D elevation, 3-site Haven masking, safety-gate & zero-privilege contract tests for Stage v31:
ONE Unified 4-Map (`Lotus`, `Ascent`, `Bind`, 3-Site `Haven [A/B/C]`) 3D Tactical Policy & Actor
(`navigation-tactical-multimap-3d-v31`, `tactical-multimap-utility-public-v1`, 11D Action Space).
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from tests.test_tactical_v23_to_v26 import _make_synthetic_v23
from valorant_lab.navigation.hierarchical_v24 import VisualCombatControllerNet
from valorant_lab.navigation.hierarchical_v25 import RoundVisualSpikeAndHudNet
from valorant_lab.navigation.hierarchical_v28_smooth import HierarchicalTacticalSmoothPPOPolicyV28
from valorant_lab.navigation.hierarchical_v29_match import HierarchicalAutonomousMatchPolicyV29, credits_to_bracket
from valorant_lab.navigation.hierarchical_v30_utility import (
    DecodedUtilityMatchScreenState,
    HierarchicalAutonomousUtilityMatchPolicyV30,
    PublicUtilityMatchObservation,
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    VisualFieldUtilityState,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    HIER_V31_SCHEMA,
    MACRO_V31_STATE_DIM,
    MAP_ART_CALIBRATION_V31,
    MAP_NAMES_V31,
    PUBLIC_MULTIMAP_LANDMARKS_V31,
    SITE_C_MACRO_INDICES,
    AutonomousMapRecognitionNet,
    HierarchicalAutonomousMultimap3DActorV31,
    HierarchicalAutonomousMultimap3DPolicyV31,
    JumpLedgeSillMicroCoordinator,
    Layer1MultimapMacroBrain,
    Layer2Multimap3DSpatialSafetyPlanner,
    MultiMapGpuMinimapLocalizer,
    MultimapMacroCommanderNet,
    PublicMinimapTeamTrackerV31,
    PublicShadowMapClearer3D,
    PublicStaticMultimapLibraryV31,
    RevolvingDoorPassThroughCoordinator,
    UniversalMapConditionedSubgoalNet,
    load_hierarchical_v31_policy,
    save_hierarchical_v31_checkpoint,
)
from valorant_lab.navigation.localization import INNER, PoseEstimate, VIEW_METRES
from valorant_lab.navigation.observation import HUD


class _MockMultimapLocalizer:
    def __init__(self, map_key: str = "haven", x: float = -20.95, z: float = -44.85, yaw: float = 90.0):
        self.active_map_key = map_key
        self.active_map_probs = np.eye(4, dtype=np.float32)[MAP_NAMES_V31.index(map_key)]
        self.x = x
        self.z = z
        self.yaw = yaw
        self.previous_match = None
        self.pad = 160

    def reset(self):
        pass

    def locate(self, obs):
        pose = PoseEstimate(
            float(self.x),
            float(self.z),
            float(self.yaw),
            f"{self.active_map_key}-3d-public",
            0.98,
            0.98,
            True,
            "",
            int(obs.frame_id),
            float(obs.capture_time),
        )
        return pose, {"match_margin": 0.55, "recognized_map": self.active_map_key}


def _make_screen_state(
    side: str = "attacker",
    phase: str = "round_active",
    weapon: str = "vandal",
    shield: str = "heavy",
    credits: int = 1200,
    spike_status: str = "carrying_spike",
    ally_alive: int = 3,
    enemy_alive: int = 3,
    is_force: bool = False,
    lt7s: bool = False,
    smoke_c: int = 1,
    molly_q: int = 1,
    flash_e: int = 2,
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


def _render_synthetic_minimap_from_official_png(map_key: str, world_x: float, world_z: float, yaw_deg: float) -> np.ndarray:
    nav_dir = Path(__file__).resolve().parents[1] / "nav-assets"
    cal = MAP_ART_CALIBRATION_V31[map_key]
    raw = (nav_dir / f"{map_key}.png").read_bytes()
    rgba = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    rgba_f = rgba[:, :, [2, 1, 0, 3]].astype(np.float32) / 255.0
    alpha = rgba_f[..., 3:4] * 0.95
    art = rgba_f[..., :3] * np.array([0.95, 0.97, 1.0], dtype=np.float32) * alpha + np.array([0.025, 0.04, 0.06], dtype=np.float32) * (1.0 - alpha)
    sc = cal.scale
    pad = 160
    scaled = cv2.resize((art * 255.0).astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
    scaled = cv2.copyMakeBorder(scaled, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(6, 10, 15))

    cx = (world_x / cal.metres_per_texel + cal.origin_xy[0]) * sc + pad
    cy = (world_z / cal.metres_per_texel + cal.origin_xy[1]) * sc + pad
    u0 = int(round(cx - INNER / 2.0))
    v0 = int(round(cy - INNER / 2.0))

    mm = np.full((224, 224, 3), (6, 10, 15), dtype=np.uint8)
    mm[3:221, 3:221] = scaled[v0 : v0 + INNER, u0 : u0 + INNER]

    # Rasterize crisp white ego arrow at center [98:126, 98:126] matching Godot's half-pixel sample convention
    yy, xx = np.mgrid[:28, :28]
    samples = np.stack((xx + 0.5, yy + 0.5), -1)
    ang = math.radians(yaw_deg)
    f = np.array([math.sin(ang), -math.cos(ang)])
    side = np.array([-f[1], f[0]])
    pts = np.array([f * 8.5, -f * 4.5 - side * 5.5, -f * 4.5 + side * 5.5]) + 14.0
    signs, dists = [], []
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        v = b - a
        r = samples - a
        signs.append(v[0] * r[..., 1] - v[1] * r[..., 0])
        t = np.clip((r * v).sum(-1) / (v @ v), 0.0, 1.0)
        dists.append(np.linalg.norm(r - t[..., None] * v, axis=-1))
    signs_np = np.stack(signs)
    arrow_mask = ((signs_np >= 0).all(0) | (signs_np <= 0).all(0)) & (np.min(dists, axis=0) > 0.65)
    mm[98:126, 98:126][arrow_mask] = (248, 250, 252)
    return mm


def test_v31_zero_external_map_id_and_zero_external_intent_contract():
    init_params = set(inspect.signature(HierarchicalAutonomousMultimap3DActorV31.__init__).parameters.keys())
    decide_params = set(inspect.signature(HierarchicalAutonomousMultimap3DActorV31.decide).parameters.keys())
    forbidden = {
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
        "info",
        "match_spec",
    }
    assert init_params.isdisjoint(forbidden)
    assert decide_params.isdisjoint(forbidden)
    assert MAP_NAMES_V31 == ("lotus", "ascent", "bind", "haven")
    assert UTILITY_MATCH_ACTION_SIZES == (3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)


def test_base0_pure_screen_4map_recognition_and_ncc_pose_accuracy():
    nav_dir = Path(__file__).resolve().parents[1] / "nav-assets"
    loc = MultiMapGpuMinimapLocalizer(nav_dir, device="cpu", verify_sha256=True)
    rec_net = AutonomousMapRecognitionNet().eval()

    probes = [
        ("lotus", -14.4, 18.2, 8.0),
        ("ascent", 4.4, 6.05, -58.0),
        ("bind", 5.55, 21.85, -4.0),
        ("haven", -20.95, -44.85, 90.0),
    ]
    for idx, (mkey, wx, wz, wyaw) in enumerate(probes):
        mm = _render_synthetic_minimap_from_official_png(mkey, wx, wz, wyaw)
        rgb = np.full((150, 280, 3), 72, dtype=np.uint8)
        obs = PublicUtilityMatchObservation(
            episode_id=f"ep-{mkey}-{idx}",
            frame_id=1,
            capture_time=0.05,
            dt=0.05,
            rgb=rgb,
            minimap=mm,
            hud=HUD,
            previous_action=UTILITY_MATCH_NOOP,
        )
        pose, meta = loc.locate(obs, rgb_for_map_rec=rgb, map_rec_net=rec_net)
        assert meta["recognized_map"] == mkey
        assert pose.valid is True
        assert math.hypot(pose.x - wx, pose.z - wz) <= 0.35
        assert abs(((pose.yaw - wyaw + 180.0) % 360.0) - 180.0) <= 3.0


def test_base0_3site_haven_team_tracker_and_clamped_spike_ray_projection():
    lib = PublicStaticMultimapLibraryV31()
    sm_haven = PublicShadowMapClearer3D("haven", lib)
    tr = PublicMinimapTeamTrackerV31()

    mm = np.full((224, 224, 3), 118, dtype=np.uint8)
    # Place clamped friendly cyan dot on North-East rim toward Site A (-5.95, -90.85 from CT (-20.95, -44.85) -> rad >= 92px) and South-East rim toward Site C (-4.45, +2.65)
    mm[18:22, 134:138] = (20, 225, 220)   # Clamped North-East -> Site A
    mm[202:206, 134:138] = (20, 225, 220) # Clamped South-East -> Site C
    # Clamped gold Dropped Spike on far due-North rim (y=13..17, x=110..114 inside 'N' badge column -> projects North toward Site A!)
    mm[13:17, 110:114] = (245, 198, 28)

    clean_mm, raw_det = tr.extract_and_inpaint_minimap(mm)
    assert len(raw_det["allies_px"]) == 2
    assert len(raw_det["gold_px"]) == 1
    # Verify 2px neutral floor inpainting wiped the due-North gold/cyan markers
    assert int(clean_mm[15, 112, 0]) < 160

    # Verify Ascent daylight skybox patch ([163, 184, 216] at y_vp=14..21) NEVER false-triggers incoming_enemy_flash!
    from valorant_lab.navigation.hierarchical_v30_utility import FirstPersonVisualUtilityDetector
    rgb_ascent_sky = np.full((150, 280, 3), (92, 88, 82), dtype=np.uint8)
    rgb_ascent_sky[34:42, 128:150] = (163, 184, 216)
    assert FirstPersonVisualUtilityDetector.inspect_viewport(rgb_ascent_sky).incoming_enemy_flash is False

    info = tr.update_world_situational_awareness(
        -20.95,
        -44.85,
        raw_det,
        map_key="haven",
        shadow_map=sm_haven,
        is_attacker=True,
        spike_status="friendly_spike_dropped",
        ally_alive_hud=3,
    )
    assert info["allies_count_A"] == 1
    assert info["allies_count_C"] == 1
    assert info["allies_count_B"] == 0
    assert info["dropped_spike_clamped"] is True
    assert info["dropped_spike_xz"] is not None
    iz, ix = sm_haven.world_to_grid(info["dropped_spike_xz"][0], info["dropped_spike_xz"][1])
    assert bool(sm_haven.walkable[iz, ix]) is True


def test_layer1_haven_3site_1_1_1_antistack_and_3site_retake_pivot_and_site_c_masking():
    net = MultimapMacroCommanderNet(MACRO_V31_STATE_DIM).eval()
    st = torch.zeros((2, MACRO_V31_STATE_DIM), dtype=torch.float32)
    st[0, 51] = 0.0  # 2-site map (Lotus/Ascent/Bind): site_C_valid == 0
    st[1, 51] = 1.0  # 3-site map (Haven): site_C_valid == 1
    _, macro_lg, _, _ = net(st)
    for c_idx in SITE_C_MACRO_INDICES:
        assert float(macro_lg[0, c_idx].item()) <= -1e8
        assert float(macro_lg[1, c_idx].item()) > -1e5

    lib = PublicStaticMultimapLibraryV31()
    sm_haven = PublicShadowMapClearer3D("haven", lib)
    brain = Layer1MultimapMacroBrain()
    sc_def = _make_screen_state(side="defender", phase="buy_phase", spike_status="none")

    # Teammates cover A and C on Haven -> Layer 1 MUST assign Player to Site B (1-1-1 anti-stack)!
    team_ac = {
        "allies_world": [], "guard_allies_world": [],
        "allies_count_A": 1, "allies_count_B": 0, "allies_count_C": 1,
        "ally_combat_A": False, "ally_combat_B": False, "ally_combat_C": False,
        "ally_death_A": False, "ally_death_B": False, "ally_death_C": False,
    }
    intent_b, _ = brain.synthesize_multimap_intent(
        "haven", sc_def, (-20.95, -44.85), team_ac, sm_haven,
        round_step_idx=2, macro_mode_idx=0, spike_planted_latched=False,
        own_planted_pose_xz=None, last_own_defuse_pose_xz=None,
        in_combat=False, search_ring_idx=0, spike_vis_prob=None,
    )
    assert intent_b.site == "B"

    # Post-plant 3-site retake pivot: finished searching B with sp_vis_prob=0.05 -> pivots to nearest unchecked site (A or C), then 3rd site!
    sc_pp = _make_screen_state(side="defender", phase="post_plant", spike_status="none")
    b_center = PUBLIC_MULTIMAP_LANDMARKS_V31["haven"]["site_centers"]["B"]
    intent_p1, _ = brain.synthesize_multimap_intent(
        "haven", sc_pp, b_center, team_ac, sm_haven,
        round_step_idx=60, macro_mode_idx=0, spike_planted_latched=True,
        own_planted_pose_xz=None, last_own_defuse_pose_xz=None,
        in_combat=False, search_ring_idx=4, spike_vis_prob=0.05,
    )
    first_pivot = intent_p1.site
    assert first_pivot in ("A", "C")

    p1_center = PUBLIC_MULTIMAP_LANDMARKS_V31["haven"]["site_centers"][first_pivot]
    intent_p2, _ = brain.synthesize_multimap_intent(
        "haven", sc_pp, p1_center, team_ac, sm_haven,
        round_step_idx=140, macro_mode_idx=0, spike_planted_latched=True,
        own_planted_pose_xz=None, last_own_defuse_pose_xz=None,
        in_combat=False, search_ring_idx=4, spike_vis_prob=0.05,
    )
    assert intent_p2.site == ("C" if first_pivot == "A" else "A")


def test_layer2_universal_subgoal_net_zero_runtime_astar_and_3d_elevation_pitch_preaim():
    lib = PublicStaticMultimapLibraryV31()
    unet = UniversalMapConditionedSubgoalNet(map_res=160).eval()

    # 1. Single shared weight set predicts valid in-bounds walkable 3-scale subgoals across ALL 4 maps (`0` runtime A*)
    with torch.no_grad():
        for mkey in MAP_NAMES_V31:
            lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]
            s6_t = torch.from_numpy(lib.static_6ch[mkey])[None]
            b4_t = torch.tensor([lib.bounds[mkey]], dtype=torch.float32)
            p_t = torch.tensor([lm["barrier_stage"]["A"]], dtype=torch.float32)
            g_t = torch.tensor([lm["site_centers"]["A"]], dtype=torch.float32)
            qs, qn, qm, cp, jp, _, _ = unet(s6_t, p_t, g_t, b4_t, use_local_peak=True, return_aux=True)
            x0, x1, z0, z1 = lib.bounds[mkey]
            assert x0 <= float(qs[0, 0].item()) <= x1 and z0 <= float(qs[0, 1].item()) <= z1
            assert 0.0 <= float(cp[0].item()) <= 1.0
            assert 0.0 <= float(jp[0].item()) <= 1.0

    # 2. 3D Elevation Headshot-Line Pre-Aim Pitch (`<= 4.0 deg` vs true 3D head-to-eye angle!)
    sm_ascent = PublicShadowMapClearer3D("ascent", lib)
    # Ascent A Main (4.4, +0.20m, 6.05) pre-aiming A Heaven (-31.6, +4.25m, 0.05): true atan2(4.05, 36.5) = +6.33 deg!
    brg_heav = math.degrees(math.atan2(-31.6 - 4.4, -(0.05 - 6.05)))
    p3d_heav = sm_ascent.query_3d_preaim_pitch_deg(4.4, 6.05, brg_heav, (-31.6, 0.05), explicit_hold_point=True)
    true_heav_deg = math.degrees(math.atan2(4.25 - 0.20, math.hypot(-31.6 - 4.4, 0.05 - 6.05)))
    assert abs(p3d_heav - true_heav_deg) <= 1.5

    sm_bind = PublicShadowMapClearer3D("bind", lib)
    # Bind B Hookah upper (5.55, +2.40m, 21.85) looking down toward B Default (1.05, +0.40m, 0.85): negative depressed pitch!
    brg_b = math.degrees(math.atan2(1.05 - 5.55, -(0.85 - 21.85)))
    p3d_bind = sm_bind.query_3d_preaim_pitch_deg(5.55, 21.85, brg_b, (1.05, 0.85), explicit_hold_point=True)
    true_bind_deg = math.degrees(math.atan2(0.40 - 2.40, math.hypot(1.05 - 5.55, 0.85 - 21.85)))
    assert p3d_bind < -3.0 and abs(p3d_bind - true_bind_deg) <= 1.5

    sm_lotus = PublicShadowMapClearer3D("lotus", lib)
    assert abs(sm_lotus.query_3d_preaim_pitch_deg(-14.4, 18.2, 0.0, (-14.4, 10.0))) < 1e-4

    # 3. 3D Gate L2-B High-Elevation Smoke (+4.25m Ascent A Heaven ~36m away) & 3D Molly Ally Veto
    sc_atk = _make_screen_state(side="attacker", phase="round_active", ally_alive=1)
    vu_ok = VisualFieldUtilityState(False, 140.0, 0.0, 0, 0.0, 0.0, 0, False)
    sm_plan = Layer2Multimap3DSpatialSafetyPlanner.plan_safe_3d_utility_lineup(
        "ascent", 1, sc_atk, vu_ok, {"valid": True, "x": 2.4, "z": 3.05, "yaw": -85.0},
        {"guard_allies_world": []}, sm_ascent, site="A", planted_spot_hint_xz=None,
        in_combat=False, enemy_prob=0.0, under_fire=False, is_planting_or_defusing=False,
    )
    assert sm_plan.approved is True and sm_plan.utility_slot == 1 and sm_plan.lineup_pitch_deg > 12.0


def test_layer3_bind_hookah_sill_jump_settle_and_lotus_revolving_door_coordinator():
    lib = PublicStaticMultimapLibraryV31()
    sm_bind = PublicShadowMapClearer3D("bind", lib)
    jmp = JumpLedgeSillMicroCoordinator()

    on, j_bit, mod_ov, v_yaw = jmp.step(
        "bind", (5.25, 18.2), 0.0, np.array([5.25, 15.5], dtype=np.float32), np.array([1.05, 0.85], dtype=np.float32), sm_bind, 0.85
    )
    assert on is True and j_bit == 1 and mod_ov == 2 and v_yaw is not None
    assert jmp.fire_settle_locked is True
    # Drain vault frames and verify 5-step (0.25s) post-landing rifle settle lock engages
    for _ in range(2):
        jmp.step("bind", (5.25, 16.5), 0.0, np.array([5.25, 13.5], dtype=np.float32), np.array([1.05, 0.85], dtype=np.float32), sm_bind, 0.1)
    assert jmp.post_land_settle_steps == 5 and jmp.fire_settle_locked is True

    # Lotus RevolvingDoor Pass-Through Coordinator: A Tree (1.20, 19.35) -> sealed south chamber (2.25, 21.65)
    door = RevolvingDoorPassThroughCoordinator()
    d_on, d_wp, d_int, d_hold = door.step("lotus", (1.20, 19.35), (2.25, 21.65), in_combat=False)
    assert d_on is True and d_int == 1 and d_hold is True  # Immediately within 2.15m of ButtonA (0.19, 20.45)!


def test_v31_unified_checkpoint_roundtrip_and_full_actor_step_across_4_maps(tmp_path):
    v23, v23_dict = _make_synthetic_v23()
    pol28 = HierarchicalTacticalSmoothPPOPolicyV28(v23, VisualCombatControllerNet(), RoundVisualSpikeAndHudNet(), seed=11)
    pol29 = HierarchicalAutonomousMatchPolicyV29(pol28, seed=11)
    pol30 = HierarchicalAutonomousUtilityMatchPolicyV30(pol29, seed=11)
    lib = PublicStaticMultimapLibraryV31()
    pol31 = HierarchicalAutonomousMultimap3DPolicyV31(pol30, static_lib=lib, seed=11).eval()

    ckpt_p = tmp_path / "checkpoint-tactical-multimap-3d-v31.pt"
    sha = save_hierarchical_v31_checkpoint(ckpt_p, pol31, v23_dict, metrics={"stage": "v31-unit-test"})
    loaded = load_hierarchical_v31_policy(ckpt_p, expected_sha=sha, device="cpu")
    assert loaded.schema == HIER_V31_SCHEMA

    for mkey, sx, sz in (("lotus", -14.4, 18.2), ("ascent", 4.4, 6.05), ("bind", 5.55, 21.85), ("haven", -20.95, -44.85)):
        mock_loc = _MockMultimapLocalizer(map_key=mkey, x=sx, z=sz, yaw=0.0)
        actor = HierarchicalAutonomousMultimap3DActorV31(mock_loc, loaded, device="cpu")
        obs = PublicUtilityMatchObservation(
            episode_id=f"ep-actor-{mkey}",
            frame_id=1,
            capture_time=0.05,
            dt=0.05,
            rgb=np.full((150, 280, 3), 64, dtype=np.uint8),
            minimap=np.full((224, 224, 3), 118, dtype=np.uint8),
            hud=HUD,
            previous_action=UTILITY_MATCH_NOOP,
        )
        act11, dec = actor.decide(obs)
        assert len(act11) == 11
        assert dec["recognized_map"] == mkey
        assert dec["active_sites"] == (["A", "B", "C"] if mkey == "haven" else ["A", "B"])
