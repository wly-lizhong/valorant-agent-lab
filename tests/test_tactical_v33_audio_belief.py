"""Self-contained unit, Quad-Zero Pure-Sensory contract, Zero-Acoustic-Wallhack, Rayleigh-ILD + Blauert Pinna 360-deg
Binaural Audio Perception, ConvGRU 3-6s Occluded Spatial Belief Memory, Stealth Discipline (`ShiftWalkTimeoutLosses == 0`),
1v1 Fake-Defuse Bait, Audio-Cue Cover Hold, 5-Gate Zero-FF Smoke Suppression, and Unified Checkpoint roundtrip tests
for Stage v33 (`navigation-tactical-audio-belief-v33`, `tactical-audio-belief-public-v1`, 11D Action Space).
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_tactical_v31_multimap import _MockMultimapLocalizer
from tests.test_tactical_v32_4agents import (
    _build_synthetic_v32_policy,
    _make_sc32,
    _render_synthetic_v32_hud_rgb,
)
from valorant_lab.navigation.hierarchical_v28_smooth import (
    ContinuousHIDMouseController,
    HumanInputStabilizer,
)
from valorant_lab.navigation.hierarchical_v30_utility import (
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    VisualFieldUtilityState,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    MAP_NAMES_V31,
    PublicShadowMapClearer3D,
    SITE_C_MACRO_INDICES,
)
from valorant_lab.navigation.hierarchical_v32_4agents import save_hierarchical_v32_checkpoint
from valorant_lab.navigation.hierarchical_v33_audio_belief import (
    AUDIO_BELIEF_OBS_VERSION,
    AZIMUTH_SECTORS_V33,
    BINAURAL_ENVELOPE_SCHEMA,
    HIER_V33_SCHEMA,
    MACRO_V33_STATE_DIM,
    SOUND_EVENT_NAMES_V33,
    TACTICAL_POSTURE_NAMES_V33,
    AudioBeliefMacroCommanderNetV33,
    AudioCueCoverHoldCoordinatorV33,
    BinauralAudioPerceptionNetV33,
    ConvGRUCell2d,
    FakeDefuseBaitMicroControllerV33,
    HierarchicalAutonomousAudioBeliefActorV33,
    HierarchicalAutonomousAudioBeliefPolicyV33,
    Layer2AudioBelief3DSpatialPlannerV33,
    PublicAudioBeliefObservationV33,
    StealthDisciplineCoordinatorV33,
    TemporalSpatialBeliefMemoryV33,
    build_v33_from_v32_checkpoint,
    extract_public_binaural_tensor,
    load_hierarchical_v33_policy,
    relative_yaw_deg_to_sector12,
    save_hierarchical_v33_checkpoint,
)
from valorant_lab.navigation.observation import HUD

_PROFILES_8 = np.array([
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    [0.24, 0.95, 1.00, 0.36, 0.22, 0.18, 0.15, 0.14],
    [1.00, 0.82, 0.28, 0.18, 0.16, 0.15, 0.14, 0.13],
    [0.68, 0.66, 0.74, 0.78, 0.82, 1.00, 0.80, 0.76],
    [0.12, 0.14, 0.20, 0.42, 1.00, 0.84, 0.24, 0.16],
    [0.10, 0.11, 0.13, 0.16, 0.24, 0.48, 0.92, 1.00],
    [0.44, 0.20, 0.24, 1.00, 0.26, 0.64, 0.22, 0.18],
], dtype=np.float32)

_RMAX_7 = [0.0, 32.5, 32.5, 55.0, 34.0, 34.0, 36.0]


def _synthesize_csharp_binaural_envelope(
    kind_id: int,
    rel_yaw_deg: float,
    dist_m: float,
    wall_occluded: bool = False,
) -> np.ndarray:
    """Exact mirror of C# `ComputeBinauralAudioForSeat` for deterministic unit testing."""
    out = np.zeros((2, 8, 3), dtype=np.float32)
    if kind_id == 0:
        return out
    rmax = _RMAX_7[kind_id]
    if dist_m > rmax:
        return out
    norm_r = dist_m / rmax
    dist_gain = (1.0 / (1.0 + (dist_m / 9.0) ** 2)) * max(0.0, 1.0 - norm_r * norm_r)
    phi = math.radians(rel_yaw_deg)
    sin_p, cos_p = math.sin(phi), math.cos(phi)
    prof = _PROFILES_8[kind_id]
    for f in range(8):
        frac_f = f / 7.0
        alpha = 0.30 + 0.42 * frac_f
        gain_l = 1.0 - alpha * sin_p
        gain_r = 1.0 + alpha * sin_p
        comb_sign = 1.0 if (f % 2 == 0) else -1.0
        pinna = 1.0 + 0.26 * comb_sign * cos_p
        wall_flt = (0.74 - 0.30 * frac_f) if wall_occluded else 1.0
        common = dist_gain * float(prof[f]) * pinna * wall_flt
        out[0, f, 2] = min(1.0, round(common * gain_l, 5))
        out[1, f, 2] = min(1.0, round(common * gain_r, 5))
    return out


def _make_vis_util(*, smoke_prob: float = 0.0, crimson_px: int = 0, flash: bool = False) -> VisualFieldUtilityState:
    return VisualFieldUtilityState(
        flash,
        15.0 if flash else 140.0,
        0.0,
        12 if flash else 0,
        smoke_prob,
        0.0,
        crimson_px,
        False,
    )


def test_quad_zero_pure_sensory_and_zero_wallhack_contract():
    init_params = set(inspect.signature(HierarchicalAutonomousAudioBeliefActorV33.__init__).parameters)
    decide_params = set(inspect.signature(HierarchicalAutonomousAudioBeliefActorV33.decide).parameters)
    forbidden = {
        "agent_id", "agent_key", "player_agent",
        "map_id", "map_key", "round_task_intent",
        "role", "site", "info", "enemy_positions", "sound_world_pos",
    }
    assert forbidden.isdisjoint(init_params)
    assert forbidden.isdisjoint(decide_params)

    # Valid headphone envelope passes cleanly; Silent probe produces exact 0.0f max diff
    silent_payload = {
        "schema": BINAURAL_ENVELOPE_SCHEMA,
        "ears": 2,
        "bands": 8,
        "subticks": 3,
        "envelope": [0.0] * 48,
    }
    t_sil = extract_public_binaural_tensor(silent_payload)
    assert t_sil.shape == (2, 8, 3)
    assert float(np.max(np.abs(t_sil))) == 0.0

    # Any world coordinate / emitter leak is strictly rejected
    with pytest.raises(ValueError, match="Zero-Acoustic-Wallhack violation"):
        extract_public_binaural_tensor({**silent_payload, "world_pos": [1.0, 0.0, 2.0]})


def test_binaural_audio_perception_net_and_360deg_wall_invariant_azimuth():
    net = BinauralAudioPerceptionNetV33().eval()
    batch = torch.rand(4, 2, 8, 3)
    out = net(batch)
    assert out["audio_emb"].shape == (4, 32)
    assert out["event_logits"].shape == (4, len(SOUND_EVENT_NAMES_V33))
    assert out["sector_logits"].shape == (4, AZIMUTH_SECTORS_V33)
    assert out["sin_cos"].shape == (4, 2)
    assert out["dist_logits"].shape == (4, 4)
    assert out["occ_logit"].shape == (4,)

    # Verify closed-form Rayleigh-ILD + Blauert 2nd-diff pinna comb recovers all 6 classes & all 12 360-deg sectors
    # across both direct LOS and through-wall diffraction (>98% accuracy!)
    total = 0
    ev_ok = 0
    sec_ok = 0
    for kind_id in range(1, 7):
        for sec_gt in range(12):
            yaw_gt = float(((sec_gt * 30.0 + 180.0) % 360.0) - 180.0)
            for occ in (False, True):
                env = _synthesize_csharp_binaural_envelope(kind_id, yaw_gt, dist_m=12.5, wall_occluded=occ)
                ev_p, sec_p, yaw_hat, d_hat, _, occ_p = BinauralAudioPerceptionNetV33.psychoacoustic_prior_np(env)
                total += 1
                if int(np.argmax(ev_p)) == kind_id:
                    ev_ok += 1
                if relative_yaw_deg_to_sector12(yaw_hat) == sec_gt:
                    sec_ok += 1
                assert abs(d_hat - 12.5) <= 2.5
                assert (occ_p >= 0.5) == occ
    assert ev_ok / total >= 0.98
    assert sec_ok / total >= 0.98


def test_convgru_spatial_belief_memory_3to6s_occlusion_and_friendly_exclusion():
    pol32, _ = _build_synthetic_v32_policy()
    pol33 = HierarchicalAutonomousAudioBeliefPolicyV33(pol32, seed=731225).eval()
    smap = PublicShadowMapClearer3D("ascent", pol33.static_lib)
    mem = TemporalSpatialBeliefMemoryV33()
    mem.reset("ascent")

    # Step 1: Attacker in Ascent A-Main (-4.2, 1.2) hears/sees enemy gunfire from A-Site Generator direction (-15.6, 3.5)
    pose = {"valid": True, "x": -4.2, "z": 1.2, "yaw": -80.0}
    env_gun = _synthesize_csharp_binaural_envelope(3, rel_yaw_deg=-10.0, dist_m=12.0, wall_occluded=False)
    aud_gun = pol33.decode_binaural_audio(env_gun, "cpu")
    assert aud_gun.event_name == "gunfire"

    s1 = mem.update(
        "ascent", smap, pose, ally_pts=[], audio_state=aud_gun, vis_u=_make_vis_util(crimson_px=16),
        round_step_idx=1, enemy_seen_prob=0.82, enemy_aim_dyaw_deg=-8.0, conv_gru=pol33.belief_conv_gru,
    )
    assert s1["peak_mass"] >= 0.60

    # Steps 2..85 (~4.2s of TOTAL silence while player looks slightly away so blind pocket stays occluded):
    # Belief mass in occluded pocket MUST persist > 0.35 across 4.2s of 0.0 audio!
    aud_sil = pol33.decode_binaural_audio(np.zeros((2, 8, 3), dtype=np.float32), "cpu")
    pose_away = {"valid": True, "x": -4.2, "z": 1.2, "yaw": 25.0}
    for st in range(2, 86):
        s_occ = mem.update(
            "ascent", smap, pose_away, ally_pts=[], audio_state=aud_sil, vis_u=_make_vis_util(),
            round_step_idx=st, enemy_seen_prob=0.0, enemy_aim_dyaw_deg=0.0, conv_gru=pol33.belief_conv_gru,
        )
    assert s_occ["peak_mass"] >= 0.35
    assert mem.get_heatmap_160().shape == (160, 160)

    # Verify Friendly-Minimap Exclusion: footsteps coming from an alive friendly teammate's bearing/range do NOT inject enemy belief!
    mem_ally = TemporalSpatialBeliefMemoryV33()
    mem_ally.reset("ascent")
    pose_a = {"valid": True, "x": 10.4, "z": 13.2, "yaw": -90.0}
    ally_world = [(2.4, 13.2)]  # Friendly teammate 8.0m directly ahead (-90 deg)
    env_step = _synthesize_csharp_binaural_envelope(1, rel_yaw_deg=0.0, dist_m=8.0, wall_occluded=False)
    aud_step = pol33.decode_binaural_audio(env_step, "cpu")
    assert aud_step.event_name == "footstep_run"
    s_ally = mem_ally.update(
        "ascent", smap, pose_a, ally_pts=ally_world, audio_state=aud_step, vis_u=_make_vis_util(),
        round_step_idx=5, enemy_seen_prob=0.0, enemy_aim_dyaw_deg=0.0, conv_gru=pol33.belief_conv_gru,
    )
    assert s_ally["total_audio_events_heard"] == 0
    assert s_ally["peak_mass"] < 0.15


def test_audio_belief_commander_108d_and_site_c_masking():
    cmd = AudioBeliefMacroCommanderNetV33(MACRO_V33_STATE_DIM).eval()
    st = torch.zeros(2, MACRO_V33_STATE_DIM)
    st[0, 51] = 0.0  # 2-site map (Lotus / Ascent / Bind) -> Site C masked to -1e9
    st[1, 51] = 1.0  # 3-site map (Haven) -> Site C active
    buy_lg, macro_lg, util_lg, post_lg, val = cmd(st)
    assert buy_lg.shape == (2, 9)
    assert macro_lg.shape == (2, 10)
    assert util_lg.shape == (2, 10)
    assert post_lg.shape == (2, len(TACTICAL_POSTURE_NAMES_V33))
    assert val.shape == (2,)
    for c_idx in SITE_C_MACRO_INDICES:
        assert float(macro_lg[0, c_idx].item()) <= -1e8
        assert float(macro_lg[1, c_idx].item()) > -1e5


def test_stealth_discipline_fake_defuse_audio_hold_and_5gate_zero_ff_smoke_fire():
    pol32, _ = _build_synthetic_v32_policy()
    smap = PublicShadowMapClearer3D("lotus", pol32.static_lib)

    # 1. StealthDisciplineCoordinatorV33: Shift-walks on unalerted 1v1 approach, ALWAYS sprints on friendly_spike_dropped or late clock!
    sc_1v1_atk = _make_sc32("omen", side="attacker", phase="round_active", ally_alive=1, enemy_alive=1, spike_status="carrying_spike")
    assert StealthDisciplineCoordinatorV33.should_shift_stealth_walk(
        sc_1v1_atk, role="attacker", round_step_idx=60, dist_to_objective_m=18.0,
        spike_planted_latched=False, loud_compromised_this_round=False,
        under_fire=False, in_combat=False, vault_on=False, door_on=False, tactical_save_mode=False,
    ) is True

    # Gate V33-5 3D Nav / Dropped Spike sprint guarantee
    sc_nav3d = _make_sc32("omen", side="attacker", phase="round_active", ally_alive=1, enemy_alive=1, spike_status="friendly_spike_dropped")
    assert StealthDisciplineCoordinatorV33.should_shift_stealth_walk(
        sc_nav3d, role="attacker", round_step_idx=60, dist_to_objective_m=18.0,
        spike_planted_latched=False, loud_compromised_this_round=False,
        under_fire=False, in_combat=False, vault_on=False, door_on=False, tactical_save_mode=False,
    ) is False

    # Gate V33-3 Zero Shift-Walk Timeout clock budget guard
    assert StealthDisciplineCoordinatorV33.should_shift_stealth_walk(
        sc_1v1_atk, role="attacker", round_step_idx=500, dist_to_objective_m=18.0,
        spike_planted_latched=False, loud_compromised_this_round=False,
        under_fire=False, in_combat=False, vault_on=False, door_on=False, tactical_save_mode=False,
    ) is False

    # 2. FakeDefuseBaitMicroControllerV33: 8-step 0.40s tap (act[8]==1) -> 1.80s stationary Vandal ambush (act[8]==0) -> duel handoff
    sc_def_1v1 = _make_sc32("phoenix", side="defender", phase="post_plant", ally_alive=1, enemy_alive=1)
    fd = FakeDefuseBaitMicroControllerV33()
    assert fd.should_initiate_fake_tap(sc_def_1v1, pure_in_defuse=True, under_fire=False, in_combat=False, sage_wall_ready=False)
    fd.stage = "tap_plink"
    mouse = ContinuousHIDMouseController()
    stab = HumanInputStabilizer()
    pose_spk = {"valid": True, "x": -1.4, "z": 5.4, "yaw": -90.0}
    for _ in range(8):
        on, act9, pkt, tag = fd.step(
            sc_def_1v1, pose_spk, smap, (-8.4, 6.8),
            pitch_deg_exec=0.0, inflight_look=(0.0, 0.0), mouse_ctrl=mouse, stabilizer=stab, live_enemy_seen=False,
        )
        assert on and act9[8] == 1 and tag == "fake_defuse_tap_plink"
    assert fd.stage == "bait_ambush_hold"
    on2, act9_amb, _, tag2 = fd.step(
        sc_def_1v1, pose_spk, smap, (-8.4, 6.8),
        pitch_deg_exec=0.0, inflight_look=(0.0, 0.0), mouse_ctrl=mouse, stabilizer=stab, live_enemy_seen=False,
    )
    assert on2 and act9_amb[8] == 0 and act9_amb[0] == 0 and act9_amb[1] == 0 and tag2 == "fake_defuse_ambush_hold"
    # Enemy swings out of cover -> immediate handoff to rifle duel!
    on3, _, _, tag3 = fd.step(
        sc_def_1v1, pose_spk, smap, (-8.4, 6.8),
        pitch_deg_exec=0.0, inflight_look=(0.0, 0.0), mouse_ctrl=mouse, stabilizer=stab, live_enemy_seen=True,
    )
    assert not on3 and tag3 == "fake_defuse_baited_duel_handoff" and fd.stage == "done_stick"

    # 3. AudioCueCoverHoldCoordinatorV33: reacts immediately to SpikeDefuseTap ("plink")
    pol33 = HierarchicalAutonomousAudioBeliefPolicyV33(pol32, seed=731225).eval()
    ac_hold = AudioCueCoverHoldCoordinatorV33()
    aud_plink = pol33.decode_binaural_audio(
        _synthesize_csharp_binaural_envelope(5, rel_yaw_deg=5.0, dist_m=7.5, wall_occluded=False), "cpu"
    )
    assert aud_plink.event_name == "spike_defuse_tap"
    ac_hold.notify_audio(aud_plink)
    assert ac_hold.alert_steps_left > 80

    # 4. 5-Gate Zero-FF Smoke Gunfire Suppression Solver
    bmem = TemporalSpatialBeliefMemoryV33()
    bmem.reset("lotus")
    bmem.last_gunfire_world_yaw_deg = -80.5
    bmem.last_gunfire_dist_m = 12.2
    bmem.last_gunfire_step = 20
    rgb_smoke = np.full((150, 280, 3), 90, dtype=np.uint8)
    rgb_smoke[:, :, 2] = 135  # Omen/Tactical violet-slate smoke veil
    pose_lotus = {"valid": True, "x": 2.2, "z": 4.6, "yaw": -80.0}
    sc_solo = _make_sc32("kayo", side="defender", phase="round_active", ally_alive=1, enemy_alive=1)
    plan_ok = Layer2AudioBelief3DSpatialPlannerV33.plan_safe_smoke_suppression_burst(
        rgb_smoke, sc_solo, _make_vis_util(smoke_prob=0.65), pose_lotus, ally_pts=[],
        shadow_map=smap, belief_mem=bmem, round_step_idx=22, in_combat=False,
        is_planting_or_defusing=False, suppression_shots_used=0,
    )
    assert plan_ok.approved

    # Add a friendly teammate inside +/-36 deg of the smoke gunfire bearing -> MUST hard-veto (`FriendlyFireHits == 0`)!
    sc_3v3 = _make_sc32("kayo", side="defender", phase="round_active", ally_alive=2, enemy_alive=2)
    plan_veto = Layer2AudioBelief3DSpatialPlannerV33.plan_safe_smoke_suppression_burst(
        rgb_smoke, sc_3v3, _make_vis_util(smoke_prob=0.65), pose_lotus, ally_pts=[(-5.0, 5.2)],
        shadow_map=smap, belief_mem=bmem, round_step_idx=22, in_combat=False,
        is_planting_or_defusing=False, suppression_shots_used=0,
    )
    assert not plan_veto.approved and "ally" in plan_veto.veto_reason


def test_v33_warmstart_checkpoint_roundtrip_and_closed_loop_actor_decide(tmp_path: Path):
    pol32, vb = _build_synthetic_v32_policy()
    v32_ckpt = tmp_path / "parent_v32.pt"
    save_hierarchical_v32_checkpoint(v32_ckpt, pol32, vb, metrics={"round": "R150_v32"})

    pol33, vb33 = build_v33_from_v32_checkpoint(v32_ckpt, device="cpu", seed=731225)
    pol33.binaural_audio_trained = True
    pol33.belief_conv_gru_trained = True

    v33_ckpt = tmp_path / "checkpoint-tactical-audio-belief-v33.pt"
    sha = save_hierarchical_v33_checkpoint(v33_ckpt, pol33, vb33, metrics={"round": "R151_v33"})
    loaded = load_hierarchical_v33_policy(v33_ckpt, expected_sha=sha, device="cpu")
    assert loaded.schema == HIER_V33_SCHEMA
    assert set(loaded.static_lib.static_6ch.keys()) == set(MAP_NAMES_V31)

    loc = _MockMultimapLocalizer("ascent", x=10.4, z=13.2, yaw=-85.0)
    actor = HierarchicalAutonomousAudioBeliefActorV33(loc, loaded, device="cpu")
    rgb = _render_synthetic_v32_hud_rgb("omen", hp_tier=3, charges_cqe=(2, 1, 2))
    mm = np.zeros((224, 224, 3), dtype=np.uint8)
    env = _synthesize_csharp_binaural_envelope(1, rel_yaw_deg=15.0, dist_m=14.0, wall_occluded=True)
    obs = PublicAudioBeliefObservationV33(
        episode_id="ep_v33_test",
        frame_id=0,
        capture_time=0.0,
        dt=0.05,
        rgb=rgb,
        minimap=mm,
        binaural_audio=env,
        hud=HUD,
        previous_action=UTILITY_MATCH_NOOP,
    )
    act11, meta = actor.decide(obs)
    assert len(act11) == 11
    assert all(0 <= int(v) < int(sz) for v, sz in zip(act11, UTILITY_MATCH_ACTION_SIZES))
    assert meta["controller"] == "four-layer-autonomous-audio-belief-v33"
    assert meta["recognized_map"] == "ascent"
    assert meta["recognized_agent"] == "omen"
    assert meta["binaural_audio"]["event_name"] in SOUND_EVENT_NAMES_V33
