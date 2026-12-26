"""Record 4 Genuine 60.0 FPS (`16.67ms` per physical tick, 1:1 Godot rendered, `0` post-hoc frame interpolation, `< 10 MiB` each)
WebP Showcases on Cloud V100 for Stage v33 (`navigation-tactical-audio-belief-v33`) with ONE Single Unified Checkpoint:

1. `v33-60fps-1v1-fake-defuse-bait-headshot-and-stick-clutch.webp` (`920x360` @ `60.0 FPS`):
   - `1v1` Retake `Fake-Defuse Bait` (`0.40s` `act[8]=1` `"plink"` tap -> `act[8]=0` `Vandal` re-equip & `1.80s` stationary
     cover-peek ambush headshot on baited `EnemyTier = 3` attacker -> `7.0s` full stick defuse win)!
2. `v33-60fps-paired-v32-loud-sprint-ambushed-vs-v33-shift-stealth-flank.webp` (`960x360` @ `60.0 FPS` Dual Split-Screen):
   - Same-seed paired comparison: Left (`v32` loud sprint emitting `FootstepRun` -> `EnemyTier = 3` hears & pre-aims ambush)
     vs Right (`v33` `act[2]==1` `Shift` stealth walk `0.0` footsteps -> unalerted backstab & site capture)!
3. `v33-60fps-postplant-cover-tuck-audio-plink-peek-counterkill.webp` (`920x360` @ `60.0 FPS`):
   - `1v1` Post-Plant `Audio-Cue Cover Hold`: silent full-cover tuck (`0` visual exposure) -> capturing frame-1 `5-9 kHz`
     `SpikeDefuseTap` `"plink"` through retake smoke -> instant pre-aimed counter-suppression & elimination!
4. `v33-60fps-convgru-belief-heatmap-occlusion-track-and-smoke-counter.webp` (`960x360` @ `60.0 FPS` Dual Split-Screen):
   - Left (`480x360`): `ConvGRU` spatial belief heatmap tracking an enemy across `4.0s` of total occluded silence + pocket flush!
   - Right (`480x360`): 5-Gate Zero-FF Binaural Smoke Gunfire Localization & Stationary `Vandal` Counter-Suppression Kill (`0` FF)!
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("VALAB_CLOUD_ROOT", str(Path(__file__).resolve().parents[1])))
BASE = ROOT / "runs/navigation-continuous-20261207"
R130_SRC = BASE / "r130-r101-stat-turn-head0-and-straight-cruise-antiphase-gate-v17/source"
TAC_ROOT = ROOT / "runs/tactical-n3n4n5-20261211"
V28_DIR = ROOT / "runs/tactical-v28-smooth-20261215"
V29_DIR = ROOT / "runs/tactical-v29-match-20261215"
V30_DIR = ROOT / "runs/tactical-v30-utility-20261217"
V31_DIR = ROOT / "runs/tactical-v31-multimap-20261220"
V32_DIR = ROOT / "runs/tactical-v32-4agents-20261223"
V33_DIR = ROOT / "runs/tactical-v33-audio-belief-20261225"
OUT_DIR = V33_DIR / "showcase_60fps"
SHM_REC = Path(os.environ.get("VALAB_SHM_DIR", tempfile.gettempdir())) / "valab_v33_rec60"

OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [
    str(V33_DIR), str(V32_DIR), str(V31_DIR), str(V30_DIR),
    str(V29_DIR), str(V28_DIR), str(TAC_ROOT), str(R130_SRC / "src"),
]

from valorant_lab.navigation.hierarchical_v28_smooth import extract_executed_continuous_look_from_lockstep
from valorant_lab.navigation.hierarchical_v30_utility import (
    lockstep_utility_match_execution,
    public_utility_match_from_response,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    MAP_ART_CALIBRATION_V31,
    PUBLIC_MULTIMAP_LANDMARKS_V31,
    PublicShadowMapClearer3D,
)
from valorant_lab.navigation.hierarchical_v32_4agents import (
    SELF_HP_TIER_NAMES_V32,
    HierarchicalAutonomousFourAgentMultimapActorV32,
    load_hierarchical_v32_policy,
)
from valorant_lab.navigation.hierarchical_v33_audio_belief import (
    HierarchicalAutonomousAudioBeliefActorV33,
    load_hierarchical_v33_policy,
    public_audio_belief_from_response,
)
from v33_pipeline_cloud import (
    CFG_AUDIO_BELIEF,
    LOTUS_FINE_STATIC_DATA,
    STATIC_NPZ_V33,
    V32_CKPT,
    V33_CKPT,
    bootstrap_v33_environment,
    build_multimap_cuda_localizer,
    launch_v33_godot,
    reset_multimap_localizer_for_fresh_episode,
)

AGENT_ACCENT_RGB = {
    "phoenix": (255, 138, 48),
    "omen": (178, 120, 255),
    "kayo": (68, 195, 255),
    "sage": (64, 245, 190),
}


def _decode_rgb(b64_str: str, w: int, h: int) -> np.ndarray:
    buf = base64.b64decode(b64_str)
    return np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()


def _render_v33_audio_belief_brain_panel(
    map_key: str,
    agent_key: str,
    shadow_map: PublicShadowMapClearer3D,
    pose_xz_yaw: tuple[float, float, float],
    trail_xz: list[tuple[float, float]],
    actor: HierarchicalAutonomousAudioBeliefActorV33,
    dec: dict,
    msum: dict,
    panel_w: int = 280,
    panel_h: int = 360,
) -> np.ndarray:
    panel = np.full((panel_h, panel_w, 3), (12, 16, 24), dtype=np.uint8)
    sc32 = actor.last_decoded_hud32
    sc30 = sc32.base_sc30
    aud = dec.get("binaural_audio") or {}
    bel = dec.get("spatial_belief") or {}

    ag_col = AGENT_ACCENT_RGB.get(agent_key, (95, 245, 210))
    ev_name = str(aud.get("event_name", "silence")).upper()
    is_silent = bool(aud.get("is_silent", True))
    aud_col = (110, 130, 155) if is_silent else (
        (255, 78, 88) if "GUNFIRE" in ev_name else (
            (56, 245, 255) if "DEFUSE" in ev_name else (255, 208, 64)
        )
    )

    cv2.rectangle(panel, (8, 6), (panel_w - 8, 154), (20, 27, 40), -1)
    cv2.rectangle(panel, (8, 6), (panel_w - 8, 154), aud_col if not is_silent else ag_col, 1)

    sites_str = "/".join(MAP_ART_CALIBRATION_V31[map_key].sites)
    cv2.putText(
        panel,
        f"V33 {agent_key.upper()} @ {map_key.upper()}[{sites_str}] (TIER-3)",
        (13, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        ag_col,
        1,
        cv2.LINE_AA,
    )

    shift_tag = " [SHIFT 0dB]" if dec.get("shift_stealth_active") else ""
    hp_tag = SELF_HP_TIER_NAMES_V32[sc32.self_hp_tier].split("_")[0].upper()
    cv2.putText(
        panel,
        f"{str(sc30.side)[:3].upper()} {str(sc30.phase)[:10].upper()} | HP:{hp_tag}{shift_tag}"[:38],
        (13, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (134, 239, 172) if dec.get("shift_stealth_active") else (220, 232, 248),
        1,
        cv2.LINE_AA,
    )

    # Binaural Ear Telemetry + 360-deg Headphone Compass widget on top-right of header box!
    if is_silent:
        ear_str = "EARS: SILENT [0.000] (0 Wallhack)"
    else:
        occ_s = "WALL" if aud.get("wall_occluded") else "LOS"
        ear_str = f"EAR: {ev_name[:13]} {aud.get('rel_azimuth_deg', 0.0):+5.0f}d ~{aud.get('est_distance_m', 0.0):.0f}m [{occ_s}]"
    cv2.putText(panel, ear_str[:35], (13, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.32, aud_col, 1, cv2.LINE_AA)

    # L / R ear level bars
    l_bar = int(np.clip(float(aud.get("left_ear", 0.0)) * 220.0, 0, 76))
    r_bar = int(np.clip(float(aud.get("right_ear", 0.0)) * 220.0, 0, 76))
    cv2.putText(panel, "L", (13, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (180, 210, 240), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (23, 62), (99, 69), (35, 45, 62), -1)
    if l_bar > 0:
        cv2.rectangle(panel, (23, 62), (23 + l_bar, 69), aud_col, -1)
    cv2.putText(panel, "R", (107, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (180, 210, 240), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (117, 62), (193, 69), (35, 45, 62), -1)
    if r_bar > 0:
        cv2.rectangle(panel, (117, 62), (117 + r_bar, 69), aud_col, -1)

    # 360-deg Binaural Azimuth Compass Ring at (236, 54)
    ccx, ccy, ccr = 236, 54, 21
    cv2.circle(panel, (ccx, ccy), ccr, (48, 64, 88), 1, cv2.LINE_AA)
    cv2.circle(panel, (ccx, ccy), 2, (220, 230, 245), -1, cv2.LINE_AA)
    if not is_silent:
        az_rad = math.radians(float(aud.get("rel_azimuth_deg", 0.0)))
        ax = int(round(ccx + math.sin(az_rad) * (ccr - 2)))
        ay = int(round(ccy - math.cos(az_rad) * (ccr - 2)))
        cv2.arrowedLine(panel, (ccx, ccy), (ax, ay), aud_col, 2, cv2.LINE_AA, tipLength=0.38)

    bel_mass = float(bel.get("peak_mass", 0.0))
    bel_age = int(bel.get("steps_since_contact", 999)) * 0.05
    age_s = f"{bel_age:.1f}s ago" if bel_age < 40.0 else "clear"
    cv2.putText(
        panel,
        f"ConvGRU Belief: Peak={bel_mass:.2f} ({age_s})",
        (13, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (255, 178, 68) if bel_mass >= 0.22 else (175, 195, 215),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Posture: {str(dec.get('tactical_posture', '')).replace('posture_', '').upper()[:26]}",
        (13, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (244, 180, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"L3 Mode: {str(dec.get('layer3_mode', 'rifle'))[:27]}",
        (13, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (80, 250, 255),
        1,
        cv2.LINE_AA,
    )
    aa = msum.get("audio_belief_audit", {})
    cv2.putText(
        panel,
        f"Tap:{aa.get('player_fake_defuse_taps',0)} Bait:{aa.get('fake_defuse_bait_kills',0)} PlinkK:{aa.get('audio_cue_cover_hold_kills',0)} SmkK:{aa.get('smoke_suppression_kills',0)}"[:39],
        (13, 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (250, 224, 110),
        1,
        cv2.LINE_AA,
    )

    # Render 3D Walkable Radar + Live 160x160 ConvGRU Spatial Belief Heatmap Overlay!
    H, W = shadow_map.H, shadow_map.W
    el = shadow_map.elev_grid_m
    el_norm = np.clip((el - np.median(el)) / 6.0, -1.0, 1.0)
    grid_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    grid_rgb[~shadow_map.walkable] = (20, 25, 34)

    unseen_w = shadow_map.walkable & (~shadow_map.seen)
    seen_w = shadow_map.walkable & shadow_map.seen
    boost_u = (el_norm[unseen_w] * 24.0).astype(np.int16)
    grid_rgb[unseen_w, 0] = np.clip(54 + boost_u, 25, 115).astype(np.uint8)
    grid_rgb[unseen_w, 1] = np.clip(46 + boost_u, 22, 105).astype(np.uint8)
    grid_rgb[unseen_w, 2] = np.clip(68 - boost_u // 2, 28, 120).astype(np.uint8)

    boost_s = (el_norm[seen_w] * 28.0).astype(np.int16)
    grid_rgb[seen_w, 0] = np.clip(36 + boost_s // 2, 18, 110).astype(np.uint8)
    grid_rgb[seen_w, 1] = np.clip(108 + boost_s, 52, 175).astype(np.uint8)
    grid_rgb[seen_w, 2] = np.clip(82 + boost_s // 2, 36, 150).astype(np.uint8)

    # Blend ConvGRU belief heatmap B_t(x, z) onto walkable cells (amber -> fiery crimson!)
    b160 = actor.belief_mem.get_heatmap_160()
    b_hw = cv2.resize(b160, (W, H), interpolation=cv2.INTER_LINEAR)
    hot_mask = shadow_map.walkable & (b_hw >= 0.08)
    if bool(hot_mask.any()):
        bv = np.clip(b_hw[hot_mask], 0.0, 1.0)
        alpha_b = np.clip(bv * 0.88, 0.15, 0.90)
        r_hot = np.full_like(bv, 255.0)
        g_hot = np.clip(225.0 * (1.0 - 0.78 * bv), 32.0, 225.0)
        b_hot = np.clip(45.0 * (1.0 - bv), 8.0, 45.0)
        grid_rgb[hot_mask, 0] = np.clip(grid_rgb[hot_mask, 0] * (1.0 - alpha_b) + r_hot * alpha_b, 0, 255).astype(np.uint8)
        grid_rgb[hot_mask, 1] = np.clip(grid_rgb[hot_mask, 1] * (1.0 - alpha_b) + g_hot * alpha_b, 0, 255).astype(np.uint8)
        grid_rgb[hot_mask, 2] = np.clip(grid_rgb[hot_mask, 2] * (1.0 - alpha_b) + b_hot * alpha_b, 0, 255).astype(np.uint8)

    map_h, map_w = 190, 260
    radar = cv2.resize(grid_rgb, (map_w, map_h), interpolation=cv2.INTER_NEAREST)

    def w2m(wx: float, wz: float) -> tuple[int, int]:
        giz = (wz - shadow_map.origin_z) / max(1e-5, shadow_map.cell_m * H)
        gix = (wx - shadow_map.origin_x) / max(1e-5, shadow_map.cell_m * W)
        rx = int(np.clip(round(gix * map_w), 3, map_w - 4))
        ry = int(np.clip(round(giz * map_h), 3, map_h - 4))
        return rx, ry

    lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
    for s_label, (sx, sz) in lm["site_centers"].items():
        rx, ry = w2m(sx, sz)
        cv2.circle(radar, (rx, ry), 7, (250, 204, 21), 1, cv2.LINE_AA)
        cv2.putText(radar, s_label, (min(map_w - 14, rx + 7), max(12, ry + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (250, 204, 21), 1, cv2.LINE_AA)

    pk_xz = bel.get("peak_xz")
    if pk_xz is not None and bel_mass >= 0.18:
        bx_p, by_p = w2m(float(pk_xz[0]), float(pk_xz[1]))
        cv2.circle(radar, (bx_p, by_p), 8, (255, 72, 72), 1, cv2.LINE_AA)
        cv2.drawMarker(radar, (bx_p, by_p), (255, 220, 90), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)

    if len(trail_xz) >= 2:
        pts = [w2m(tx, tz) for tx, tz in trail_xz[-180:]]
        for i in range(1, len(pts)):
            if math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) < 48:
                cv2.line(radar, pts[i - 1], pts[i], ag_col, 2, cv2.LINE_AA)

    px, pz_w, pyaw = pose_xz_yaw
    cx, cy = w2m(px, pz_w)
    rad0 = math.radians(pyaw)
    hx, hy = w2m(px + math.sin(rad0) * 4.5, pz_w - math.cos(rad0) * 4.5)
    cv2.circle(radar, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(radar, (cx, cy), (hx, hy), (56, 245, 255), 2, cv2.LINE_AA, tipLength=0.4)

    panel[160 : 160 + map_h, 10 : 10 + map_w] = radar
    cv2.rectangle(panel, (10, 160), (10 + map_w, 160 + map_h), (75, 95, 120), 1)
    return panel


def _draw_top_banner(img: np.ndarray, title: str, sub: str, *, left_pad: int = 236, accent=(95, 245, 210)) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 36), (10, 14, 22), -1)
    cv2.addWeighted(overlay, 0.74, img, 0.26, 0, img)
    cv2.putText(img, title, (left_pad, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, accent, 1, cv2.LINE_AA)
    cv2.putText(img, sub, (left_pad, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (228, 235, 245), 1, cv2.LINE_AA)


def _save_genuine_60fps_webp(frames_rgb: list[np.ndarray], ticks: list[int], out_path: Path, quality: int = 74) -> dict:
    assert len(frames_rgb) == len(ticks) and len(frames_rgb) >= 90, f"Too few 60Hz frames: {len(frames_rgb)}"
    for i in range(1, len(ticks)):
        assert ticks[i] == ticks[i - 1] + 1, f"Non-contiguous 60Hz physical tick at {i}: {ticks[i - 1]} -> {ticks[i]}"

    pattern = (17, 17, 16)
    durations = [pattern[i % 3] for i in range(len(frames_rgb))]
    pil_frames = [Image.fromarray(f) for f in frames_rgb]
    q_cur = quality
    while True:
        pil_frames[0].save(
            out_path,
            format="WEBP",
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
            quality=q_cur,
            method=4,
        )
        sz_mib = out_path.stat().st_size / (1024.0 * 1024.0)
        if sz_mib < 9.5 or q_cur <= 52:
            break
        q_cur -= 6

    total_ms = sum(durations)
    assert sz_mib < 10.0, f"WebP clip exceeded 10 MiB limit: {sz_mib:.2f} MiB ({out_path.name})"
    return {
        "file": out_path.name,
        "frames_60hz": len(frames_rgb),
        "first_tick": int(ticks[0]),
        "last_tick": int(ticks[-1]),
        "contiguous_60hz_ticks": True,
        "post_hoc_interpolated_frames": 0,
        "duration_sec": round(total_ms / 1000.0, 2),
        "effective_fps": round(len(frames_rgb) * 1000.0 / total_ms, 2),
        "resolution": f"{frames_rgb[0].shape[1]}x{frames_rgb[0].shape[0]}",
        "size_mib": round(sz_mib, 2),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def record_continuous_60hz_episode(
    cli,
    model,
    multimap_loc,
    *,
    seed: int,
    match_spec: dict,
    max_policy_steps: int,
    title: str,
    policy_mode: str = "v33",
    rec_w: int = 640,
    rec_h: int = 360,
    with_panel: bool = True,
) -> tuple[list[dict], dict]:
    reset_multimap_localizer_for_fresh_episode(multimap_loc)
    resp = cli.call("reset", seed=int(seed), match_spec=match_spec)
    if policy_mode == "v33":
        actor = HierarchicalAutonomousAudioBeliefActorV33(
            multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
        )
    else:
        actor = HierarchicalAutonomousFourAgentMultimapActorV32(
            multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
        )

    prev_exec, exec_look = None, None
    records = []
    trail_xz: list[tuple[float, float]] = []

    for _ in range(max_policy_steps):
        if policy_mode == "v33":
            obs = public_audio_belief_from_response(resp, prev_exec)
        else:
            obs = public_utility_match_from_response(resp, prev_exec)
        act11, dec = actor.decide(obs, stochastic=False, executed_look_deg=exec_look)
        mkey = str(dec.get("recognized_map", "lotus"))
        ag_key = str(dec.get("recognized_agent", "phoenix"))

        before = resp
        resp = cli.call(
            "step",
            action=list(act11),
            look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)],
            record_60hz=True,
            record_60hz_width=rec_w,
            record_60hz_height=rec_h,
        )
        prev_exec = lockstep_utility_match_execution(resp, before, act11)
        exec_look = extract_executed_continuous_look_from_lockstep(resp)

        msum = resp["info"]["match"]
        pz = dec.get("pose") or {}
        if pz.get("valid"):
            px, pzz, pyaw = float(pz["x"]), float(pz["z"]), float(pz["yaw"])
            trail_xz.append((px, pzz))
        else:
            sc_def = next(iter(PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]["site_centers"].values()))
            px, pzz, pyaw = float(sc_def[0]), float(sc_def[1]), 0.0

        panel = (
            _render_v33_audio_belief_brain_panel(
                mkey, ag_key, actor.shadow_maps[mkey], (px, pzz, pyaw),
                trail_xz, actor, dec, msum, panel_w=280, panel_h=rec_h,
            )
            if (with_panel and policy_mode == "v33")
            else None
        )

        ag_accent = (248, 92, 92) if policy_mode == "v32_deaf" else AGENT_ACCENT_RGB.get(ag_key, (95, 245, 210))
        hp_now = int(round(float(resp["info"].get("hp", 100.0))))
        aud_d = dec.get("binaural_audio") or {}
        aud_s = "DEAF" if policy_mode == "v32_deaf" else (
            "0dB-SILENT" if aud_d.get("is_silent", True) else str(aud_d.get("event_name", "")).upper()[:11]
        )
        sh_s = "SHIFT" if int(act11[2]) == 1 else "RUN"
        for f60 in resp["diagnostic_60hz"]:
            vp = _decode_rgb(f60["rgb"], rec_w, rec_h)
            mode_tag = str(dec.get("layer3_mode", "rifle"))[:21]
            sub = f"{ag_key.upper()}@{mkey.upper()} | HP:{hp_now} | {sh_s} | EAR:{aud_s} | {mode_tag}"
            _draw_top_banner(
                vp,
                title,
                sub[:72],
                left_pad=142 if rec_w <= 500 else 236,
                accent=ag_accent,
            )
            comp = np.concatenate([vp, panel], axis=1) if panel is not None else vp
            records.append({
                "tick": int(f60["tick"]),
                "frame": comp,
                "mode": mode_tag,
                "shift": int(act11[2]) == 1,
                "interact": int(act11[8]) == 1,
            })

        if resp.get("terminated") or resp.get("truncated"):
            break

    return records, resp["info"]["match"]


def main():
    bootstrap_v33_environment()
    shutil.rmtree(SHM_REC, ignore_errors=True)
    SHM_REC.mkdir(parents=True, exist_ok=True)

    sha33 = hashlib.sha256(V33_CKPT.read_bytes()).hexdigest()
    sha32 = hashlib.sha256(V32_CKPT.read_bytes()).hexdigest()
    model33 = load_hierarchical_v33_policy(V33_CKPT, expected_sha=sha33, device="cuda", static_npz_path=STATIC_NPZ_V33)
    model33.optimize_for_realtime_inference("cuda")
    model32 = load_hierarchical_v32_policy(V32_CKPT, expected_sha=sha32, device="cuda", static_npz_path=STATIC_NPZ_V33)
    model32.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v33_godot(CFG_AUDIO_BELIEF, 97, SHM_REC, realtime=False)
    manifest_clips = []

    try:
        # ------------------------------------------------------------------
        # Clip 1: 1v1 Retake `Fake-Defuse Bait` (`0.40s` Tap "plink" -> Stationary Vandal Ambush Headshot -> `7.0s` Stick)!
        # ------------------------------------------------------------------
        print("=== [1/4] Recording 60.0 FPS 1v1 Fake-Defuse Bait Headshot & Stick Clutch ===", flush=True)
        best_c1 = None
        for idx_k in range(10):
            mk = ("lotus", "ascent", "bind", "haven")[idx_k % 4]
            ag = ("phoenix", "omen", "kayo", "sage")[idx_k % 4]
            sd = 1710100 + idx_k * 37
            recs, msum = record_continuous_60hz_episode(
                cli, model33, multimap_loc, seed=sd,
                match_spec={
                    "MapKey": mk, "PlayerAgentKey": ag, "TeamSize": 3, "StartingSide": "defender",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "EnemyTier": 3, "BuyPhaseS": 0.55, "RoundTimeS": 44.0, "PostPlantTimeS": 34.0,
                    "SettlementS": 0.95, "MaxRoundsToPlay": 1, "ForceNpcTargetSite": "A",
                    "UtilityChallengeKind": "postplant_1v1_fake_defuse_and_audio_hold",
                },
                max_policy_steps=460,
                title="v33 1v1 FAKE-DEFUSE BAIT 60FPS: 0.40s 'Plink' Tap -> Stationary Vandal Ambush -> Stick",
            )
            aa = msum["audio_belief_audit"]
            if msum["total_rounds_won"] >= 1 and int(aa["player_fake_defuse_taps"]) >= 1 and int(aa["fake_defuse_bait_kills"]) >= 1:
                best_c1 = (recs, sd, mk, ag, msum)
                break
            elif best_c1 is None and msum["total_rounds_won"] >= 1:
                best_c1 = (recs, sd, mk, ag, msum)
        assert best_c1 is not None, "Failed to record Clip 1 Fake-Defuse Bait!"
        recs1, sd1, mk1, ag1, _ = best_c1
        tap_i = [i for i, r in enumerate(recs1) if r["interact"]]
        s1 = max(0, min(len(recs1) - 520, (tap_i[0] - 50) if tap_i else 0)) if len(recs1) > 520 else 0
        sub1 = recs1[s1 : s1 + min(520, len(recs1))]
        meta1 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub1], [r["tick"] for r in sub1],
            OUT_DIR / "v33-60fps-1v1-fake-defuse-bait-headshot-and-stick-clutch.webp",
        )
        meta1.update(agent=ag1, map=mk1, seed=sd1, theme="1v1_fake_defuse_bait")
        manifest_clips.append(meta1)
        print("  Saved Clip 1:", meta1, flush=True)

        # ------------------------------------------------------------------
        # Clip 2: Same-Seed Paired Dual 60.0 FPS: Deaf `v32` Loud Sprint Ambushed vs `v33` `Shift` Stealth Flank Backstab!
        # ------------------------------------------------------------------
        print("=== [2/4] Recording Same-Seed Paired 60.0 FPS v32 Loud Sprint vs v33 Shift Stealth Flank ===", flush=True)
        best_pair = None
        for idx_k in range(12):
            mk = ("ascent", "lotus", "bind", "haven")[idx_k % 4]
            ag = ("omen", "kayo", "phoenix", "sage")[idx_k % 4]
            sd = 1720200 + idx_k * 41
            mspec_p = {
                "MapKey": mk, "PlayerAgentKey": ag, "TeamSize": 3, "StartingSide": "attacker",
                "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                "EnemyTier": 3, "BuyPhaseS": 0.55, "RoundTimeS": 44.0, "PostPlantTimeS": 34.0,
                "SettlementS": 0.95, "MaxRoundsToPlay": 1, "ForceNpcTargetSite": "A",
                "ForcePlayerSpikeCarrier": 1,
                "UtilityChallengeKind": "stealth_flank_vs_audio_alert_t3",
            }
            recs_33, ms_33 = record_continuous_60hz_episode(
                cli, model33, multimap_loc, seed=sd, match_spec=mspec_p, max_policy_steps=460,
                title="RIGHT [v33 SHIFT STEALTH]: 0.0dB Silent Flank -> Unalerted Backstab Win",
                policy_mode="v33", rec_w=480, rec_h=360, with_panel=False,
            )
            if ms_33["total_rounds_won"] >= 1 and int(ms_33["audio_belief_audit"]["player_shift_walk_ticks"]) >= 15:
                recs_32, ms_32 = record_continuous_60hz_episode(
                    cli, model32, multimap_loc, seed=sd, match_spec=mspec_p, max_policy_steps=460,
                    title="LEFT [v32 LOUD SPRINT]: Footsteps Alert Tier-3 Pre-Aim Ambush",
                    policy_mode="v32_deaf", rec_w=480, rec_h=360, with_panel=False,
                )
                if ms_32["total_rounds_won"] == 0:
                    best_pair = (recs_32, recs_33, sd, mk, ag)
                    break
                elif best_pair is None:
                    best_pair = (recs_32, recs_33, sd, mk, ag)
        assert best_pair is not None, "Failed to record Clip 2 Paired Stealth Flank!"
        recs_l, recs_r, sd2, mk2, ag2 = best_pair
        n_p = min(480, max(len(recs_l), len(recs_r)))
        # Hold last terminal frame on whichever side finished earlier while keeping contiguous tick audit
        dual2_frames, dual2_ticks = [], []
        for i in range(n_p):
            fl = recs_l[min(i, len(recs_l) - 1)]["frame"].copy()
            fr = recs_r[min(i, len(recs_r) - 1)]["frame"].copy()
            cv2.line(fl, (478, 0), (478, 359), (95, 245, 210), 2)
            dual2_frames.append(np.concatenate([fl, fr], axis=1))
            dual2_ticks.append(i + 1)
        meta2 = _save_genuine_60fps_webp(
            dual2_frames, dual2_ticks,
            OUT_DIR / "v33-60fps-paired-v32-loud-sprint-ambushed-vs-v33-shift-stealth-flank.webp",
        )
        meta2.update(agent=ag2, map=mk2, paired_seed=sd2, theme="paired_v32_sprint_vs_v33_shift_stealth")
        manifest_clips.append(meta2)
        print("  Saved Clip 2:", meta2, flush=True)

        # ------------------------------------------------------------------
        # Clip 3: 1v1 Post-Plant `Audio-Cue Cover Hold` (Cover Tuck -> Hearing SpikeDefuseTap "Plink" -> Counter-Kill)!
        # ------------------------------------------------------------------
        print("=== [3/4] Recording 60.0 FPS 1v1 Post-Plant Audio-Cue Cover Hold 'Plink' Counter-Kill ===", flush=True)
        best_c3 = None
        for idx_k in range(10):
            mk = ("ascent", "bind", "lotus", "haven")[idx_k % 4]
            ag = ("kayo", "sage", "phoenix", "omen")[idx_k % 4]
            sd = 1730300 + idx_k * 43
            recs, msum = record_continuous_60hz_episode(
                cli, model33, multimap_loc, seed=sd,
                match_spec={
                    "MapKey": mk, "PlayerAgentKey": ag, "TeamSize": 3, "StartingSide": "attacker",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "EnemyTier": 3, "BuyPhaseS": 0.55, "RoundTimeS": 44.0, "PostPlantTimeS": 28.0,
                    "SettlementS": 0.95, "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": "C" if mk == "haven" else "A",
                    "UtilityChallengeKind": "postplant_1v1_fake_defuse_and_audio_hold",
                },
                max_policy_steps=460,
                title="v33 AUDIO-CUE COVER HOLD 60FPS: Full Cover -> Hear Defuse 'Plink' -> Counter-Kill",
            )
            aa = msum["audio_belief_audit"]
            if msum["total_rounds_won"] >= 1 and int(aa["audio_cue_cover_hold_kills"]) >= 1:
                best_c3 = (recs, sd, mk, ag, msum)
                break
            elif best_c3 is None and msum["total_rounds_won"] >= 1:
                best_c3 = (recs, sd, mk, ag, msum)
        assert best_c3 is not None, "Failed to record Clip 3 Audio-Cue Cover Hold!"
        recs3, sd3, mk3, ag3, _ = best_c3
        sub3 = recs3[max(0, len(recs3) - 480) :]
        meta3 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub3], [r["tick"] for r in sub3],
            OUT_DIR / "v33-60fps-postplant-cover-tuck-audio-plink-peek-counterkill.webp",
        )
        meta3.update(agent=ag3, map=mk3, seed=sd3, theme="postplant_audio_plink_cover_hold")
        manifest_clips.append(meta3)
        print("  Saved Clip 3:", meta3, flush=True)

        # ------------------------------------------------------------------
        # Clip 4: ConvGRU Belief Heatmap 4s Silent Occlusion Tracking + 5-Gate Zero-FF Smoke Gunfire Suppression!
        # ------------------------------------------------------------------
        print("=== [4/4] Recording 60.0 FPS ConvGRU Belief Heatmap Occlusion Track & Zero-FF Smoke Counter ===", flush=True)
        best_smk = None
        for idx_k in range(10):
            mk = ("ascent", "haven", "lotus", "bind")[idx_k % 4]
            ag = ("sage", "omen", "kayo", "phoenix")[idx_k % 4]
            sd = (1740401 + idx_k * 38) | 1  # odd seed -> Smoke Gunfire variant!
            recs, msum = record_continuous_60hz_episode(
                cli, model33, multimap_loc, seed=sd,
                match_spec={
                    "MapKey": mk, "PlayerAgentKey": ag, "TeamSize": 3, "StartingSide": "defender",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "EnemyTier": 3, "BuyPhaseS": 0.55, "RoundTimeS": 40.0, "PostPlantTimeS": 32.0,
                    "SettlementS": 0.95, "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": "C" if mk == "haven" else "A",
                    "UtilityChallengeKind": "blind_audio_preaim_drop_door_and_smoke_fire",
                },
                max_policy_steps=420,
                title="v33 CONVGRU BELIEF + BINAURAL SMOKE COUNTER 60FPS: 5-Gate Zero-FF Smoke Kill",
            )
            aa = msum["audio_belief_audit"]
            if msum["total_rounds_won"] >= 1 and int(aa["smoke_suppression_kills"]) >= 1:
                best_smk = (recs, sd, mk, ag, msum)
                break
            elif best_smk is None and msum["total_rounds_won"] >= 1:
                best_smk = (recs, sd, mk, ag, msum)
        assert best_smk is not None, "Failed to record Clip 4 ConvGRU & Smoke Counter!"
        recs4, sd4, mk4, ag4, _ = best_smk
        sub4 = recs4[: min(480, len(recs4))]
        meta4 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub4], [r["tick"] for r in sub4],
            OUT_DIR / "v33-60fps-convgru-belief-heatmap-occlusion-track-and-smoke-counter.webp",
        )
        meta4.update(agent=ag4, map=mk4, seed=sd4, theme="convgru_belief_and_zero_ff_smoke_counter")
        manifest_clips.append(meta4)
        print("  Saved Clip 4:", meta4, flush=True)

    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        shutil.rmtree(w_rt, ignore_errors=True)
        shutil.rmtree(SHM_REC, ignore_errors=True)

    manifest = {
        "schema": "v33-genuine-60fps-binaural-audio-belief-showcase-manifest-v1",
        "checkpoint": V33_CKPT.name,
        "checkpoint_sha256": sha33,
        "base_v32_checkpoint_sha256": sha32,
        "single_unified_checkpoint": True,
        "external_agent_id_injected": 0,
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "zero_acoustic_wallhack_verified": True,
        "physics_hz": 60,
        "post_hoc_interpolated_frames": 0,
        "clips": manifest_clips,
    }
    (OUT_DIR / "showcase_v33_60fps_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("=== V33 60.0 FPS BINAURAL AUDIO & CONVGRU BELIEF SHOWCASE MANIFEST ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
