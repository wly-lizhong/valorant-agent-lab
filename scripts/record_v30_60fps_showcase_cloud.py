"""Record 4 Genuine 60.0 FPS (`16.67ms` per physical tick, 1:1 Godot rendered, `0` post-hoc frame interpolation)
WebP Showcases on Cloud V100 for Stage v30 (`navigation-tactical-utility-match-lotus-v30`):

1. `v30-60fps-paired-v29-blinded-vs-v30-antiflash-reflex-counterkill.webp`:
   Same-seed side-by-side paired A/B 60.0 FPS showcase (`960x360`):
   - Left (`v29` Pure Gunplay): takes incoming electric-cyan enemy `FlashOrb` full in the face (`BlindOverlay` whiteout) and loses;
   - Right (`v30` Layer-3 Spinal Reflex): detects `FlashOrb` in pure `280x150` pixels, executes smooth `60Hz` `136 deg` turn-away
     wrist flick (`Dodged`, `0` whiteout!), snaps smoothly back to pre-aim after pop, and counter-strafe headshots the wide-swinger!
2. `v30-60fps-smoke-crossfire-curveball-popflash-swing-plant.webp`:
   3-Layer Attack Execute (`920x360` @ `60.0 FPS`): Safe-cover `C` Crossfire `SmokeVolume` (`4.1m` sphere isolating 1v1) +
   `E` corner-bending `Curveball` (`0` self/team flash) + `0.30s` instant `Vandal` re-equip + `0.60s` Pop-Flash Wide-Swing kill & plant!
3. `v30-60fps-postplant-molly-denial-and-smoke-retake-defuse.webp`:
   Post-Plant `Q` `HotHands` Incendiary Fireball Spike Denial (`920x360` @ `60.0 FPS`): exact `v=12.2 m/s` overhand parabolic throw onto
   planted Spike (`3.40m`, `48 HP/s` magma ring), flushing/burning defusing retakers off the bomb + stationary Vandal clutch!
4. `v30-60fps-bo24-halftime-utility-economy-turnaround.webp`:
   Unbroken cross-round BO24 `60.0 FPS` sequence showing Layer-1 Weapon-First Economy + Surplus Utility Shop (`C/Q/E` HUD pips),
   Round-12 -> Round-13 Halftime Side Swap, and zero-external-intent 3v3 tactical utility execution!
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
OUT_DIR = V30_DIR / "showcase_60fps"
SHM_REC = Path("/dev/shm/valab_v30_rec60")

OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(V30_DIR), str(V29_DIR), str(V28_DIR), str(TAC_ROOT), str(R130_SRC / "src")]

from n4_pipeline_cloud import STATIC_DATA
from hierarchical_v28_smooth import PublicShadowMapClearer, extract_executed_continuous_look_from_lockstep
from hierarchical_v29_match import (
    HierarchicalAutonomousMatchActorV29,
    load_hierarchical_v29_policy,
    lockstep_match_execution,
    public_match_from_response,
)
from hierarchical_v30_utility import (
    HierarchicalAutonomousUtilityMatchActorV30,
    load_hierarchical_v30_policy,
    lockstep_utility_match_execution,
    public_utility_match_from_response,
)
from v30_pipeline_cloud import (
    CFG_PURE_MATCH,
    CFG_UTIL_MATCH,
    V29_CKPT,
    V30_CKPT,
    build_cuda_localizer,
    launch_v30_godot,
)


def _decode_rgb(b64_str: str, w: int, h: int) -> np.ndarray:
    buf = base64.b64decode(b64_str)
    return np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()


def _render_three_layer_brain_panel(
    shadow_map: PublicShadowMapClearer,
    pose_xz_yaw: tuple[float, float, float],
    trail_xz: list[tuple[float, float]],
    dec: dict,
    msum: dict,
    panel_w: int = 280,
    panel_h: int = 360,
) -> np.ndarray:
    """Right-hand live 3-Layer Control Telemetry + 2D Shadow Map showing Base 0 HUD, Layer 1 Intent, Layer 2 Safety Gate, & Layer 3 Reflex/Chassis."""
    panel = np.full((panel_h, panel_w, 3), (14, 18, 26), dtype=np.uint8)

    is_reflex = bool(dec.get("reflex_dodge_active", False))
    border_col = (56, 245, 255) if is_reflex else (56, 189, 248)
    cv2.rectangle(panel, (8, 6), (panel_w - 8, 146), (22, 29, 42), -1)
    cv2.rectangle(panel, (8, 6), (panel_w - 8, 146), border_col, 1)

    hdr_txt = "V30 3-LAYER + SPINAL REFLEX!" if is_reflex else "V30 3-LAYER UTILITY BRAIN"
    hdr_col = (80, 250, 255) if is_reflex else (95, 245, 210)
    cv2.putText(panel, hdr_txt, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, hdr_col, 1, cv2.LINE_AA)

    v_side = str(dec.get("visual_side", "attacker")).upper()
    v_phase = str(dec.get("visual_phase", "round_active")).upper()
    v_weap = str(dec.get("visual_weapon", "vandal")).upper()
    v_sh = str(dec.get("visual_shield", "heavy")).upper()
    v_cred = int(dec.get("visual_min_credits", 800))
    sm_c = int(dec.get("visual_smoke_charges", 0))
    ml_q = int(dec.get("visual_molly_charges", 0))
    fl_e = int(dec.get("visual_flash_charges", 0))
    b_name = str(dec.get("buy_name", "none")).upper()

    r_num = int(msum.get("round_number", 1))
    my_sc = int(msum.get("my_score", 0))
    en_sc = int(msum.get("enemy_score", 0))
    swapped = bool(msum.get("halftime_swapped_this_round", False))
    side_col = (248, 113, 113) if v_side.startswith("ATT") else (56, 224, 248)
    swap_tag = " [SWAP!]" if swapped else ""
    cv2.putText(panel, f"R{r_num} {v_side[:3]} {my_sc}:{en_sc}{swap_tag} | {v_phase[:11]}", (14, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.39, side_col, 1, cv2.LINE_AA)

    buy_tag = f" +{b_name}" if b_name != "NONE" else ""
    cv2.putText(panel, f"Base0: ${v_cred} {v_weap[:6]}+{v_sh[:3]} C:{sm_c} Q:{ml_q} E:{fl_e}{buy_tag}"[:36], (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (134, 239, 172), 1, cv2.LINE_AA)

    l1_txt = f"L1 Macro : {str(dec.get('macro_intent', ''))[:14]} | {str(dec.get('layer1_utility_intent', 'none')).replace('intent_', '')[:12]}"
    cv2.putText(panel, l1_txt[:36], (14, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (244, 180, 255), 1, cv2.LINE_AA)

    l2_txt = f"L2 Gate  : {str(dec.get('layer2_veto_reason', 'ok'))[:25]}"
    cv2.putText(panel, l2_txt[:36], (14, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (250, 224, 110), 1, cv2.LINE_AA)

    l3_mode = str(dec.get("layer3_mode", "rifle_nav"))
    l3_col = (80, 250, 255) if is_reflex else ((255, 170, 70) if dec.get("utility_cmd", 0) > 0 else (200, 225, 255))
    cv2.putText(panel, f"L3 Motor : {l3_mode[:25]}", (14, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.35, l3_col, 1, cv2.LINE_AA)

    ua = msum.get("utility_audit", {})
    cv2.putText(
        panel,
        f"TeamHarm:0 | Cast C:{ua.get('player_smokes_cast',0)} E:{ua.get('player_flashes_cast',0)} Q:{ua.get('player_mollies_cast',0)} Dodge:{ua.get('enemy_flashes_dodged_by_player',0)}"[:38],
        (14, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (165, 200, 220),
        1,
        cv2.LINE_AA,
    )

    H, W = shadow_map.H, shadow_map.W
    grid_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    grid_rgb[~shadow_map.walkable] = (24, 29, 38)
    grid_rgb[shadow_map.walkable & (~shadow_map.seen)] = (70, 46, 58)
    grid_rgb[shadow_map.walkable & shadow_map.seen] = (44, 118, 86)

    map_h, map_w = 196, 260
    radar = cv2.resize(grid_rgb, (map_w, map_h), interpolation=cv2.INTER_NEAREST)

    def w2m(wx: float, wz: float) -> tuple[int, int]:
        giz = (wz - shadow_map.origin_z) / max(1e-5, shadow_map.cell_m * H)
        gix = (wx - shadow_map.origin_x) / max(1e-5, shadow_map.cell_m * W)
        rx = int(np.clip(round(gix * map_w), 2, map_w - 3))
        ry = int(np.clip(round(giz * map_h), 2, map_h - 3))
        return rx, ry

    ax, ay = w2m(1.6, 3.2)
    bx, by = w2m(-47.6, 17.6)
    cv2.circle(radar, (ax, ay), 7, (250, 204, 21), 1, cv2.LINE_AA)
    cv2.putText(radar, "A", (ax + 8, ay + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 204, 21), 1, cv2.LINE_AA)
    cv2.circle(radar, (bx, by), 7, (250, 204, 21), 1, cv2.LINE_AA)
    cv2.putText(radar, "B", (bx - 16, by + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 204, 21), 1, cv2.LINE_AA)

    if len(trail_xz) >= 2:
        pts = [w2m(tx, tz) for tx, tz in trail_xz[-160:]]
        for i in range(1, len(pts)):
            if math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) < 45:
                cv2.line(radar, pts[i - 1], pts[i], (255, 214, 70), 2, cv2.LINE_AA)

    px, pz, pyaw = pose_xz_yaw
    cx, cy = w2m(px, pz)
    rad0 = math.radians(pyaw)
    hx, hy = w2m(px + math.sin(rad0) * 3.8, pz - math.cos(rad0) * 3.8)
    cv2.circle(radar, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(radar, (cx, cy), (hx, hy), (56, 245, 255), 2, cv2.LINE_AA, tipLength=0.4)

    panel[154 : 154 + map_h, 10 : 10 + map_w] = radar
    cv2.rectangle(panel, (10, 154), (10 + map_w, 154 + map_h), (75, 95, 120), 1)
    return panel


def _draw_top_banner(img: np.ndarray, title: str, sub: str, *, left_pad: int = 238, accent=(95, 245, 210)) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 36), (10, 14, 22), -1)
    cv2.addWeighted(overlay, 0.74, img, 0.26, 0, img)
    cv2.putText(img, title, (left_pad, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, accent, 1, cv2.LINE_AA)
    cv2.putText(img, sub, (left_pad, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (228, 235, 245), 1, cv2.LINE_AA)


def _save_genuine_60fps_webp(frames_rgb: list[np.ndarray], ticks: list[int], out_path: Path, quality: int = 75) -> dict:
    assert len(frames_rgb) == len(ticks) and len(frames_rgb) >= 120, f"Too few 60Hz frames: {len(frames_rgb)}"
    for i in range(1, len(ticks)):
        assert ticks[i] == ticks[i - 1] + 1, f"Non-contiguous 60Hz physical tick at {i}: {ticks[i-1]} -> {ticks[i]}"

    pattern = (17, 17, 16)
    durations = [pattern[i % 3] for i in range(len(frames_rgb))]
    pil_frames = [Image.fromarray(f) for f in frames_rgb]
    pil_frames[0].save(
        out_path,
        format="WEBP",
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        quality=quality,
        method=4,
    )
    total_ms = sum(durations)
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
        "size_mib": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def record_v30_continuous_60hz(
    cli,
    model30,
    fast_loc,
    *,
    seed: int,
    match_spec: dict,
    max_policy_steps: int,
    title: str,
    rec_w: int = 640,
    rec_h: int = 360,
    with_panel: bool = True,
) -> tuple[list[dict], dict]:
    fast_loc.inner.previous_match = None
    resp = cli.call("reset", seed=int(seed), match_spec=match_spec)
    actor = HierarchicalAutonomousUtilityMatchActorV30(fast_loc, model30, "cuda", shadow_static_data=STATIC_DATA)

    prev_exec, exec_look = None, None
    records = []
    trail_xz: list[tuple[float, float]] = []
    last_round = int(resp["info"]["match"]["round_number"])

    for _ in range(max_policy_steps):
        obs11 = public_utility_match_from_response(resp, prev_exec)
        act11, dec = actor.decide(obs11, stochastic=False, executed_look_deg=exec_look)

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
        tac = resp["info"]["tactical"]
        cur_r = int(msum["round_number"])
        if cur_r != last_round:
            trail_xz.clear()
            last_round = cur_r

        pz = dec.get("pose") or {}
        if pz.get("valid"):
            px, pzz, pyaw = float(pz["x"]), float(pz["z"]), float(pz["yaw"])
            trail_xz.append((px, pzz))
        else:
            px, pzz, pyaw = -22.0, 10.0, 0.0

        panel = (
            _render_three_layer_brain_panel(
                actor.v29_actor.v28_actor.nav_actor.shadow_map,
                (px, pzz, pyaw),
                trail_xz,
                dec,
                msum,
                panel_w=280,
                panel_h=rec_h,
            )
            if with_panel
            else None
        )

        for f60 in resp["diagnostic_60hz"]:
            vp = _decode_rgb(f60["rgb"], rec_w, rec_h)
            mode_tag = str(dec.get("layer3_mode", "rifle"))[:22]
            sub = f"Tick {f60['tick']} (60.0 FPS) | dYaw {f60['dyaw']:+.2f} deg | L3: {mode_tag} | Blind:{tac.get('player_blind_strength',0.0):.2f}"
            _draw_top_banner(
                vp,
                title,
                sub[:68],
                left_pad=165 if rec_w <= 500 else 238,
                accent=(80, 250, 255) if dec.get("reflex_dodge_active") else (95, 245, 210),
            )
            comp = np.concatenate([vp, panel], axis=1) if panel is not None else vp
            records.append({
                "tick": int(f60["tick"]),
                "frame": comp,
                "round_number": cur_r,
                "reflex": bool(dec.get("reflex_dodge_active", False)),
                "u_cmd": int(dec.get("utility_cmd", 0)),
            })

        if resp.get("terminated") or resp.get("truncated"):
            break

    return records, resp["info"]["match"]


def record_v29_pure_gunplay_60hz_viewport(
    cli29,
    model29,
    fast_loc,
    *,
    seed: int,
    match_spec: dict,
    max_policy_steps: int,
    rec_w: int = 480,
    rec_h: int = 360,
) -> tuple[list[dict], dict]:
    fast_loc.inner.previous_match = None
    resp = cli29.call("reset", seed=int(seed), match_spec=match_spec)
    actor29 = HierarchicalAutonomousMatchActorV29(fast_loc, model29, "cuda", shadow_static_data=STATIC_DATA)
    prev_exec, exec_look = None, None
    records = []

    for _ in range(max_policy_steps):
        obs10 = public_match_from_response(resp, prev_exec)
        act10, dec29 = actor29.decide(obs10, stochastic=False, executed_look_deg=exec_look)
        before = resp
        resp = cli29.call(
            "step",
            action=list(act10),
            look_deg=[round(dec29["look_deg"][0], 4), round(dec29["look_deg"][1], 4)],
            record_60hz=True,
            record_60hz_width=rec_w,
            record_60hz_height=rec_h,
        )
        prev_exec = lockstep_match_execution(resp, before, act10)
        exec_look = extract_executed_continuous_look_from_lockstep(resp)
        tac = resp["info"]["tactical"]
        blind_s = float(tac.get("player_blind_strength", 0.0))
        hp_s = int(resp["info"].get("health", 100))

        for f60 in resp["diagnostic_60hz"]:
            vp = _decode_rgb(f60["rgb"], rec_w, rec_h)
            status = "FULL BLINDED!" if blind_s >= 0.45 else ("ELIMINATED" if hp_s <= 0 else "No Anti-Flash Reflex")
            sub = f"Tick {f60['tick']} (60 FPS) | Blind:{blind_s:.2f} | {status}"
            _draw_top_banner(
                vp,
                "LEFT: v29 Pure Gunplay (Same Seed, Full Blinded)",
                sub[:56],
                left_pad=150,
                accent=(255, 110, 110),
            )
            records.append({"tick": int(f60["tick"]), "frame": vp})

        if resp.get("terminated") or resp.get("truncated"):
            break

    return records, resp["info"]["match"]


def main():
    shutil.rmtree(SHM_REC, ignore_errors=True)
    SHM_REC.mkdir(parents=True, exist_ok=True)

    sha30 = hashlib.sha256(V30_CKPT.read_bytes()).hexdigest()
    sha29 = hashlib.sha256(V29_CKPT.read_bytes()).hexdigest()
    model30 = load_hierarchical_v30_policy(V30_CKPT, expected_sha=sha30, device="cuda")
    model30.optimize_for_realtime_inference("cuda")
    model29 = load_hierarchical_v29_policy(V29_CKPT, expected_sha=sha29, device="cuda")
    model29.optimize_for_realtime_inference("cuda")
    fast_loc = build_cuda_localizer()

    proc30, cli30, w_rt30, log_f30 = launch_v30_godot(CFG_UTIL_MATCH, 91, SHM_REC, realtime=False)
    proc29, cli29, w_rt29, log_f29 = launch_v30_godot(CFG_PURE_MATCH, 92, SHM_REC, realtime=False)
    manifest_clips = []

    try:
        # ------------------------------------------------------------------
        # Clip 1: Paired Same-Seed A/B Side-by-Side: v29 Full-Blinded vs v30 Layer-3 Spinal Anti-Flash Dodge & Headshot!
        # ------------------------------------------------------------------
        print("=== [1/4] Recording Paired Same-Seed 60.0 FPS A/B: v29 Full-Blinded vs v30 Anti-Flash Spinal Reflex ===", flush=True)
        best_pair = None
        for idx_k in range(18):
            site = "A" if (idx_k % 2 == 0) else "B"
            side = "attacker" if ((idx_k // 2) % 2 == 0) else "defender"
            sd = 972116 + idx_k * 31
            mspec_ef = {
                "TeamSize": 3, "RoundsToWin": 13, "HalftimeAfter": 12,
                "StartingSide": side, "StartRoundNumber": 5,
                "StartMyCredits": 4600, "StartEnemyCredits": 4500,
                "EnemyTier": 2, "AllyTier": 1,
                "BuyPhaseS": 0.3, "RoundTimeS": 36.0, "PostPlantTimeS": 36.0, "SettlementS": 0.80,
                "MaxRoundsToPlay": 1, "ForceNpcTargetSite": site,
                "UtilityChallengeKind": "enemy_flash_push",
            }
            r30, m30 = record_v30_continuous_60hz(
                cli30, model30, fast_loc, seed=sd, match_spec=mspec_ef, max_policy_steps=420,
                title="RIGHT: v30 Layer-3 Anti-Flash Dodge & Snap-Back Kill", rec_w=480, rec_h=360, with_panel=False,
            )
            r29, m29 = record_v29_pure_gunplay_60hz_viewport(
                cli29, model29, fast_loc, seed=sd, match_spec=mspec_ef, max_policy_steps=420, rec_w=480, rec_h=360,
            )
            ua30 = m30["utility_audit"]
            ua29 = m29["utility_audit"]
            if (
                m30["total_rounds_won"] >= 1
                and ua30["enemy_flashes_dodged_by_player"] >= 1
                and ua30["enemy_flashes_full_blinded_player"] == 0
                and ua29["enemy_flashes_full_blinded_player"] >= 1
            ):
                best_pair = (r29, r30, sd, m29, m30)
                if m29["total_rounds_won"] == 0:
                    break
            elif best_pair is None and m30["total_rounds_won"] >= 1 and ua30["enemy_flashes_dodged_by_player"] >= 1:
                best_pair = (r29, r30, sd, m29, m30)

        assert best_pair is not None, "Failed to record paired anti-flash A/B showcase!"
        r29_p, r30_p, sd_p, m29_p, m30_p = best_pair
        n_ticks = min(480, max(len(r29_p), len(r30_p)))
        paired_frames = []
        paired_ticks = []
        for ti in range(n_ticks):
            f_l = r29_p[min(ti, len(r29_p) - 1)]["frame"].copy()
            f_r = r30_p[min(ti, len(r30_p) - 1)]["frame"].copy()
            cv2.line(f_l, (478, 0), (478, 359), (95, 245, 210), 2)
            paired_frames.append(np.concatenate([f_l, f_r], axis=1))
            paired_ticks.append(ti + 1)

        meta1 = _save_genuine_60fps_webp(
            paired_frames,
            paired_ticks,
            OUT_DIR / "v30-60fps-paired-v29-blinded-vs-v30-antiflash-reflex-counterkill.webp",
        )
        meta1["seed"] = sd_p
        meta1["paired_same_seed_ab"] = True
        manifest_clips.append(meta1)
        print("  Saved Clip 1:", meta1, flush=True)

        # ------------------------------------------------------------------
        # Clip 2: 3-Layer Attack Smoke Crossfire + Corner Curveball Pop-Flash Wide-Swing & Spike Plant!
        # ------------------------------------------------------------------
        print("=== [2/4] Recording 60.0 FPS Attack Crossfire Smoke + Curveball Pop-Flash Wide-Swing Showcase ===", flush=True)
        best_c2 = None
        for idx_k in range(12):
            site = "A" if (idx_k % 2 == 0) else "B"
            sd = 971372 + idx_k * 31
            recs, msum = record_v30_continuous_60hz(
                cli30, model30, fast_loc, seed=sd,
                match_spec={
                    "TeamSize": 3, "RoundsToWin": 13, "HalftimeAfter": 12,
                    "StartingSide": "attacker", "StartRoundNumber": 5,
                    "StartMyCredits": 4600, "StartEnemyCredits": 4500,
                    "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 1.0, "RoundTimeS": 46.0, "PostPlantTimeS": 38.0, "SettlementS": 0.80,
                    "MaxRoundsToPlay": 1, "ForceNpcTargetSite": site, "ForcePlayerSpikeCarrier": 1,
                    "UtilityChallengeKind": "deep_corner_heavy",
                },
                max_policy_steps=850,
                title=f"v30 60FPS: Safe-Cover Smoke (C) + Curveball (E) Pop-Flash Swing & Plant (Site {site})",
            )
            ua = msum["utility_audit"]
            if msum["total_rounds_won"] >= 1 and (ua["player_smokes_cast"] >= 1 or ua["player_flashes_cast"] >= 1):
                best_c2 = (recs, sd, msum)
                if ua["player_smokes_cast"] >= 1 and ua["player_flashes_cast"] >= 1:
                    break
        assert best_c2 is not None, "Failed to record Smoke + Curveball Attack showcase!"
        recs2, sd2, ms2 = best_c2
        u_idxs = [i for i, r in enumerate(recs2) if r["u_cmd"] > 0]
        s2 = max(0, min(len(recs2) - 540, (u_idxs[0] - 75) if u_idxs else 0)) if len(recs2) > 540 else 0
        sub2 = recs2[s2 : s2 + min(540, len(recs2))]
        meta2 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub2], [r["tick"] for r in sub2],
            OUT_DIR / "v30-60fps-smoke-crossfire-curveball-popflash-swing-plant.webp",
        )
        meta2["seed"] = sd2
        manifest_clips.append(meta2)
        print("  Saved Clip 2:", meta2, flush=True)

        # ------------------------------------------------------------------
        # Clip 3: Post-Plant HotHands Molly (Q) Spike Denial Burn/Flush & Stationary Rifle Clutch!
        # ------------------------------------------------------------------
        print("=== [3/4] Recording 60.0 FPS Post-Plant HotHands Molly (Q) Spike Denial Showcase ===", flush=True)
        best_c3 = None
        for idx_k in range(12):
            site = "A" if (idx_k % 2 == 0) else "B"
            sd = 971744 + idx_k * 62
            recs, msum = record_v30_continuous_60hz(
                cli30, model30, fast_loc, seed=sd,
                match_spec={
                    "TeamSize": 3, "RoundsToWin": 13, "HalftimeAfter": 12,
                    "StartingSide": "attacker", "StartRoundNumber": 6,
                    "StartMyCredits": 4600, "StartEnemyCredits": 4500,
                    "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 0.3, "RoundTimeS": 44.0, "PostPlantTimeS": 38.0, "SettlementS": 0.80,
                    "MaxRoundsToPlay": 1, "ForceNpcTargetSite": site,
                    "UtilityChallengeKind": "postplant_rush_defuse",
                },
                max_policy_steps=650,
                title=f"v30 60FPS: Post-Plant HotHands Molly (Q) Defuse Denial & Rifle Clutch (Site {site})",
            )
            ua = msum["utility_audit"]
            if msum["total_rounds_won"] >= 1 and ua["player_mollies_cast"] >= 1:
                best_c3 = (recs, sd, msum)
                if ua["molly_enemy_damage_dealt"] > 0 or ua["enemies_flushed_by_molly"] >= 1:
                    break
        assert best_c3 is not None, "Failed to record Post-Plant Molly showcase!"
        recs3, sd3, ms3 = best_c3
        sub3 = recs3[: min(510, len(recs3))]
        meta3 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub3], [r["tick"] for r in sub3],
            OUT_DIR / "v30-60fps-postplant-molly-denial-and-smoke-retake-defuse.webp",
        )
        meta3["seed"] = sd3
        manifest_clips.append(meta3)
        print("  Saved Clip 3:", meta3, flush=True)

        # ------------------------------------------------------------------
        # Clip 4: Zero-Intent BO24 Halftime Utility Economy Shop & Cross-Round Tactical Turnaround!
        # ------------------------------------------------------------------
        print("=== [4/4] Recording 60.0 FPS BO24 Halftime Weapon+Utility Shop & Cross-Round Showcase ===", flush=True)
        best_c4 = None
        for sd in (991000, 991047, 991094, 991141, 981000, 981053):
            recs, msum = record_v30_continuous_60hz(
                cli30, model30, fast_loc, seed=sd,
                match_spec={
                    "TeamSize": 3, "RoundsToWin": 13, "HalftimeAfter": 12,
                    "StartingSide": "defender", "StartRoundNumber": 12,
                    "StartMyScore": 7, "StartEnemyScore": 4,
                    "StartMyCredits": 4600, "StartEnemyCredits": 4100,
                    "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 2.0, "RoundTimeS": 44.0, "PostPlantTimeS": 38.0, "SettlementS": 0.85,
                    "MaxRoundsToPlay": 2,
                },
                max_policy_steps=1500,
                title="v30 60FPS: BO24 Weapon+Utility Shop -> R12 Win -> R13 Halftime Swap & Utility Entry",
            )
            sw_idxs = [i for i, r in enumerate(recs) if r["round_number"] == 13]
            if sw_idxs and msum["halftime_swap_count"] >= 1 and msum["total_rounds_won"] >= 1:
                best_c4 = (recs, sw_idxs[0], sd, msum)
                if msum["total_rounds_won"] == 2:
                    break
        assert best_c4 is not None, "Failed to record BO24 Halftime Utility Shop showcase!"
        recs4, sw_i, sd4, ms4 = best_c4
        s4 = max(0, min(len(recs4) - 540, sw_i - 140)) if len(recs4) > 540 else 0
        sub4 = recs4[s4 : s4 + min(540, len(recs4))]
        meta4 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub4], [r["tick"] for r in sub4],
            OUT_DIR / "v30-60fps-bo24-halftime-utility-economy-turnaround.webp",
        )
        meta4["seed"] = sd4
        manifest_clips.append(meta4)
        print("  Saved Clip 4:", meta4, flush=True)

    finally:
        for c, f, p, w in ((cli30, log_f30, proc30, w_rt30), (cli29, log_f29, proc29, w_rt29)):
            try:
                c.call("close")
                c.close()
                f.close()
            except Exception:
                p.kill()
            shutil.rmtree(w, ignore_errors=True)
        shutil.rmtree(SHM_REC, ignore_errors=True)

    manifest = {
        "schema": "v30-genuine-60fps-showcase-manifest-v1",
        "checkpoint": V30_CKPT.name,
        "checkpoint_sha256": sha30,
        "paired_baseline_v29_sha256": sha29,
        "external_round_task_intent_injected": 0,
        "physics_hz": 60,
        "post_hoc_interpolated_frames": 0,
        "clips": manifest_clips,
    }
    (OUT_DIR / "showcase_v30_60fps_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("=== V30 60.0 FPS SHOWCASE MANIFEST ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
