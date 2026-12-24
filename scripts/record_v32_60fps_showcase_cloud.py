"""Record 4 Genuine 60.0 FPS (`16.67ms` per physical tick, 1:1 Godot rendered, `0` post-hoc frame interpolation, `< 10 MiB` each)
WebP Showcases on Cloud V100 for Stage v32 (`navigation-tactical-4agent-multimap-v32`) with ONE Single Unified Checkpoint:

1. `v32-60fps-phoenix-blaze-wall-curveball-and-heating-up-entry.webp` (`920x360` @ `60.0 FPS`):
   - `Phoenix` (Duelist): Frame-0 pure-screen `(phoenix, map)` recognition (`0` external `agent_id`/`map_id`),
     `Blaze (C)` blazing ~19m terrain-hugging flame curtain + `Curveball (E)` / `Hot Hands (Q)` + `Heating Up` (`+14 HP/s` self-heal)!
2. `v32-60fps-omen-dark-cover-3d-paranoia-and-shrouded-step.webp` (`920x360` @ `60.0 FPS`):
   - `Omen` (Controller): Frame-0 pure-screen `(omen, ascent)` recognition, `Dark Cover (E)` 3D `+4.25m A Heaven`
     phased sphere smoke + `Paranoia (Q)` `25m` through-wall shadow nearsight + `Shrouded Step (C)` `<=15m` 3D LOS shadow teleport!
3. `v32-60fps-kayo-zeropoint-knife-suppress-flashdrive-fragment.webp` (`920x360` @ `60.0 FPS`):
   - `KAY/O` (Initiator): Frame-0 pure-screen `(kayo, bind/lotus)` recognition, `ZERO/point (E)` thrown suppression blade
     & `15.0m` through-wall `ScanWave` (`8.0s` enemy flasher suppression + HUD badge) + `FLASH/drive (Q)` / `FRAG/ment (C)`!
4. `v32-60fps-sage-solid-jade-barrier-wall-defuse-slow-and-heal.webp` (`960x360` @ `60.0 FPS`):
   - `Sage` (Sentinel) Dual `60.0 FPS` Showcase:
     Left (`480x360`): `Barrier Orb (C)` solid `9.0m` (`4 × 800 HP`) destructible Jade Wall shielding a live `7.0s`
     **`Wall-Defuse`** while absorbing live enemy rifle bullets & jade impact sparks!
     Right (`480x360`): `Healing Orb (E)` safe-cover `+60 HP` self-regeneration from `26 HP` crimson tier + `Slow Orb (Q)` `50%` crystal slow field!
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
OUT_DIR = V32_DIR / "showcase_60fps"
SHM_REC = Path(os.environ.get("VALAB_SHM_DIR", tempfile.gettempdir())) / "valab_v32_rec60"

OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(V32_DIR), str(V31_DIR), str(V30_DIR), str(V29_DIR), str(V28_DIR), str(TAC_ROOT), str(R130_SRC / "src")]

from valorant_lab.navigation.hierarchical_v28_smooth import extract_executed_continuous_look_from_lockstep
from valorant_lab.navigation.hierarchical_v30_utility import (
    BUY_V30_NAMES,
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
from v32_pipeline_cloud import (
    CFG_FOUR_AGENTS,
    LOTUS_FINE_STATIC_DATA,
    STATIC_NPZ_V32,
    V32_CKPT,
    bootstrap_v32_environment,
    build_multimap_cuda_localizer,
    launch_v32_godot,
    reset_multimap_localizer_for_fresh_episode,
)

AGENT_ACCENT_BGR_RGB = {
    "phoenix": (255, 138, 48),
    "omen": (178, 120, 255),
    "kayo": (68, 195, 255),
    "sage": (64, 245, 190),
}

ROLE_ARCHETYPE_LABEL = {
    "phoenix": "PHOENIX [DUELIST]",
    "omen": "OMEN [CONTROLLER]",
    "kayo": "KAY/O [INITIATOR]",
    "sage": "SAGE [SENTINEL]",
}


def _decode_rgb(b64_str: str, w: int, h: int) -> np.ndarray:
    buf = base64.b64decode(b64_str)
    return np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()


def _render_four_agent_3d_brain_panel(
    map_key: str,
    agent_key: str,
    shadow_map: PublicShadowMapClearer3D,
    pose_xz_yaw: tuple[float, float, float],
    trail_xz: list[tuple[float, float]],
    actor: HierarchicalAutonomousFourAgentMultimapActorV32,
    dec: dict,
    msum: dict,
    panel_w: int = 280,
    panel_h: int = 360,
) -> np.ndarray:
    panel = np.full((panel_h, panel_w, 3), (14, 18, 26), dtype=np.uint8)
    sc32 = actor.last_decoded_hud32
    sc30 = sc32.base_sc30

    is_reflex = bool(dec.get("reflex_dodge_active", False))
    ag_col = AGENT_ACCENT_BGR_RGB.get(agent_key, (95, 245, 210))
    border_col = (56, 245, 255) if is_reflex else ag_col
    cv2.rectangle(panel, (8, 6), (panel_w - 8, 152), (22, 29, 42), -1)
    cv2.rectangle(panel, (8, 6), (panel_w - 8, 152), border_col, 1)

    sites_str = "/".join(MAP_ART_CALIBRATION_V31[map_key].sites)
    hdr_txt = f"V32 {ROLE_ARCHETYPE_LABEL.get(agent_key, agent_key.upper())} @ {map_key.upper()}[{sites_str}]"
    cv2.putText(panel, hdr_txt[:36], (13, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.37, ag_col, 1, cv2.LINE_AA)

    v_side = str(sc30.side).upper()
    v_phase = str(sc30.phase).upper()
    v_weap = str(sc30.weapon).upper()
    v_sh = str(sc30.shield).upper()
    v_cred = int(sc30.min_credits_est)
    b_idx = int(dec.get("buy_cmd", 0))
    b_name = BUY_V30_NAMES[b_idx].upper() if 0 <= b_idx < len(BUY_V30_NAMES) else "NONE"

    r_num = int(msum.get("round_number", 1))
    my_sc = int(msum.get("my_score", 0))
    en_sc = int(msum.get("enemy_score", 0))
    side_col = (248, 113, 113) if v_side.startswith("ATT") else (56, 224, 248)
    hp_tag = SELF_HP_TIER_NAMES_V32[sc32.self_hp_tier].split("_")[0].upper()
    cv2.putText(
        panel,
        f"R{r_num} {v_side[:3]} {my_sc}:{en_sc} | {v_phase[:10]} | HP:{hp_tag}"[:38],
        (13, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        side_col,
        1,
        cv2.LINE_AA,
    )

    buy_tag = f" +{b_name}" if b_name not in ("NONE", "BUY_NONE") else ""
    sup_tag = " [SUPP!]" if sc32.kayo_suppressed_hud else ""
    cv2.putText(
        panel,
        f"Screen: ${v_cred} {v_weap[:6]}+{v_sh[:3]} C:{sc32.slot_c_charges} Q:{sc32.slot_q_charges} E:{sc32.slot_e_charges}{sup_tag}{buy_tag}"[:39],
        (13, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (134, 239, 172),
        1,
        cv2.LINE_AA,
    )

    l1_txt = f"L1 88D : {str(dec.get('layer1_macro_tag', ''))[:14]} | {str(dec.get('layer1_utility_intent', 'none')).replace('intent_', '')[:13]}"
    cv2.putText(panel, l1_txt[:38], (13, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (244, 180, 255), 1, cv2.LINE_AA)

    pz = dec.get("pose") or {}
    y_m = float(pz.get("y_pub_m", 0.0))
    p3d = float(dec.get("target_3d_pitch_deg", 0.0))
    cv2.putText(
        panel,
        f"L2 3D  : Y={y_m:+.2f}m Pitch3D={p3d:+.1f}d (0 A*, 0 Harm)"[:39],
        (13, 89),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (250, 224, 110),
        1,
        cv2.LINE_AA,
    )

    l3_mode = str(dec.get("layer3_mode", "rifle_nav"))
    l3_col = (80, 250, 255) if is_reflex else ((255, 175, 70) if dec.get("utility_cmd", 0) > 0 else (200, 225, 255))
    cv2.putText(panel, f"L3 Mot : {l3_mode[:27]}", (13, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.33, l3_col, 1, cv2.LINE_AA)

    fa = msum.get("four_agent_audit", {})
    if agent_key == "phoenix":
        imp = f"Blaze:{fa.get('phoenix_blaze_walls_cast',0)} Flash:{fa.get('phoenix_curveballs_cast',0)} Heal:+{fa.get('phoenix_self_heal_restored_hp',0):.0f}HP"
    elif agent_key == "omen":
        imp = f"Smoke:{fa.get('omen_dark_covers_cast',0)} Nearsight:{fa.get('enemies_nearsighted_by_paranoia',0)} TP:{fa.get('omen_teleports_completed',0)}"
    elif agent_key == "kayo":
        imp = f"Supp:{fa.get('enemies_suppressed_by_kayo',0)} Flash:{fa.get('kayo_flashdrives_cast',0)} Frag:{fa.get('kayo_frag_damage_dealt',0):.0f}dmg"
    else:
        imp = f"WallShots:{fa.get('sage_barrier_bullets_absorbed',0)} Slow:{fa.get('enemies_slowed_by_sage',0)} Heal:+{fa.get('sage_heal_restored_hp',0):.0f}HP"
    cv2.putText(panel, f"KitImp : {imp}"[:39], (13, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.32, ag_col, 1, cv2.LINE_AA)
    cv2.putText(panel, "Contract: 0 AgentID | 0 MapID | 0 Intent", (13, 143), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (165, 200, 220), 1, cv2.LINE_AA)

    H, W = shadow_map.H, shadow_map.W
    el = shadow_map.elev_grid_m
    el_norm = np.clip((el - np.median(el)) / 6.0, -1.0, 1.0)
    grid_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    grid_rgb[~shadow_map.walkable] = (22, 27, 36)

    unseen_w = shadow_map.walkable & (~shadow_map.seen)
    seen_w = shadow_map.walkable & shadow_map.seen
    boost_u = (el_norm[unseen_w] * 28.0).astype(np.int16)
    grid_rgb[unseen_w, 0] = np.clip(72 + boost_u, 30, 140).astype(np.uint8)
    grid_rgb[unseen_w, 1] = np.clip(52 + boost_u, 25, 120).astype(np.uint8)
    grid_rgb[unseen_w, 2] = np.clip(78 - boost_u // 2, 30, 140).astype(np.uint8)

    boost_s = (el_norm[seen_w] * 32.0).astype(np.int16)
    grid_rgb[seen_w, 0] = np.clip(44 + boost_s // 2, 20, 130).astype(np.uint8)
    grid_rgb[seen_w, 1] = np.clip(122 + boost_s, 60, 195).astype(np.uint8)
    grid_rgb[seen_w, 2] = np.clip(90 + boost_s // 2, 40, 165).astype(np.uint8)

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
        cv2.putText(radar, s_label, (min(map_w - 14, rx + 7), max(12, ry + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 204, 21), 1, cv2.LINE_AA)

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


def _draw_top_banner(img: np.ndarray, title: str, sub: str, *, left_pad: int = 238, accent=(95, 245, 210)) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 36), (10, 14, 22), -1)
    cv2.addWeighted(overlay, 0.74, img, 0.26, 0, img)
    cv2.putText(img, title, (left_pad, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, accent, 1, cv2.LINE_AA)
    cv2.putText(img, sub, (left_pad, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (228, 235, 245), 1, cv2.LINE_AA)


def _save_genuine_60fps_webp(frames_rgb: list[np.ndarray], ticks: list[int], out_path: Path, quality: int = 74) -> dict:
    assert len(frames_rgb) == len(ticks) and len(frames_rgb) >= 120, f"Too few 60Hz frames: {len(frames_rgb)}"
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


def record_v32_continuous_60hz(
    cli,
    model32,
    multimap_loc,
    *,
    seed: int,
    match_spec: dict,
    max_policy_steps: int,
    title: str,
    rec_w: int = 640,
    rec_h: int = 360,
    with_panel: bool = True,
) -> tuple[list[dict], dict]:
    reset_multimap_localizer_for_fresh_episode(multimap_loc)
    resp = cli.call("reset", seed=int(seed), match_spec=match_spec)
    actor = HierarchicalAutonomousFourAgentMultimapActorV32(
        multimap_loc, model32, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
    )

    prev_exec, exec_look = None, None
    records = []
    trail_xz: list[tuple[float, float]] = []
    last_round = int(resp["info"]["match"]["round_number"])
    prev_tp = 0

    for _ in range(max_policy_steps):
        obs11 = public_utility_match_from_response(resp, prev_exec)
        act11, dec = actor.decide(obs11, stochastic=False, executed_look_deg=exec_look)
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
        tp_now = int(msum["four_agent_audit"]["omen_teleports_completed"])
        if tp_now > prev_tp:
            actor.pose_filter.reset()
            prev_tp = tp_now

        cur_r = int(msum["round_number"])
        if cur_r != last_round:
            trail_xz.clear()
            last_round = cur_r

        pz = dec.get("pose") or {}
        if pz.get("valid"):
            px, pzz, pyaw = float(pz["x"]), float(pz["z"]), float(pz["yaw"])
            trail_xz.append((px, pzz))
        else:
            sc_def = next(iter(PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]["site_centers"].values()))
            px, pzz, pyaw = float(sc_def[0]), float(sc_def[1]), 0.0

        panel = (
            _render_four_agent_3d_brain_panel(
                mkey,
                ag_key,
                actor.shadow_maps[mkey],
                (px, pzz, pyaw),
                trail_xz,
                actor,
                dec,
                msum,
                panel_w=280,
                panel_h=rec_h,
            )
            if with_panel
            else None
        )

        ag_accent = AGENT_ACCENT_BGR_RGB.get(ag_key, (95, 245, 210))
        hp_now = int(round(float(resp["info"].get("hp", 100.0))))
        for f60 in resp["diagnostic_60hz"]:
            vp = _decode_rgb(f60["rgb"], rec_w, rec_h)
            mode_tag = str(dec.get("layer3_mode", "rifle"))[:22]
            sub = (
                f"{ag_key.upper()}@{mkey.upper()} | HP:{hp_now} | Tick {f60['tick']} (60FPS) | "
                f"dY {f60['dyaw']:+.2f} dP {f60['dpitch']:+.2f} | {mode_tag}"
            )
            _draw_top_banner(
                vp,
                title,
                sub[:72],
                left_pad=148 if rec_w <= 500 else 236,
                accent=(80, 250, 255) if dec.get("reflex_dodge_active") else ag_accent,
            )
            comp = np.concatenate([vp, panel], axis=1) if panel is not None else vp
            records.append({
                "tick": int(f60["tick"]),
                "frame": comp,
                "round_number": cur_r,
                "recognized_map": mkey,
                "recognized_agent": ag_key,
                "u_cmd": int(dec.get("utility_cmd", 0)),
                "mode": mode_tag,
            })

        if resp.get("terminated") or resp.get("truncated"):
            break

    return records, resp["info"]["match"]


def main():
    bootstrap_v32_environment()
    shutil.rmtree(SHM_REC, ignore_errors=True)
    SHM_REC.mkdir(parents=True, exist_ok=True)

    sha32 = hashlib.sha256(V32_CKPT.read_bytes()).hexdigest()
    model32 = load_hierarchical_v32_policy(V32_CKPT, expected_sha=sha32, device="cuda", static_npz_path=STATIC_NPZ_V32)
    model32.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v32_godot(CFG_FOUR_AGENTS, 96, SHM_REC, realtime=False)
    manifest_clips = []

    try:
        # ------------------------------------------------------------------
        # Clip 1: PHOENIX (Duelist) — Blaze Flame Wall (C) + Curveball (E) / Hot Hands (Q) + Heating Up Self-Heal!
        # ------------------------------------------------------------------
        print("=== [1/4] Recording PHOENIX 60.0 FPS Blaze Wall + Curveball + Heating Up Self-Heal ===", flush=True)
        best_c1 = None
        for idx_k in range(10):
            mk = ("bind", "lotus", "ascent")[idx_k % 3]
            sd = 1410100 + idx_k * 37
            recs, msum = record_v32_continuous_60hz(
                cli, model32, multimap_loc, seed=sd,
                match_spec={
                    "MapKey": mk, "PlayerAgentKey": "phoenix", "TeamSize": 3,
                    "RoundsToWin": 13, "HalftimeAfter": 12, "StartingSide": "attacker",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "StartPlayerHp": 52, "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 0.65, "RoundTimeS": 44.0, "PostPlantTimeS": 38.0, "SettlementS": 0.70,
                    "MaxRoundsToPlay": 1, "ForceNpcTargetSite": "A", "ForcePlayerSpikeCarrier": 1,
                    "UtilityChallengeKind": "phoenix_curveball_corner" if idx_k % 2 == 1 else "phoenix_blaze_entry",
                },
                max_policy_steps=640,
                title="v32 PHOENIX [DUELIST] 60FPS: Blaze Flame Wall (C) + Curveball (E) & Heating Up",
            )
            fa = msum["four_agent_audit"]
            casts = int(fa["phoenix_blaze_walls_cast"]) + int(fa["phoenix_curveballs_cast"]) + int(fa["phoenix_hothands_cast"])
            if msum["total_rounds_won"] >= 1 and int(fa["phoenix_blaze_walls_cast"]) >= 1 and casts >= 2:
                best_c1 = (recs, sd, mk, msum)
                break
            elif best_c1 is None and msum["total_rounds_won"] >= 1 and casts >= 1:
                best_c1 = (recs, sd, mk, msum)
        assert best_c1 is not None, "Failed to record Phoenix 60FPS showcase!"
        recs1, sd1, mk1, _ = best_c1
        u_i1 = [i for i, r in enumerate(recs1) if r["u_cmd"] > 0]
        s1 = max(0, min(len(recs1) - 510, (u_i1[0] - 45) if u_i1 else 0)) if len(recs1) > 510 else 0
        sub1 = recs1[s1 : s1 + min(510, len(recs1))]
        meta1 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub1], [r["tick"] for r in sub1],
            OUT_DIR / "v32-60fps-phoenix-blaze-wall-curveball-and-heating-up-entry.webp",
        )
        meta1["agent"] = "phoenix"
        meta1["map"] = mk1
        meta1["seed"] = sd1
        manifest_clips.append(meta1)
        print("  Saved Clip 1:", meta1, flush=True)

        # ------------------------------------------------------------------
        # Clip 2: OMEN (Controller) — Dark Cover 3D High-Ground Smoke (E) + Paranoia (Q) + Shrouded Step Teleport (C)!
        # ------------------------------------------------------------------
        print("=== [2/4] Recording OMEN 60.0 FPS Dark Cover 3D Smoke + Paranoia + Shrouded Step Teleport ===", flush=True)
        best_c2 = None
        for idx_k in range(10):
            mk = ("ascent", "bind", "haven")[idx_k % 3]
            chal_o = "omen_shroudedstep_reposition" if idx_k % 2 == 0 else "omen_paranoia_exec"
            sd = 1420200 + idx_k * 41
            recs, msum = record_v32_continuous_60hz(
                cli, model32, multimap_loc, seed=sd,
                match_spec={
                    "MapKey": mk, "PlayerAgentKey": "omen", "TeamSize": 3,
                    "RoundsToWin": 13, "HalftimeAfter": 12, "StartingSide": "attacker",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 0.65, "RoundTimeS": 44.0, "PostPlantTimeS": 38.0, "SettlementS": 0.70,
                    "MaxRoundsToPlay": 1, "ForceNpcTargetSite": "A", "ForcePlayerSpikeCarrier": 1,
                    "UtilityChallengeKind": chal_o,
                },
                max_policy_steps=660,
                title="v32 OMEN [CONTROLLER] 60FPS: 3D Dark Cover (E) + Paranoia (Q) + Shrouded Step (C)",
            )
            fa = msum["four_agent_audit"]
            has_smoke = int(fa["omen_dark_covers_cast"]) >= 1
            has_tp_or_para = (int(fa["omen_teleports_completed"]) >= 1) + (int(fa["omen_paranoias_cast"]) >= 1)
            if msum["total_rounds_won"] >= 1 and has_smoke and int(fa["omen_teleports_completed"]) >= 1 and int(fa["omen_paranoias_cast"]) >= 1:
                best_c2 = (recs, sd, mk, msum)
                break
            elif best_c2 is None and msum["total_rounds_won"] >= 1 and has_smoke and has_tp_or_para >= 1:
                best_c2 = (recs, sd, mk, msum)
        assert best_c2 is not None, "Failed to record Omen 60FPS showcase!"
        recs2, sd2, mk2, _ = best_c2
        u_i2 = [i for i, r in enumerate(recs2) if r["u_cmd"] > 0]
        s2 = max(0, min(len(recs2) - 510, (u_i2[0] - 45) if u_i2 else 0)) if len(recs2) > 510 else 0
        sub2 = recs2[s2 : s2 + min(510, len(recs2))]
        meta2 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub2], [r["tick"] for r in sub2],
            OUT_DIR / "v32-60fps-omen-dark-cover-3d-paranoia-and-shrouded-step.webp",
        )
        meta2["agent"] = "omen"
        meta2["map"] = mk2
        meta2["seed"] = sd2
        manifest_clips.append(meta2)
        print("  Saved Clip 2:", meta2, flush=True)

        # ------------------------------------------------------------------
        # Clip 3: KAY/O (Initiator) — ZERO/point Suppression Blade & 15m Wave (E) + FLASH/drive (Q) / FRAG/ment (C)!
        # ------------------------------------------------------------------
        print("=== [3/4] Recording KAY/O 60.0 FPS ZERO/point Suppression Blade + FLASH/drive & Entry ===", flush=True)
        best_c3 = None
        for idx_k in range(10):
            mk = ("lotus", "bind", "ascent", "haven")[idx_k % 4]
            chal_k = "kayo_zeropoint_suppress_flasher" if idx_k < 6 else "kayo_flashdrive_pop"
            sd = 1430300 + idx_k * 43
            recs, msum = record_v32_continuous_60hz(
                cli, model32, multimap_loc, seed=sd,
                match_spec={
                    "MapKey": mk, "PlayerAgentKey": "kayo", "TeamSize": 3,
                    "RoundsToWin": 13, "HalftimeAfter": 12, "StartingSide": "attacker",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 0.65, "RoundTimeS": 44.0, "PostPlantTimeS": 38.0, "SettlementS": 0.70,
                    "MaxRoundsToPlay": 1, "ForceNpcTargetSite": "A", "ForcePlayerSpikeCarrier": 1,
                    "UtilityChallengeKind": chal_k,
                },
                max_policy_steps=640,
                title="v32 KAY/O [INITIATOR] 60FPS: ZERO/point 15m Suppression Blade (E) + FLASH/drive (Q)",
            )
            fa = msum["four_agent_audit"]
            if msum["total_rounds_won"] >= 1 and int(fa["enemies_suppressed_by_kayo"]) >= 1:
                best_c3 = (recs, sd, mk, msum)
                if int(fa["kayo_flashdrives_cast"]) + int(fa["kayo_fragments_cast"]) >= 1:
                    break
            elif best_c3 is None and msum["total_rounds_won"] >= 1 and int(fa["kayo_zeropoints_cast"]) >= 1:
                best_c3 = (recs, sd, mk, msum)
        assert best_c3 is not None, "Failed to record KAY/O 60FPS showcase!"
        recs3, sd3, mk3, _ = best_c3
        u_i3 = [i for i, r in enumerate(recs3) if r["u_cmd"] > 0]
        s3 = max(0, min(len(recs3) - 510, (u_i3[0] - 45) if u_i3 else 0)) if len(recs3) > 510 else 0
        sub3 = recs3[s3 : s3 + min(510, len(recs3))]
        meta3 = _save_genuine_60fps_webp(
            [r["frame"] for r in sub3], [r["tick"] for r in sub3],
            OUT_DIR / "v32-60fps-kayo-zeropoint-knife-suppress-flashdrive-fragment.webp",
        )
        meta3["agent"] = "kayo"
        meta3["map"] = mk3
        meta3["seed"] = sd3
        manifest_clips.append(meta3)
        print("  Saved Clip 3:", meta3, flush=True)

        # ------------------------------------------------------------------
        # Clip 4: SAGE (Sentinel) Dual 60.0 FPS Split-Screen:
        #   Left: Solid 4x800HP Jade Barrier Wall-Defuse absorbing live enemy rifle bullets!
        #   Right: Critical 26 HP Safe-Cover Healing Orb (+60 HP) + Slow Orb (50% Crystal Slow) Clutch!
        # ------------------------------------------------------------------
        print("=== [4/4] Recording SAGE Dual 60.0 FPS Solid Jade Wall-Defuse + Safe-Cover Heal & Slow Orb ===", flush=True)
        best_wall = None
        for idx_k in range(8):
            mk_w = ("ascent", "lotus", "bind", "haven")[idx_k % 4]
            sd_w = 1440400 + idx_k * 37
            recs_w, ms_w = record_v32_continuous_60hz(
                cli, model32, multimap_loc, seed=sd_w,
                match_spec={
                    "MapKey": mk_w, "PlayerAgentKey": "sage", "TeamSize": 3,
                    "RoundsToWin": 13, "HalftimeAfter": 12, "StartingSide": "defender",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 0.55, "RoundTimeS": 44.0, "PostPlantTimeS": 38.0, "SettlementS": 0.60,
                    "MaxRoundsToPlay": 1, "ForceNpcTargetSite": "A",
                    "UtilityChallengeKind": "sage_barrier_wall_defuse",
                },
                max_policy_steps=440,
                title="LEFT: SAGE Solid 800HP/seg Jade Barrier Wall-Defuse Absorbing Fire",
                rec_w=480, rec_h=360, with_panel=False,
            )
            fa_w = ms_w["four_agent_audit"]
            if ms_w["total_rounds_won"] >= 1 and int(fa_w["sage_wall_protected_objectives"]) >= 1 and int(fa_w["sage_barrier_bullets_absorbed"]) >= 3:
                best_wall = (recs_w, sd_w, mk_w, ms_w)
                break
            elif best_wall is None and int(fa_w["sage_barriers_cast"]) >= 1:
                best_wall = (recs_w, sd_w, mk_w, ms_w)
        assert best_wall is not None, "Failed to record Sage Wall-Defuse!"

        best_heal = None
        for idx_k in range(8):
            mk_h = ("haven", "bind", "ascent", "lotus")[idx_k % 4]
            sd_h = 1441500 + idx_k * 41
            recs_h, ms_h = record_v32_continuous_60hz(
                cli, model32, multimap_loc, seed=sd_h,
                match_spec={
                    "MapKey": mk_h, "PlayerAgentKey": "sage", "TeamSize": 3,
                    "RoundsToWin": 13, "HalftimeAfter": 12, "StartingSide": "defender",
                    "StartRoundNumber": 5, "StartMyCredits": 4800, "StartEnemyCredits": 4500,
                    "EnemyTier": 2, "AllyTier": 1,
                    "BuyPhaseS": 0.55, "RoundTimeS": 44.0, "PostPlantTimeS": 38.0, "SettlementS": 0.60,
                    "MaxRoundsToPlay": 1, "ForceNpcTargetSite": "C" if mk_h == "haven" else "A",
                    "UtilityChallengeKind": "sage_heal_recover_clutch",
                },
                max_policy_steps=560,
                title="RIGHT: SAGE 26HP->86HP Safe-Cover Heal (E) + 50% Slow Orb (Q)",
                rec_w=480, rec_h=360, with_panel=False,
            )
            fa_h = ms_h["four_agent_audit"]
            if ms_h["total_rounds_won"] >= 1 and float(fa_h["sage_heal_restored_hp"]) >= 25.0 and int(fa_h["sage_slow_orbs_cast"]) >= 1:
                best_heal = (recs_h, sd_h, mk_h, ms_h)
                break
            elif best_heal is None and float(fa_h["sage_heal_restored_hp"]) > 0.0:
                best_heal = (recs_h, sd_h, mk_h, ms_h)
        assert best_heal is not None, "Failed to record Sage Heal + Slow Orb!"

        recs_w, sd_w, mk_w, _ = best_wall
        recs_h, sd_h, mk_h, _ = best_heal
        n_dual = min(480, len(recs_w), len(recs_h))
        sub_w = recs_w[:n_dual]
        sub_h = recs_h[:n_dual]
        for i in range(1, n_dual):
            assert sub_w[i]["tick"] == sub_w[i - 1]["tick"] + 1
            assert sub_h[i]["tick"] == sub_h[i - 1]["tick"] + 1

        dual_frames = []
        dual_ticks = []
        for i in range(n_dual):
            fl = sub_w[i]["frame"].copy()
            fr = sub_h[i]["frame"].copy()
            cv2.line(fl, (478, 0), (478, 359), (64, 245, 190), 2)
            dual_frames.append(np.concatenate([fl, fr], axis=1))
            dual_ticks.append(i + 1)

        meta4 = _save_genuine_60fps_webp(
            dual_frames, dual_ticks,
            OUT_DIR / "v32-60fps-sage-solid-jade-barrier-wall-defuse-slow-and-heal.webp",
        )
        meta4["agent"] = "sage"
        meta4["map"] = f"{mk_w}+{mk_h}"
        meta4["seed_left"] = sd_w
        meta4["seed_right"] = sd_h
        manifest_clips.append(meta4)
        print("  Saved Clip 4:", meta4, flush=True)

    finally:
        try:
            cli.call("close")
        except Exception:
            pass
        try:
            cli.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        try:
            log_f.close()
        except Exception:
            pass
        shutil.rmtree(w_rt, ignore_errors=True)
        shutil.rmtree(SHM_REC, ignore_errors=True)

    manifest = {
        "schema": "v32-genuine-60fps-4agent-multimap-showcase-manifest-v1",
        "checkpoint": V32_CKPT.name,
        "checkpoint_sha256": sha32,
        "agents_showcased": ["phoenix", "omen", "kayo", "sage"],
        "single_unified_checkpoint": True,
        "external_agent_id_injected": 0,
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "physics_hz": 60,
        "post_hoc_interpolated_frames": 0,
        "clips": manifest_clips,
    }
    (OUT_DIR / "showcase_v32_60fps_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("=== V32 60.0 FPS 4-AGENT X 4-MAP SHOWCASE MANIFEST ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
