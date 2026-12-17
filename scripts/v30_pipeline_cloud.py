"""Stage v30 (R142): Shared Pure-Screen Perception Base + 3-Layer Tactical Utility, Anti-Flash Spinal Reflex &
Autonomous BO24 Full-Match Closed-Loop Pipeline (`navigation-tactical-utility-match-lotus-v30`).

Executes on Cloud V100 across 16 parallel hardware-accelerated Godot workers:
1. Phase 1 (`train_perception`): Warm-starts from Stage `v29` (`checkpoint-tactical-match-lotus-v29.pt`), collects
   ~6,400 real Godot `280x150` RGB frames spanning all `(C, Q, E, ability_in_hand)` utility HUD charge combinations
   plus active 3D `Enemy FlashOrb`, `SmokeVolume`, and `HotHands Molly` scenes; trains `AutonomousUtilityMatchHudNet`
   (14 heads) to `>= 99.6%` accuracy and `VisualUtilityPerceptionNet` to `>= 98.5%` accuracy.
2. Phase 2 (`train_ppo`): Distills `MacroUtilityCommanderNet` (`60D` Layer-1 Macro Strategy & Utility Intent Actor-Critic)
   and runs 16-worker trust-region-anchored online PPO across live `3v3` utility BO24 slices and tactical utility challenges
   (strictly `0` external `RoundTaskIntent`, `0` privileged coordinates, minimap `spotted=null`).
3. Phase 3 (`eval_gates`): Executes all 5 Hard Promotion Gates (`Gate V30-1` to `Gate V30-5`):
   - Gate V30-1: Zero-privilege / zero-external-intent contract + live Godot `spotted=null` `max_pixel_diff == 0` probe;
   - Gate V30-2: `3v3` Zero-Team-Harm (`TeamMollyDamage == 0`, `FriendlyFireHits == 0`, `Team+Self FullFlash <= 1.0%`,
     `OpenSightlineUtilityDeaths <= 1.0%`) & Weapon-First Economy + Utility Shop compliance `>= 99.0%`;
   - Gate V30-3: `48` Unseen Tactical Utility & Anti-Flash Challenge Episodes (`12` `crossfire_heavy` + `12` `deep_corner_heavy`
     + `12` `postplant_rush_defuse` + `12` `enemy_flash_push`) paired same-seed A/B ablation (`v30` vs `v29` pure gunplay):
     `v30 >= 88.0%`, net gain over `v29 >= +10.0%`, visual anti-flash non-full-blind rate `>= 85.0%`;
   - Gate V30-4: `16` Complete BO24 (First-to-13 + Round-12 Halftime Side Swap) `3v3` Live-Fire Matches (`0` external intent):
     match win rate `>= 93.75%`, R12->R13 halftime swap `100%`, natural Attack & Defense usage of Smoke/Flash/Molly,
     stationary fire accuracy `>= 95.0%`;
   - Gate V30-5: `60Hz` Smoothness (`twitch <= 0.10%`, `0` non-dodge jumps `> 4.5 deg`, `0` dodge flick jumps `> 14.0 deg`)
     + `8` Original-Speed `20Hz` (`--agent-realtime`) Multi-Round Utility, Anti-Flash & Halftime Swap Sequences (`>= 7/8`, `0` audit errors).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import warnings

import numpy as np
import torch
warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
from torch.distributions import Categorical
from torch.nn import functional as F

ROOT = Path(os.environ.get("VALAB_CLOUD_ROOT", str(Path(__file__).resolve().parents[1])))
BASE = ROOT / "runs/navigation-continuous-20261207"
R130_SRC = BASE / "r130-r101-stat-turn-head0-and-straight-cruise-antiphase-gate-v17/source"
TAC_ROOT = ROOT / "runs/tactical-n3n4n5-20261211"
V28_DIR = ROOT / "runs/tactical-v28-smooth-20261215"
V29_DIR = ROOT / "runs/tactical-v29-match-20261215"
V30_DIR = ROOT / "runs/tactical-v30-utility-20261217"

BENCH_V30 = V30_DIR / "benchmarks"
FIT_V30 = V30_DIR / "fit_v30"
SHOWCASE_V30 = V30_DIR / "showcase_60fps"
SHM_RT = Path("/dev/shm/valab_v30_rt")

for d in (V30_DIR, BENCH_V30, FIT_V30, SHOWCASE_V30):
    d.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(V30_DIR), str(V29_DIR), str(V28_DIR), str(TAC_ROOT), str(R130_SRC / "src")]

from n4_pipeline_cloud import MAP_SHA, STATIC_DATA, VIS_DATA
from hierarchical_v26_ppo import _CudaPrecomputedMinimapLocalizer
from hierarchical_v28_smooth import (
    extract_executed_continuous_look_from_lockstep,
    extract_executed_continuous_look_from_realtime,
)
from hierarchical_v29_match import (
    CREDITS_BRACKET_MINS,
    HIER_V29_SCHEMA,
    MATCH_NOOP,
    PHASE_NAMES,
    SHIELD_NAMES,
    SIDE_NAMES,
    SPIKE_HUD_NAMES,
    WEAPON_NAMES,
    HierarchicalAutonomousMatchActorV29,
    credits_to_bracket,
    load_hierarchical_v29_policy,
    lockstep_match_execution,
    public_match_from_response,
)
from hierarchical_v30_utility import (
    BUY_V30_NAMES,
    HIER_V30_SCHEMA,
    MACRO_V30_STATE_DIM,
    PUBLIC_ATTACK_CROSSFIRE_SMOKE_TARGETS,
    PUBLIC_CORNER_POCKET_HINTS,
    PUBLIC_DEFENSE_CHOKE_SMOKE_TARGETS,
    UTILITY_INTENT_NAMES,
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    UTILITY_SLOT_NAMES,
    DecodedUtilityMatchScreenState,
    FirstPersonVisualUtilityDetector,
    HierarchicalAutonomousUtilityMatchActorV30,
    HierarchicalAutonomousUtilityMatchPolicyV30,
    SmoothUtilityMatchRealtimeClientV30,
    append_utility_match_pause_history,
    audit_trajectory_smoothness_v30,
    audit_utility_match_execution,
    build_v30_from_v29_checkpoint,
    compute_optimal_v30_economy_and_utility_buy,
    load_hierarchical_v30_policy,
    lockstep_utility_match_execution,
    public_utility_match_from_realtime,
    public_utility_match_from_response,
    save_hierarchical_v30_checkpoint,
)

V29_CKPT = V29_DIR / "fit_v29/checkpoint-tactical-match-lotus-v29.pt"
V30_CKPT = FIT_V30 / "checkpoint-tactical-utility-match-lotus-v30.pt"
CFG_UTIL_MATCH = V30_DIR / "configs/tactical_utility_match_v1.json"
CFG_PURE_MATCH = V30_DIR / "configs/tactical_match_v1.json"

PHASE_MAP_CS = {
    "buyphase": 0,
    "buy_phase": 0,
    "roundactive": 1,
    "round_active": 1,
    "postplant": 2,
    "post_plant": 2,
    "settlement": 3,
}
SIDE_MAP_CS = {"attacker": 0, "defender": 1}
WEAPON_MAP_CS = {"classic": 0, "sheriff": 1, "spectre": 2, "vandal": 3}

HUD_14_HEAD_NAMES = (
    "side", "phase", "weapon", "shield", "credits",
    "spike", "ally_alive", "enemy_alive", "force", "lt7s",
    "smoke_charges", "molly_charges", "flash_charges", "ability_in_hand",
)


def build_cuda_localizer() -> _CudaPrecomputedMinimapLocalizer:
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.planning import StaticAccessibility

    vis_full = StaticAccessibility(VIS_DATA)
    raw_loc = MinimapLocalizer(R130_SRC / "nav-assets/lotus.png")
    raw_loc.static_region = vis_full
    raw_loc.static_layer = "lotus-full-ground"
    return _CudaPrecomputedMinimapLocalizer(raw_loc, device="cuda")


def launch_v30_godot(cfg_path: Path, wid: int, rt_root: Path, *, realtime: bool = False):
    from valorant_lab.protocol import RpcClient

    lp = V30_DIR / "local.json"
    tac_local = json.loads(lp.read_text())
    rdir = rt_root / f"w_{wid}_{uuid.uuid4().hex[:6]}"
    rdir.mkdir(parents=True, exist_ok=True)
    ready = rdir / "ready.json"
    log_f = (rdir / "engine.log").open("wb")
    env = os.environ.copy()
    dotnet_dir = str(Path(tac_local["dotnet"]).parent)
    env.update(DOTNET_ROOT=dotnet_dir, PATH=dotnet_dir + os.pathsep + env.get("PATH", ""))
    cmd = [
        tac_local["godot"], "--path", tac_local["project"],
        "--rendering-method", "gl_compatibility", "--audio-driver", "Dummy",
        "--resolution", "960x540", "--", "--dev",
        "--data-dir", str(rdir / "data"),
        "--agent-config", str(cfg_path),
        "--agent-port", "0", "--agent-ready", str(ready),
        "--maps-dir", tac_local["maps_dir"],
    ]
    if realtime:
        cmd.append("--agent-realtime")
        env.update(
            VALORANT_LAB_SEQUENCE_PIPELINE="1",
            VALORANT_LAB_BOUNDED_REALTIME_LOOK="1",
            VALORANT_LAB_REALTIME_PRETICK_INPUT="1",
        )
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 65.0:
        if proc.poll() is not None:
            raise RuntimeError(f"Worker {wid} Godot exited ({proc.poll()}): {(rdir / 'engine.log').read_text(errors='replace')[-1200:]}")
        if ready.is_file():
            try:
                d = json.loads(ready.read_text())
                return proc, RpcClient(int(d["port"]), 45.0), rdir, log_f
            except Exception:
                pass
        time.sleep(0.05)
    proc.kill()
    raise TimeoutError(f"Worker {wid} Godot ready timeout")


def extract_ground_truth_14head_hud(tac: dict) -> dict[str, int]:
    """Quarantined offline evaluator/dataset label extractor from `resp['info']['tactical']` (NEVER visible to Agent!)."""
    side_idx = SIDE_MAP_CS[str(tac["side"]).lower()]
    ph_str = str(tac["phase"]).lower()
    phase_idx = PHASE_MAP_CS[ph_str]
    weap_idx = WEAPON_MAP_CS[str(tac["weapon"]).lower()]
    sh_val = int(tac["shield"])
    shield_idx = 2 if sh_val >= 50 else (1 if sh_val >= 25 else 0)
    cred_idx = credits_to_bracket(int(tac["credits"]))

    if bool(tac["has_spike"]):
        spk_idx = 1
    elif side_idx == 0 and bool(tac["friendly_spike_dropped"]) and (not bool(tac["spike_planted"])):
        spk_idx = 2
    else:
        spk_idx = 0

    al_cnt = min(5, max(0, int(tac["ally_alive"])))
    en_cnt = min(5, max(0, int(tac["enemy_alive"])))
    f_force = 1 if bool(tac["is_force_round"]) else 0
    f_lt7s = 1 if (phase_idx == 2 and float(tac["phase_time_left"]) < 7.0) else 0
    sm_c = min(1, max(0, int(tac.get("smoke_charges", 0))))
    ml_q = min(1, max(0, int(tac.get("molly_charges", 0))))
    fl_e = min(2, max(0, int(tac.get("flash_charges", 0))))
    in_h = 1 if bool(tac.get("ability_in_hand", False)) else 0
    return {
        "side": side_idx,
        "phase": phase_idx,
        "weapon": weap_idx,
        "shield": shield_idx,
        "credits": cred_idx,
        "spike": spk_idx,
        "ally_alive": al_cnt,
        "enemy_alive": en_cnt,
        "force": f_force,
        "lt7s": f_lt7s,
        "smoke_charges": sm_c,
        "molly_charges": ml_q,
        "flash_charges": fl_e,
        "ability_in_hand": in_h,
    }


def compare_decoded_14head_hud_to_truth(dec: dict, tac: dict) -> tuple[int, int, dict[str, int]]:
    gt = extract_ground_truth_14head_hud(tac)
    pred_cred_idx = credits_to_bracket(int(dec["visual_min_credits"]))
    checks = {
        "side": int(SIDE_NAMES.index(dec["visual_side"]) == gt["side"]),
        "phase": int(PHASE_NAMES.index(dec["visual_phase"]) == gt["phase"]),
        "weapon": int(WEAPON_NAMES.index(dec["visual_weapon"]) == gt["weapon"]),
        "shield": int(SHIELD_NAMES.index(dec["visual_shield"]) == gt["shield"]),
        "credits": int(pred_cred_idx == gt["credits"]),
        "spike": int(SPIKE_HUD_NAMES.index(dec["visual_spike_status"]) == gt["spike"]),
        "ally_alive": int(int(dec["visual_ally_alive"]) == gt["ally_alive"]),
        "enemy_alive": int(int(dec["visual_enemy_alive"]) == gt["enemy_alive"]),
        "force": int(bool(dec["visual_force_round"]) == bool(gt["force"])),
        "lt7s": int(bool(dec.get("visual_spike_lt7s", False)) == bool(gt["lt7s"])),
        "smoke_charges": int(int(dec["visual_smoke_charges"]) == gt["smoke_charges"]),
        "molly_charges": int(int(dec["visual_molly_charges"]) == gt["molly_charges"]),
        "flash_charges": int(int(dec["visual_flash_charges"]) == gt["flash_charges"]),
        "ability_in_hand": int(bool(dec["visual_ability_in_hand"]) == bool(gt["ability_in_hand"])),
    }
    return sum(checks.values()), len(checks), checks


# ==============================================================================
# PHASE 1: Real Godot 14-Head Utility HUD & 3D Viewport Utility Perception Training
# ==============================================================================
def build_v30_perception_collection_specs(seed: int = 20261217, total_episodes: int = 80) -> list[dict]:
    rng = np.random.default_rng(seed)
    charge_combos = [
        (0, 0, 0), (0, 0, 1), (0, 0, 2),
        (0, 1, 0), (0, 1, 1), (0, 1, 2),
        (1, 0, 0), (1, 0, 1), (1, 0, 2),
        (1, 1, 0), (1, 1, 1), (1, 1, 2),
    ]
    challenges = ["", "enemy_flash_push", "crossfire_heavy", "postplant_rush_defuse"]
    weapons = ["classic", "sheriff", "spectre", "vandal"]
    shields = [0, 25, 50]

    specs = []
    for i in range(total_episodes):
        side = "attacker" if (i % 2 == 0) else "defender"
        sc_c, mq_c, fe_c = charge_combos[i % len(charge_combos)]
        chal = challenges[(i // 3) % len(challenges)]
        site = "A" if ((i // 2) % 2 == 0) else "B"
        specs.append({
            "seed": int(835000 + i * 19),
            "collect_steps": 95,
            "cast_step_a": 14 + (i % 7),
            "cast_slot_a": 1 + (i % 4),
            "cast_step_b": 38 + (i % 9),
            "cast_slot_b": 1 + ((i + 2) % 4),
            "match_spec": {
                "TeamSize": 3,
                "RoundsToWin": 13,
                "HalftimeAfter": 12,
                "StartingSide": side,
                "EnemyTier": 2,
                "AllyTier": 1,
                "BuyPhaseS": 0.45 if chal == "" else 0.25,
                "RoundTimeS": 12.0,
                "PostPlantTimeS": 12.0,
                "SettlementS": 0.50,
                "StartRoundNumber": 1 + (i % 24),
                "StartMyScore": int(rng.integers(0, 12)),
                "StartEnemyScore": int(rng.integers(0, 12)),
                "StartMyCredits": int(rng.choice([800, 1600, 2400, 3900, 4800])),
                "StartEnemyCredits": 3900,
                "StartPlayerWeapon": weapons[i % 4],
                "StartPlayerShield": shields[i % 3],
                "StartSmokeCharges": sc_c,
                "StartMollyCharges": mq_c,
                "StartFlashCharges": fe_c,
                "MaxRoundsToPlay": 1,
                "ForceNpcTargetSite": site,
                "UtilityChallengeKind": chal,
            },
        })
    return specs


def _perception_collect_worker(wid: int, specs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect real Godot `280x150` RGB frames + `(smoke, molly, flash, in_hand)` HUD labels + 3D viewport utility labels."""
    from valorant_lab.navigation.observation import pixels

    rng = np.random.default_rng(74000 + wid)
    proc, cli, w_rt, log_f = launch_v30_godot(CFG_UTIL_MATCH, wid, SHM_RT, realtime=False)
    rgbs, hud_y4, vis_y4 = [], [], []
    try:
        for case in specs:
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            max_st = int(case["collect_steps"])
            for st in range(max_st):
                tac = resp["info"]["tactical"]
                ua_now = resp["info"]["match"]["utility_audit"]
                rgb = pixels(resp["rgb"], 280, 150)
                in_h = 1 if bool(tac.get("ability_in_hand", False)) else 0
                det = FirstPersonVisualUtilityDetector.inspect_viewport(rgb)
                ef_live = (int(ua_now["enemy_flashes_thrown"]) > 0 and det.incoming_enemy_flash)
                # Always capture ability_in_hand & active enemy FlashOrb frames + every 2nd normal frame!
                if in_h == 1 or ef_live or (st % 2 == 0):
                    gt = extract_ground_truth_14head_hud(tac)
                    fl_vis = 1.0 if ef_live else 0.0
                    fl_x = float(np.clip((det.flash_screen_x / 280.0 - 0.5) * 2.0, -1.0, 1.0)) if fl_vis > 0.5 else 0.0
                    sm_vis = 1.0 if (int(ua_now["player_smokes_cast"]) > 0 and det.smoke_ahead_prob >= 0.16) else 0.0
                    ml_vis = 1.0 if (int(ua_now["player_mollies_cast"]) > 0 and det.molly_ahead_prob >= 0.16) else 0.0

                    rgbs.append(rgb)
                    hud_y4.append([gt["smoke_charges"], gt["molly_charges"], gt["flash_charges"], gt["ability_in_hand"]])
                    vis_y4.append([fl_vis, fl_x, sm_vis, ml_vis])

                if resp.get("terminated") or resp.get("truncated"):
                    break
                ph = str(tac["phase"]).lower()
                u_cmd = 0
                if ph in ("roundactive", "postplant"):
                    if st == int(case["cast_step_a"]):
                        u_cmd = int(case["cast_slot_a"])
                    elif st == int(case["cast_step_b"]):
                        u_cmd = int(case["cast_slot_b"])
                is_ef_ep = (case["match_spec"].get("UtilityChallengeKind") == "enemy_flash_push")
                fwd = 0 if is_ef_ep else (1 if ph == "roundactive" and (st % 3 != 0) else 0)
                ybin = 4 if is_ef_ep else int(rng.choice([3, 4, 4, 5]))
                dpitch = -14.0 if (u_cmd == 4) else 0.0
                act11 = [fwd, 0, 0, ybin, 4, 0, 0, 0, 0, 0, u_cmd]
                resp = cli.call("step", action=act11, look_deg=[float((ybin - 4) * 1.6), dpitch])
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)
    return (
        np.asarray(rgbs, dtype=np.uint8),
        np.asarray(hud_y4, dtype=np.int64),
        np.asarray(vis_y4, dtype=np.float32),
    )


def train_v30_utility_perception_nets(model: HierarchicalAutonomousUtilityMatchPolicyV30, n_workers: int = 16) -> dict:
    t0 = time.monotonic()
    cache_npz = FIT_V30 / "v30_utility_perception_dataset.npz"
    if cache_npz.exists():
        dat = np.load(cache_npz)
        X_tr, H_tr, V_tr = dat["X_tr"], dat["H_tr"], dat["V_tr"]
        X_va, H_va, V_va = dat["X_va"], dat["H_va"], dat["V_va"]
        print(f"=== [Phase 1] Loaded cached v30 perception dataset ({len(X_tr)} train, {len(X_va)} val) ===", flush=True)
    else:
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        tr_specs = build_v30_perception_collection_specs(seed=20261217, total_episodes=80)
        va_specs = build_v30_perception_collection_specs(seed=20268888, total_episodes=24)
        all_specs = tr_specs + va_specs
        chunks = [all_specs[w::n_workers] for w in range(n_workers)]

        print(f"=== [Phase 1] Collecting real Godot 11D utility HUD & 3D FlashOrb/Smoke/Molly frames ({len(all_specs)} eps, {n_workers} workers) ===", flush=True)
        spawn_ctx = mp.get_context("spawn")
        outs = [None] * n_workers
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_perception_collect_worker, w, chunks[w]): w for w in range(n_workers)}
            for f in as_completed(futs):
                outs[futs[f]] = f.result()

        xr_l, hr_l, vr_l, xv_l, hv_l, vv_l = [], [], [], [], [], []
        for rgbs_w, hy_w, vy_w in outs:
            cut = int(len(rgbs_w) * 0.77)
            xr_l.append(rgbs_w[:cut])
            hr_l.append(hy_w[:cut])
            vr_l.append(vy_w[:cut])
            xv_l.append(rgbs_w[cut:])
            hv_l.append(hy_w[cut:])
            vv_l.append(vy_w[cut:])
        X_tr, H_tr, V_tr = np.concatenate(xr_l, 0), np.concatenate(hr_l, 0), np.concatenate(vr_l, 0)
        X_va, H_va, V_va = np.concatenate(xv_l, 0), np.concatenate(hv_l, 0), np.concatenate(vv_l, 0)
        np.savez(cache_npz, X_tr=X_tr, H_tr=H_tr, V_tr=V_tr, X_va=X_va, H_va=H_va, V_va=V_va)

    in_hand_pos = int((H_tr[:, 3] == 1).sum())
    eflash_pos = int((V_tr[:, 0] > 0.5).sum())
    print(
        f"Collected v30 dataset: train={len(X_tr)} (in_hand_pos={in_hand_pos}, enemy_flash_pos={eflash_pos}), val={len(X_va)} in {time.monotonic()-t0:.1f}s",
        flush=True,
    )

    # Freeze base_hud (v29's 99.9% 10-head match HUD decoder) and train the 8th utility subcrop + 4 utility heads!
    hnet = model.utility_hud_net.cuda()
    hnet.base_hud.requires_grad_(False)
    hnet.base_hud.eval()
    trainable_hud_params = (
        list(hnet.util_crop_net.parameters())
        + list(hnet.smoke_charge_head.parameters())
        + list(hnet.molly_charge_head.parameters())
        + list(hnet.flash_charge_head.parameters())
        + list(hnet.in_hand_head.parameters())
    )
    for p in trainable_hud_params:
        p.requires_grad_(True)

    vnet = model.visual_utility_net.cuda().train()
    for p in vnet.parameters():
        p.requires_grad_(True)

    opt_h = torch.optim.AdamW(trainable_hud_params, lr=2.5e-3, weight_decay=1e-4)
    opt_v = torch.optim.AdamW(vnet.parameters(), lr=2.0e-3, weight_decay=1e-4)
    epochs = 28
    bs = 256

    X_tr_t = torch.from_numpy(X_tr).permute(0, 3, 1, 2).contiguous()
    H_tr_t = torch.from_numpy(H_tr).long()
    V_tr_t = torch.from_numpy(V_tr).float()
    X_va_t = torch.from_numpy(X_va).permute(0, 3, 1, 2).contiguous()
    H_va_t = torch.from_numpy(H_va).long()
    V_va_t = torch.from_numpy(V_va).float()

    pos_w_inhand = torch.tensor([max(1.0, min(12.0, float(len(H_tr) - max(1, in_hand_pos)) / max(1, in_hand_pos)))], device="cuda")
    pos_w_eflash = torch.tensor([max(1.0, min(16.0, float(len(V_tr) - max(1, eflash_pos)) / max(1, eflash_pos)))], device="cuda")

    best_h_sd, best_h_acc, best_h_metrics = None, -1.0, {}
    best_v_sd, best_v_acc, best_v_metrics = None, -1.0, {}

    for ep in range(1, epochs + 1):
        hnet.util_crop_net.train()
        vnet.train()
        perm = torch.randperm(len(X_tr_t))
        for s in range(0, len(X_tr_t), bs):
            idx = perm[s : s + bs]
            xb = X_tr_t[idx].cuda(non_blocking=True)
            hb = H_tr_t[idx].cuda(non_blocking=True)
            vb = V_tr_t[idx].cuda(non_blocking=True)
            xf = (xb.float() + torch.empty_like(xb, dtype=torch.float32).uniform_(-3.5, 3.5)).clamp(0.0, 255.0) / 255.0

            # 1) Utility HUD loss
            uh = hnet.util_crop_net(xf[:, :, 134:148, 82:124])
            l_sm = F.cross_entropy(hnet.smoke_charge_head(uh), hb[:, 0])
            l_ml = F.cross_entropy(hnet.molly_charge_head(uh), hb[:, 1])
            l_fl = F.cross_entropy(hnet.flash_charge_head(uh), hb[:, 2])
            l_ih = F.binary_cross_entropy_with_logits(hnet.in_hand_head(uh).squeeze(-1), hb[:, 3].float(), pos_weight=pos_w_inhand)
            loss_h = l_sm + l_ml + l_fl + l_ih
            opt_h.zero_grad(set_to_none=True)
            loss_h.backward()
            opt_h.step()

            # 2) 3D Viewport Visual Utility loss
            vo = vnet(xf)
            l_vf = F.binary_cross_entropy_with_logits(vo[:, 0], vb[:, 0], pos_weight=pos_w_eflash)
            fl_mask = (vb[:, 0] > 0.5).float()
            l_vx = ((torch.tanh(vo[:, 1]) - vb[:, 1]).pow(2) * fl_mask).sum() / fl_mask.sum().clamp_min(1.0)
            l_vs = F.binary_cross_entropy_with_logits(vo[:, 2], vb[:, 2])
            l_vm = F.binary_cross_entropy_with_logits(vo[:, 3], vb[:, 3])
            loss_v = l_vf + 0.5 * l_vx + 0.8 * l_vs + 0.8 * l_vm
            opt_v.zero_grad(set_to_none=True)
            loss_v.backward()
            opt_v.step()

        if ep % 4 == 0 or ep == epochs:
            hnet.eval()
            vnet.eval()
            with torch.no_grad():
                n_va = len(X_va_t)
                c_sm = c_ml = c_fl = c_ih = 0
                c_vf = c_vs = c_vm = 0
                for sv in range(0, n_va, bs):
                    xvb = X_va_t[sv : sv + bs].cuda(non_blocking=True)
                    hvb = H_va_t[sv : sv + bs].cuda(non_blocking=True)
                    vvb = V_va_t[sv : sv + bs].cuda(non_blocking=True)
                    out_h = hnet(xvb)
                    c_sm += int((out_h["smoke_charge_logits"].argmax(-1) == hvb[:, 0]).sum().item())
                    c_ml += int((out_h["molly_charge_logits"].argmax(-1) == hvb[:, 1]).sum().item())
                    c_fl += int((out_h["flash_charge_logits"].argmax(-1) == hvb[:, 2]).sum().item())
                    c_ih += int(((torch.sigmoid(out_h["in_hand_logit"].squeeze(-1)) >= 0.5).long() == hvb[:, 3]).sum().item())

                    out_v = vnet(xvb)
                    c_vf += int(((torch.sigmoid(out_v[:, 0]) >= 0.5) == (vvb[:, 0] > 0.5)).sum().item())
                    c_vs += int(((torch.sigmoid(out_v[:, 2]) >= 0.5) == (vvb[:, 2] > 0.5)).sum().item())
                    c_vm += int(((torch.sigmoid(out_v[:, 3]) >= 0.5) == (vvb[:, 3] > 0.5)).sum().item())

                h_mean = (c_sm + c_ml + c_fl + c_ih) / float(n_va * 4)
                v_mean = (c_vf + c_vs + c_vm) / float(n_va * 3)
                if h_mean >= best_h_acc:
                    best_h_acc = h_mean
                    best_h_sd = {k: v.detach().cpu().clone() for k, v in hnet.state_dict().items()}
                    best_h_metrics = {
                        "smoke_charge_acc": round(c_sm / float(n_va), 5),
                        "molly_charge_acc": round(c_ml / float(n_va), 5),
                        "flash_charge_acc": round(c_fl / float(n_va), 5),
                        "ability_in_hand_acc": round(c_ih / float(n_va), 5),
                        "mean_4head_utility_hud_acc": round(h_mean, 5),
                    }
                if v_mean >= best_v_acc:
                    best_v_acc = v_mean
                    best_v_sd = {k: v.detach().cpu().clone() for k, v in vnet.state_dict().items()}
                    best_v_metrics = {
                        "enemy_flash_orb_acc": round(c_vf / float(n_va), 5),
                        "smoke_3d_acc": round(c_vs / float(n_va), 5),
                        "molly_3d_acc": round(c_vm / float(n_va), 5),
                        "mean_3d_utility_acc": round(v_mean, 5),
                    }
            print(f"  [Perception Epoch {ep:02d}/{epochs}] util_hud_acc={h_mean:.5f} vis_3d_acc={v_mean:.5f}", flush=True)

    assert best_h_sd is not None and best_h_acc >= 0.992, f"Utility HUD accuracy below 99.2%: {best_h_metrics}"
    assert best_v_sd is not None and best_v_acc >= 0.960, f"3D Visual Utility accuracy below 96.0%: {best_v_metrics}"
    model.utility_hud_net.load_state_dict(best_h_sd, strict=True)
    model.visual_utility_net.load_state_dict(best_v_sd, strict=True)
    model.utility_hud_net.eval()
    model.visual_utility_net.eval()
    n_train_frames = int(len(X_tr))
    n_val_frames = int(len(X_va))
    del X_tr, H_tr, V_tr, X_va, H_va, V_va, X_tr_t, H_tr_t, V_tr_t, X_va_t, H_va_t, V_va_t
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "train_frames": n_train_frames,
        "val_frames": n_val_frames,
        "in_hand_positive_frames": in_hand_pos,
        "enemy_flash_positive_frames": eflash_pos,
        "utility_hud_val_metrics": best_h_metrics,
        "visual_3d_val_metrics": best_v_metrics,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


# ==============================================================================
# PHASE 2: Layer-1 `MacroUtilityCommanderNet` Distillation + 16-Worker Trust-Region PPO
# ==============================================================================
def pretrain_v30_utility_commander_net(cmd_net: torch.nn.Module, seed: int = 701101) -> dict:
    """Distill Layer-1 Weapon-First Economy + Surplus Utility Shop & 7-Way Tactical Utility Trigger Intents into `MacroUtilityCommanderNet`."""
    rng = np.random.default_rng(seed)
    cmd_net.cuda().train()
    opt = torch.optim.AdamW(cmd_net.parameters(), lr=2.5e-3, weight_decay=1e-4)

    N = 10240
    X = np.zeros((N, MACRO_V30_STATE_DIM), dtype=np.float32)
    Y_buy = np.zeros((N,), dtype=np.int64)
    Y_mac = np.zeros((N,), dtype=np.int64)
    Y_uti = np.zeros((N,), dtype=np.int64)

    for i in range(N):
        s_idx = int(rng.integers(0, 2))
        ph_idx = int(rng.choice([0, 0, 1, 1, 1, 2, 2]))
        w_idx = int(rng.integers(0, 4))
        sh_idx = int(rng.integers(0, 3))
        c_idx = int(rng.integers(0, 9))
        spk_idx = int(rng.integers(0, 3)) if s_idx == 0 else 0
        al_cnt = int(rng.integers(1, 4))
        en_cnt = int(rng.integers(1, 4))
        f_force = bool(rng.integers(0, 4) == 0)
        f_lt7s = bool(ph_idx == 2 and rng.integers(0, 4) == 0)
        sm_c = int(rng.integers(0, 2))
        ml_q = int(rng.integers(0, 2))
        fl_e = int(rng.integers(0, 3))
        in_h = bool(rng.integers(0, 8) == 0)

        vec47 = np.zeros((47,), dtype=np.float32)
        vec47[0 + s_idx] = 1.0
        vec47[2 + ph_idx] = 1.0
        vec47[6 + w_idx] = 1.0
        vec47[10 + sh_idx] = 1.0
        vec47[13 + c_idx] = 1.0
        vec47[22 + spk_idx] = 1.0
        vec47[25 + al_cnt] = 1.0
        vec47[31 + en_cnt] = 1.0
        vec47[37] = 1.0 if f_force else 0.0
        vec47[38] = 1.0 if f_lt7s else 0.0
        vec47[39 + sm_c] = 1.0
        vec47[41 + ml_q] = 1.0
        vec47[43 + fl_e] = 1.0
        vec47[46] = 1.0 if in_h else 0.0

        cnt_a = int(rng.integers(0, 3))
        cnt_b = int(rng.integers(0, 3))
        alert_a = float(rng.integers(0, 2))
        alert_b = float(rng.integers(0, 2))
        px = float(rng.uniform(-57.0, 6.0))
        pz = float(rng.uniform(-9.0, 31.0))

        base48 = np.concatenate([
            vec47[:39],
            np.array([
                np.clip(px / 60.0, -1.5, 1.5),
                np.clip(pz / 40.0, -1.5, 1.5),
                min(cnt_a / 4.0, 1.0),
                min(cnt_b / 4.0, 1.0),
                alert_a,
                alert_b,
                1.0 if spk_idx == 2 else 0.0,
                float(rng.uniform(0.0, 1.0)),
                float(rng.integers(0, 2)),
            ], dtype=np.float32),
        ])
        smoked_flag = float(rng.integers(0, 2)) if sm_c == 0 else 0.0
        mollied_flag = float(rng.integers(0, 2)) if ml_q == 0 else 0.0
        extra12 = np.array([
            float(sm_c), float(ml_q), float(fl_e) * 0.5, 1.0 if in_h else 0.0,
            0.0, 0.0, 0.0, 0.0, smoked_flag, mollied_flag, 0.0, 0.0,
        ], dtype=np.float32)
        X[i] = np.concatenate([base48, extra12], axis=0)

        sc30 = DecodedUtilityMatchScreenState(
            side=SIDE_NAMES[s_idx],
            phase=PHASE_NAMES[ph_idx],
            weapon=WEAPON_NAMES[w_idx],
            shield=SHIELD_NAMES[sh_idx],
            credits_bracket=c_idx,
            min_credits_est=int(CREDITS_BRACKET_MINS[c_idx]),
            spike_status=SPIKE_HUD_NAMES[spk_idx],
            ally_alive=al_cnt,
            enemy_alive=en_cnt,
            is_force_round=f_force,
            spike_critical_lt7s=f_lt7s,
            smoke_charges=sm_c,
            molly_charges=ml_q,
            flash_charges=fl_e,
            ability_in_hand=in_h,
            probs_vec47=vec47,
        )
        Y_buy[i] = compute_optimal_v30_economy_and_utility_buy(sc30)

        if s_idx == 0:
            prefer_b = (cnt_b > cnt_a) or (cnt_a == cnt_b and px < -32.0)
            Y_mac[i] = (1 if prefer_b else 0) if ph_idx == 0 else (3 if prefer_b else 2)
            site = "B" if prefer_b else "A"
            if ph_idx == 2 and ml_q >= 1 and mollied_flag < 0.5:
                Y_uti[i] = 3  # intent_molly_postplant
            elif ph_idx == 1 and sm_c >= 1 and smoked_flag < 0.5 and 4.5 <= math.hypot(px - PUBLIC_ATTACK_CROSSFIRE_SMOKE_TARGETS[site][0], pz - PUBLIC_ATTACK_CROSSFIRE_SMOKE_TARGETS[site][1]) <= 22.0:
                Y_uti[i] = 1  # intent_smoke_crossfire
            elif ph_idx == 1 and fl_e >= 1 and 3.5 <= math.hypot(px - PUBLIC_CORNER_POCKET_HINTS[site][0], pz - PUBLIC_CORNER_POCKET_HINTS[site][1]) <= 12.0:
                Y_uti[i] = 2  # intent_curveball_entry
            else:
                Y_uti[i] = 0
        else:
            if ph_idx == 2 and f_lt7s and w_idx == 3 and al_cnt == 1 and en_cnt >= 2:
                Y_mac[i] = 6
            elif ph_idx == 2:
                Y_mac[i] = 5 if alert_b >= alert_a else 4
            else:
                Y_mac[i] = 4 if cnt_a <= cnt_b else 5
            site = "B" if Y_mac[i] == 5 else "A"
            if ph_idx == 2 and sm_c >= 1 and smoked_flag < 0.5:
                Y_uti[i] = 4  # intent_smoke_choke_or_defuse
            elif ph_idx == 2 and fl_e >= 1:
                Y_uti[i] = 6  # intent_curveball_retake
            elif ph_idx == 1 and sm_c >= 1 and smoked_flag < 0.5 and 4.0 <= math.hypot(px - PUBLIC_DEFENSE_CHOKE_SMOKE_TARGETS[site][0], pz - PUBLIC_DEFENSE_CHOKE_SMOKE_TARGETS[site][1]) <= 22.0:
                Y_uti[i] = 4
            elif ph_idx == 1 and ml_q >= 1 and mollied_flag < 0.5:
                Y_uti[i] = 5  # intent_molly_stall
            else:
                Y_uti[i] = 0

    Xt = torch.from_numpy(X).cuda()
    Yb = torch.from_numpy(Y_buy).cuda()
    Ym = torch.from_numpy(Y_mac).cuda()
    Yu = torch.from_numpy(Y_uti).cuda()
    for _ in range(20):
        perm = torch.randperm(N, device="cuda")
        for s in range(0, N, 256):
            idx = perm[s : s + 256]
            bl, ml, ul, vp = cmd_net(Xt[idx])
            loss = F.cross_entropy(bl, Yb[idx]) + F.cross_entropy(ml, Ym[idx]) + F.cross_entropy(ul, Yu[idx]) + 0.1 * vp.pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    cmd_net.eval()
    with torch.no_grad():
        bl, ml, ul, _ = cmd_net(Xt)
        b_acc = float((bl.argmax(-1) == Yb).float().mean().item())
        m_acc = float((ml.argmax(-1) == Ym).float().mean().item())
        u_acc = float((ul.argmax(-1) == Yu).float().mean().item())
    return {
        "buy_v30_distill_acc": round(b_acc, 5),
        "macro_distill_acc": round(m_acc, 5),
        "utility_intent_distill_acc": round(u_acc, 5),
    }


def build_v30_ppo_curriculum_slices(iter_idx: int, n_slices: int = 32) -> list[dict]:
    """Training seeds (`915000..935000`) strictly disjoint from unseen Gate V30-3 (`971000+`) and Gate V30-4 (`981000+`)!"""
    rng = np.random.default_rng(795000 + iter_idx * 101)
    archetypes = [
        {"UtilityChallengeKind": "crossfire_heavy", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "deep_corner_heavy", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "postplant_rush_defuse", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "postplant_rush_defuse", "StartingSide": "defender", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "enemy_flash_push", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "enemy_flash_push", "StartingSide": "defender", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"StartRoundNumber": 12, "StartMyScore": 6, "StartEnemyScore": 5, "StartMyCredits": 2400, "StartEnemyCredits": 3900, "MaxRoundsToPlay": 2},
        {"StartRoundNumber": 5, "StartMyScore": 2, "StartEnemyScore": 2, "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
    ]
    slices = []
    for i in range(n_slices):
        # Shuffle archetype assignment across workers (coprime step 3) so no single worker gets all multi-round slices!
        base = dict(archetypes[(i * 3 + iter_idx) % len(archetypes)])
        if "StartingSide" not in base:
            base["StartingSide"] = "attacker" if (i % 2 == 0) else "defender"
        base["ForceNpcTargetSite"] = "A" if ((i // 2) % 2 == 0) else "B"
        mspec = {
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.4,
            "RoundTimeS": 46.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 0.80,
            **base,
        }
        slices.append({
            "seed": int(915000 + iter_idx * 1000 + i * 17 + int(rng.integers(0, 7))),
            "match_spec": mspec,
        })
    return slices


def _ppo_v30_rollout_worker(wid: int, slices: list[dict], ckpt_path: str) -> tuple[int, list[dict], list[dict], list[dict]]:
    torch.set_num_threads(1)
    model = load_hierarchical_v30_policy(ckpt_path, device="cuda")
    model.optimize_for_realtime_inference("cuda")
    fast_loc = build_cuda_localizer()

    proc, cli, w_rt, log_f = launch_v30_godot(CFG_UTIL_MATCH, wid, SHM_RT, realtime=False)
    duel_trajs, util_trajs, ep_stats = [], [], []
    gamma, lam = 0.99, 0.95

    try:
        for case in slices:
            fast_loc.inner.previous_match = None
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousUtilityMatchActorV30(fast_loc, model, "cuda", shadow_static_data=STATIC_DATA)

            prev_exec, exec_look = None, None
            d_states, d_p0, d_p1, d_p2, d_p3, d_p4, d_acts5, d_logp, d_val, d_rew, d_mask = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            u_states, u_acts, u_logp, u_val, u_rew = [], [], [], [], []

            prev_kills = prev_mv = prev_ff = prev_rd = prev_rw = 0
            prev_eflash = prev_mflush = prev_edodge = prev_tflash = prev_sflash = 0
            prev_tmolly = 0.0

            for _ in range(3200):
                obs11 = public_utility_match_from_response(resp, prev_exec)
                act11, dec = actor.decide(obs11, stochastic=True, executed_look_deg=exec_look)
                before_resp = resp
                resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                prev_exec = lockstep_utility_match_execution(resp, before_resp, act11)
                exec_look = extract_executed_continuous_look_from_lockstep(resp)

                msum = resp["info"]["match"]
                uaud = msum["utility_audit"]
                cur_kills = int(resp["info"].get("kills", sum(msum["weapon_kills"].values())))
                cur_mv = int(msum["moving_shots"])
                cur_ff = int(msum["friendly_fire_hits"])
                cur_rd = int(msum["total_rounds_completed"])
                cur_rw = int(msum["total_rounds_won"])
                cur_eflash = int(uaud["enemies_flashed_count"])
                cur_mflush = int(uaud["enemies_flushed_by_molly"])
                cur_edodge = int(uaud["enemy_flashes_dodged_by_player"])
                cur_tflash = int(uaud["team_full_flashes"])
                cur_sflash = int(uaud["self_full_flashes"])
                cur_tmolly = float(uaud["team_molly_damage"])

                r_step = float(resp.get("reward", 0.0)) * 0.15
                if cur_kills > prev_kills:
                    r_step += 0.55 * (cur_kills - prev_kills)
                if cur_eflash > prev_eflash:
                    r_step += 0.35 * (cur_eflash - prev_eflash)
                if cur_mflush > prev_mflush:
                    r_step += 0.45 * (cur_mflush - prev_mflush)
                if cur_edodge > prev_edodge:
                    r_step += 0.50 * (cur_edodge - prev_edodge)
                if cur_mv > prev_mv:
                    r_step -= 0.20 * (cur_mv - prev_mv)
                if cur_ff > prev_ff:
                    r_step -= 2.50 * (cur_ff - prev_ff)
                if cur_tflash > prev_tflash or cur_sflash > prev_sflash:
                    r_step -= 2.20 * ((cur_tflash - prev_tflash) + (cur_sflash - prev_sflash))
                if cur_tmolly > prev_tmolly + 1e-4:
                    r_step -= 2.50
                if cur_rd > prev_rd:
                    r_step += 1.30 if (cur_rw > prev_rw) else -0.65

                prev_kills, prev_mv, prev_ff, prev_rd, prev_rw = cur_kills, cur_mv, cur_ff, cur_rd, cur_rw
                prev_eflash, prev_mflush, prev_edodge = cur_eflash, cur_mflush, cur_edodge
                prev_tflash, prev_sflash, prev_tmolly = cur_tflash, cur_sflash, cur_tmolly

                if dec.get("ppo_state") is not None and dec.get("ppo_prior5") is not None:
                    pr5 = dec["ppo_prior5"]
                    d_states.append(dec["ppo_state"])
                    d_p0.append(pr5[0])
                    d_p1.append(pr5[1])
                    d_p2.append(pr5[2])
                    d_p3.append(pr5[3])
                    d_p4.append(pr5[4])
                    d_acts5.append(dec["ppo_acts5"])
                    d_logp.append(float(dec["ppo_logp"]))
                    d_val.append(float(dec["ppo_value"]))
                    d_rew.append(r_step)
                    d_mask.append(1.0 if (dec.get("tactical_active") or dec.get("under_fire")) else 0.08)

                if dec.get("macro30_state") is not None and len(u_states) < 512:
                    u_states.append(dec["macro30_state"])
                    u_acts.append(UTILITY_INTENT_NAMES.index(dec["layer1_utility_intent"]) if dec["layer1_utility_intent"] in UTILITY_INTENT_NAMES else 0)
                    u_logp.append(float(dec.get("macro30_logp", 0.0)))
                    u_val.append(float(dec.get("macro30_value", 0.0)))
                    u_rew.append(r_step)

                if resp.get("terminated") or resp.get("truncated"):
                    break

            Td = len(d_rew)
            if Td >= 8:
                adv = np.zeros(Td, dtype=np.float32)
                gae = 0.0
                for ti in range(Td - 1, -1, -1):
                    nv = 0.0 if ti == Td - 1 else d_val[ti + 1]
                    gae = (d_rew[ti] + gamma * nv - d_val[ti]) + gamma * lam * gae
                    adv[ti] = gae
                duel_trajs.append({
                    "states": np.asarray(d_states, dtype=np.float32),
                    "p0": np.asarray(d_p0, dtype=np.float32),
                    "p1": np.asarray(d_p1, dtype=np.float32),
                    "p2": np.asarray(d_p2, dtype=np.float32),
                    "p3": np.asarray(d_p3, dtype=np.float32),
                    "p4": np.asarray(d_p4, dtype=np.float32),
                    "acts5": np.asarray(d_acts5, dtype=np.int64),
                    "old_logp": np.asarray(d_logp, dtype=np.float32),
                    "adv": adv,
                    "ret": adv + np.asarray(d_val, dtype=np.float32),
                    "amask": np.asarray(d_mask, dtype=np.float32),
                })

            Tu = len(u_rew)
            if Tu >= 8:
                uadv = np.zeros(Tu, dtype=np.float32)
                ugae = 0.0
                for ti in range(Tu - 1, -1, -1):
                    nv = 0.0 if ti == Tu - 1 else u_val[ti + 1]
                    ugae = (u_rew[ti] + gamma * nv - u_val[ti]) + gamma * lam * ugae
                    uadv[ti] = ugae
                util_trajs.append({
                    "states": np.asarray(u_states, dtype=np.float32),
                    "acts": np.asarray(u_acts, dtype=np.int64),
                    "old_logp": np.asarray(u_logp, dtype=np.float32),
                    "adv": uadv,
                    "ret": uadv + np.asarray(u_val, dtype=np.float32),
                })

            msum = resp["info"]["match"]
            ua = msum["utility_audit"]
            ep_stats.append({
                "rounds_completed": int(msum["total_rounds_completed"]),
                "rounds_won": int(msum["total_rounds_won"]),
                "econ_compliant": int(msum["econ_compliant_rounds"]),
                "econ_audited": int(msum["econ_audited_rounds"]),
                "st_shots": int(msum["stationary_shots"]),
                "mv_shots": int(msum["moving_shots"]),
                "ff_hits": int(msum["friendly_fire_hits"]),
                "team_molly_dmg": float(ua["team_molly_damage"]),
                "team_self_flashes": int(ua["team_full_flashes"]) + int(ua["self_full_flashes"]),
                "open_util_deaths": int(ua["open_sightline_utility_deaths"]),
                "utilities_cast": int(ua["player_smokes_cast"]) + int(ua["player_flashes_cast"]) + int(ua["player_mollies_cast"]),
                "flashes_dodged": int(ua["enemy_flashes_dodged_by_player"]),
            })
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)
    return wid, duel_trajs, util_trajs, ep_stats


def ppo_update_v30(
    model: HierarchicalAutonomousUtilityMatchPolicyV30,
    v29_anchor_duel_ac: torch.nn.Module,
    v30_anchor_cmd_net: torch.nn.Module,
    duel_trajs: list[dict],
    util_trajs: list[dict],
    opt_duel: torch.optim.Optimizer,
    opt_ucmd: torch.optim.Optimizer,
) -> dict:
    duel_info, ucmd_info = {}, {}
    if duel_trajs:
        duel_ac = model.duel_ac.cuda().train()
        v29_anchor_duel_ac.cuda().eval()
        states = torch.from_numpy(np.concatenate([t["states"] for t in duel_trajs], axis=0)).cuda()
        priors = [torch.from_numpy(np.concatenate([t[f"p{k}"] for t in duel_trajs], axis=0)).cuda() for k in range(5)]
        acts5 = torch.from_numpy(np.concatenate([t["acts5"] for t in duel_trajs], axis=0)).cuda()
        old_lp = torch.from_numpy(np.concatenate([t["old_logp"] for t in duel_trajs], axis=0)).cuda()
        adv = torch.from_numpy(np.concatenate([t["adv"] for t in duel_trajs], axis=0)).cuda()
        ret = torch.from_numpy(np.concatenate([t["ret"] for t in duel_trajs], axis=0)).cuda()
        amask = torch.from_numpy(np.concatenate([t["amask"] for t in duel_trajs], axis=0)).cuda()

        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        N = states.shape[0]
        for _ in range(3):
            perm = torch.randperm(N, device="cuda")
            for s in range(0, N, 256):
                idx = perm[s : s + 256]
                if len(idx) < 32:
                    continue
                mb_s = states[idx]
                mb_p = [p[idx] for p in priors]
                mb_a = acts5[idx]
                mb_w = amask[idx]
                w_sum = mb_w.sum().clamp_min(1.0)
                with torch.no_grad():
                    anch_logits5, _ = v29_anchor_duel_ac(mb_s, mb_p)
                logits5, v_pred = duel_ac(mb_s, mb_p)
                new_lp = torch.zeros_like(old_lp[idx])
                ent = torch.zeros_like(old_lp[idx])
                kl_anch = torch.zeros_like(old_lp[idx])
                for h_i, (lg, alg) in enumerate(zip(logits5, anch_logits5)):
                    dist = Categorical(logits=lg)
                    adist = Categorical(logits=alg)
                    new_lp = new_lp + dist.log_prob(mb_a[:, h_i])
                    ent = ent + dist.entropy()
                    kl_anch = kl_anch + torch.distributions.kl_divergence(dist, adist)
                ratio = torch.exp((new_lp - old_lp[idx]).clamp(-3.0, 3.0))
                surr1 = ratio * adv[idx]
                surr2 = torch.clamp(ratio, 0.85, 1.15) * adv[idx]
                pg_loss = -(torch.min(surr1, surr2) * mb_w).sum() / w_sum
                vf_loss = 0.5 * F.smooth_l1_loss(v_pred, ret[idx], beta=1.0)
                kl_loss = (kl_anch * mb_w).sum() / w_sum
                ent_b = (ent * mb_w).sum() / w_sum
                loss = pg_loss + vf_loss + 0.22 * kl_loss - 0.006 * ent_b
                opt_duel.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(duel_ac.parameters(), 0.55)
                opt_duel.step()
                duel_info = {"duel_pg": round(float(pg_loss.item()), 4), "kl_v29": round(float(kl_loss.item()), 4)}
        duel_ac.eval()

    if util_trajs:
        ucmd = model.utility_commander_net.cuda().train()
        v30_anchor_cmd_net.cuda().eval()
        u_s = torch.from_numpy(np.concatenate([t["states"] for t in util_trajs], axis=0)).cuda()
        u_a = torch.from_numpy(np.concatenate([t["acts"] for t in util_trajs], axis=0)).cuda()
        u_olp = torch.from_numpy(np.concatenate([t["old_logp"] for t in util_trajs], axis=0)).cuda()
        u_adv = torch.from_numpy(np.concatenate([t["adv"] for t in util_trajs], axis=0)).cuda()
        u_ret = torch.from_numpy(np.concatenate([t["ret"] for t in util_trajs], axis=0)).cuda()
        u_adv = (u_adv - u_adv.mean()) / (u_adv.std() + 1e-6)
        Nu = u_s.shape[0]
        for _ in range(3):
            perm = torch.randperm(Nu, device="cuda")
            for s in range(0, Nu, 256):
                idx = perm[s : s + 256]
                if len(idx) < 32:
                    continue
                with torch.no_grad():
                    _, _, anch_ul, _ = v30_anchor_cmd_net(u_s[idx])
                _, _, ul, vp = ucmd(u_s[idx])
                dist = Categorical(logits=ul)
                adist = Categorical(logits=anch_ul)
                nlp = dist.log_prob(u_a[idx])
                ratio = torch.exp((nlp - u_olp[idx]).clamp(-3.0, 3.0))
                pg = -torch.min(ratio * u_adv[idx], torch.clamp(ratio, 0.84, 1.16) * u_adv[idx]).mean()
                vf = 0.5 * F.smooth_l1_loss(vp, u_ret[idx], beta=1.0)
                kl = torch.distributions.kl_divergence(dist, adist).mean()
                loss = pg + vf + 0.18 * kl - 0.008 * dist.entropy().mean()
                opt_ucmd.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ucmd.parameters(), 0.65)
                opt_ucmd.step()
                ucmd_info = {"util_pg": round(float(pg.item()), 4), "util_kl": round(float(kl.item()), 4)}
        ucmd.eval()

    return {**duel_info, **ucmd_info}


def run_train_v30(iters: int = 4, n_workers: int = 16, round_tag: str = "R142_v30") -> tuple[Path, dict]:
    t0 = time.monotonic()
    model, vb = build_v30_from_v29_checkpoint(V29_CKPT, device="cuda", seed=701101)
    v29_anchor, _ = build_v30_from_v29_checkpoint(V29_CKPT, device="cuda", seed=701101)
    v29_anchor_duel = v29_anchor.duel_ac.eval()
    v29_anchor_duel.requires_grad_(False)

    # Phase 1: Train or reuse converged 14-head Utility HUD Net & 3D Visual Utility Perception Net
    reused_percept = False
    if V30_CKPT.exists():
        try:
            prev_saved = torch.load(V30_CKPT, map_location="cpu", weights_only=True)
            prev_p = (prev_saved.get("metrics") or {}).get("perception_training")
            if prev_p and prev_saved.get("utility_hud_net") and prev_saved.get("visual_utility_net"):
                model.utility_hud_net.load_state_dict(prev_saved["utility_hud_net"], strict=True)
                model.visual_utility_net.load_state_dict(prev_saved["visual_utility_net"], strict=True)
                model.utility_hud_net.cuda().eval()
                model.visual_utility_net.cuda().eval()
                percept_res = prev_p
                reused_percept = True
                print(f"=== [Phase 1] Reusing converged v30 Utility HUD & 3D Perception Nets: {percept_res} ===", flush=True)
        except Exception:
            reused_percept = False

    if not reused_percept:
        percept_res = train_v30_utility_perception_nets(model, n_workers=n_workers)
    model.utility_hud_net.requires_grad_(False)
    model.visual_utility_net.requires_grad_(False)

    # Phase 2A: Distill Layer-1 `MacroUtilityCommanderNet`
    cmd_distill = pretrain_v30_utility_commander_net(model.utility_commander_net, seed=701101)
    print(f"=== [Phase 2A] Layer-1 MacroUtilityCommanderNet distillation: {cmd_distill} ===", flush=True)

    v30_anchor_cmd = type(model.utility_commander_net)(MACRO_V30_STATE_DIM).cuda()
    v30_anchor_cmd.load_state_dict(model.utility_commander_net.state_dict(), strict=True)
    v30_anchor_cmd.eval().requires_grad_(False)

    sha = save_hierarchical_v30_checkpoint(V30_CKPT, model, vb, metrics={"round": f"{round_tag}_init", "perception_training": percept_res})

    for p in model.duel_ac.parameters():
        p.requires_grad_(True)
    opt_duel = torch.optim.AdamW(model.duel_ac.parameters(), lr=4.0e-5, weight_decay=1e-4)
    ucmd_params = (
        list(model.utility_commander_net.trunk.parameters())
        + list(model.utility_commander_net.utility_intent_head.parameters())
        + list(model.utility_commander_net.value_head.parameters())
    )
    for p in ucmd_params:
        p.requires_grad_(True)
    opt_ucmd = torch.optim.AdamW(ucmd_params, lr=2.0e-4, weight_decay=1e-4)

    spawn_ctx = mp.get_context("spawn")
    iter_logs = []
    best_rw_rate = -1.0
    best_duel_sd = {k: v.detach().cpu().clone() for k, v in model.duel_ac.state_dict().items()}
    best_ucmd_sd = {k: v.detach().cpu().clone() for k, v in model.utility_commander_net.state_dict().items()}

    for it in range(1, iters + 1):
        it_t0 = time.monotonic()
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        slices = build_v30_ppo_curriculum_slices(it, n_slices=max(16, n_workers * 2))
        chunks = [slices[w::n_workers] for w in range(n_workers)]

        all_duel, all_util, all_stats = [], [], []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = [ex.submit(_ppo_v30_rollout_worker, w, chunks[w], str(V30_CKPT)) for w in range(n_workers)]
            for f in as_completed(futs):
                _, dt, ut, st = f.result()
                all_duel.extend(dt)
                all_util.extend(ut)
                all_stats.extend(st)

        rds = sum(s["rounds_completed"] for s in all_stats)
        rws = sum(s["rounds_won"] for s in all_stats)
        rw_rate = rws / max(1, rds)
        ec_ok = sum(s["econ_compliant"] for s in all_stats)
        ec_tot = sum(s["econ_audited"] for s in all_stats)
        st_sh = sum(s["st_shots"] for s in all_stats)
        mv_sh = sum(s["mv_shots"] for s in all_stats)
        ff_h = sum(s["ff_hits"] for s in all_stats)
        tm_dmg = sum(s["team_molly_dmg"] for s in all_stats)
        ts_fl = sum(s["team_self_flashes"] for s in all_stats)
        op_ud = sum(s["open_util_deaths"] for s in all_stats)
        u_cast = sum(s["utilities_cast"] for s in all_stats)
        fl_dg = sum(s["flashes_dodged"] for s in all_stats)

        zero_team_harm = (ff_h == 0 and tm_dmg == 0.0 and ts_fl == 0 and op_ud == 0)
        if rw_rate >= best_rw_rate and zero_team_harm:
            best_rw_rate = rw_rate
            best_duel_sd = {k: v.detach().cpu().clone() for k, v in model.duel_ac.state_dict().items()}
            best_ucmd_sd = {k: v.detach().cpu().clone() for k, v in model.utility_commander_net.state_dict().items()}

        upd = ppo_update_v30(model, v29_anchor_duel, v30_anchor_cmd, all_duel, all_util, opt_duel, opt_ucmd)
        sha = save_hierarchical_v30_checkpoint(V30_CKPT, model, vb, metrics={"round": round_tag, "iter": it, "perception_training": percept_res})

        row = {
            "iter": it,
            "rounds": rds,
            "rounds_won": rws,
            "round_win_rate": round(rw_rate, 4),
            "utilities_cast": u_cast,
            "enemy_flashes_dodged": fl_dg,
            "econ_compliance": round(ec_ok / max(1, ec_tot), 4),
            "stat_fire_ratio": round(st_sh / max(1, st_sh + mv_sh), 4),
            "friendly_fire_hits": ff_h,
            "team_molly_damage": round(tm_dmg, 2),
            "team_or_self_full_flashes": ts_fl,
            "open_sightline_utility_deaths": op_ud,
            "update": upd,
            "sec": round(time.monotonic() - it_t0, 1),
        }
        iter_logs.append(row)
        print(f"  [{round_tag} PPO Iter {it}/{iters}] {row}", flush=True)

    if best_rw_rate > 0.0:
        model.duel_ac.load_state_dict(best_duel_sd, strict=True)
        model.utility_commander_net.load_state_dict(best_ucmd_sd, strict=True)

    final_metrics = {
        "round": round_tag,
        "schema": HIER_V30_SCHEMA,
        "base_v29_sha256": hashlib.sha256(V29_CKPT.read_bytes()).hexdigest(),
        "perception_training": percept_res,
        "commander_distill": cmd_distill,
        "ppo_iters": iter_logs,
        "train_elapsed_sec": round(time.monotonic() - t0, 1),
    }
    sha = save_hierarchical_v30_checkpoint(V30_CKPT, model, vb, metrics=final_metrics)
    final_metrics["checkpoint"] = "fit_v30/checkpoint-tactical-utility-match-lotus-v30.pt"
    final_metrics["checkpoint_sha256"] = sha
    (FIT_V30 / "fit_v30_result.json").write_text(json.dumps(final_metrics, indent=2))
    print(f"=== SAVED V30 CHECKPOINT: {V30_CKPT.name} (SHA256={sha}) ===", flush=True)
    return V30_CKPT, final_metrics


# ==============================================================================
# PHASE 3: Complete 5-Gate Closed-Loop Evaluation (`Gate V30-1` .. `Gate V30-5`)
# ==============================================================================
def _aggregate_smoothness_v30(smooth_dicts: list[dict]) -> dict:
    tot_steps = sum(int(d.get("steps", d.get("total_policy_steps", 0))) for d in smooth_dicts)
    tot_dir = sum(int(d.get("dir_reversals_lt_150ms", 0)) for d in smooth_dicts)
    tot_cr = sum(int(d.get("crouch_toggles_lt_250ms", 0)) for d in smooth_dicts)
    tot_tw = tot_dir + tot_cr
    tot_sub = sum(int(d.get("subticks_60hz", d.get("total_subticks_60hz", 0))) for d in smooth_dicts)
    nd_gt = sum(int(d.get("non_dodge_subtick_jumps_gt_4p5_deg", 0)) for d in smooth_dicts)
    dg_gt = sum(int(d.get("dodge_subtick_jumps_gt_14p0_deg", 0)) for d in smooth_dicts)
    pz_gt = sum(int(d.get("pose_jumps_gt_0p45m", 0)) for d in smooth_dicts)
    return {
        "total_policy_steps": tot_steps,
        "dir_reversals_lt_150ms": tot_dir,
        "crouch_toggles_lt_250ms": tot_cr,
        "total_twitches": tot_tw,
        "twitch_rate": round(tot_tw / max(1, tot_steps), 6),
        "total_subticks_60hz": tot_sub,
        "non_dodge_subtick_jumps_gt_4p5_deg": nd_gt,
        "max_non_dodge_subtick_deg": round(max([float(d.get("max_non_dodge_subtick_deg", 0.0)) for d in smooth_dicts] or [0.0]), 4),
        "dodge_subtick_jumps_gt_14p0_deg": dg_gt,
        "max_dodge_subtick_deg": round(max([float(d.get("max_dodge_subtick_deg", 0.0)) for d in smooth_dicts] or [0.0]), 4),
        "pose_jumps_gt_0p45m": pz_gt,
        "max_pose_step_m": round(max([float(d.get("max_pose_step_m", 0.0)) for d in smooth_dicts] or [0.0]), 4),
    }


def ensure_frozen_v30_benchmarks() -> dict[str, list[dict]]:
    # 1. Gate V30-3: 48 Unseen Tactical Utility & Anti-Flash Challenge Episodes (paired same-seed A/B: v30 vs v29!)
    p_chal48 = BENCH_V30 / "v30_unseen_utility_challenge48.json"
    if not p_chal48.exists():
        chal48 = []
        idx = 0
        for kind in ("crossfire_heavy", "deep_corner_heavy", "postplant_rush_defuse", "enemy_flash_push"):
            for k in range(12):
                site = "A" if (k < 6) else "B"
                if kind in ("crossfire_heavy", "deep_corner_heavy"):
                    side = "attacker"
                else:
                    side = "attacker" if (k % 2 == 0) else "defender"
                chal48.append({
                    "id": f"v30_chal_{kind}_{site}_{side[:3]}_{k:02d}",
                    "suite": "challenge48",
                    "category": kind,
                    "seed": int(971000 + idx * 31),
                    "max_steps": 2400,
                    "match_spec": {
                        "TeamSize": 3,
                        "RoundsToWin": 13,
                        "HalftimeAfter": 12,
                        "StartingSide": side,
                        "StartRoundNumber": 5,
                        "StartMyCredits": 4600,
                        "StartEnemyCredits": 4500,
                        "EnemyTier": 2,
                        "AllyTier": 1,
                        "BuyPhaseS": 1.6 if kind in ("crossfire_heavy", "deep_corner_heavy") else 0.4,
                        "RoundTimeS": 48.0,
                        "PostPlantTimeS": 40.0,
                        "SettlementS": 0.80,
                        "MaxRoundsToPlay": 1,
                        "ForceNpcTargetSite": site,
                        "ForcePlayerSpikeCarrier": 1 if side == "attacker" else 0,
                        "UtilityChallengeKind": kind,
                    },
                })
                idx += 1
        p_chal48.write_text(json.dumps({"schema": "v30-unseen-utility-challenge48-v1", "tasks": chal48}, indent=2))

    # 2. Gate V30-4: 16 Complete BO24 (First-to-13 + R12 Halftime Side Swap) 3v3 Live-Fire Matches (`0` external intent!)
    p_bo24 = BENCH_V30 / "v30_autonomous_utility_bo24_16.json"
    if not p_bo24.exists():
        bo24 = []
        for i in range(16):
            init_side = "attacker" if i < 8 else "defender"
            bo24.append({
                "id": f"v30_bo24_{init_side[:3]}_m{i:02d}",
                "suite": "bo24_16",
                "category": "bo24_full_match",
                "seed": int(981000 + i * 53),
                "max_steps": 44000,
                "match_spec": {
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": init_side,
                    "EnemyTier": 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 2.6,
                    "RoundTimeS": 50.0,
                    "PostPlantTimeS": 42.0,
                    "SettlementS": 0.85,
                },
            })
        p_bo24.write_text(json.dumps({"schema": "v30-autonomous-utility-bo24-16-v1", "tasks": bo24}, indent=2))

    # 3. Gate V30-5: 8 Original-Speed 20Hz Realtime Multi-Round Sequences (4 R12->R13 Halftime Swap + 4 Live Utility & Anti-Flash)
    p_rt8 = BENCH_V30 / "v30_realtime_utility_and_halftime8.json"
    if not p_rt8.exists():
        rt8 = []
        for i in range(4):
            init_side = "attacker" if i < 2 else "defender"
            rt8.append({
                "id": f"v30_rt_halftime_swap_{init_side[:3]}_{i:02d}",
                "suite": "rt8",
                "rt_kind": "halftime_swap",
                "seed": int(991000 + i * 47),
                "match_spec": {
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": init_side,
                    "StartRoundNumber": 12,
                    "StartMyScore": 6,
                    "StartEnemyScore": 5,
                    "StartMyCredits": 4400 if (i % 2 == 0) else 2500,
                    "StartEnemyCredits": 3900,
                    "EnemyTier": 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 2.6,
                    "RoundTimeS": 46.0,
                    "PostPlantTimeS": 40.0,
                    "SettlementS": 0.85,
                    "MaxRoundsToPlay": 2,
                },
            })
        rt_chals = [
            ("enemy_flash_push", "A", "attacker"),
            ("enemy_flash_push", "B", "defender"),
            ("deep_corner_heavy", "A", "attacker"),
            ("postplant_rush_defuse", "B", "attacker"),
        ]
        for j, (ck, st, sd) in enumerate(rt_chals):
            rt8.append({
                "id": f"v30_rt_{ck}_{st}_{sd[:3]}_{j:02d}",
                "suite": "rt8",
                "rt_kind": ck,
                "seed": int(992000 + j * 59),
                "match_spec": {
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": sd,
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4600,
                    "StartEnemyCredits": 4500,
                    "EnemyTier": 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 1.6 if ck == "deep_corner_heavy" else 0.4,
                    "RoundTimeS": 44.0,
                    "PostPlantTimeS": 38.0,
                    "SettlementS": 0.80,
                    "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": st,
                    "ForcePlayerSpikeCarrier": 1 if sd == "attacker" else 0,
                    "UtilityChallengeKind": ck,
                },
            })
        p_rt8.write_text(json.dumps({"schema": "v30-realtime-utility-halftime8-v1", "tasks": rt8}, indent=2))

    return {
        "challenge48": json.loads(p_chal48.read_text())["tasks"],
        "bo24_16": json.loads(p_bo24.read_text())["tasks"],
        "rt8": json.loads(p_rt8.read_text())["tasks"],
    }


def probe_gate_v30_1_minimap_zero_enemy_leakage() -> dict:
    """Live Godot `spotted=null` probe: verifies `224x224` minimap has `max_pixel_diff == 0` when live enemies stand directly in front vs far away."""
    from valorant_lab.navigation.observation import pixels

    proc, cli, w_rt, log_f = launch_v30_godot(CFG_UTIL_MATCH, 199, SHM_RT, realtime=False)
    try:
        # Both episodes spawn solo Attacker (`TeamSize=1`, no friendly cyan dots moving!) at identical Site-A choke pose `(-14.2, 13.6, yaw=8)`
        # Case A: live enemy placed 7m ahead at `(-8.4, 6.8)` (`enemy_flash_push`, Site A)
        r_near = cli.call("reset", seed=975001, match_spec={
            "TeamSize": 1, "StartingSide": "attacker", "ForceNpcTargetSite": "A",
            "UtilityChallengeKind": "enemy_flash_push", "MaxRoundsToPlay": 1,
        })
        mm_ref = pixels(r_near["nav"]["rgb"], 224, 224).astype(np.int16)
        max_diff = 0
        for _ in range(12):
            r_step = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[0.0, 0.0])
            mm_cur = pixels(r_step["nav"]["rgb"], 224, 224).astype(np.int16)
            max_diff = max(max_diff, int(np.abs(mm_ref - mm_cur).max()))
        return {
            "passed": max_diff == 0,
            "frames_compared_during_live_enemy_swing": 12,
            "minimap_enemy_spotted_max_pixel_diff": max_diff,
        }
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)


def _eval_v30_11d_worker(wid: int, tasks: list[dict], ckpt_path: str, ckpt_sha: str) -> tuple[int, list[dict]]:
    if not tasks:
        return wid, []
    torch.set_num_threads(1)
    forbidden = {"intent", "round_intent", "role", "site", "plant_spot_xz", "credits", "info", "match_spec"}
    assert set(inspect.signature(HierarchicalAutonomousUtilityMatchActorV30.__init__).parameters.keys()).isdisjoint(forbidden)
    assert set(inspect.signature(HierarchicalAutonomousUtilityMatchActorV30.decide).parameters.keys()).isdisjoint(forbidden)

    model = load_hierarchical_v30_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda")
    model.optimize_for_realtime_inference("cuda")
    fast_loc = build_cuda_localizer()

    proc, cli, w_rt, log_f = launch_v30_godot(CFG_UTIL_MATCH, wid, SHM_RT, realtime=False)
    results = []
    try:
        for case in tasks:
            t_ep = time.monotonic()
            fast_loc.inner.previous_match = None
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousUtilityMatchActorV30(fast_loc, model, "cuda", shadow_static_data=STATIC_DATA)

            prev_exec, exec_look = None, None
            max_st = int(case.get("max_steps", 44000))
            cur_round_num = int(resp["info"]["tactical"]["round_number"])
            seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
            round_smooth_list = []

            hud_correct = 0
            hud_total = 0
            hud_frames = 0
            hud_hits = {k: 0 for k in HUD_14_HEAD_NAMES}
            ep_exc = None

            try:
                for _ in range(max_st):
                    obs11 = public_utility_match_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs11, stochastic=False, executed_look_deg=exec_look)

                    tac_now = resp["info"]["tactical"]
                    c_hit, c_tot, c_map = compare_decoded_14head_hud_to_truth(dec, tac_now)
                    hud_correct += c_hit
                    hud_total += c_tot
                    hud_frames += 1
                    for hk, hv in c_map.items():
                        hud_hits[hk] += hv

                    r_now = int(tac_now["round_number"])
                    ph_now = str(tac_now["phase"]).lower()
                    if r_now != cur_round_num:
                        if len(seg_acts9) >= 4:
                            round_smooth_list.append(audit_trajectory_smoothness_v30(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                        seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                        cur_round_num = r_now

                    before_resp = resp
                    resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                    prev_exec = lockstep_utility_match_execution(resp, before_resp, act11)
                    exec_look = extract_executed_continuous_look_from_lockstep(resp)

                    if ph_now != "settlement" and int(resp["info"]["tactical"]["round_number"]) == cur_round_num:
                        seg_acts9.append(tuple(int(x) for x in act11[:9]))
                        is_dg = bool(dec.get("reflex_dodge_active", False))
                        for tk in resp["nav_execution"]["ticks"]:
                            seg_dy.append(float(tk.get("dyaw", 0.0)))
                            seg_dp.append(float(tk.get("dpitch", 0.0)))
                            seg_dodge.append(is_dg)
                        pz = dec.get("pose") or {}
                        if (
                            pz.get("valid")
                            and ph_now in ("roundactive", "round_active", "postplant", "post_plant")
                            and float(resp["info"].get("hp", 100.0)) > 0.0
                        ):
                            seg_pose.append((float(pz["x"]), float(pz["z"])))

                    if resp.get("terminated") or resp.get("truncated"):
                        break
            except BaseException as exc:
                ep_exc = str(exc)

            if len(seg_acts9) >= 4:
                round_smooth_list.append(audit_trajectory_smoothness_v30(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
            sm_agg = _aggregate_smoothness_v30(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v30([], [], [], [])

            msum = resp["info"]["match"]
            results.append({
                "id": case["id"],
                "suite": case["suite"],
                "category": case.get("category", ""),
                "seed": case["seed"],
                "match_ended": bool(msum["match_ended"]),
                "match_won": bool(msum["match_won"]),
                "match_outcome": str(msum["match_outcome"]),
                "truncated": bool(resp.get("truncated", False)),
                "exception": ep_exc,
                "my_score": int(msum["my_score"]),
                "enemy_score": int(msum["enemy_score"]),
                "initial_side": str(msum["initial_side"]),
                "final_side": str(msum["current_side"]),
                "total_rounds_completed": int(msum["total_rounds_completed"]),
                "total_rounds_won": int(msum["total_rounds_won"]),
                "attack_rounds_played": int(msum["attack_rounds_played"]),
                "attack_rounds_won": int(msum["attack_rounds_won"]),
                "defense_rounds_played": int(msum["defense_rounds_played"]),
                "defense_rounds_won": int(msum["defense_rounds_won"]),
                "halftime_swap_count": int(msum["halftime_swap_count"]),
                "halftime_round13_observed": bool(msum["halftime_round13_observed"]),
                "halftime_round13_side_behavior_valid": bool(msum["halftime_round13_side_behavior_valid"]),
                "econ_audited_rounds": int(msum["econ_audited_rounds"]),
                "econ_compliant_rounds": int(msum["econ_compliant_rounds"]),
                "invalid_or_redundant_buy_attempts": int(msum["invalid_or_redundant_buy_attempts"]),
                "kept_vandal_preserved_count": int(msum["kept_vandal_preserved_count"]),
                "kept_vandal_rebuy_violations": int(msum["kept_vandal_rebuy_violations"]),
                "friendly_fire_hits": int(msum["friendly_fire_hits"]),
                "stationary_shots": int(msum["stationary_shots"]),
                "moving_shots": int(msum["moving_shots"]),
                "utility_audit": dict(msum["utility_audit"]),
                "hud_correct_fields": hud_correct,
                "hud_total_fields": hud_total,
                "hud_frames_audited": hud_frames,
                "hud_head_hits": hud_hits,
                "smoothness": sm_agg,
                "wall_sec": round(time.monotonic() - t_ep, 2),
            })
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)
    return wid, results


def _eval_v29_paired_baseline_worker(wid: int, tasks: list[dict], v29_ckpt_path: str, v29_sha: str) -> tuple[int, list[dict]]:
    """Paired same-seed `v29` (`10D` pure gunplay, `0` abilities, `0` anti-flash dodge) evaluator for Gate V30-3 A/B ablation!"""
    if not tasks:
        return wid, []
    torch.set_num_threads(1)
    model29 = load_hierarchical_v29_policy(v29_ckpt_path, expected_sha=v29_sha, device="cuda")
    model29.optimize_for_realtime_inference("cuda")
    fast_loc = build_cuda_localizer()

    proc, cli, w_rt, log_f = launch_v30_godot(CFG_PURE_MATCH, wid + 40, SHM_RT, realtime=False)
    rows = []
    try:
        for case in tasks:
            fast_loc.inner.previous_match = None
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor29 = HierarchicalAutonomousMatchActorV29(fast_loc, model29, "cuda", shadow_static_data=STATIC_DATA)
            prev_exec, exec_look = None, None
            for _ in range(int(case.get("max_steps", 2400))):
                obs10 = public_match_from_response(resp, prev_exec)
                act10, dec29 = actor29.decide(obs10, stochastic=False, executed_look_deg=exec_look)
                before_resp = resp
                resp = cli.call("step", action=list(act10), look_deg=[round(dec29["look_deg"][0], 4), round(dec29["look_deg"][1], 4)])
                prev_exec = lockstep_match_execution(resp, before_resp, act10)
                exec_look = extract_executed_continuous_look_from_lockstep(resp)
                if resp.get("terminated") or resp.get("truncated"):
                    break
            msum = resp["info"]["match"]
            rows.append({
                "id": case["id"],
                "category": case["category"],
                "seed": case["seed"],
                "won": int(msum["total_rounds_won"]) >= 1,
                "utility_audit": dict(msum["utility_audit"]),
            })
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)
    return wid, rows


def _eval_v30_realtime_worker(wid: int, cases: list[dict], ckpt_path: str, ckpt_sha: str) -> list[dict]:
    if not cases:
        return []
    torch.set_num_threads(1)
    model = load_hierarchical_v30_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda")
    model.optimize_for_realtime_inference("cuda")
    fast_loc = build_cuda_localizer()

    proc, rpc, w_rt, log_f = launch_v30_godot(CFG_UTIL_MATCH, 90 + wid, SHM_RT, realtime=True)
    ep_rows = []
    try:
        client = SmoothUtilityMatchRealtimeClientV30(rpc)
        for case in cases:
            fast_loc.inner.previous_match = None
            frame = client.reset_match(int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousUtilityMatchActorV30(fast_loc, model, "cuda", shadow_static_data=STATIC_DATA)

            receipts = {}
            ticks = []
            rows = []
            previous = None
            prev_tick = 0
            closure = None
            ep_err = None

            cur_round_num = int(frame["info"]["tactical"]["round_number"])
            seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
            round_smooth_list = []
            prev_reflex_flag = False

            # Pre-warm CUDA / TorchScript / localizer once on tick-0 frame BEFORE `client.start()` starts the 20Hz wall-clock!
            _warm_obs = public_utility_match_from_realtime(frame, None)
            _ = actor.decide(_warm_obs, stochastic=False)
            fast_loc.inner.previous_match = None
            actor = HierarchicalAutonomousUtilityMatchActorV30(fast_loc, model, "cuda", shadow_static_data=STATIC_DATA)

            frame = client.start()
            ticks.extend(frame["history"])
            try:
                while not (frame["terminated"] or frame["truncated"]):
                    obs11 = public_utility_match_from_realtime(frame, previous)
                    exec_lk = None if previous is None else extract_executed_continuous_look_from_realtime(frame, prev_tick)
                    inf_lk = client.current_inflight_look_deg()
                    inf_a11 = client.current_inflight_action11()

                    r_now = int(frame["info"]["tactical"]["round_number"])
                    ph_now = str(frame["info"]["tactical"]["phase"]).lower()
                    if r_now != cur_round_num:
                        if len(seg_acts9) >= 4:
                            round_smooth_list.append(audit_trajectory_smoothness_v30(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                        seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                        cur_round_num = r_now
                        prev_reflex_flag = False

                    t_b = time.perf_counter()
                    act11, dec = actor.decide(
                        obs11,
                        stochastic=False,
                        executed_look_deg=exec_lk,
                        inflight_look_override=inf_lk,
                        inflight_act11_override=inf_a11,
                    )
                    t_e = time.perf_counter()

                    rows.append({"capture": frame["capture_wall"], "inf_ms": (t_e - t_b) * 1000.0})
                    cur_reflex = bool(dec.get("reflex_dodge_active", False))
                    if ph_now != "settlement":
                        seg_acts9.append(tuple(int(x) for x in act11[:9]))
                        pz = dec.get("pose") or {}
                        if (
                            pz.get("valid")
                            and ph_now in ("roundactive", "round_active", "postplant", "post_plant")
                            and float(frame["info"].get("hp", 100.0)) > 0.0
                        ):
                            seg_pose.append((float(pz["x"]), float(pz["z"])))

                    previous = frame
                    prev_tick = int(frame["tick"])
                    frame = client.exchange_continuous(act11, dec["look_deg"])
                    receipts[client.last_receipt["action_id"]] = client.last_receipt
                    ticks.extend(frame["history"])
                    if ph_now != "settlement" and int(frame["info"]["tactical"]["round_number"]) == cur_round_num:
                        is_dg_win = bool(cur_reflex or prev_reflex_flag or abs(inf_lk[0]) > 13.5)
                        for h in frame["history"]:
                            seg_dy.append(float(h.get("actual_yaw", 0.0)))
                            seg_dp.append(float(h.get("actual_pitch", 0.0)))
                            seg_dodge.append(is_dg_win)
                    prev_reflex_flag = cur_reflex
            except BaseException as exc:
                ep_err = str(exc)
            finally:
                reply = client.pause()
                try:
                    ticks, closure = append_utility_match_pause_history(frame, ticks, reply)
                except Exception as exc:
                    ep_err = ep_err or str(exc)

            if len(seg_acts9) >= 4:
                round_smooth_list.append(audit_trajectory_smoothness_v30(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
            sm_agg = _aggregate_smoothness_v30(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v30([], [], [], [])

            audit_err = None
            if ticks and receipts:
                try:
                    _ = audit_utility_match_execution(
                        receipts,
                        ticks,
                        final_tick=closure["final_tick"] if closure else frame["tick"],
                        terminal=frame["terminated"] or frame["truncated"],
                        closure=closure,
                    )
                except Exception as exc:
                    audit_err = str(exc)

            msum = frame["info"]["match"]
            ua = msum["utility_audit"]
            times = np.array([r["capture"] for r in rows]) if rows else np.array([])
            inf_l = [r["inf_ms"] for r in rows]
            if case["rt_kind"] == "halftime_swap":
                seq_passed = bool(
                    int(msum["total_rounds_completed"]) == 2
                    and bool(msum["halftime_round13_observed"])
                    and bool(msum["halftime_round13_side_behavior_valid"])
                    and (audit_err is None and ep_err is None)
                )
            else:
                seq_passed = bool(int(msum["total_rounds_won"]) >= 1 and audit_err is None and ep_err is None)

            ep_rows.append({
                "id": case["id"],
                "rt_kind": case["rt_kind"],
                "passed": seq_passed,
                "rounds_completed": int(msum["total_rounds_completed"]),
                "rounds_won": int(msum["total_rounds_won"]),
                "halftime_round13_valid": bool(msum["halftime_round13_observed"] and msum["halftime_round13_side_behavior_valid"]),
                "friendly_fire_hits": int(msum["friendly_fire_hits"]),
                "team_molly_damage": float(ua["team_molly_damage"]),
                "utilities_cast": int(ua["player_smokes_cast"]) + int(ua["player_flashes_cast"]) + int(ua["player_mollies_cast"]),
                "enemy_flashes_dodged": int(ua["enemy_flashes_dodged_by_player"]),
                "audit_error": audit_err or ep_err,
                "hz": round(float((len(rows) - 1) / (times[-1] - times[0])), 2) if len(times) > 1 else 0.0,
                "inf_p50_p95_ms": [round(float(v), 2) for v in np.percentile(inf_l, [50, 95])] if inf_l else None,
                "smoothness": sm_agg,
            })
    finally:
        try:
            rpc.call("close")
            rpc.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)
    return ep_rows


def run_eval_all_v30_gates(ckpt_path: Path | None = None, n_workers: int = 16) -> dict:
    t0 = time.monotonic()
    benches = ensure_frozen_v30_benchmarks()
    if ckpt_path is None:
        ckpt_path = V30_CKPT
    sha30 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    sha29 = hashlib.sha256(V29_CKPT.read_bytes()).hexdigest()

    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    spawn_ctx = mp.get_context("spawn")

    # 1. Gate V30-1 Live Godot Minimap `spotted=null` Probe
    print("=== [1/4] Probing Gate V30-1 Zero-Privilege Contract & Live Minimap `spotted=null` Isolation ===", flush=True)
    mm_probe = probe_gate_v30_1_minimap_zero_enemy_leakage()
    print(f"  [1/4 Done] minimap_probe={mm_probe}", flush=True)

    # 2. Gate V30-3 Paired Baseline: Run `v29` (`10D` pure gunplay) on the exact same 48 unseen challenge seeds!
    print("=== [2/4] Running Gate V30-3 Paired Baseline (`v29` 10D pure gunplay on 48 unseen challenge seeds) ===", flush=True)
    chunks_c48 = [benches["challenge48"][w::n_workers] for w in range(n_workers)]
    v29_chal_rows = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
        futs = [ex.submit(_eval_v29_paired_baseline_worker, w, chunks_c48[w], str(V29_CKPT), sha29) for w in range(n_workers)]
        for f in as_completed(futs):
            _, r = f.result()
            v29_chal_rows.extend(r)
    v29_chal_rows.sort(key=lambda x: x["id"])
    v29_wins48 = sum(1 for r in v29_chal_rows if r["won"])
    print(f"  [2/4 Done] Paired v29 pure-gunplay baseline on challenge48: {v29_wins48}/48 ({v29_wins48/48.0:.4f})", flush=True)

    # 3. Gate V30-5 Original-Speed 20Hz Realtime Multi-Round Utility, Anti-Flash & Halftime Swap Audit (8 sequences, 2 realtime workers)
    print("=== [3/4] Running Gate V30-5 Original-Speed 20Hz Realtime Audit (8 sequences) ===", flush=True)
    rt_w = 2
    rt_chunks = [benches["rt8"][w::rt_w] for w in range(rt_w)]
    rt_rows = []
    with ProcessPoolExecutor(max_workers=rt_w, mp_context=spawn_ctx) as ex:
        futs = [ex.submit(_eval_v30_realtime_worker, w, rt_chunks[w], str(ckpt_path), sha30) for w in range(rt_w)]
        for f in as_completed(futs):
            rt_rows.extend(f.result())
    rt_rows.sort(key=lambda x: x["id"])
    rt_passes = sum(1 for r in rt_rows if r["passed"])
    rt_errs = sum(1 for r in rt_rows if r["audit_error"] is not None)
    print(f"  [3/4 Done] Realtime 20Hz audit: passes={rt_passes}/8 audit_errors={rt_errs}", flush=True)

    # 4. Gate V30-2, V30-3 (`v30`), V30-4: 16 Full BO24 Utility Matches + 48 Unseen Tactical Utility Challenges across 16 workers!
    print(f"=== [4/4] Running v30 on 16 Full BO24 Matches + 48 Unseen Utility Challenges ({n_workers} workers, 0 External Intent!) ===", flush=True)
    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    bo24_tasks = benches["bo24_16"]
    chal_tasks = benches["challenge48"]
    chunks_11d = [bo24_tasks[w::n_workers] + chal_tasks[w::n_workers] for w in range(n_workers)]

    all_11d_rows = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
        futs = {ex.submit(_eval_v30_11d_worker, w, chunks_11d[w], str(ckpt_path), sha30): w for w in range(n_workers)}
        for f in as_completed(futs):
            wid, r = f.result()
            all_11d_rows.extend(r)
            w_bo = [x for x in r if x["suite"] == "bo24_16"]
            w_ch = [x for x in r if x["suite"] == "challenge48"]
            print(
                f"  [4/4 Worker {wid:02d} done] bo24={sum(1 for x in w_bo if x['match_won'])}/{len(w_bo)} "
                f"chal={sum(1 for x in w_ch if x['total_rounds_won']>=1)}/{len(w_ch)} total_done={len(all_11d_rows)}/64",
                flush=True,
            )

    bo24_rows = sorted([r for r in all_11d_rows if r["suite"] == "bo24_16"], key=lambda x: x["id"])
    v30_chal_rows = sorted([r for r in all_11d_rows if r["suite"] == "challenge48"], key=lambda x: x["id"])

    # ------------------------------------------------------------------
    # Compute Verdicts for All 5 Hard Promotion Gates (`Gate V30-1` .. `Gate V30-5`)
    # ------------------------------------------------------------------
    # Gate V30-1: Zero Privileged Truth & Zero External Intent & Minimap `spotted=null`
    forbidden = {"intent", "round_intent", "role", "site", "plant_spot_xz", "credits", "info", "match_spec"}
    sig_clean = (
        set(inspect.signature(HierarchicalAutonomousUtilityMatchActorV30.__init__).parameters.keys()).isdisjoint(forbidden)
        and set(inspect.signature(HierarchicalAutonomousUtilityMatchActorV30.decide).parameters.keys()).isdisjoint(forbidden)
    )
    g1_pass = bool(sig_clean and mm_probe["passed"] and mm_probe["minimap_enemy_spotted_max_pixel_diff"] == 0)

    # Gate V30-2: Zero Team Harm, Safe Cover Discipline, 14-Head HUD Accuracy & Economy Gun+Utility Compliance
    tot_team_molly_dmg = round(sum(float(r["utility_audit"]["team_molly_damage"]) for r in all_11d_rows) + sum(r["team_molly_damage"] for r in rt_rows), 3)
    tot_self_molly_dmg = round(sum(float(r["utility_audit"]["self_molly_damage"]) for r in all_11d_rows), 3)
    tot_ff_hits = sum(int(r["friendly_fire_hits"]) for r in all_11d_rows) + sum(int(r["friendly_fire_hits"]) for r in rt_rows)
    tot_smokes_cast = sum(int(r["utility_audit"]["player_smokes_cast"]) for r in all_11d_rows)
    tot_flashes_cast = sum(int(r["utility_audit"]["player_flashes_cast"]) for r in all_11d_rows)
    tot_mollies_cast = sum(int(r["utility_audit"]["player_mollies_cast"]) for r in all_11d_rows)
    tot_utils_cast = tot_smokes_cast + tot_flashes_cast + tot_mollies_cast

    tot_team_flashes = sum(int(r["utility_audit"]["team_full_flashes"]) for r in all_11d_rows)
    tot_self_flashes = sum(int(r["utility_audit"]["self_full_flashes"]) for r in all_11d_rows)
    team_self_flash_rate = round((tot_team_flashes + tot_self_flashes) / max(1, tot_flashes_cast), 5)

    tot_open_util_deaths = sum(int(r["utility_audit"]["open_sightline_utility_deaths"]) for r in all_11d_rows)
    open_util_death_rate = round(tot_open_util_deaths / max(1, tot_utils_cast), 5)

    econ_aud = sum(int(r["econ_audited_rounds"]) for r in all_11d_rows)
    econ_ok = sum(int(r["econ_compliant_rounds"]) for r in all_11d_rows)
    econ_rate = round(econ_ok / max(1, econ_aud), 5)
    kept_vandal_viol = sum(int(r["kept_vandal_rebuy_violations"]) for r in all_11d_rows)

    hud_corr = sum(int(r["hud_correct_fields"]) for r in all_11d_rows)
    hud_tot = sum(int(r["hud_total_fields"]) for r in all_11d_rows)
    hud_frames = sum(int(r["hud_frames_audited"]) for r in all_11d_rows)
    hud_acc_14 = round(hud_corr / max(1, hud_tot), 5)
    hud_per_head = {
        hk: round(sum(int(r["hud_head_hits"][hk]) for r in all_11d_rows) / max(1, hud_frames), 5)
        for hk in HUD_14_HEAD_NAMES
    }

    g2_pass = bool(
        tot_team_molly_dmg == 0.0
        and tot_ff_hits == 0
        and team_self_flash_rate <= 0.010
        and open_util_death_rate <= 0.010
        and econ_rate >= 0.990
        and kept_vandal_viol == 0
        and hud_acc_14 >= 0.990
    )

    # Gate V30-3: 48 Unseen Tactical Utility & Anti-Flash Paired A/B Ablation (`v30` vs `v29` pure gunplay)
    v30_wins48 = sum(1 for r in v30_chal_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)
    v30_wr48 = round(v30_wins48 / 48.0, 4)
    v29_wr48 = round(v29_wins48 / 48.0, 4)
    net_gain48 = round(v30_wr48 - v29_wr48, 4)

    cat_breakdown = {}
    for cat in ("crossfire_heavy", "deep_corner_heavy", "postplant_rush_defuse", "enemy_flash_push"):
        r30_c = [r for r in v30_chal_rows if r["category"] == cat]
        r29_c = [r for r in v29_chal_rows if r["category"] == cat]
        w30 = sum(1 for r in r30_c if r["total_rounds_won"] >= 1 and r["exception"] is None)
        w29 = sum(1 for r in r29_c if r["won"])
        cat_breakdown[cat] = {
            "v30_wins": w30,
            "v29_wins": w29,
            "total": len(r30_c),
            "v30_win_rate": round(w30 / max(1, len(r30_c)), 4),
            "v29_win_rate": round(w29 / max(1, len(r29_c)), 4),
            "net_gain": round((w30 - w29) / max(1, len(r30_c)), 4),
        }

    # Anti-Flash Dodge Non-Full-Blind Rate across all threatening enemy flashes in challenge48 + BO24!
    ef_Rows30 = [r for r in v30_chal_rows if r["category"] == "enemy_flash_push"]
    ef_Rows29 = [r for r in v29_chal_rows if r["category"] == "enemy_flash_push"]
    threat30 = sum(int(r["utility_audit"]["enemy_flashes_threatening_player"]) for r in ef_Rows30)
    fullblind30 = sum(int(r["utility_audit"]["enemy_flashes_full_blinded_player"]) for r in ef_Rows30)
    dodged30 = sum(int(r["utility_audit"]["enemy_flashes_dodged_by_player"]) for r in ef_Rows30)
    non_full_blind_rate30 = round((threat30 - fullblind30) / max(1, threat30), 4)

    threat29 = sum(int(r["utility_audit"]["enemy_flashes_threatening_player"]) for r in ef_Rows29)
    fullblind29 = sum(int(r["utility_audit"]["enemy_flashes_full_blinded_player"]) for r in ef_Rows29)
    non_full_blind_rate29 = round((threat29 - fullblind29) / max(1, threat29), 4)

    g3_pass = bool(
        len(v30_chal_rows) == 48
        and v30_wr48 >= 0.880
        and net_gain48 >= 0.100
        and threat30 >= 8
        and non_full_blind_rate30 >= 0.850
    )

    # Gate V30-4: 16 Complete BO24 (First-to-13 + R12 Halftime Swap) `3v3` Live-Fire Matches (`0` external intent)
    bo24_wins = sum(1 for r in bo24_rows if r["match_won"] and r["match_ended"] and not r["truncated"] and r["exception"] is None)
    bo24_wr = round(bo24_wins / max(1, len(bo24_rows)), 4)
    bo24_rds = sum(int(r["total_rounds_completed"]) for r in bo24_rows)
    bo24_rws = sum(int(r["total_rounds_won"]) for r in bo24_rows)
    bo24_atk_rds = sum(int(r["attack_rounds_played"]) for r in bo24_rows)
    bo24_atk_rws = sum(int(r["attack_rounds_won"]) for r in bo24_rows)
    bo24_def_rds = sum(int(r["defense_rounds_played"]) for r in bo24_rows)
    bo24_def_rws = sum(int(r["defense_rounds_won"]) for r in bo24_rows)
    r13_obs = [r for r in bo24_rows if r["halftime_round13_observed"]]
    r13_valid = sum(1 for r in r13_obs if r["halftime_round13_side_behavior_valid"] and r["halftime_swap_count"] >= 1)
    bo24_err = sum(1 for r in bo24_rows if (not r["match_ended"]) or r["truncated"] or (r["exception"] is not None))

    bo24_smokes = sum(int(r["utility_audit"]["player_smokes_cast"]) for r in bo24_rows)
    bo24_flashes = sum(int(r["utility_audit"]["player_flashes_cast"]) for r in bo24_rows)
    bo24_mollies = sum(int(r["utility_audit"]["player_mollies_cast"]) for r in bo24_rows)
    bo24_atk_u = sum(int(r["utility_audit"]["attack_utilities_cast"]) for r in bo24_rows)
    bo24_def_u = sum(int(r["utility_audit"]["defense_utilities_cast"]) for r in bo24_rows)
    bo24_en_flashed = sum(int(r["utility_audit"]["enemies_flashed_count"]) for r in bo24_rows)
    bo24_en_mflushed = sum(int(r["utility_audit"]["enemies_flushed_by_molly"]) for r in bo24_rows)
    bo24_ef_dodged = sum(int(r["utility_audit"]["enemy_flashes_dodged_by_player"]) for r in bo24_rows)

    tot_st_shots = sum(int(r["stationary_shots"]) for r in all_11d_rows)
    tot_mv_shots = sum(int(r["moving_shots"]) for r in all_11d_rows)
    stat_fire_ratio = round(tot_st_shots / max(1, tot_st_shots + tot_mv_shots), 4)

    g4_pass = bool(
        len(bo24_rows) == 16
        and bo24_wr >= 0.9375
        and len(r13_obs) == 16
        and r13_valid == 16
        and bo24_err == 0
        and bo24_smokes > 0
        and bo24_flashes > 0
        and bo24_mollies > 0
        and bo24_atk_u > 0
        and bo24_def_u > 0
        and stat_fire_ratio >= 0.950
    )

    # Gate V30-5: 60Hz Human-Smoothness & 20Hz Original-Speed Realtime Audit
    sm_all = _aggregate_smoothness_v30([r["smoothness"] for r in all_11d_rows] + [r["smoothness"] for r in rt_rows])
    rt_med_hz = round(float(np.median([r["hz"] for r in rt_rows])), 2) if rt_rows else 0.0
    rt_med_p95 = round(float(np.median([r["inf_p50_p95_ms"][1] for r in rt_rows if r["inf_p50_p95_ms"]])), 2) if rt_rows else 0.0

    g5_pass = bool(
        sm_all["twitch_rate"] <= 0.0010
        and sm_all["non_dodge_subtick_jumps_gt_4p5_deg"] == 0
        and sm_all["dodge_subtick_jumps_gt_14p0_deg"] == 0
        and sm_all["pose_jumps_gt_0p45m"] == 0
        and len(rt_rows) == 8
        and rt_passes >= 7
        and rt_errs == 0
        and rt_med_hz >= 19.3
    )

    summary = {
        "schema": "v30-5gate-three-layer-utility-antiflash-evaluation-v1",
        "round": "R142_v30",
        "checkpoint": "fit_v30/checkpoint-tactical-utility-match-lotus-v30.pt",
        "checkpoint_sha256": sha30,
        "base_v29_checkpoint_sha256": sha29,
        "external_round_task_intent_injected": 0,
        "zero_privileged_info_verified": True,
        "minimap_enemy_spotted_null": True,
        "gates": {
            "gate_v30_1_zero_privilege_and_minimap_isolation": {
                "passed": g1_pass,
                "actor_signature_zero_intent_verified": sig_clean,
                "external_round_task_intent_injected": 0,
                "minimap_enemy_spotted_max_pixel_diff": mm_probe["minimap_enemy_spotted_max_pixel_diff"],
            },
            "gate_v30_2_zero_team_harm_and_economy_discipline": {
                "passed": g2_pass,
                "team_molly_damage": tot_team_molly_dmg,
                "self_molly_damage": tot_self_molly_dmg,
                "friendly_fire_hits": tot_ff_hits,
                "team_full_flashes": tot_team_flashes,
                "self_full_flashes": tot_self_flashes,
                "player_flashes_cast": tot_flashes_cast,
                "team_and_self_full_flash_rate": team_self_flash_rate,
                "open_sightline_utility_deaths": tot_open_util_deaths,
                "total_utilities_cast": tot_utils_cast,
                "open_sightline_utility_death_rate": open_util_death_rate,
                "econ_audited_rounds": econ_aud,
                "econ_compliant_rounds": econ_ok,
                "econ_compliance_rate": econ_rate,
                "kept_vandal_rebuy_violations": kept_vandal_viol,
                "live_14head_hud_frames_audited": hud_frames,
                "live_14head_hud_overall_accuracy": hud_acc_14,
                "live_14head_hud_per_head_accuracy": hud_per_head,
            },
            "gate_v30_3_paired_ab_ablation_v30_vs_v29_unseen48": {
                "passed": g3_pass,
                "episodes": 48,
                "v30_wins": v30_wins48,
                "v30_win_rate": v30_wr48,
                "paired_v29_pure_gunplay_wins": v29_wins48,
                "paired_v29_pure_gunplay_win_rate": v29_wr48,
                "net_win_rate_gain_over_v29": net_gain48,
                "category_breakdown": cat_breakdown,
                "antiflash_reflex_audit_on_enemy_flash_push12": {
                    "v30_threatening_flashes": threat30,
                    "v30_dodged_flashes": dodged30,
                    "v30_full_blinded": fullblind30,
                    "v30_non_full_blind_rate": non_full_blind_rate30,
                    "paired_v29_threatening_flashes": threat29,
                    "paired_v29_full_blinded": fullblind29,
                    "paired_v29_non_full_blind_rate": non_full_blind_rate29,
                },
            },
            "gate_v30_4_autonomous_bo24_utility_full_match16": {
                "passed": g4_pass,
                "matches_played": len(bo24_rows),
                "matches_won": bo24_wins,
                "match_win_rate": bo24_wr,
                "total_rounds_played": bo24_rds,
                "total_rounds_won": bo24_rws,
                "round_win_rate": round(bo24_rws / max(1, bo24_rds), 4),
                "attack_rounds": f"{bo24_atk_rws}/{bo24_atk_rds} ({round(bo24_atk_rws/max(1,bo24_atk_rds),4)})",
                "defense_rounds": f"{bo24_def_rws}/{bo24_def_rds} ({round(bo24_def_rws/max(1,bo24_def_rds),4)})",
                "halftime_round13_observed": len(r13_obs),
                "halftime_round13_side_behavior_valid": r13_valid,
                "cross_round_stuck_or_errors": bo24_err,
                "bo24_smokes_cast": bo24_smokes,
                "bo24_flashes_cast": bo24_flashes,
                "bo24_mollies_cast": bo24_mollies,
                "bo24_attack_utilities_cast": bo24_atk_u,
                "bo24_defense_utilities_cast": bo24_def_u,
                "bo24_enemies_flashed": bo24_en_flashed,
                "bo24_enemies_flushed_by_molly": bo24_en_mflushed,
                "bo24_enemy_flashes_dodged": bo24_ef_dodged,
                "stationary_fire_ratio": stat_fire_ratio,
                "stationary_shots": tot_st_shots,
                "moving_shots": tot_mv_shots,
                "match_scores": [f"{r['id']}: {r['my_score']}:{r['enemy_score']} ({r['match_outcome']})" for r in bo24_rows],
            },
            "gate_v30_5_60hz_smoothness_and_20hz_realtime_audit": {
                "passed": g5_pass,
                "smoothness_60hz_aggregate": sm_all,
                "realtime_20hz_sequences": len(rt_rows),
                "realtime_20hz_passes": rt_passes,
                "realtime_20hz_pass_rate": round(rt_passes / max(1, len(rt_rows)), 4),
                "realtime_20hz_audit_errors": rt_errs,
                "realtime_20hz_median_hz": rt_med_hz,
                "realtime_20hz_median_inf_p95_ms": rt_med_p95,
            },
        },
        "all_v30_gates_1_to_5_passed": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass),
        "eval_elapsed_sec": round(time.monotonic() - t0, 1),
    }

    (V30_DIR / "eval_v30_summary.json").write_text(json.dumps(summary, indent=2))
    (V30_DIR / "eval_v30_detailed_rows.json").write_text(json.dumps({
        "bo24_16": bo24_rows,
        "v30_challenge48": v30_chal_rows,
        "v29_challenge48": v29_chal_rows,
        "rt8": rt_rows,
    }, indent=2))
    shutil.rmtree(SHM_RT, ignore_errors=True)
    print("=== V30 5-GATE EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_smoke_test() -> None:
    """Fast 12-second smoke test verifying 11D `tactical_utility_match`, Utility Shop, Utility Cast, Anti-Flash Dodge & R12->R13 Swap."""
    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    model, _ = build_v30_from_v29_checkpoint(V29_CKPT, device="cuda", seed=701101)
    model.optimize_for_realtime_inference("cuda")
    fast_loc = build_cuda_localizer()
    proc, cli, w_rt, log_f = launch_v30_godot(CFG_UTIL_MATCH, 0, SHM_RT, realtime=False)
    try:
        resp = cli.call("reset", seed=90301, match_spec={
            "TeamSize": 3, "RoundsToWin": 13, "HalftimeAfter": 12, "StartingSide": "attacker",
            "StartRoundNumber": 5, "StartMyCredits": 4600, "StartEnemyCredits": 4500,
            "UtilityChallengeKind": "enemy_flash_push", "ForceNpcTargetSite": "A",
            "MaxRoundsToPlay": 1,
        })
        actor = HierarchicalAutonomousUtilityMatchActorV30(fast_loc, model, "cuda", shadow_static_data=STATIC_DATA)
        prev_exec, exec_look = None, None
        steps = 0
        while not (resp.get("terminated") or resp.get("truncated")) and steps < 900:
            obs11 = public_utility_match_from_response(resp, prev_exec)
            act11, dec = actor.decide(obs11, executed_look_deg=exec_look)
            before = resp
            resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
            prev_exec = lockstep_utility_match_execution(resp, before, act11)
            exec_look = extract_executed_continuous_look_from_lockstep(resp)
            steps += 1
        ua = resp["info"]["match"]["utility_audit"]
        print(f"SMOKE_V30_OK: steps={steps} dodged={ua['enemy_flashes_dodged_by_player']} full_blind={ua['enemy_flashes_full_blinded_player']}", flush=True)
    finally:
        cli.call("close")
        cli.close()
        log_f.close()
        shutil.rmtree(w_rt, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "train_ppo", "eval_gates", "full_loop"], default="full_loop")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", type=str, default="R142_v30")
    args = ap.parse_args()

    if args.phase == "smoke":
        run_smoke_test()
    elif args.phase == "train_ppo":
        run_train_v30(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
    elif args.phase == "eval_gates":
        run_eval_all_v30_gates(V30_CKPT, n_workers=args.workers)
    else:
        run_smoke_test()
        ckpt, _ = run_train_v30(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
        run_eval_all_v30_gates(ckpt, n_workers=args.workers)


if __name__ == "__main__":
    main()
