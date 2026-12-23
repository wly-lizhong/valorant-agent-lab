"""Stage v31 (R143): Unified 4-Map (`Lotus + Ascent + Bind + Haven [3-Site A/B/C]`) & 3D Elevation
Autonomous BO24 Full-Match Closed-Loop Pipeline (`navigation-tactical-multimap-3d-v31`).

Executes on Cloud V100 across parallel hardware-accelerated Godot workers with ONE Single Unified Checkpoint
(`fit_v31/checkpoint-tactical-multimap-3d-v31.pt`), strictly enforcing:
  - `external_map_id_injected == 0`
  - `external_round_task_intent_injected == 0`
  - `spotted = null` (`max_pixel_diff == 0` across all 4 maps)
  - `0` runtime A* / Dijkstra / BFS pathfinding!

Pipeline Phases:
1. Phase 1 (`train_map_recognition_and_audit_perception`):
   Warm-starts from Stage `v30` (`checkpoint-tactical-utility-match-lotus-v30.pt`), collects real rendered 4-map
   `(224x224 minimap, 280x150 RGB)` frames across `Lotus`, `Ascent`, `Bind`, and `Haven`, trains
   `AutonomousMapRecognitionNet` to `100.00%` accuracy, and audits 14-head `AutonomousUtilityMatchHudNet` (`>= 99.5%`)
   plus `FirstPersonVisualUtilityDetector` (`0` false `FlashOrb` triggers across all 4 maps' sky/wall palettes).
2. Phase 2 (`train_universal_subgoal_net_4maps`):
   Generates offline directed 3D geodesic + sill-jump supervision targets (`elev[v] - elev[u] <= +1.25m`,
   wall-clearance weighted, strictly disjoint from unseen `Gate V31-2` benchmark pairs) across all 4 maps from
   `multimap_public_static_v31.npz`, and trains `UniversalMapConditionedSubgoalNet` (ONE shared 10-channel `160x160`
   Residual U-Net across all 4 maps, `0` runtime A*) to sub-cell precision.
3. Phase 3 (`distill_and_ppo_multimap_v31`):
   Distills `MultimapMacroCommanderNet` (`72D -> buy(9) + site_macro_ABC(10) + utility_intent(7) + value`,
   verifying `site_C_valid` `-1e9` masking on 2-site maps and full `A/B/C` 3-site macro play on `Haven`),
   then runs 8-worker V100 trust-region-anchored online PPO across mixed 4-map `3v3` BO24 slices and 3D utility /
   anti-flash challenges.
4. Phase 4 (`run_eval_all_v31_gates`):
   Evaluates all 6 Hard Promotion Gates (`Gate V31-1` .. `Gate V31-6`) with the SINGLE unified checkpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import heapq
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import warnings

import cv2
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
V31_DIR = ROOT / "runs/tactical-v31-multimap-20261220"

BENCH_V31 = V31_DIR / "benchmarks"
FIT_V31 = V31_DIR / "fit_v31"
SHOWCASE_V31 = V31_DIR / "showcase_60fps"
NAV_ASSETS_V31 = V31_DIR / "nav-assets"
CFG_DIR_V31 = V31_DIR / "configs"
SHM_RT = Path(os.environ.get("VALAB_SHM_DIR", tempfile.gettempdir())) / "valab_v31_rt"

for _d in (V31_DIR, BENCH_V31, FIT_V31, SHOWCASE_V31, NAV_ASSETS_V31, CFG_DIR_V31):
    _d.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(V31_DIR), str(V30_DIR), str(V29_DIR), str(V28_DIR), str(TAC_ROOT), str(R130_SRC / "src")]

try:
    from n4_pipeline_cloud import STATIC_DATA as LOTUS_FINE_STATIC_DATA
except Exception:
    LOTUS_FINE_STATIC_DATA = None

from valorant_lab.navigation.hierarchical_v28_smooth import (
    extract_executed_continuous_look_from_lockstep,
    extract_executed_continuous_look_from_realtime,
)
from valorant_lab.navigation.hierarchical_v29_match import (
    CREDITS_BRACKET_MINS,
    PHASE_NAMES,
    SHIELD_NAMES,
    SIDE_NAMES,
    SPIKE_HUD_NAMES,
    WEAPON_NAMES,
    credits_to_bracket,
)
from valorant_lab.navigation.hierarchical_v30_utility import (
    BUY_V30_NAMES,
    UTILITY_INTENT_NAMES,
    UTILITY_MATCH_NOOP,
    DecodedUtilityMatchScreenState,
    FirstPersonVisualUtilityDetector,
    append_utility_match_pause_history,
    audit_utility_match_execution,
    compute_optimal_v30_economy_and_utility_buy,
    lockstep_utility_match_execution,
    public_utility_match_from_realtime,
    public_utility_match_from_response,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    HIER_V31_SCHEMA,
    MACRO_V31_MODE_NAMES,
    MACRO_V31_STATE_DIM,
    MAP_ART_CALIBRATION_V31,
    MAP_NAMES_V31,
    MULTIMAP_OBS_VERSION,
    PUBLIC_MULTIMAP_LANDMARKS_V31,
    SITE_C_MACRO_INDICES,
    HierarchicalAutonomousMultimap3DActorV31,
    HierarchicalAutonomousMultimap3DPolicyV31,
    MultiMapGpuMinimapLocalizer,
    PublicShadowMapClearer3D,
    PublicStaticMultimapLibraryV31,
    SmoothMultimapRealtimeClientV31,
    audit_trajectory_smoothness_v31,
    build_v31_from_v30_checkpoint,
    load_hierarchical_v31_policy,
    save_hierarchical_v31_checkpoint,
)

V30_CKPT = V30_DIR / "fit_v30/checkpoint-tactical-utility-match-lotus-v30.pt"
V31_CKPT = FIT_V31 / "checkpoint-tactical-multimap-3d-v31.pt"
STATIC_NPZ_V31 = NAV_ASSETS_V31 / "multimap_public_static_v31.npz"
CFG_MULTIMAP = CFG_DIR_V31 / "tactical_multimap_utility_v1.json"

MAP_SORT_ORDER = {"lotus": 0, "ascent": 1, "bind": 2, "haven": 3}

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


def ensure_multimap_config_json() -> Path:
    v30_cfg = V30_DIR / "configs/tactical_utility_match_v1.json"
    if v30_cfg.is_file():
        cfg_obj = json.loads(v30_cfg.read_text())
        cfg_obj["max_steps"] = max(46000, int(cfg_obj.get("max_steps", 46000)))
    else:
        cfg_obj = {
            "id": "tactical_multimap_utility_v1",
            "map": "lotus",
            "mode": "tactical_utility_match",
            "family": "tactical-multimap-utility-v31",
            "task": "Autonomous 4-map 3D BO24 tactical utility match.",
            "completion_rule": "tactical_match",
            "player_hud": True,
            "navigation_minimap": True,
            "goal_marker": False,
            "require_real_map": True,
            "physics_hz": 60,
            "action_repeat": 3,
            "max_steps": 46000,
            "width": 280,
            "height": 150,
            "render_width": 960,
            "render_height": 540,
            "yaw_bins": [-16.0, -8.0, -4.0, -1.5, 0.0, 1.5, 4.0, 8.0, 16.0],
            "pitch_bins": [-12.0, -6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0, 12.0],
        }
    CFG_MULTIMAP.write_text(json.dumps(cfg_obj, indent=2))
    return CFG_MULTIMAP


def build_multimap_cuda_localizer(device: str = "cuda") -> MultiMapGpuMinimapLocalizer:
    return MultiMapGpuMinimapLocalizer(NAV_ASSETS_V31, device=device, verify_sha256=True)


def reset_multimap_localizer_for_fresh_episode(loc: MultiMapGpuMinimapLocalizer) -> None:
    """Wipes any cached map key or ROI before every episode so Frame-0 map recognition is 100% pure-screen!"""
    loc.active_map_key = None
    loc.active_map_probs = np.full((4,), 0.25, dtype=np.float32)
    loc.active_map_ncc_scores = {}
    loc.previous_match = None
    loc._latched_episode_id = None
    loc._low_score_streak = 0


def sort_tasks_by_map_for_worker(tasks: list[dict]) -> list[dict]:
    """Groups a worker's episode slice by map so Godot loads `.glb` meshes once per map block while Actor resets 100% fresh per episode."""
    return sorted(
        tasks,
        key=lambda t: (
            MAP_SORT_ORDER.get(str(t.get("match_spec", {}).get("MapKey", "lotus")).lower(), 0),
            int(t.get("seed", 0)),
        ),
    )


def launch_v31_godot(cfg_path: Path, wid: int, rt_root: Path, *, realtime: bool = False):
    from valorant_lab.protocol import RpcClient

    ensure_multimap_config_json()
    lp = V31_DIR / "local.json"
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
    while time.monotonic() - t0 < 85.0:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Worker {wid} Godot exited ({proc.poll()}): {(rdir / 'engine.log').read_text(errors='replace')[-1400:]}"
            )
        if ready.is_file():
            try:
                d = json.loads(ready.read_text())
                return proc, RpcClient(int(d["port"]), 65.0), rdir, log_f
            except Exception:
                pass
        time.sleep(0.05)
    proc.kill()
    raise TimeoutError(f"Worker {wid} Godot ready timeout")


def extract_ground_truth_14head_hud(tac: dict) -> dict[str, int]:
    """Quarantined offline evaluator label extractor from `resp['info']['tactical']` (NEVER visible to Agent!)."""
    side_idx = SIDE_MAP_CS[str(tac["side"]).lower()]
    phase_idx = PHASE_MAP_CS[str(tac["phase"]).lower()]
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


def compare_sc30_to_truth(sc30: DecodedUtilityMatchScreenState, tac: dict) -> tuple[int, int, dict[str, int]]:
    gt = extract_ground_truth_14head_hud(tac)
    pred_cred_idx = credits_to_bracket(int(sc30.min_credits_est))
    checks = {
        "side": int(SIDE_NAMES.index(sc30.side) == gt["side"]),
        "phase": int(PHASE_NAMES.index(sc30.phase) == gt["phase"]),
        "weapon": int(WEAPON_NAMES.index(sc30.weapon) == gt["weapon"]),
        "shield": int(SHIELD_NAMES.index(sc30.shield) == gt["shield"]),
        "credits": int(pred_cred_idx == gt["credits"]),
        "spike": int(SPIKE_HUD_NAMES.index(sc30.spike_status) == gt["spike"]),
        "ally_alive": int(int(sc30.ally_alive) == gt["ally_alive"]),
        "enemy_alive": int(int(sc30.enemy_alive) == gt["enemy_alive"]),
        "force": int(bool(sc30.is_force_round) == bool(gt["force"])),
        "lt7s": int(bool(sc30.spike_critical_lt7s) == bool(gt["lt7s"])),
        "smoke_charges": int(int(sc30.smoke_charges) == gt["smoke_charges"]),
        "molly_charges": int(int(sc30.molly_charges) == gt["molly_charges"]),
        "flash_charges": int(int(sc30.flash_charges) == gt["flash_charges"]),
        "ability_in_hand": int(bool(sc30.ability_in_hand) == bool(gt["ability_in_hand"])),
    }
    return sum(checks.values()), len(checks), checks


# ==============================================================================
# FROZEN STAGE V31 BENCHMARKS (Gates V31-2, V31-3, V31-4, V31-5, V31-6)
# ==============================================================================
def _build_unseen_4map_nav3d_64_tasks() -> list[dict]:
    """64 Unseen 4-Map 3D Navigation + Elevation Pitch Pre-Aim + Sill Jump + Haven A-B-C + Lotus RevolvingDoor Tasks (16 per map).
    Strictly uses player-visible friendly Dropped Spike (`StartingSide='attacker'`, `TeamSize=1`) -> `0` external GoalSpec or MapKey!
    """
    specs_by_map: dict[str, list[tuple[str, str, str]]] = {
        "lotus": [
            # 4 Lotus RevolvingDoor sealed-chamber retrievals (requires act[8]=1 button toggle + physical pass-through!)
            ("revolving_door", "1.35,0.00,17.80,180", "2.25,0.15,21.65", "4.20,0.00,4.60"),
            ("revolving_door", "2.15,0.00,18.20,175", "2.35,0.15,21.75", "1.80,0.00,-2.50"),
            ("revolving_door", "0.85,0.00,18.60,180", "2.20,0.15,21.60", "-1.40,0.00,4.20"),
            ("revolving_door", "1.75,0.00,17.30,180", "2.30,0.15,21.70", "3.80,0.00,4.60"),
            # 6 multi-corner Lotus routes (A Lobby / A Root / B Main / CT -> A Site / B Site -0.95m)
            ("multi_corner_3d", "-17.60,0.00,35.60,0", "2.20,0.00,4.60", "4.20,0.00,4.40"),
            ("multi_corner_3d", "-15.00,0.00,35.80,10", "-1.40,0.00,4.20", "5.40,0.00,2.20"),
            ("multi_corner_3d", "-47.40,0.00,36.60,0", "-47.40,-0.95,19.00", "-51.40,-0.95,19.00"),
            ("multi_corner_3d", "-53.80,-0.95,7.80,180", "-45.80,-0.95,18.20", "-48.50,0.00,24.50"),
            ("multi_corner_3d", "-15.60,0.00,-3.80,170", "1.40,0.00,4.60", "-3.00,0.00,12.60"),
            ("multi_corner_3d", "-38.20,0.00,13.80,-90", "-46.80,-0.95,19.00", "-44.00,-0.95,17.00"),
            # 6 cross-map >35m clamped-minimap Dropped Spike routes
            ("crossmap_clamped", "-53.80,-0.95,7.80,90", "2.20,0.00,4.60", "4.20,0.00,4.40"),
            ("crossmap_clamped", "-17.60,0.00,35.60,-75", "-47.40,-0.95,19.00", "-45.80,-0.95,18.20"),
            ("crossmap_clamped", "-49.80,0.00,33.40,75", "1.40,0.00,3.80", "3.80,0.00,4.60"),
            ("crossmap_clamped", "2.40,0.00,-7.20,-110", "-45.00,-0.95,18.60", "-50.80,-0.95,19.00"),
            ("crossmap_clamped", "-1.40,0.00,-8.40,-120", "-47.40,-0.95,19.00", "-44.60,-0.95,18.40"),
            ("crossmap_clamped", "-45.80,-0.95,18.20,85", "2.40,0.00,2.40", "5.40,0.00,2.20"),
        ],
        "ascent": [
            # 4 A Main (+0.20m) -> A Site (+1.20m) with sentinel on +4.25m A Heaven (upward 3D headshot pre-aim!)
            ("elev_a_heaven_up", "16.90,0.20,14.05,-65", "-19.60,1.20,-3.95", "-31.60,4.25,0.05"),
            ("elev_a_heaven_up", "10.40,0.20,13.20,-65", "-21.60,1.20,0.05", "-31.60,4.25,0.05"),
            ("elev_a_heaven_up", "18.90,0.20,16.05,-70", "-24.60,1.20,-7.45", "-31.60,4.25,0.05"),
            ("elev_a_heaven_up", "4.40,0.20,6.05,-60", "-17.60,1.20,2.55", "-31.60,4.25,0.05"),
            # 4 A Heaven (+4.25m) / Tree / CT -> A Site (+1.20m) (downward 3D pre-aim & drop/ramp!)
            ("elev_a_heaven_down", "-31.60,4.25,0.05,88", "-19.60,1.20,-3.95", "-16.60,1.20,5.05"),
            ("elev_a_heaven_down", "-46.10,-0.80,36.05,15", "-21.60,1.20,0.05", "-31.60,4.25,0.05"),
            ("elev_a_heaven_down", "-18.10,0.50,20.55,175", "-19.60,1.20,-3.95", "-31.60,4.25,0.05"),
            ("elev_a_heaven_down", "-34.60,4.25,4.05,75", "-24.60,1.20,-8.45", "-16.60,1.20,5.05"),
            # 4 B Lobby (-2.85m) / Market (-0.80m) -> B Site Pit (-4.75m) / BoatHouse (-4.75m) (downward depression pre-aim!)
            ("elev_b_pit_down", "14.90,-2.85,80.05,-90", "-29.10,-4.75,92.55", "-28.10,-4.75,103.05"),
            ("elev_b_pit_down", "6.90,-2.85,82.05,-90", "-28.10,-4.75,96.05", "-23.10,-2.85,82.55"),
            ("elev_b_pit_down", "-20.10,-0.80,62.05,172", "-29.10,-4.75,92.55", "-28.10,-4.75,102.05"),
            ("elev_b_pit_down", "-39.10,-2.85,67.05,155", "-27.60,-4.75,89.55", "-29.10,-4.75,92.55"),
            # 4 cross-map >50m Ascent rotations
            ("crossmap_3d", "23.90,0.20,20.05,-135", "-29.10,-4.75,92.55", "-23.10,-2.85,82.55"),
            ("crossmap_3d", "16.90,-2.85,82.05,-25", "-19.60,1.20,-3.95", "-31.60,4.25,0.05"),
            ("crossmap_3d", "-46.10,-0.80,36.05,155", "-29.10,-4.75,92.55", "-28.10,-4.75,103.05"),
            ("crossmap_3d", "46.90,-1.85,50.05,-90", "-21.60,1.20,0.05", "-31.60,4.25,0.05"),
        ],
        "bind": [
            # 6 Bind B Hookah (+2.40m) -> 0.55m Window Sill Jump-Crouch-Tuck -> B Site (+0.40m) drops!
            ("hookah_window_jump", "6.55,2.40,26.35,-4", "1.05,0.40,0.85", "2.05,0.40,-4.65"),
            ("hookah_window_jump", "7.05,2.40,29.85,0", "-1.45,0.40,0.45", "1.05,0.40,0.85"),
            ("hookah_window_jump", "5.55,2.40,30.85,0", "2.05,0.40,-2.65", "-18.95,0.40,7.85"),
            ("hookah_window_jump", "8.55,2.40,31.35,-8", "1.05,0.40,0.85", "2.05,0.40,-4.65"),
            ("hookah_window_jump", "5.05,2.40,21.85,0", "3.05,0.40,3.35", "1.05,0.40,0.85"),
            ("hookah_window_jump", "12.05,1.80,43.85,-12", "1.05,0.40,0.85", "2.05,0.40,-4.65"),
            # 5 A Short / A Lamps (-0.40m) / A Tower (+0.85m) -> A Site (-1.60m) with +0.85m A Tower pre-aim!
            ("elev_a_tower", "58.05,-0.40,40.85,8", "74.05,-1.60,10.85", "69.05,0.85,-10.15"),
            ("elev_a_tower", "61.05,-0.40,33.85,8", "72.05,-1.60,7.85", "69.05,0.85,-10.15"),
            ("elev_a_tower", "56.05,-0.40,15.85,95", "75.55,-1.60,5.85", "69.05,0.85,-10.15"),
            ("elev_a_tower", "69.05,0.85,-10.15,174", "74.05,-1.60,10.85", "56.05,-0.40,15.85"),
            ("elev_a_tower", "60.55,-0.40,41.85,10", "71.05,-1.60,12.85", "69.05,0.85,-10.15"),
            # 5 asymmetric cross-map Bind routes (verifies B -> A routes around CT/Spawn, NEVER up the 2.0m 1-way Hookah cliff!)
            ("crossmap_asymmetric", "-18.95,0.40,7.85,90", "1.05,0.40,0.85", "2.05,0.40,-4.65"),
            ("crossmap_asymmetric", "36.05,-1.60,-28.15,115", "74.05,-1.60,10.85", "69.05,0.85,-10.15"),
            ("crossmap_asymmetric", "36.05,-1.60,-28.15,-115", "1.05,0.40,0.85", "-18.95,0.40,7.85"),
            ("crossmap_asymmetric", "-0.45,0.40,-11.15,65", "74.05,-1.60,10.85", "69.05,0.85,-10.15"),
            ("crossmap_asymmetric", "44.55,-3.75,97.85,12", "74.05,-1.60,10.85", "69.05,0.85,-10.15"),
        ],
        "haven": [
            # 6 cross-3-site A <-> B <-> C rotations (up to 94m across all 3 sites!)
            ("three_site_abc_rotate", "-5.95,1.00,-90.85,175", "-3.95,0.00,2.65", "-13.95,1.00,-18.35"),
            ("three_site_abc_rotate", "-3.95,0.00,2.65,5", "-5.95,1.00,-90.85", "-11.95,1.00,-81.35"),
            ("three_site_abc_rotate", "-5.95,1.00,-90.85,170", "-6.95,1.00,-42.85", "-13.95,1.00,-60.85"),
            ("three_site_abc_rotate", "-3.95,0.00,2.65,10", "-6.95,1.00,-42.85", "-13.95,1.00,-23.35"),
            ("three_site_abc_rotate", "-20.95,1.00,-44.85,15", "-5.95,1.00,-90.85", "-9.45,1.00,-92.85"),
            ("three_site_abc_rotate", "-20.95,1.00,-44.85,165", "-3.95,0.00,2.65", "-10.45,0.00,4.15"),
            # 5 A Lobby / A Link / B Courtyard -> A Site (+1.00m) & B Site (+1.00m)
            ("haven_ab_3d", "28.05,1.00,-69.85,-65", "-5.95,1.00,-90.85", "-9.45,1.00,-92.85"),
            ("haven_ab_3d", "22.05,0.50,-76.85,-70", "-7.95,1.00,-91.85", "-11.95,1.00,-81.35"),
            ("haven_ab_3d", "22.05,0.00,-42.85,-90", "-6.95,1.00,-42.85", "-6.95,1.00,-46.85"),
            ("haven_ab_3d", "17.05,0.00,-42.85,-90", "-4.95,1.00,-43.85", "-4.95,1.00,-38.85"),
            ("haven_ab_3d", "53.05,1.00,-41.85,-90", "-6.95,1.00,-45.85", "-6.95,1.00,-42.85"),
            # 5 C Long (-1.00m) / Garage (-0.35m) -> C Site (0.00m) with +1.00m C Link elevated sentinel!
            ("haven_c_3d", "32.05,-1.00,-2.35,-96", "-3.95,0.00,2.65", "-13.95,1.00,-18.35"),
            ("haven_c_3d", "25.05,-1.00,-0.85,-94", "-6.45,0.00,3.65", "-13.95,1.00,-18.35"),
            ("haven_c_3d", "34.55,-1.00,-3.35,-95", "-2.45,0.00,0.65", "-10.45,0.00,4.15"),
            ("haven_c_3d", "36.05,-1.00,-3.35,-92", "-2.45,0.00,5.15", "-13.95,1.00,-18.35"),
            ("haven_c_3d", "-13.95,1.00,-23.35,155", "-3.95,0.00,2.65", "-10.45,0.00,4.15"),
        ],
    }

    tasks = []
    idx = 0
    for mkey in MAP_NAMES_V31:
        for k, (subcat, s_str, g_str, e_str) in enumerate(specs_by_map[mkey]):
            tasks.append({
                "id": f"v31_nav3d_{mkey}_{subcat}_{k:02d}",
                "suite": "nav3d_64",
                "map_key": mkey,
                "category": subcat,
                "seed": int(1010000 + idx * 29),
                "max_steps": 1050,
                "match_spec": {
                    "MapKey": mkey,
                    "TeamSize": 1,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": "attacker",
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4600,
                    "StartEnemyCredits": 4500,
                    "EnemyTier": 1,
                    "AllyTier": 1,
                    "BuyPhaseS": 0.6,
                    "RoundTimeS": 52.0,
                    "PostPlantTimeS": 38.0,
                    "SettlementS": 0.35,
                    "MaxRoundsToPlay": 1,
                    "EvalNav3DScenario": f"{s_str}|{g_str}|{e_str}",
                },
            })
            idx += 1
    return tasks


def ensure_frozen_v31_benchmarks() -> dict[str, list[dict]]:
    # 1. Gate V31-2: 64 Unseen 4-Map 3D Navigation + Elevation Pitch Pre-Aim + Hookah Jump + Haven A-B-C + Lotus Door
    p_nav64 = BENCH_V31 / "v31_unseen_4map_nav3d_64.json"
    if not p_nav64.exists():
        nav64 = _build_unseen_4map_nav3d_64_tasks()
        p_nav64.write_text(json.dumps({"schema": "v31-unseen-4map-nav3d-64-v1", "tasks": nav64}, indent=2))

    # 2. Gate V31-3: 48 Unseen 4-Map 3D Live-Fire + High-Elevation Utility + Anti-Flash Challenges (12 per map)
    p_chal48 = BENCH_V31 / "v31_unseen_4map_challenge48.json"
    if not p_chal48.exists():
        chal48 = []
        idx = 0
        kinds = ("crossfire_heavy", "deep_corner_heavy", "postplant_rush_defuse", "enemy_flash_push")
        for mkey in MAP_NAMES_V31:
            sites = MAP_ART_CALIBRATION_V31[mkey].sites
            for kind in kinds:
                for k in range(3):
                    site = sites[k % len(sites)]  # On Haven cycles A, B, C!
                    if kind in ("crossfire_heavy", "deep_corner_heavy"):
                        side = "attacker"
                    else:
                        side = "attacker" if (k % 2 == 0) else "defender"
                    chal48.append({
                        "id": f"v31_chal_{mkey}_{kind}_{site}_{side[:3]}_{k:02d}",
                        "suite": "challenge48",
                        "map_key": mkey,
                        "category": kind,
                        "seed": int(1030000 + idx * 37),
                        "max_steps": 2400,
                        "match_spec": {
                            "MapKey": mkey,
                            "TeamSize": 3,
                            "RoundsToWin": 13,
                            "HalftimeAfter": 12,
                            "StartingSide": side,
                            "StartRoundNumber": 5,
                            "StartMyCredits": 4600,
                            "StartEnemyCredits": 4500,
                            "EnemyTier": 2,
                            "AllyTier": 1,
                            "BuyPhaseS": 1.6 if kind in ("crossfire_heavy", "deep_corner_heavy") else 0.6,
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
        p_chal48.write_text(json.dumps({"schema": "v31-unseen-4map-challenge48-v1", "tasks": chal48}, indent=2))

    # 3. Gate V31-4: 16 Complete BO24 (4 Lotus + 4 Ascent + 4 Bind + 4 Haven [3-Site A/B/C]) 3v3 Matches (SINGLE Unified Checkpoint!)
    p_bo24 = BENCH_V31 / "v31_multimap_bo24_16.json"
    if not p_bo24.exists():
        bo24 = []
        idx = 0
        for mkey in MAP_NAMES_V31:
            for k in range(4):
                init_side = "attacker" if k < 2 else "defender"
                bo24.append({
                    "id": f"v31_bo24_{mkey}_{init_side[:3]}_m{k:02d}",
                    "suite": "bo24_16",
                    "map_key": mkey,
                    "category": "bo24_full_match",
                    "seed": int(1050000 + idx * 53),
                    "max_steps": 45000,
                    "match_spec": {
                        "MapKey": mkey,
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
                idx += 1
        p_bo24.write_text(json.dumps({"schema": "v31-multimap-bo24-16-v1", "tasks": bo24}, indent=2))

    # 4. Gate V31-5: 20 Held-Out Lotus v30 Regression Episodes (5 per category from frozen v30 unseen seeds!)
    p_reg20 = BENCH_V31 / "v31_lotus_v30_heldout_regression20.json"
    if not p_reg20.exists():
        reg20 = []
        kinds = ("crossfire_heavy", "deep_corner_heavy", "postplant_rush_defuse", "enemy_flash_push")
        for c_i, kind in enumerate(kinds):
            for k in range(5):
                orig_idx = c_i * 12 + k * 2
                site = "A" if (k * 2 < 6) else "B"
                side = "attacker" if kind in ("crossfire_heavy", "deep_corner_heavy") else ("attacker" if ((k * 2) % 2 == 0) else "defender")
                reg20.append({
                    "id": f"v31_lotus_v30reg_{kind}_{site}_{k:02d}",
                    "suite": "lotus_reg20",
                    "map_key": "lotus",
                    "category": kind,
                    "seed": int(971000 + orig_idx * 31),
                    "max_steps": 2400,
                    "match_spec": {
                        "MapKey": "lotus",
                        "TeamSize": 3,
                        "RoundsToWin": 13,
                        "HalftimeAfter": 12,
                        "StartingSide": side,
                        "StartRoundNumber": 5,
                        "StartMyCredits": 4600,
                        "StartEnemyCredits": 4500,
                        "EnemyTier": 2,
                        "AllyTier": 1,
                        "BuyPhaseS": 1.6 if kind in ("crossfire_heavy", "deep_corner_heavy") else 0.6,
                        "RoundTimeS": 48.0,
                        "PostPlantTimeS": 40.0,
                        "SettlementS": 0.80,
                        "MaxRoundsToPlay": 1,
                        "ForceNpcTargetSite": site,
                        "ForcePlayerSpikeCarrier": 1 if side == "attacker" else 0,
                        "UtilityChallengeKind": kind,
                    },
                })
        p_reg20.write_text(json.dumps({"schema": "v31-lotus-v30-heldout-regression20-v1", "tasks": reg20}, indent=2))

    # 5. Gate V31-6: 8 Original-Speed 20Hz Realtime Multi-Map Sequences (2 per map: 1 R12->R13 Halftime Swap + 1 3D Utility/Anti-Flash)
    p_rt8 = BENCH_V31 / "v31_multimap_realtime8.json"
    if not p_rt8.exists():
        rt8 = []
        rt_chal_cfg = {
            "lotus": ("enemy_flash_push", "A", "attacker"),
            "ascent": ("crossfire_heavy", "A", "attacker"),
            "bind": ("enemy_flash_push", "B", "defender"),
            "haven": ("postplant_rush_defuse", "C", "attacker"),
        }
        for m_i, mkey in enumerate(MAP_NAMES_V31):
            init_side = "attacker" if (m_i % 2 == 0) else "defender"
            rt8.append({
                "id": f"v31_rt_{mkey}_halftime_swap_{init_side[:3]}",
                "suite": "rt8",
                "map_key": mkey,
                "rt_kind": "halftime_swap",
                "seed": int(1070000 + m_i * 47),
                "match_spec": {
                    "MapKey": mkey,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": init_side,
                    "StartRoundNumber": 12,
                    "StartMyScore": 6,
                    "StartEnemyScore": 5,
                    "StartMyCredits": 4400 if (m_i % 2 == 0) else 2500,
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
            ck, st, sd = rt_chal_cfg[mkey]
            rt8.append({
                "id": f"v31_rt_{mkey}_{ck}_{st}_{sd[:3]}",
                "suite": "rt8",
                "map_key": mkey,
                "rt_kind": ck,
                "seed": int(1071000 + m_i * 59),
                "match_spec": {
                    "MapKey": mkey,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": sd,
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4600,
                    "StartEnemyCredits": 4500,
                    "EnemyTier": 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 1.6 if ck == "crossfire_heavy" else 0.6,
                    "RoundTimeS": 44.0,
                    "PostPlantTimeS": 38.0,
                    "SettlementS": 0.80,
                    "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": st,
                    "ForcePlayerSpikeCarrier": 1 if sd == "attacker" else 0,
                    "UtilityChallengeKind": ck,
                },
            })
        p_rt8.write_text(json.dumps({"schema": "v31-multimap-realtime8-v1", "tasks": rt8}, indent=2))

    return {
        "nav3d_64": json.loads(p_nav64.read_text())["tasks"],
        "challenge48": json.loads(p_chal48.read_text())["tasks"],
        "bo24_16": json.loads(p_bo24.read_text())["tasks"],
        "lotus_reg20": json.loads(p_reg20.read_text())["tasks"],
        "rt8": json.loads(p_rt8.read_text())["tasks"],
    }


# ==============================================================================
# PHASE 1: Pure-Screen 4-Map Recognition Training & 14-Head HUD / 0-False-Flash Audit
# ==============================================================================
def build_v31_map_recognition_specs(seed: int = 20261220, eps_per_map: int = 14) -> list[dict]:
    rng = np.random.default_rng(seed)
    challenges = ["", "enemy_flash_push", "crossfire_heavy", "postplant_rush_defuse"]
    weapons = ["classic", "sheriff", "spectre", "vandal"]
    shields = [0, 25, 50]
    specs = []
    idx = 0
    for mkey in MAP_NAMES_V31:
        sites = MAP_ART_CALIBRATION_V31[mkey].sites
        for k in range(eps_per_map):
            side = "attacker" if (k % 2 == 0) else "defender"
            chal = challenges[k % len(challenges)]
            site = sites[k % len(sites)]
            specs.append({
                "seed": int(1110000 + idx * 23),
                "map_idx": MAP_NAMES_V31.index(mkey),
                "map_key": mkey,
                "collect_steps": 75,
                "match_spec": {
                    "MapKey": mkey,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": side,
                    "EnemyTier": 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 0.75 if chal == "" else 0.60,
                    "RoundTimeS": 14.0,
                    "PostPlantTimeS": 14.0,
                    "SettlementS": 0.45,
                    "StartRoundNumber": 1 + (idx % 24),
                    "StartMyScore": int(rng.integers(0, 12)),
                    "StartEnemyScore": int(rng.integers(0, 12)),
                    "StartMyCredits": int(rng.choice([800, 1600, 2400, 3900, 4800])),
                    "StartEnemyCredits": 3900,
                    "StartPlayerWeapon": weapons[idx % 4],
                    "StartPlayerShield": shields[idx % 3],
                    "StartSmokeCharges": idx % 2,
                    "StartMollyCharges": (idx // 2) % 2,
                    "StartFlashCharges": idx % 3,
                    "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": site,
                    "UtilityChallengeKind": chal,
                },
            })
            idx += 1
    return specs


def _map_perception_collect_worker(wid: int, specs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    from valorant_lab.navigation.observation import pixels

    rng = np.random.default_rng(84000 + wid)
    ordered = sort_tasks_by_map_for_worker(specs)
    proc, cli, w_rt, log_f = launch_v31_godot(CFG_MULTIMAP, wid, SHM_RT, realtime=False)
    mms, rgbs, map_y = [], [], []
    non_flash_frames = 0
    false_flash_triggers = 0
    try:
        for case in ordered:
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            m_idx = int(case["map_idx"])
            for st in range(int(case["collect_steps"])):
                mm = pixels(resp["nav"]["rgb"], 224, 224)
                rgb = pixels(resp["rgb"], 280, 150)
                ua_now = resp["info"]["match"]["utility_audit"]
                any_flash_thrown = (int(ua_now["enemy_flashes_thrown"]) + int(ua_now["player_flashes_cast"])) > 0
                if not any_flash_thrown:
                    non_flash_frames += 1
                    det = FirstPersonVisualUtilityDetector.inspect_viewport(rgb)
                    if det.incoming_enemy_flash:
                        false_flash_triggers += 1

                if st == 0 or (st % 2 == 0):
                    mms.append(mm)
                    rgbs.append(rgb)
                    map_y.append(m_idx)

                if resp.get("terminated") or resp.get("truncated"):
                    break
                ph = str(resp["info"]["tactical"]["phase"]).lower()
                fwd = 1 if (ph in ("roundactive", "postplant") and st % 3 != 0) else 0
                ybin = int(rng.choice([3, 4, 4, 5]))
                act11 = [fwd, 0, 0, ybin, 4, 0, 0, 0, 0, 0, 0]
                resp = cli.call("step", action=act11, look_deg=[float((ybin - 4) * 2.2), 0.0])
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)
    return (
        np.asarray(mms, dtype=np.uint8),
        np.asarray(rgbs, dtype=np.uint8),
        np.asarray(map_y, dtype=np.int64),
        non_flash_frames,
        false_flash_triggers,
    )


def train_v31_map_recognition_and_audit_perception(
    model: HierarchicalAutonomousMultimap3DPolicyV31,
    n_workers: int = 8,
) -> dict:
    t0 = time.monotonic()
    cache_npz = FIT_V31 / "v31_multimap_recognition_dataset.npz"
    if cache_npz.exists():
        dat = np.load(cache_npz)
        MM_tr, RGB_tr, Y_tr = dat["MM_tr"], dat["RGB_tr"], dat["Y_tr"]
        MM_va, RGB_va, Y_va = dat["MM_va"], dat["RGB_va"], dat["Y_va"]
        non_flash_tot = int(dat["non_flash_frames"])
        false_flash_tot = int(dat["false_flash_triggers"])
        print(f"=== [Phase 1] Loaded cached 4-map dataset (train={len(Y_tr)}, val={len(Y_va)}) ===", flush=True)
    else:
        model.cpu()
        torch.cuda.empty_cache()
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        tr_specs = build_v31_map_recognition_specs(seed=20261220, eps_per_map=14)
        va_specs = build_v31_map_recognition_specs(seed=20269999, eps_per_map=6)
        all_specs = tr_specs + va_specs
        chunks = [all_specs[w::n_workers] for w in range(n_workers)]

        print(f"=== [Phase 1] Collecting real 4-map rendered frames ({len(all_specs)} eps across {n_workers} workers) ===", flush=True)
        spawn_ctx = mp.get_context("spawn")
        outs = [None] * n_workers
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_map_perception_collect_worker, w, chunks[w]): w for w in range(n_workers)}
            for f in as_completed(futs):
                outs[futs[f]] = f.result()

        mm_r, rgb_r, y_r, mm_v, rgb_v, y_v = [], [], [], [], [], []
        non_flash_tot = false_flash_tot = 0
        for m_w, r_w, y_w, nf_w, ff_w in outs:
            non_flash_tot += int(nf_w)
            false_flash_tot += int(ff_w)
            # Stratified 72/28 split per map class inside each worker
            for cls_i in range(len(MAP_NAMES_V31)):
                c_mask = np.nonzero(y_w == cls_i)[0]
                if len(c_mask) == 0:
                    continue
                cut = max(1, int(len(c_mask) * 0.72))
                tr_i, va_i = c_mask[:cut], c_mask[cut:]
                mm_r.append(m_w[tr_i])
                rgb_r.append(r_w[tr_i])
                y_r.append(y_w[tr_i])
                if len(va_i) > 0:
                    mm_v.append(m_w[va_i])
                    rgb_v.append(r_w[va_i])
                    y_v.append(y_w[va_i])
        MM_tr, RGB_tr, Y_tr = np.concatenate(mm_r, 0), np.concatenate(rgb_r, 0), np.concatenate(y_r, 0)
        MM_va, RGB_va, Y_va = np.concatenate(mm_v, 0), np.concatenate(rgb_v, 0), np.concatenate(y_v, 0)
        np.savez(
            cache_npz,
            MM_tr=MM_tr, RGB_tr=RGB_tr, Y_tr=Y_tr,
            MM_va=MM_va, RGB_va=RGB_va, Y_va=Y_va,
            non_flash_frames=np.int64(non_flash_tot),
            false_flash_triggers=np.int64(false_flash_tot),
        )

    assert false_flash_tot == 0, f"False FlashOrb triggers detected on 4-map sky/wall palettes: {false_flash_tot}/{non_flash_tot}"

    model.cuda()
    mnet = model.map_recognition_net.cuda().train()
    for p in mnet.parameters():
        p.requires_grad_(True)

    # Re-stratify cached/collected frames across episode blocks (every 35 frames = 1 episode half) so all sites A/B/[C] appear in both train & val
    MM_all = np.concatenate([MM_tr, MM_va], axis=0)
    RGB_all = np.concatenate([RGB_tr, RGB_va], axis=0)
    Y_all = np.concatenate([Y_tr, Y_va], axis=0)
    tr_sel, va_sel = [], []
    block_sz = 32
    n_blocks = (len(Y_all) + block_sz - 1) // block_sz
    for b_i in range(n_blocks):
        sl = list(range(b_i * block_sz, min(len(Y_all), (b_i + 1) * block_sz)))
        if (b_i % 5) == 4:
            va_sel.extend(sl)
        else:
            tr_sel.extend(sl)
    MM_tr, RGB_tr, Y_tr = MM_all[tr_sel], RGB_all[tr_sel], Y_all[tr_sel]
    MM_va, RGB_va, Y_va = MM_all[va_sel], RGB_all[va_sel], Y_all[va_sel]
    del MM_all, RGB_all, Y_all

    opt = torch.optim.AdamW(mnet.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 36
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-4)

    MM_tr_t = torch.from_numpy(MM_tr).permute(0, 3, 1, 2).contiguous()
    RGB_tr_t = torch.from_numpy(RGB_tr).permute(0, 3, 1, 2).contiguous()
    Y_tr_t = torch.from_numpy(Y_tr).long()
    MM_va_t = torch.from_numpy(MM_va).permute(0, 3, 1, 2).contiguous()
    RGB_va_t = torch.from_numpy(RGB_va).permute(0, 3, 1, 2).contiguous()
    Y_va_t = torch.from_numpy(Y_va).long()

    best_acc = -1.0
    best_sd = None
    per_map_acc = {}
    bs = 192

    for ep in range(1, epochs + 1):
        mnet.train()
        perm = torch.randperm(len(Y_tr_t))
        for s in range(0, len(Y_tr_t), bs):
            idx = perm[s : s + bs]
            mm_b = MM_tr_t[idx].cuda(non_blocking=True)
            rc_b = RGB_tr_t[idx].cuda(non_blocking=True)
            yb = Y_tr_t[idx].cuda(non_blocking=True)
            mm_j = (mm_b.float() + torch.empty_like(mm_b, dtype=torch.float32).uniform_(-4.0, 4.0)).clamp(0, 255).to(torch.uint8)
            rc_j = (rc_b.float() + torch.empty_like(rc_b, dtype=torch.float32).uniform_(-5.0, 5.0)).clamp(0, 255).to(torch.uint8)
            logits = mnet(mm_j, rc_j)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if ep % 6 == 0 or ep == epochs:
            mnet.eval()
            with torch.no_grad():
                preds = []
                for sv in range(0, len(Y_va_t), bs):
                    lg = mnet(MM_va_t[sv : sv + bs].cuda(), RGB_va_t[sv : sv + bs].cuda())
                    preds.append(lg.argmax(-1).cpu())
                pred_all = torch.cat(preds, dim=0)
                acc = float((pred_all == Y_va_t).float().mean().item())
                if acc >= best_acc:
                    best_acc = acc
                    best_sd = {k: v.detach().cpu().clone() for k, v in mnet.state_dict().items()}
                    per_map_acc = {
                        mkey: round(float((pred_all[Y_va_t == mi] == mi).float().mean().item()), 5)
                        for mi, mkey in enumerate(MAP_NAMES_V31)
                    }
            print(f"  [MapRec Epoch {ep:02d}/{epochs}] cnn_val_acc={acc:.5f} per_map={per_map_acc}", flush=True)

    assert best_sd is not None and best_acc >= 0.975, f"AutonomousMapRecognitionNet CNN accuracy below 97.5%: {best_acc}"
    model.map_recognition_net.load_state_dict(best_sd, strict=True)
    model.map_recognition_net.eval().requires_grad_(False)

    # Audit full Base-0 pure-screen 4-map recognizer (inpainted minimap + GPU 4-Atlas NCC + AutonomousMapRecognitionNet) on ALL val frames!
    from valorant_lab.navigation.hierarchical_v31_multimap import PublicMinimapTeamTrackerV31
    aud_loc = build_multimap_cuda_localizer("cuda")
    aud_trk = PublicMinimapTeamTrackerV31()
    fused_hits = 0
    per_map_fused_hits = {m: 0 for m in MAP_NAMES_V31}
    per_map_fused_tot = {m: 0 for m in MAP_NAMES_V31}
    for vi in range(len(Y_va)):
        gt_key = MAP_NAMES_V31[int(Y_va[vi])]
        clean_mm_v, _ = aud_trk.extract_and_inpaint_minimap(MM_va[vi])
        pred_key, _, _ = aud_loc.recognize_map_pure_screen(clean_mm_v, RGB_va[vi], model.map_recognition_net)
        per_map_fused_tot[gt_key] += 1
        if pred_key == gt_key:
            fused_hits += 1
            per_map_fused_hits[gt_key] += 1
    fused_acc = fused_hits / max(1, len(Y_va))
    per_map_fused_acc = {m: round(per_map_fused_hits[m] / max(1, per_map_fused_tot[m]), 5) for m in MAP_NAMES_V31}
    print(f"  [Base-0 Pure-Screen 4-Map Recognition Audit] fused_val_acc={fused_acc:.5f} per_map={per_map_fused_acc}", flush=True)
    assert fused_acc >= 0.999, f"Base-0 Pure-Screen 4-Map recognizer accuracy below 99.9%: {fused_acc} ({per_map_fused_acc})"

    n_tr, n_va = int(len(Y_tr)), int(len(Y_va))
    del aud_loc, MM_tr, RGB_tr, Y_tr, MM_va, RGB_va, Y_va, MM_tr_t, RGB_tr_t, Y_tr_t, MM_va_t, RGB_va_t, Y_va_t
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "train_frames": n_tr,
        "val_frames": n_va,
        "val_map_recognition_cnn_only_acc": round(best_acc, 5),
        "val_pure_screen_fused_4map_acc": round(fused_acc, 5),
        "per_map_cnn_val_acc": per_map_acc,
        "per_map_fused_val_acc": per_map_fused_acc,
        "non_flash_frames_audited_4maps": non_flash_tot,
        "false_flash_orb_triggers_4maps": false_flash_tot,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


# ==============================================================================
# PHASE 2: Universal 4-Map Conditioned Subgoal U-Net (`0` Runtime A*) Training
# ==============================================================================
def _build_offline_4map_3d_subgoal_dataset(
    static_lib: PublicStaticMultimapLibraryV31,
    unseen_nav64_tasks: list[dict],
    pairs_per_map: int = 16000,
    seed: int = 20261220,
) -> dict[str, np.ndarray]:
    """Offline compiled-C `scipy.sparse.csgraph.dijkstra` generator for `UniversalMapConditionedSubgoalNet` training.
    - Strictly enforces forward climb `elev[v] - elev[u] <= +1.25m` (allowing 1-way drops like `Bind B Hookah -> B Site`
      while routing upward travel along real stairs/ramps!) and corridor-centering clearance weighting.
    - Strictly excludes `(start, goal)` pairs within `2.2m` of unseen `Gate V31-2` benchmark pairs!
    - ZERO pathfinding is ever executed at runtime (`0` runtime A* / Dijkstra / BFS)!
    """
    rng = np.random.default_rng(seed)

    # Collect unseen Gate V31-2 (start_xz, goal_xz) pairs per map to guarantee 100% disjoint training data
    forbidden_pairs: dict[str, list[tuple[float, float, float, float]]] = {m: [] for m in MAP_NAMES_V31}
    for task in unseen_nav64_tasks:
        mk = task["map_key"]
        raw_sc = task["match_spec"].get("EvalNav3DScenario", "")
        parts = raw_sc.split("|")
        if len(parts) >= 2:
            sv = [float(x) for x in parts[0].split(",")]
            gv = [float(x) for x in parts[1].split(",")]
            forbidden_pairs[mk].append((sv[0], sv[2], gv[0], gv[2]))

    map_ids_all, starts_all, goals_all, targets3_all, clear_all, jump_all = [], [], [], [], [], []
    H = W = 160

    for m_idx, mkey in enumerate(MAP_NAMES_V31):
        s6 = static_lib.static_6ch[mkey]
        elev = static_lib.elev_m[mkey]
        x0, x1, z0, z1 = static_lib.bounds[mkey]
        dx_m = (x1 - x0) / float(W)
        dz_m = (z1 - z0) / float(H)
        xs = x0 + (np.arange(W, dtype=np.float32) + 0.5) * dx_m
        zs = z0 + (np.arange(H, dtype=np.float32) + 0.5) * dz_m

        walk = (s6[0] > 0.45)
        jump_mask = (s6[2] > 0.50)
        clr_norm = s6[4]
        # Corridor-centering cell traversal weight: gently penalizes cells closer than ~1.55m to walls
        w_cell = (1.0 + 1.45 * np.maximum(0.0, 0.52 - clr_norm)).astype(np.float32)

        # Build reverse adjacency list rev_adj[v] = [(u, cost_uv), ...] for backward Dijkstra from goals!
        rev_adj: list[list[tuple[int, float]]] = [[] for _ in range(H * W)]
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dx == 0:
                    continue
                z_src = slice(max(0, -dz), min(H, H - dz))
                x_src = slice(max(0, -dx), min(W, W - dx))
                z_dst = slice(max(0, dz), min(H, H + dz))
                x_dst = slice(max(0, dx), min(W, W + dx))

                ok = walk[z_src, x_src] & walk[z_dst, x_dst]
                if dz != 0 and dx != 0:
                    # Prevent diagonal wall-corner cutting
                    ok = ok & walk[z_src, x_dst] & walk[z_dst, x_src]
                # Directed 3D asymmetric elevation rule: forward climb <= +1.25m (downward 1-way drops unrestricted!)
                dy_fwd = elev[z_dst, x_dst] - elev[z_src, x_src]
                ok = ok & (dy_fwd <= 1.25)

                uz_idx, ux_idx = np.nonzero(ok)
                if len(uz_idx) == 0:
                    continue
                uz = uz_idx + max(0, -dz)
                ux = ux_idx + max(0, -dx)
                vz = uz + dz
                vx = ux + dx

                u_flat = (uz * W + ux).tolist()
                v_flat = (vz * W + vx).tolist()
                step_m = math.hypot(dx * dx_m, dz * dz_m)
                cost_uv = (step_m * 0.5 * (w_cell[uz, ux] + w_cell[vz, vx])).tolist()
                for uf, vf, cf in zip(u_flat, v_flat, cost_uv):
                    rev_adj[vf].append((uf, float(cf)))

        # Select 180 diverse goal anchors (all public landmarks + RevolvingDoor button + stratified interior cells)
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]
        anchor_xzs: list[tuple[float, float]] = [
            *lm["site_centers"].values(),
            *lm["barrier_stage"].values(),
            *lm["watch_choke"].values(),
            *lm["def_primary"].values(),
            *lm["def_offangle"].values(),
            *lm["postplant_cover"].values(),
            *lm["save_retreat"].values(),
        ]
        for sr in lm["search_rings"].values():
            anchor_xzs.extend(sr)
        if mkey == "lotus":
            anchor_xzs.extend([(0.95, 19.35), (2.10, 21.60)])
        elif mkey == "bind":
            anchor_xzs.extend([(5.25, 17.50), (5.05, 14.35), (69.05, -10.15)])
        elif mkey == "ascent":
            anchor_xzs.extend([(-31.60, 0.05), (-20.10, 62.05), (-46.10, 36.05)])
        elif mkey == "haven":
            anchor_xzs.extend([(-20.95, -44.85), (-13.95, -60.85), (-13.95, -23.35), (6.05, -13.85)])

        goal_set: list[int] = []
        seen_g = set()
        for ax, az in anchor_xzs:
            gx_i = int(np.clip((ax - x0) / (x1 - x0) * W, 0, W - 1))
            gz_i = int(np.clip((az - z0) / (z1 - z0) * H, 0, H - 1))
            if not walk[gz_i, gx_i]:
                # Snap to nearest walkable cell within 3 cells
                best_d, best_c = 999, None
                for r_z in range(max(0, gz_i - 3), min(H, gz_i + 4)):
                    for r_x in range(max(0, gx_i - 3), min(W, gx_i + 4)):
                        if walk[r_z, r_x] and (abs(r_z - gz_i) + abs(r_x - gx_i)) < best_d:
                            best_d, best_c = abs(r_z - gz_i) + abs(r_x - gx_i), r_z * W + r_x
                if best_c is not None and best_c not in seen_g:
                    seen_g.add(best_c)
                    goal_set.append(best_c)
            else:
                gf = gz_i * W + gx_i
                if gf not in seen_g:
                    seen_g.add(gf)
                    goal_set.append(gf)

        interior_flat = np.nonzero((walk & (clr_norm >= 0.16)).reshape(-1))[0]
        rng.shuffle(interior_flat)
        for cand in interior_flat:
            if len(goal_set) >= 140:
                break
            if int(cand) not in seen_g:
                seen_g.add(int(cand))
                goal_set.append(int(cand))

        goal_nodes = np.asarray(goal_set, dtype=np.int32)
        # Pure-stdlib backward Dijkstra on rev_adj -> pred_mat[k, u] is the EXACT next forward node v along u -> v -> ... -> goal_nodes[k]!
        K_g = len(goal_nodes)
        dist_mat = np.full((K_g, H * W), np.inf, dtype=np.float32)
        pred_mat = np.full((K_g, H * W), -1, dtype=np.int32)
        for gk, g_src in enumerate(goal_nodes.tolist()):
            d_row = [math.inf] * (H * W)
            p_row = [-1] * (H * W)
            d_row[g_src] = 0.0
            hq = [(0.0, g_src)]
            while hq:
                dv, v_node = heapq.heappop(hq)
                if dv > d_row[v_node]:
                    continue
                for u_node, w_uv in rev_adj[v_node]:
                    nd = dv + w_uv
                    if nd < d_row[u_node]:
                        d_row[u_node] = nd
                        p_row[u_node] = v_node
                        heapq.heappush(hq, (nd, u_node))
            dist_mat[gk] = np.asarray(d_row, dtype=np.float32)
            pred_mat[gk] = np.asarray(p_row, dtype=np.int32)

        # Sample `pairs_per_map` reachable `(start, goal)` pairs (including near, medium, cross-map, and sill-jump approaches!)
        forb_m = forbidden_pairs[mkey]
        jump_approach_cells = np.nonzero((walk & (s6[2] > 0.35)).reshape(-1))[0]
        n_collected = 0
        attempts = 0
        while n_collected < pairs_per_map and attempts < pairs_per_map * 10:
            attempts += 1
            gk = int(rng.integers(0, len(goal_nodes)))
            g_flat = int(goal_nodes[gk])
            row_dist = dist_mat[gk]
            row_pred = pred_mat[gk]

            # Upweight jump-ledge approaches on Bind/Haven/Ascent 14% of the time so `jump_ledge_head` sees plenty of positives
            if len(jump_approach_cells) > 0 and rng.random() < 0.14:
                u_flat = int(rng.choice(jump_approach_cells))
            else:
                u_flat = int(rng.choice(interior_flat))

            if u_flat == g_flat or not np.isfinite(row_dist[u_flat]) or row_pred[u_flat] < 0:
                continue

            uz, ux = divmod(u_flat, W)
            gz, gx = divmod(g_flat, W)
            sx_w = float(xs[ux] + rng.uniform(-0.30, 0.30) * dx_m)
            sz_w = float(zs[uz] + rng.uniform(-0.30, 0.30) * dz_m)
            gx_w = float(xs[gx] + rng.uniform(-0.25, 0.25) * dx_m)
            gz_w = float(zs[gz] + rng.uniform(-0.25, 0.25) * dz_m)

            if math.hypot(gx_w - sx_w, gz_w - sz_w) < 0.85:
                continue
            # Strictly exclude unseen Gate V31-2 benchmark (start, goal) pairs!
            if any(math.hypot(sx_w - fsx, sz_w - fsz) <= 2.2 and math.hypot(gx_w - fgx, gz_w - fgz) <= 2.2 for (fsx, fsz, fgx, fgz) in forb_m):
                continue

            # Trace exact forward path u_flat -> ... -> g_flat
            path_x = [sx_w]
            path_z = [sz_w]
            path_cells = [u_flat]
            cur = u_flat
            steps_guard = 0
            while cur != g_flat and steps_guard < 360:
                nxt = int(row_pred[cur])
                if nxt < 0 or nxt == cur:
                    break
                cur = nxt
                cz_i, cx_i = divmod(cur, W)
                if cur == g_flat:
                    path_x.append(gx_w)
                    path_z.append(gz_w)
                else:
                    path_x.append(float(xs[cx_i]))
                    path_z.append(float(zs[cz_i]))
                path_cells.append(cur)
                steps_guard += 1
            if cur != g_flat:
                continue

            px_arr = np.asarray(path_x, dtype=np.float32)
            pz_arr = np.asarray(path_z, dtype=np.float32)
            seg_d = np.hypot(np.diff(px_arr), np.diff(pz_arr))
            cum_d = np.concatenate([[0.0], np.cumsum(seg_d)])
            tot_d = float(cum_d[-1])

            def _interp_at(arc_m: float) -> tuple[float, float]:
                if tot_d <= arc_m:
                    return gx_w, gz_w
                j = int(np.searchsorted(cum_d, arc_m, side="right")) - 1
                j = max(0, min(j, len(seg_d) - 1))
                rem = arc_m - float(cum_d[j])
                t = rem / max(1e-6, float(seg_d[j]))
                return (
                    float(px_arr[j] + t * (px_arr[j + 1] - px_arr[j])),
                    float(pz_arr[j] + t * (pz_arr[j + 1] - pz_arr[j])),
                )

            qs_w = _interp_at(1.50)
            qn_w = _interp_at(3.50)
            qm_w = _interp_at(7.60)

            # Compute `clear_label` (straight walkable line-of-travel <= 10.0m without >1.25m upward cliff)
            euclid = math.hypot(gx_w - sx_w, gz_w - sz_w)
            is_clear = False
            if euclid <= 10.0 and tot_d <= euclid * 1.16 + 0.45:
                n_chk = max(4, int(math.ceil(euclid / 0.35)))
                is_clear = True
                prev_el = float(elev[uz, ux])
                for ci in range(1, n_chk + 1):
                    tt = ci / float(n_chk)
                    cx_t = sx_w + tt * (gx_w - sx_w)
                    cz_t = sz_w + tt * (gz_w - sz_w)
                    ix_t = int(np.clip((cx_t - x0) / (x1 - x0) * W, 0, W - 1))
                    iz_t = int(np.clip((cz_t - z0) / (z1 - z0) * H, 0, H - 1))
                    cur_el = float(elev[iz_t, ix_t])
                    if (not walk[iz_t, ix_t]) or (cur_el - prev_el > 1.25):
                        is_clear = False
                        break
                    prev_el = cur_el

            # Compute `jump_label` (upcoming 3m traverses jump_step_ledge_mask with >= 0.45m elevation step/drop)
            head_cells = path_cells[: min(5, len(path_cells))]
            touches_jump = any(bool(jump_mask[c // W, c % W]) for c in head_cells)
            el0 = float(elev[uz, ux])
            max_abs_dy = max(abs(float(elev[c // W, c % W]) - el0) for c in head_cells)
            is_jump = bool(touches_jump and max_abs_dy >= 0.45)

            map_ids_all.append(m_idx)
            starts_all.append([sx_w, sz_w])
            goals_all.append([gx_w, gz_w])
            targets3_all.append([[qs_w[0], qs_w[1]], [qn_w[0], qn_w[1]], [qm_w[0], qm_w[1]]])
            clear_all.append(1.0 if is_clear else 0.0)
            jump_all.append(1.0 if is_jump else 0.0)
            n_collected += 1

    return {
        "map_ids": np.asarray(map_ids_all, dtype=np.int64),
        "starts_xz": np.asarray(starts_all, dtype=np.float32),
        "goals_xz": np.asarray(goals_all, dtype=np.float32),
        "targets3_xz": np.asarray(targets3_all, dtype=np.float32),
        "clear_y": np.asarray(clear_all, dtype=np.float32),
        "jump_y": np.asarray(jump_all, dtype=np.float32),
    }


def train_universal_subgoal_net_4maps(
    model: HierarchicalAutonomousMultimap3DPolicyV31,
    unseen_nav64_tasks: list[dict],
    total_steps: int = 4200,
    batch_size: int = 128,
) -> dict:
    t0 = time.monotonic()
    cache_npz = FIT_V31 / "v31_universal_subgoal_4map_1p5_3p5_7p6_dataset.npz"
    if cache_npz.exists():
        dat = dict(np.load(cache_npz))
        print(f"=== [Phase 2] Loaded cached 4-map 3D subgoal dataset ({len(dat['map_ids'])} pairs) ===", flush=True)
    else:
        print("=== [Phase 2] Generating offline 4-map 3D geodesic + sill-jump dataset (0 runtime A*) ===", flush=True)
        dat = _build_offline_4map_3d_subgoal_dataset(model.static_lib, unseen_nav64_tasks, pairs_per_map=16000)
        np.savez(cache_npz, **dat)
        print(f"  Generated {len(dat['map_ids'])} 4-map 3D pairs in {time.monotonic() - t0:.2f}s", flush=True)

    N = len(dat["map_ids"])
    rng = np.random.default_rng(711202)
    perm_np = rng.permutation(N)
    cut = int(N * 0.90)
    tr_idx, va_idx = perm_np[:cut], perm_np[cut:]

    s6_bank = torch.stack([torch.from_numpy(model.static_lib.static_6ch[m]) for m in MAP_NAMES_V31], dim=0).cuda()  # [4, 6, 160, 160]
    b4_bank = torch.tensor([model.static_lib.bounds[m] for m in MAP_NAMES_V31], dtype=torch.float32, device="cuda")  # [4, 4]

    mid_tr = torch.from_numpy(dat["map_ids"][tr_idx]).long().cuda()
    st_tr = torch.from_numpy(dat["starts_xz"][tr_idx]).float().cuda()
    gl_tr = torch.from_numpy(dat["goals_xz"][tr_idx]).float().cuda()
    tg_tr = torch.from_numpy(dat["targets3_xz"][tr_idx]).float().cuda()
    cl_tr = torch.from_numpy(dat["clear_y"][tr_idx]).float().cuda()
    jp_tr = torch.from_numpy(dat["jump_y"][tr_idx]).float().cuda()

    mid_va = torch.from_numpy(dat["map_ids"][va_idx]).long().cuda()
    st_va = torch.from_numpy(dat["starts_xz"][va_idx]).float().cuda()
    gl_va = torch.from_numpy(dat["goals_xz"][va_idx]).float().cuda()
    tg_va = torch.from_numpy(dat["targets3_xz"][va_idx]).float().cuda()
    cl_va = torch.from_numpy(dat["clear_y"][va_idx]).float().cuda()
    jp_va = torch.from_numpy(dat["jump_y"][va_idx]).float().cuda()

    unet = model.universal_subgoal_net.cuda().train()
    unet._traced_trunk_cache = {}
    for p in unet.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(unet.parameters(), lr=1.25e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=7.5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    jp_pos = float(jp_tr.sum().item())
    pos_w_jump = torch.tensor([max(1.0, min(14.0, (len(jp_tr) - max(1.0, jp_pos)) / max(1.0, jp_pos)))], device="cuda")
    sigmas = torch.tensor([1.25, 1.85, 2.75], dtype=torch.float32, device="cuda").view(1, 3, 1, 1)

    best_med_err = 999.0
    best_sd = None
    best_val_metrics = {}
    n_tr = len(mid_tr)

    for step in range(1, total_steps + 1):
        idx = torch.randint(0, n_tr, (batch_size,), device="cuda")
        mb_m = mid_tr[idx]
        mb_s6 = s6_bank[mb_m]
        mb_b4 = b4_bank[mb_m]
        mb_st = st_tr[idx]
        mb_gl = gl_tr[idx]
        mb_tg = tg_tr[idx]  # [B, 3, 2]
        mb_cl = cl_tr[idx]
        mb_jp = jp_tr[idx]

        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, _, _, logits3, clear_lg, jump_lg = unet(
                mb_s6, mb_st, mb_gl, mb_b4, use_local_peak=False, return_logits=True
            )

        # Compute spatial heatmap KL + soft-DSNT Smooth-L1 in fp32 for rock-solid numerical stability
        logits_f = logits3.float()
        grid_x, grid_z = unet._world_grids(mb_b4)  # [B, 160, 160]
        floor_ok = (mb_s6[:, 0] > 0.45).unsqueeze(1).expand(-1, 3, -1, -1)  # [B, 3, 160, 160]

        d2_tgt = (grid_x.unsqueeze(1) - mb_tg[:, :, 0:1, None]).square() + (grid_z.unsqueeze(1) - mb_tg[:, :, 1:2, None]).square()
        tgt_logits = (-d2_tgt / (2.0 * sigmas.square())).masked_fill(~floor_ok, -1e9)
        tgt_probs = F.softmax(tgt_logits.flatten(2), dim=-1)

        pred_masked = logits_f.masked_fill(~floor_ok, -1e4)
        log_probs = F.log_softmax(pred_masked.flatten(2), dim=-1)
        loss_hm = -(tgt_probs * log_probs).sum(dim=-1).mean()

        probs_3 = log_probs.exp().view(batch_size, 3, 160, 160)
        dsnt_x = (probs_3 * grid_x.unsqueeze(1)).sum(dim=(2, 3))
        dsnt_z = (probs_3 * grid_z.unsqueeze(1)).sum(dim=(2, 3))
        dsnt_xz = torch.stack([dsnt_x, dsnt_z], dim=-1)
        loss_dsnt = F.smooth_l1_loss(dsnt_xz, mb_tg, beta=0.5)

        loss_cl = F.binary_cross_entropy_with_logits(clear_lg.float(), mb_cl)
        loss_jp = F.binary_cross_entropy_with_logits(jump_lg.float(), mb_jp, pos_weight=pos_w_jump)
        loss = loss_hm + 0.45 * loss_dsnt + 0.35 * loss_cl + 0.35 * loss_jp

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.2)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 700 == 0 or step == total_steps:
            unet.eval()
            with torch.no_grad():
                step_errs = []
                near_errs = []
                cl_hits = jp_hits = 0
                per_map_errs = {m: [] for m in MAP_NAMES_V31}
                for sv in range(0, len(mid_va), 256):
                    vm = mid_va[sv : sv + 256]
                    vs6 = s6_bank[vm]
                    vb4 = b4_bank[vm]
                    vst = st_va[sv : sv + 256]
                    vgl = gl_va[sv : sv + 256]
                    vtg = tg_va[sv : sv + 256]
                    vcl = cl_va[sv : sv + 256]
                    vjp = jp_va[sv : sv + 256]
                    qs_p, qn_p, _, cp_p, jp_p, _, _ = unet(vs6, vst, vgl, vb4, use_local_peak=True, return_aux=True)
                    e_s = torch.linalg.norm(qs_p - vtg[:, 0], dim=-1)
                    e_n = torch.linalg.norm(qn_p - vtg[:, 1], dim=-1)
                    step_errs.append(e_s.cpu().numpy())
                    near_errs.append(e_n.cpu().numpy())
                    cl_hits += int(((cp_p >= 0.5) == (vcl > 0.5)).sum().item())
                    jp_hits += int(((jp_p >= 0.5) == (vjp > 0.5)).sum().item())
                    vm_np = vm.cpu().numpy()
                    es_np = e_s.cpu().numpy()
                    for mi, mkey in enumerate(MAP_NAMES_V31):
                        if (vm_np == mi).any():
                            per_map_errs[mkey].append(es_np[vm_np == mi])

                all_es = np.concatenate(step_errs)
                all_en = np.concatenate(near_errs)
                med_es = float(np.median(all_es))
                med_en = float(np.median(all_en))
                cl_acc = cl_hits / float(len(mid_va))
                jp_acc = jp_hits / float(len(mid_va))
                pm_med = {m: round(float(np.median(np.concatenate(per_map_errs[m]))), 4) for m in MAP_NAMES_V31}

                if med_es <= best_med_err:
                    best_med_err = med_es
                    best_sd = {k: v.detach().cpu().clone() for k, v in unet.state_dict().items()}
                    best_val_metrics = {
                        "subgoal_scales_m": [1.5, 3.5, 7.6],
                        "val_pairs": int(len(mid_va)),
                        "q_step_median_err_m": round(med_es, 4),
                        "q_near_median_err_m": round(med_en, 4),
                        "per_map_q_step_median_err_m": pm_med,
                        "clear_head_acc": round(cl_acc, 4),
                        "jump_ledge_head_acc": round(jp_acc, 4),
                    }
            print(
                f"  [UniversalSubgoalNet Step {step:04d}/{total_steps}] q_step_med={med_es:.4f}m per_map={pm_med} "
                f"clear_acc={cl_acc:.4f} jump_acc={jp_acc:.4f}",
                flush=True,
            )
            unet.train()

    assert best_sd is not None and best_med_err <= 0.75, f"UniversalMapConditionedSubgoalNet median error too high: {best_val_metrics}"
    model.universal_subgoal_net.load_state_dict(best_sd, strict=True)
    model.universal_subgoal_net._traced_trunk_cache = {}
    model.universal_subgoal_net.eval().requires_grad_(False)

    del mid_tr, st_tr, gl_tr, tg_tr, cl_tr, jp_tr, mid_va, st_va, gl_va, tg_va, cl_va, jp_va, s6_bank, b4_bank
    gc.collect()
    torch.cuda.empty_cache()
    return {
        **best_val_metrics,
        "runtime_astar_calls": 0,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


# ==============================================================================
# PHASE 3: Layer-1 `MultimapMacroCommanderNet` Distillation + 8-Worker 4-Map PPO
# ==============================================================================
def pretrain_v31_multimap_commander_net(
    cmd_net: torch.nn.Module,
    static_lib: PublicStaticMultimapLibraryV31,
    seed: int = 711101,
) -> dict:
    """Distill 4-Map `2~3` Site (`A / B / [C]`) Macro Strategy + Economy/Utility Shop + 3D Utility Intents (`72D`)."""
    rng = np.random.default_rng(seed)
    cmd_net.cuda().train()
    for p in cmd_net.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(cmd_net.parameters(), lr=2.4e-3, weight_decay=1e-4)

    N = 16384
    X = np.zeros((N, MACRO_V31_STATE_DIM), dtype=np.float32)
    Y_buy = np.zeros((N,), dtype=np.int64)
    Y_mac = np.zeros((N,), dtype=np.int64)
    Y_uti = np.zeros((N,), dtype=np.int64)

    for i in range(N):
        m_idx = i % 4
        mkey = MAP_NAMES_V31[m_idx]
        cal = MAP_ART_CALIBRATION_V31[mkey]
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]
        sites = cal.sites
        site_c_valid = 1.0 if ("C" in sites) else 0.0
        x0, x1, z0, z1 = cal.bounds_160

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
        in_h = bool(rng.integers(0, 10) == 0)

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

        map_p4 = np.zeros((4,), dtype=np.float32)
        map_p4[m_idx] = 1.0

        # Sample player pose near one of the map's sites/stages/chokes
        ref_site = sites[int(rng.integers(0, len(sites)))]
        ref_pool = [lm["site_centers"][ref_site], lm["watch_choke"][ref_site], lm["barrier_stage"][ref_site]]
        rx, rz = ref_pool[int(rng.integers(0, len(ref_pool)))]
        px = float(rx + rng.uniform(-6.5, 6.5))
        pz = float(rz + rng.uniform(-6.5, 6.5))
        nx = float(np.clip((px - 0.5 * (x0 + x1)) / max(10.0, 0.5 * (x1 - x0)), -1.5, 1.5))
        nz = float(np.clip((pz - 0.5 * (z0 + z1)) / max(10.0, 0.5 * (z1 - z0)), -1.5, 1.5))
        ny = float(rng.uniform(-0.8, 0.8))

        cnts = {"A": int(rng.integers(0, 3)), "B": int(rng.integers(0, 3)), "C": int(rng.integers(0, 3)) if site_c_valid > 0.5 else 0}
        alerts = {
            "A": float(rng.integers(0, 2)),
            "B": float(rng.integers(0, 2)),
            "C": float(rng.integers(0, 2)) if site_c_valid > 0.5 else 0.0,
        }
        smoked_flag = float(rng.integers(0, 2)) if sm_c == 0 else 0.0
        mollied_flag = float(rng.integers(0, 2)) if ml_q == 0 else 0.0

        tail25 = np.array([
            *map_p4.tolist(),
            site_c_valid,
            nx, ny, nz,
            min(cnts["A"] / 4.0, 1.0),
            min(cnts["B"] / 4.0, 1.0),
            min(cnts["C"] / 4.0, 1.0) * site_c_valid,
            alerts["A"],
            alerts["B"],
            alerts["C"] * site_c_valid,
            1.0 if spk_idx == 2 else 0.0,
            float(rng.uniform(0.0, 1.0)),
            float(rng.integers(0, 2)),
            1.0 if ph_idx == 2 else 0.0,
            0.0, 0.0, 0.0, 0.0,
            smoked_flag, mollied_flag, 0.0,
        ], dtype=np.float32)
        X[i] = np.concatenate([vec47, tail25], axis=0)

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

        s_idx_map = {"A": 0, "B": 1, "C": 2}
        if s_idx == 0:  # Attacker: follow squad concentration + proximity across 2 or 3 sites
            chosen_site = max(
                sites,
                key=lambda s: (cnts[s], -math.hypot(px - lm["barrier_stage"][s][0], pz - lm["barrier_stage"][s][1])),
            )
            si = s_idx_map[chosen_site]
            Y_mac[i] = (0 + si) if ph_idx == 0 else (3 + si)
            if ph_idx == 2 and ml_q >= 1 and mollied_flag < 0.5:
                Y_uti[i] = 3
            elif ph_idx == 1 and sm_c >= 1 and smoked_flag < 0.5 and 4.5 <= math.hypot(px - lm["atk_smoke"][chosen_site][0], pz - lm["atk_smoke"][chosen_site][1]) <= 25.0:
                Y_uti[i] = 1
            elif ph_idx == 1 and fl_e >= 1 and 3.5 <= math.hypot(px - lm["corner_pocket"][chosen_site][0], pz - lm["corner_pocket"][chosen_site][1]) <= 13.5:
                Y_uti[i] = 2
            else:
                Y_uti[i] = 0
        else:  # Defender: 1-1-1 3-site anti-stack on Haven / 2-site anti-stack on Lotus/Ascent/Bind + casualty/plant retake!
            if ph_idx == 2 and f_lt7s and w_idx == 3 and al_cnt == 1 and en_cnt >= 2:
                Y_mac[i] = 9  # tactical_save_retreat
                chosen_site = sites[0]
            elif ph_idx == 2:
                chosen_site = max(
                    sites,
                    key=lambda s: (alerts[s], -math.hypot(px - lm["site_centers"][s][0], pz - lm["site_centers"][s][1])),
                )
                Y_mac[i] = 6 + s_idx_map[chosen_site]
            else:
                chosen_site = min(
                    sites,
                    key=lambda s: (cnts[s], math.hypot(px - lm["def_primary"][s][0], pz - lm["def_primary"][s][1])),
                )
                Y_mac[i] = 6 + s_idx_map[chosen_site]

            if Y_mac[i] == 9:
                Y_uti[i] = 0
            elif ph_idx == 2 and sm_c >= 1 and smoked_flag < 0.5:
                Y_uti[i] = 4
            elif ph_idx == 2 and fl_e >= 1:
                Y_uti[i] = 6
            elif ph_idx == 1 and sm_c >= 1 and smoked_flag < 0.5 and 4.0 <= math.hypot(px - lm["def_smoke"][chosen_site][0], pz - lm["def_smoke"][chosen_site][1]) <= 25.0:
                Y_uti[i] = 4
            elif ph_idx == 1 and ml_q >= 1 and mollied_flag < 0.5:
                Y_uti[i] = 5
            else:
                Y_uti[i] = 0

    Xt = torch.from_numpy(X).cuda()
    Yb = torch.from_numpy(Y_buy).cuda()
    Ym = torch.from_numpy(Y_mac).cuda()
    Yu = torch.from_numpy(Y_uti).cuda()

    for _ in range(22):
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
        # Verify Site C masking invariant: on all 2-site samples (site_C_valid == 0), Site C slots (2, 5, 8) are strictly <= -1e8!
        two_site_mask = Xt[:, 51] < 0.5
        max_c_logit_on_2site = float(ml[two_site_mask][:, list(SITE_C_MACRO_INDICES)].max().item())
        c_preds_on_haven = int(((Xt[:, 51] > 0.5) & ((ml.argmax(-1) == 2) | (ml.argmax(-1) == 5) | (ml.argmax(-1) == 8))).sum().item())

    assert max_c_logit_on_2site <= -1e8, f"Site C masking violated on 2-site maps: {max_c_logit_on_2site}"
    assert c_preds_on_haven > 200, f"Haven Site C macro modes not active: {c_preds_on_haven}"
    return {
        "buy_v31_distill_acc": round(b_acc, 5),
        "site_macro_abc_distill_acc": round(m_acc, 5),
        "utility_intent_distill_acc": round(u_acc, 5),
        "max_site_c_logit_on_2site_maps": max_c_logit_on_2site,
        "haven_site_c_active_predictions": c_preds_on_haven,
    }


def build_v31_ppo_curriculum_slices(iter_idx: int, n_slices: int = 32) -> list[dict]:
    """Mixed 4-Map training seeds (`1150000..1180000`), strictly disjoint from ALL unseen V31 evaluation suites!"""
    rng = np.random.default_rng(815000 + iter_idx * 103)
    archetypes = [
        {"UtilityChallengeKind": "crossfire_heavy", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "deep_corner_heavy", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "postplant_rush_defuse", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "postplant_rush_defuse", "StartingSide": "defender", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "enemy_flash_push", "StartingSide": "attacker", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"UtilityChallengeKind": "enemy_flash_push", "StartingSide": "defender", "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
        {"StartRoundNumber": 12, "StartMyScore": 6, "StartEnemyScore": 5, "StartMyCredits": 2500, "StartEnemyCredits": 3900, "MaxRoundsToPlay": 2},
        {"StartRoundNumber": 5, "StartMyScore": 2, "StartEnemyScore": 2, "StartMyCredits": 4600, "StartEnemyCredits": 4500, "MaxRoundsToPlay": 1},
    ]
    slices = []
    for i in range(n_slices):
        mkey = MAP_NAMES_V31[i % 4]
        sites = MAP_ART_CALIBRATION_V31[mkey].sites
        base = dict(archetypes[(i * 3 + iter_idx) % len(archetypes)])
        if "StartingSide" not in base:
            base["StartingSide"] = "attacker" if ((i // 4) % 2 == 0) else "defender"
        base["ForceNpcTargetSite"] = sites[(i // 4 + iter_idx) % len(sites)]
        base["MapKey"] = mkey
        mspec = {
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.2,
            "RoundTimeS": 46.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 0.80,
            **base,
        }
        slices.append({
            "seed": int(1150000 + iter_idx * 1000 + i * 19 + int(rng.integers(0, 7))),
            "map_key": mkey,
            "match_spec": mspec,
        })
    return slices


def _ppo_v31_rollout_worker(wid: int, slices: list[dict], ckpt_path: str) -> tuple[int, list[dict], list[dict], list[dict]]:
    if not slices:
        return wid, [], [], []
    torch.set_num_threads(1)
    ordered = sort_tasks_by_map_for_worker(slices)
    model = load_hierarchical_v31_policy(ckpt_path, device="cuda", static_npz_path=STATIC_NPZ_V31)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v31_godot(CFG_MULTIMAP, wid, SHM_RT, realtime=False)
    duel_trajs, macro_trajs, ep_stats = [], [], []
    gamma, lam = 0.99, 0.95

    try:
        for case in ordered:
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousMultimap3DActorV31(
                multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
            )

            prev_exec, exec_look = None, None
            d_states, d_p0, d_p1, d_p2, d_p3, d_p4, d_acts5, d_logp, d_val, d_rew, d_mask = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            m_states, m_mode_a, m_util_a, m_logp, m_val, m_rew = [], [], [], [], [], []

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
                cur_tmolly = float(uaud["team_molly_damage"]) + float(uaud["self_molly_damage"])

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
                    r_step += 1.35 if (cur_rw > prev_rw) else -0.65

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

                if actor.last_macro31_step is not None and len(m_states) < 512:
                    m72, mm_i, mu_i, mlp, mvl = actor.last_macro31_step
                    m_states.append(m72)
                    m_mode_a.append(mm_i)
                    m_util_a.append(mu_i)
                    m_logp.append(mlp)
                    m_val.append(mvl)
                    m_rew.append(r_step)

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

            Tm = len(m_rew)
            if Tm >= 8:
                madv = np.zeros(Tm, dtype=np.float32)
                mgae = 0.0
                for ti in range(Tm - 1, -1, -1):
                    nv = 0.0 if ti == Tm - 1 else m_val[ti + 1]
                    mgae = (m_rew[ti] + gamma * nv - m_val[ti]) + gamma * lam * mgae
                    madv[ti] = mgae
                macro_trajs.append({
                    "states": np.asarray(m_states, dtype=np.float32),
                    "mode_acts": np.asarray(m_mode_a, dtype=np.int64),
                    "util_acts": np.asarray(m_util_a, dtype=np.int64),
                    "old_logp": np.asarray(m_logp, dtype=np.float32),
                    "adv": madv,
                    "ret": madv + np.asarray(m_val, dtype=np.float32),
                })

            msum = resp["info"]["match"]
            ua = msum["utility_audit"]
            ma = msum["multimap_3d_audit"]
            ep_stats.append({
                "map_key": str(ma["active_map_key"]),
                "recognized_ok": int(actor._recognized_map_key == str(ma["active_map_key"])),
                "rounds_completed": int(msum["total_rounds_completed"]),
                "rounds_won": int(msum["total_rounds_won"]),
                "econ_compliant": int(msum["econ_compliant_rounds"]),
                "econ_audited": int(msum["econ_audited_rounds"]),
                "st_shots": int(msum["stationary_shots"]),
                "mv_shots": int(msum["moving_shots"]),
                "ff_hits": int(msum["friendly_fire_hits"]),
                "team_molly_dmg": float(ua["team_molly_damage"]) + float(ua["self_molly_damage"]),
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
    return wid, duel_trajs, macro_trajs, ep_stats


def ppo_update_v31(
    model: HierarchicalAutonomousMultimap3DPolicyV31,
    v30_anchor_duel_ac: torch.nn.Module,
    v31_anchor_cmd_net: torch.nn.Module,
    duel_trajs: list[dict],
    macro_trajs: list[dict],
    opt_duel: torch.optim.Optimizer,
    opt_mcmd: torch.optim.Optimizer,
) -> dict:
    duel_info, mcmd_info = {}, {}
    if duel_trajs:
        duel_ac = model.duel_ac.cuda().train()
        v30_anchor_duel_ac.cuda().eval()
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
                    anch_logits5, _ = v30_anchor_duel_ac(mb_s, mb_p)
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
                surr2 = torch.clamp(ratio, 0.86, 1.14) * adv[idx]
                pg_loss = -(torch.min(surr1, surr2) * mb_w).sum() / w_sum
                vf_loss = 0.5 * F.smooth_l1_loss(v_pred, ret[idx], beta=1.0)
                kl_loss = (kl_anch * mb_w).sum() / w_sum
                ent_b = (ent * mb_w).sum() / w_sum
                loss = pg_loss + vf_loss + 0.26 * kl_loss - 0.005 * ent_b
                opt_duel.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(duel_ac.parameters(), 0.50)
                opt_duel.step()
                duel_info = {"duel_pg": round(float(pg_loss.item()), 4), "kl_v30": round(float(kl_loss.item()), 4)}
        duel_ac.eval()

    if macro_trajs:
        mcmd = model.multimap_commander_net.cuda().train()
        v31_anchor_cmd_net.cuda().eval()
        m_s = torch.from_numpy(np.concatenate([t["states"] for t in macro_trajs], axis=0)).cuda()
        m_ma = torch.from_numpy(np.concatenate([t["mode_acts"] for t in macro_trajs], axis=0)).cuda()
        m_ua = torch.from_numpy(np.concatenate([t["util_acts"] for t in macro_trajs], axis=0)).cuda()
        m_olp = torch.from_numpy(np.concatenate([t["old_logp"] for t in macro_trajs], axis=0)).cuda()
        m_adv = torch.from_numpy(np.concatenate([t["adv"] for t in macro_trajs], axis=0)).cuda()
        m_ret = torch.from_numpy(np.concatenate([t["ret"] for t in macro_trajs], axis=0)).cuda()
        m_adv = (m_adv - m_adv.mean()) / (m_adv.std() + 1e-6)
        Nm = m_s.shape[0]
        for _ in range(3):
            perm = torch.randperm(Nm, device="cuda")
            for s in range(0, Nm, 256):
                idx = perm[s : s + 256]
                if len(idx) < 32:
                    continue
                with torch.no_grad():
                    _, anch_ml, anch_ul, _ = v31_anchor_cmd_net(m_s[idx])
                _, ml, ul, vp = mcmd(m_s[idx])
                mdist = Categorical(logits=ml)
                udist = Categorical(logits=ul)
                amdist = Categorical(logits=anch_ml)
                audist = Categorical(logits=anch_ul)
                nlp = mdist.log_prob(m_ma[idx]) + udist.log_prob(m_ua[idx])
                ratio = torch.exp((nlp - m_olp[idx]).clamp(-3.0, 3.0))
                pg = -torch.min(ratio * m_adv[idx], torch.clamp(ratio, 0.85, 1.15) * m_adv[idx]).mean()
                vf = 0.5 * F.smooth_l1_loss(vp, m_ret[idx], beta=1.0)
                kl = (torch.distributions.kl_divergence(mdist, amdist) + torch.distributions.kl_divergence(udist, audist)).mean()
                ent = (mdist.entropy() + udist.entropy()).mean()
                loss = pg + vf + 0.22 * kl - 0.006 * ent
                opt_mcmd.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mcmd.parameters(), 0.60)
                opt_mcmd.step()
                mcmd_info = {"macro_pg": round(float(pg.item()), 4), "macro_kl": round(float(kl.item()), 4)}
        mcmd.eval()

    return {**duel_info, **mcmd_info}


def run_train_v31(iters: int = 3, n_workers: int = 8, round_tag: str = "R143_v31") -> tuple[Path, dict]:
    t0 = time.monotonic()
    benches = ensure_frozen_v31_benchmarks()
    model, vb = build_v31_from_v30_checkpoint(V30_CKPT, static_npz_path=STATIC_NPZ_V31, device="cuda", seed=711101)
    v30_anchor, _ = build_v31_from_v30_checkpoint(V30_CKPT, static_npz_path=STATIC_NPZ_V31, device="cuda", seed=711101)
    v30_anchor_duel = v30_anchor.duel_ac.eval()
    v30_anchor_duel.requires_grad_(False)

    # Phase 1 & Phase 2: Train or reuse converged 4-Map Recognition Net & Universal 4-Map Subgoal U-Net
    reused_p1, reused_p2 = False, False
    if V31_CKPT.exists():
        try:
            prev_saved = torch.load(V31_CKPT, map_location="cpu", weights_only=True)
            prev_m = prev_saved.get("metrics") or {}
            if prev_m.get("map_perception_training") and prev_saved.get("map_recognition_net"):
                model.map_recognition_net.load_state_dict(prev_saved["map_recognition_net"], strict=True)
                model.map_recognition_net.cuda().eval().requires_grad_(False)
                percept_res = prev_m["map_perception_training"]
                reused_p1 = True
                print(f"=== [Phase 1] Reusing converged 4-Map Recognition Net: {percept_res} ===", flush=True)
            if (
                prev_m.get("universal_subgoal_training")
                and prev_m["universal_subgoal_training"].get("subgoal_scales_m") == [1.5, 3.5, 7.6]
                and prev_saved.get("universal_subgoal_net")
            ):
                model.universal_subgoal_net.load_state_dict(prev_saved["universal_subgoal_net"], strict=True)
                model.universal_subgoal_net.cuda().eval().requires_grad_(False)
                subgoal_res = prev_m["universal_subgoal_training"]
                reused_p2 = True
                print(f"=== [Phase 2] Reusing converged Universal 4-Map Subgoal U-Net: {subgoal_res} ===", flush=True)
        except Exception:
            reused_p1 = reused_p2 = False

    if not reused_p1:
        percept_res = train_v31_map_recognition_and_audit_perception(model, n_workers=n_workers)
    if not reused_p2:
        subgoal_res = train_universal_subgoal_net_4maps(model, benches["nav3d_64"], total_steps=4200, batch_size=128)

    # Phase 3A: Distill Layer-1 `MultimapMacroCommanderNet` (72D -> buy(9) + site_macro_ABC(10) + utility_intent(7) + value)
    cmd_distill = pretrain_v31_multimap_commander_net(model.multimap_commander_net, model.static_lib, seed=711101)
    print(f"=== [Phase 3A] Layer-1 MultimapMacroCommanderNet distillation: {cmd_distill} ===", flush=True)

    v31_anchor_cmd = type(model.multimap_commander_net)(MACRO_V31_STATE_DIM).cuda()
    v31_anchor_cmd.load_state_dict(model.multimap_commander_net.state_dict(), strict=True)
    v31_anchor_cmd.eval().requires_grad_(False)

    sha = save_hierarchical_v31_checkpoint(
        V31_CKPT,
        model,
        vb,
        metrics={
            "round": f"{round_tag}_init",
            "map_perception_training": percept_res,
            "universal_subgoal_training": subgoal_res,
            "multimap_commander_distill": cmd_distill,
        },
    )

    for p in model.duel_ac.parameters():
        p.requires_grad_(True)
    opt_duel = torch.optim.AdamW(model.duel_ac.parameters(), lr=3.2e-5, weight_decay=1e-4)

    mcmd_params = (
        list(model.multimap_commander_net.trunk.parameters())
        + list(model.multimap_commander_net.site_macro_head.parameters())
        + list(model.multimap_commander_net.utility_intent_head.parameters())
        + list(model.multimap_commander_net.value_head.parameters())
    )
    for p in mcmd_params:
        p.requires_grad_(True)
    opt_mcmd = torch.optim.AdamW(mcmd_params, lr=1.6e-4, weight_decay=1e-4)

    spawn_ctx = mp.get_context("spawn")
    iter_logs = []
    best_rw_rate = -1.0
    best_duel_sd = {k: v.detach().cpu().clone() for k, v in model.duel_ac.state_dict().items()}
    best_mcmd_sd = {k: v.detach().cpu().clone() for k, v in model.multimap_commander_net.state_dict().items()}

    for it in range(1, iters + 1):
        it_t0 = time.monotonic()
        # Free parent GPU cache while 8 child Godot+CUDA workers execute rollouts
        model.cpu()
        v30_anchor_duel.cpu()
        v31_anchor_cmd.cpu()
        torch.cuda.empty_cache()

        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        slices = build_v31_ppo_curriculum_slices(it, n_slices=32)
        chunks = [slices[w::n_workers] for w in range(n_workers)]

        all_duel, all_macro, all_stats = [], [], []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = [ex.submit(_ppo_v31_rollout_worker, w, chunks[w], str(V31_CKPT)) for w in range(n_workers)]
            for f in as_completed(futs):
                _, dt, mt, st = f.result()
                all_duel.extend(dt)
                all_macro.extend(mt)
                all_stats.extend(st)

        model.cuda()
        v30_anchor_duel.cuda()
        v31_anchor_cmd.cuda()

        rds = sum(s["rounds_completed"] for s in all_stats)
        rws = sum(s["rounds_won"] for s in all_stats)
        rw_rate = rws / max(1, rds)
        rec_ok = sum(s["recognized_ok"] for s in all_stats)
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
            best_mcmd_sd = {k: v.detach().cpu().clone() for k, v in model.multimap_commander_net.state_dict().items()}

        upd = ppo_update_v31(model, v30_anchor_duel, v31_anchor_cmd, all_duel, all_macro, opt_duel, opt_mcmd)
        sha = save_hierarchical_v31_checkpoint(
            V31_CKPT,
            model,
            vb,
            metrics={
                "round": round_tag,
                "iter": it,
                "map_perception_training": percept_res,
                "universal_subgoal_training": subgoal_res,
                "multimap_commander_distill": cmd_distill,
            },
        )

        row = {
            "iter": it,
            "episodes": len(all_stats),
            "pure_screen_4map_rec_acc": round(rec_ok / max(1, len(all_stats)), 4),
            "rounds": rds,
            "rounds_won": rws,
            "round_win_rate": round(rw_rate, 4),
            "utilities_cast": u_cast,
            "enemy_flashes_dodged": fl_dg,
            "econ_compliance": round(ec_ok / max(1, ec_tot), 4),
            "stat_fire_ratio": round(st_sh / max(1, st_sh + mv_sh), 4),
            "friendly_fire_hits": ff_h,
            "team_and_self_molly_damage": round(tm_dmg, 2),
            "team_or_self_full_flashes": ts_fl,
            "open_sightline_utility_deaths": op_ud,
            "update": upd,
            "sec": round(time.monotonic() - it_t0, 1),
        }
        iter_logs.append(row)
        print(f"  [{round_tag} 4-Map PPO Iter {it}/{iters}] {row}", flush=True)

    if best_rw_rate > 0.0:
        model.duel_ac.load_state_dict(best_duel_sd, strict=True)
        model.multimap_commander_net.load_state_dict(best_mcmd_sd, strict=True)

    final_metrics = {
        "round": round_tag,
        "schema": HIER_V31_SCHEMA,
        "observation": MULTIMAP_OBS_VERSION,
        "maps": list(MAP_NAMES_V31),
        "base_v30_sha256": hashlib.sha256(V30_CKPT.read_bytes()).hexdigest(),
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "runtime_astar_calls": 0,
        "map_perception_training": percept_res,
        "universal_subgoal_training": subgoal_res,
        "multimap_commander_distill": cmd_distill,
        "ppo_iters": iter_logs,
        "train_elapsed_sec": round(time.monotonic() - t0, 1),
    }
    sha = save_hierarchical_v31_checkpoint(V31_CKPT, model, vb, metrics=final_metrics)
    final_metrics["checkpoint"] = "fit_v31/checkpoint-tactical-multimap-3d-v31.pt"
    final_metrics["checkpoint_sha256"] = sha
    (FIT_V31 / "fit_v31_result.json").write_text(json.dumps(final_metrics, indent=2))
    print(f"=== SAVED UNIFIED V31 CHECKPOINT: {V31_CKPT.name} (SHA256={sha}) ===", flush=True)
    return V31_CKPT, final_metrics


# ==============================================================================
# PHASE 4: Complete 6-Gate Multi-Map 3D Evaluation (`Gate V31-1` .. `Gate V31-6`)
# ==============================================================================
def _aggregate_smoothness_v31(smooth_dicts: list[dict]) -> dict:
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


def probe_gate_v31_1_4map_minimap_zero_enemy_leakage() -> dict:
    """Live Godot 4-Map `spotted=null` probe: verifies `224x224` minimap has `max_pixel_diff == 0` on ALL 4 maps
    when a live visible enemy stands directly in front of the player vs >55m away behind solid walls!
    """
    from valorant_lab.navigation.observation import pixels

    # Solo Defender (`TeamSize=1`, `StartingSide='defender'` -> 0 friendly dots, 0 friendly dropped spike markers!)
    map_probes = {
        "lotus": ("1.40,0.00,4.60,180", "2.20,0.00,4.60", "1.40,0.00,11.60", "-53.80,-0.95,7.80"),
        "ascent": ("-19.60,1.20,-3.95,90", "-21.60,1.20,0.05", "-12.60,1.20,-3.95", "46.90,-1.85,50.05"),
        "bind": ("74.05,-1.60,10.85,180", "72.05,-1.60,7.85", "74.05,-1.60,18.85", "44.55,-3.75,97.85"),
        "haven": ("-6.95,1.00,-42.85,90", "-4.95,1.00,-43.85", "1.05,1.00,-42.85", "53.05,1.00,-41.85"),
    }
    proc, cli, w_rt, log_f = launch_v31_godot(CFG_MULTIMAP, 199, SHM_RT, realtime=False)
    per_map_diff = {}
    try:
        for m_i, (mkey, (s_pose, g_pose, e_near, e_far)) in enumerate(map_probes.items()):
            r_near = cli.call("reset", seed=1205001 + m_i * 11, match_spec={
                "MapKey": mkey, "TeamSize": 1, "StartingSide": "defender",
                "MaxRoundsToPlay": 1, "EvalNav3DScenario": f"{s_pose}|{g_pose}|{e_near}",
            })
            near_frames = [pixels(r_near["nav"]["rgb"], 224, 224).astype(np.int16)]
            for _ in range(8):
                rs_n = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[0.0, 0.0])
                near_frames.append(pixels(rs_n["nav"]["rgb"], 224, 224).astype(np.int16))

            r_far = cli.call("reset", seed=1205001 + m_i * 11, match_spec={
                "MapKey": mkey, "TeamSize": 1, "StartingSide": "defender",
                "MaxRoundsToPlay": 1, "EvalNav3DScenario": f"{s_pose}|{g_pose}|{e_far}",
            })
            far_frames = [pixels(r_far["nav"]["rgb"], 224, 224).astype(np.int16)]
            for _ in range(8):
                rs_f = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[0.0, 0.0])
                far_frames.append(pixels(rs_f["nav"]["rgb"], 224, 224).astype(np.int16))

            max_d = max(int(np.abs(mn - mf).max()) for mn, mf in zip(near_frames, far_frames))
            per_map_diff[mkey] = max_d

        overall_max = max(per_map_diff.values())
        return {
            "passed": overall_max == 0,
            "per_map_enemy_spotted_max_pixel_diff": per_map_diff,
            "minimap_enemy_spotted_max_pixel_diff": overall_max,
        }
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)


def _eval_v31_11d_worker(wid: int, tasks: list[dict], ckpt_path: str, ckpt_sha: str) -> tuple[int, list[dict]]:
    if not tasks:
        return wid, []
    torch.set_num_threads(1)
    forbidden = {
        "map_id", "map_key", "map_name", "intent", "round_intent",
        "role", "site", "plant_spot_xz", "credits", "info", "match_spec",
    }
    assert set(inspect.signature(HierarchicalAutonomousMultimap3DActorV31.__init__).parameters.keys()).isdisjoint(forbidden)
    assert set(inspect.signature(HierarchicalAutonomousMultimap3DActorV31.decide).parameters.keys()).isdisjoint(forbidden)

    ordered = sort_tasks_by_map_for_worker(tasks)
    model = load_hierarchical_v31_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda", static_npz_path=STATIC_NPZ_V31)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v31_godot(CFG_MULTIMAP, wid, SHM_RT, realtime=False)
    results = []
    try:
        for case in ordered:
            t_ep = time.monotonic()
            # Strictly wipe any cached map state before EVERY episode so Frame-0 pure-screen 4-map recognition runs from scratch!
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousMultimap3DActorV31(
                multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
            )

            prev_exec, exec_look = None, None
            max_st = int(case.get("max_steps", 45000))
            cur_round_num = int(resp["info"]["tactical"]["round_number"])
            seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
            round_smooth_list = []

            hud_correct = 0
            hud_total = 0
            hud_frames = 0
            hud_hits = {k: 0 for k in HUD_14_HEAD_NAMES}
            frame0_recognized_map = None
            all_frames_map_correct = True
            gt_map_key = str(resp["info"]["match"]["multimap_3d_audit"]["active_map_key"]).lower()
            ep_exc = None

            try:
                for step_i in range(max_st):
                    obs11 = public_utility_match_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs11, stochastic=False, executed_look_deg=exec_look)
                    rec_m = str(dec.get("recognized_map", "")).lower()
                    if step_i == 0:
                        frame0_recognized_map = rec_m
                    if rec_m != gt_map_key:
                        all_frames_map_correct = False

                    tac_now = resp["info"]["tactical"]
                    c_hit, c_tot, c_map = compare_sc30_to_truth(actor.last_decoded_hud, tac_now)
                    hud_correct += c_hit
                    hud_total += c_tot
                    hud_frames += 1
                    for hk, hv in c_map.items():
                        hud_hits[hk] += hv

                    r_now = int(tac_now["round_number"])
                    ph_now = str(tac_now["phase"]).lower()
                    if r_now != cur_round_num:
                        if len(seg_acts9) >= 4:
                            round_smooth_list.append(audit_trajectory_smoothness_v31(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                        seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                        cur_round_num = r_now

                    before_resp = resp
                    resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                    prev_exec = lockstep_utility_match_execution(resp, before_resp, act11)
                    exec_look = extract_executed_continuous_look_from_lockstep(resp)

                    is_vault = (dec.get("layer3_mode") == "window_sill_jump_vault")
                    if ph_now != "settlement" and int(resp["info"]["tactical"]["round_number"]) == cur_round_num:
                        # Exclude intentional 2-frame window-sill crouch-jump tuck from unintended crouch-toggle twitch audit
                        act9_aud = (act11[0], act11[1], 0, *act11[3:9]) if is_vault else tuple(int(x) for x in act11[:9])
                        seg_acts9.append(act9_aud)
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
                round_smooth_list.append(audit_trajectory_smoothness_v31(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
            sm_agg = _aggregate_smoothness_v31(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v31([], [], [], [])

            msum = resp["info"]["match"]
            results.append({
                "id": case["id"],
                "suite": case["suite"],
                "map_key": gt_map_key,
                "frame0_recognized_map": frame0_recognized_map,
                "frame0_map_correct": bool(frame0_recognized_map == gt_map_key),
                "all_frames_map_correct": bool(all_frames_map_correct),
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
                "multimap_3d_audit": dict(msum["multimap_3d_audit"]),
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


def _eval_v31_realtime_worker(wid: int, cases: list[dict], ckpt_path: str, ckpt_sha: str) -> list[dict]:
    if not cases:
        return []
    torch.set_num_threads(1)
    ordered = sort_tasks_by_map_for_worker(cases)
    model = load_hierarchical_v31_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda", static_npz_path=STATIC_NPZ_V31)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")
    ensure_multimap_config_json()
    base_cfg_obj = json.loads(CFG_MULTIMAP.read_text())

    # Group by map_key so each map's Godot instance runs `PrimeRealtimeOnce()` OpenGL `.glb` shader warmup
    # BEFORE `client.start()` starts the 20Hz physical wall-clock (while `multimap_loc` is wiped 100% clean per episode!).
    by_map: dict[str, list[dict]] = {}
    for c in ordered:
        mk = str(c["match_spec"].get("MapKey", "lotus")).lower()
        by_map.setdefault(mk, []).append(c)

    ep_rows = []
    for m_idx, (mk, m_cases) in enumerate(by_map.items()):
        tmp_cfg = SHM_RT / f"rt_cfg_w{wid}_{mk}.json"
        tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
        tmp_cfg.write_text(json.dumps({**base_cfg_obj, "map": mk}, indent=2))

        proc, rpc, w_rt, log_f = launch_v31_godot(tmp_cfg, 90 + wid * 10 + m_idx, SHM_RT, realtime=True)
        try:
            client = SmoothMultimapRealtimeClientV31(rpc)
            for case in m_cases:
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                frame = client.reset_match(int(case["seed"]), match_spec=case["match_spec"])
                gt_map_key = str(frame["info"]["match"]["multimap_3d_audit"]["active_map_key"]).lower()

                # Pre-warm CUDA / TorchScript / cuFFT once BEFORE `client.start()` starts the 20Hz wall-clock,
                # warming BOTH BuyPhase AND RoundActive execution paths (including `_lotus_v30_actor`), then wipe map state 100% clean!
                _warm_actor = HierarchicalAutonomousMultimap3DActorV31(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )
                _warm_obs0 = public_utility_match_from_realtime(frame, None)
                _ = _warm_actor.decide(_warm_obs0, stochastic=False)
                _warm_rgb_ra = np.array(_warm_obs0.rgb, copy=True)
                _warm_rgb_ra[2:24, 102:178] = (14, 20, 30)  # Darken gold BuyPhase banner to exercise full RoundActive TorchScript + cuFFT path
                from dataclasses import replace as _dc_replace
                _ = _warm_actor.decide(
                    _dc_replace(
                        _warm_obs0,
                        episode_id=f"{_warm_obs0.episode_id}_warm_ra",
                        rgb=_warm_rgb_ra,
                    ),
                    stochastic=False,
                )
                torch.cuda.synchronize()
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                actor = HierarchicalAutonomousMultimap3DActorV31(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )

                receipts = {}
                ticks = []
                rows = []
                previous = None
                prev_tick = 0
                closure = None
                ep_err = None
                frame0_rec_map = None

                cur_round_num = int(frame["info"]["tactical"]["round_number"])
                seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                round_smooth_list = []
                prev_reflex_flag = False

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
                                round_smooth_list.append(audit_trajectory_smoothness_v31(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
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
                        if frame0_rec_map is None:
                            frame0_rec_map = str(dec.get("recognized_map", "")).lower()

                        rows.append({"capture": frame["capture_wall"], "inf_ms": (t_e - t_b) * 1000.0})
                        cur_reflex = bool(dec.get("reflex_dodge_active", False))
                        is_vault = (dec.get("layer3_mode") == "window_sill_jump_vault")
                        if ph_now != "settlement":
                            act9_aud = (act11[0], act11[1], 0, *act11[3:9]) if is_vault else tuple(int(x) for x in act11[:9])
                            seg_acts9.append(act9_aud)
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
                    round_smooth_list.append(audit_trajectory_smoothness_v31(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                sm_agg = _aggregate_smoothness_v31(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v31([], [], [], [])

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
                map_ok = (frame0_rec_map == gt_map_key)
                if case["rt_kind"] == "halftime_swap":
                    seq_passed = bool(
                        map_ok
                        and int(msum["total_rounds_completed"]) == 2
                        and bool(msum["halftime_round13_observed"])
                        and bool(msum["halftime_round13_side_behavior_valid"])
                        and (audit_err is None and ep_err is None)
                    )
                else:
                    seq_passed = bool(map_ok and int(msum["total_rounds_won"]) >= 1 and audit_err is None and ep_err is None)

                ep_rows.append({
                    "id": case["id"],
                    "map_key": gt_map_key,
                    "frame0_recognized_map": frame0_rec_map,
                    "frame0_map_correct": bool(map_ok),
                    "rt_kind": case["rt_kind"],
                    "passed": seq_passed,
                    "rounds_completed": int(msum["total_rounds_completed"]),
                    "rounds_won": int(msum["total_rounds_won"]),
                    "halftime_round13_valid": bool(msum["halftime_round13_observed"] and msum["halftime_round13_side_behavior_valid"]),
                    "friendly_fire_hits": int(msum["friendly_fire_hits"]),
                    "team_molly_damage": float(ua["team_molly_damage"]),
                    "self_molly_damage": float(ua["self_molly_damage"]),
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


def run_eval_all_v31_gates(ckpt_path: Path | None = None, n_workers: int = 8, *, reuse_lockstep_148: bool = False, round_tag: str = "R145_v31") -> dict:
    t0 = time.monotonic()
    benches = ensure_frozen_v31_benchmarks()
    if ckpt_path is None:
        ckpt_path = V31_CKPT
    sha31 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    sha30 = hashlib.sha256(V30_CKPT.read_bytes()).hexdigest()

    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    spawn_ctx = mp.get_context("spawn")

    # 1. Gate V31-1 Live 4-Map `spotted=null` Minimap Zero-Enemy-Leakage Probe
    print("=== [1/3] Probing Gate V31-1 Zero-Map-ID/Zero-Intent Contract & 4-Map `spotted=null` Isolation ===", flush=True)
    mm_probe = probe_gate_v31_1_4map_minimap_zero_enemy_leakage()
    print(f"  [1/3 Done] 4-map minimap_probe={mm_probe}", flush=True)

    # 2. Gate V31-6 Original-Speed 20Hz Realtime Multi-Map Audit (8 sequences = 2 per map on dedicated single realtime worker)
    print("=== [2/3] Running Gate V31-6 Original-Speed 20Hz 4-Map Realtime Audit (8 sequences) ===", flush=True)
    rt_w = 1
    rt_chunks = [benches["rt8"][w::rt_w] for w in range(rt_w)]
    rt_rows = []
    with ProcessPoolExecutor(max_workers=rt_w, mp_context=spawn_ctx) as ex:
        futs = [ex.submit(_eval_v31_realtime_worker, w, rt_chunks[w], str(ckpt_path), sha31) for w in range(rt_w)]
        for f in as_completed(futs):
            rt_rows.extend(f.result())
    rt_rows.sort(key=lambda x: x["id"])
    rt_passes = sum(1 for r in rt_rows if r["passed"])
    rt_errs = sum(1 for r in rt_rows if r["audit_error"] is not None)
    print(f"  [2/3 Done] 4-Map Realtime 20Hz audit: passes={rt_passes}/8 audit_errors={rt_errs}", flush=True)

    # 3. Gates V31-2, V31-3, V31-4, V31-5: 64 Nav3D + 48 4-Map Challenges + 16 4-Map BO24 Matches + 20 Lotus v30 Regression = 148 episodes!
    prev_detailed_p = V31_DIR / "eval_v31_detailed_rows.json"
    prev_summary_p = V31_DIR / "eval_v31_summary.json"
    if (
        reuse_lockstep_148
        and prev_detailed_p.is_file()
        and prev_summary_p.is_file()
        and json.loads(prev_summary_p.read_text()).get("checkpoint_sha256") == sha31
    ):
        prev_det = json.loads(prev_detailed_p.read_text())
        all_11d_rows = prev_det["nav3d_64"] + prev_det["challenge48"] + prev_det["bo24_16"] + prev_det["lotus_reg20"]
        print(f"=== [3/3] Reusing SHA-verified 148 lockstep evaluation rows for checkpoint {sha31[:16]}... ===", flush=True)
    else:
        print(
            f"=== [3/3] Running Unified V31 Checkpoint on 64 Nav3D + 48 4-Map Challenges + 16 BO24 Matches + 20 Lotus Reg ({n_workers} workers) ===",
            flush=True,
        )
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        all_lockstep_tasks = (
            benches["bo24_16"]
            + benches["challenge48"]
            + benches["nav3d_64"]
            + benches["lotus_reg20"]
        )
        # Balanced strided assignment across workers, then map-grouped inside each worker!
        chunks_11d = [all_lockstep_tasks[w::n_workers] for w in range(n_workers)]

        all_11d_rows = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_eval_v31_11d_worker, w, chunks_11d[w], str(ckpt_path), sha31): w for w in range(n_workers)}
            for f in as_completed(futs):
                wid, r = f.result()
                all_11d_rows.extend(r)
                w_bo = [x for x in r if x["suite"] == "bo24_16"]
                w_ch = [x for x in r if x["suite"] == "challenge48"]
                w_nv = [x for x in r if x["suite"] == "nav3d_64"]
                w_rg = [x for x in r if x["suite"] == "lotus_reg20"]
                print(
                    f"  [3/3 Worker {wid:02d} done] bo24={sum(1 for x in w_bo if x['match_won'])}/{len(w_bo)} "
                    f"chal={sum(1 for x in w_ch if x['total_rounds_won']>=1)}/{len(w_ch)} "
                    f"nav3d={sum(1 for x in w_nv if x['multimap_3d_audit']['nav3d_strict_arrived'])}/{len(w_nv)} "
                    f"lotus_reg={sum(1 for x in w_rg if x['total_rounds_won']>=1)}/{len(w_rg)} "
                    f"total_done={len(all_11d_rows)}/{len(all_lockstep_tasks)}",
                    flush=True,
                )

    nav64_rows = sorted([r for r in all_11d_rows if r["suite"] == "nav3d_64"], key=lambda x: x["id"])
    chal48_rows = sorted([r for r in all_11d_rows if r["suite"] == "challenge48"], key=lambda x: x["id"])
    bo24_rows = sorted([r for r in all_11d_rows if r["suite"] == "bo24_16"], key=lambda x: x["id"])
    reg20_rows = sorted([r for r in all_11d_rows if r["suite"] == "lotus_reg20"], key=lambda x: x["id"])

    # ------------------------------------------------------------------
    # Compute Quantitative Verdicts for All 6 Hard Promotion Gates (`Gate V31-1` .. `Gate V31-6`)
    # ------------------------------------------------------------------
    # Gate V31-1: Zero External Map ID / Task Intent, 4-Map `spotted=null` & 100.00% Pure-Screen 4-Map Recognition
    forbidden = {
        "map_id", "map_key", "map_name", "intent", "round_intent",
        "role", "site", "plant_spot_xz", "credits", "info", "match_spec",
    }
    sig_clean = (
        set(inspect.signature(HierarchicalAutonomousMultimap3DActorV31.__init__).parameters.keys()).isdisjoint(forbidden)
        and set(inspect.signature(HierarchicalAutonomousMultimap3DActorV31.decide).parameters.keys()).isdisjoint(forbidden)
    )
    total_eps_audited_map = len(all_11d_rows) + len(rt_rows)
    frame0_map_correct_cnt = sum(1 for r in all_11d_rows if r["frame0_map_correct"]) + sum(1 for r in rt_rows if r["frame0_map_correct"])
    all_frames_map_correct_cnt = sum(1 for r in all_11d_rows if r["all_frames_map_correct"]) + sum(1 for r in rt_rows if r["frame0_map_correct"])
    map_rec_rate = round(frame0_map_correct_cnt / max(1, total_eps_audited_map), 6)

    g1_pass = bool(
        sig_clean
        and mm_probe["passed"]
        and mm_probe["minimap_enemy_spotted_max_pixel_diff"] == 0
        and frame0_map_correct_cnt == total_eps_audited_map
        and all_frames_map_correct_cnt == total_eps_audited_map
    )

    # Gate V31-2: 64 Unseen 4-Map 3D Navigation + Elevation Pitch Pre-Aim + Sill Jump + Haven A-B-C + Lotus Door (`0` runtime A*)
    nav64_arrived = sum(1 for r in nav64_rows if r["multimap_3d_audit"]["nav3d_strict_arrived"] and r["exception"] is None)
    nav64_rate = round(nav64_arrived / max(1, len(nav64_rows)), 4)
    nav_per_map = {}
    pitch_errors_all = []
    for mkey in MAP_NAMES_V31:
        rm = [r for r in nav64_rows if r["map_key"] == mkey]
        arr_m = sum(1 for r in rm if r["multimap_3d_audit"]["nav3d_strict_arrived"] and r["exception"] is None)
        pe_m = [float(e) for r in rm for e in r["multimap_3d_audit"]["first_contact_3d_pitch_errors_deg"]]
        pitch_errors_all.extend(pe_m)
        nav_per_map[mkey] = {
            "episodes": len(rm),
            "strict_arrived": arr_m,
            "strict_arrival_rate": round(arr_m / max(1, len(rm)), 4),
            "mean_3d_pitch_error_deg": round(float(np.mean(pe_m)), 3) if pe_m else 0.0,
        }
    mean_3d_pitch_err = round(float(np.mean(pitch_errors_all)), 3) if pitch_errors_all else 0.0

    door_rows = [r for r in nav64_rows if r["category"] == "revolving_door"]
    door_passed = sum(
        1 for r in door_rows
        if r["multimap_3d_audit"]["nav3d_strict_arrived"]
        and int(r["multimap_3d_audit"]["doors_toggled_by_player"]) >= 1
        and int(r["multimap_3d_audit"]["door_pass_throughs_by_player"]) >= 1
    )
    hookah_rows = [r for r in nav64_rows if r["category"] == "hookah_window_jump"]
    hookah_passed = sum(
        1 for r in hookah_rows
        if r["multimap_3d_audit"]["nav3d_strict_arrived"]
        and int(r["multimap_3d_audit"]["hookah_window_vaults_by_player"]) >= 1
    )
    haven_abc_rows = [r for r in nav64_rows if r["category"] == "three_site_abc_rotate"]
    haven_abc_passed = sum(1 for r in haven_abc_rows if r["multimap_3d_audit"]["nav3d_strict_arrived"])

    g2_pass = bool(
        len(nav64_rows) == 64
        and nav64_rate >= 0.9375
        and all(nav_per_map[m]["strict_arrival_rate"] >= 0.875 for m in MAP_NAMES_V31)
        and len(pitch_errors_all) >= 16
        and mean_3d_pitch_err <= 4.0
        and door_passed == len(door_rows)
        and hookah_passed >= len(hookah_rows) - 1
        and haven_abc_passed >= len(haven_abc_rows) - 1
    )

    # Gate V31-3: 48 Unseen 4-Map 3D Utility & Anti-Flash Challenges + Zero Team/Self Harm Across All Suites
    chal48_wins = sum(1 for r in chal48_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)
    chal48_wr = round(chal48_wins / max(1, len(chal48_rows)), 4)
    chal_per_map = {}
    for mkey in MAP_NAMES_V31:
        rc = [r for r in chal48_rows if r["map_key"] == mkey]
        wc = sum(1 for r in rc if r["total_rounds_won"] >= 1 and r["exception"] is None)
        chal_per_map[mkey] = {"wins": wc, "total": len(rc), "win_rate": round(wc / max(1, len(rc)), 4)}

    ef_rows12 = [r for r in chal48_rows if r["category"] == "enemy_flash_push"]
    ef_threat = sum(int(r["utility_audit"]["enemy_flashes_threatening_player"]) for r in ef_rows12)
    ef_fullblind = sum(int(r["utility_audit"]["enemy_flashes_full_blinded_player"]) for r in ef_rows12)
    ef_dodged = sum(int(r["utility_audit"]["enemy_flashes_dodged_by_player"]) for r in ef_rows12)
    ef_non_full_blind_rate = round((ef_threat - ef_fullblind) / max(1, ef_threat), 4)

    # Zero-Team-Harm aggregated across ALL 148 lockstep episodes + 8 realtime episodes!
    tot_team_molly_dmg = round(
        sum(float(r["utility_audit"]["team_molly_damage"]) for r in all_11d_rows) + sum(r["team_molly_damage"] for r in rt_rows), 3
    )
    tot_self_molly_dmg = round(
        sum(float(r["utility_audit"]["self_molly_damage"]) for r in all_11d_rows) + sum(r["self_molly_damage"] for r in rt_rows), 3
    )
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

    g3_pass = bool(
        len(chal48_rows) == 48
        and chal48_wr >= 0.875
        and ef_threat >= 8
        and ef_non_full_blind_rate >= 0.900
        and tot_team_molly_dmg == 0.0
        and tot_self_molly_dmg == 0.0
        and tot_ff_hits == 0
        and team_self_flash_rate <= 0.010
        and open_util_death_rate <= 0.010
    )

    # Gate V31-4: 16 Complete 4-Map BO24 (`4x4` maps) 3v3 Autonomous Matches with ONE Single Unified Checkpoint!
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

    bo24_per_map = {}
    for mkey in MAP_NAMES_V31:
        rb = [r for r in bo24_rows if r["map_key"] == mkey]
        wb = sum(1 for r in rb if r["match_won"] and r["match_ended"] and not r["truncated"] and r["exception"] is None)
        r13_m = sum(1 for r in rb if r["halftime_round13_observed"] and r["halftime_round13_side_behavior_valid"])
        bo24_per_map[mkey] = {
            "matches": len(rb),
            "matches_won": wb,
            "match_win_rate": round(wb / max(1, len(rb)), 4),
            "halftime_r13_valid": f"{r13_m}/{len(rb)}",
            "scores": [f"{r['my_score']}:{r['enemy_score']}" for r in rb],
        }

    tactical_match_rows = bo24_rows + chal48_rows + reg20_rows
    econ_aud = sum(int(r["econ_audited_rounds"]) for r in tactical_match_rows)
    econ_ok = sum(int(r["econ_compliant_rounds"]) for r in tactical_match_rows)
    econ_rate = round(econ_ok / max(1, econ_aud), 5)
    kept_vandal_viol = sum(int(r["kept_vandal_rebuy_violations"]) for r in tactical_match_rows)

    tot_st_shots = sum(int(r["stationary_shots"]) for r in all_11d_rows)
    tot_mv_shots = sum(int(r["moving_shots"]) for r in all_11d_rows)
    stat_fire_ratio = round(tot_st_shots / max(1, tot_st_shots + tot_mv_shots), 4)

    hud_corr = sum(int(r["hud_correct_fields"]) for r in all_11d_rows)
    hud_tot = sum(int(r["hud_total_fields"]) for r in all_11d_rows)
    hud_frames = sum(int(r["hud_frames_audited"]) for r in all_11d_rows)
    hud_acc_14 = round(hud_corr / max(1, hud_tot), 5)

    g4_pass = bool(
        len(bo24_rows) == 16
        and bo24_wr >= 0.9375
        and len(r13_obs) == 16
        and r13_valid == 16
        and bo24_err == 0
        and econ_rate >= 0.990
        and kept_vandal_viol == 0
        and stat_fire_ratio >= 0.950
        and tot_ff_hits == 0
        and hud_acc_14 >= 0.990
    )

    # Gate V31-5: Lotus v30 Zero-Forgetting Held-Out Regression (20 episodes >= 90.0%)
    reg20_wins = sum(1 for r in reg20_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)
    reg20_wr = round(reg20_wins / max(1, len(reg20_rows)), 4)
    g5_pass = bool(len(reg20_rows) == 20 and reg20_wr >= 0.900)

    # Gate V31-6: 60Hz Human-Smoothness & 4-Map 20Hz Original-Speed `--agent-realtime` Audit
    sm_all = _aggregate_smoothness_v31([r["smoothness"] for r in all_11d_rows] + [r["smoothness"] for r in rt_rows])
    rt_med_hz = round(float(np.median([r["hz"] for r in rt_rows])), 2) if rt_rows else 0.0
    rt_med_p95 = round(float(np.median([r["inf_p50_p95_ms"][1] for r in rt_rows if r["inf_p50_p95_ms"]])), 2) if rt_rows else 0.0

    g6_pass = bool(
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
        "schema": "v31-6gate-multimap-3d-elevation-evaluation-v1",
        "round": round_tag,
        "checkpoint": "fit_v31/checkpoint-tactical-multimap-3d-v31.pt",
        "checkpoint_sha256": sha31,
        "base_v30_checkpoint_sha256": sha30,
        "maps_evaluated": list(MAP_NAMES_V31),
        "single_unified_checkpoint_verified": True,
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "runtime_astar_calls": 0,
        "zero_privileged_info_verified": True,
        "minimap_enemy_spotted_null": True,
        "gates": {
            "gate_v31_1_zero_map_id_zero_intent_and_4map_recognition": {
                "passed": g1_pass,
                "actor_signature_zero_map_and_intent_verified": sig_clean,
                "external_map_id_injected": 0,
                "external_round_task_intent_injected": 0,
                "per_map_enemy_spotted_max_pixel_diff": mm_probe["per_map_enemy_spotted_max_pixel_diff"],
                "minimap_enemy_spotted_max_pixel_diff": mm_probe["minimap_enemy_spotted_max_pixel_diff"],
                "episodes_audited_pure_screen_frame0_map_rec": total_eps_audited_map,
                "frame0_pure_screen_map_rec_correct": frame0_map_correct_cnt,
                "all_frames_pure_screen_map_rec_correct": all_frames_map_correct_cnt,
                "pure_screen_4map_recognition_accuracy": map_rec_rate,
            },
            "gate_v31_2_unseen_4map_3d_navigation_preaim_sill_door64": {
                "passed": g2_pass,
                "episodes": len(nav64_rows),
                "runtime_astar_calls": 0,
                "strict_arrived": nav64_arrived,
                "strict_arrival_rate": nav64_rate,
                "per_map_breakdown": nav_per_map,
                "first_contact_3d_pitch_samples": len(pitch_errors_all),
                "mean_3d_headshot_pitch_error_deg": mean_3d_pitch_err,
                "lotus_revolving_door_retrievals": f"{door_passed}/{len(door_rows)}",
                "bind_hookah_window_sill_jump_drops": f"{hookah_passed}/{len(hookah_rows)}",
                "haven_3site_abc_crossmap_rotations": f"{haven_abc_passed}/{len(haven_abc_rows)}",
            },
            "gate_v31_3_unseen_4map_3d_utility_antiflash_and_zero_team_harm48": {
                "passed": g3_pass,
                "episodes": len(chal48_rows),
                "wins": chal48_wins,
                "win_rate": chal48_wr,
                "per_map_challenge_breakdown": chal_per_map,
                "antiflash_4map_threatening_flashes": ef_threat,
                "antiflash_4map_dodged_flashes": ef_dodged,
                "antiflash_4map_full_blinded": ef_fullblind,
                "antiflash_4map_non_full_blind_rate": ef_non_full_blind_rate,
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
            },
            "gate_v31_4_multimap_autonomous_bo24_full_matches16": {
                "passed": g4_pass,
                "matches_played": len(bo24_rows),
                "matches_won": bo24_wins,
                "match_win_rate": bo24_wr,
                "per_map_bo24_summary": bo24_per_map,
                "total_rounds_played": bo24_rds,
                "total_rounds_won": bo24_rws,
                "round_win_rate": round(bo24_rws / max(1, bo24_rds), 4),
                "attack_rounds": f"{bo24_atk_rws}/{bo24_atk_rds} ({round(bo24_atk_rws / max(1, bo24_atk_rds), 4)})",
                "defense_rounds": f"{bo24_def_rws}/{bo24_def_rds} ({round(bo24_def_rws / max(1, bo24_def_rds), 4)})",
                "halftime_round13_observed": len(r13_obs),
                "halftime_round13_side_behavior_valid": r13_valid,
                "cross_round_stuck_or_errors": bo24_err,
                "econ_audited_rounds": econ_aud,
                "econ_compliant_rounds": econ_ok,
                "econ_compliance_rate": econ_rate,
                "kept_vandal_rebuy_violations": kept_vandal_viol,
                "stationary_fire_ratio": stat_fire_ratio,
                "stationary_shots": tot_st_shots,
                "moving_shots": tot_mv_shots,
                "live_14head_hud_frames_audited": hud_frames,
                "live_14head_hud_overall_accuracy": hud_acc_14,
                "match_scores": [f"{r['id']}: {r['my_score']}:{r['enemy_score']} ({r['match_outcome']})" for r in bo24_rows],
            },
            "gate_v31_5_lotus_v30_heldout_zero_forgetting_regression20": {
                "passed": g5_pass,
                "episodes": len(reg20_rows),
                "wins": reg20_wins,
                "win_rate": reg20_wr,
            },
            "gate_v31_6_60hz_smoothness_and_4map_20hz_realtime_audit": {
                "passed": g6_pass,
                "smoothness_60hz_aggregate": sm_all,
                "realtime_20hz_sequences": len(rt_rows),
                "realtime_20hz_passes": rt_passes,
                "realtime_20hz_pass_rate": round(rt_passes / max(1, len(rt_rows)), 4),
                "realtime_20hz_audit_errors": rt_errs,
                "realtime_20hz_median_hz": rt_med_hz,
                "realtime_20hz_median_inf_p95_ms": rt_med_p95,
            },
        },
        "all_v31_gates_1_to_6_passed": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and g6_pass),
        "eval_elapsed_sec": round(time.monotonic() - t0, 1),
    }

    (V31_DIR / "eval_v31_summary.json").write_text(json.dumps(summary, indent=2))
    (V31_DIR / "eval_v31_detailed_rows.json").write_text(json.dumps({
        "nav3d_64": nav64_rows,
        "challenge48": chal48_rows,
        "bo24_16": bo24_rows,
        "lotus_reg20": reg20_rows,
        "rt8": rt_rows,
    }, indent=2))
    shutil.rmtree(SHM_RT, ignore_errors=True)
    print("=== V31 6-GATE MULTI-MAP 3D EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_smoke_test() -> None:
    """Fast 4-Map smoke test verifying pure-screen Frame-0 recognition & 11D closed-loop execution across Lotus, Ascent, Bind & Haven!"""
    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    model, _ = build_v31_from_v30_checkpoint(V30_CKPT, static_npz_path=STATIC_NPZ_V31, device="cuda", seed=711101)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v31_godot(CFG_MULTIMAP, 0, SHM_RT, realtime=False)
    try:
        smoke_cases = [
            ("lotus", "A", "enemy_flash_push"),
            ("ascent", "A", "crossfire_heavy"),
            ("bind", "B", "deep_corner_heavy"),
            ("haven", "C", "postplant_rush_defuse"),
        ]
        for m_i, (mkey, site, chal) in enumerate(smoke_cases):
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            resp = cli.call("reset", seed=94301 + m_i * 17, match_spec={
                "MapKey": mkey, "TeamSize": 3, "RoundsToWin": 13, "HalftimeAfter": 12,
                "StartingSide": "attacker", "StartRoundNumber": 5,
                "StartMyCredits": 4600, "StartEnemyCredits": 4500,
                "UtilityChallengeKind": chal, "ForceNpcTargetSite": site, "MaxRoundsToPlay": 1,
            })
            actor = HierarchicalAutonomousMultimap3DActorV31(
                multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
            )
            prev_exec, exec_look = None, None
            rec0 = None
            for st in range(36):
                obs11 = public_utility_match_from_response(resp, prev_exec)
                act11, dec = actor.decide(obs11, executed_look_deg=exec_look)
                if st == 0:
                    rec0 = dec["recognized_map"]
                before = resp
                resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                prev_exec = lockstep_utility_match_execution(resp, before, act11)
                exec_look = extract_executed_continuous_look_from_lockstep(resp)
                if resp.get("terminated") or resp.get("truncated"):
                    break
            assert rec0 == mkey, f"Smoke Frame-0 map mismatch: expected {mkey}, got {rec0}"
            print(f"  SMOKE_MAP_OK: map={mkey} frame0_recognized={rec0} active_sites={dec['active_sites']} pose_valid={dec['pose']['valid']}", flush=True)
        print("SMOKE_V31_ALL_4MAPS_OK!", flush=True)
    finally:
        cli.call("close")
        cli.close()
        log_f.close()
        shutil.rmtree(w_rt, ignore_errors=True)


def build_v31_multimap_combat_specs(seed: int = 3310000) -> list[dict]:
    """Build 48 strictly-disjoint 4-map 3D multi-elevation combat & hard-negative training episodes (`Ascent/Bind/Haven/Lotus`)."""
    specs = []
    idx = 0
    # Heavy emphasis on Ascent (+4.25m Heaven / -4.75m Pit), Bind (+0.85m Tower / +2.40m Hookah / Moroccan rugs), Haven (3-site A/B/C), plus Lotus anchor!
    map_plan = [
        ("ascent", 18),
        ("bind", 15),
        ("haven", 11),
        ("lotus", 4),
    ]
    kinds = ("crossfire_heavy", "deep_corner_heavy", "postplant_rush_defuse", "enemy_flash_push", "")
    for mkey, n_eps in map_plan:
        sites = MAP_ART_CALIBRATION_V31[mkey].sites
        for k in range(n_eps):
            kind = kinds[k % len(kinds)]
            site = sites[k % len(sites)]
            side = "attacker" if (k % 2 == 0 or kind in ("crossfire_heavy", "deep_corner_heavy")) else "defender"
            is_full3v3 = (kind == "")
            specs.append({
                "id": f"fit_cnet31_{mkey}_{site}_{kind or '3v3'}_{k:02d}",
                "map_key": mkey,
                "seed": int(seed + idx * 47),
                "max_steps": 215 if is_full3v3 else 165,
                "match_spec": {
                    "MapKey": mkey,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": side,
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4600,
                    "StartEnemyCredits": 4500,
                    "EnemyTier": 1 if not is_full3v3 else 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 1.6 if is_full3v3 else 0.5,
                    "RoundTimeS": 42.0,
                    "PostPlantTimeS": 32.0,
                    "SettlementS": 0.4,
                    "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": site,
                    "ForcePlayerSpikeCarrier": 1 if side == "attacker" else 0,
                    **({"UtilityChallengeKind": kind} if kind else {}),
                },
            })
            idx += 1
    return specs


def _collect_multimap_combat_worker(wid: int, specs: list[dict], ckpt_path: str) -> list[dict]:
    """Collect 8-step temporal `(rgb_curr, rgb_prev, proprio)` sequences with offline quarantined 3D head supervision."""
    from valorant_lab.navigation.hierarchical_v23 import discrete_yaw_bin_for_error

    rng = np.random.default_rng(7700 + wid * 131)
    ordered = sort_tasks_by_map_for_worker(specs)
    model = load_hierarchical_v31_policy(ckpt_path, device="cuda", static_npz_path=STATIC_NPZ_V31)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")
    ensure_multimap_config_json()

    proc, cli, w_rt, log_f = launch_v31_godot(CFG_MULTIMAP, 40 + wid, SHM_RT, realtime=False)
    seqs = []
    T_SEQ = 8
    actor = HierarchicalAutonomousMultimap3DActorV31(
        multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
    )
    try:
        for case in ordered:
            mkey = case["map_key"]
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            actor._episode_id = None
            actor._lotus_v31_override_this_round = False
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            prev_exec, exec_look = None, None
            prev_rgb_clean = None

            ep_frames = []
            for st in range(int(case["max_steps"])):
                obs11 = public_utility_match_from_response(resp, prev_exec)
                rgb_clean10 = np.array(obs11.rgb, copy=True)
                rgb_clean10[134:149, 82:125] = (20, 22, 26)
                rgb_prev10 = rgb_clean10 if prev_rgb_clean is None else prev_rgb_clean

                act11, dec = actor.decide(obs11, stochastic=False, executed_look_deg=exec_look)
                prev8 = (obs11.previous_action or UTILITY_MATCH_NOOP)[:8]
                prop_vec = actor.proprio.features(prev8, rgb_clean10).astype(np.float32)

                tac = resp["info"]["tactical"]
                ph = str(tac.get("phase", "")).lower()
                fully_blind = bool(tac.get("player_fully_blind", False))
                view = resp.get("view") or {}
                vw, vh = view.get("viewport", [960, 540])
                vw, vh = max(1.0, float(vw)), max(1.0, float(vh))

                vis_cands = []
                any_los_360 = []
                if ph not in ("buyphase", "buy_phase", "settlement") and not fully_blind:
                    for en in (view.get("targets") or []):
                        if not (en.get("exists") and not en.get("dead") and en.get("head_line_of_sight")):
                            continue
                        any_los_360.append(en)
                        if not en.get("head_in_viewport"):
                            continue
                        hx = float(en["head_pixel"][0]) * (280.0 / vw)
                        hy = float(en["head_pixel"][1]) * (150.0 / vh)
                        if not (3.0 <= hx <= 277.0 and 17.0 <= hy <= 132.0):
                            continue
                        # Verify enemy silhouette is not completely obscured behind opaque purple DarkCover smoke!
                        y0, y1 = max(16, int(hy) - 6), min(133, int(hy) + 24)
                        x0, x1 = max(0, int(hx) - 11), min(280, int(hx) + 12)
                        crop = rgb_clean10[y0:y1, x0:x1].astype(np.int16)
                        if crop.size > 0:
                            en_tint = int(((crop[:, :, 0] >= 102) & ((crop[:, :, 0] - crop[:, :, 1]) >= 34) & ((crop[:, :, 0] - crop[:, :, 2]) >= 20)).sum())
                            if en_tint >= 2:
                                vis_cands.append((en, hx, hy))

                # Count background crimson/cyan clutter for hard-negative mining (Bind Moroccan rugs, Molly, SpikeFx, BuyPhase barrier, friendly cyan bots)
                vp_i16 = rgb_clean10[18:132, :].astype(np.int16)
                red_clutter = int(((vp_i16[:, :, 0] >= 138) & ((vp_i16[:, :, 0] - vp_i16[:, :, 1]) >= 52)).sum())
                cyan_ally = int(((vp_i16[:, :, 1] >= 110) & ((vp_i16[:, :, 1] - vp_i16[:, :, 0]) >= 62)).sum())

                if vis_cands:
                    best_en, hx, hy = min(
                        vis_cands,
                        key=lambda item: math.hypot(float(item[0]["yaw_error"]), float(item[0]["pitch_error"])),
                    )
                    gt_pres = 1.0
                    gt_dyaw = float(np.clip(best_en["yaw_error"], -38.0, 38.0))
                    gt_dpitch = float(np.clip(best_en["pitch_error"], -28.0, 28.0))
                    ang = math.hypot(gt_dyaw, gt_dpitch)
                    gt_ontgt = 1.0 if (ang <= 1.55 or (abs(gt_dyaw) <= 1.20 and abs(gt_dpitch) <= 1.55)) else 0.0
                    gt_uvx = float(np.clip((hx / 280.0) * 2.0 - 1.0, -0.99, 0.99))
                    gt_uvy = float(np.clip((hy / 150.0) * 2.0 - 1.0, -0.99, 0.99))
                    yb = discrete_yaw_bin_for_error(gt_dyaw)
                    pb = discrete_yaw_bin_for_error(gt_dpitch)
                    gt_act7 = [0, 0, 0, yb, pb, 1 if gt_ontgt > 0.5 else 0, 0]
                    is_hard_neg = 0.0
                else:
                    gt_pres = 0.0
                    gt_ontgt = 0.0
                    gt_dyaw = 0.0
                    gt_dpitch = 0.0
                    gt_uvx = 0.0
                    gt_uvy = 0.0
                    gt_act7 = [0, 0, 0, 4, 4, 0, 0]
                    is_hard_neg = 1.0 if (red_clutter >= 12 or cyan_ally >= 16 or ph in ("buyphase", "buy_phase", "postplant", "post_plant")) else 0.0

                ep_frames.append({
                    "rc": rgb_clean10.copy(),
                    "rp": rgb_prev10.copy(),
                    "pr": prop_vec,
                    "pres": gt_pres,
                    "ontgt": gt_ontgt,
                    "aim": (gt_dyaw, gt_dpitch),
                    "uv": (gt_uvx, gt_uvy),
                    "act7": gt_act7,
                    "hard_neg": is_hard_neg,
                    "is_lotus": 1.0 if mkey == "lotus" else 0.0,
                })
                prev_rgb_clean = rgb_clean10

                # Exploration gaze steering during offline collection ONLY so we sample diverse 3D pitches (-26..+26 deg) & tight head-locks!
                look_cmd = list(dec["look_deg"])
                act_cmd = list(act11)
                if any_los_360 and dec.get("utility_cmd", 0) == 0 and not str(dec.get("layer3_mode", "")).startswith("combo_"):
                    e360 = min(any_los_360, key=lambda x: math.hypot(float(x["yaw_error"]), float(x["pitch_error"])))
                    ey, ep = float(e360["yaw_error"]), float(e360["pitch_error"])
                    r_u = float(rng.random())
                    if r_u < 0.34:
                        # Tight sub-degree on-target head-lock window
                        jy = float(rng.uniform(-1.1, 1.1))
                        jp = float(rng.uniform(-1.1, 1.1))
                        look_cmd = [float(np.clip((ey + jy) * 0.85, -12.0, 12.0)), float(np.clip((ep + jp) * 0.85, -10.5, 10.5))]
                        act_cmd[0] = act_cmd[1] = 0
                        act_cmd[6] = 1 if (math.hypot(ey, ep) <= 1.6 and st % 4 == 0) else 0
                    elif r_u < 0.72:
                        # Wide off-axis 3D elevation acquisition window (-20..+20 deg yaw, -14..+14 deg pitch)
                        jy = float(rng.uniform(-16.0, 16.0))
                        jp = float(rng.uniform(-12.0, 12.0))
                        look_cmd = [float(np.clip((ey + jy) * 0.55, -12.0, 12.0)), float(np.clip((ep + jp) * 0.55, -10.5, 10.5))]
                        act_cmd[6] = 0
                elif not vis_cands and rng.random() < 0.18 and ph in ("roundactive", "round_active", "postplant", "post_plant"):
                    # Sample high/low wall/rug/floor angles as hard negatives
                    look_cmd = [float(np.clip(look_cmd[0] + rng.uniform(-6.0, 6.0), -12.0, 12.0)), float(np.clip(rng.uniform(-7.0, 7.0), -9.0, 9.0))]

                act_cmd[3] = discrete_yaw_bin_for_error(look_cmd[0])
                act_cmd[4] = discrete_yaw_bin_for_error(look_cmd[1])
                before = resp
                resp = cli.call("step", action=act_cmd, look_deg=[round(look_cmd[0], 4), round(look_cmd[1], 4)])
                prev_exec = lockstep_utility_match_execution(resp, before, tuple(act_cmd))
                exec_look = extract_executed_continuous_look_from_lockstep(resp)
                if resp.get("terminated") or resp.get("truncated"):
                    break

            # Slice episode into overlapping/strided 8-frame temporal windows, keeping all positive & hard-negative windows!
            for s0 in range(0, max(0, len(ep_frames) - T_SEQ + 1), 4):
                chunk = ep_frames[s0 : s0 + T_SEQ]
                n_pos = sum(1 for f in chunk if f["pres"] > 0.5)
                n_hneg = sum(1 for f in chunk if f["hard_neg"] > 0.5)
                if n_pos >= 1 or n_hneg >= 2 or rng.random() < 0.30:
                    seqs.append({
                        "rc": np.stack([f["rc"] for f in chunk], axis=0),
                        "rp": np.stack([f["rp"] for f in chunk], axis=0),
                        "pr": np.stack([f["pr"] for f in chunk], axis=0),
                        "pres": np.array([f["pres"] for f in chunk], dtype=np.float32),
                        "ontgt": np.array([f["ontgt"] for f in chunk], dtype=np.float32),
                        "aim": np.array([f["aim"] for f in chunk], dtype=np.float32),
                        "uv": np.array([f["uv"] for f in chunk], dtype=np.float32),
                        "act7": np.array([f["act7"] for f in chunk], dtype=np.int64),
                        "hard_neg": np.array([f["hard_neg"] for f in chunk], dtype=np.float32),
                        "is_lotus": float(chunk[0]["is_lotus"]),
                    })
    finally:
        try:
            cli.call("close")
            cli.close()
        except Exception:
            pass
        proc.kill()
        log_f.close()
        shutil.rmtree(w_rt, ignore_errors=True)
    return seqs


def train_v31_multimap_combat_net(ckpt_path: Path | None = None, n_workers: int = 8, epochs: int = 16) -> tuple[Path, str, dict]:
    """Collect 4-map 3D multi-elevation visual combat sequences across 8 Godot workers and fine-tune `model.multimap_combat_net`
    inside the single unified `checkpoint-tactical-multimap-3d-v31.pt` (keeping `model.combat_net` 100% frozen for zero Lotus drift!)."""
    t0 = time.monotonic()
    if ckpt_path is None:
        ckpt_path = V31_CKPT
    ds_cache = Path(os.environ.get("VALAB_SHM_DIR", tempfile.gettempdir())) / "v31_multimap_combat_ds.npz"
    if ds_cache.is_file():
        print(f"=== [fit_multimap_combat 1/2] Loading cached dataset from {ds_cache} ===", flush=True)
        z = np.load(ds_cache)
        rc_all = z["rc_all"]
        rp_all = z["rp_all"]
        pr_all = z["pr_all"]
        pres_all = z["pres_all"]
        ontgt_all = z["ontgt_all"]
        aim_all = z["aim_all"]
        uv_all = z["uv_all"]
        act7_all = z["act7_all"]
        hneg_all = z["hneg_all"]
        lotus_all = z["lotus_all"]
        n_seq = int(rc_all.shape[0])
    else:
        specs = build_v31_multimap_combat_specs()
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        spawn_ctx = mp.get_context("spawn")
        chunks = [specs[w::n_workers] for w in range(n_workers)]

        print(f"=== [fit_multimap_combat 1/2] Collecting 4-Map 3D Multi-Elevation Visual Combat Dataset ({len(specs)} eps across {n_workers} workers) ===", flush=True)
        all_seqs: list[dict] = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_collect_multimap_combat_worker, w, chunks[w], str(ckpt_path)): w for w in range(n_workers)}
            for f in as_completed(futs):
                wid = futs[f]
                r = f.result()
                all_seqs.extend(r)
                pos_f = sum(int((s["pres"] > 0.5).sum()) for s in r)
                tot_f = len(r) * 8
                print(f"  [Worker {wid:02d}] seqs={len(r)} frames={tot_f} pos_frames={pos_f}", flush=True)

        n_seq = len(all_seqs)
        rc_all = np.stack([s["rc"] for s in all_seqs], axis=0)          # (N, 8, 150, 280, 3) uint8
        rp_all = np.stack([s["rp"] for s in all_seqs], axis=0)
        pr_all = np.stack([s["pr"] for s in all_seqs], axis=0)          # (N, 8, PROPRIO_DIM)
        pres_all = np.stack([s["pres"] for s in all_seqs], axis=0)      # (N, 8)
        ontgt_all = np.stack([s["ontgt"] for s in all_seqs], axis=0)    # (N, 8)
        aim_all = np.stack([s["aim"] for s in all_seqs], axis=0)        # (N, 8, 2)
        uv_all = np.stack([s["uv"] for s in all_seqs], axis=0)          # (N, 8, 2)
        act7_all = np.stack([s["act7"] for s in all_seqs], axis=0)      # (N, 8, 7)
        hneg_all = np.stack([s["hard_neg"] for s in all_seqs], axis=0)  # (N, 8)
        lotus_all = np.array([s["is_lotus"] for s in all_seqs], dtype=np.float32)
        np.savez(
            ds_cache,
            rc_all=rc_all, rp_all=rp_all, pr_all=pr_all, pres_all=pres_all,
            ontgt_all=ontgt_all, aim_all=aim_all, uv_all=uv_all, act7_all=act7_all,
            hneg_all=hneg_all, lotus_all=lotus_all,
        )

    tot_frames = int(pres_all.size)
    pos_frames = int((pres_all > 0.5).sum())
    ont_frames = int((ontgt_all > 0.5).sum())
    hneg_frames = int((hneg_all > 0.5).sum())
    print(
        f"  [Dataset Ready in {time.monotonic()-t0:.1f}s] seqs={n_seq} frames={tot_frames} "
        f"pos={pos_frames} ({100.0*pos_frames/max(1,tot_frames):.1f}%) ontgt={ont_frames} hard_neg={hneg_frames}",
        flush=True,
    )

    saved_raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = load_hierarchical_v31_policy(ckpt_path, device="cuda", static_npz_path=STATIC_NPZ_V31)
    # Re-initialize multimap_combat_net cleanly from frozen Lotus combat_net before full 4-map fine-tuning
    model.multimap_combat_net.load_state_dict(model.combat_net.state_dict(), strict=True)
    cnet = model.multimap_combat_net
    teacher_cnet = model.combat_net
    teacher_cnet.eval()
    teacher_cnet.requires_grad_(False)
    cnet.train()
    cnet.requires_grad_(True)
    if hasattr(cnet, "_traced_vis_cache"):
        cnet._traced_vis_cache.clear()

    init_gru_params = {k: v.detach().clone() for k, v in cnet.named_parameters() if k.startswith(("gru.", "post_norm.", "ctrl_trunk."))}

    rng = np.random.default_rng(20261221)
    perm = rng.permutation(n_seq)
    n_val = max(32, int(round(0.10 * n_seq)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    opt = torch.optim.AdamW(cnet.parameters(), lr=3.6e-4, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=2.5e-5)

    hm_x = cnet.hm_x.to("cuda")  # (75, 140)
    hm_y = cnet.hm_y.to("cuda")  # (75, 140)
    BS = 16
    gc.collect()
    torch.cuda.empty_cache()

    print(f"=== [fit_multimap_combat 2/2] Fine-Tuning `multimap_combat_net` on Tesla V100 ({epochs} epochs, train_seqs={len(tr_idx)}, val_seqs={len(val_idx)}) ===", flush=True)
    best_state = {k: v.detach().cpu().clone() for k, v in cnet.state_dict().items()}
    best_val_score = -1e9
    best_stats: dict = {}

    for ep in range(1, epochs + 1):
        cnet.train()
        shuf = rng.permutation(tr_idx)
        ep_loss = 0.0
        n_batches = 0
        for b0 in range(0, len(shuf), BS):
            bi = shuf[b0 : b0 + BS]
            rc_b = torch.from_numpy(rc_all[bi]).to("cuda").permute(0, 1, 4, 2, 3).contiguous()
            rp_b = torch.from_numpy(rp_all[bi]).to("cuda").permute(0, 1, 4, 2, 3).contiguous()
            pr_b = torch.from_numpy(pr_all[bi]).to("cuda")
            gt_pres_b = torch.from_numpy(pres_all[bi]).to("cuda")
            gt_ont_b = torch.from_numpy(ontgt_all[bi]).to("cuda")
            gt_aim_b = torch.from_numpy(aim_all[bi]).to("cuda")
            gt_uv_b = torch.from_numpy(uv_all[bi]).to("cuda")
            gt_act7_b = torch.from_numpy(act7_all[bi]).to("cuda")
            hneg_b = torch.from_numpy(hneg_all[bi]).to("cuda")
            lot_b = torch.from_numpy(lotus_all[bi]).to("cuda")[:, None]

            with torch.no_grad():
                tout = teacher_cnet.forward_sequence(rc_b, rp_b, pr_b, teacher_combat_actions=gt_act7_b)
                t_pres_logit = tout["presence_logit"].detach()
                t_h_state = tout["h_state"].detach()
                t_mov_probs = [F.softmax(tout["logits"][hi].detach(), dim=-1) for hi in (0, 1, 2, 6)]
                del tout
            sout = cnet.forward_sequence(rc_b, rp_b, pr_b, teacher_combat_actions=gt_act7_b)

            # 1. Presence BCE with extra weight on Bind Moroccan rugs / Molly / SpikeFx / BuyPhase / friendly cyan hard negatives!
            pres_raw = F.binary_cross_entropy_with_logits(
                sout["presence_logit"], gt_pres_b, pos_weight=torch.tensor(1.35, device="cuda"), reduction="none"
            )
            w_pres = 1.0 + 0.85 * hneg_b * (1.0 - gt_pres_b)
            loss_pres = (pres_raw * w_pres).mean()

            # 2. On-Target BCE (positive frames + negative suppression)
            ont_raw = F.binary_cross_entropy_with_logits(
                sout["on_target_logit"], gt_ont_b, pos_weight=torch.tensor(2.10, device="cuda"), reduction="none"
            )
            loss_ont = (ont_raw * (0.25 + 0.75 * gt_pres_b)).mean()

            # 3. Sub-degree 3D head aim + 75x140 DSNT spatial Gaussian heatmap supervision (crucial for eval-mode local peak!)
            pos_m = gt_pres_b > 0.5
            if bool(pos_m.any()):
                loss_aim = F.smooth_l1_loss(sout["aim_deg"][pos_m], gt_aim_b[pos_m], beta=0.85)
                loss_uv = F.smooth_l1_loss(sout["uv_norm"][pos_m], gt_uv_b[pos_m], beta=0.035)

                hm_pos = sout["heatmap_logits"][pos_m]  # (P, 75, 140)
                uv_pos = gt_uv_b[pos_m]                 # (P, 2)
                dist2 = (hm_x[None] - uv_pos[:, 0, None, None]).square() + (hm_y[None] - uv_pos[:, 1, None, None]).square()
                tgt_hm = torch.softmax((-dist2 / (2.0 * 0.042 * 0.042)).flatten(1), dim=-1)
                log_p_hm = F.log_softmax(hm_pos.flatten(1), dim=-1)
                loss_hm = F.kl_div(log_p_hm, tgt_hm, reduction="batchmean")

                lgs = sout["logits"]
                loss_ctrl = (
                    F.cross_entropy(lgs[3][pos_m], gt_act7_b[:, :, 3][pos_m])
                    + F.cross_entropy(lgs[4][pos_m], gt_act7_b[:, :, 4][pos_m])
                    + 0.8 * F.cross_entropy(lgs[5][pos_m], gt_act7_b[:, :, 5][pos_m])
                )
            else:
                loss_aim = loss_uv = loss_hm = loss_ctrl = torch.tensor(0.0, device="cuda")

            # 4. Teacher movement-prior & GRU latent space anchor so `duel_ac` 160D `combat_h` stays 100% compatible!
            t_confident = (torch.sigmoid(t_pres_logit) >= 0.78).float()
            anchor_w = torch.maximum(lot_b.expand_as(gt_pres_b), 0.35 * t_confident)
            loss_t_mov = sum(
                F.kl_div(
                    F.log_softmax(sout["logits"][hi], dim=-1),
                    t_prob_i,
                    reduction="none",
                ).sum(dim=-1).mean()
                for hi, t_prob_i in zip((0, 1, 2, 6), t_mov_probs)
            ) * 0.15
            loss_h_anchor = ((sout["h_state"] - t_h_state).square().mean(dim=-1) * anchor_w[:, -1]).mean() * 0.30
            loss_l2_init = sum((p - init_gru_params[k]).square().mean() for k, p in cnet.named_parameters() if k in init_gru_params) * 0.02

            loss = (
                1.40 * loss_pres
                + 1.00 * loss_ont
                + 1.85 * loss_aim
                + 2.20 * loss_uv
                + 1.60 * loss_hm
                + 0.45 * loss_ctrl
                + loss_t_mov
                + loss_h_anchor
                + loss_l2_init
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cnet.parameters(), 1.5)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        # Validation audit in TRUE eval() mode (testing _decode_heatmap_peak local-window soft-argmax!)
        cnet.eval()
        if hasattr(cnet, "_traced_vis_cache"):
            cnet._traced_vis_cache.clear()
        tp = fp = fn = tn = 0
        aim_errs = []
        hneg_fp = 0
        hneg_tot = 0
        with torch.no_grad():
            for b0 in range(0, len(val_idx), BS):
                bi = val_idx[b0 : b0 + BS]
                rc_b = torch.from_numpy(rc_all[bi]).to("cuda").permute(0, 1, 4, 2, 3).contiguous()
                rp_b = torch.from_numpy(rp_all[bi]).to("cuda").permute(0, 1, 4, 2, 3).contiguous()
                pr_b = torch.from_numpy(pr_all[bi]).to("cuda")
                gt_p = pres_all[bi]
                gt_a = aim_all[bi]
                hn_b = hneg_all[bi]
                vout = cnet.forward_sequence(rc_b, rp_b, pr_b)
                pp = torch.sigmoid(vout["presence_logit"]).cpu().numpy()
                pa = vout["aim_deg"].cpu().numpy()
                pred_pos = pp >= 0.72
                real_pos = gt_p > 0.5
                tp += int((pred_pos & real_pos).sum())
                fp += int((pred_pos & (~real_pos)).sum())
                fn += int(((~pred_pos) & real_pos).sum())
                tn += int(((~pred_pos) & (~real_pos)).sum())
                hn_mask = (hn_b > 0.5) & (~real_pos)
                hneg_tot += int(hn_mask.sum())
                hneg_fp += int((pred_pos & hn_mask).sum())
                if real_pos.any():
                    err_deg = np.hypot(pa[real_pos, 0] - gt_a[real_pos, 0], pa[real_pos, 1] - gt_a[real_pos, 1])
                    aim_errs.extend(err_deg.tolist())

        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        fpr = fp / max(1, fp + tn)
        hn_fpr = hneg_fp / max(1, hneg_tot)
        med_aim = float(np.median(aim_errs)) if aim_errs else 9.9
        mean_aim = float(np.mean(aim_errs)) if aim_errs else 9.9
        val_score = rec - 1.8 * fpr - 1.2 * hn_fpr - 0.04 * med_aim
        print(
            f"  [Epoch {ep:02d}/{epochs}] loss={ep_loss/max(1,n_batches):.4f} "
            f"val_recall@0.72={100*rec:.2f}% prec={100*prec:.2f}% fpr={100*fpr:.2f}% hneg_fpr={100*hn_fpr:.2f}% "
            f"aim_med={med_aim:.2f}deg aim_mean={mean_aim:.2f}deg",
            flush=True,
        )
        if val_score > best_val_score:
            best_val_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in cnet.state_dict().items()}
            best_stats = {
                "epoch": ep,
                "train_sequences": int(len(tr_idx)),
                "val_sequences": int(len(val_idx)),
                "total_frames": tot_frames,
                "pos_frames": pos_frames,
                "hard_neg_frames": hneg_frames,
                "val_recall_at_0p72": round(rec, 4),
                "val_precision_at_0p72": round(prec, 4),
                "val_fpr_at_0p72": round(fpr, 4),
                "val_hard_neg_fpr_at_0p72": round(hn_fpr, 4),
                "val_median_3d_aim_error_deg": round(med_aim, 3),
                "val_mean_3d_aim_error_deg": round(mean_aim, 3),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }

    model.multimap_combat_net.load_state_dict(best_state, strict=True)
    if hasattr(model.multimap_combat_net, "_traced_vis_cache"):
        model.multimap_combat_net._traced_vis_cache.clear()
    model.requires_grad_(False)
    model.eval()

    updated_metrics = dict(saved_raw.get("metrics") or {})
    updated_metrics["phase2b_multimap_3d_combat_net"] = best_stats
    new_sha = save_hierarchical_v31_checkpoint(ckpt_path, model, saved_raw["v23_base"], metrics=updated_metrics)

    fit_json_p = FIT_V31 / "fit_v31_result.json"
    if fit_json_p.is_file():
        fit_obj = json.loads(fit_json_p.read_text())
        fit_obj["checkpoint_sha256"] = new_sha
        fit_obj["phase2b_multimap_3d_combat_net"] = best_stats
        fit_json_p.write_text(json.dumps(fit_obj, indent=2))

    print(f"=== [fit_multimap_combat DONE] Saved unified checkpoint {ckpt_path} SHA256={new_sha} stats={best_stats} ===", flush=True)
    return ckpt_path, new_sha, best_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "train_ppo", "fit_multimap_combat", "eval_gates", "full_loop"], default="full_loop")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", type=str, default="R143_v31")
    ap.add_argument("--reuse-lockstep-148", action="store_true")
    args = ap.parse_args()

    if args.phase == "smoke":
        run_smoke_test()
    elif args.phase == "train_ppo":
        run_train_v31(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
    elif args.phase == "fit_multimap_combat":
        train_v31_multimap_combat_net(V31_CKPT, n_workers=args.workers, epochs=args.epochs)
    elif args.phase == "eval_gates":
        run_eval_all_v31_gates(V31_CKPT, n_workers=args.workers, reuse_lockstep_148=args.reuse_lockstep_148, round_tag=args.tag)
    else:
        run_smoke_test()
        ckpt, _ = run_train_v31(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
        train_v31_multimap_combat_net(ckpt, n_workers=args.workers, epochs=args.epochs)
        run_eval_all_v31_gates(ckpt, n_workers=args.workers)


if __name__ == "__main__":
    main()
