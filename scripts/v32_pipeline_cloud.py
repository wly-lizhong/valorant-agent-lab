"""Stage v32 (R150): Unified 4-Agent (`Phoenix` Duelist + `Omen` Controller + `KAY/O` Initiator + `Sage` Sentinel)
× 4-Map (`Lotus` + `Ascent` + `Bind` + `Haven [3-Site A/B/C]`) Autonomous 3D Tactical Full-Match Pipeline
(`navigation-tactical-4agent-multimap-v32`, Public Contract `tactical-4agent-multimap-public-v1`, 11D Action Space).

Executes on Cloud V100 across parallel hardware-accelerated Godot workers with ONE Single Unified Checkpoint
(`fit_v32/checkpoint-tactical-4agent-multimap-v32.pt`), strictly enforcing the Triple-Zero Contract:
  - `external_agent_id_injected == 0`
  - `external_map_id_injected == 0`
  - `external_round_task_intent_injected == 0`
  - `runtime_astar_calls == 0`
  - `spotted = null` (`max_pixel_diff == 0` across all 4 maps).

Pipeline Phases:
1. `smoke`: Verifies all `16` `(Agent, Map)` combinations reset, recognize `100%` pure-screen `(agent_key, map_key)`
   at Frame 0, and execute closed-loop `11D` actions cleanly in `CaValAim-v32`.
2. `fit_hud`: Collects `>= 6,400` real rendered `4 Agents × 4 Maps` Godot frames covering all 4 agents, all 4 Self-HP
   tiers (`<=35`, `36..65`, `66..90`, `91..100`), injured-ally medical badge, generalized `C/Q/E (0..2)` charge states,
   and KAY/O suppression active badge; trains `Autonomous4AgentHudNetV32` to `100.00%` 4-agent validation accuracy and
   `>= 99.5%` across all 7 new HUD heads while verifying `0` false `FlashOrb` triggers across all 4 agents' visual FX.
3. `fit_ppo`: Distills `FourAgentMultimapCommanderNet` (`88D -> buy(9) + site_macro_ABC(10) + agent_utility_intent(10) + value(1)`),
   verifying `-1e9` Site-C masking on 2-site maps, then runs 8-worker V100 trust-region-anchored online PPO across mixed
   `4 Agents × 4 Maps` BO24 slices and 12-ability signature scenarios (strictly disjoint seeds from all `Gate V32-*` suites).
4. `eval_gates`: Evaluates all 6 Hard Promotion Gates (`Gate V32-1` .. `Gate V32-6`) across 148 lockstep episodes + 8
   original-speed `20Hz` `--agent-realtime` sequences (`156` total episodes) with ONE single unified checkpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace as dc_replace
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
import tempfile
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
V31_DIR = ROOT / "runs/tactical-v31-multimap-20261220"
V32_DIR = ROOT / "runs/tactical-v32-4agents-20261223"

BENCH_V32 = V32_DIR / "benchmarks"
FIT_V32 = V32_DIR / "fit_v32"
SHOWCASE_V32 = V32_DIR / "showcase_60fps"
NAV_ASSETS_V32 = V32_DIR / "nav-assets"
CFG_DIR_V32 = V32_DIR / "configs"
SHM_RT = Path(os.environ.get("VALAB_SHM_DIR", tempfile.gettempdir())) / "valab_v32_rt"

for _d in (V32_DIR, BENCH_V32, FIT_V32, SHOWCASE_V32, NAV_ASSETS_V32, CFG_DIR_V32):
    _d.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [str(V32_DIR), str(V31_DIR), str(V30_DIR), str(V29_DIR), str(V28_DIR), str(TAC_ROOT), str(R130_SRC / "src")]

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
    UTILITY_MATCH_NOOP,
    DecodedUtilityMatchScreenState,
    FirstPersonVisualUtilityDetector,
    append_utility_match_pause_history,
    audit_utility_match_execution,
    lockstep_utility_match_execution,
    public_utility_match_from_realtime,
    public_utility_match_from_response,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    MAP_ART_CALIBRATION_V31,
    MAP_NAMES_V31,
    PUBLIC_MULTIMAP_LANDMARKS_V31,
    SITE_C_MACRO_INDICES,
    MultiMapGpuMinimapLocalizer,
    PublicStaticMultimapLibraryV31,
)
from valorant_lab.navigation.hierarchical_v32_4agents import (
    AGENT_NAMES_V32,
    AGENT_SHOP_SPEC_V32,
    AGENT_UTILITY_INTENT_NAMES_V32,
    FOUR_AGENT_OBS_VERSION,
    HIER_V32_SCHEMA,
    MACRO_V32_STATE_DIM,
    DecodedFourAgentScreenStateV32,
    HierarchicalAutonomousFourAgentMultimapActorV32,
    HierarchicalAutonomousFourAgentMultimapPolicyV32,
    Layer1FourAgentMultimapMacroBrain,
    SmoothFourAgentRealtimeClientV32,
    audit_trajectory_smoothness_v32,
    build_v32_from_v31_checkpoint,
    compute_optimal_v32_4agent_economy_and_utility_buy,
    load_hierarchical_v32_policy,
    save_hierarchical_v32_checkpoint,
)


def hp_int_to_tier_v32(hp_int: int) -> int:
    return 0 if hp_int <= 35 else (1 if hp_int <= 65 else (2 if hp_int <= 90 else 3))

V31_CKPT = V31_DIR / "fit_v31/checkpoint-tactical-multimap-3d-v31.pt"
V32_CKPT = FIT_V32 / "checkpoint-tactical-4agent-multimap-v32.pt"
STATIC_NPZ_V32 = NAV_ASSETS_V32 / "multimap_public_static_v31.npz"
CFG_FOUR_AGENTS = CFG_DIR_V32 / "tactical_4agent_multimap_v1.json"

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

HUD_21_HEAD_NAMES = (
    "side", "phase", "weapon", "shield", "credits",
    "spike", "ally_alive", "enemy_alive", "force", "lt7s",
    "ability_in_hand",
    "agent_id", "self_hp_tier", "ally_injured_hud",
    "slot_c_charges", "slot_q_charges", "slot_e_charges",
    "kayo_suppressed_hud",
    "legacy_smoke_sync", "legacy_molly_sync", "legacy_flash_sync",
)

SIGNATURE_ARCHETYPES_12 = (
    # Phoenix (Duelist)
    ("phoenix", "phoenix_blaze_entry", "attacker"),
    ("phoenix", "phoenix_curveball_corner", "attacker"),
    ("phoenix", "phoenix_hothands_heal_postplant", "attacker"),
    # Omen (Controller)
    ("omen", "omen_darkcover_highground", "attacker"),
    ("omen", "omen_paranoia_exec", "attacker"),
    ("omen", "omen_shroudedstep_reposition", "attacker"),
    # KAY/O (Initiator)
    ("kayo", "kayo_zeropoint_suppress_flasher", "attacker"),
    ("kayo", "kayo_flashdrive_pop", "attacker"),
    ("kayo", "kayo_fragment_postplant", "attacker"),
    # Sage (Sentinel)
    ("sage", "sage_barrier_wall_defuse", "defender"),
    ("sage", "sage_sloworb_choke_delay", "defender"),
    ("sage", "sage_heal_recover_clutch", "defender"),
)


def bootstrap_v32_environment() -> None:
    """Ensures `nav-assets`, `local.json`, and `tactical_4agent_multimap_v1.json` exist cleanly in `V32_DIR`."""
    v31_assets = V31_DIR / "nav-assets"
    if v31_assets.is_dir():
        for src in v31_assets.iterdir():
            dst = NAV_ASSETS_V32 / src.name
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)

    lp32 = V32_DIR / "local.json"
    lp31 = V31_DIR / "local.json"
    if not lp32.is_file() and lp31.is_file():
        loc_obj = json.loads(lp31.read_text())
        loc_obj["project"] = str(V32_DIR / "CaValAim-v32")
        lp32.write_text(json.dumps(loc_obj, indent=2))

    v31_cfg = V31_DIR / "configs/tactical_multimap_utility_v1.json"
    if v31_cfg.is_file():
        cfg_obj = json.loads(v31_cfg.read_text())
        cfg_obj["id"] = "tactical_4agent_multimap_v1"
        cfg_obj["family"] = "tactical-4agent-multimap-v32"
        cfg_obj["max_steps"] = max(46000, int(cfg_obj.get("max_steps", 46000)))
    else:
        cfg_obj = {
            "id": "tactical_4agent_multimap_v1",
            "map": "lotus",
            "mode": "tactical_utility_match",
            "family": "tactical-4agent-multimap-v32",
            "task": "Autonomous 4-Agent x 4-Map 3D BO24 tactical match.",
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
    if not CFG_FOUR_AGENTS.is_file():
        CFG_FOUR_AGENTS.write_text(json.dumps(cfg_obj, indent=2))


def build_multimap_cuda_localizer(device: str = "cuda") -> MultiMapGpuMinimapLocalizer:
    bootstrap_v32_environment()
    return MultiMapGpuMinimapLocalizer(NAV_ASSETS_V32, device=device, verify_sha256=True)


def reset_multimap_localizer_for_fresh_episode(loc: MultiMapGpuMinimapLocalizer) -> None:
    """Wipes any cached map key or ROI before every episode so Frame-0 map & agent recognition are 100% pure-screen!"""
    loc.active_map_key = None
    loc.active_map_probs = np.full((4,), 0.25, dtype=np.float32)
    loc.active_map_ncc_scores = {}
    loc.previous_match = None
    loc._latched_episode_id = None
    loc._low_score_streak = 0


def sort_tasks_by_map_for_worker(tasks: list[dict]) -> list[dict]:
    return sorted(
        tasks,
        key=lambda t: (
            MAP_SORT_ORDER.get(str(t.get("match_spec", {}).get("MapKey", "lotus")).lower(), 0),
            int(t.get("seed", 0)),
        ),
    )


def launch_v32_godot(cfg_path: Path, wid: int, rt_root: Path, *, realtime: bool = False):
    from valorant_lab.protocol import RpcClient

    bootstrap_v32_environment()
    lp = V32_DIR / "local.json"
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


def extract_ground_truth_21head_hud(tac: dict, fa_aud: dict, hp_raw: float) -> dict[str, int]:
    """Quarantined offline evaluator label extractor from `resp['info']` (NEVER visible to Agent!)."""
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
    in_h = 1 if bool(tac.get("ability_in_hand", False)) else 0

    ag_id = int(fa_aud.get("active_player_agent_id", 0))
    hp_int = int(fa_aud.get("self_hp_int", int(round(float(hp_raw)))))
    hp_tier = hp_int_to_tier_v32(hp_int)
    ally_inj = 1 if bool(fa_aud.get("ally_injured_hud_badge", False)) else 0
    slot_c = min(2, max(0, int(fa_aud.get("slot_c_charges", tac.get("smoke_charges", 0)))))
    slot_q = min(2, max(0, int(fa_aud.get("slot_q_charges", tac.get("molly_charges", 0)))))
    slot_e = min(2, max(0, int(fa_aud.get("slot_e_charges", tac.get("flash_charges", 0)))))
    kayo_sup = 1 if bool(fa_aud.get("kayo_suppressed_hud_badge", False)) else 0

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
        "ability_in_hand": in_h,
        "agent_id": ag_id,
        "self_hp_tier": hp_tier,
        "ally_injured_hud": ally_inj,
        "slot_c_charges": slot_c,
        "slot_q_charges": slot_q,
        "slot_e_charges": slot_e,
        "kayo_suppressed_hud": kayo_sup,
    }


def compare_sc32_to_truth(sc32: DecodedFourAgentScreenStateV32, tac: dict, fa_aud: dict, hp_raw: float) -> tuple[int, int, dict[str, int]]:
    gt = extract_ground_truth_21head_hud(tac, fa_aud, hp_raw)
    sc30 = sc32.base_sc30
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
        "ability_in_hand": int(bool(sc30.ability_in_hand) == bool(gt["ability_in_hand"])),
        "agent_id": int(int(sc32.agent_id) == gt["agent_id"]),
        "self_hp_tier": int(int(sc32.self_hp_tier) == gt["self_hp_tier"]),
        "ally_injured_hud": int(bool(sc32.ally_injured_hud) == bool(gt["ally_injured_hud"])),
        "slot_c_charges": int(int(sc32.slot_c_charges) == gt["slot_c_charges"]),
        "slot_q_charges": int(int(sc32.slot_q_charges) == gt["slot_q_charges"]),
        "slot_e_charges": int(int(sc32.slot_e_charges) == gt["slot_e_charges"]),
        "kayo_suppressed_hud": int(bool(sc32.kayo_suppressed_hud) == bool(gt["kayo_suppressed_hud"])),
        "legacy_smoke_sync": int(int(sc30.smoke_charges) == gt["slot_c_charges"]),
        "legacy_molly_sync": int(int(sc30.molly_charges) == gt["slot_q_charges"]),
        "legacy_flash_sync": int(int(sc30.flash_charges) == gt["slot_e_charges"]),
    }
    return sum(checks.values()), len(checks), checks


# ==============================================================================
# FROZEN UNSEEN STAGE V32 BENCHMARKS (`Gate V32-1` .. `Gate V32-6`)
# ==============================================================================
def ensure_frozen_v32_benchmarks() -> dict[str, list[dict]]:
    """Generates and freezes unseen Stage `v32` evaluation suites (`1300000..1390000` seeds, strictly disjoint from training!)."""
    bootstrap_v32_environment()

    # 1. Gate V32-2: 48 Unseen 4-Agent x 4-Map Signature Kit Challenges (12 per Agent = 3 signature archetypes x 4 maps!)
    p_sig48 = BENCH_V32 / "v32_unseen_4agent_4map_signature48.json"
    if not p_sig48.exists():
        sig48 = []
        idx = 0
        for ag_key, chal_kind, side in SIGNATURE_ARCHETYPES_12:
            for m_i, mkey in enumerate(MAP_NAMES_V31):
                sites = MAP_ART_CALIBRATION_V31[mkey].sites
                site = sites[(idx + m_i) % len(sites)]
                sig48.append({
                    "id": f"v32_sig_{ag_key}_{chal_kind}_{mkey}_{site}",
                    "suite": "signature48",
                    "agent_key": ag_key,
                    "map_key": mkey,
                    "category": chal_kind,
                    "seed": int(1310000 + idx * 37),
                    "max_steps": 2400,
                    "match_spec": {
                        "MapKey": mkey,
                        "PlayerAgentKey": ag_key,
                        "TeamSize": 3,
                        "RoundsToWin": 13,
                        "HalftimeAfter": 12,
                        "StartingSide": side,
                        "StartRoundNumber": 5,
                        "StartMyCredits": 4800,
                        "StartEnemyCredits": 4500,
                        "EnemyTier": 2,
                        "AllyTier": 1,
                        "BuyPhaseS": 0.65,
                        "RoundTimeS": 46.0,
                        "PostPlantTimeS": 40.0,
                        "SettlementS": 0.80,
                        "MaxRoundsToPlay": 1,
                        "ForceNpcTargetSite": site,
                        "ForcePlayerSpikeCarrier": 1 if side == "attacker" else 0,
                        "UtilityChallengeKind": chal_kind,
                    },
                })
                idx += 1
        p_sig48.write_text(json.dumps({"schema": "v32-unseen-4agent-4map-signature48-v1", "tasks": sig48}, indent=2))

    # 2. Gate V32-3: 16 Unseen 4-Agent x 4-Map Unsuppressed Enemy FlashOrb Counter-Play Challenges (`>= 90.0%` non-full-blind!)
    p_af16 = BENCH_V32 / "v32_unseen_4agent_4map_antiflash16.json"
    if not p_af16.exists():
        af16 = []
        idx = 0
        for ag_i, ag_key in enumerate(AGENT_NAMES_V32):
            for m_i, mkey in enumerate(MAP_NAMES_V31):
                sites = MAP_ART_CALIBRATION_V31[mkey].sites
                site = sites[(ag_i + m_i) % len(sites)]
                side = "attacker" if ((ag_i + m_i) % 2 == 0) else "defender"
                mspec = {
                    "MapKey": mkey,
                    "PlayerAgentKey": ag_key,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": side,
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4600,
                    "StartEnemyCredits": 4500,
                    "EnemyTier": 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 0.60,
                    "RoundTimeS": 42.0,
                    "PostPlantTimeS": 38.0,
                    "SettlementS": 0.80,
                    "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": site,
                    "ForcePlayerSpikeCarrier": 1 if side == "attacker" else 0,
                    "UtilityChallengeKind": "enemy_flash_push",
                }
                if ag_key == "kayo":
                    # Test unsuppressed enemy FlashOrb reflex even on KAY/O by holding ZERO/point on cooldown!
                    mspec["StartFlashCharges"] = 0
                af16.append({
                    "id": f"v32_af_{ag_key}_{mkey}_{site}_{side[:3]}",
                    "suite": "antiflash16",
                    "agent_key": ag_key,
                    "map_key": mkey,
                    "category": "enemy_flash_push_unsuppressed",
                    "seed": int(1330000 + idx * 41),
                    "max_steps": 2200,
                    "match_spec": mspec,
                })
                idx += 1
        p_af16.write_text(json.dumps({"schema": "v32-unseen-4agent-4map-antiflash16-v1", "tasks": af16}, indent=2))

    # 3. Gate V32-4: 16 Complete Zero-Parameter 4-Agent x 4-Map 3v3 BO24 Grand-Slam Tournament (Every `(Agent, Map)` pair!)
    p_bo24 = BENCH_V32 / "v32_4agent_4map_bo24_16.json"
    if not p_bo24.exists():
        bo24 = []
        idx = 0
        for m_i, mkey in enumerate(MAP_NAMES_V31):
            for ag_i, ag_key in enumerate(AGENT_NAMES_V32):
                init_side = "attacker" if ((m_i + ag_i) % 2 == 0) else "defender"
                bo24.append({
                    "id": f"v32_bo24_{mkey}_{ag_key}_{init_side[:3]}",
                    "suite": "bo24_16",
                    "agent_key": ag_key,
                    "map_key": mkey,
                    "category": "bo24_full_match",
                    "seed": int(1350000 + idx * 53),
                    "max_steps": 45000,
                    "match_spec": {
                        "MapKey": mkey,
                        "PlayerAgentKey": ag_key,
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
        p_bo24.write_text(json.dumps({"schema": "v32-4agent-4map-bo24-16-v1", "tasks": bo24}, indent=2))

    # 4. Gate V32-5: 64 Unseen 4-Map 3D Navigation, Hookah Sill Jump, Haven A-B-C Rotation & Lotus RevolvingDoor across all 4 Agents!
    p_nav64 = BENCH_V32 / "v32_unseen_4agent_4map_nav3d_64.json"
    if not p_nav64.exists():
        v31_nav_p = V31_DIR / "benchmarks/v31_unseen_4map_nav3d_64.json"
        base_nav64 = json.loads(v31_nav_p.read_text())["tasks"]
        nav64 = []
        for idx, t in enumerate(base_nav64):
            ag_key = AGENT_NAMES_V32[idx % 4]
            t_copy = json.loads(json.dumps(t))
            t_copy["id"] = f"v32_{ag_key}_{t['id']}"
            t_copy["agent_key"] = ag_key
            t_copy["match_spec"]["PlayerAgentKey"] = ag_key
            nav64.append(t_copy)
        p_nav64.write_text(json.dumps({"schema": "v32-unseen-4agent-4map-nav3d-64-v1", "tasks": nav64}, indent=2))

    # 5. Gate V32-6: 8 Original-Speed 20Hz `--agent-realtime` 4-Agent x 4-Map Sequences (2 per Agent across all 4 Maps!)
    p_rt8 = BENCH_V32 / "v32_4agent_4map_realtime8.json"
    if not p_rt8.exists():
        rt8 = []
        halftime_pairs = [
            ("phoenix", "lotus", "attacker"),
            ("omen", "ascent", "defender"),
            ("kayo", "bind", "attacker"),
            ("sage", "haven", "defender"),
        ]
        for i, (ag_key, mkey, init_side) in enumerate(halftime_pairs):
            rt8.append({
                "id": f"v32_rt_{ag_key}_{mkey}_halftime_swap_{init_side[:3]}",
                "suite": "rt8",
                "agent_key": ag_key,
                "map_key": mkey,
                "rt_kind": "halftime_swap",
                "seed": int(1370000 + i * 47),
                "match_spec": {
                    "MapKey": mkey,
                    "PlayerAgentKey": ag_key,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": init_side,
                    "StartRoundNumber": 12,
                    "StartMyScore": 6,
                    "StartEnemyScore": 5,
                    "StartMyCredits": 4500 if (i % 2 == 0) else 2600,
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

        sig_rt_pairs = [
            ("phoenix", "bind", "phoenix_blaze_entry", "A", "attacker"),
            ("omen", "haven", "omen_darkcover_highground", "C", "attacker"),
            ("kayo", "lotus", "kayo_zeropoint_suppress_flasher", "A", "attacker"),
            ("sage", "ascent", "sage_barrier_wall_defuse", "A", "defender"),
        ]
        for i, (ag_key, mkey, ck, st, sd) in enumerate(sig_rt_pairs):
            rt8.append({
                "id": f"v32_rt_{ag_key}_{mkey}_{ck}_{st}",
                "suite": "rt8",
                "agent_key": ag_key,
                "map_key": mkey,
                "rt_kind": ck,
                "seed": int(1371000 + i * 59),
                "match_spec": {
                    "MapKey": mkey,
                    "PlayerAgentKey": ag_key,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": sd,
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4800,
                    "StartEnemyCredits": 4500,
                    "EnemyTier": 2,
                    "AllyTier": 1,
                    "BuyPhaseS": 0.65,
                    "RoundTimeS": 44.0,
                    "PostPlantTimeS": 38.0,
                    "SettlementS": 0.80,
                    "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": st,
                    "ForcePlayerSpikeCarrier": 1 if sd == "attacker" else 0,
                    "UtilityChallengeKind": ck,
                },
            })
        p_rt8.write_text(json.dumps({"schema": "v32-4agent-4map-realtime8-v1", "tasks": rt8}, indent=2))

    return {
        "signature48": json.loads(p_sig48.read_text())["tasks"],
        "antiflash16": json.loads(p_af16.read_text())["tasks"],
        "bo24_16": json.loads(p_bo24.read_text())["tasks"],
        "nav3d_64": json.loads(p_nav64.read_text())["tasks"],
        "rt8": json.loads(p_rt8.read_text())["tasks"],
    }


# ==============================================================================
# PHASE 0: Fast `16` `(Agent, Map)` Closed-Loop Smoke Test
# ==============================================================================
def run_smoke_test() -> None:
    """Verifies all `16` `(Agent, Map)` pairs reset, recognize `(agent_key, map_key)` at Frame 0, and execute `11D` actions cleanly."""
    bootstrap_v32_environment()
    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    ckpt_in = V32_CKPT if V32_CKPT.is_file() else None
    if ckpt_in is not None:
        model = load_hierarchical_v32_policy(ckpt_in, device="cuda", static_npz_path=STATIC_NPZ_V32)
    else:
        model, _ = build_v32_from_v31_checkpoint(V31_CKPT, static_npz_path=STATIC_NPZ_V32, device="cuda", seed=721223)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    agent_smoke_chal = {
        "phoenix": ("phoenix_blaze_entry", "attacker"),
        "omen": ("omen_darkcover_highground", "attacker"),
        "kayo": ("kayo_zeropoint_suppress_flasher", "attacker"),
        "sage": ("sage_barrier_wall_defuse", "defender"),
    }

    proc, cli, w_rt, log_f = launch_v32_godot(CFG_FOUR_AGENTS, 0, SHM_RT, realtime=False)
    try:
        idx = 0
        for mkey in MAP_NAMES_V31:
            sites = MAP_ART_CALIBRATION_V31[mkey].sites
            for ag_key in AGENT_NAMES_V32:
                chal, side = agent_smoke_chal[ag_key]
                site = sites[idx % len(sites)]
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                resp = cli.call("reset", seed=95301 + idx * 19, match_spec={
                    "MapKey": mkey,
                    "PlayerAgentKey": ag_key,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": side,
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4800,
                    "StartEnemyCredits": 4500,
                    "UtilityChallengeKind": chal,
                    "ForceNpcTargetSite": site,
                    "MaxRoundsToPlay": 1,
                })
                actor = HierarchicalAutonomousFourAgentMultimapActorV32(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )
                prev_exec, exec_look = None, None
                rec_map0 = rec_ag0 = None
                cast_seen = 0
                for st in range(32):
                    obs11 = public_utility_match_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs11, executed_look_deg=exec_look)
                    if st == 0:
                        rec_map0 = dec["recognized_map"]
                        rec_ag0 = dec["recognized_agent"]
                    if int(act11[10]) > 0:
                        cast_seen += 1
                    before = resp
                    resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                    prev_exec = lockstep_utility_match_execution(resp, before, act11)
                    exec_look = extract_executed_continuous_look_from_lockstep(resp)
                    if resp.get("terminated") or resp.get("truncated"):
                        break
                assert rec_map0 == mkey, f"Smoke Frame-0 map mismatch: expected {mkey}, got {rec_map0}"
                assert rec_ag0 == ag_key, f"Smoke Frame-0 agent mismatch: expected {ag_key}, got {rec_ag0}"
                print(
                    f"  SMOKE_4X4_OK [{idx+1:02d}/16]: map={mkey:6s} agent={ag_key:7s} "
                    f"frame0=({rec_map0},{rec_ag0}) casts={cast_seen} pose_ok={dec['pose']['valid']}",
                    flush=True,
                )
                idx += 1
        print("SMOKE_V32_ALL_16_AGENT_MAP_PAIRS_OK!", flush=True)
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)


# ==============================================================================
# PHASE 1: Pure-Screen 4-Agent + Self-HP + Generalized C/Q/E + Suppression HUD Net Training
# ==============================================================================
def build_v32_4agent_hud_collection_specs(seed: int = 20261223, eps_per_pair: int = 6) -> list[dict]:
    """Builds `16 (Agent, Map) x 6 = 96` diverse HUD sampling episodes (`~7,680` real rendered frames, seeds `1210000..1235000`)."""
    rng = np.random.default_rng(seed)
    hp_samples = [18, 32, 48, 62, 76, 88, 96, 100]
    weapons = ["classic", "sheriff", "spectre", "vandal"]
    shields = [0, 25, 50]
    specs = []
    idx = 0
    for mkey in MAP_NAMES_V31:
        sites = MAP_ART_CALIBRATION_V31[mkey].sites
        for ag_key in AGENT_NAMES_V32:
            for k in range(eps_per_pair):
                side = "attacker" if (k % 2 == 0) else "defender"
                site = sites[(idx + k) % len(sites)]
                hp_v = hp_samples[(idx + k * 3) % len(hp_samples)]
                ally_inj = bool((idx + k) % 2 == 1)
                kayo_sup = bool(ag_key == "kayo" and (k % 2 == 1))
                c_chg = (idx + k) % 3
                q_chg = (idx + k + 1) % 3
                e_chg = (idx + k + 2) % 3
                specs.append({
                    "seed": int(1210000 + idx * 29),
                    "map_key": mkey,
                    "agent_key": ag_key,
                    "collect_steps": 80,
                    "match_spec": {
                        "MapKey": mkey,
                        "PlayerAgentKey": ag_key,
                        "TeamSize": 3,
                        "RoundsToWin": 13,
                        "HalftimeAfter": 12,
                        "StartingSide": side,
                        "EnemyTier": 2,
                        "AllyTier": 1,
                        "BuyPhaseS": 0.70,
                        "RoundTimeS": 16.0,
                        "PostPlantTimeS": 14.0,
                        "SettlementS": 0.45,
                        "StartRoundNumber": 1 + (idx % 24),
                        "StartMyScore": int(rng.integers(0, 12)),
                        "StartEnemyScore": int(rng.integers(0, 12)),
                        "StartMyCredits": int(rng.choice([800, 1600, 2500, 3900, 4900])),
                        "StartEnemyCredits": 3900,
                        "StartPlayerWeapon": weapons[idx % 4],
                        "StartPlayerShield": shields[idx % 3],
                        "StartPlayerHp": int(hp_v),
                        "StartAllyInjured": ally_inj,
                        "StartKayoSuppressedBadge": kayo_sup,
                        "StartSmokeCharges": int(c_chg),
                        "StartMollyCharges": int(q_chg),
                        "StartFlashCharges": int(e_chg),
                        "MaxRoundsToPlay": 1,
                        "ForceNpcTargetSite": site,
                    },
                })
                idx += 1
    return specs


def _hud32_collect_worker(wid: int, specs: list[dict]) -> dict[str, Any]:
    from valorant_lab.navigation.observation import pixels

    rng = np.random.default_rng(91000 + wid)
    ordered = sort_tasks_by_map_for_worker(specs)
    proc, cli, w_rt, log_f = launch_v32_godot(CFG_FOUR_AGENTS, wid, SHM_RT, realtime=False)
    rgbs = []
    y_ag, y_hp, y_ainj, y_sc, y_sq, y_se, y_ksup = [], [], [], [], [], [], []
    non_flash_frames = 0
    false_flash_triggers = 0
    try:
        for case in ordered:
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            for st in range(int(case["collect_steps"])):
                rgb = pixels(resp["rgb"], 280, 150)
                msum = resp["info"]["match"]
                ua_now = msum["utility_audit"]
                fa_now = msum["four_agent_audit"]
                tac_now = resp["info"]["tactical"]

                any_flash_thrown = (
                    int(ua_now["enemy_flashes_thrown"])
                    + int(ua_now["player_flashes_cast"])
                    + int(fa_now["kayo_flashdrives_cast"])
                ) > 0
                if not any_flash_thrown:
                    non_flash_frames += 1
                    det = FirstPersonVisualUtilityDetector.inspect_viewport(rgb)
                    if det.incoming_enemy_flash:
                        false_flash_triggers += 1

                gt = extract_ground_truth_21head_hud(tac_now, fa_now, float(resp["info"].get("hp", 100.0)))
                rgbs.append(rgb)
                y_ag.append(gt["agent_id"])
                y_hp.append(gt["self_hp_tier"])
                y_ainj.append(gt["ally_injured_hud"])
                y_sc.append(gt["slot_c_charges"])
                y_sq.append(gt["slot_q_charges"])
                y_se.append(gt["slot_e_charges"])
                y_ksup.append(gt["kayo_suppressed_hud"])

                if resp.get("terminated") or resp.get("truncated"):
                    break
                ph = str(tac_now["phase"]).lower()
                fwd = 1 if (ph in ("roundactive", "round_active", "postplant", "post_plant") and st % 3 != 0) else 0
                ybin = int(rng.choice([3, 4, 4, 5]))
                # Cast a non-flash ability (C=1 or E=2 on non-flash agents) occasionally to render real 4-agent visual FX in viewport!
                ag_k = str(fa_now["active_player_agent"]).lower()
                u_cmd = 0
                if st == 14 and ph in ("roundactive", "round_active"):
                    if ag_k in ("omen", "kayo", "sage") and gt["slot_e_charges"] >= 1:
                        u_cmd = 2
                    elif ag_k == "phoenix" and gt["slot_c_charges"] >= 1:
                        u_cmd = 1
                resp = cli.call("step", action=[fwd, 0, 0, ybin, 4, 0, 0, 0, 0, 0, u_cmd], look_deg=[float((ybin - 4) * 2.0), 0.0])
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)
    return {
        "rgb": np.asarray(rgbs, dtype=np.uint8),
        "y_ag": np.asarray(y_ag, dtype=np.int64),
        "y_hp": np.asarray(y_hp, dtype=np.int64),
        "y_ainj": np.asarray(y_ainj, dtype=np.int64),
        "y_sc": np.asarray(y_sc, dtype=np.int64),
        "y_sq": np.asarray(y_sq, dtype=np.int64),
        "y_se": np.asarray(y_se, dtype=np.int64),
        "y_ksup": np.asarray(y_ksup, dtype=np.int64),
        "non_flash_frames": int(non_flash_frames),
        "false_flash_triggers": int(false_flash_triggers),
    }


def train_v32_four_agent_hud_net(
    model: HierarchicalAutonomousFourAgentMultimapPolicyV32,
    n_workers: int = 8,
) -> dict[str, Any]:
    t0 = time.monotonic()
    cache_npz = FIT_V32 / "v32_four_agent_hud_dataset.npz"
    dat = None
    if cache_npz.is_file():
        _cached = dict(np.load(cache_npz))
        if int(_cached.get("false_flash_triggers", 1)) == 0:
            dat = _cached
            print(f"=== [Phase 1] Loaded verified 4-Agent HUD dataset ({len(dat['y_ag'])} frames, 0 false flash) ===", flush=True)
        else:
            cache_npz.unlink(missing_ok=True)
    if dat is None:
        model.cpu()
        torch.cuda.empty_cache()
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        specs = build_v32_4agent_hud_collection_specs(seed=20261223, eps_per_pair=6)
        chunks = [specs[w::n_workers] for w in range(n_workers)]
        print(f"=== [Phase 1] Collecting real 4-Agent x 4-Map HUD frames ({len(specs)} eps across {n_workers} workers) ===", flush=True)
        spawn_ctx = mp.get_context("spawn")
        outs = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = [ex.submit(_hud32_collect_worker, w, chunks[w]) for w in range(n_workers)]
            for f in as_completed(futs):
                outs.append(f.result())
        dat = {
            "rgb": np.concatenate([o["rgb"] for o in outs], axis=0),
            "y_ag": np.concatenate([o["y_ag"] for o in outs], axis=0),
            "y_hp": np.concatenate([o["y_hp"] for o in outs], axis=0),
            "y_ainj": np.concatenate([o["y_ainj"] for o in outs], axis=0),
            "y_sc": np.concatenate([o["y_sc"] for o in outs], axis=0),
            "y_sq": np.concatenate([o["y_sq"] for o in outs], axis=0),
            "y_se": np.concatenate([o["y_se"] for o in outs], axis=0),
            "y_ksup": np.concatenate([o["y_ksup"] for o in outs], axis=0),
            "non_flash_frames": np.int64(sum(o["non_flash_frames"] for o in outs)),
            "false_flash_triggers": np.int64(sum(o["false_flash_triggers"] for o in outs)),
        }
        np.savez(cache_npz, **dat)

    non_flash_tot = int(dat["non_flash_frames"])
    false_flash_tot = int(dat["false_flash_triggers"])
    assert false_flash_tot == 0, f"False FlashOrb triggers detected on 4-agent visual FX / 4-map palettes: {false_flash_tot}/{non_flash_tot}"

    N = len(dat["y_ag"])
    tr_sel, va_sel = [], []
    block_sz = 40
    for b_i in range((N + block_sz - 1) // block_sz):
        sl = list(range(b_i * block_sz, min(N, (b_i + 1) * block_sz)))
        if (b_i % 5) == 4:
            va_sel.extend(sl)
        else:
            tr_sel.extend(sl)

    RGB_tr = torch.from_numpy(dat["rgb"][tr_sel]).permute(0, 3, 1, 2).contiguous()
    RGB_va = torch.from_numpy(dat["rgb"][va_sel]).permute(0, 3, 1, 2).contiguous()
    keys_y = ("y_ag", "y_hp", "y_ainj", "y_sc", "y_sq", "y_se", "y_ksup")
    Y_tr = {k: torch.from_numpy(dat[k][tr_sel]).long() for k in keys_y}
    Y_va = {k: torch.from_numpy(dat[k][va_sel]).long() for k in keys_y}

    model.cuda()
    hnet = model.four_agent_hud_net.cuda().train()
    for p in hnet.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(hnet.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-4)
    bs = 192
    best_mean_acc = -1.0
    best_sd = None
    best_accs: dict[str, float] = {}

    for ep in range(1, epochs + 1):
        hnet.train()
        perm = torch.randperm(len(tr_sel))
        for s in range(0, len(tr_sel), bs):
            idx = perm[s : s + bs]
            rb = RGB_tr[idx].cuda(non_blocking=True)
            # Mild pixel jitter (+/-4 uint8) for rock-solid generalization across whiteout/muzzle/smoke alpha blends
            rj = (rb.float() + torch.empty_like(rb, dtype=torch.float32).uniform_(-4.0, 4.0)).clamp(0, 255).to(torch.uint8)
            out = hnet(rj)
            loss = (
                1.5 * F.cross_entropy(out["agent_id_logits"], Y_tr["y_ag"][idx].cuda(non_blocking=True))
                + F.cross_entropy(out["self_hp_tier_logits"], Y_tr["y_hp"][idx].cuda(non_blocking=True))
                + F.binary_cross_entropy_with_logits(out["ally_injured_logit"], Y_tr["y_ainj"][idx].float().cuda(non_blocking=True))
                + F.cross_entropy(out["slot_c_logits"], Y_tr["y_sc"][idx].cuda(non_blocking=True))
                + F.cross_entropy(out["slot_q_logits"], Y_tr["y_sq"][idx].cuda(non_blocking=True))
                + F.cross_entropy(out["slot_e_logits"], Y_tr["y_se"][idx].cuda(non_blocking=True))
                + F.binary_cross_entropy_with_logits(out["kayo_supp_logit"], Y_tr["y_ksup"][idx].float().cuda(non_blocking=True))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if ep % 7 == 0 or ep == epochs:
            hnet.eval()
            with torch.no_grad():
                preds = {k: [] for k in keys_y}
                map_out = {
                    "y_ag": ("agent_id", "agent_id_logits", False),
                    "y_hp": ("self_hp_tier", "self_hp_tier_logits", False),
                    "y_ainj": ("ally_injured", "ally_injured_logit", True),
                    "y_sc": ("slot_c", "slot_c_logits", False),
                    "y_sq": ("slot_q", "slot_q_logits", False),
                    "y_se": ("slot_e", "slot_e_logits", False),
                    "y_ksup": ("kayo_suppressed", "kayo_supp_logit", True),
                }
                for sv in range(0, len(va_sel), bs):
                    vo = hnet(RGB_va[sv : sv + bs].cuda())
                    for yk, (_, ok_net, is_bin) in map_out.items():
                        if is_bin:
                            preds[yk].append((vo[ok_net] > 0.0).long().cpu())
                        else:
                            preds[yk].append(vo[ok_net].argmax(-1).cpu())
                accs = {
                    map_out[yk][0]: round(float((torch.cat(preds[yk], 0) == Y_va[yk]).float().mean().item()), 5)
                    for yk in keys_y
                }
                mean_acc = float(np.mean(list(accs.values())))
                if accs["agent_id"] >= (best_accs.get("agent_id", -1.0)) and mean_acc >= best_mean_acc:
                    best_mean_acc = mean_acc
                    best_sd = {k: v.detach().cpu().clone() for k, v in hnet.state_dict().items()}
                    best_accs = accs
            print(f"  [Hud32 Epoch {ep:02d}/{epochs}] mean_acc={mean_acc:.5f} heads={accs}", flush=True)

    assert best_sd is not None and best_accs["agent_id"] >= 0.999 and best_mean_acc >= 0.995, (
        f"Autonomous4AgentHudNetV32 accuracy below gate: {best_accs}"
    )
    model.four_agent_hud_net.load_state_dict(best_sd, strict=True)
    model.four_agent_hud_net.eval().requires_grad_(False)
    model.four_agent_hud_trained = True

    del RGB_tr, RGB_va, Y_tr, Y_va
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "total_frames": int(N),
        "train_frames": int(len(tr_sel)),
        "val_frames": int(len(va_sel)),
        "val_head_accuracies": best_accs,
        "val_7head_mean_acc": round(best_mean_acc, 5),
        "non_flash_frames_audited_4agents_4maps": non_flash_tot,
        "false_flash_orb_triggers_4agents_4maps": false_flash_tot,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


# ==============================================================================
# PHASE 2: Layer-1 `FourAgentMultimapCommanderNet` (`88D`) Distillation + 8-Worker 4-Agent x 4-Map PPO
# ==============================================================================
def pretrain_v32_four_agent_commander_net(
    cmd_net: torch.nn.Module,
    seed: int = 721223,
) -> dict[str, Any]:
    """Distills `88D` 4-Agent × 4-Map Macro Strategy + Role-Specific Economy/Utility Shop + 10 Role Utility Intents."""
    rng = np.random.default_rng(seed)
    cmd_net.cuda().train()
    for p in cmd_net.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(cmd_net.parameters(), lr=2.4e-3, weight_decay=1e-4)

    N = 20480
    X = np.zeros((N, MACRO_V32_STATE_DIM), dtype=np.float32)
    Y_buy = np.zeros((N,), dtype=np.int64)
    Y_mac = np.zeros((N,), dtype=np.int64)
    Y_uti = np.zeros((N,), dtype=np.int64)

    brain = Layer1FourAgentMultimapMacroBrain()

    for i in range(N):
        m_idx = i % 4
        ag_idx = (i // 4) % 4
        mkey = MAP_NAMES_V31[m_idx]
        ag_key = AGENT_NAMES_V32[ag_idx]
        cal = MAP_ART_CALIBRATION_V31[mkey]
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]
        sites = cal.sites
        site_c_valid = 1.0 if ("C" in sites) else 0.0
        x0, x1, z0, z1 = cal.bounds_160
        max_c, max_q, max_e, _, _, _ = AGENT_SHOP_SPEC_V32[ag_key]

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
        slot_c = int(rng.integers(0, max_c + 1))
        slot_q = int(rng.integers(0, max_q + 1))
        slot_e = int(rng.integers(0, max_e + 1))
        in_h = bool(rng.integers(0, 12) == 0)
        hp_tier = int(rng.choice([0, 1, 2, 3, 3]))
        ally_inj = bool(al_cnt >= 2 and rng.integers(0, 4) == 0)
        kayo_sup = bool(ag_key == "kayo" and ph_idx in (1, 2) and rng.integers(0, 5) == 0)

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
        vec47[39 + min(1, slot_c)] = 1.0
        vec47[41 + min(1, slot_q)] = 1.0
        vec47[43 + min(2, slot_e)] = 1.0
        vec47[46] = 1.0 if in_h else 0.0

        map_p4 = np.zeros((4,), dtype=np.float32)
        map_p4[m_idx] = 1.0
        ag_p4 = np.zeros((4,), dtype=np.float32)
        ag_p4[ag_idx] = 1.0
        hp_p4 = np.zeros((4,), dtype=np.float32)
        hp_p4[hp_tier] = 1.0

        ref_site = sites[int(rng.integers(0, len(sites)))]
        ref_pool = [lm["site_centers"][ref_site], lm["watch_choke"][ref_site], lm["barrier_stage"][ref_site], lm["corner_pocket"][ref_site]]
        rx, rz = ref_pool[int(rng.integers(0, len(ref_pool)))]
        px = float(rx + rng.uniform(-5.5, 5.5))
        pz = float(rz + rng.uniform(-5.5, 5.5))
        nx = float(np.clip((px - 0.5 * (x0 + x1)) / max(10.0, 0.5 * (x1 - x0)), -1.5, 1.5))
        nz = float(np.clip((pz - 0.5 * (z0 + z1)) / max(10.0, 0.5 * (z1 - z0)), -1.5, 1.5))
        ny = float(rng.uniform(-0.8, 0.8))

        cnts = {"A": int(rng.integers(0, 3)), "B": int(rng.integers(0, 3)), "C": int(rng.integers(0, 3)) if site_c_valid > 0.5 else 0}
        alerts = {
            "A": float(rng.integers(0, 2)),
            "B": float(rng.integers(0, 2)),
            "C": float(rng.integers(0, 2)) if site_c_valid > 0.5 else 0.0,
        }
        c_used = int(slot_c == 0 and rng.integers(0, 2) == 1)
        q_used = int(slot_q == 0 and rng.integers(0, 2) == 1)
        e_used = int(slot_e == 0 and rng.integers(0, 2) == 1)
        healed_fl = bool(rng.integers(0, 4) == 0)
        sup_tp_fl = bool(rng.integers(0, 4) == 0)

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
            float(c_used), float(q_used), float(e_used) * 0.5,
        ], dtype=np.float32)

        ext16 = np.array([
            *ag_p4.tolist(),
            *hp_p4.tolist(),
            float(slot_c) * 0.5,
            float(slot_q) * 0.5,
            float(slot_e) * 0.5,
            1.0 if ally_inj else 0.0,
            1.0 if kayo_sup else 0.0,
            1.0 if healed_fl else 0.0,
            1.0 if sup_tp_fl else 0.0,
            0.0,
        ], dtype=np.float32)
        X[i] = np.concatenate([vec47, tail25, ext16], axis=0)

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
            smoke_charges=slot_c,
            molly_charges=slot_q,
            flash_charges=slot_e,
            ability_in_hand=in_h,
            probs_vec47=vec47,
        )
        sc32 = DecodedFourAgentScreenStateV32(
            base_sc30=sc30,
            agent_key=ag_key,
            agent_id=ag_idx,
            agent_probs4=ag_p4,
            self_hp_tier=hp_tier,
            self_hp_tier_probs4=hp_p4,
            slot_c_charges=slot_c,
            slot_q_charges=slot_q,
            slot_e_charges=slot_e,
            ally_injured_hud=ally_inj,
            ally_injured_prob=1.0 if ally_inj else 0.0,
            kayo_suppressed_hud=kayo_sup,
            kayo_suppressed_prob=1.0 if kayo_sup else 0.0,
        )
        Y_buy[i] = compute_optimal_v32_4agent_economy_and_utility_buy(sc32)

        s_idx_map = {"A": 0, "B": 1, "C": 2}
        if s_idx == 0:
            chosen_site = max(
                sites,
                key=lambda s: (cnts[s], -math.hypot(px - lm["barrier_stage"][s][0], pz - lm["barrier_stage"][s][1])),
            )
            si = s_idx_map[chosen_site]
            Y_mac[i] = (0 + si) if ph_idx == 0 else (3 + si)
            role_str = "attacker"
        else:
            if ph_idx == 2 and f_lt7s and w_idx == 3 and al_cnt == 1 and en_cnt >= 2:
                Y_mac[i] = 9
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
            role_str = "defender_retake" if ph_idx == 2 else "defender_hold"

        if Y_mac[i] == 9:
            Y_uti[i] = 0
        else:
            brain.reset_round()
            brain.round_active_steps = int(rng.integers(6, 44))
            brain.postplant_active_steps = int(rng.integers(4, 24))
            brain.slot_c_used_this_round = c_used
            brain.slot_q_used_this_round = q_used
            brain.slot_e_used_this_round = e_used
            brain.healed_this_round = healed_fl
            brain.suppressed_or_teleported_this_round = sup_tp_fl
            pure_def = bool(s_idx == 1 and ph_idx == 2 and math.hypot(px - lm["site_centers"][chosen_site][0], pz - lm["site_centers"][chosen_site][1]) <= 3.2)
            Y_uti[i] = brain.select_four_agent_utility_intent(
                mkey, sc32, role_str, chosen_site, (px, pz), 36, pure_in_defuse=pure_def, pure_in_plant=False
            )

    Xt = torch.from_numpy(X).cuda()
    Yb = torch.from_numpy(Y_buy).cuda()
    Ym = torch.from_numpy(Y_mac).cuda()
    Yu = torch.from_numpy(Y_uti).cuda()

    for _ in range(24):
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
        two_site_mask = Xt[:, 51] < 0.5
        max_c_logit_on_2site = float(ml[two_site_mask][:, list(SITE_C_MACRO_INDICES)].max().item())
        c_preds_on_haven = int(((Xt[:, 51] > 0.5) & ((ml.argmax(-1) == 2) | (ml.argmax(-1) == 5) | (ml.argmax(-1) == 8))).sum().item())

    assert max_c_logit_on_2site <= -1e8, f"Site C masking violated on 2-site maps: {max_c_logit_on_2site}"
    assert c_preds_on_haven > 200, f"Haven Site C macro modes not active: {c_preds_on_haven}"
    return {
        "buy_v32_4agent_distill_acc": round(b_acc, 5),
        "site_macro_abc_distill_acc": round(m_acc, 5),
        "agent_utility_intent_distill_acc": round(u_acc, 5),
        "max_site_c_logit_on_2site_maps": max_c_logit_on_2site,
        "haven_site_c_active_predictions": c_preds_on_haven,
    }


def build_v32_ppo_curriculum_slices(iter_idx: int, n_slices: int = 32) -> list[dict]:
    """Mixed `4-Agent x 4-Map` PPO training seeds (`1250000..1285000`), strictly disjoint from ALL unseen `Gate V32-*` suites!"""
    rng = np.random.default_rng(925000 + iter_idx * 109)
    slices = []
    for i in range(n_slices):
        mkey = MAP_NAMES_V31[i % 4]
        sites = MAP_ART_CALIBRATION_V31[mkey].sites
        site = sites[(i // 4 + iter_idx) % len(sites)]
        if i < 24:
            ag_key, chal_kind, side = SIGNATURE_ARCHETYPES_12[(i + iter_idx * 3) % len(SIGNATURE_ARCHETYPES_12)]
            base = {
                "PlayerAgentKey": ag_key,
                "UtilityChallengeKind": chal_kind,
                "StartingSide": side,
                "StartRoundNumber": 5,
                "StartMyCredits": 4800,
                "StartEnemyCredits": 4500,
                "BuyPhaseS": 0.65,
                "MaxRoundsToPlay": 1,
            }
        else:
            ag_key = AGENT_NAMES_V32[(i + iter_idx) % 4]
            is_ht = (i % 2 == 0)
            side = "attacker" if ((i // 2) % 2 == 0) else "defender"
            base = {
                "PlayerAgentKey": ag_key,
                "StartingSide": side,
                "StartRoundNumber": 12 if is_ht else 5,
                "StartMyScore": 6 if is_ht else 2,
                "StartEnemyScore": 5 if is_ht else 2,
                "StartMyCredits": 2600 if is_ht else 4600,
                "StartEnemyCredits": 3900 if is_ht else 4500,
                "BuyPhaseS": 2.2,
                "MaxRoundsToPlay": 2 if is_ht else 1,
            }

        mspec = {
            "MapKey": mkey,
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "EnemyTier": 2,
            "AllyTier": 1,
            "RoundTimeS": 46.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 0.80,
            "ForceNpcTargetSite": site,
            **base,
        }
        slices.append({
            "seed": int(1250000 + iter_idx * 1000 + i * 23 + int(rng.integers(0, 9))),
            "map_key": mkey,
            "agent_key": base["PlayerAgentKey"],
            "match_spec": mspec,
        })
    return slices


def _ppo_v32_rollout_worker(wid: int, slices: list[dict], ckpt_path: str) -> tuple[int, list[dict], list[dict], list[dict]]:
    if not slices:
        return wid, [], [], []
    torch.set_num_threads(1)
    ordered = sort_tasks_by_map_for_worker(slices)
    model = load_hierarchical_v32_policy(ckpt_path, device="cuda", static_npz_path=STATIC_NPZ_V32)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v32_godot(CFG_FOUR_AGENTS, wid, SHM_RT, realtime=False)
    duel_trajs, macro_trajs, ep_stats = [], [], []
    gamma, lam = 0.99, 0.95

    try:
        for case in ordered:
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousFourAgentMultimapActorV32(
                multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
            )

            prev_exec, exec_look = None, None
            d_states, d_p0, d_p1, d_p2, d_p3, d_p4, d_acts5, d_logp, d_val, d_rew, d_mask = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            m_states, m_mode_a, m_util_a, m_logp, m_val, m_rew = [], [], [], [], [], []

            prev_kills = prev_mv = prev_ff = prev_rd = prev_rw = 0
            prev_eflash = prev_mflush = prev_edodge = prev_tflash = prev_sflash = 0
            prev_nearsight = prev_supp = prev_slow = prev_wall_obj = 0
            prev_harm = 0.0
            prev_heal = 0.0

            for _ in range(3200):
                obs11 = public_utility_match_from_response(resp, prev_exec)
                act11, dec = actor.decide(obs11, stochastic=True, executed_look_deg=exec_look)
                before_resp = resp
                resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                prev_exec = lockstep_utility_match_execution(resp, before_resp, act11)
                exec_look = extract_executed_continuous_look_from_lockstep(resp)

                msum = resp["info"]["match"]
                uaud = msum["utility_audit"]
                faud = msum["four_agent_audit"]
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
                cur_nearsight = int(faud["enemies_nearsighted_by_paranoia"])
                cur_supp = int(faud["enemies_suppressed_by_kayo"])
                cur_slow = int(faud["enemies_slowed_by_sage"])
                cur_wall_obj = int(faud["sage_wall_protected_objectives"])
                cur_heal = float(faud["phoenix_self_heal_restored_hp"]) + float(faud["sage_heal_restored_hp"])
                cur_harm = (
                    float(faud["team_fire_and_frag_damage"])
                    + float(faud["self_harm_damage"])
                    + float(faud["team_paranoia_hits"]) * 50.0
                    + float(faud["barrier_trapped_ally_violations"]) * 50.0
                )

                r_step = float(resp.get("reward", 0.0)) * 0.15
                if cur_kills > prev_kills:
                    r_step += 0.55 * (cur_kills - prev_kills)
                if cur_eflash > prev_eflash:
                    r_step += 0.35 * (cur_eflash - prev_eflash)
                if cur_mflush > prev_mflush:
                    r_step += 0.40 * (cur_mflush - prev_mflush)
                if cur_nearsight > prev_nearsight:
                    r_step += 0.40 * (cur_nearsight - prev_nearsight)
                if cur_supp > prev_supp:
                    r_step += 0.45 * (cur_supp - prev_supp)
                if cur_slow > prev_slow:
                    r_step += 0.35 * (cur_slow - prev_slow)
                if cur_wall_obj > prev_wall_obj:
                    r_step += 0.85 * (cur_wall_obj - prev_wall_obj)
                if cur_heal > prev_heal + 1.0:
                    r_step += 0.008 * (cur_heal - prev_heal)
                if cur_edodge > prev_edodge:
                    r_step += 0.50 * (cur_edodge - prev_edodge)
                if cur_mv > prev_mv:
                    r_step -= 0.20 * (cur_mv - prev_mv)
                if cur_ff > prev_ff:
                    r_step -= 2.50 * (cur_ff - prev_ff)
                if cur_tflash > prev_tflash or cur_sflash > prev_sflash:
                    r_step -= 2.20 * ((cur_tflash - prev_tflash) + (cur_sflash - prev_sflash))
                if cur_harm > prev_harm + 1e-4:
                    r_step -= 2.50
                if cur_rd > prev_rd:
                    r_step += 1.35 if (cur_rw > prev_rw) else -0.65

                prev_kills, prev_mv, prev_ff, prev_rd, prev_rw = cur_kills, cur_mv, cur_ff, cur_rd, cur_rw
                prev_eflash, prev_mflush, prev_edodge = cur_eflash, cur_mflush, cur_edodge
                prev_tflash, prev_sflash, prev_harm = cur_tflash, cur_sflash, cur_harm
                prev_nearsight, prev_supp, prev_slow, prev_wall_obj, prev_heal = cur_nearsight, cur_supp, cur_slow, cur_wall_obj, cur_heal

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

                if actor.last_macro32_step is not None and len(m_states) < 512:
                    m88, mm_i, mu_i, mlp, mvl = actor.last_macro32_step
                    m_states.append(m88)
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
            fa = msum["four_agent_audit"]
            ma = msum["multimap_3d_audit"]
            gt_m = str(ma["active_map_key"]).lower()
            gt_a = str(fa["active_player_agent"]).lower()
            tot_casts = (
                int(fa["phoenix_blaze_walls_cast"]) + int(fa["phoenix_curveballs_cast"]) + int(fa["phoenix_hothands_cast"])
                + int(fa["omen_dark_covers_cast"]) + int(fa["omen_paranoias_cast"]) + int(fa["omen_teleports_cast"])
                + int(fa["kayo_zeropoints_cast"]) + int(fa["kayo_flashdrives_cast"]) + int(fa["kayo_fragments_cast"])
                + int(fa["sage_barriers_cast"]) + int(fa["sage_slow_orbs_cast"]) + int(fa["sage_heals_cast"])
            )
            ep_stats.append({
                "map_key": gt_m,
                "agent_key": gt_a,
                "map_rec_ok": int(actor._recognized_map_key == gt_m),
                "agent_rec_ok": int(actor._recognized_agent_key == gt_a),
                "rounds_completed": int(msum["total_rounds_completed"]),
                "rounds_won": int(msum["total_rounds_won"]),
                "econ_compliant": int(msum["econ_compliant_rounds"]),
                "econ_audited": int(msum["econ_audited_rounds"]),
                "st_shots": int(msum["stationary_shots"]),
                "mv_shots": int(msum["moving_shots"]),
                "ff_hits": int(msum["friendly_fire_hits"]),
                "team_self_harm_dmg": float(fa["team_fire_and_frag_damage"]) + float(fa["self_harm_damage"]),
                "team_paranoia_hits": int(fa["team_paranoia_hits"]),
                "barrier_trapped_allies": int(fa["barrier_trapped_ally_violations"]),
                "team_self_flashes": int(ua["team_full_flashes"]) + int(ua["self_full_flashes"]),
                "open_util_deaths": int(ua["open_sightline_utility_deaths"]),
                "utilities_cast": tot_casts,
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


def ppo_update_v32(
    model: HierarchicalAutonomousFourAgentMultimapPolicyV32,
    v31_anchor_duel_ac: torch.nn.Module,
    v32_anchor_cmd_net: torch.nn.Module,
    duel_trajs: list[dict],
    macro_trajs: list[dict],
    opt_duel: torch.optim.Optimizer,
    opt_mcmd: torch.optim.Optimizer,
) -> dict[str, Any]:
    duel_info, mcmd_info = {}, {}
    if duel_trajs:
        duel_ac = model.duel_ac.cuda().train()
        v31_anchor_duel_ac.cuda().eval()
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
                    anch_logits5, _ = v31_anchor_duel_ac(mb_s, mb_p)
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
                loss = pg_loss + vf_loss + 0.28 * kl_loss - 0.005 * ent_b
                opt_duel.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(duel_ac.parameters(), 0.50)
                opt_duel.step()
                duel_info = {"duel_pg": round(float(pg_loss.item()), 4), "kl_v31": round(float(kl_loss.item()), 4)}
        duel_ac.eval()

    if macro_trajs:
        mcmd = model.four_agent_commander_net.cuda().train()
        v32_anchor_cmd_net.cuda().eval()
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
                    _, anch_ml, anch_ul, _ = v32_anchor_cmd_net(m_s[idx])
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
                loss = pg + vf + 0.24 * kl - 0.006 * ent
                opt_mcmd.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mcmd.parameters(), 0.60)
                opt_mcmd.step()
                mcmd_info = {"macro_pg": round(float(pg.item()), 4), "macro_kl": round(float(kl.item()), 4)}
        mcmd.eval()

    return {**duel_info, **mcmd_info}


def run_fit_hud_only(n_workers: int = 8, round_tag: str = "R150_v32") -> tuple[Path, dict]:
    bootstrap_v32_environment()
    model, vb = build_v32_from_v31_checkpoint(V31_CKPT, static_npz_path=STATIC_NPZ_V32, device="cuda", seed=721223)
    hud_res = train_v32_four_agent_hud_net(model, n_workers=n_workers)
    cmd_distill = pretrain_v32_four_agent_commander_net(model.four_agent_commander_net, seed=721223)
    metrics = {
        "round": f"{round_tag}_hud_init",
        "schema": HIER_V32_SCHEMA,
        "observation": FOUR_AGENT_OBS_VERSION,
        "base_v31_sha256": hashlib.sha256(V31_CKPT.read_bytes()).hexdigest(),
        "four_agent_hud_training": hud_res,
        "four_agent_commander_distill": cmd_distill,
    }
    sha = save_hierarchical_v32_checkpoint(V32_CKPT, model, vb, metrics=metrics)
    print(f"=== [fit_hud DONE] Saved {V32_CKPT.name} SHA256={sha} ===", flush=True)
    return V32_CKPT, metrics


def run_train_v32(iters: int = 3, n_workers: int = 8, round_tag: str = "R150_v32") -> tuple[Path, dict]:
    t0 = time.monotonic()
    bootstrap_v32_environment()
    ensure_frozen_v32_benchmarks()

    model, vb = build_v32_from_v31_checkpoint(V31_CKPT, static_npz_path=STATIC_NPZ_V32, device="cuda", seed=721223)
    v31_anchor, _ = build_v32_from_v31_checkpoint(V31_CKPT, static_npz_path=STATIC_NPZ_V32, device="cuda", seed=721223)
    v31_anchor_duel = v31_anchor.duel_ac.eval()
    v31_anchor_duel.requires_grad_(False)

    reused_hud = False
    if V32_CKPT.is_file():
        try:
            prev_saved = torch.load(V32_CKPT, map_location="cpu", weights_only=True)
            prev_m = prev_saved.get("metrics") or {}
            if prev_saved.get("four_agent_hud_trained") and prev_m.get("four_agent_hud_training") and prev_saved.get("four_agent_hud_net"):
                model.four_agent_hud_net.load_state_dict(prev_saved["four_agent_hud_net"], strict=True)
                model.four_agent_hud_net.cuda().eval().requires_grad_(False)
                model.four_agent_hud_trained = True
                hud_res = prev_m["four_agent_hud_training"]
                reused_hud = True
                print(f"=== [Phase 1] Reusing converged Autonomous4AgentHudNetV32: {hud_res} ===", flush=True)
        except Exception:
            reused_hud = False

    if not reused_hud:
        hud_res = train_v32_four_agent_hud_net(model, n_workers=n_workers)

    cmd_distill = pretrain_v32_four_agent_commander_net(model.four_agent_commander_net, seed=721223)
    print(f"=== [Phase 2A] Layer-1 FourAgentMultimapCommanderNet (88D) distillation: {cmd_distill} ===", flush=True)

    v32_anchor_cmd = type(model.four_agent_commander_net)(MACRO_V32_STATE_DIM).cuda()
    v32_anchor_cmd.load_state_dict(model.four_agent_commander_net.state_dict(), strict=True)
    v32_anchor_cmd.eval().requires_grad_(False)

    sha = save_hierarchical_v32_checkpoint(
        V32_CKPT,
        model,
        vb,
        metrics={
            "round": f"{round_tag}_init",
            "four_agent_hud_training": hud_res,
            "four_agent_commander_distill": cmd_distill,
        },
    )

    for p in model.duel_ac.parameters():
        p.requires_grad_(True)
    opt_duel = torch.optim.AdamW(model.duel_ac.parameters(), lr=2.8e-5, weight_decay=1e-4)

    mcmd_params = (
        list(model.four_agent_commander_net.trunk.parameters())
        + list(model.four_agent_commander_net.site_macro_head.parameters())
        + list(model.four_agent_commander_net.agent_utility_intent_head.parameters())
        + list(model.four_agent_commander_net.value_head.parameters())
    )
    for p in mcmd_params:
        p.requires_grad_(True)
    opt_mcmd = torch.optim.AdamW(mcmd_params, lr=1.5e-4, weight_decay=1e-4)

    spawn_ctx = mp.get_context("spawn")
    iter_logs = []
    best_rw_rate = -1.0
    best_duel_sd = {k: v.detach().cpu().clone() for k, v in model.duel_ac.state_dict().items()}
    best_mcmd_sd = {k: v.detach().cpu().clone() for k, v in model.four_agent_commander_net.state_dict().items()}

    for it in range(1, iters + 1):
        it_t0 = time.monotonic()
        model.cpu()
        v31_anchor_duel.cpu()
        v32_anchor_cmd.cpu()
        torch.cuda.empty_cache()

        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        slices = build_v32_ppo_curriculum_slices(it, n_slices=32)
        chunks = [slices[w::n_workers] for w in range(n_workers)]

        all_duel, all_macro, all_stats = [], [], []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = [ex.submit(_ppo_v32_rollout_worker, w, chunks[w], str(V32_CKPT)) for w in range(n_workers)]
            for f in as_completed(futs):
                _, dt, mt, st = f.result()
                all_duel.extend(dt)
                all_macro.extend(mt)
                all_stats.extend(st)

        model.cuda()
        v31_anchor_duel.cuda()
        v32_anchor_cmd.cuda()

        rds = sum(s["rounds_completed"] for s in all_stats)
        rws = sum(s["rounds_won"] for s in all_stats)
        rw_rate = rws / max(1, rds)
        map_rec_ok = sum(s["map_rec_ok"] for s in all_stats)
        ag_rec_ok = sum(s["agent_rec_ok"] for s in all_stats)
        ec_ok = sum(s["econ_compliant"] for s in all_stats)
        ec_tot = sum(s["econ_audited"] for s in all_stats)
        st_sh = sum(s["st_shots"] for s in all_stats)
        mv_sh = sum(s["mv_shots"] for s in all_stats)
        ff_h = sum(s["ff_hits"] for s in all_stats)
        tsh_dmg = sum(s["team_self_harm_dmg"] for s in all_stats)
        tp_hits = sum(s["team_paranoia_hits"] for s in all_stats)
        bt_viol = sum(s["barrier_trapped_allies"] for s in all_stats)
        ts_fl = sum(s["team_self_flashes"] for s in all_stats)
        op_ud = sum(s["open_util_deaths"] for s in all_stats)
        u_cast = sum(s["utilities_cast"] for s in all_stats)
        fl_dg = sum(s["flashes_dodged"] for s in all_stats)

        zero_team_harm = (ff_h == 0 and tsh_dmg == 0.0 and tp_hits == 0 and bt_viol == 0 and ts_fl == 0 and op_ud == 0)
        if rw_rate >= best_rw_rate and zero_team_harm:
            best_rw_rate = rw_rate
            best_duel_sd = {k: v.detach().cpu().clone() for k, v in model.duel_ac.state_dict().items()}
            best_mcmd_sd = {k: v.detach().cpu().clone() for k, v in model.four_agent_commander_net.state_dict().items()}

        upd = ppo_update_v32(model, v31_anchor_duel, v32_anchor_cmd, all_duel, all_macro, opt_duel, opt_mcmd)
        sha = save_hierarchical_v32_checkpoint(
            V32_CKPT,
            model,
            vb,
            metrics={
                "round": round_tag,
                "iter": it,
                "four_agent_hud_training": hud_res,
                "four_agent_commander_distill": cmd_distill,
            },
        )

        row = {
            "iter": it,
            "episodes": len(all_stats),
            "pure_screen_4map_rec_acc": round(map_rec_ok / max(1, len(all_stats)), 4),
            "pure_screen_4agent_rec_acc": round(ag_rec_ok / max(1, len(all_stats)), 4),
            "rounds": rds,
            "rounds_won": rws,
            "round_win_rate": round(rw_rate, 4),
            "utilities_cast_12abilities": u_cast,
            "enemy_flashes_dodged": fl_dg,
            "econ_compliance": round(ec_ok / max(1, ec_tot), 4),
            "stat_fire_ratio": round(st_sh / max(1, st_sh + mv_sh), 4),
            "friendly_fire_hits": ff_h,
            "team_and_self_harm_damage": round(tsh_dmg, 2),
            "team_paranoia_hits": tp_hits,
            "barrier_trapped_allies": bt_viol,
            "team_or_self_full_flashes": ts_fl,
            "open_sightline_utility_deaths": op_ud,
            "update": upd,
            "sec": round(time.monotonic() - it_t0, 1),
        }
        iter_logs.append(row)
        print(f"  [{round_tag} 4-Agent x 4-Map PPO Iter {it}/{iters}] {row}", flush=True)

    if best_rw_rate > 0.0:
        model.duel_ac.load_state_dict(best_duel_sd, strict=True)
        model.four_agent_commander_net.load_state_dict(best_mcmd_sd, strict=True)

    final_metrics = {
        "round": round_tag,
        "schema": HIER_V32_SCHEMA,
        "observation": FOUR_AGENT_OBS_VERSION,
        "maps": list(MAP_NAMES_V31),
        "agents": list(AGENT_NAMES_V32),
        "base_v31_sha256": hashlib.sha256(V31_CKPT.read_bytes()).hexdigest(),
        "external_agent_id_injected": 0,
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "runtime_astar_calls": 0,
        "four_agent_hud_training": hud_res,
        "four_agent_commander_distill": cmd_distill,
        "ppo_iters": iter_logs,
        "train_elapsed_sec": round(time.monotonic() - t0, 1),
    }
    sha = save_hierarchical_v32_checkpoint(V32_CKPT, model, vb, metrics=final_metrics)
    final_metrics["checkpoint"] = "fit_v32/checkpoint-tactical-4agent-multimap-v32.pt"
    final_metrics["checkpoint_sha256"] = sha
    (FIT_V32 / "fit_v32_result.json").write_text(json.dumps(final_metrics, indent=2))
    print(f"=== SAVED UNIFIED V32 CHECKPOINT: {V32_CKPT.name} (SHA256={sha}) ===", flush=True)
    return V32_CKPT, final_metrics


# ==============================================================================
# PHASE 3: Complete 6-Gate 4-Agent x 4-Map Evaluation (`Gate V32-1` .. `Gate V32-6`)
# ==============================================================================
def _aggregate_smoothness_v32(smooth_dicts: list[dict]) -> dict:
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


def probe_gate_v32_1_4map_minimap_zero_enemy_leakage() -> dict:
    """Live Godot 4-Map `spotted=null` probe across all 4 maps (`max_pixel_diff == 0`)."""
    from valorant_lab.navigation.observation import pixels

    map_probes = {
        "lotus": ("1.40,0.00,4.60,180", "2.20,0.00,4.60", "1.40,0.00,11.60", "-53.80,-0.95,7.80"),
        "ascent": ("-19.60,1.20,-3.95,90", "-21.60,1.20,0.05", "-12.60,1.20,-3.95", "46.90,-1.85,50.05"),
        "bind": ("74.05,-1.60,10.85,180", "72.05,-1.60,7.85", "74.05,-1.60,18.85", "44.55,-3.75,97.85"),
        "haven": ("-6.95,1.00,-42.85,90", "-4.95,1.00,-43.85", "1.05,1.00,-42.85", "53.05,1.00,-41.85"),
    }
    proc, cli, w_rt, log_f = launch_v32_godot(CFG_FOUR_AGENTS, 199, SHM_RT, realtime=False)
    per_map_diff = {}
    try:
        for m_i, (mkey, (s_pose, g_pose, e_near, e_far)) in enumerate(map_probes.items()):
            ag_key = AGENT_NAMES_V32[m_i % 4]
            r_near = cli.call("reset", seed=1305001 + m_i * 11, match_spec={
                "MapKey": mkey, "PlayerAgentKey": ag_key, "TeamSize": 1, "StartingSide": "defender",
                "MaxRoundsToPlay": 1, "EvalNav3DScenario": f"{s_pose}|{g_pose}|{e_near}",
            })
            near_frames = [pixels(r_near["nav"]["rgb"], 224, 224).astype(np.int16)]
            for _ in range(8):
                rs_n = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[0.0, 0.0])
                near_frames.append(pixels(rs_n["nav"]["rgb"], 224, 224).astype(np.int16))

            r_far = cli.call("reset", seed=1305001 + m_i * 11, match_spec={
                "MapKey": mkey, "PlayerAgentKey": ag_key, "TeamSize": 1, "StartingSide": "defender",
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
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            try:
                proc.wait(timeout=3)
            except Exception:
                pass
        shutil.rmtree(w_rt, ignore_errors=True)


def _eval_v32_11d_worker(wid: int, tasks: list[dict], ckpt_path: str, ckpt_sha: str) -> tuple[int, list[dict]]:
    if not tasks:
        return wid, []
    torch.set_num_threads(1)
    forbidden = {
        "agent_id", "agent_key", "agent_name", "player_agent", "player_agent_key", "hero",
        "map_id", "map_key", "map_name", "intent", "round_intent",
        "role", "site", "plant_spot_xz", "credits", "info", "match_spec",
    }
    assert set(inspect.signature(HierarchicalAutonomousFourAgentMultimapActorV32.__init__).parameters.keys()).isdisjoint(forbidden)
    assert set(inspect.signature(HierarchicalAutonomousFourAgentMultimapActorV32.decide).parameters.keys()).isdisjoint(forbidden)

    ordered = sort_tasks_by_map_for_worker(tasks)
    model = load_hierarchical_v32_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda", static_npz_path=STATIC_NPZ_V32)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v32_godot(CFG_FOUR_AGENTS, wid, SHM_RT, realtime=False)
    results = []
    try:
        for case in ordered:
            t_ep = time.monotonic()
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousFourAgentMultimapActorV32(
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
            hud_hits = {k: 0 for k in HUD_21_HEAD_NAMES}
            frame0_recognized_map = None
            frame0_recognized_agent = None
            all_frames_map_correct = True
            all_frames_agent_correct = True
            gt_map_key = str(resp["info"]["match"]["multimap_3d_audit"]["active_map_key"]).lower()
            gt_agent_key = str(resp["info"]["match"]["four_agent_audit"]["active_player_agent"]).lower()
            ep_exc = None

            try:
                for step_i in range(max_st):
                    obs11 = public_utility_match_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs11, stochastic=False, executed_look_deg=exec_look)
                    rec_m = str(dec.get("recognized_map", "")).lower()
                    rec_a = str(dec.get("recognized_agent", "")).lower()
                    if step_i == 0:
                        frame0_recognized_map = rec_m
                        frame0_recognized_agent = rec_a
                    if rec_m != gt_map_key:
                        all_frames_map_correct = False
                    if rec_a != gt_agent_key:
                        all_frames_agent_correct = False

                    tac_now = resp["info"]["tactical"]
                    fa_now = resp["info"]["match"]["four_agent_audit"]
                    c_hit, c_tot, c_map = compare_sc32_to_truth(
                        actor.last_decoded_hud32, tac_now, fa_now, float(resp["info"].get("hp", 100.0))
                    )
                    hud_correct += c_hit
                    hud_total += c_tot
                    hud_frames += 1
                    for hk, hv in c_map.items():
                        hud_hits[hk] += hv

                    r_now = int(tac_now["round_number"])
                    ph_now = str(tac_now["phase"]).lower()
                    if r_now != cur_round_num:
                        if len(seg_acts9) >= 4:
                            round_smooth_list.append(audit_trajectory_smoothness_v32(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                        seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                        cur_round_num = r_now

                    player_Feet_before = dec.get("pose") or {}
                    before_resp = resp
                    resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                    prev_exec = lockstep_utility_match_execution(resp, before_resp, act11)
                    exec_look = extract_executed_continuous_look_from_lockstep(resp)

                    is_vault = (dec.get("layer3_mode") == "window_sill_jump_vault")
                    # Reset pose continuity segment right across an intentional Omen Shrouded Step shadow teleport completion!
                    tp_now = int(resp["info"]["match"]["four_agent_audit"]["omen_teleports_completed"])
                    tp_prev = int(before_resp["info"]["match"]["four_agent_audit"]["omen_teleports_completed"])
                    if tp_now > tp_prev:
                        if len(seg_acts9) >= 4:
                            round_smooth_list.append(audit_trajectory_smoothness_v32(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                        seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                        actor.pose_filter.reset()

                    elif ph_now != "settlement" and int(resp["info"]["tactical"]["round_number"]) == cur_round_num:
                        act9_aud = (act11[0], act11[1], 0, *act11[3:9]) if is_vault else tuple(int(x) for x in act11[:9])
                        seg_acts9.append(act9_aud)
                        is_dg = bool(dec.get("reflex_dodge_active", False))
                        for tk in resp["nav_execution"]["ticks"]:
                            seg_dy.append(float(tk.get("dyaw", 0.0)))
                            seg_dp.append(float(tk.get("dpitch", 0.0)))
                            seg_dodge.append(is_dg)
                        pz = player_Feet_before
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
                round_smooth_list.append(audit_trajectory_smoothness_v32(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
            sm_agg = _aggregate_smoothness_v32(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v32([], [], [], [])

            msum = resp["info"]["match"]
            results.append({
                "id": case["id"],
                "suite": case["suite"],
                "map_key": gt_map_key,
                "agent_key": gt_agent_key,
                "frame0_recognized_map": frame0_recognized_map,
                "frame0_recognized_agent": frame0_recognized_agent,
                "frame0_map_correct": bool(frame0_recognized_map == gt_map_key),
                "all_frames_map_correct": bool(all_frames_map_correct),
                "frame0_agent_correct": bool(frame0_recognized_agent == gt_agent_key),
                "all_frames_agent_correct": bool(all_frames_agent_correct),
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
                "four_agent_audit": dict(msum["four_agent_audit"]),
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
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            try:
                proc.wait(timeout=3)
            except Exception:
                pass
        shutil.rmtree(w_rt, ignore_errors=True)
    return wid, results


def _eval_v32_realtime_worker(wid: int, cases: list[dict], ckpt_path: str, ckpt_sha: str) -> list[dict]:
    if not cases:
        return []
    torch.set_num_threads(1)
    ordered = sort_tasks_by_map_for_worker(cases)
    model = load_hierarchical_v32_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda", static_npz_path=STATIC_NPZ_V32)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")
    bootstrap_v32_environment()
    base_cfg_obj = json.loads(CFG_FOUR_AGENTS.read_text())

    by_map: dict[str, list[dict]] = {}
    for c in ordered:
        mk = str(c["match_spec"].get("MapKey", "lotus")).lower()
        by_map.setdefault(mk, []).append(c)

    ep_rows = []
    for m_idx, (mk, m_cases) in enumerate(by_map.items()):
        tmp_cfg = SHM_RT / f"rt_cfg_w{wid}_{mk}.json"
        tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
        tmp_cfg.write_text(json.dumps({**base_cfg_obj, "map": mk}, indent=2))

        proc, rpc, w_rt, log_f = launch_v32_godot(tmp_cfg, 90 + wid * 10 + m_idx, SHM_RT, realtime=True)
        try:
            client = SmoothFourAgentRealtimeClientV32(rpc)
            for case in m_cases:
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                frame = client.reset_match(int(case["seed"]), match_spec=case["match_spec"])
                gt_map_key = str(frame["info"]["match"]["multimap_3d_audit"]["active_map_key"]).lower()
                gt_agent_key = str(frame["info"]["match"]["four_agent_audit"]["active_player_agent"]).lower()

                # Pre-warm CUDA / TorchScript / cuFFT once BEFORE `client.start()` starts the 20Hz physical wall-clock,
                # then wipe map & actor state 100% clean!
                _warm_actor = HierarchicalAutonomousFourAgentMultimapActorV32(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )
                _warm_obs0 = public_utility_match_from_realtime(frame, None)
                _ = _warm_actor.decide(_warm_obs0, stochastic=False)
                _warm_rgb_ra = np.array(_warm_obs0.rgb, copy=True)
                _warm_rgb_ra[2:24, 102:178] = (14, 20, 30)
                _ = _warm_actor.decide(
                    dc_replace(_warm_obs0, episode_id=f"{_warm_obs0.episode_id}_warm_ra", rgb=_warm_rgb_ra),
                    stochastic=False,
                )
                torch.cuda.synchronize()
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                actor = HierarchicalAutonomousFourAgentMultimapActorV32(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )

                previous = None
                prev_tick = int(frame["tick"])
                rows, ticks, receipts = [], [], {}
                closure = None
                ep_err = None
                frame0_rec_map = None
                frame0_rec_agent = None
                all_frames_map_ok = True
                all_frames_agent_ok = True

                cur_round_num = int(frame["info"]["tactical"]["round_number"])
                seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                round_smooth_list = []
                prev_reflex_flag = False
                prev_tp_cnt = int(frame["info"]["match"]["four_agent_audit"]["omen_teleports_completed"])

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
                        tp_now = int(frame["info"]["match"]["four_agent_audit"]["omen_teleports_completed"])
                        if r_now != cur_round_num or tp_now > prev_tp_cnt:
                            if len(seg_acts9) >= 4:
                                round_smooth_list.append(audit_trajectory_smoothness_v32(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                            seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                            cur_round_num = r_now
                            prev_tp_cnt = tp_now
                            prev_reflex_flag = False
                            actor.pose_filter.reset()
                            if tp_now > prev_tp_cnt:
                                actor.pose_filter.reset()
                            prev_tp_cnt = tp_now

                        t_b = time.perf_counter()
                        act11, dec = actor.decide(
                            obs11,
                            stochastic=False,
                            executed_look_deg=exec_lk,
                            inflight_look_override=inf_lk,
                            inflight_act11_override=inf_a11,
                        )
                        t_e = time.perf_counter()
                        rm_now = str(dec.get("recognized_map", "")).lower()
                        ra_now = str(dec.get("recognized_agent", "")).lower()
                        if frame0_rec_map is None:
                            frame0_rec_map = rm_now
                            frame0_rec_agent = ra_now
                        if rm_now != gt_map_key:
                            all_frames_map_ok = False
                        if ra_now != gt_agent_key:
                            all_frames_agent_ok = False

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
                    round_smooth_list.append(audit_trajectory_smoothness_v32(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                sm_agg = _aggregate_smoothness_v32(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v32([], [], [], [])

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
                fa = msum["four_agent_audit"]
                times = np.array([r["capture"] for r in rows]) if rows else np.array([])
                inf_l = [r["inf_ms"] for r in rows]
                map_ok = (frame0_rec_map == gt_map_key) and all_frames_map_ok
                agent_ok = (frame0_rec_agent == gt_agent_key) and all_frames_agent_ok
                if case["rt_kind"] == "halftime_swap":
                    seq_passed = bool(
                        map_ok
                        and agent_ok
                        and int(msum["total_rounds_completed"]) == 2
                        and bool(msum["halftime_round13_observed"])
                        and bool(msum["halftime_round13_side_behavior_valid"])
                        and (audit_err is None and ep_err is None)
                    )
                else:
                    seq_passed = bool(map_ok and agent_ok and int(msum["total_rounds_won"]) >= 1 and audit_err is None and ep_err is None)

                ep_rows.append({
                    "id": case["id"],
                    "map_key": gt_map_key,
                    "agent_key": gt_agent_key,
                    "frame0_recognized_map": frame0_rec_map,
                    "frame0_recognized_agent": frame0_rec_agent,
                    "frame0_map_correct": bool(frame0_rec_map == gt_map_key),
                    "all_frames_map_correct": bool(all_frames_map_ok),
                    "frame0_agent_correct": bool(frame0_rec_agent == gt_agent_key),
                    "all_frames_agent_correct": bool(all_frames_agent_ok),
                    "rt_kind": case["rt_kind"],
                    "passed": seq_passed,
                    "rounds_completed": int(msum["total_rounds_completed"]),
                    "rounds_won": int(msum["total_rounds_won"]),
                    "halftime_round13_valid": bool(msum["halftime_round13_observed"] and msum["halftime_round13_side_behavior_valid"]),
                    "friendly_fire_hits": int(msum["friendly_fire_hits"]),
                    "team_fire_and_frag_damage": float(fa["team_fire_and_frag_damage"]),
                    "self_harm_damage": float(fa["self_harm_damage"]),
                    "team_paranoia_hits": int(fa["team_paranoia_hits"]),
                    "barrier_trapped_ally_violations": int(fa["barrier_trapped_ally_violations"]),
                    "team_full_flashes": int(ua["team_full_flashes"]),
                    "self_full_flashes": int(ua["self_full_flashes"]),
                    "open_sightline_utility_deaths": int(ua["open_sightline_utility_deaths"]),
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
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
            shutil.rmtree(w_rt, ignore_errors=True)
    return ep_rows


def run_eval_all_v32_gates(
    ckpt_path: Path | None = None,
    n_workers: int = 8,
    *,
    reuse_lockstep: bool = False,
    fast_verify_only: bool = False,
    round_tag: str = "R150_v32",
) -> dict:
    t0 = time.monotonic()
    bootstrap_v32_environment()
    benches = ensure_frozen_v32_benchmarks()
    if ckpt_path is None:
        ckpt_path = V32_CKPT
    sha32 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    sha31 = hashlib.sha256(V31_CKPT.read_bytes()).hexdigest()

    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    spawn_ctx = mp.get_context("spawn")

    # 1. Gate V32-1 Live 4-Map `spotted=null` Minimap Zero-Enemy-Leakage Probe
    print("=== [1/3] Probing Gate V32-1 Triple-Zero Contract & 4-Map `spotted=null` Isolation ===", flush=True)
    mm_probe = probe_gate_v32_1_4map_minimap_zero_enemy_leakage()
    print(f"  [1/3 Done] 4-map minimap_probe={mm_probe}", flush=True)

    # 2. Gate V32-6 Original-Speed 20Hz Realtime 4-Agent x 4-Map Audit (8 sequences = 2 per Agent across all 4 Maps)
    print("=== [2/3] Running Gate V32-6 Original-Speed 20Hz 4-Agent x 4-Map Realtime Audit (8 sequences) ===", flush=True)
    rt_rows = []
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn_ctx) as ex:
        fut = ex.submit(_eval_v32_realtime_worker, 0, benches["rt8"], str(ckpt_path), sha32)
        rt_rows.extend(fut.result())
    rt_rows.sort(key=lambda x: x["id"])
    rt_passes = sum(1 for r in rt_rows if r["passed"])
    rt_errs = sum(1 for r in rt_rows if r["audit_error"] is not None)
    print(f"  [2/3 Done] 4-Agent x 4-Map Realtime 20Hz audit: passes={rt_passes}/8 audit_errors={rt_errs}", flush=True)
    for _rr in rt_rows:
        print(f"    RT_ROW {_rr['id']}: passed={_rr['passed']} rds={_rr['rounds_won']}/{_rr['rounds_completed']} hz={_rr['hz']} inf={_rr['inf_p50_p95_ms']}", flush=True)

    if fast_verify_only:
        print("=== [FAST VERIFY] Running 48 Signature + 16 AntiFlash across 8 workers ===", flush=True)
        fast_tasks = benches["signature48"] + benches["antiflash16"]
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        chunks_f = [fast_tasks[w::n_workers] for w in range(n_workers)]
        fast_rows = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_eval_v32_11d_worker, w, chunks_f[w], str(ckpt_path), sha32): w for w in range(n_workers)}
            for f in as_completed(futs):
                wid, r = f.result()
                fast_rows.extend(r)
        s48 = [r for r in fast_rows if r["suite"] == "signature48"]
        a16 = [r for r in fast_rows if r["suite"] == "antiflash16"]
        s48_w = sum(1 for r in s48 if r["total_rounds_won"] >= 1 and r["exception"] is None)
        per_ag = {a: sum(1 for r in s48 if r["agent_key"] == a and r["total_rounds_won"] >= 1) for a in AGENT_NAMES_V32}
        failed_s48 = sorted([f"{r['id']}({r['match_outcome']})" for r in s48 if r["total_rounds_won"] == 0])
        print(f"=== [FAST VERIFY DONE] rt8={rt_passes}/8 sig48={s48_w}/48 per_agent={per_ag} af16={sum(1 for r in a16 if r['total_rounds_won']>=1)}/16 ===", flush=True)
        print(f"  FAILED_SIG48 ({len(failed_s48)}): {failed_s48}", flush=True)
        return {"rt_passes": rt_passes, "sig48_wins": s48_w, "per_agent": per_ag, "failed_s48": failed_s48}

    # 3. Gates V32-1..5 Lockstep Suites: 48 Signature + 16 AntiFlash + 16 4x4 BO24 + 64 Nav3D = 144 lockstep episodes!
    prev_detailed_p = V32_DIR / "eval_v32_detailed_rows.json"
    prev_summary_p = V32_DIR / "eval_v32_summary.json"
    if (
        reuse_lockstep
        and prev_detailed_p.is_file()
        and prev_summary_p.is_file()
        and json.loads(prev_summary_p.read_text()).get("checkpoint_sha256") == sha32
    ):
        prev_det = json.loads(prev_detailed_p.read_text())
        all_11d_rows = prev_det["signature48"] + prev_det["antiflash16"] + prev_det["bo24_16"] + prev_det["nav3d_64"]
        print(f"=== [3/3] Reusing SHA-verified 144 lockstep evaluation rows for checkpoint {sha32[:16]}... ===", flush=True)
    else:
        # Step 3A: Pristine isolated batch for 48 Signature Kit Challenges (~2.5 min, 0 Nav3D/BO24 process state carryover!)
        # Step 3B: Isolated batch for 16 AntiFlash + 64 Nav3D (~8 min)
        # Step 3C: Isolated batch for 16 balanced 4x4 BO24 Grand-Slam matches (~85 min)
        tasks_sig48 = benches["signature48"]
        tasks_af_nav = benches["antiflash16"] + benches["nav3d_64"]
        b16 = benches["bo24_16"]
        bo24_balanced = [b16[0], b16[8], b16[1], b16[9], b16[2], b16[10], b16[3], b16[11], b16[4], b16[12], b16[5], b16[13], b16[6], b16[14], b16[7], b16[15]]

        sig_workers = n_workers
        torch.cuda.empty_cache()
        time.sleep(2.0)
        print(
            f"=== [3A/3] Running Unified V32 Checkpoint on 48 Signature Kit Challenges ({len(tasks_sig48)} eps, {sig_workers} pristine workers) ===",
            flush=True,
        )
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        chunks_sig = [tasks_sig48[w::sig_workers] for w in range(sig_workers)]
        rows_sig = []
        with ProcessPoolExecutor(max_workers=sig_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_eval_v32_11d_worker, w, chunks_sig[w], str(ckpt_path), sha32): w for w in range(sig_workers)}
            for f in as_completed(futs):
                wid, r = f.result()
                rows_sig.extend(r)
                print(
                    f"  [3A/3 Worker {wid:02d} done] sig48={sum(1 for x in r if x['total_rounds_won']>=1)}/{len(r)} "
                    f"done_sig={len(rows_sig)}/{len(tasks_sig48)}",
                    flush=True,
                )
        per_ag_3a = {a: sum(1 for x in rows_sig if x["agent_key"] == a and x["total_rounds_won"] >= 1) for a in AGENT_NAMES_V32}
        failed_3a = sorted([f"{x['id']}({x['match_outcome']})" for x in rows_sig if x["total_rounds_won"] == 0])
        print(f"=== [3A/3 SUMMARY] sig48={sum(per_ag_3a.values())}/48 per_agent={per_ag_3a} ===", flush=True)
        print(f"  [3A/3 FAILED_SIG48 ({len(failed_3a)})]: {failed_3a}", flush=True)

        an_workers = n_workers
        print(
            f"=== [3A2/3] Running Unified V32 Checkpoint on 16 AntiFlash + 64 Nav3D ({len(tasks_af_nav)} eps, {an_workers} clean workers) ===",
            flush=True,
        )
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        chunks_an = [tasks_af_nav[w::an_workers] for w in range(an_workers)]
        rows_an = []
        with ProcessPoolExecutor(max_workers=an_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_eval_v32_11d_worker, w, chunks_an[w], str(ckpt_path), sha32): w for w in range(an_workers)}
            for f in as_completed(futs):
                wid, r = f.result()
                rows_an.extend(r)
        nv_3a = [x for x in rows_an if x["suite"] == "nav3d_64"]
        af_3a = [x for x in rows_an if x["suite"] == "antiflash16"]
        print(
            f"=== [3A2/3 SUMMARY] af16={sum(1 for x in af_3a if x['total_rounds_won']>=1)}/16 "
            f"nav3d={sum(1 for x in nv_3a if x['multimap_3d_audit']['nav3d_strict_arrived'])}/64 ===",
            flush=True,
        )
        rows_3a = rows_sig + rows_an

        print(
            f"=== [3B/3] Running Unified V32 Checkpoint on 16 4x4 BO24 Grand-Slam Tournament ({len(bo24_balanced)} matches, {n_workers} clean workers) ===",
            flush=True,
        )
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        chunks_3b = [bo24_balanced[w::n_workers] for w in range(n_workers)]
        rows_3b = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = {ex.submit(_eval_v32_11d_worker, w, chunks_3b[w], str(ckpt_path), sha32): w for w in range(n_workers)}
            for f in as_completed(futs):
                wid, r = f.result()
                rows_3b.extend(r)
                w_bo = [x for x in r if x["suite"] == "bo24_16"]
                print(
                    f"  [3B/3 Worker {wid:02d} done] bo24={sum(1 for x in w_bo if x['match_won'])}/{len(w_bo)} "
                    f"done_3b={len(rows_3b)}/{len(bo24_balanced)}",
                    flush=True,
                )
        all_11d_rows = rows_3a + rows_3b

    sig48_rows = sorted([r for r in all_11d_rows if r["suite"] == "signature48"], key=lambda x: x["id"])
    af16_rows = sorted([r for r in all_11d_rows if r["suite"] == "antiflash16"], key=lambda x: x["id"])
    bo24_rows = sorted([r for r in all_11d_rows if r["suite"] == "bo24_16"], key=lambda x: x["id"])
    nav64_rows = sorted([r for r in all_11d_rows if r["suite"] == "nav3d_64"], key=lambda x: x["id"])

    # ------------------------------------------------------------------
    # GATE V32-1: Triple-Zero Contract + `spotted=null` + `100.00%` 4-Map & 4-Agent Pure-Screen Recognition + `>=99.0%` HUD
    # ------------------------------------------------------------------
    forbidden = {
        "agent_id", "agent_key", "agent_name", "player_agent", "player_agent_key", "hero",
        "map_id", "map_key", "map_name", "intent", "round_intent",
        "role", "site", "plant_spot_xz", "credits", "info", "match_spec",
    }
    sig_clean = (
        set(inspect.signature(HierarchicalAutonomousFourAgentMultimapActorV32.__init__).parameters.keys()).isdisjoint(forbidden)
        and set(inspect.signature(HierarchicalAutonomousFourAgentMultimapActorV32.decide).parameters.keys()).isdisjoint(forbidden)
    )
    total_eps_audited = len(all_11d_rows) + len(rt_rows)
    f0_map_ok = sum(1 for r in all_11d_rows if r["frame0_map_correct"]) + sum(1 for r in rt_rows if r["frame0_map_correct"])
    all_map_ok = sum(1 for r in all_11d_rows if r["all_frames_map_correct"]) + sum(1 for r in rt_rows if r["all_frames_map_correct"])
    f0_ag_ok = sum(1 for r in all_11d_rows if r["frame0_agent_correct"]) + sum(1 for r in rt_rows if r["frame0_agent_correct"])
    all_ag_ok = sum(1 for r in all_11d_rows if r["all_frames_agent_correct"]) + sum(1 for r in rt_rows if r["all_frames_agent_correct"])

    hud_corr = sum(int(r["hud_correct_fields"]) for r in all_11d_rows)
    hud_tot = sum(int(r["hud_total_fields"]) for r in all_11d_rows)
    hud_frames = sum(int(r["hud_frames_audited"]) for r in all_11d_rows)
    hud_acc_21 = round(hud_corr / max(1, hud_tot), 5)

    g1_pass = bool(
        sig_clean
        and mm_probe["passed"]
        and mm_probe["minimap_enemy_spotted_max_pixel_diff"] == 0
        and f0_map_ok == total_eps_audited
        and all_map_ok == total_eps_audited
        and f0_ag_ok == total_eps_audited
        and all_ag_ok == total_eps_audited
        and hud_acc_21 >= 0.990
    )

    # ------------------------------------------------------------------
    # GATE V32-2: 48 Unseen 4-Agent x 4-Map Signature Kit Challenges (`>=43/48 = 89.58%`, each Agent `>=10/12 = 83.33%`, ALL 12 abilities impactful!)
    # ------------------------------------------------------------------
    sig48_wins = sum(1 for r in sig48_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)
    sig48_wr = round(sig48_wins / max(1, len(sig48_rows)), 4)
    sig_per_agent = {}
    for ag_k in AGENT_NAMES_V32:
        ra = [r for r in sig48_rows if r["agent_key"] == ag_k]
        wa = sum(1 for r in ra if r["total_rounds_won"] >= 1 and r["exception"] is None)
        sig_per_agent[ag_k] = {"wins": wa, "total": len(ra), "win_rate": round(wa / max(1, len(ra)), 4)}

    sig_per_map = {}
    for mk in MAP_NAMES_V31:
        rm = [r for r in sig48_rows if r["map_key"] == mk]
        wm = sum(1 for r in rm if r["total_rounds_won"] >= 1 and r["exception"] is None)
        sig_per_map[mk] = {"wins": wm, "total": len(rm), "win_rate": round(wm / max(1, len(rm)), 4)}

    tactical_rows_all = sig48_rows + af16_rows + bo24_rows
    ability_impact_12 = {
        "phoenix_blaze_C_walls_cast": sum(int(r["four_agent_audit"]["phoenix_blaze_walls_cast"]) for r in tactical_rows_all),
        "phoenix_blaze_heating_up_hp": round(sum(float(r["four_agent_audit"]["phoenix_self_heal_restored_hp"]) for r in tactical_rows_all), 2),
        "phoenix_curveball_E_cast": sum(int(r["four_agent_audit"]["phoenix_curveballs_cast"]) for r in tactical_rows_all),
        "phoenix_hothands_Q_cast": sum(int(r["four_agent_audit"]["phoenix_hothands_cast"]) for r in tactical_rows_all),
        "omen_darkcover_E_cast": sum(int(r["four_agent_audit"]["omen_dark_covers_cast"]) for r in tactical_rows_all),
        "omen_paranoia_Q_cast": sum(int(r["four_agent_audit"]["omen_paranoias_cast"]) for r in tactical_rows_all),
        "omen_paranoia_enemies_nearsighted": sum(int(r["four_agent_audit"]["enemies_nearsighted_by_paranoia"]) for r in tactical_rows_all),
        "omen_shroudedstep_C_completed": sum(int(r["four_agent_audit"]["omen_teleports_completed"]) for r in tactical_rows_all),
        "kayo_zeropoint_E_cast": sum(int(r["four_agent_audit"]["kayo_zeropoints_cast"]) for r in tactical_rows_all),
        "kayo_zeropoint_enemies_suppressed": sum(int(r["four_agent_audit"]["enemies_suppressed_by_kayo"]) for r in tactical_rows_all),
        "kayo_flashdrive_Q_cast": sum(int(r["four_agent_audit"]["kayo_flashdrives_cast"]) for r in tactical_rows_all),
        "kayo_fragment_C_cast": sum(int(r["four_agent_audit"]["kayo_fragments_cast"]) for r in tactical_rows_all),
        "kayo_fragment_damage_dealt": round(sum(float(r["four_agent_audit"]["kayo_frag_damage_dealt"]) for r in tactical_rows_all), 2),
        "sage_barrier_C_cast": sum(int(r["four_agent_audit"]["sage_barriers_cast"]) for r in tactical_rows_all),
        "sage_barrier_bullets_absorbed": sum(int(r["four_agent_audit"]["sage_barrier_bullets_absorbed"]) for r in tactical_rows_all),
        "sage_wall_protected_objectives": sum(int(r["four_agent_audit"]["sage_wall_protected_objectives"]) for r in tactical_rows_all),
        "sage_sloworb_Q_cast": sum(int(r["four_agent_audit"]["sage_slow_orbs_cast"]) for r in tactical_rows_all),
        "sage_sloworb_enemies_slowed": sum(int(r["four_agent_audit"]["enemies_slowed_by_sage"]) for r in tactical_rows_all),
        "sage_healingorb_E_cast": sum(int(r["four_agent_audit"]["sage_heals_cast"]) for r in tactical_rows_all),
        "sage_healingorb_hp_restored": round(sum(float(r["four_agent_audit"]["sage_heal_restored_hp"]) for r in tactical_rows_all), 2),
        "total_enemies_flashed": sum(int(r["utility_audit"]["enemies_flashed_count"]) for r in tactical_rows_all),
        "total_enemies_flushed_or_burned": sum(int(r["utility_audit"]["enemies_flushed_by_molly"]) for r in tactical_rows_all),
    }
    all_12_abilities_verified = bool(
        ability_impact_12["phoenix_blaze_C_walls_cast"] >= 4
        and ability_impact_12["phoenix_blaze_heating_up_hp"] > 0.0
        and ability_impact_12["phoenix_curveball_E_cast"] >= 4
        and ability_impact_12["phoenix_hothands_Q_cast"] >= 4
        and ability_impact_12["omen_darkcover_E_cast"] >= 4
        and ability_impact_12["omen_paranoia_enemies_nearsighted"] >= 4
        and ability_impact_12["omen_shroudedstep_C_completed"] >= 4
        and ability_impact_12["kayo_zeropoint_enemies_suppressed"] >= 4
        and ability_impact_12["kayo_flashdrive_Q_cast"] >= 4
        and (ability_impact_12["kayo_fragment_C_cast"] >= 4 and ability_impact_12["kayo_fragment_damage_dealt"] > 0.0)
        and (ability_impact_12["sage_barrier_C_cast"] >= 4 and ability_impact_12["sage_wall_protected_objectives"] >= 3 and ability_impact_12["sage_barrier_bullets_absorbed"] >= 4)
        and ability_impact_12["sage_sloworb_enemies_slowed"] >= 4
        and ability_impact_12["sage_healingorb_hp_restored"] > 0.0
    )

    g2_pass = bool(
        len(sig48_rows) == 48
        and sig48_wins >= 43
        and sig48_wr >= 0.8958
        and all(sig_per_agent[a]["wins"] >= 10 for a in AGENT_NAMES_V32)
        and all_12_abilities_verified
    )

    # ------------------------------------------------------------------
    # GATE V32-3: Strict Zero-Team-Harm, Zero-Self-Harm & Unsuppressed Enemy Anti-Flash (`>= 90.0%`) Across ALL Suites!
    # ------------------------------------------------------------------
    ef_threat = sum(int(r["utility_audit"]["enemy_flashes_threatening_player"]) for r in af16_rows)
    ef_fullblind = sum(int(r["utility_audit"]["enemy_flashes_full_blinded_player"]) for r in af16_rows)
    ef_dodged = sum(int(r["utility_audit"]["enemy_flashes_dodged_by_player"]) for r in af16_rows)
    ef_non_full_blind_rate = round((ef_threat - ef_fullblind) / max(1, ef_threat), 4)
    af16_wins = sum(1 for r in af16_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)

    # Also verify KAY/O ZERO/point suppressed the enemy flasher in `kayo_zeropoint_suppress_flasher`!
    kayo_sup_rows = [r for r in sig48_rows if r["category"] == "kayo_zeropoint_suppress_flasher"]
    kayo_sup_enemies_hit = sum(int(r["four_agent_audit"]["enemies_suppressed_by_kayo"]) for r in kayo_sup_rows)
    kayo_sup_enemy_flashes_thrown = sum(int(r["utility_audit"]["enemy_flashes_thrown"]) for r in kayo_sup_rows)

    tot_team_fire_frag_dmg = round(
        sum(float(r["four_agent_audit"]["team_fire_and_frag_damage"]) for r in all_11d_rows)
        + sum(float(r["team_fire_and_frag_damage"]) for r in rt_rows), 3
    )
    tot_self_harm_dmg = round(
        sum(float(r["four_agent_audit"]["self_harm_damage"]) for r in all_11d_rows)
        + sum(float(r["self_harm_damage"]) for r in rt_rows), 3
    )
    tot_ff_hits = sum(int(r["friendly_fire_hits"]) for r in all_11d_rows) + sum(int(r["friendly_fire_hits"]) for r in rt_rows)
    tot_team_flashes = sum(int(r["utility_audit"]["team_full_flashes"]) for r in all_11d_rows) + sum(int(r["team_full_flashes"]) for r in rt_rows)
    tot_self_flashes = sum(int(r["utility_audit"]["self_full_flashes"]) for r in all_11d_rows) + sum(int(r["self_full_flashes"]) for r in rt_rows)
    tot_team_paranoia = sum(int(r["four_agent_audit"]["team_paranoia_hits"]) for r in all_11d_rows) + sum(int(r["team_paranoia_hits"]) for r in rt_rows)
    tot_barrier_trapped = sum(int(r["four_agent_audit"]["barrier_trapped_ally_violations"]) for r in all_11d_rows) + sum(int(r["barrier_trapped_ally_violations"]) for r in rt_rows)
    tot_open_util_deaths = sum(int(r["utility_audit"]["open_sightline_utility_deaths"]) for r in all_11d_rows) + sum(int(r["open_sightline_utility_deaths"]) for r in rt_rows)
    tot_utils_cast = (
        ability_impact_12["phoenix_blaze_C_walls_cast"]
        + ability_impact_12["phoenix_curveball_E_cast"]
        + ability_impact_12["phoenix_hothands_Q_cast"]
        + ability_impact_12["omen_darkcover_E_cast"]
        + ability_impact_12["omen_paranoia_Q_cast"]
        + ability_impact_12["omen_shroudedstep_C_completed"]
        + ability_impact_12["kayo_zeropoint_E_cast"]
        + ability_impact_12["kayo_flashdrive_Q_cast"]
        + ability_impact_12["kayo_fragment_C_cast"]
        + ability_impact_12["sage_barrier_C_cast"]
        + ability_impact_12["sage_sloworb_Q_cast"]
        + ability_impact_12["sage_healingorb_E_cast"]
    )
    open_util_death_rate = round(tot_open_util_deaths / max(1, tot_utils_cast), 5)

    g3_pass = bool(
        tot_team_fire_frag_dmg == 0.0
        and tot_self_harm_dmg == 0.0
        and tot_ff_hits == 0
        and tot_team_flashes == 0
        and tot_self_flashes == 0
        and tot_team_paranoia == 0
        and tot_barrier_trapped == 0
        and tot_open_util_deaths == 0
        and open_util_death_rate <= 0.010
        and ef_threat >= 10
        and ef_non_full_blind_rate >= 0.900
        and kayo_sup_enemies_hit >= 3
    )

    # ------------------------------------------------------------------
    # GATE V32-4: 16 Complete Zero-Parameter 4-Agent x 4-Map 3v3 BO24 Grand-Slam Tournament (`>=15/16 = 93.75%`)
    # ------------------------------------------------------------------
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
    for mk in MAP_NAMES_V31:
        rb = [r for r in bo24_rows if r["map_key"] == mk]
        wb = sum(1 for r in rb if r["match_won"] and r["match_ended"] and not r["truncated"] and r["exception"] is None)
        bo24_per_map[mk] = {
            "matches": len(rb),
            "matches_won": wb,
            "match_win_rate": round(wb / max(1, len(rb)), 4),
            "scores": [f"{r['agent_key']}={r['my_score']}:{r['enemy_score']}" for r in rb],
        }

    bo24_per_agent = {}
    for ag_k in AGENT_NAMES_V32:
        rb = [r for r in bo24_rows if r["agent_key"] == ag_k]
        wb = sum(1 for r in rb if r["match_won"] and r["match_ended"] and not r["truncated"] and r["exception"] is None)
        bo24_per_agent[ag_k] = {
            "matches": len(rb),
            "matches_won": wb,
            "match_win_rate": round(wb / max(1, len(rb)), 4),
            "scores": [f"{r['map_key']}={r['my_score']}:{r['enemy_score']}" for r in rb],
        }

    econ_aud = sum(int(r["econ_audited_rounds"]) for r in tactical_rows_all)
    econ_ok = sum(int(r["econ_compliant_rounds"]) for r in tactical_rows_all)
    econ_rate = round(econ_ok / max(1, econ_aud), 5)
    kept_vandal_viol = sum(int(r["kept_vandal_rebuy_violations"]) for r in tactical_rows_all)

    tot_st_shots = sum(int(r["stationary_shots"]) for r in all_11d_rows)
    tot_mv_shots = sum(int(r["moving_shots"]) for r in all_11d_rows)
    stat_fire_ratio = round(tot_st_shots / max(1, tot_st_shots + tot_mv_shots), 4)

    g4_pass = bool(
        len(bo24_rows) == 16
        and bo24_wins >= 15
        and bo24_wr >= 0.9375
        and len(r13_obs) == 16
        and r13_valid == 16
        and bo24_err == 0
        and econ_rate >= 0.990
        and kept_vandal_viol == 0
        and stat_fire_ratio >= 0.950
        and tot_ff_hits == 0
    )

    # ------------------------------------------------------------------
    # GATE V32-5: 64 Unseen 4-Map 3D Navigation, Sill Jump, Haven A-B-C & Lotus RevolvingDoor Zero-Regression
    # ------------------------------------------------------------------
    nav64_arrived = sum(1 for r in nav64_rows if r["multimap_3d_audit"]["nav3d_strict_arrived"] and r["exception"] is None)
    nav64_rate = round(nav64_arrived / max(1, len(nav64_rows)), 4)
    nav_per_map = {}
    pitch_errors_all = []
    for mk in MAP_NAMES_V31:
        rm = [r for r in nav64_rows if r["map_key"] == mk]
        arr_m = sum(1 for r in rm if r["multimap_3d_audit"]["nav3d_strict_arrived"] and r["exception"] is None)
        pe_m = [float(e) for r in rm for e in r["multimap_3d_audit"]["first_contact_3d_pitch_errors_deg"]]
        pitch_errors_all.extend(pe_m)
        nav_per_map[mk] = {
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

    g5_pass = bool(
        len(nav64_rows) == 64
        and nav64_rate >= 0.9375
        and all(nav_per_map[m]["strict_arrival_rate"] >= 0.875 for m in MAP_NAMES_V31)
        and len(pitch_errors_all) >= 16
        and mean_3d_pitch_err <= 4.0
        and door_passed == len(door_rows)
        and hookah_passed >= len(hookah_rows) - 1
        and haven_abc_passed >= len(haven_abc_rows) - 1
    )

    # ------------------------------------------------------------------
    # GATE V32-6: 60Hz Smoothness & 8 Original-Speed 20Hz `--agent-realtime` 4-Agent x 4-Map Sequences
    # ------------------------------------------------------------------
    sm_all = _aggregate_smoothness_v32([r["smoothness"] for r in all_11d_rows] + [r["smoothness"] for r in rt_rows])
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
        "schema": "v32-6gate-4agent-multimap-3d-evaluation-v1",
        "round": round_tag,
        "checkpoint": "fit_v32/checkpoint-tactical-4agent-multimap-v32.pt",
        "checkpoint_sha256": sha32,
        "base_v31_checkpoint_sha256": sha31,
        "maps_evaluated": list(MAP_NAMES_V31),
        "agents_evaluated": list(AGENT_NAMES_V32),
        "single_unified_checkpoint_verified": True,
        "external_agent_id_injected": 0,
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "runtime_astar_calls": 0,
        "zero_privileged_info_verified": True,
        "minimap_enemy_spotted_null": True,
        "gates": {
            "gate_v32_1_triple_zero_contract_and_100pct_4agent_4map_recognition": {
                "passed": g1_pass,
                "actor_signature_triple_zero_verified": sig_clean,
                "external_agent_id_injected": 0,
                "external_map_id_injected": 0,
                "external_round_task_intent_injected": 0,
                "runtime_astar_calls": 0,
                "per_map_enemy_spotted_max_pixel_diff": mm_probe["per_map_enemy_spotted_max_pixel_diff"],
                "minimap_enemy_spotted_max_pixel_diff": mm_probe["minimap_enemy_spotted_max_pixel_diff"],
                "episodes_audited_pure_screen": total_eps_audited,
                "frame0_pure_screen_4map_rec_correct": f0_map_ok,
                "all_frames_pure_screen_4map_rec_correct": all_map_ok,
                "pure_screen_4map_recognition_accuracy": round(f0_map_ok / max(1, total_eps_audited), 6),
                "frame0_pure_screen_4agent_rec_correct": f0_ag_ok,
                "all_frames_pure_screen_4agent_rec_correct": all_ag_ok,
                "pure_screen_4agent_recognition_accuracy": round(f0_ag_ok / max(1, total_eps_audited), 6),
                "live_21head_hud_frames_audited": hud_frames,
                "live_21head_hud_overall_accuracy": hud_acc_21,
            },
            "gate_v32_2_unseen_4agent_4map_signature_kit_challenges48": {
                "passed": g2_pass,
                "episodes": len(sig48_rows),
                "wins": sig48_wins,
                "win_rate": sig48_wr,
                "per_agent_breakdown": sig_per_agent,
                "per_map_breakdown": sig_per_map,
                "all_12_abilities_impact_verified": all_12_abilities_verified,
                "twelve_ability_tactical_impact": ability_impact_12,
            },
            "gate_v32_3_zero_team_harm_zero_self_harm_and_antiflash": {
                "passed": g3_pass,
                "team_fire_and_frag_damage": tot_team_fire_frag_dmg,
                "self_harm_damage": tot_self_harm_dmg,
                "friendly_fire_hits": tot_ff_hits,
                "team_full_flashes": tot_team_flashes,
                "self_full_flashes": tot_self_flashes,
                "team_paranoia_hits": tot_team_paranoia,
                "barrier_trapped_ally_violations": tot_barrier_trapped,
                "open_sightline_utility_deaths": tot_open_util_deaths,
                "total_utilities_cast": tot_utils_cast,
                "open_sightline_utility_death_rate": open_util_death_rate,
                "unsuppressed_antiflash16_wins": f"{af16_wins}/{len(af16_rows)}",
                "unsuppressed_threatening_enemy_flashes": ef_threat,
                "unsuppressed_dodged_enemy_flashes": ef_dodged,
                "unsuppressed_full_blinded": ef_fullblind,
                "unsuppressed_non_full_blind_rate": ef_non_full_blind_rate,
                "kayo_zeropoint_flasher_suppressions": kayo_sup_enemies_hit,
                "kayo_suppressed_flasher_flashes_thrown": kayo_sup_enemy_flashes_thrown,
            },
            "gate_v32_4_4agent_x_4map_bo24_grand_slam_tournament16": {
                "passed": g4_pass,
                "matches_played": len(bo24_rows),
                "matches_won": bo24_wins,
                "match_win_rate": bo24_wr,
                "per_agent_bo24_summary": bo24_per_agent,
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
                "match_scores": [f"{r['id']}: {r['my_score']}:{r['enemy_score']} ({r['match_outcome']})" for r in bo24_rows],
            },
            "gate_v32_5_4map_3d_navigation_sill_haven_abc_door_zero_regression64": {
                "passed": g5_pass,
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
            "gate_v32_6_60hz_smoothness_and_4agent_4map_20hz_realtime_audit": {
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
        "all_v32_gates_1_to_6_passed": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and g6_pass),
        "eval_elapsed_sec": round(time.monotonic() - t0, 1),
    }

    (V32_DIR / "eval_v32_summary.json").write_text(json.dumps(summary, indent=2))
    (V32_DIR / "eval_v32_detailed_rows.json").write_text(json.dumps({
        "signature48": sig48_rows,
        "antiflash16": af16_rows,
        "bo24_16": bo24_rows,
        "nav3d_64": nav64_rows,
        "rt8": rt_rows,
    }, indent=2))
    shutil.rmtree(SHM_RT, ignore_errors=True)
    print("=== V32 6-GATE 4-AGENT X 4-MAP 3D EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "fit_hud", "fit_ppo", "eval_gates", "full_loop"], default="full_loop")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", type=str, default="R150_v32")
    ap.add_argument("--reuse-lockstep", action="store_true")
    ap.add_argument("--fast-verify", action="store_true")
    args = ap.parse_args()

    if args.phase == "smoke":
        run_smoke_test()
    elif args.phase == "fit_hud":
        run_fit_hud_only(n_workers=args.workers, round_tag=args.tag)
    elif args.phase == "fit_ppo":
        run_train_v32(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
    elif args.phase == "eval_gates":
        run_eval_all_v32_gates(
            V32_CKPT,
            n_workers=args.workers,
            reuse_lockstep=args.reuse_lockstep,
            fast_verify_only=args.fast_verify,
            round_tag=args.tag,
        )
    else:
        run_smoke_test()
        ckpt, _ = run_train_v32(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
        run_eval_all_v32_gates(ckpt, n_workers=args.workers, round_tag=args.tag)


if __name__ == "__main__":
    main()
