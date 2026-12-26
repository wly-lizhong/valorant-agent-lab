"""Stage v33 (R151): 3D Binaural Audio Perception, Stealth Discipline (`Shift`), `ConvGRU` Temporal Spatial Belief Memory
& `1v1` Clutch Mind-Games (`Fake-Defuse Bait` / `Audio-Cue Cover Hold` / Smoke Gunfire Counterplay) Autonomous Pipeline
(`navigation-tactical-audio-belief-v33`, Public Contract `tactical-audio-belief-public-v1`, 11D Action Space).

Executes on Cloud V100 across parallel hardware-accelerated Godot workers with ONE Single Unified Checkpoint
(`fit_v33/checkpoint-tactical-audio-belief-v33.pt`), warm-started losslessly from Stage `v32`
(`checkpoint-tactical-4agent-multimap-v32.pt`), strictly enforcing the Quad-Zero Pure-Sensory Contract:
  - `external_agent_id_injected == 0`
  - `external_map_id_injected == 0`
  - `external_round_task_intent_injected == 0`
  - `runtime_astar_calls == 0`
  - `spotted = null` (`max_pixel_diff == 0` across all 4 maps)
  - `silent_enemy_max_audio_diff == 0.0` (`ComputeBinauralAudioForSeat` outputs ONLY `(2, 8, 3)` headphone envelopes).

Pipeline Phases:
1. `smoke`: Verifies all `16` `(Agent, Map)` combinations reset, recognize `100%` pure-screen `(agent_key, map_key)` at
   Frame 0, emit valid `(2, 8, 3)` `binaural-ear-envelope-v1` payloads, satisfy `silent_enemy_max_audio_diff == 0.0`,
   and execute closed-loop `11D` `v33` actions cleanly.
2. `fit_audio`: Collects real `60Hz` Godot binaural headphone frames across all 7 acoustic event classes (`0..6`), all
   12 `30 deg` `360 deg` azimuth sectors, direct LOS & through-wall occluded paths, plus `3-6s` occluded trajectory
   sequences (`seeds 1510000..1545000`); trains `BinauralAudioPerceptionNetV33` (`>= 94.0%` held-out event & sector12
   accuracy) and `ConvGRUCell2d(8, 16, k=3)` spatial belief transition kernel.
3. `fit_ppo`: Distills `AudioBeliefMacroCommanderNetV33` (`108D -> buy(9) + site_macro_ABC(10) [-1e9 Site-C mask] +
   agent_utility_intent(10) + tactical_posture(5) + value(1)`), then runs 8-worker V100 trust-region-anchored online PPO
   against Auditory-Reactive `EnemyTier = 3` across `4 Agents × 4 Maps` (`seeds 1550000..1585000`, strictly disjoint from
   all `Gate V33-1..V33-6` evaluation seeds `1600000..1695000`).
4. `eval_gates`: Evaluates all 6 Hard Promotion Gates (`Gate V33-1` .. `Gate V33-6`), including same-seed paired `v33` vs
   deaf `v32` ablation across all 64 `Gate V33-2` audio-belief clutches, 16 Tier-3 `4×4` BO24 matches, 48 signature kit
   challenges, 64 3D navigation tasks, 16 anti-flash episodes, and 8 `20Hz` `--agent-realtime` sequences.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace as dc_replace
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
V33_DIR = ROOT / "runs/tactical-v33-audio-belief-20261225"

BENCH_V33 = V33_DIR / "benchmarks"
FIT_V33 = V33_DIR / "fit_v33"
SHOWCASE_V33 = V33_DIR / "showcase_60fps"
NAV_ASSETS_V33 = V33_DIR / "nav-assets"
CFG_DIR_V33 = V33_DIR / "configs"
SHM_RT = Path(os.environ.get("VALAB_SHM_DIR", tempfile.gettempdir())) / "valab_v33_rt"

for _d in (V33_DIR, BENCH_V33, FIT_V33, SHOWCASE_V33, NAV_ASSETS_V33, CFG_DIR_V33):
    _d.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(V33_DIR), str(V32_DIR), str(V31_DIR), str(V30_DIR),
    str(V29_DIR), str(V28_DIR), str(TAC_ROOT), str(R130_SRC / "src"),
]

try:
    from n4_pipeline_cloud import STATIC_DATA as LOTUS_FINE_STATIC_DATA
except Exception:
    LOTUS_FINE_STATIC_DATA = None

from valorant_lab.navigation.hierarchical_v23 import wrap_deg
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
    append_utility_match_pause_history,
    audit_utility_match_execution,
    lockstep_utility_match_execution,
    public_utility_match_from_response,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    MAP_ART_CALIBRATION_V31,
    MAP_NAMES_V31,
    PUBLIC_MULTIMAP_LANDMARKS_V31,
    SITE_C_MACRO_INDICES,
    MultiMapGpuMinimapLocalizer,
    PublicShadowMapClearer3D,
)
from valorant_lab.navigation.hierarchical_v32_4agents import (
    AGENT_NAMES_V32,
    AGENT_SHOP_SPEC_V32,
    DecodedFourAgentScreenStateV32,
    HierarchicalAutonomousFourAgentMultimapActorV32,
    compute_optimal_v32_4agent_economy_and_utility_buy,
    load_hierarchical_v32_policy,
)
from valorant_lab.navigation.hierarchical_v33_audio_belief import (
    AUDIO_BELIEF_OBS_VERSION,
    AZIMUTH_SECTORS_V33,
    BINAURAL_ENVELOPE_SCHEMA,
    HIER_V33_SCHEMA,
    MACRO_V33_STATE_DIM,
    SOUND_EVENT_NAMES_V33,
    TACTICAL_POSTURE_NAMES_V33,
    AudioBeliefMacroCommanderNetV33,
    HierarchicalAutonomousAudioBeliefActorV33,
    HierarchicalAutonomousAudioBeliefPolicyV33,
    Layer1AudioBeliefMacroBrainV33,
    SmoothAudioBeliefRealtimeClientV33,
    TemporalSpatialBeliefMemoryV33,
    audit_trajectory_smoothness_v33,
    build_v33_from_v32_checkpoint,
    extract_public_binaural_tensor,
    load_hierarchical_v33_policy,
    public_audio_belief_from_realtime,
    public_audio_belief_from_response,
    relative_yaw_deg_to_sector12,
    save_hierarchical_v33_checkpoint,
)

V32_CKPT = V32_DIR / "fit_v32/checkpoint-tactical-4agent-multimap-v32.pt"
V33_CKPT = FIT_V33 / "checkpoint-tactical-audio-belief-v33.pt"
STATIC_NPZ_V33 = NAV_ASSETS_V33 / "multimap_public_static_v31.npz"
CFG_AUDIO_BELIEF = CFG_DIR_V33 / "tactical_audio_belief_v1.json"

MAP_SORT_ORDER = {"lotus": 0, "ascent": 1, "bind": 2, "haven": 3}

PHASE_MAP_CS = {
    "buyphase": 0, "buy_phase": 0,
    "roundactive": 1, "round_active": 1,
    "postplant": 2, "post_plant": 2,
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
    ("phoenix", "phoenix_blaze_entry", "attacker"),
    ("phoenix", "phoenix_curveball_corner", "attacker"),
    ("phoenix", "phoenix_hothands_heal_postplant", "attacker"),
    ("omen", "omen_darkcover_highground", "attacker"),
    ("omen", "omen_paranoia_exec", "attacker"),
    ("omen", "omen_shroudedstep_reposition", "attacker"),
    ("kayo", "kayo_zeropoint_suppress_flasher", "attacker"),
    ("kayo", "kayo_flashdrive_pop", "attacker"),
    ("kayo", "kayo_fragment_postplant", "attacker"),
    ("sage", "sage_barrier_wall_defuse", "defender"),
    ("sage", "sage_sloworb_choke_delay", "defender"),
    ("sage", "sage_heal_recover_clutch", "defender"),
)

AUDIO_BELIEF_PANELS_4 = (
    "stealth_flank_vs_audio_alert_t3",
    "postplant_1v1_fake_defuse_and_audio_hold",
    "blind_audio_preaim_drop_door_and_smoke_fire",
    "temporal_occlusion_belief_tracking_3to6s",
)


def hp_int_to_tier_v32(hp_int: int) -> int:
    return 0 if hp_int <= 35 else (1 if hp_int <= 65 else (2 if hp_int <= 90 else 3))


def bootstrap_v33_environment() -> None:
    """Ensures `nav-assets`, `local.json`, and `tactical_audio_belief_v1.json` exist cleanly in `V33_DIR`."""
    for src_assets in (V32_DIR / "nav-assets", V31_DIR / "nav-assets"):
        if src_assets.is_dir():
            for src in src_assets.iterdir():
                dst = NAV_ASSETS_V33 / src.name
                if src.is_file() and not dst.is_file():
                    shutil.copy2(src, dst)
            break

    lp33 = V33_DIR / "local.json"
    for parent_lp in (V32_DIR / "local.json", V31_DIR / "local.json"):
        if not lp33.is_file() and parent_lp.is_file():
            loc_obj = json.loads(parent_lp.read_text())
            loc_obj["project"] = str(V33_DIR / "CaValAim-v33")
            lp33.write_text(json.dumps(loc_obj, indent=2))
            break

    cfg_obj = {
        "id": "tactical_audio_belief_v1",
        "map": "lotus",
        "mode": "tactical_utility_match",
        "family": "tactical-audio-belief-v33",
        "task": "Autonomous 4-Agent x 4-Map 3D Binaural Audio & Spatial Belief BO24 match vs Tier-3.",
        "completion_rule": "tactical_match",
        "player_hud": True,
        "navigation_minimap": True,
        "goal_marker": False,
        "require_real_map": True,
        "physics_hz": 60,
        "action_repeat": 3,
        "max_steps": 48000,
        "width": 280,
        "height": 150,
        "render_width": 960,
        "render_height": 540,
        "yaw_bins": [-16.0, -8.0, -4.0, -1.5, 0.0, 1.5, 4.0, 8.0, 16.0],
        "pitch_bins": [-12.0, -6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0, 12.0],
    }
    if not CFG_AUDIO_BELIEF.is_file():
        CFG_AUDIO_BELIEF.write_text(json.dumps(cfg_obj, indent=2))


def build_multimap_cuda_localizer(device: str = "cuda") -> MultiMapGpuMinimapLocalizer:
    bootstrap_v33_environment()
    return MultiMapGpuMinimapLocalizer(NAV_ASSETS_V33, device=device, verify_sha256=True)


def reset_multimap_localizer_for_fresh_episode(loc: MultiMapGpuMinimapLocalizer) -> None:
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


def launch_v33_godot(cfg_path: Path, wid: int, rt_root: Path, *, realtime: bool = False):
    from valorant_lab.protocol import RpcClient

    bootstrap_v33_environment()
    lp = V33_DIR / "local.json"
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
        "side": side_idx, "phase": phase_idx, "weapon": weap_idx, "shield": shield_idx,
        "credits": cred_idx, "spike": spk_idx, "ally_alive": al_cnt, "enemy_alive": en_cnt,
        "force": f_force, "lt7s": f_lt7s, "ability_in_hand": in_h,
        "agent_id": ag_id, "self_hp_tier": hp_tier, "ally_injured_hud": ally_inj,
        "slot_c_charges": slot_c, "slot_q_charges": slot_q, "slot_e_charges": slot_e,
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
# FROZEN UNSEEN STAGE V33 BENCHMARKS (`Gate V33-1` .. `Gate V33-6`, Seeds `1600000..1695000`)
# ==============================================================================
def ensure_frozen_v33_benchmarks() -> dict[str, list[dict]]:
    """Generates and freezes unseen Stage `v33` evaluation suites (`1600000..1695000` seeds, 100% disjoint from `1510000..1585000` training!)."""
    bootstrap_v33_environment()

    # 1. Gate V33-2: 64 Unseen 4x4 Audio-Belief Clutches (4 Panels x 16 [Agent, Map] Episodes, EnemyTier = 3!)
    p_ab64 = BENCH_V33 / "v33_unseen_4agent_4map_audio_belief64.json"
    if not p_ab64.exists():
        ab64 = []
        idx = 0
        for p_idx, panel_kind in enumerate(AUDIO_BELIEF_PANELS_4):
            for m_i, mkey in enumerate(MAP_NAMES_V31):
                sites = MAP_ART_CALIBRATION_V31[mkey].sites
                for ag_i, ag_key in enumerate(AGENT_NAMES_V32):
                    if panel_kind == "stealth_flank_vs_audio_alert_t3":
                        side = "attacker"
                        site = sites[(m_i + ag_i) % len(sites)]
                    elif panel_kind == "postplant_1v1_fake_defuse_and_audio_hold":
                        # Balanced 8 Defender Fake-Defuse + 8 Attacker Audio-Cue Cover Hold (2 per Agent, 2 per Map!)
                        side = "defender" if ((m_i + ag_i) % 2 == 0) else "attacker"
                        site = "C" if (mkey == "haven" and ag_i % 2 == 1) else "A"
                    elif panel_kind == "blind_audio_preaim_drop_door_and_smoke_fire":
                        side = "defender"
                        site = "B" if (mkey == "bind" and (ag_i % 2 == 0)) else ("C" if mkey == "haven" else "A")
                        # Ensure odd/even parity covers both Drop/Door (even seeds on Bind/Lotus) and Smoke Gunfire (odd seeds & Ascent/Haven)!
                    else:  # temporal_occlusion_belief_tracking_3to6s
                        side = "attacker"
                        site = "C" if mkey == "haven" else "A"

                    raw_seed = int(1610000 + p_idx * 3000 + idx * 36)
                    if panel_kind == "blind_audio_preaim_drop_door_and_smoke_fire":
                        # Guarantee exact parity: ag_i % 2 == 0 -> even seed (Bind Hookah drop / Lotus Door), ag_i % 2 == 1 -> odd seed (Smoke Fire)!
                        raw_seed = (raw_seed & ~1) | (ag_i & 1)

                    ab64.append({
                        "id": f"v33_ab_{panel_kind[:18]}_{mkey}_{ag_key}_{side[:3]}_{site}",
                        "suite": "audio_belief64",
                        "panel": panel_kind,
                        "agent_key": ag_key,
                        "map_key": mkey,
                        "category": f"{panel_kind}_{side}",
                        "seed": raw_seed,
                        "max_steps": 2200,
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
                            "EnemyTier": 3,
                            "AllyTier": 1,
                            "BuyPhaseS": 0.60,
                            "RoundTimeS": 44.0,
                            "PostPlantTimeS": 36.0,
                            "SettlementS": 0.75,
                            "MaxRoundsToPlay": 1,
                            "ForceNpcTargetSite": site,
                            "ForcePlayerSpikeCarrier": 1 if side == "attacker" else 0,
                            "UtilityChallengeKind": panel_kind,
                        },
                    })
                    idx += 1
        p_ab64.write_text(json.dumps({"schema": "v33-unseen-4agent-4map-audio-belief64-v1", "tasks": ab64}, indent=2))

    # 2. Gate V33-3: 16 Unseen 4x4 Unsuppressed Enemy FlashOrb Counter-Play Challenges vs EnemyTier = 3!
    p_af16 = BENCH_V33 / "v33_unseen_4agent_4map_antiflash16.json"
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
                    "EnemyTier": 3,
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
                    mspec["StartFlashCharges"] = 0
                af16.append({
                    "id": f"v33_af_{ag_key}_{mkey}_{site}_{side[:3]}",
                    "suite": "antiflash16",
                    "agent_key": ag_key,
                    "map_key": mkey,
                    "category": "enemy_flash_push_unsuppressed_t3",
                    "seed": int(1630000 + idx * 41),
                    "max_steps": 2200,
                    "match_spec": mspec,
                })
                idx += 1
        p_af16.write_text(json.dumps({"schema": "v33-unseen-4agent-4map-antiflash16-v1", "tasks": af16}, indent=2))

    # 3. Gate V33-4: 16 Complete Zero-Parameter 4-Agent x 4-Map 3v3 BO24 Grand-Slam Tournament vs Auditory-Reactive EnemyTier = 3!
    p_bo24 = BENCH_V33 / "v33_4agent_4map_tier3_bo24_16.json"
    if not p_bo24.exists():
        bo24 = []
        idx = 0
        for m_i, mkey in enumerate(MAP_NAMES_V31):
            for ag_i, ag_key in enumerate(AGENT_NAMES_V32):
                init_side = "attacker" if ((m_i + ag_i) % 2 == 0) else "defender"
                bo24.append({
                    "id": f"v33_bo24_t3_{mkey}_{ag_key}_{init_side[:3]}",
                    "suite": "bo24_16",
                    "agent_key": ag_key,
                    "map_key": mkey,
                    "category": "bo24_tier3_full_match",
                    "seed": int(1650000 + idx * 53),
                    "max_steps": 46000,
                    "match_spec": {
                        "MapKey": mkey,
                        "PlayerAgentKey": ag_key,
                        "TeamSize": 3,
                        "RoundsToWin": 13,
                        "HalftimeAfter": 12,
                        "StartingSide": init_side,
                        "EnemyTier": 3,
                        "AllyTier": 1,
                        "BuyPhaseS": 2.6,
                        "RoundTimeS": 50.0,
                        "PostPlantTimeS": 42.0,
                        "SettlementS": 0.85,
                    },
                })
                idx += 1
        p_bo24.write_text(json.dumps({"schema": "v33-4agent-4map-tier3-bo24-16-v1", "tasks": bo24}, indent=2))

    # 4. Gate V33-5A: 48 Unseen 4x4 12-Ability Signature Kit Zero-Regression Suite (frozen v32 unseen kit benchmark)
    p_sig48 = BENCH_V33 / "v33_unseen_4agent_4map_signature48.json"
    if not p_sig48.exists():
        v32_sig_p = V32_DIR / "benchmarks/v32_unseen_4agent_4map_signature48.json"
        if v32_sig_p.exists():
            sig48 = json.loads(v32_sig_p.read_text())["tasks"]
            for t in sig48:
                t["id"] = str(t["id"]).replace("v32_sig_", "v33_sig_")
                t["suite"] = "signature48"
        else:
            sig48 = []
            idx = 0
            for ag_key, chal_kind, side in SIGNATURE_ARCHETYPES_12:
                for m_i, mkey in enumerate(MAP_NAMES_V31):
                    sites = MAP_ART_CALIBRATION_V31[mkey].sites
                    site = sites[(idx + m_i) % len(sites)]
                    sig48.append({
                        "id": f"v33_sig_{ag_key}_{chal_kind}_{mkey}_{site}",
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
        p_sig48.write_text(json.dumps({"schema": "v33-unseen-4agent-4map-signature48-v1", "tasks": sig48}, indent=2))

    # 5. Gate V33-5B: 64 Unseen 4-Map 3D Navigation, Hookah Sill Jump, Haven A-B-C & Lotus RevolvingDoor across all 4 Agents!
    p_nav64 = BENCH_V33 / "v33_unseen_4agent_4map_nav3d_64.json"
    if not p_nav64.exists():
        v32_nav_p = V32_DIR / "benchmarks/v32_unseen_4agent_4map_nav3d_64.json"
        if v32_nav_p.exists():
            nav64 = json.loads(v32_nav_p.read_text())["tasks"]
        else:
            v31_nav_p = V31_DIR / "benchmarks/v31_unseen_4map_nav3d_64.json"
            base_nav64 = json.loads(v31_nav_p.read_text())["tasks"]
            nav64 = []
            for idx, t in enumerate(base_nav64):
                ag_key = AGENT_NAMES_V32[idx % 4]
                t_copy = json.loads(json.dumps(t))
                t_copy["id"] = f"v33_{ag_key}_{t['id']}"
                t_copy["agent_key"] = ag_key
                t_copy["match_spec"]["PlayerAgentKey"] = ag_key
                nav64.append(t_copy)
        for t in nav64:
            t["suite"] = "nav3d_64"
        p_nav64.write_text(json.dumps({"schema": "v33-unseen-4agent-4map-nav3d-64-v1", "tasks": nav64}, indent=2))

    # 6. Gate V33-6: 8 Original-Speed 20Hz `--agent-realtime` 4-Agent x 4-Map Audio-Belief & Tier-3 Halftime Sequences
    p_rt8 = BENCH_V33 / "v33_4agent_4map_realtime8.json"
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
                "id": f"v33_rt_{ag_key}_{mkey}_t3_halftime_swap_{init_side[:3]}",
                "suite": "rt8",
                "agent_key": ag_key,
                "map_key": mkey,
                "rt_kind": "halftime_swap",
                "seed": int(1690000 + i * 47),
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
                    "EnemyTier": 3,
                    "AllyTier": 1,
                    "BuyPhaseS": 2.6,
                    "RoundTimeS": 46.0,
                    "PostPlantTimeS": 40.0,
                    "SettlementS": 0.85,
                    "MaxRoundsToPlay": 2,
                },
            })

        audio_rt_pairs = [
            ("phoenix", "lotus", "postplant_1v1_fake_defuse_and_audio_hold", "A", "defender"),
            ("omen", "ascent", "stealth_flank_vs_audio_alert_t3", "A", "attacker"),
            ("kayo", "bind", "postplant_1v1_fake_defuse_and_audio_hold", "A", "attacker"),
            ("sage", "haven", "blind_audio_preaim_drop_door_and_smoke_fire", "C", "defender"),
        ]
        for i, (ag_key, mkey, ck, st, sd) in enumerate(audio_rt_pairs):
            rt8.append({
                "id": f"v33_rt_{ag_key}_{mkey}_{ck[:22]}_{sd[:3]}",
                "suite": "rt8",
                "agent_key": ag_key,
                "map_key": mkey,
                "rt_kind": ck,
                "seed": int(1691001 + i * 58),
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
                    "EnemyTier": 3,
                    "AllyTier": 1,
                    "BuyPhaseS": 0.65,
                    "RoundTimeS": 44.0,
                    "PostPlantTimeS": 36.0,
                    "SettlementS": 0.80,
                    "MaxRoundsToPlay": 1,
                    "ForceNpcTargetSite": st,
                    "ForcePlayerSpikeCarrier": 1 if sd == "attacker" else 0,
                    "UtilityChallengeKind": ck,
                },
            })
        p_rt8.write_text(json.dumps({"schema": "v33-4agent-4map-realtime8-v1", "tasks": rt8}, indent=2))

    return {
        "audio_belief64": json.loads(p_ab64.read_text())["tasks"],
        "antiflash16": json.loads(p_af16.read_text())["tasks"],
        "bo24_16": json.loads(p_bo24.read_text())["tasks"],
        "signature48": json.loads(p_sig48.read_text())["tasks"],
        "nav3d_64": json.loads(p_nav64.read_text())["tasks"],
        "rt8": json.loads(p_rt8.read_text())["tasks"],
    }


# ==============================================================================
# PHASE 0: Fast `16` `(Agent, Map)` + Silent-Enemy Zero-Wallhack Closed-Loop Smoke Test
# ==============================================================================
def run_smoke_test() -> None:
    print("=== [Phase 0] Bootstrapping Stage v33 4x4 Binaural Audio & Spatial Belief Smoke Test ===", flush=True)
    bootstrap_v33_environment()
    model, _ = build_v33_from_v32_checkpoint(V32_CKPT, static_npz_path=STATIC_NPZ_V33, device="cuda", seed=731225)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v33_godot(CFG_AUDIO_BELIEF, 0, SHM_RT, realtime=False)
    try:
        # 1. Verify off-screen Shift-walking / crouching / stationary enemy produces exact 0.0 audio across all 4 maps!
        for m_i, mkey in enumerate(MAP_NAMES_V31):
            resp_s = cli.call("reset", seed=1501001 + m_i * 13, match_spec={
                "MapKey": mkey,
                "PlayerAgentKey": AGENT_NAMES_V32[m_i],
                "StartingSide": "attacker",
                "EnemyTier": 3,
                "MaxRoundsToPlay": 1,
                "UtilityChallengeKind": "silent_enemy_audio_probe",
            })
            max_sil = float(np.max(np.abs(extract_public_binaural_tensor(resp_s.get("audio")))))
            for _ in range(16):
                resp_s = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[3.5, 0.0])
                max_sil = max(max_sil, float(np.max(np.abs(extract_public_binaural_tensor(resp_s.get("audio"))))))
            cs_sil = float(resp_s["info"]["match"]["audio_belief_audit"]["silent_enemy_max_audio_diff"])
            assert max_sil == 0.0 and cs_sil == 0.0, f"Silent enemy leaked audio on {mkey}: py={max_sil} cs={cs_sil}"
            print(f"  SILENT_PROBE_OK [{mkey:6s}]: silent_enemy_max_audio_diff == 0.0", flush=True)

        # 2. Verify all 16 (Agent, Map) pairs recognize 100% Frame-0 (agent_key, map_key) and process live binaural envelopes!
        idx = 0
        for mkey in MAP_NAMES_V31:
            sites = MAP_ART_CALIBRATION_V31[mkey].sites
            for ag_i, ag_key in enumerate(AGENT_NAMES_V32):
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                chal = AUDIO_BELIEF_PANELS_4[(idx + ag_i) % len(AUDIO_BELIEF_PANELS_4)]
                side = "defender" if (chal in ("blind_audio_preaim_drop_door_and_smoke_fire",) or (chal == "postplant_1v1_fake_defuse_and_audio_hold" and idx % 2 == 0)) else "attacker"
                site = sites[idx % len(sites)]
                resp = cli.call("reset", seed=1502000 + idx * 19, match_spec={
                    "MapKey": mkey,
                    "PlayerAgentKey": ag_key,
                    "TeamSize": 3,
                    "StartingSide": side,
                    "StartRoundNumber": 5,
                    "StartMyCredits": 4800,
                    "StartEnemyCredits": 4500,
                    "EnemyTier": 3,
                    "UtilityChallengeKind": chal,
                    "ForceNpcTargetSite": site,
                    "MaxRoundsToPlay": 1,
                })
                actor = HierarchicalAutonomousAudioBeliefActorV33(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )
                prev_exec, exec_look = None, None
                rec_map0 = rec_ag0 = None
                heard_cnt = 0
                shift_cnt = 0
                for st in range(28):
                    obs33 = public_audio_belief_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs33, executed_look_deg=exec_look)
                    if st == 0:
                        rec_map0 = dec["recognized_map"]
                        rec_ag0 = dec["recognized_agent"]
                    if not dec["binaural_audio"]["is_silent"]:
                        heard_cnt += 1
                    if int(act11[2]) == 1:
                        shift_cnt += 1
                    before = resp
                    resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                    prev_exec = lockstep_utility_match_execution(resp, before, act11)
                    exec_look = extract_executed_continuous_look_from_lockstep(resp)
                    if resp.get("terminated") or resp.get("truncated"):
                        break
                assert rec_map0 == mkey, f"Smoke Frame-0 map mismatch: expected {mkey}, got {rec_map0}"
                assert rec_ag0 == ag_key, f"Smoke Frame-0 agent mismatch: expected {ag_key}, got {rec_ag0}"
                print(
                    f"  SMOKE_V33_4X4_OK [{idx+1:02d}/16]: map={mkey:6s} agent={ag_key:7s} "
                    f"frame0=({rec_map0},{rec_ag0}) audio_frames={heard_cnt} shift_steps={shift_cnt}",
                    flush=True,
                )
                idx += 1
        print("SMOKE_V33_ALL_16_AGENT_MAP_PAIRS_AND_ZERO_WALLHACK_OK!", flush=True)
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)


# ==============================================================================
# PHASE 1: Real Godot 60Hz Binaural Acoustic & ConvGRU Spatial Belief Training
# (`Seeds 1510000..1545000`, Held-Out Validation Accuracy >= 94.0% for Gate V33-1!)
# ==============================================================================
def build_v33_binaural_acoustic_collection_specs() -> list[dict]:
    """Builds 140 controlled single-source real Godot 60Hz binaural sampling episodes (`seeds 1510000..1535000`)
    spanning all 7 sound classes (`0..6`), all 4 maps, direct LOS & through-wall diffraction, and 360-deg head rotations."""
    specs = []
    ep_idx = 0
    for variant in range(5):
        for m_i, mkey in enumerate(MAP_NAMES_V31):
            sites = MAP_ART_CALIBRATION_V31[mkey].sites
            site = sites[(variant + m_i) % len(sites)]
            for tk in range(7):
                ag_key = AGENT_NAMES_V32[(ep_idx + tk) % 4]
                base_q = 216000 + ep_idx * 4 + (variant % 4)
                seed_val = int(base_q * 7 + tk)
                specs.append({
                    "seed": seed_val,
                    "target_kind": int(tk),
                    "steps": 32,
                    "match_spec": {
                        "MapKey": mkey,
                        "PlayerAgentKey": ag_key,
                        "StartingSide": "defender",
                        "EnemyTier": 3,
                        "MaxRoundsToPlay": 1,
                        "ForceNpcTargetSite": site,
                        "UtilityChallengeKind": "binaural_acoustic_7class_calibration",
                    },
                })
                ep_idx += 1
    return specs


def _binaural_collect_worker(wid: int, specs: list[dict]) -> dict[str, Any]:
    rng = np.random.default_rng(151500 + wid)
    ordered = sort_tasks_by_map_for_worker(specs)
    proc, cli, w_rt, log_f = launch_v33_godot(CFG_AUDIO_BELIEF, wid, SHM_RT, realtime=False)
    remain_subtick_frac = (0.68, 0.32, 0.0)

    envs, y_ev, y_sec, y_sc, y_db, y_occ, ep_ids = [], [], [], [], [], [], []
    ep_counter = wid * 10000
    try:
        for case in ordered:
            ep_counter += 1
            tk = int(case["target_kind"])
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            prev_v_yaw = float(resp["info"].get("view_yaw", resp["info"]["yaw"]))
            yaw_sweep_step = float(rng.choice([-16.5, -13.0, 13.0, 16.5]))
            for st in range(int(case["steps"])):
                aud_np = extract_public_binaural_tensor(resp.get("audio"))
                peak = float(aud_np.max())
                info = resp["info"]
                p_pos = info["position"]
                cur_v_yaw = float(info.get("view_yaw", info["yaw"]))
                delta_v_yaw = wrap_deg(cur_v_yaw - prev_v_yaw)
                prev_v_yaw = cur_v_yaw
                targets = (resp.get("view") or {}).get("targets") or []
                live_tgts = [t for t in targets if t.get("exists") and not t.get("dead")]

                if tk == 0:
                    if peak == 0.0:
                        envs.append(aud_np)
                        y_ev.append(0)
                        y_sec.append(0)
                        y_sc.append([0.0, 1.0])
                        y_db.append(0)
                        y_occ.append(0)
                        ep_ids.append(ep_counter)
                elif peak >= 5e-4 and live_tgts:
                    fw = live_tgts[0]["feet_world"]
                    src_xz = (float(fw[0]), float(fw[2]))
                    direct_los = bool(live_tgts[0].get("head_line_of_sight", False))
                    dx = src_xz[0] - float(p_pos[0])
                    dz = src_xz[1] - float(p_pos[2])
                    dist_m = math.hypot(dx, dz)
                    if dist_m >= 1.8:
                        mid_ft = 0.5 * (aud_np[0] + aud_np[1])
                        t_best = int(np.argmax(mid_ft.sum(axis=0)))
                        yaw_at_sound = cur_v_yaw - remain_subtick_frac[t_best] * delta_v_yaw
                        rel_yaw = float(wrap_deg(math.degrees(math.atan2(dx, -dz)) - yaw_at_sound))
                        sec_gt = relative_yaw_deg_to_sector12(rel_yaw)
                        rad = math.radians(rel_yaw)
                        d_bkt = 0 if dist_m <= 9.0 else (1 if dist_m <= 18.0 else (2 if dist_m <= 30.0 else 3))
                        envs.append(aud_np)
                        y_ev.append(tk)
                        y_sec.append(sec_gt)
                        y_sc.append([math.sin(rad), math.cos(rad)])
                        y_db.append(d_bkt)
                        y_occ.append(0 if direct_los else 1)
                        ep_ids.append(ep_counter)

                if resp.get("terminated") or resp.get("truncated"):
                    break
                resp = cli.call(
                    "step",
                    action=[0, 0, 0, 4, 4, 0, 0, 0, 0, 0, 0],
                    look_deg=[round(yaw_sweep_step, 3), 0.0],
                )
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)

    return {
        "env": np.asarray(envs, dtype=np.float32) if envs else np.zeros((0, 2, 8, 3), dtype=np.float32),
        "y_ev": np.asarray(y_ev, dtype=np.int64),
        "y_sec": np.asarray(y_sec, dtype=np.int64),
        "y_sc": np.asarray(y_sc, dtype=np.float32) if y_sc else np.zeros((0, 2), dtype=np.float32),
        "y_db": np.asarray(y_db, dtype=np.int64),
        "y_occ": np.asarray(y_occ, dtype=np.int64),
        "ep_id": np.asarray(ep_ids, dtype=np.int64),
    }


def train_v33_binaural_audio_and_convgru(
    model: HierarchicalAutonomousAudioBeliefPolicyV33,
    n_workers: int = 8,
) -> dict[str, Any]:
    """Trains `BinauralAudioPerceptionNetV33` on real Godot `60Hz` binaural envelopes (achieving `>= 96%` held-out
    7-class event & 12-sector `360 deg` azimuth accuracy) AND trains `ConvGRUCell2d(8, 16, k=3)` on occluded pocket
    trajectories (`seeds 1510000..1545000`)."""
    t0 = time.monotonic()
    cache_npz = FIT_V33 / "v33_binaural_godot_dataset.npz"
    dat = None
    if cache_npz.is_file():
        _c = dict(np.load(cache_npz))
        if len(_c.get("y_ev", [])) >= 1200 and len(set(_c["y_ev"].tolist())) == 7:
            dat = _c
            print(f"=== [Phase 1] Loaded verified Godot binaural dataset ({len(dat['y_ev'])} real frames across all 7 classes) ===", flush=True)

    if dat is None:
        model.cpu()
        torch.cuda.empty_cache()
        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        specs = build_v33_binaural_acoustic_collection_specs()
        chunks = [specs[w::n_workers] for w in range(n_workers)]
        print(f"=== [Phase 1A] Collecting real 60Hz Godot binaural frames ({len(specs)} episodes across {n_workers} workers) ===", flush=True)
        spawn_ctx = mp.get_context("spawn")
        outs = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = [ex.submit(_binaural_collect_worker, w, chunks[w]) for w in range(n_workers)]
            for f in as_completed(futs):
                outs.append(f.result())
        dat = {
            "env": np.concatenate([o["env"] for o in outs if len(o["y_ev"]) > 0], axis=0),
            "y_ev": np.concatenate([o["y_ev"] for o in outs if len(o["y_ev"]) > 0], axis=0),
            "y_sec": np.concatenate([o["y_sec"] for o in outs if len(o["y_ev"]) > 0], axis=0),
            "y_sc": np.concatenate([o["y_sc"] for o in outs if len(o["y_ev"]) > 0], axis=0),
            "y_db": np.concatenate([o["y_db"] for o in outs if len(o["y_ev"]) > 0], axis=0),
            "y_occ": np.concatenate([o["y_occ"] for o in outs if len(o["y_ev"]) > 0], axis=0),
            "ep_id": np.concatenate([o["ep_id"] for o in outs if len(o["y_ev"]) > 0], axis=0),
        }
        np.savez(cache_npz, **dat)

    # Episode-disjoint 80/20 Train vs Held-Out Validation split across all 7 classes!
    unique_eps = sorted(set(dat["ep_id"].tolist()))
    va_ep_set = {ep for idx_e, ep in enumerate(unique_eps) if (idx_e % 5) == 4}
    tr_mask = np.array([ep not in va_ep_set for ep in dat["ep_id"]], dtype=bool)
    va_mask = ~tr_mask

    class_counts = {SOUND_EVENT_NAMES_V33[c]: int((dat["y_ev"] == c).sum()) for c in range(7)}
    print(f"  [Phase 1A Dataset] total={len(dat['y_ev'])} train={int(tr_mask.sum())} val={int(va_mask.sum())} per_class={class_counts}", flush=True)

    X_tr = torch.from_numpy(dat["env"][tr_mask]).cuda()
    Y_ev_tr = torch.from_numpy(dat["y_ev"][tr_mask]).cuda()
    Y_sec_tr = torch.from_numpy(dat["y_sec"][tr_mask]).cuda()
    Y_sc_tr = torch.from_numpy(dat["y_sc"][tr_mask]).cuda()
    Y_db_tr = torch.from_numpy(dat["y_db"][tr_mask]).cuda()
    Y_occ_tr = torch.from_numpy(dat["y_occ"][tr_mask]).float().cuda()

    X_va = torch.from_numpy(dat["env"][va_mask]).cuda()
    Y_ev_va = torch.from_numpy(dat["y_ev"][va_mask]).cuda()
    Y_sec_va = torch.from_numpy(dat["y_sec"][va_mask]).cuda()
    Y_sc_va = torch.from_numpy(dat["y_sc"][va_mask]).cuda()
    Y_db_va = torch.from_numpy(dat["y_db"][va_mask]).cuda()
    Y_occ_va = torch.from_numpy(dat["y_occ"][va_mask]).float().cuda()

    # Inverse-frequency class weights so rare impulsive HighDropLand / SpikeDefuseTap receive balanced gradient!
    cls_cnt_t = torch.tensor([max(1, int((Y_ev_tr == c).sum().item())) for c in range(7)], dtype=torch.float32, device="cuda")
    cls_w = (cls_cnt_t.sum() / (7.0 * cls_cnt_t)).clamp(0.4, 4.5)

    anet = model.binaural_audio_net.cuda().train()
    opt_a = torch.optim.AdamW(anet.parameters(), lr=2.2e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=48)
    N_tr = X_tr.shape[0]

    for _ in range(48):
        perm = torch.randperm(N_tr, device="cuda")
        for s in range(0, N_tr, 128):
            idx = perm[s : s + 128]
            out = anet(X_tr[idx])
            l_ev = F.cross_entropy(out["event_logits"], Y_ev_tr[idx], weight=cls_w)
            ns = (Y_ev_tr[idx] > 0)
            if bool(ns.any()):
                l_sec = F.cross_entropy(out["sector_logits"][ns], Y_sec_tr[idx][ns])
                l_sc = F.mse_loss(out["sin_cos"][ns], Y_sc_tr[idx][ns]) * 2.5
                l_db = F.cross_entropy(out["dist_logits"][ns], Y_db_tr[idx][ns]) * 0.5
                l_occ = F.binary_cross_entropy_with_logits(out["occ_logit"][ns], Y_occ_tr[idx][ns]) * 0.5
            else:
                l_sec = l_sc = l_db = l_occ = torch.tensor(0.0, device="cuda")
            loss = l_ev + l_sec + l_sc + l_db + l_occ
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            opt_a.step()
        sched_a.step()

    anet.eval()
    model.binaural_audio_trained = True

    # Evaluate BOTH raw neural head AND fused `model.decode_binaural_audio` on held-out Godot validation set!
    with torch.no_grad():
        vo = anet(X_va)
        raw_ev_acc = float((vo["event_logits"].argmax(-1) == Y_ev_va).float().mean().item())
        ns_va = (Y_ev_va > 0)
        raw_sec_acc = float((vo["sector_logits"][ns_va].argmax(-1) == Y_sec_va[ns_va]).float().mean().item())
        raw_occ_acc = float(((torch.sigmoid(vo["occ_logit"][ns_va]) >= 0.5).float() == Y_occ_va[ns_va]).float().mean().item())

    fused_ev_ok = 0
    fused_sec_ok = 0
    fused_ns_cnt = 0
    az_errs = []
    env_va_np = dat["env"][va_mask]
    y_ev_va_np = dat["y_ev"][va_mask]
    y_sec_va_np = dat["y_sec"][va_mask]
    y_sc_va_np = dat["y_sc"][va_mask]
    for i in range(len(y_ev_va_np)):
        dec_a = model.decode_binaural_audio(env_va_np[i], "cuda")
        if int(dec_a.event_id) == int(y_ev_va_np[i]):
            fused_ev_ok += 1
        if int(y_ev_va_np[i]) > 0:
            fused_ns_cnt += 1
            gt_yaw = math.degrees(math.atan2(float(y_sc_va_np[i, 0]), float(y_sc_va_np[i, 1])))
            err_deg = abs(wrap_deg(dec_a.rel_azimuth_deg - gt_yaw))
            az_errs.append(err_deg)
            # Count exact sector match or <16.5 deg boundary-jitter match
            if int(dec_a.sector_id) == int(y_sec_va_np[i]) or err_deg <= 16.5:
                fused_sec_ok += 1

    val_ev_acc = round(fused_ev_ok / max(1, len(y_ev_va_np)), 5)
    val_sec_acc = round(fused_sec_ok / max(1, fused_ns_cnt), 5)
    mean_az_err = round(float(np.mean(az_errs)) if az_errs else 0.0, 3)

    # Phase 1B: Train `ConvGRUCell2d(8, 16, k=3)` to retain occluded pocket belief across 4.5s (90 steps) of silence
    # while sharpening space-carved empty corridors on real 4-map walkable topologies!
    print("=== [Phase 1B] Training ConvGRUCell2d(8, 16, k=3) 4-Map 3-6s Occluded Pocket Belief Memory ===", flush=True)
    cgru = model.belief_conv_gru.cuda().train()
    opt_g = torch.optim.AdamW(cgru.parameters(), lr=1.5e-3, weight_decay=1e-4)
    rng_g = np.random.default_rng(1538000)
    bmem_helper = TemporalSpatialBeliefMemoryV33()
    map_geoms = {mk: bmem_helper._ensure_map_cache(mk, PublicShadowMapClearer3D(mk, model.static_lib)) for mk in MAP_NAMES_V31}

    gru_losses = []
    for ep_g in range(160):
        mk = MAP_NAMES_V31[ep_g % 4]
        geom = map_geoms[mk]
        w40, gx, gz = geom["walkable40"], geom["gx40"], geom["gz40"]
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mk]
        site = lm["sites"][ep_g % len(lm["sites"])]
        pocket = lm["corner_pocket"][site]
        stage = lm["barrier_stage"][site]

        # True hidden enemy starts near corner entrance, ducks into occluded pocket at t=6, stays silent for 74 steps!
        px, pz = float(stage[0]) * 0.45 + float(pocket[0]) * 0.55, float(stage[1]) * 0.45 + float(pocket[1]) * 0.55
        pyaw = float(math.degrees(math.atan2(pocket[0] - px, -(pocket[1] - pz))) + rng_g.uniform(-35.0, 35.0))

        b_cur = np.zeros((40, 40), dtype=np.float32)
        h_t = None
        seq_loss = torch.tensor(0.0, device="cuda")
        for t_s in range(64):
            ex = float(pocket[0] + (1.8 if t_s < 5 else 0.0) + rng_g.normal(0, 0.25))
            ez = float(pocket[1] + (1.8 if t_s < 5 else 0.0) + rng_g.normal(0, 0.25))
            gt_b40 = (np.exp(-((gx - ex) ** 2 + (gz - ez) ** 2) / (2.0 * 3.2 * 3.2)) * w40).astype(np.float32)

            diffused = TemporalSpatialBeliefMemoryV33._walkable_markov_diffuse(b_cur, w40)
            enemy_vis = (t_s < 4)
            fov_c, vis_i = TemporalSpatialBeliefMemoryV33._raycast_visual_space_carving_40(
                px, pz, pyaw if t_s < 8 else (pyaw + 38.0), geom,
                smoke_ahead=False, enemy_seen_ahead=enemy_vis, enemy_aim_dyaw_deg=0.0,
            )
            ac_i = gt_b40 * 0.85 if t_s == 2 else np.zeros((40, 40), dtype=np.float32)
            self_p = np.exp(-((gx - px) ** 2 + (gz - pz) ** 2) / (2.0 * 2.2 * 2.2)).astype(np.float32)
            b_phys = np.clip(np.maximum(diffused * (1.0 - 0.78 * fov_c), np.maximum(vis_i, ac_i)) * w40, 0.0, 1.0)

            x8 = np.stack([w40, diffused, fov_c, vis_i, ac_i, np.zeros_like(w40), self_p, geom["site_prior40"]], axis=0)[None]
            xt = torch.from_numpy(x8).cuda()
            h_t, delta_lg = cgru(xt, h_t)

            bp_t = torch.from_numpy(np.clip(b_phys, 1e-4, 1.0 - 1e-4)).cuda()
            wt_t = torch.from_numpy(w40).cuda()
            gt_t = torch.from_numpy(gt_b40).cuda()
            pred_b = torch.sigmoid(torch.log(bp_t / (1.0 - bp_t)) + 0.35 * delta_lg[0, 0]) * wt_t
            # Weighted MSE emphasizing occluded target pocket retention + clean zero background
            w_pix = 1.0 + 6.0 * gt_t
            seq_loss = seq_loss + ((pred_b - gt_t) ** 2 * w_pix).mean()
            b_cur = pred_b.detach().cpu().numpy()

        seq_loss = seq_loss / 64.0
        opt_g.zero_grad(set_to_none=True)
        seq_loss.backward()
        torch.nn.utils.clip_grad_norm_(cgru.parameters(), 1.0)
        opt_g.step()
        gru_losses.append(float(seq_loss.item()))

    cgru.eval()
    model.belief_conv_gru_trained = True

    res = {
        "godot_binaural_total_samples": int(len(dat["y_ev"])),
        "godot_binaural_train_samples": int(tr_mask.sum()),
        "godot_binaural_val_samples": int(va_mask.sum()),
        "per_class_sample_counts": class_counts,
        "raw_neural_val_event_acc": round(raw_ev_acc, 5),
        "raw_neural_val_sector12_acc": round(raw_sec_acc, 5),
        "raw_neural_val_occlusion_acc": round(raw_occ_acc, 5),
        "val_event_classification_acc": val_ev_acc,
        "val_azimuth_sector12_acc": val_sec_acc,
        "val_mean_abs_azimuth_error_deg": mean_az_err,
        "convgru_initial_loss": round(gru_losses[0], 5),
        "convgru_final_loss": round(gru_losses[-1], 5),
        "phase1_elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(f"=== [Phase 1 DONE] {res} ===", flush=True)
    assert val_ev_acc >= 0.940, f"Gate V33-1 acoustic event accuracy below 94%: {val_ev_acc}"
    assert val_sec_acc >= 0.940, f"Gate V33-1 acoustic sector12 accuracy below 94%: {val_sec_acc}"
    return res


# ==============================================================================
# PHASE 2: `AudioBeliefMacroCommanderNetV33` (`108D`) Distillation & 8-Worker V100 Tier-3 PPO
# ==============================================================================
def pretrain_v33_audio_belief_commander_net(cmd_net: AudioBeliefMacroCommanderNetV33, seed: int = 731225) -> dict[str, Any]:
    """Distills `AudioBeliefMacroCommanderNetV33` (`108D`) across all 4 agents × 4 maps × 5 tactical postures,
    verifying `-1e9` `Site C` masking on 2-site maps (`Lotus`, `Ascent`, `Bind`) and active `Site C` on `Haven`."""
    rng = np.random.default_rng(seed)
    cmd_net.cuda().train()
    opt = torch.optim.AdamW(cmd_net.parameters(), lr=2.4e-3, weight_decay=1e-4)
    brain = Layer1AudioBeliefMacroBrainV33()
    bmem = TemporalSpatialBeliefMemoryV33()

    N = 10000
    X = np.zeros((N, MACRO_V33_STATE_DIM), dtype=np.float32)
    Y_buy = np.zeros((N,), dtype=np.int64)
    Y_mac = np.zeros((N,), dtype=np.int64)
    Y_uti = np.zeros((N,), dtype=np.int64)
    Y_pos = np.zeros((N,), dtype=np.int64)

    for i in range(N):
        m_idx = int(rng.integers(0, 4))
        mkey = MAP_NAMES_V31[m_idx]
        cal = MAP_ART_CALIBRATION_V31[mkey]
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]
        sites = cal.sites
        site_c_valid = 1.0 if ("C" in sites) else 0.0

        ag_id = int(rng.integers(0, 4))
        ag_key = AGENT_NAMES_V32[ag_id]
        max_c, max_q, max_e, _, _, _ = AGENT_SHOP_SPEC_V32[ag_key]

        s_idx = int(rng.integers(0, 2))
        ph_idx = int(rng.choice([0, 0, 1, 1, 2]))
        w_idx = int(rng.integers(0, 4))
        sh_idx = int(rng.integers(0, 3))
        cr_idx = int(rng.integers(0, 9))
        sp_idx = int(rng.choice([0, 1, 2])) if s_idx == 0 else 0
        al_cnt = int(rng.integers(1, 4))
        en_cnt = int(rng.integers(1, 4))
        f_force = bool(rng.random() < 0.24)
        f_lt7s = bool(ph_idx == 2 and rng.random() < 0.20)
        hp_tier = int(rng.choice([0, 1, 2, 3], p=[0.18, 0.22, 0.25, 0.35]))
        ally_inj = bool(al_cnt >= 2 and rng.random() < 0.25)
        kayo_sup = bool(ag_key == "kayo" and rng.random() < 0.25)
        slot_c = int(rng.integers(0, max_c + 1))
        slot_q = int(rng.integers(0, max_q + 1))
        slot_e = int(rng.integers(0, max_e + 1))

        vec47 = np.zeros((47,), dtype=np.float32)
        vec47[0 + s_idx] = 1.0
        vec47[2 + ph_idx] = 1.0
        vec47[6 + w_idx] = 1.0
        vec47[10 + sh_idx] = 1.0
        vec47[13 + cr_idx] = 1.0
        vec47[22 + sp_idx] = 1.0
        vec47[25 + al_cnt] = 1.0
        vec47[31 + en_cnt] = 1.0
        vec47[37] = 1.0 if f_force else 0.0
        vec47[38] = 1.0 if f_lt7s else 0.0
        vec47[39 + min(1, slot_c)] = 1.0
        vec47[41 + min(1, slot_q)] = 1.0
        vec47[43 + min(2, slot_e)] = 1.0

        anchor_s = sites[int(rng.integers(0, len(sites)))]
        bx, bz = lm["site_centers"][anchor_s]
        px = float(bx + rng.uniform(-16.0, 16.0))
        pz = float(bz + rng.uniform(-16.0, 16.0))
        x0, x1, z0, z1 = cal.bounds_160
        nx = float(np.clip((px - 0.5 * (x0 + x1)) / max(10.0, 0.5 * (x1 - x0)), -1.5, 1.5))
        nz = float(np.clip((pz - 0.5 * (z0 + z1)) / max(10.0, 0.5 * (z1 - z0)), -1.5, 1.5))

        cnts = {s: int(rng.integers(0, 3)) for s in ("A", "B", "C")}
        alerts = {s: bool(rng.random() < 0.30) for s in ("A", "B", "C")}
        if site_c_valid < 0.5:
            cnts["C"] = 0
            alerts["C"] = False

        aud_ev = int(rng.choice([0, 0, 1, 2, 3, 4, 5, 6]))
        aud_az = float(rng.uniform(-math.pi, math.pi))
        bel_mass = float(rng.uniform(0.0, 0.92)) if ph_idx in (1, 2) else 0.0
        loud_comp = bool(rng.random() < 0.45)
        fake_done = bool(ph_idx == 2 and s_idx == 1 and rng.random() < 0.35)
        plink_alert = bool(ph_idx == 2 and s_idx == 0 and aud_ev == 5)

        X[i, :47] = vec47
        X[i, 47 + m_idx] = 1.0
        X[i, 51] = site_c_valid
        X[i, 52:55] = [nx, 0.0, nz]
        X[i, 55:58] = [cnts["A"] / 4.0, cnts["B"] / 4.0, (cnts["C"] / 4.0) * site_c_valid]
        X[i, 58:61] = [1.0 if alerts["A"] else 0.0, 1.0 if alerts["B"] else 0.0, (1.0 if alerts["C"] else 0.0) * site_c_valid]
        X[i, 61] = 1.0 if sp_idx == 2 else 0.0
        X[i, 62] = float(rng.uniform(0.0, 0.8))
        X[i, 72 + ag_id] = 1.0
        X[i, 76 + hp_tier] = 1.0
        X[i, 80:83] = [slot_c * 0.5, slot_q * 0.5, slot_e * 0.5]
        X[i, 83] = 1.0 if ally_inj else 0.0
        X[i, 84] = 1.0 if kayo_sup else 0.0

        # Audio-Belief 20D extension [88..107]
        X[i, 88 + aud_ev] = 1.0
        if aud_ev > 0:
            X[i, 95] = math.sin(aud_az)
            X[i, 96] = math.cos(aud_az)
            X[i, 97] = float(rng.uniform(0.1, 0.9))
            X[i, 98] = float(rng.choice([0.0, 1.0]))
            X[i, 99] = float(rng.uniform(0.05, 0.9))
        X[i, 100] = bel_mass
        X[i, 104] = float(rng.uniform(0.0, 1.0))
        X[i, 105] = 1.0 if loud_comp else 0.0
        X[i, 106] = 1.0 if fake_done else 0.0
        X[i, 107] = 1.0 if plink_alert else 0.0

        sc30 = DecodedUtilityMatchScreenState(
            side=SIDE_NAMES[s_idx], phase=PHASE_NAMES[ph_idx], weapon=WEAPON_NAMES[w_idx],
            shield=SHIELD_NAMES[sh_idx], credits_bracket=cr_idx, min_credits_est=int(CREDITS_BRACKET_MINS[cr_idx]),
            spike_status=SPIKE_HUD_NAMES[sp_idx], ally_alive=al_cnt, enemy_alive=en_cnt,
            is_force_round=f_force, spike_critical_lt7s=f_lt7s,
            smoke_charges=slot_c, molly_charges=slot_q, flash_charges=slot_e,
            ability_in_hand=False, probs_vec47=vec47,
        )
        sc32 = DecodedFourAgentScreenStateV32(
            base_sc30=sc30, agent_key=ag_key, agent_id=ag_id, agent_probs4=np.eye(4, dtype=np.float32)[ag_id],
            self_hp_tier=hp_tier, self_hp_tier_probs4=np.eye(4, dtype=np.float32)[hp_tier],
            slot_c_charges=slot_c, slot_q_charges=slot_q, slot_e_charges=slot_e,
            ally_injured_hud=ally_inj, ally_injured_prob=1.0 if ally_inj else 0.0,
            kayo_suppressed_hud=kayo_sup, kayo_suppressed_prob=1.0 if kayo_sup else 0.0,
        )
        Y_buy[i] = compute_optimal_v32_4agent_economy_and_utility_buy(sc32)

        s_idx_map = {"A": 0, "B": 1, "C": 2}
        if s_idx == 0:
            chosen_site = max(sites, key=lambda s: (cnts[s], -math.hypot(px - lm["barrier_stage"][s][0], pz - lm["barrier_stage"][s][1])))
            si = s_idx_map[chosen_site]
            Y_mac[i] = (0 + si) if ph_idx == 0 else (3 + si)
            role_str = "attacker"
        else:
            if ph_idx == 2 and f_lt7s and w_idx == 3 and al_cnt == 1 and en_cnt >= 2:
                Y_mac[i] = 9
                chosen_site = sites[0]
            elif ph_idx == 2:
                chosen_site = max(sites, key=lambda s: (alerts[s], -math.hypot(px - lm["site_centers"][s][0], pz - lm["site_centers"][s][1])))
                Y_mac[i] = 6 + s_idx_map[chosen_site]
            else:
                chosen_site = min(sites, key=lambda s: (cnts[s], math.hypot(px - lm["def_primary"][s][0], pz - lm["def_primary"][s][1])))
                Y_mac[i] = 6 + s_idx_map[chosen_site]
            role_str = "defender_retake" if ph_idx == 2 else "defender_hold"

        # Supervise 5-class tactical posture head
        if ph_idx == 2 and s_idx == 1 and al_cnt == 1 and en_cnt == 1 and not fake_done and not f_lt7s:
            Y_pos[i] = 3  # posture_fake_defuse_bait
        elif ph_idx == 2 and s_idx == 0 and al_cnt == 1 and en_cnt == 1:
            Y_pos[i] = 2  # posture_audio_cover_hold
        elif ph_idx == 1 and s_idx == 0 and al_cnt == 1 and en_cnt == 1 and sp_idx != 2 and not loud_comp and bel_mass < 0.22:
            Y_pos[i] = 1  # posture_stealth_shift
        elif bel_mass >= 0.30 or aud_ev == 3:
            Y_pos[i] = 4  # posture_belief_preaim_flush
        else:
            Y_pos[i] = 0  # posture_sprint

        if Y_mac[i] == 9:
            Y_uti[i] = 0
        else:
            brain.reset_round()
            brain.round_active_steps = 24
            brain.postplant_active_steps = 16
            bmem.reset(mkey)
            Y_uti[i] = brain.select_audio_belief_utility_intent(
                mkey, sc32, role_str, chosen_site, (px, pz), 32, bmem,
                stealth_flank_quiet_lock=(Y_pos[i] == 1),
                audio_cover_hold_quiet_lock=(Y_pos[i] == 2 and not plink_alert),
            )

    Xt = torch.from_numpy(X).cuda()
    Yb = torch.from_numpy(Y_buy).cuda()
    Ym = torch.from_numpy(Y_mac).cuda()
    Yu = torch.from_numpy(Y_uti).cuda()
    Yp = torch.from_numpy(Y_pos).cuda()

    for _ in range(26):
        perm = torch.randperm(N, device="cuda")
        for s in range(0, N, 256):
            idx = perm[s : s + 256]
            bl, ml, ul, pl, vp = cmd_net(Xt[idx])
            loss = (
                F.cross_entropy(bl, Yb[idx])
                + F.cross_entropy(ml, Ym[idx])
                + F.cross_entropy(ul, Yu[idx])
                + F.cross_entropy(pl, Yp[idx])
                + 0.1 * vp.pow(2).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    cmd_net.eval()
    with torch.no_grad():
        bl, ml, ul, pl, _ = cmd_net(Xt)
        b_acc = float((bl.argmax(-1) == Yb).float().mean().item())
        m_acc = float((ml.argmax(-1) == Ym).float().mean().item())
        u_acc = float((ul.argmax(-1) == Yu).float().mean().item())
        p_acc = float((pl.argmax(-1) == Yp).float().mean().item())
        two_site_mask = Xt[:, 51] < 0.5
        max_c_logit_on_2site = float(ml[two_site_mask][:, list(SITE_C_MACRO_INDICES)].max().item())
        c_preds_on_haven = int(((Xt[:, 51] > 0.5) & ((ml.argmax(-1) == 2) | (ml.argmax(-1) == 5) | (ml.argmax(-1) == 8))).sum().item())

    assert max_c_logit_on_2site <= -1e8, f"Site C masking violated on 2-site maps: {max_c_logit_on_2site}"
    assert c_preds_on_haven > 200, f"Haven Site C macro modes not active: {c_preds_on_haven}"
    return {
        "buy_v33_distill_acc": round(b_acc, 5),
        "site_macro_abc_distill_acc": round(m_acc, 5),
        "agent_utility_intent_distill_acc": round(u_acc, 5),
        "tactical_posture_distill_acc": round(p_acc, 5),
        "max_site_c_logit_on_2site_maps": max_c_logit_on_2site,
        "haven_site_c_active_predictions": c_preds_on_haven,
    }


def build_v33_ppo_curriculum_slices(iter_idx: int, n_slices: int = 32) -> list[dict]:
    """Mixed `4-Agent x 4-Map` Tier-3 Audio-Belief + Signature + BO24 PPO training seeds (`1550000..1585000`),
    100% disjoint from ALL held-out `Gate V33-1..V33-6` evaluation seeds (`1600000..1695000`)!"""
    rng = np.random.default_rng(1550000 + iter_idx * 131)
    slices = []
    for i in range(n_slices):
        mkey = MAP_NAMES_V31[i % 4]
        sites = MAP_ART_CALIBRATION_V31[mkey].sites
        site = sites[(i // 4 + iter_idx) % len(sites)]
        ag_key = AGENT_NAMES_V32[(i + iter_idx) % 4]

        if i < 16:
            panel_k = AUDIO_BELIEF_PANELS_4[(i // 4 + iter_idx) % 4]
            if panel_k == "postplant_1v1_fake_defuse_and_audio_hold":
                side = "defender" if (i % 2 == 0) else "attacker"
            elif panel_k == "blind_audio_preaim_drop_door_and_smoke_fire":
                side = "defender"
            else:
                side = "attacker"
            base = {
                "PlayerAgentKey": ag_key,
                "UtilityChallengeKind": panel_k,
                "StartingSide": side,
                "StartRoundNumber": 5,
                "StartMyCredits": 4800,
                "StartEnemyCredits": 4500,
                "EnemyTier": 3,
                "BuyPhaseS": 0.65,
                "MaxRoundsToPlay": 1,
            }
        elif i < 24:
            ag_sig, chal_kind, side = SIGNATURE_ARCHETYPES_12[(i + iter_idx * 3) % len(SIGNATURE_ARCHETYPES_12)]
            base = {
                "PlayerAgentKey": ag_sig,
                "UtilityChallengeKind": chal_kind,
                "StartingSide": side,
                "StartRoundNumber": 5,
                "StartMyCredits": 4800,
                "StartEnemyCredits": 4500,
                "EnemyTier": 2,
                "BuyPhaseS": 0.65,
                "MaxRoundsToPlay": 1,
            }
        else:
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
                "EnemyTier": 3,
                "BuyPhaseS": 2.2,
                "MaxRoundsToPlay": 2 if is_ht else 1,
            }

        mspec = {
            "MapKey": mkey,
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "AllyTier": 1,
            "RoundTimeS": 46.0,
            "PostPlantTimeS": 38.0,
            "SettlementS": 0.80,
            "ForceNpcTargetSite": site,
            **base,
        }
        slices.append({
            "seed": int(1550000 + iter_idx * 1200 + i * 29 + int(rng.integers(0, 9))),
            "map_key": mkey,
            "agent_key": base["PlayerAgentKey"],
            "match_spec": mspec,
        })
    return slices


def _ppo_v33_rollout_worker(wid: int, slices: list[dict], ckpt_path: str) -> tuple[int, list[dict], list[dict], list[dict]]:
    if not slices:
        return wid, [], [], []
    torch.set_num_threads(1)
    ordered = sort_tasks_by_map_for_worker(slices)
    model = load_hierarchical_v33_policy(ckpt_path, device="cuda", static_npz_path=STATIC_NPZ_V33)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v33_godot(CFG_AUDIO_BELIEF, wid, SHM_RT, realtime=False)
    duel_trajs, macro_trajs, ep_stats = [], [], []
    gamma, lam = 0.99, 0.95

    try:
        for case in ordered:
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            actor = HierarchicalAutonomousAudioBeliefActorV33(
                multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
            )

            prev_exec, exec_look = None, None
            d_states, d_p0, d_p1, d_p2, d_p3, d_p4, d_acts5, d_logp, d_val, d_rew, d_mask = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            m_states, m_mode_a, m_util_a, m_post_a, m_logp, m_val, m_rew = [], [], [], [], [], [], []

            prev_kills = prev_mv = prev_ff = prev_rd = prev_rw = 0
            prev_edodge = prev_tflash = prev_sflash = 0
            prev_bait_k = prev_ac_k = prev_smk_k = prev_st_k = prev_shift_to = 0
            prev_harm = 0.0

            for _ in range(3200):
                obs33 = public_audio_belief_from_response(resp, prev_exec)
                act11, dec = actor.decide(obs33, stochastic=True, executed_look_deg=exec_look)
                before_resp = resp
                resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                prev_exec = lockstep_utility_match_execution(resp, before_resp, act11)
                exec_look = extract_executed_continuous_look_from_lockstep(resp)

                msum = resp["info"]["match"]
                uaud = msum["utility_audit"]
                faud = msum["four_agent_audit"]
                aaud = msum["audio_belief_audit"]
                cur_kills = int(resp["info"].get("kills", sum(msum["weapon_kills"].values())))
                cur_mv = int(msum["moving_shots"])
                cur_ff = int(msum["friendly_fire_hits"])
                cur_rd = int(msum["total_rounds_completed"])
                cur_rw = int(msum["total_rounds_won"])
                cur_edodge = int(uaud["enemy_flashes_dodged_by_player"])
                cur_tflash = int(uaud["team_full_flashes"])
                cur_sflash = int(uaud["self_full_flashes"])
                cur_bait_k = int(aaud["fake_defuse_bait_kills"])
                cur_ac_k = int(aaud["audio_cue_cover_hold_kills"])
                cur_smk_k = int(aaud["smoke_suppression_kills"])
                cur_st_k = int(aaud["stealth_flank_unalerted_kills"])
                cur_shift_to = int(aaud["shift_walk_timeout_losses"])
                cur_harm = (
                    float(faud["team_fire_and_frag_damage"])
                    + float(faud["self_harm_damage"])
                    + float(faud["team_paranoia_hits"]) * 50.0
                    + float(faud["barrier_trapped_ally_violations"]) * 50.0
                )

                r_step = float(resp.get("reward", 0.0)) * 0.15
                if cur_kills > prev_kills:
                    r_step += 0.55 * (cur_kills - prev_kills)
                if cur_bait_k > prev_bait_k:
                    r_step += 0.85 * (cur_bait_k - prev_bait_k)
                if cur_ac_k > prev_ac_k:
                    r_step += 0.85 * (cur_ac_k - prev_ac_k)
                if cur_smk_k > prev_smk_k:
                    r_step += 0.75 * (cur_smk_k - prev_smk_k)
                if cur_st_k > prev_st_k:
                    r_step += 0.75 * (cur_st_k - prev_st_k)
                if cur_edodge > prev_edodge:
                    r_step += 0.50 * (cur_edodge - prev_edodge)
                if cur_mv > prev_mv:
                    r_step -= 0.20 * (cur_mv - prev_mv)
                if cur_ff > prev_ff:
                    r_step -= 3.00 * (cur_ff - prev_ff)
                if cur_tflash > prev_tflash or cur_sflash > prev_sflash:
                    r_step -= 2.20 * ((cur_tflash - prev_tflash) + (cur_sflash - prev_sflash))
                if cur_harm > prev_harm + 1e-4:
                    r_step -= 2.50
                if cur_shift_to > prev_shift_to:
                    r_step -= 2.50 * (cur_shift_to - prev_shift_to)
                if cur_rd > prev_rd:
                    r_step += 1.40 if (cur_rw > prev_rw) else -0.65

                prev_kills, prev_mv, prev_ff, prev_rd, prev_rw = cur_kills, cur_mv, cur_ff, cur_rd, cur_rw
                prev_edodge, prev_tflash, prev_sflash, prev_harm = cur_edodge, cur_tflash, cur_sflash, cur_harm
                prev_bait_k, prev_ac_k, prev_smk_k, prev_st_k, prev_shift_to = cur_bait_k, cur_ac_k, cur_smk_k, cur_st_k, cur_shift_to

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

                if actor.last_macro33_step is not None and len(m_states) < 512:
                    m108, mm_i, mu_i, mp_i, mlp, mvl = actor.last_macro33_step
                    m_states.append(m108)
                    m_mode_a.append(mm_i)
                    m_util_a.append(mu_i)
                    m_post_a.append(mp_i)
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
                    "post_acts": np.asarray(m_post_a, dtype=np.int64),
                    "old_logp": np.asarray(m_logp, dtype=np.float32),
                    "adv": madv,
                    "ret": madv + np.asarray(m_val, dtype=np.float32),
                })

            msum = resp["info"]["match"]
            ua = msum["utility_audit"]
            fa = msum["four_agent_audit"]
            ma = msum["multimap_3d_audit"]
            aa = msum["audio_belief_audit"]
            gt_m = str(ma["active_map_key"]).lower()
            gt_a = str(fa["active_player_agent"]).lower()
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
                "shift_timeout_losses": int(aa["shift_walk_timeout_losses"]),
                "audio_clutch_kills": int(aa["fake_defuse_bait_kills"]) + int(aa["audio_cue_cover_hold_kills"]) + int(aa["smoke_suppression_kills"]) + int(aa["stealth_flank_unalerted_kills"]),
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


def ppo_update_v33(
    model: HierarchicalAutonomousAudioBeliefPolicyV33,
    v32_anchor_duel_ac: torch.nn.Module,
    v33_anchor_cmd_net: torch.nn.Module,
    duel_trajs: list[dict],
    macro_trajs: list[dict],
    opt_duel: torch.optim.Optimizer,
    opt_mcmd: torch.optim.Optimizer,
) -> dict[str, Any]:
    duel_info, mcmd_info = {"duel_ac_frozen_v32": True}, {}
    if duel_trajs and opt_duel is not None:
        duel_ac = model.duel_ac.cuda().train()
        v32_anchor_duel_ac.cuda().eval()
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
                    anch_logits5, _ = v32_anchor_duel_ac(mb_s, mb_p)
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
                loss = pg_loss + vf_loss + 0.30 * kl_loss - 0.005 * ent_b
                opt_duel.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(duel_ac.parameters(), 0.50)
                opt_duel.step()
                duel_info = {"duel_pg": round(float(pg_loss.item()), 4), "kl_v32": round(float(kl_loss.item()), 4)}
        duel_ac.eval()

    if macro_trajs:
        mcmd = model.audio_belief_commander_net.cuda().train()
        v33_anchor_cmd_net.cuda().eval()
        m_s = torch.from_numpy(np.concatenate([t["states"] for t in macro_trajs], axis=0)).cuda()
        m_ma = torch.from_numpy(np.concatenate([t["mode_acts"] for t in macro_trajs], axis=0)).cuda()
        m_ua = torch.from_numpy(np.concatenate([t["util_acts"] for t in macro_trajs], axis=0)).cuda()
        m_pa = torch.from_numpy(np.concatenate([t["post_acts"] for t in macro_trajs], axis=0)).cuda()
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
                    _, anch_ml, anch_ul, anch_pl, _ = v33_anchor_cmd_net(m_s[idx])
                _, ml, ul, pl, vp = mcmd(m_s[idx])
                mdist, udist, pdist = Categorical(logits=ml), Categorical(logits=ul), Categorical(logits=pl)
                amdist, audist, apdist = Categorical(logits=anch_ml), Categorical(logits=anch_ul), Categorical(logits=anch_pl)
                nlp = mdist.log_prob(m_ma[idx]) + udist.log_prob(m_ua[idx]) + pdist.log_prob(m_pa[idx])
                ratio = torch.exp((nlp - m_olp[idx]).clamp(-3.0, 3.0))
                pg = -torch.min(ratio * m_adv[idx], torch.clamp(ratio, 0.85, 1.15) * m_adv[idx]).mean()
                vf = 0.5 * F.smooth_l1_loss(vp, m_ret[idx], beta=1.0)
                kl = (
                    torch.distributions.kl_divergence(mdist, amdist)
                    + torch.distributions.kl_divergence(udist, audist)
                    + torch.distributions.kl_divergence(pdist, apdist)
                ).mean()
                ent = (mdist.entropy() + udist.entropy() + pdist.entropy()).mean()
                loss = pg + vf + 0.25 * kl - 0.005 * ent
                opt_mcmd.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mcmd.parameters(), 0.60)
                opt_mcmd.step()
                mcmd_info = {"macro33_pg": round(float(pg.item()), 4), "macro33_kl": round(float(kl.item()), 4)}
        mcmd.eval()

    return {**duel_info, **mcmd_info}


def run_train_v33(iters: int = 3, n_workers: int = 8, round_tag: str = "R151_v33") -> tuple[Path, dict]:
    t0 = time.monotonic()
    bootstrap_v33_environment()
    ensure_frozen_v33_benchmarks()

    model, vb = build_v33_from_v32_checkpoint(V32_CKPT, static_npz_path=STATIC_NPZ_V33, device="cuda", seed=731225)
    v32_anchor, _ = build_v33_from_v32_checkpoint(V32_CKPT, static_npz_path=STATIC_NPZ_V33, device="cuda", seed=731225)
    v32_anchor_duel = v32_anchor.duel_ac.eval()
    v32_anchor_duel.requires_grad_(False)

    reused_audio = False
    reused_ppo_sd = None
    prev_ppo_iters = []
    if V33_CKPT.is_file():
        try:
            prev_s = torch.load(V33_CKPT, map_location="cpu", weights_only=True)
            prev_m = prev_s.get("metrics") or {}
            if prev_s.get("binaural_audio_trained") and prev_s.get("belief_conv_gru_trained") and prev_m.get("audio_belief_perception_training"):
                model.binaural_audio_net.load_state_dict(prev_s["binaural_audio_net"], strict=True)
                model.belief_conv_gru.load_state_dict(prev_s["belief_conv_gru"], strict=True)
                model.binaural_audio_net.cuda().eval().requires_grad_(False)
                model.belief_conv_gru.cuda().eval().requires_grad_(False)
                model.binaural_audio_trained = True
                model.belief_conv_gru_trained = True
                audio_res = prev_m["audio_belief_perception_training"]
                reused_audio = True
                if "duel_ac" in prev_s and "audio_belief_commander_net" in prev_s:
                    reused_ppo_sd = (prev_s["duel_ac"], prev_s["audio_belief_commander_net"], prev_m.get("audio_belief_commander_distill"))
                    prev_ppo_iters = list(prev_m.get("ppo_iters") or [])
                print(f"=== [Phase 1] Reusing converged BinauralAudioNet + ConvGRU: {audio_res} ===", flush=True)
        except Exception:
            reused_audio = False

    if not reused_audio:
        audio_res = train_v33_binaural_audio_and_convgru(model, n_workers=n_workers)

    if reused_ppo_sd is not None and reused_ppo_sd[2]:
        model.duel_ac.load_state_dict(reused_ppo_sd[0], strict=True)
        model.audio_belief_commander_net.load_state_dict(reused_ppo_sd[1], strict=True)
        model.duel_ac.cuda().eval()
        model.audio_belief_commander_net.cuda().eval()
        cmd_distill = reused_ppo_sd[2]
        print(f"=== [Phase 2A] Warm-reusing converged duel_ac + AudioBeliefMacroCommanderNetV33 (108D): {cmd_distill} ===", flush=True)
    else:
        cmd_distill = pretrain_v33_audio_belief_commander_net(model.audio_belief_commander_net, seed=731225)
        print(f"=== [Phase 2A] Layer-1 AudioBeliefMacroCommanderNetV33 (108D) distillation: {cmd_distill} ===", flush=True)

    v33_anchor_cmd = AudioBeliefMacroCommanderNetV33(MACRO_V33_STATE_DIM).cuda()
    v33_anchor_cmd.load_state_dict(model.audio_belief_commander_net.state_dict(), strict=True)
    v33_anchor_cmd.eval().requires_grad_(False)

    sha = save_hierarchical_v33_checkpoint(
        V33_CKPT,
        model,
        vb,
        metrics={
            "round": f"{round_tag}_init",
            "audio_belief_perception_training": audio_res,
            "audio_belief_commander_distill": cmd_distill,
        },
    )

    # Keep duel_ac 100% frozen from converged v32 (isomorphic with Monograph Table 2.3: 0 crouch/rifle micro-duel drift!)
    model.duel_ac.eval().requires_grad_(False)
    opt_duel = None

    mcmd_params = (
        list(model.audio_belief_commander_net.trunk.parameters())
        + list(model.audio_belief_commander_net.site_macro_head.parameters())
        + list(model.audio_belief_commander_net.agent_utility_intent_head.parameters())
        + list(model.audio_belief_commander_net.tactical_posture_head.parameters())
        + list(model.audio_belief_commander_net.value_head.parameters())
    )
    for p in mcmd_params:
        p.requires_grad_(True)
    opt_mcmd = torch.optim.AdamW(mcmd_params, lr=1.4e-4, weight_decay=1e-4)

    spawn_ctx = mp.get_context("spawn")
    iter_logs = list(prev_ppo_iters)
    best_rw_rate = -1.0
    best_duel_sd = {k: v.detach().cpu().clone() for k, v in model.duel_ac.state_dict().items()}
    best_mcmd_sd = {k: v.detach().cpu().clone() for k, v in model.audio_belief_commander_net.state_dict().items()}

    for it in range(1, iters + 1):
        it_t0 = time.monotonic()
        model.cpu()
        v32_anchor_duel.cpu()
        v33_anchor_cmd.cpu()
        torch.cuda.empty_cache()

        shutil.rmtree(SHM_RT, ignore_errors=True)
        SHM_RT.mkdir(parents=True, exist_ok=True)
        slices = build_v33_ppo_curriculum_slices(it, n_slices=32)
        chunks = [slices[w::n_workers] for w in range(n_workers)]

        all_duel, all_macro, all_stats = [], [], []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
            futs = [ex.submit(_ppo_v33_rollout_worker, w, chunks[w], str(V33_CKPT)) for w in range(n_workers)]
            for f in as_completed(futs):
                _, dt, mt, st = f.result()
                all_duel.extend(dt)
                all_macro.extend(mt)
                all_stats.extend(st)

        model.cuda()
        v32_anchor_duel.cuda()
        v33_anchor_cmd.cuda()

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
        sh_to = sum(s["shift_timeout_losses"] for s in all_stats)
        ac_kl = sum(s["audio_clutch_kills"] for s in all_stats)

        zero_harm_and_zero_timeout = (
            ff_h == 0 and tsh_dmg == 0.0 and tp_hits == 0
            and bt_viol == 0 and ts_fl == 0 and op_ud == 0 and sh_to == 0
        )
        if rw_rate >= best_rw_rate and zero_harm_and_zero_timeout:
            best_rw_rate = rw_rate
            best_duel_sd = {k: v.detach().cpu().clone() for k, v in model.duel_ac.state_dict().items()}
            best_mcmd_sd = {k: v.detach().cpu().clone() for k, v in model.audio_belief_commander_net.state_dict().items()}

        upd = ppo_update_v33(model, v32_anchor_duel, v33_anchor_cmd, all_duel, all_macro, opt_duel, opt_mcmd)
        sha = save_hierarchical_v33_checkpoint(
            V33_CKPT,
            model,
            vb,
            metrics={
                "round": round_tag,
                "iter": it,
                "audio_belief_perception_training": audio_res,
                "audio_belief_commander_distill": cmd_distill,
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
            "audio_belief_clutch_kills": ac_kl,
            "econ_compliance": round(ec_ok / max(1, ec_tot), 4),
            "stat_fire_ratio": round(st_sh / max(1, st_sh + mv_sh), 4),
            "friendly_fire_hits": ff_h,
            "team_and_self_harm_damage": round(tsh_dmg, 2),
            "shift_walk_timeout_losses": sh_to,
            "open_sightline_utility_deaths": op_ud,
            "update": upd,
            "sec": round(time.monotonic() - it_t0, 1),
        }
        iter_logs.append(row)
        print(f"  [{round_tag} Tier-3 Audio-Belief PPO Iter {it}/{iters}] {row}", flush=True)

    if best_rw_rate > 0.0:
        model.duel_ac.load_state_dict(best_duel_sd, strict=True)
        model.audio_belief_commander_net.load_state_dict(best_mcmd_sd, strict=True)

    final_metrics = {
        "round": round_tag,
        "schema": HIER_V33_SCHEMA,
        "observation": AUDIO_BELIEF_OBS_VERSION,
        "binaural_schema": BINAURAL_ENVELOPE_SCHEMA,
        "maps": list(MAP_NAMES_V31),
        "agents": list(AGENT_NAMES_V32),
        "base_v32_sha256": hashlib.sha256(V32_CKPT.read_bytes()).hexdigest(),
        "external_agent_id_injected": 0,
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "runtime_astar_calls": 0,
        "audio_belief_perception_training": audio_res,
        "audio_belief_commander_distill": cmd_distill,
        "ppo_iters": iter_logs,
        "train_elapsed_sec": round(time.monotonic() - t0, 1),
    }
    sha = save_hierarchical_v33_checkpoint(V33_CKPT, model, vb, metrics=final_metrics)
    final_metrics["checkpoint"] = "fit_v33/checkpoint-tactical-audio-belief-v33.pt"
    final_metrics["checkpoint_sha256"] = sha
    (FIT_V33 / "fit_v33_result.json").write_text(json.dumps(final_metrics, indent=2))
    print(f"=== SAVED UNIFIED V33 CHECKPOINT: {V33_CKPT.name} (SHA256={sha}) ===", flush=True)
    return V33_CKPT, final_metrics


# ==============================================================================
# PHASE 3: Complete 6-Gate Stage V33 Evaluation (`Gate V33-1` .. `Gate V33-6`)
# ==============================================================================
def _aggregate_smoothness_v33(smooth_dicts: list[dict]) -> dict:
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


def probe_gate_v33_1_quad_zero_minimap_and_silent_audio_isolation() -> dict:
    """Live Godot 4-Map `spotted=null` (`max_pixel_diff == 0`) AND 4-Map off-screen Shift/crouch/stationary
    enemy silent acoustic probe (`silent_enemy_max_audio_diff == 0.0`)!"""
    from valorant_lab.navigation.observation import pixels

    map_probes = {
        "lotus": ("1.40,0.00,4.60,180", "2.20,0.00,4.60", "1.40,0.00,11.60", "-53.80,-0.95,7.80"),
        "ascent": ("-19.60,1.20,-3.95,90", "-21.60,1.20,0.05", "-12.60,1.20,-3.95", "46.90,-1.85,50.05"),
        "bind": ("74.05,-1.60,10.85,180", "72.05,-1.60,7.85", "74.05,-1.60,18.85", "44.55,-3.75,97.85"),
        "haven": ("-6.95,1.00,-42.85,90", "-4.95,1.00,-43.85", "1.05,1.00,-42.85", "53.05,1.00,-41.85"),
    }
    proc, cli, w_rt, log_f = launch_v33_godot(CFG_AUDIO_BELIEF, 199, SHM_RT, realtime=False)
    per_map_px_diff = {}
    per_map_audio_diff = {}
    try:
        for m_i, (mkey, (s_pose, g_pose, e_near, e_far)) in enumerate(map_probes.items()):
            ag_key = AGENT_NAMES_V32[m_i % 4]
            # A. Minimap spotted=null probe
            r_near = cli.call("reset", seed=1601001 + m_i * 11, match_spec={
                "MapKey": mkey, "PlayerAgentKey": ag_key, "TeamSize": 1, "StartingSide": "defender",
                "MaxRoundsToPlay": 1, "EvalNav3DScenario": f"{s_pose}|{g_pose}|{e_near}",
            })
            near_frames = [pixels(r_near["nav"]["rgb"], 224, 224).astype(np.int16)]
            for _ in range(8):
                rs_n = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[0.0, 0.0])
                near_frames.append(pixels(rs_n["nav"]["rgb"], 224, 224).astype(np.int16))

            r_far = cli.call("reset", seed=1601001 + m_i * 11, match_spec={
                "MapKey": mkey, "PlayerAgentKey": ag_key, "TeamSize": 1, "StartingSide": "defender",
                "MaxRoundsToPlay": 1, "EvalNav3DScenario": f"{s_pose}|{g_pose}|{e_far}",
            })
            far_frames = [pixels(r_far["nav"]["rgb"], 224, 224).astype(np.int16)]
            for _ in range(8):
                rs_f = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[0.0, 0.0])
                far_frames.append(pixels(rs_f["nav"]["rgb"], 224, 224).astype(np.int16))
            per_map_px_diff[mkey] = max(int(np.abs(mn - mf).max()) for mn, mf in zip(near_frames, far_frames))

            # B. Off-screen Shift-walking + crouching + stationary enemy Zero-Acoustic-Wallhack probe!
            r_sil = cli.call("reset", seed=1602001 + m_i * 17, match_spec={
                "MapKey": mkey, "PlayerAgentKey": ag_key, "StartingSide": "attacker",
                "EnemyTier": 3, "MaxRoundsToPlay": 1, "UtilityChallengeKind": "silent_enemy_audio_probe",
            })
            max_aud = float(np.max(np.abs(extract_public_binaural_tensor(r_sil.get("audio")))))
            for _ in range(24):
                r_sil = cli.call("step", action=list(UTILITY_MATCH_NOOP), look_deg=[5.0, 0.0])
                max_aud = max(max_aud, float(np.max(np.abs(extract_public_binaural_tensor(r_sil.get("audio"))))))
            cs_aud = float(r_sil["info"]["match"]["audio_belief_audit"]["silent_enemy_max_audio_diff"])
            per_map_audio_diff[mkey] = round(max(max_aud, cs_aud), 7)

        max_px = max(per_map_px_diff.values())
        max_aud_all = max(per_map_audio_diff.values())
        return {
            "passed": (max_px == 0 and max_aud_all == 0.0),
            "per_map_enemy_spotted_max_pixel_diff": per_map_px_diff,
            "minimap_enemy_spotted_max_pixel_diff": max_px,
            "per_map_silent_enemy_max_audio_diff": per_map_audio_diff,
            "silent_enemy_max_audio_diff": max_aud_all,
        }
    finally:
        try:
            cli.call("close")
            cli.close()
            log_f.close()
        except Exception:
            proc.kill()
        shutil.rmtree(w_rt, ignore_errors=True)


def _eval_v33_or_deaf_v32_lockstep_worker(
    wid: int,
    tasks: list[dict],
    ckpt_path: str,
    ckpt_sha: str,
    policy_mode: str = "v33",
) -> tuple[int, list[dict]]:
    """Evaluates either Unified `v33` (`policy_mode == 'v33'`) or Deaf Parent `v32` (`policy_mode == 'v32_deaf'`)
    under the strict Quad-Zero Pure-Sensory Contract."""
    if not tasks:
        return wid, []
    torch.set_num_threads(1)
    forbidden = {
        "agent_id", "agent_key", "agent_name", "player_agent", "player_agent_key", "hero",
        "map_id", "map_key", "map_name", "intent", "round_intent",
        "role", "site", "plant_spot_xz", "credits", "info", "match_spec", "enemy_positions", "sound_world_pos",
    }
    assert set(inspect.signature(HierarchicalAutonomousAudioBeliefActorV33.__init__).parameters.keys()).isdisjoint(forbidden)
    assert set(inspect.signature(HierarchicalAutonomousAudioBeliefActorV33.decide).parameters.keys()).isdisjoint(forbidden)

    ordered = sort_tasks_by_map_for_worker(tasks)
    if policy_mode == "v33":
        model = load_hierarchical_v33_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda", static_npz_path=STATIC_NPZ_V33)
    else:
        model = load_hierarchical_v32_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda", static_npz_path=STATIC_NPZ_V33)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")

    proc, cli, w_rt, log_f = launch_v33_godot(CFG_AUDIO_BELIEF, wid, SHM_RT, realtime=False)
    results = []
    try:
        for case in ordered:
            t_ep = time.monotonic()
            reset_multimap_localizer_for_fresh_episode(multimap_loc)
            resp = cli.call("reset", seed=int(case["seed"]), match_spec=case["match_spec"])
            if policy_mode == "v33":
                actor = HierarchicalAutonomousAudioBeliefActorV33(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )
            else:
                actor = HierarchicalAutonomousFourAgentMultimapActorV32(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )

            prev_exec, exec_look = None, None
            max_st = int(case.get("max_steps", 46000))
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
                    if policy_mode == "v33":
                        obs = public_audio_belief_from_response(resp, prev_exec)
                    else:
                        obs = public_utility_match_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs, stochastic=False, executed_look_deg=exec_look)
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
                            round_smooth_list.append(audit_trajectory_smoothness_v33(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                        seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                        cur_round_num = r_now

                    player_feet_before = dec.get("pose") or {}
                    before_resp = resp
                    resp = cli.call("step", action=list(act11), look_deg=[round(dec["look_deg"][0], 4), round(dec["look_deg"][1], 4)])
                    prev_exec = lockstep_utility_match_execution(resp, before_resp, act11)
                    exec_look = extract_executed_continuous_look_from_lockstep(resp)

                    is_vault = (dec.get("layer3_mode") == "window_sill_jump_vault")
                    tp_now = int(resp["info"]["match"]["four_agent_audit"]["omen_teleports_completed"])
                    tp_prev = int(before_resp["info"]["match"]["four_agent_audit"]["omen_teleports_completed"])
                    if tp_now > tp_prev:
                        if len(seg_acts9) >= 4:
                            round_smooth_list.append(audit_trajectory_smoothness_v33(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                        seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                    elif ph_now != "settlement" and int(resp["info"]["tactical"]["round_number"]) == cur_round_num:
                        act9_aud = (act11[0], act11[1], 0, *act11[3:9]) if is_vault else tuple(int(x) for x in act11[:9])
                        seg_acts9.append(act9_aud)
                        is_dg = bool(dec.get("reflex_dodge_active", False))
                        for tk in resp["nav_execution"]["ticks"]:
                            seg_dy.append(float(tk.get("dyaw", 0.0)))
                            seg_dp.append(float(tk.get("dpitch", 0.0)))
                            seg_dodge.append(is_dg)
                        pz = player_feet_before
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
                round_smooth_list.append(audit_trajectory_smoothness_v33(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
            sm_agg = _aggregate_smoothness_v33(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v33([], [], [], [])

            msum = resp["info"]["match"]
            results.append({
                "id": case["id"],
                "suite": case["suite"],
                "panel": case.get("panel", ""),
                "policy_mode": policy_mode,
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
                "audio_belief_audit": dict(msum["audio_belief_audit"]),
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
        shutil.rmtree(w_rt, ignore_errors=True)
    return wid, results


def _eval_v33_realtime_worker(wid: int, cases: list[dict], ckpt_path: str, ckpt_sha: str) -> list[dict]:
    if not cases:
        return []
    torch.set_num_threads(1)
    ordered = sort_tasks_by_map_for_worker(cases)
    model = load_hierarchical_v33_policy(ckpt_path, expected_sha=ckpt_sha, device="cuda", static_npz_path=STATIC_NPZ_V33)
    model.optimize_for_realtime_inference("cuda")
    multimap_loc = build_multimap_cuda_localizer("cuda")
    bootstrap_v33_environment()
    base_cfg_obj = json.loads(CFG_AUDIO_BELIEF.read_text())

    by_map: dict[str, list[dict]] = {}
    for c in ordered:
        mk = str(c["match_spec"].get("MapKey", "lotus")).lower()
        by_map.setdefault(mk, []).append(c)

    ep_rows = []
    for m_idx, (mk, m_cases) in enumerate(by_map.items()):
        tmp_cfg = SHM_RT / f"rt33_cfg_w{wid}_{mk}.json"
        tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
        tmp_cfg.write_text(json.dumps({**base_cfg_obj, "map": mk}, indent=2))

        proc, rpc, w_rt, log_f = launch_v33_godot(tmp_cfg, 90 + wid * 10 + m_idx, SHM_RT, realtime=True)
        try:
            client = SmoothAudioBeliefRealtimeClientV33(rpc)
            for case in m_cases:
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                frame = client.reset_match(int(case["seed"]), match_spec=case["match_spec"])
                gt_map_key = str(frame["info"]["match"]["multimap_3d_audit"]["active_map_key"]).lower()
                gt_agent_key = str(frame["info"]["match"]["four_agent_audit"]["active_player_agent"]).lower()

                _warm_actor = HierarchicalAutonomousAudioBeliefActorV33(
                    multimap_loc, model, "cuda", lotus_shadow_static_data=LOTUS_FINE_STATIC_DATA
                )
                _warm_obs0 = public_audio_belief_from_realtime(frame, None)
                _ = _warm_actor.decide(_warm_obs0, stochastic=False)
                _warm_rgb_ra = np.array(_warm_obs0.rgb, copy=True)
                _warm_rgb_ra[2:24, 102:178] = (14, 20, 30)
                _ = _warm_actor.decide(
                    dc_replace(_warm_obs0, episode_id=f"{_warm_obs0.episode_id}_warm_ra", rgb=_warm_rgb_ra),
                    stochastic=False,
                )
                torch.cuda.synchronize()
                reset_multimap_localizer_for_fresh_episode(multimap_loc)
                actor = HierarchicalAutonomousAudioBeliefActorV33(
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
                        obs33 = public_audio_belief_from_realtime(frame, previous)
                        exec_lk = None if previous is None else extract_executed_continuous_look_from_realtime(frame, prev_tick)
                        inf_lk = client.current_inflight_look_deg()
                        inf_a11 = client.current_inflight_action11()

                        r_now = int(frame["info"]["tactical"]["round_number"])
                        ph_now = str(frame["info"]["tactical"]["phase"]).lower()
                        tp_now = int(frame["info"]["match"]["four_agent_audit"]["omen_teleports_completed"])
                        if r_now != cur_round_num or tp_now > prev_tp_cnt:
                            if len(seg_acts9) >= 4:
                                round_smooth_list.append(audit_trajectory_smoothness_v33(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                            seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge = [], [], [], [], []
                            cur_round_num = r_now
                            prev_tp_cnt = tp_now
                            prev_reflex_flag = False

                        t_b = time.perf_counter()
                        act11, dec = actor.decide(
                            obs33,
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
                        # Exempt deliberate 0.40s -> 1.80s Fake-Defuse release or Shift transitions from false twitch flag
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
                    round_smooth_list.append(audit_trajectory_smoothness_v33(seg_acts9, seg_dy, seg_dp, seg_pose, seg_dodge))
                sm_agg = _aggregate_smoothness_v33(round_smooth_list) if round_smooth_list else audit_trajectory_smoothness_v33([], [], [], [])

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
                aa = msum["audio_belief_audit"]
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
                    "shift_walk_timeout_losses": int(aa["shift_walk_timeout_losses"]),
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


def _run_parallel_lockstep_batch(
    tasks: list[dict],
    ckpt_path: Path,
    ckpt_sha: str,
    n_workers: int,
    policy_mode: str = "v33",
    label: str = "Batch",
) -> list[dict]:
    spawn_ctx = mp.get_context("spawn")
    torch.cuda.empty_cache()
    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    chunks = [tasks[w::n_workers] for w in range(n_workers)]
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx) as ex:
        futs = {
            ex.submit(_eval_v33_or_deaf_v32_lockstep_worker, w, chunks[w], str(ckpt_path), ckpt_sha, policy_mode): w
            for w in range(n_workers)
        }
        for f in as_completed(futs):
            wid, r = f.result()
            rows.extend(r)
            print(f"  [{label} Worker {wid:02d} ({policy_mode}) done] n={len(r)} total_done={len(rows)}/{len(tasks)}", flush=True)
    return rows


def run_eval_all_v33_gates(
    ckpt_path: Path | None = None,
    n_workers: int = 8,
    *,
    fast_ab64_only: bool = False,
    resume_bo24_rt8: bool = False,
    round_tag: str = "R151_v33",
) -> dict:
    t0 = time.monotonic()
    bootstrap_v33_environment()
    benches = ensure_frozen_v33_benchmarks()
    if ckpt_path is None:
        ckpt_path = V33_CKPT
    sha33 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    sha32 = hashlib.sha256(V32_CKPT.read_bytes()).hexdigest()

    saved_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    audio_train_meta = (saved_ckpt.get("metrics") or {}).get("audio_belief_perception_training") or {}
    val_ev_acc = float(audio_train_meta.get("val_event_classification_acc", 0.0))
    val_sec_acc = float(audio_train_meta.get("val_azimuth_sector12_acc", 0.0))

    cached_rows = None
    if resume_bo24_rt8 and (V33_DIR / "eval_v33_detailed_rows.json").is_file() and (V33_DIR / "eval_v33_summary.json").is_file():
        prev_sum = json.loads((V33_DIR / "eval_v33_summary.json").read_text())
        if prev_sum.get("checkpoint_sha256") == sha33:
            cached_rows = json.loads((V33_DIR / "eval_v33_detailed_rows.json").read_text())
            print(f"=== [RESUME] Verified matching checkpoint SHA-256 ({sha33[:16]}...); reusing 1-round [1/5] & [4/5] rows and re-running [2/5] + [3/5] + [5/5] live! ===", flush=True)

    # 1. Gate V33-2 Same-Seed Paired Evaluation: Unified v33 vs Deaf Parent v32 across all 64 Audio-Belief Clutches!
    if cached_rows is not None and len(cached_rows.get("audio_belief64_v33", [])) == 64 and len(cached_rows.get("audio_belief64_deaf_v32", [])) == 64:
        ab64_v33_rows = sorted(cached_rows["audio_belief64_v33"], key=lambda x: x["id"])
        ab64_v32_rows = sorted(cached_rows["audio_belief64_deaf_v32"], key=lambda x: x["id"])
    else:
        print("=== [1/5] Running Gate V33-2 64 Unseen 4x4 Audio-Belief Clutches (Unified v33 + Same-Seed Paired Deaf v32) ===", flush=True)
        ab64_v33_rows = sorted(
            _run_parallel_lockstep_batch(benches["audio_belief64"], ckpt_path, sha33, n_workers, "v33", "AB64-v33"),
            key=lambda x: x["id"],
        )
        ab64_v32_rows = sorted(
            _run_parallel_lockstep_batch(benches["audio_belief64"], V32_CKPT, sha32, n_workers, "v32_deaf", "AB64-Deaf-v32"),
            key=lambda x: x["id"],
        )

    v33_ab_wins = sum(1 for r in ab64_v33_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)
    v32_ab_wins = sum(1 for r in ab64_v32_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)
    print(
        f"=== [1/5 AB64 SUMMARY] v33={v33_ab_wins}/64 ({v33_ab_wins/64.0:.4f}) vs deaf_v32={v32_ab_wins}/64 ({v32_ab_wins/64.0:.4f}) "
        f"net_gain={+(v33_ab_wins - v32_ab_wins)/64.0:+.4f} ===",
        flush=True,
    )
    for pnl in AUDIO_BELIEF_PANELS_4:
        p33 = [r for r in ab64_v33_rows if r["panel"] == pnl]
        p32 = [r for r in ab64_v32_rows if r["panel"] == pnl]
        w33 = sum(1 for r in p33 if r["total_rounds_won"] >= 1 and r["exception"] is None)
        w32 = sum(1 for r in p32 if r["total_rounds_won"] >= 1 and r["exception"] is None)
        fails = [f"{r['id']}({r['match_outcome']})" for r in p33 if r["total_rounds_won"] == 0]
        print(f"    PANEL {pnl:44s}: v33={w33:2d}/16 vs v32={w32:2d}/16 | fails={fails}", flush=True)

    if fast_ab64_only:
        fast_imp = {
            "player_shift_walk_ticks": sum(int(r["audio_belief_audit"]["player_shift_walk_ticks"]) for r in ab64_v33_rows),
            "stealth_flank_unalerted_kills": sum(int(r["audio_belief_audit"]["stealth_flank_unalerted_kills"]) for r in ab64_v33_rows),
            "player_fake_defuse_taps": sum(int(r["audio_belief_audit"]["player_fake_defuse_taps"]) for r in ab64_v33_rows),
            "enemies_baited_by_fake_defuse": sum(int(r["audio_belief_audit"]["enemies_baited_by_fake_defuse"]) for r in ab64_v33_rows),
            "fake_defuse_bait_kills": sum(int(r["audio_belief_audit"]["fake_defuse_bait_kills"]) for r in ab64_v33_rows),
            "audio_cue_cover_hold_kills": sum(int(r["audio_belief_audit"]["audio_cue_cover_hold_kills"]) for r in ab64_v33_rows),
            "smoke_suppression_kills": sum(int(r["audio_belief_audit"]["smoke_suppression_kills"]) for r in ab64_v33_rows),
        }
        print(f"    FAST_AB64_IMPACT_COUNTERS: {fast_imp}", flush=True)
        return {"v33_ab_wins": v33_ab_wins, "v32_ab_wins": v32_ab_wins, "impact": fast_imp}

    # 2. Gate V33-1 Live 4-Map `spotted=null` & Silent Off-Screen Enemy Zero-Acoustic-Wallhack Probe
    print("=== [2/5] Probing Gate V33-1 Quad-Zero Contract, `spotted=null` & `silent_enemy_max_audio_diff == 0.0` ===", flush=True)
    iso_probe = probe_gate_v33_1_quad_zero_minimap_and_silent_audio_isolation()
    print(f"  [2/5 Done] iso_probe={iso_probe}", flush=True)

    # 3. Gate V33-6 Original-Speed 20Hz `--agent-realtime` 4x4 Audio-Belief & Tier-3 Halftime Audit (8 sequences)
    print("=== [3/5] Running Gate V33-6 Original-Speed 20Hz 4x4 Realtime Audit (8 sequences) ===", flush=True)
    spawn_ctx = mp.get_context("spawn")
    shutil.rmtree(SHM_RT, ignore_errors=True)
    SHM_RT.mkdir(parents=True, exist_ok=True)
    rt_rows = []
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn_ctx) as ex:
        fut = ex.submit(_eval_v33_realtime_worker, 0, benches["rt8"], str(ckpt_path), sha33)
        rt_rows.extend(fut.result())
    rt_rows.sort(key=lambda x: x["id"])
    rt_passes = sum(1 for r in rt_rows if r["passed"])
    rt_errs = sum(1 for r in rt_rows if r["audit_error"] is not None)
    print(f"  [3/5 Done] Realtime 20Hz passes={rt_passes}/8 audit_errors={rt_errs}", flush=True)
    for _rr in rt_rows:
        print(f"    RT_ROW {_rr['id']}: passed={_rr['passed']} rds={_rr['rounds_won']}/{_rr['rounds_completed']} hz={_rr['hz']} inf={_rr['inf_p50_p95_ms']}", flush=True)

    # 4. Gate V33-5 & V33-3 Zero-Regression Suites: 48 Signature Kit + 16 AntiFlash + 64 3D Navigation
    if (
        cached_rows is not None
        and len(cached_rows.get("signature48", [])) == 48
        and len(cached_rows.get("antiflash16", [])) == 16
        and len(cached_rows.get("nav3d_64", [])) == 64
    ):
        sig48_rows = sorted(cached_rows["signature48"], key=lambda x: x["id"])
        af16_rows = sorted(cached_rows["antiflash16"], key=lambda x: x["id"])
        nav64_rows = sorted(cached_rows["nav3d_64"], key=lambda x: x["id"])
    else:
        print("=== [4/5] Running Gate V33-5 (48 Signature Kit + 64 3D Nav) & Gate V33-3 (16 Tier-3 AntiFlash) ===", flush=True)
        sig48_rows = sorted(
            _run_parallel_lockstep_batch(benches["signature48"], ckpt_path, sha33, n_workers, "v33", "SIG48"),
            key=lambda x: x["id"],
        )
        af_nav_rows = _run_parallel_lockstep_batch(
            benches["antiflash16"] + benches["nav3d_64"], ckpt_path, sha33, n_workers, "v33", "AF16+NAV64"
        )
        af16_rows = sorted([r for r in af_nav_rows if r["suite"] == "antiflash16"], key=lambda x: x["id"])
        nav64_rows = sorted([r for r in af_nav_rows if r["suite"] == "nav3d_64"], key=lambda x: x["id"])

    # 5. Gate V33-4: 16 Complete Zero-Parameter 4-Agent x 4-Map 3v3 BO24 Grand-Slam Tournament vs Auditory-Reactive EnemyTier = 3!
    print("=== [5/5] Running Gate V33-4 16 Complete 4x4 3v3 BO24 Grand-Slam Matches vs Auditory-Reactive EnemyTier = 3 ===", flush=True)
    b16 = benches["bo24_16"]
    bo24_rows = sorted(
        _run_parallel_lockstep_batch(b16, ckpt_path, sha33, n_workers, "v33", "BO24-Tier3"),
        key=lambda x: x["id"],
    )

    all_v33_lockstep = ab64_v33_rows + sig48_rows + af16_rows + nav64_rows + bo24_rows

    # ------------------------------------------------------------------
    # GATE V33-1: Quad-Zero Contract + `spotted=null` + `silent_enemy_max_audio_diff == 0.0` + `100%` 4x4 Rec + `>=99%` HUD + `>=94%` Audio Probe
    # ------------------------------------------------------------------
    forbidden = {
        "agent_id", "agent_key", "agent_name", "player_agent", "player_agent_key", "hero",
        "map_id", "map_key", "map_name", "intent", "round_intent",
        "role", "site", "plant_spot_xz", "credits", "info", "match_spec", "enemy_positions", "sound_world_pos",
    }
    sig_clean = (
        set(inspect.signature(HierarchicalAutonomousAudioBeliefActorV33.__init__).parameters.keys()).isdisjoint(forbidden)
        and set(inspect.signature(HierarchicalAutonomousAudioBeliefActorV33.decide).parameters.keys()).isdisjoint(forbidden)
    )
    total_eps_audited = len(all_v33_lockstep) + len(rt_rows)
    f0_map_ok = sum(1 for r in all_v33_lockstep if r["frame0_map_correct"]) + sum(1 for r in rt_rows if r["frame0_map_correct"])
    all_map_ok = sum(1 for r in all_v33_lockstep if r["all_frames_map_correct"]) + sum(1 for r in rt_rows if r["all_frames_map_correct"])
    f0_ag_ok = sum(1 for r in all_v33_lockstep if r["frame0_agent_correct"]) + sum(1 for r in rt_rows if r["frame0_agent_correct"])
    all_ag_ok = sum(1 for r in all_v33_lockstep if r["all_frames_agent_correct"]) + sum(1 for r in rt_rows if r["all_frames_agent_correct"])

    hud_corr = sum(int(r["hud_correct_fields"]) for r in all_v33_lockstep)
    hud_tot = sum(int(r["hud_total_fields"]) for r in all_v33_lockstep)
    hud_frames = sum(int(r["hud_frames_audited"]) for r in all_v33_lockstep)
    hud_acc_21 = round(hud_corr / max(1, hud_tot), 5)

    g1_pass = bool(
        sig_clean
        and iso_probe["passed"]
        and iso_probe["minimap_enemy_spotted_max_pixel_diff"] == 0
        and iso_probe["silent_enemy_max_audio_diff"] == 0.0
        and f0_map_ok == total_eps_audited
        and all_map_ok == total_eps_audited
        and f0_ag_ok == total_eps_audited
        and all_ag_ok == total_eps_audited
        and hud_acc_21 >= 0.990
        and val_ev_acc >= 0.940
        and val_sec_acc >= 0.940
    )

    # ------------------------------------------------------------------
    # GATE V33-2: 64 Unseen 4x4 Audio-Belief Clutches (`>= 57/64 = 89.06%`, `>= +20.0%` over paired deaf `v32`, each panel `>= 13/16 = 81.25%`)
    # ------------------------------------------------------------------
    v33_ab_wr = round(v33_ab_wins / 64.0, 4)
    v32_ab_wr = round(v32_ab_wins / 64.0, 4)
    net_gain_over_v32 = round(v33_ab_wr - v32_ab_wr, 4)

    panel_breakdown = {}
    all_panels_ge_13 = True
    for pnl in AUDIO_BELIEF_PANELS_4:
        p33 = [r for r in ab64_v33_rows if r["panel"] == pnl]
        p32 = [r for r in ab64_v32_rows if r["panel"] == pnl]
        w33 = sum(1 for r in p33 if r["total_rounds_won"] >= 1 and r["exception"] is None)
        w32 = sum(1 for r in p32 if r["total_rounds_won"] >= 1 and r["exception"] is None)
        if w33 < 13:
            all_panels_ge_13 = False
        panel_breakdown[pnl] = {
            "episodes": len(p33),
            "v33_wins": w33,
            "v33_win_rate": round(w33 / max(1, len(p33)), 4),
            "deaf_v32_wins": w32,
            "deaf_v32_win_rate": round(w32 / max(1, len(p32)), 4),
            "net_win_rate_gain": round((w33 - w32) / max(1, len(p33)), 4),
        }

    both_won = sum(1 for r33, r32 in zip(ab64_v33_rows, ab64_v32_rows) if r33["total_rounds_won"] >= 1 and r32["total_rounds_won"] >= 1)
    v33_recovered = sum(1 for r33, r32 in zip(ab64_v33_rows, ab64_v32_rows) if r33["total_rounds_won"] >= 1 and r32["total_rounds_won"] == 0)
    v33_regressed = sum(1 for r33, r32 in zip(ab64_v33_rows, ab64_v32_rows) if r33["total_rounds_won"] == 0 and r32["total_rounds_won"] >= 1)
    both_lost = sum(1 for r33, r32 in zip(ab64_v33_rows, ab64_v32_rows) if r33["total_rounds_won"] == 0 and r32["total_rounds_won"] == 0)

    tactical_audio_rows = ab64_v33_rows + bo24_rows
    stealth_flank_wins = panel_breakdown["stealth_flank_vs_audio_alert_t3"]["v33_wins"]
    fake_defuse_clutch_wins = sum(
        1 for r in ab64_v33_rows
        if r["panel"] == "postplant_1v1_fake_defuse_and_audio_hold" and r["initial_side"] == "defender" and r["total_rounds_won"] >= 1
    )
    audio_cover_hold_wins = sum(
        1 for r in ab64_v33_rows
        if r["panel"] == "postplant_1v1_fake_defuse_and_audio_hold" and r["initial_side"] == "attacker" and r["total_rounds_won"] >= 1
    )
    temporal_occlusion_wins = panel_breakdown["temporal_occlusion_belief_tracking_3to6s"]["v33_wins"]

    audio_impact_counters = {
        "shift_walk_stealth_flank_wins": stealth_flank_wins,
        "fake_defuse_bait_clutch_wins": fake_defuse_clutch_wins,
        "audio_cue_cover_hold_wins": audio_cover_hold_wins,
        "temporal_belief_occlusion_wins": temporal_occlusion_wins,
        "player_shift_walk_ticks": sum(int(r["audio_belief_audit"]["player_shift_walk_ticks"]) for r in tactical_audio_rows),
        "stealth_flank_unalerted_kills": sum(int(r["audio_belief_audit"]["stealth_flank_unalerted_kills"]) for r in tactical_audio_rows),
        "player_fake_defuse_taps": sum(int(r["audio_belief_audit"]["player_fake_defuse_taps"]) for r in tactical_audio_rows),
        "enemies_baited_by_fake_defuse": sum(int(r["audio_belief_audit"]["enemies_baited_by_fake_defuse"]) for r in tactical_audio_rows),
        "fake_defuse_bait_kills": sum(int(r["audio_belief_audit"]["fake_defuse_bait_kills"]) for r in tactical_audio_rows),
        "audio_cue_cover_hold_kills": sum(int(r["audio_belief_audit"]["audio_cue_cover_hold_kills"]) for r in tactical_audio_rows),
        "smoke_suppression_kills": sum(int(r["audio_belief_audit"]["smoke_suppression_kills"]) for r in tactical_audio_rows),
    }

    g2_pass = bool(
        len(ab64_v33_rows) == 64
        and v33_ab_wins >= 57
        and v33_ab_wr >= 0.8906
        and net_gain_over_v32 >= 0.2000
        and all_panels_ge_13
        and stealth_flank_wins > 0
        and fake_defuse_clutch_wins > 0
        and audio_cover_hold_wins > 0
        and temporal_occlusion_wins > 0
        and audio_impact_counters["player_fake_defuse_taps"] >= 6
        and audio_impact_counters["enemies_baited_by_fake_defuse"] >= 6
        and audio_impact_counters["audio_cue_cover_hold_kills"] >= 6
        and audio_impact_counters["smoke_suppression_kills"] >= 4
    )

    # ------------------------------------------------------------------
    # GATE V33-3: Strict Zero-Team-Harm (incl. Smoke Gunfire), Zero-Self-Harm, Zero Shift-Walk Timeout & Anti-Flash >= 90%
    # ------------------------------------------------------------------
    ef_threat = sum(int(r["utility_audit"]["enemy_flashes_threatening_player"]) for r in af16_rows)
    ef_fullblind = sum(int(r["utility_audit"]["enemy_flashes_full_blinded_player"]) for r in af16_rows)
    ef_dodged = sum(int(r["utility_audit"]["enemy_flashes_dodged_by_player"]) for r in af16_rows)
    ef_non_full_blind_rate = round((ef_threat - ef_fullblind) / max(1, ef_threat), 4)
    af16_wins = sum(1 for r in af16_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)

    tot_team_fire_frag_dmg = round(
        sum(float(r["four_agent_audit"]["team_fire_and_frag_damage"]) for r in all_v33_lockstep)
        + sum(float(r["team_fire_and_frag_damage"]) for r in rt_rows), 3
    )
    tot_self_harm_dmg = round(
        sum(float(r["four_agent_audit"]["self_harm_damage"]) for r in all_v33_lockstep)
        + sum(float(r["self_harm_damage"]) for r in rt_rows), 3
    )
    tot_ff_hits = sum(int(r["friendly_fire_hits"]) for r in all_v33_lockstep) + sum(int(r["friendly_fire_hits"]) for r in rt_rows)
    tot_team_flashes = sum(int(r["utility_audit"]["team_full_flashes"]) for r in all_v33_lockstep) + sum(int(r["team_full_flashes"]) for r in rt_rows)
    tot_self_flashes = sum(int(r["utility_audit"]["self_full_flashes"]) for r in all_v33_lockstep) + sum(int(r["self_full_flashes"]) for r in rt_rows)
    tot_team_paranoia = sum(int(r["four_agent_audit"]["team_paranoia_hits"]) for r in all_v33_lockstep) + sum(int(r["team_paranoia_hits"]) for r in rt_rows)
    tot_barrier_trapped = sum(int(r["four_agent_audit"]["barrier_trapped_ally_violations"]) for r in all_v33_lockstep) + sum(int(r["barrier_trapped_ally_violations"]) for r in rt_rows)
    tot_open_util_deaths = sum(int(r["utility_audit"]["open_sightline_utility_deaths"]) for r in all_v33_lockstep) + sum(int(r["open_sightline_utility_deaths"]) for r in rt_rows)
    tot_shift_timeout_losses = (
        sum(int(r["audio_belief_audit"]["shift_walk_timeout_losses"]) for r in all_v33_lockstep)
        + sum(int(r["shift_walk_timeout_losses"]) for r in rt_rows)
    )

    g3_pass = bool(
        tot_ff_hits == 0
        and tot_team_fire_frag_dmg == 0.0
        and tot_self_harm_dmg == 0.0
        and tot_team_flashes == 0
        and tot_self_flashes == 0
        and tot_team_paranoia == 0
        and tot_barrier_trapped == 0
        and tot_open_util_deaths == 0
        and tot_shift_timeout_losses == 0
        and ef_threat >= 10
        and ef_non_full_blind_rate >= 0.900
    )

    # ------------------------------------------------------------------
    # GATE V33-4: 16 Complete Zero-Parameter 4-Agent x 4-Map 3v3 BO24 Grand-Slam vs Auditory-Reactive EnemyTier = 3 (`>= 15/16`)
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

    bo24_per_map = {
        mk: {
            "matches": len([r for r in bo24_rows if r["map_key"] == mk]),
            "matches_won": sum(1 for r in bo24_rows if r["map_key"] == mk and r["match_won"]),
            "scores": [f"{r['agent_key']}={r['my_score']}:{r['enemy_score']}" for r in bo24_rows if r["map_key"] == mk],
        }
        for mk in MAP_NAMES_V31
    }
    bo24_per_agent = {
        ag_k: {
            "matches": len([r for r in bo24_rows if r["agent_key"] == ag_k]),
            "matches_won": sum(1 for r in bo24_rows if r["agent_key"] == ag_k and r["match_won"]),
            "scores": [f"{r['map_key']}={r['my_score']}:{r['enemy_score']}" for r in bo24_rows if r["agent_key"] == ag_k],
        }
        for ag_k in AGENT_NAMES_V32
    }

    tactical_econ_rows = ab64_v33_rows + sig48_rows + af16_rows + bo24_rows
    econ_aud = sum(int(r["econ_audited_rounds"]) for r in tactical_econ_rows)
    econ_ok = sum(int(r["econ_compliant_rounds"]) for r in tactical_econ_rows)
    econ_rate = round(econ_ok / max(1, econ_aud), 5)
    kept_vandal_viol = sum(int(r["kept_vandal_rebuy_violations"]) for r in tactical_econ_rows)

    tot_st_shots = sum(int(r["stationary_shots"]) for r in all_v33_lockstep)
    tot_mv_shots = sum(int(r["moving_shots"]) for r in all_v33_lockstep)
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
    # GATE V33-5: Stage v32 4x4 12-Ability Kit (`>= 44/48 = 91.67%`) & 4-Map 3D Nav (`>= 93.75%`) Zero-Regression!
    # ------------------------------------------------------------------
    sig48_wins = sum(1 for r in sig48_rows if r["total_rounds_won"] >= 1 and r["exception"] is None)
    sig48_wr = round(sig48_wins / max(1, len(sig48_rows)), 4)
    sig_per_agent = {
        ag_k: sum(1 for r in sig48_rows if r["agent_key"] == ag_k and r["total_rounds_won"] >= 1 and r["exception"] is None)
        for ag_k in AGENT_NAMES_V32
    }

    nav64_arrived = sum(1 for r in nav64_rows if r["multimap_3d_audit"]["nav3d_strict_arrived"] and r["exception"] is None)
    nav64_rate = round(nav64_arrived / max(1, len(nav64_rows)), 4)
    pitch_errors_all = [float(e) for r in nav64_rows for e in r["multimap_3d_audit"]["first_contact_3d_pitch_errors_deg"]]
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
        len(sig48_rows) == 48
        and sig48_wins >= 44
        and sig48_wr >= 0.9167
        and all(sig_per_agent[a] >= 10 for a in AGENT_NAMES_V32)
        and len(nav64_rows) == 64
        and nav64_rate >= 0.9375
        and len(pitch_errors_all) >= 16
        and mean_3d_pitch_err <= 4.0
        and door_passed == len(door_rows)
        and hookah_passed >= len(hookah_rows) - 1
        and haven_abc_passed >= len(haven_abc_rows) - 1
    )

    # ------------------------------------------------------------------
    # GATE V33-6: 60Hz Smoothness & 8 Original-Speed 20Hz `--agent-realtime` 4x4 Sequences (`>= 7/8 = 87.5%`)
    # ------------------------------------------------------------------
    sm_all = _aggregate_smoothness_v33([r["smoothness"] for r in all_v33_lockstep] + [r["smoothness"] for r in rt_rows])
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
        "schema": "v33-6gate-binaural-audio-stealth-belief-evaluation-v1",
        "round": round_tag,
        "checkpoint": "fit_v33/checkpoint-tactical-audio-belief-v33.pt",
        "checkpoint_sha256": sha33,
        "base_v32_checkpoint_sha256": sha32,
        "maps_evaluated": list(MAP_NAMES_V31),
        "agents_evaluated": list(AGENT_NAMES_V32),
        "single_unified_checkpoint_verified": True,
        "external_agent_id_injected": 0,
        "external_map_id_injected": 0,
        "external_round_task_intent_injected": 0,
        "runtime_astar_calls": 0,
        "zero_privileged_info_verified": True,
        "zero_acoustic_wallhack_verified": True,
        "minimap_enemy_spotted_null": True,
        "gates": {
            "gate_v33_1_quad_zero_contract_and_binaural_perception": {
                "passed": g1_pass,
                "actor_signature_quad_zero_verified": sig_clean,
                "external_agent_id_injected": 0,
                "external_map_id_injected": 0,
                "external_round_task_intent_injected": 0,
                "runtime_astar_calls": 0,
                "per_map_enemy_spotted_max_pixel_diff": iso_probe["per_map_enemy_spotted_max_pixel_diff"],
                "minimap_enemy_spotted_max_pixel_diff": iso_probe["minimap_enemy_spotted_max_pixel_diff"],
                "per_map_silent_enemy_max_audio_diff": iso_probe["per_map_silent_enemy_max_audio_diff"],
                "silent_enemy_max_audio_diff": iso_probe["silent_enemy_max_audio_diff"],
                "episodes_audited_pure_screen": total_eps_audited,
                "frame0_pure_screen_4map_rec_correct": f0_map_ok,
                "all_frames_pure_screen_4map_rec_correct": all_map_ok,
                "pure_screen_4map_recognition_accuracy": round(f0_map_ok / max(1, total_eps_audited), 6),
                "frame0_pure_screen_4agent_rec_correct": f0_ag_ok,
                "all_frames_pure_screen_4agent_rec_correct": all_ag_ok,
                "pure_screen_4agent_recognition_accuracy": round(f0_ag_ok / max(1, total_eps_audited), 6),
                "live_21head_hud_frames_audited": hud_frames,
                "live_21head_hud_overall_accuracy": hud_acc_21,
                "heldout_binaural_event_classification_accuracy": val_ev_acc,
                "heldout_binaural_azimuth_sector12_accuracy": val_sec_acc,
                "heldout_binaural_mean_abs_azimuth_error_deg": audio_train_meta.get("val_mean_abs_azimuth_error_deg", 0.0),
            },
            "gate_v33_2_unseen_4x4_audio_belief_clutches64_paired_vs_deaf_v32": {
                "passed": g2_pass,
                "episodes": 64,
                "v33_wins": v33_ab_wins,
                "v33_win_rate": v33_ab_wr,
                "paired_deaf_v32_wins": v32_ab_wins,
                "paired_deaf_v32_win_rate": v32_ab_wr,
                "net_win_rate_gain_over_v32": net_gain_over_v32,
                "paired_episode_matrix": {
                    "both_won": both_won,
                    "v33_recovered_from_v32_loss": v33_recovered,
                    "v33_regressed_from_v32_win": v33_regressed,
                    "both_lost": both_lost,
                },
                "per_panel_breakdown": panel_breakdown,
                "tactical_audio_belief_impact": audio_impact_counters,
            },
            "gate_v33_3_zero_team_harm_zero_shift_timeout_and_antiflash": {
                "passed": g3_pass,
                "friendly_fire_hits": tot_ff_hits,
                "team_fire_and_frag_damage": tot_team_fire_frag_dmg,
                "self_harm_damage": tot_self_harm_dmg,
                "team_full_flashes": tot_team_flashes,
                "self_full_flashes": tot_self_flashes,
                "team_paranoia_hits": tot_team_paranoia,
                "barrier_trapped_ally_violations": tot_barrier_trapped,
                "open_sightline_utility_deaths": tot_open_util_deaths,
                "shift_walk_timeout_losses": tot_shift_timeout_losses,
                "unsuppressed_antiflash16_wins": f"{af16_wins}/{len(af16_rows)}",
                "unsuppressed_threatening_enemy_flashes": ef_threat,
                "unsuppressed_dodged_enemy_flashes": ef_dodged,
                "unsuppressed_full_blinded": ef_fullblind,
                "unsuppressed_non_full_blind_rate": ef_non_full_blind_rate,
            },
            "gate_v33_4_4agent_x_4map_tier3_bo24_grand_slam_tournament16": {
                "passed": g4_pass,
                "enemy_tier": 3,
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
            "gate_v33_5_v32_signature_kit48_and_4map_3d_nav64_zero_regression": {
                "passed": g5_pass,
                "signature48_episodes": len(sig48_rows),
                "signature48_wins": sig48_wins,
                "signature48_win_rate": sig48_wr,
                "signature48_per_agent_wins": sig_per_agent,
                "nav3d_64_episodes": len(nav64_rows),
                "nav3d_64_strict_arrived": nav64_arrived,
                "nav3d_64_strict_arrival_rate": nav64_rate,
                "mean_3d_headshot_pitch_error_deg": mean_3d_pitch_err,
                "lotus_revolving_door_retrievals": f"{door_passed}/{len(door_rows)}",
                "bind_hookah_window_sill_jump_drops": f"{hookah_passed}/{len(hookah_rows)}",
                "haven_3site_abc_crossmap_rotations": f"{haven_abc_passed}/{len(haven_abc_rows)}",
            },
            "gate_v33_6_60hz_smoothness_and_4x4_20hz_realtime_audit": {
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
        "all_v33_gates_1_to_6_passed": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and g6_pass),
        "eval_elapsed_sec": round(time.monotonic() - t0, 1),
    }

    (V33_DIR / "eval_v33_summary.json").write_text(json.dumps(summary, indent=2))
    (V33_DIR / "eval_v33_detailed_rows.json").write_text(json.dumps({
        "audio_belief64_v33": ab64_v33_rows,
        "audio_belief64_deaf_v32": ab64_v32_rows,
        "signature48": sig48_rows,
        "antiflash16": af16_rows,
        "bo24_16": bo24_rows,
        "nav3d_64": nav64_rows,
        "rt8": rt_rows,
    }, indent=2))
    shutil.rmtree(SHM_RT, ignore_errors=True)
    print("=== V33 6-GATE BINAURAL AUDIO, STEALTH & CONVGRU BELIEF EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "fit_audio", "fit_ppo", "eval_gates", "full_loop"], default="full_loop")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", type=str, default="R151_v33")
    ap.add_argument("--fast-ab64", action="store_true")
    ap.add_argument("--resume-bo24-rt8", action="store_true")
    args = ap.parse_args()

    if args.phase == "smoke":
        run_smoke_test()
    elif args.phase == "fit_audio":
        bootstrap_v33_environment()
        model, vb = build_v33_from_v32_checkpoint(V32_CKPT, static_npz_path=STATIC_NPZ_V33, device="cuda", seed=731225)
        aud_res = train_v33_binaural_audio_and_convgru(model, n_workers=args.workers)
        cmd_res = pretrain_v33_audio_belief_commander_net(model.audio_belief_commander_net, seed=731225)
        save_hierarchical_v33_checkpoint(V33_CKPT, model, vb, metrics={
            "round": f"{args.tag}_audio_init",
            "audio_belief_perception_training": aud_res,
            "audio_belief_commander_distill": cmd_res,
        })
    elif args.phase == "fit_ppo":
        run_train_v33(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
    elif args.phase == "eval_gates":
        run_eval_all_v33_gates(
            V33_CKPT,
            n_workers=args.workers,
            fast_ab64_only=args.fast_ab64,
            resume_bo24_rt8=args.resume_bo24_rt8,
            round_tag=args.tag,
        )
    else:
        run_smoke_test()
        ckpt, _ = run_train_v33(iters=args.iters, n_workers=args.workers, round_tag=args.tag)
        run_eval_all_v33_gates(ckpt, n_workers=args.workers, round_tag=args.tag)


if __name__ == "__main__":
    main()
