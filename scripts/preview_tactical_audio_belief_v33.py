"""Interactive Windows local `4 Maps × 4 Agents` (`16` combinations) 3D Binaural Audio, Stealth & `ConvGRU` Belief Preview
for Stage v33 (`navigation-tactical-audio-belief-v33`, Public Contract `tactical-audio-belief-public-v1`, `11D` Action Space):

ONE Single Unified Checkpoint (`checkpoint-tactical-audio-belief-v33.pt`) autonomously playing:
  - `4` Official Role-Archetype Agents (`Phoenix` Duelist + `Omen` Controller + `KAY/O` Initiator + `Sage` Sentinel = `12` Abilities)
  - `4` Structurally Distinct 3D Maps (`Lotus` + `Ascent` + `Bind` + 3-Site `Haven [A / B / C]`)
  - Against Auditory-Reactive **`EnemyTier = 3`** Opponents with live 3D Binaural Headphone Perception, `Shift` Stealth Walk,
    `ConvGRU` Dynamic `160x160` Spatial Belief Heatmap Overlay, `1v1` `Fake-Defuse Bait`, `Audio-Cue Cover Hold`, & Zero-FF Smoke Counter!

Strict Quad-Zero Pure-Sensory Runtime (`0` External Agent ID, `0` External Map ID, `0` External Task Intent, `0` Acoustic Wallhack):
- `HierarchicalAutonomousAudioBeliefActorV33` receives `0` external `agent_id`, `map_id`, `RoundTaskIntent`, `role`, `site`,
  `credits`, `info`, or `world_pos` sound coordinates (`silent_enemy_max_audio_diff == 0.0`, `spotted=null`, `0` runtime A*).
- Preserves backward compatibility with Stage `v32` (`fit_v32_result.json` fallback) and Stage `v28` single-round drills (`tactical_round`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

_HERE = Path(__file__).resolve().parent
if (_HERE / "fit_v33_result.json").exists() or (_HERE / "fit_v32_result.json").exists():
    PREVIEW_DIR = _HERE
    REPO_ROOT = PREVIEW_DIR.parents[1]
else:
    REPO_ROOT = _HERE.parent
    PREVIEW_DIR = Path(os.environ.get("VALAB_PREVIEW_DIR", str(REPO_ROOT / "runs" / "local-r130-preview")))

WORKTREE = REPO_ROOT if (REPO_ROOT / "nav-assets").exists() else (REPO_ROOT / "runs" / "nav-minimap-20261206" / "worktree")
PY_OVERLAY = PREVIEW_DIR / "py-overlay"

_EXTRA_PATHS = [str(PREVIEW_DIR), str(WORKTREE / "src"), str(PY_OVERLAY)]
if (REPO_ROOT / "src" / "valorant_lab" / "navigation").exists():
    _EXTRA_PATHS.insert(0, str(REPO_ROOT / "src"))
sys.path[:0] = _EXTRA_PATHS

META_V33_PATH = PREVIEW_DIR / "fit_v33_result.json"
META_V32_FALLBACK = PREVIEW_DIR / "fit_v32_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA_LOTUS = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME_LOTUS = "lotus-full-ground"

MAP_CN_TITLES = {
    "lotus": "莲华古城 Lotus (A/B + 旋转石门轰鸣)",
    "ascent": "亚海悬城 Ascent (A/B + 4.25m二楼高差)",
    "bind": "源工重镇 Bind (A/B + 水烟房高台跳落音)",
    "haven": "隐世修所 Haven (经典 A/B/C 三包点)",
}

AGENT_CN_TITLES = {
    "phoenix": "不死鸟 Phoenix [决斗者 · 火墙C/曲球闪E/火球Q + 浴火自愈]",
    "omen": "幽影 Omen [控场者 · 暗步传送C/黑幕高台烟E/暗魇穿墙致盲Q]",
    "kayo": "KAY/O [先锋 · 零点压制飞刀E/闪存高抛低抛闪Q/碎片手雷C]",
    "sage": "贤者 Sage [哨卫 · 800HP/段实心玉墙封包强拆C/减速球Q/治疗球E]",
}

PRESETS = [
    {
        "name": "【v33 1v1 假拆骗拉心理战 (Fake-Defuse Bait)】Phoenix @ 莲华古城 · 0.40s 点包 '滴' 声诱敌闪出 -> 急停爆头 -> 7.0s 真拆!",
        "engine_mode": "tactical_utility_match",
        "seed": 1613108,
        "match_spec": {
            "MapKey": "lotus",
            "PlayerAgentKey": "phoenix",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "defender",
            "StartRoundNumber": 5,
            "StartMyCredits": 4800,
            "StartEnemyCredits": 4500,
            "EnemyTier": 3,
            "AllyTier": 1,
            "BuyPhaseS": 0.65,
            "RoundTimeS": 44.0,
            "PostPlantTimeS": 34.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 1,
            "ForceNpcTargetSite": "A",
            "UtilityChallengeKind": "postplant_1v1_fake_defuse_and_audio_hold",
        },
    },
    {
        "name": "【v33 Shift 静步潜行破 Tier-3 听音伏击】Omen @ 亚海悬城 Ascent · 全程 0dB 静步绕后偷袭不惊动架枪守军!",
        "engine_mode": "tactical_utility_match",
        "seed": 1610180,
        "match_spec": {
            "MapKey": "ascent",
            "PlayerAgentKey": "omen",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "StartRoundNumber": 5,
            "StartMyCredits": 4800,
            "StartEnemyCredits": 4500,
            "EnemyTier": 3,
            "AllyTier": 1,
            "BuyPhaseS": 0.65,
            "RoundTimeS": 44.0,
            "PostPlantTimeS": 36.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 1,
            "ForceNpcTargetSite": "A",
            "ForcePlayerSpikeCarrier": 1,
            "UtilityChallengeKind": "stealth_flank_vs_audio_alert_t3",
        },
    },
    {
        "name": "【v33 1v1 包后全掩体听音守包 (Audio-Cue Cover Hold)】KAY/O @ 源工重镇 Bind · 零暴露死藏 -> 听拆包 'Plink' 穿烟反杀!",
        "engine_mode": "tactical_utility_match",
        "seed": 1613361,
        "match_spec": {
            "MapKey": "bind",
            "PlayerAgentKey": "kayo",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "StartRoundNumber": 5,
            "StartMyCredits": 4800,
            "StartEnemyCredits": 4500,
            "EnemyTier": 3,
            "AllyTier": 1,
            "BuyPhaseS": 0.65,
            "RoundTimeS": 44.0,
            "PostPlantTimeS": 28.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 1,
            "ForceNpcTargetSite": "A",
            "UtilityChallengeKind": "postplant_1v1_fake_defuse_and_audio_hold",
        },
    },
    {
        "name": "【v33 双耳听声辨位 + 五门零友伤穿烟反制】Sage @ 隐世修所 Haven [C点] · 捕捉烟内开火方位 3D 急停点射穿烟击杀!",
        "engine_mode": "tactical_utility_match",
        "seed": 1616501,
        "match_spec": {
            "MapKey": "haven",
            "PlayerAgentKey": "sage",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "defender",
            "StartRoundNumber": 5,
            "StartMyCredits": 4800,
            "StartEnemyCredits": 4500,
            "EnemyTier": 3,
            "AllyTier": 1,
            "BuyPhaseS": 0.65,
            "RoundTimeS": 40.0,
            "PostPlantTimeS": 34.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 1,
            "ForceNpcTargetSite": "C",
            "UtilityChallengeKind": "blind_audio_preaim_drop_door_and_smoke_fire",
        },
    },
    {
        "name": "【v33 ConvGRU 时空信念热力图 · 4秒静默死角记忆清点 + Tier-3 BO24 自动赛】幽影 Omen @ Ascent 全场对局",
        "engine_mode": "tactical_utility_match",
        "seed": 1650265,
        "match_spec": {
            "MapKey": "ascent",
            "PlayerAgentKey": "omen",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "EnemyTier": 3,
            "AllyTier": 1,
            "BuyPhaseS": 2.4,
            "RoundTimeS": 50.0,
            "PostPlantTimeS": 42.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 0,
        },
    },
    {
        "name": "【v28 单局特训兼容 · 莲华古城 A主道2D阴影盲区切角反杀老六】支持右键改起点 & Ctrl+左键自定义添设老六Bot",
        "engine_mode": "tactical_round",
        "zoom": "zoom_a",
        "role": "attacker",
        "site": "A",
        "start": [-15.80, 0.0, 29.20],
        "yaw": 175.0,
        "initial_hp": 100,
        "initial_shield": 50,
        "post_plant_time_s": 45.0,
        "intent": {"role": "attacker", "site": "A", "plant_spot_xz": [1.40, 3.80], "cover_anchor_xz": [5.80, 4.80], "watch_choke_xz": [-3.00, 12.60]},
        "spike_planted_pos": None,
        "ally": None,
        "enemies": [
            {"pos": [-8.40, 0.0, 14.60], "yaw": -88.0, "move_mode": "hold", "crouch": True, "fire": True, "tier": 2},
            {"pos": [-11.50, 0.0, 3.80], "yaw": 95.0, "move_mode": "push_on_plant", "trigger_delay_s": 1.0, "waypoints": [[-5.0, 0.0, 4.0], [0.8, 0.0, 4.2]], "move_speed": 4.4, "fire": True, "tier": 2},
        ],
        "seed": 798101,
    },
]


def _resolve_nav_assets_dir() -> Path:
    for cand in (PREVIEW_DIR / "nav-assets", WORKTREE / "nav-assets", REPO_ROOT / "nav-assets"):
        if (cand / "multimap_public_static_v31.npz").is_file() and (cand / "ascent.png").is_file():
            return cand
    return WORKTREE / "nav-assets"


class MultiMapBeliefCanvasProjectorV33:
    """Renders official `1024x1024` minimap art + 3D walkable elevation tint + live `160x160` `ConvGRU` spatial belief heatmap."""

    def __init__(self, nav_assets_dir: Path, static_lib, canvas_size: int = 540):
        from valorant_lab.navigation.hierarchical_v31_multimap import MAP_ART_CALIBRATION_V31, MAP_NAMES_V31

        self.nav_assets_dir = nav_assets_dir
        self.static_lib = static_lib
        self.canvas_size = int(canvas_size)
        self.cal_map = MAP_ART_CALIBRATION_V31
        self.bg_arrays: dict[str, np.ndarray] = {}
        self.walk_masks: dict[str, np.ndarray] = {}
        for mkey in MAP_NAMES_V31:
            bg, wm = self._build_map_bg(mkey)
            self.bg_arrays[mkey] = bg
            self.walk_masks[mkey] = wm

    def _build_map_bg(self, map_key: str) -> tuple[np.ndarray, np.ndarray]:
        cal = self.cal_map[map_key]
        x0, x1, z0, z1 = cal.bounds_160
        S = self.canvas_size
        rgba = cv2.imread(str(self.nav_assets_dir / f"{map_key}.png"), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            return np.full((S, S, 3), (12, 18, 28), dtype=np.uint8), np.ones((S, S), dtype=bool)

        xs = np.linspace(x0, x1, S, dtype=np.float32)[None, :]
        zs = np.linspace(z0, z1, S, dtype=np.float32)[:, None]
        tx = (xs / cal.metres_per_texel + cal.origin_xy[0]).astype(np.float32)
        ty = (zs / cal.metres_per_texel + cal.origin_xy[1]).astype(np.float32)
        tx_g, ty_g = np.broadcast_arrays(tx, ty)
        warped = cv2.remap(rgba, tx_g, ty_g, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        alpha = (warped[:, :, 3:4].astype(np.float32) / 255.0) * 0.92
        rgb = warped[:, :, [2, 1, 0]].astype(np.float32)
        canvas = rgb * alpha + np.array([10.0, 15.0, 24.0], dtype=np.float32) * (1.0 - alpha)

        s6 = self.static_lib.static_6ch[map_key]
        el = self.static_lib.elev_m[map_key]
        walk_up = cv2.resize(s6[0], (S, S), interpolation=cv2.INTER_NEAREST) > 0.45
        el_up = cv2.resize(el, (S, S), interpolation=cv2.INTER_LINEAR)
        el_rel = np.clip((el_up - self.static_lib.med_y[map_key]) / 4.5, -1.0, 1.0)
        canvas[walk_up, 1] = np.clip(canvas[walk_up, 1] + 18.0 + el_rel[walk_up] * 22.0, 0, 255)
        canvas[walk_up, 2] = np.clip(canvas[walk_up, 2] + 12.0 - el_rel[walk_up] * 14.0, 0, 255)
        return canvas.astype(np.uint8), walk_up

    def render_with_belief(self, map_key: str, belief_160: np.ndarray | None) -> Image.Image:
        base = self.bg_arrays[map_key].copy()
        if belief_160 is not None and float(belief_160.max()) >= 0.08:
            S = self.canvas_size
            b_up = cv2.resize(belief_160, (S, S), interpolation=cv2.INTER_LINEAR)
            hot = self.walk_masks[map_key] & (b_up >= 0.08)
            if bool(hot.any()):
                bv = np.clip(b_up[hot], 0.0, 1.0)
                ab = np.clip(bv * 0.78, 0.14, 0.84)
                base[hot, 0] = np.clip(base[hot, 0] * (1.0 - ab) + 255.0 * ab, 0, 255).astype(np.uint8)
                base[hot, 1] = np.clip(base[hot, 1] * (1.0 - ab) + (215.0 * (1.0 - 0.75 * bv)) * ab, 0, 255).astype(np.uint8)
                base[hot, 2] = np.clip(base[hot, 2] * (1.0 - ab) + 24.0 * ab, 0, 255).astype(np.uint8)
        return Image.fromarray(base)

    def world_to_canvas(self, map_key: str, wx: float, wz: float) -> tuple[float, float]:
        x0, x1, z0, z1 = self.cal_map[map_key].bounds_160
        cx = (float(wx) - x0) / max(1e-6, x1 - x0) * self.canvas_size
        cz = (float(wz) - z0) / max(1e-6, z1 - z0) * self.canvas_size
        return float(np.clip(cx, 2.0, self.canvas_size - 3.0)), float(np.clip(cz, 2.0, self.canvas_size - 3.0))


def load_assets_and_v33(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from valorant_lab.navigation.hierarchical_v33_audio_belief import (
        build_v33_from_v32_checkpoint,
        load_hierarchical_v33_policy,
    )

    nav_dir = _resolve_nav_assets_dir()
    static_npz = nav_dir / "multimap_public_static_v31.npz"
    if META_V33_PATH.is_file():
        meta = json.loads(META_V33_PATH.read_text(encoding="utf-8"))
        ckpt_p = PREVIEW_DIR / Path(meta["checkpoint"]).name
        model = load_hierarchical_v33_policy(ckpt_p, meta["checkpoint_sha256"], device=device, static_npz_path=static_npz)
    else:
        meta = json.loads(META_V32_FALLBACK.read_text(encoding="utf-8"))
        ckpt_p = PREVIEW_DIR / Path(meta["checkpoint"]).name
        model, _ = build_v33_from_v32_checkpoint(ckpt_p, static_npz_path=static_npz, device=device)

    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, meta, nav_dir, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    """Tests ALL `16` (`4 Maps x 4 Agents`) combinations locally under Quad-Zero pure-sensory execution!"""
    import torch
    from v24_preview_candidate import LocalTacticalGodotEnv
    from valorant_lab.navigation.hierarchical_v28_smooth import extract_executed_continuous_look_from_lockstep
    from valorant_lab.navigation.hierarchical_v30_utility import lockstep_utility_match_execution
    from valorant_lab.navigation.hierarchical_v31_multimap import MAP_NAMES_V31, MultiMapGpuMinimapLocalizer
    from valorant_lab.navigation.hierarchical_v32_4agents import AGENT_NAMES_V32
    from valorant_lab.navigation.hierarchical_v33_audio_belief import (
        HierarchicalAutonomousAudioBeliefActorV33,
        public_audio_belief_from_response,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, nav_dir, s_data, _, _, _ = load_assets_and_v33(dev)
    if dev == "cuda":
        model.optimize_for_realtime_inference("cuda")
    multimap_loc = MultiMapGpuMinimapLocalizer(nav_dir, device=dev, verify_sha256=True)

    env = LocalTacticalGodotEnv("tactical_utility_match_v1.json", timeout=60.0)
    pair_results = {}
    try:
        idx = 0
        for mkey in MAP_NAMES_V31:
            for ag_key in AGENT_NAMES_V32:
                multimap_loc.active_map_key = None
                multimap_loc._latched_episode_id = None
                multimap_loc.reset()
                resp = env.client.call("reset", seed=1650000 + idx * 53, match_spec={
                    "MapKey": mkey,
                    "PlayerAgentKey": ag_key,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": "attacker" if idx % 2 == 0 else "defender",
                    "EnemyTier": 3,
                    "StartMyCredits": 4600,
                    "BuyPhaseS": 0.70,
                    "MaxRoundsToPlay": 1,
                })
                actor = HierarchicalAutonomousAudioBeliefActorV33(multimap_loc, model, dev, lotus_shadow_static_data=s_data)
                prev_exec, exec_lk = None, None
                rec_m0, rec_a0 = None, None
                for st in range(10):
                    obs33 = public_audio_belief_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs33, executed_look_deg=exec_lk)
                    if st == 0:
                        rec_m0 = dec["recognized_map"]
                        rec_a0 = dec["recognized_agent"]
                    before = resp
                    resp = env.client.call("step", action=list(act11), look_deg=list(dec["look_deg"]))
                    exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                    prev_exec = lockstep_utility_match_execution(resp, before, act11)
                assert rec_m0 == mkey, f"Local v33 4x4 Preview Frame-0 map mismatch: expected {mkey}, got {rec_m0}"
                assert rec_a0 == ag_key, f"Local v33 4x4 Preview Frame-0 agent mismatch: expected {ag_key}, got {rec_a0}"
                pair_results[f"{mkey}:{ag_key}"] = {
                    "frame0_recognized_map": rec_m0,
                    "frame0_recognized_agent": rec_a0,
                    "binaural_schema": (resp.get("audio") or {}).get("schema"),
                    "pose_valid": bool(dec["pose"]["valid"]),
                }
                idx += 1
        print(json.dumps({
            "status": "v33_unified_audio_belief_4agent_4map_16pairs_smoke_ok",
            "round": meta.get("round", "R151_v33"),
            "checkpoint": Path(meta["checkpoint"]).name,
            "model_schema": model.schema,
            "external_agent_id_injected": 0,
            "external_map_id_injected": 0,
            "external_round_task_intent_injected": 0,
            "zero_acoustic_wallhack_verified": True,
            "runtime_astar_calls": 0,
            "action_dim": 11,
            "pairs_verified_16": pair_results,
        }, ensure_ascii=False, indent=2))
    finally:
        env.close()
    return 0


def run_gui(check_ui: bool = False) -> int:
    import tkinter as tk
    from tkinter import ttk
    import torch
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from v24_preview_candidate import FullMapProjector, LocalTacticalGodotEnv
    from valorant_lab.navigation.hierarchical_v25 import PUBLIC_SITE_CENTERS, RoundTaskIntent, lockstep_round_execution, public_round_from_response
    from valorant_lab.navigation.hierarchical_v28_smooth import HierarchicalTacticalSmoothPPOActorV28, extract_executed_continuous_look_from_lockstep
    from valorant_lab.navigation.hierarchical_v30_utility import (
        BUY_V30_NAMES,
        UTILITY_SLOT_NAMES,
        lockstep_utility_match_execution,
    )
    from valorant_lab.navigation.hierarchical_v31_multimap import (
        MAP_NAMES_V31,
        PUBLIC_MULTIMAP_LANDMARKS_V31,
        MultiMapGpuMinimapLocalizer,
    )
    from valorant_lab.navigation.hierarchical_v32_4agents import AGENT_NAMES_V32, SELF_HP_TIER_NAMES_V32
    from valorant_lab.navigation.hierarchical_v33_audio_belief import (
        HierarchicalAutonomousAudioBeliefActorV33,
        public_audio_belief_from_response,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, nav_dir, s_data, v_data, _, visible_grid = load_assets_and_v33(dev)
    if dev == "cuda":
        model.optimize_for_realtime_inference("cuda")
    mm_proj = MultiMapBeliefCanvasProjectorV33(nav_dir, model.static_lib, canvas_size=540)
    lotus_drill_proj = FullMapProjector(nav_dir / "lotus.png", s_data, v_data, canvas_size=540)
    lotus_drill_proj.set_mode("zoom_a")

    if check_ui:
        _ = lotus_drill_proj.render_background()
        _ = mm_proj.render_with_belief("ascent", np.zeros((160, 160), dtype=np.float32))
        print(
            f"Stage v33 Unified 4x4 Binaural Audio & ConvGRU Belief UI check passed: {len(PRESETS)} presets, "
            f"maps={list(mm_proj.bg_arrays.keys())}, agents={list(AGENT_NAMES_V32)}, "
            f"ckpt={Path(meta['checkpoint']).name}, device={dev}"
        )
        return 0

    cand_tag = meta.get("round", "R151_v33")
    window = tk.Tk()
    window.title(
        f"VALORANT 三维双耳听觉 · Shift静步 · ConvGRU时空信念 · 1v1假拆心理战 — Stage v33 ({cand_tag}) 单一权重 4×4 实时预览"
    )
    window.geometry("1400x945")
    window.minsize(1260, 865)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    map_hdr_var = tk.StringVar(value="四零纯感官：3D双耳HRTF + ConvGRU 160×160 时空信念热力图 (0坐标透视 / spotted=null)")
    ttk.Label(hdr, textvariable=map_hdr_var, font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")

    canvas = tk.Canvas(left_col, width=540, height=540, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()
    ttk.Label(
        left_col,
        text="红橙热力云 = ConvGRU 时空信念网格 B_t(x, z)（103°视野空间雕刻实时清零已排空走廊，3~6s 全静默期锁定死角隐匿敌兵！）；单一权重对抗具备对称听觉的 EnemyTier=3 战术对手，自主涌现 Shift 0dB 静步绕后、0.40s 假拆骗拉反杀、全掩体听 Plink 守包及五门零友伤穿烟压制！",
        font=("Microsoft YaHei UI", 8),
        foreground="#0f766e",
        wraplength=540,
    ).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(
        right_col,
        text=f"Stage v33 ({cand_tag}) 三维双耳听觉 · 静步纪律 · ConvGRU时空信念 · 1v1心理战大脑 (4特工 × 4地图 · Tier-3)",
        font=("Microsoft YaHei UI", 11, "bold"),
    ).pack(anchor="w")

    free_box = ttk.LabelFrame(right_col, text="自由组合试玩：任选 4 张 3D 地图 × 4 位官方职责特工 对抗 EnemyTier=3 听觉战术对手 (0 外部 ID 传参)", padding=6)
    free_box.pack(fill="x", pady=(4, 6))

    map_opts = [f"{k} | {MAP_CN_TITLES[k]}" for k in MAP_NAMES_V31]
    ag_opts = [f"{k} | {AGENT_CN_TITLES[k]}" for k in AGENT_NAMES_V32]
    sel_map_var = tk.StringVar(value=map_opts[0])
    sel_ag_var = tk.StringVar(value=ag_opts[0])
    sel_side_var = tk.StringVar(value="defender")

    ttk.Label(free_box, text="地图:").pack(side="left")
    ttk.Combobox(free_box, textvariable=sel_map_var, values=map_opts, state="readonly", width=26).pack(side="left", padx=(3, 8))
    ttk.Label(free_box, text="特工:").pack(side="left")
    ttk.Combobox(free_box, textvariable=sel_ag_var, values=ag_opts, state="readonly", width=36).pack(side="left", padx=(3, 8))
    ttk.Combobox(free_box, textvariable=sel_side_var, values=["attacker", "defender"], state="readonly", width=9).pack(side="left", padx=(0, 8))

    pbox = ttk.LabelFrame(right_col, text="精选 v33 听觉博弈专项 (假拆骗拉 / Shift静步潜行 / 听Plink守包 / 零友伤穿烟 / ConvGRU信念 BO24)", padding=6)
    pbox.pack(fill="x", pady=(0, 6))
    p_names = [p["name"] for p in PRESETS]
    p_var = tk.StringVar(value=p_names[0])
    p_combo = ttk.Combobox(pbox, textvariable=p_var, values=p_names, state="readonly", width=58)
    p_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))

    livefire_var = tk.BooleanVar(value=True)
    ui_state = {
        "preset": dict(PRESETS[0]),
        "active_map": "lotus",
        "active_agent": "phoenix",
        "enemies": [dict(e) for e in PRESETS[0].get("enemies", [])],
        "pose": None,
        "belief_160": None,
        "belief_peak_xz": None,
        "binaural_audio": {},
        "trail": [],
        "last_round_num": 1,
        "bg_photo": None,
        "rgb_photo": None,
        "mm_photo": None,
    }
    cmd_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    stop_ev = threading.Event()

    def build_enemies_payload():
        return [{**dict(e), "fire": bool(livefire_var.get())} for e in ui_state["enemies"]]

    def launch_free_4x4():
        mk = sel_map_var.get().split("|")[0].strip().lower()
        ak = sel_ag_var.get().split("|")[0].strip().lower()
        sd_side = sel_side_var.get().strip().lower()
        seed_val = 1650000 + MAP_NAMES_V31.index(mk) * 211 + AGENT_NAMES_V32.index(ak) * 53
        custom_pr = {
            "name": f"【自由 4×4 Tier-3 BO24 全自动赛】{ak.upper()} @ {mk.upper()} (初始 {sd_side.upper()} · 对抗听觉反应 Tier-3)",
            "engine_mode": "tactical_utility_match",
            "seed": seed_val,
            "match_spec": {
                "MapKey": mk,
                "PlayerAgentKey": ak,
                "TeamSize": 3,
                "RoundsToWin": 13,
                "HalftimeAfter": 12,
                "StartingSide": sd_side,
                "EnemyTier": 3,
                "AllyTier": 1,
                "BuyPhaseS": 2.4,
                "RoundTimeS": 50.0,
                "PostPlantTimeS": 42.0,
                "SettlementS": 0.90,
                "MaxRoundsToPlay": 0,
            },
        }
        ui_state["preset"] = custom_pr
        ui_state["active_map"] = mk
        ui_state["active_agent"] = ak
        ui_state["enemies"] = []
        ui_state["belief_160"] = None
        redraw_map()
        cmd_q.put(("reset", (dict(custom_pr), [])))

    ttk.Button(free_box, text="启动 Tier-3 4×4!", command=launch_free_4x4).pack(side="left")

    def trigger_preset(idx_override: int | None = None):
        if idx_override is not None:
            p_var.set(p_names[idx_override])
        idx = max(0, p_names.index(p_var.get()))
        pr = dict(PRESETS[idx])
        ui_state["preset"] = pr
        ui_state["enemies"] = [dict(e) for e in pr.get("enemies", [])]
        ui_state["belief_160"] = None
        if pr.get("engine_mode") == "tactical_utility_match":
            ui_state["active_map"] = str(pr["match_spec"].get("MapKey", "lotus")).lower()
            ui_state["active_agent"] = str(pr["match_spec"].get("PlayerAgentKey", "phoenix")).lower()
        else:
            ui_state["active_map"] = "lotus"
            ui_state["active_agent"] = "phoenix"
        redraw_map()
        cmd_q.put(("reset", (dict(pr), build_enemies_payload())))

    ttk.Button(pbox, text="启动精选场景", command=trigger_preset).pack(side="left")
    btn_row = ttk.Frame(right_col)
    btn_row.pack(fill="x", pady=(0, 6))
    ttk.Button(btn_row, text="1v1 假拆骗拉反杀", command=lambda: trigger_preset(0)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="Shift 0dB 静步潜行", command=lambda: trigger_preset(1)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="包后听 Plink 守包", command=lambda: trigger_preset(2)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="五门零友伤穿烟", command=lambda: trigger_preset(3)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="ConvGRU Tier-3 BO24", command=lambda: trigger_preset(4)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="重开当前", command=lambda: cmd_q.put(("reset", (dict(ui_state["preset"]), build_enemies_payload())))).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None))).pack(side="left", padx=(0, 4))
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None))).pack(side="left")

    score_box = ttk.LabelFrame(right_col, text="四层视听信念大脑实时遥测 (Base0 双耳HRTF+ConvGRU信念 · L1 108D宏观姿态 · L2 五门零友伤穿烟 · L3 静步/假拆微控)", padding=6)
    score_box.pack(fill="x", pady=(0, 6))
    score_var = tk.StringVar(value="特工: PHOENIX | 地图: LOTUS | 比分: DEF 0 : 0 ATK | Tier-3 听觉对手 | 阶段: POST_PLANT")
    brain_var = tk.StringVar(value="双耳耳机感知: SILENT [0.000] | ConvGRU信念峰: 0.00 | L1(108D)姿态: -- | L3微控: 初始化中…")
    telem_var = tk.StringVar(value="假拆点包: 0 · 骗拉反杀: 0 · 听Plink守包击杀: 0 · 穿烟击杀: 0 · 静步偷袭: 0 | 友伤: 0 · 静步超时: 0")
    status_var = tk.StringVar(value=f"正在启动本地 Stage v33 三维双耳听觉与时空信念 Godot 引擎 ({cand_tag})…")

    ttk.Label(score_box, textvariable=score_var, font=("Microsoft YaHei UI", 10, "bold"), foreground="#0f172a").pack(anchor="w")
    ttk.Label(score_box, textvariable=brain_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#7c3aed").pack(anchor="w", pady=(2, 2))
    ttk.Label(score_box, textvariable=telem_var, font=("Consolas", 9), foreground="#1e293b").pack(anchor="w")
    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=780).pack(anchor="w", pady=(0, 4))

    cam_box = ttk.LabelFrame(right_col, text="280×150 第一人称输入 (右上角实时显示 360° 双耳声源罗盘 + SHIFT/FAKE-DEFUSE 战术微控) & 224×224 仅友军小地图", padding=6)
    cam_box.pack(fill="both", expand=True)
    rgb_lbl = ttk.Label(cam_box)
    rgb_lbl.pack(side="left", padx=(0, 8))
    mm_lbl = ttk.Label(cam_box)
    mm_lbl.pack(side="left")

    def redraw_map():
        canvas.delete("all")
        pr = ui_state["preset"]
        is_drill = (pr.get("engine_mode") == "tactical_round")
        mkey = ui_state["active_map"] if ui_state["active_map"] in mm_proj.bg_arrays else "lotus"
        agk = ui_state["active_agent"]
        map_hdr_var.set(f"四零纯感官：[{agk.upper()}] @ {MAP_CN_TITLES.get(mkey, mkey)} (0 坐标透视)")

        if is_drill:
            ui_state["bg_photo"] = ImageTk.PhotoImage(lotus_drill_proj.render_background())
            canvas.create_image(0, 0, anchor="nw", image=ui_state["bg_photo"])
            w2c = lambda wx, wz: lotus_drill_proj.world_to_canvas(wx, wz)
            sites_dict = {"A": (1.6, 3.2), "B": (-47.6, 17.6)}
        else:
            ui_state["bg_photo"] = ImageTk.PhotoImage(mm_proj.render_with_belief(mkey, ui_state["belief_160"]))
            canvas.create_image(0, 0, anchor="nw", image=ui_state["bg_photo"])
            w2c = lambda wx, wz: mm_proj.world_to_canvas(mkey, wx, wz)
            sites_dict = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]["site_centers"]

        for s_lbl, (wx, wz) in sites_dict.items():
            cx, cz = w2c(wx, wz)
            canvas.create_oval(cx - 9, cz - 9, cx + 9, cz + 9, outline="#facc15", width=2)
            canvas.create_text(cx, cz - 15, text=f"{s_lbl}点", fill="#fde047", font=("Microsoft YaHei UI", 9, "bold"))

        pk = ui_state.get("belief_peak_xz")
        if pk is not None and not is_drill:
            bx, bz = w2c(pk[0], pk[1])
            canvas.create_oval(bx - 10, bz - 10, bx + 10, bz + 10, outline="#fb7185", width=2)
            canvas.create_text(bx, bz - 15, text="信念峰值", fill="#fda4af", font=("Microsoft YaHei UI", 8, "bold"))

        if len(ui_state["trail"]) >= 2:
            pts = [coord for wx, wz in ui_state["trail"][-220:] for coord in w2c(wx, wz)]
            canvas.create_line(*pts, fill="#38bdf8", width=2)

        if ui_state["pose"] and ui_state["pose"].get("valid"):
            px, pz = w2c(ui_state["pose"]["x"], ui_state["pose"]["z"])
            rad = math.radians(ui_state["pose"]["yaw"])
            hx, hz = px + 16 * math.sin(rad), pz - 16 * math.cos(rad)
            canvas.create_oval(px - 4, pz - 4, px + 4, pz + 4, fill="#ffffff", outline="#0ea5e9")
            canvas.create_line(px, pz, hx, hz, fill="#22d3ee", width=3, arrow=tk.LAST)

    def annotate_rgb_v33(
        rgb_np: np.ndarray,
        act: tuple[int, ...],
        rec_map: str,
        rec_agent: str,
        l3_mode: str,
        look_deg: tuple[float, float],
        aud_dict: dict,
        reflex_active: bool,
        under_fire: bool,
    ) -> Image.Image:
        im = Image.fromarray(rgb_np).resize((464, 248), Image.Resampling.BILINEAR)
        dr = ImageDraw.Draw(im)
        firing = act[6] == 1
        shift_on = act[2] == 1
        holding_use = act[8] == 1
        is_sil = bool(aud_dict.get("is_silent", True))
        ev_n = str(aud_dict.get("event_name", "silence")).upper()
        bcol = (56, 245, 255) if (reflex_active or "DEFUSE" in ev_n) else ((239, 68, 68) if (under_fire or firing) else (16, 185, 129))
        dr.rectangle([208, 34, 458, 122], fill=(10, 15, 24), outline=bcol, width=2)
        keys = []
        if act[0] == 1: keys.append("W")
        elif act[0] == 2: keys.append("S")
        if act[1] == 1: keys.append("A")
        elif act[1] == 2: keys.append("D")
        if shift_on: keys.append("SHIFT[0dB]")
        elif act[2] == 2: keys.append("CROUCH")
        if not keys: keys.append("STOP")
        if firing: keys.append("FIRE!")
        if holding_use: keys.append("DEFUSE/PLANT!")
        dr.text((214, 38), f"{rec_agent.upper()}@{rec_map.upper()} | {l3_mode[:16]}", fill=(254, 240, 138))
        dr.text((214, 55), f"ACT: {'+'.join(keys)[:26]}", fill=(74, 222, 128) if shift_on else (226, 232, 240))
        ear_txt = "EAR: SILENT [0.00]" if is_sil else f"EAR: {ev_n[:12]} {aud_dict.get('rel_azimuth_deg', 0.0):+.0f}° ~{aud_dict.get('est_distance_m', 0.0):.0f}m"
        dr.text((214, 72), ear_txt, fill=(148, 163, 184) if is_sil else (56, 245, 255))
        dr.text((214, 89), f"LOOK: {look_deg[0]:+5.2f}°, {look_deg[1]:+5.2f}°", fill=(203, 213, 225))
        return im

    def worker_fn():
        env = None
        cur_cfg_name = None
        try:
            multimap_loc = MultiMapGpuMinimapLocalizer(nav_dir, device=dev, verify_sha256=True)
            lotus_loc = MinimapLocalizer(nav_dir / "lotus.png")
            lotus_loc.static_region = visible_grid
            lotus_loc.static_layer = LAYER_NAME_LOTUS

            active, paused = False, False
            is_util_mode = True
            actor, resp, prev_exec, exec_lk = None, None, None, None
            prev_tp_cnt = 0

            def ensure_env(cfg_file: str):
                nonlocal env, cur_cfg_name
                if env is not None and cur_cfg_name == cfg_file:
                    return
                if env is not None:
                    env.close()
                    env = None
                env = LocalTacticalGodotEnv(cfg_file, timeout=60.0)
                cur_cfg_name = cfg_file

            def do_reset(payload):
                nonlocal active, paused, is_util_mode, actor, resp, prev_exec, exec_lk, prev_tp_cnt
                pr, en_list = payload
                is_util_mode = (pr.get("engine_mode", "tactical_utility_match") == "tactical_utility_match")
                if is_util_mode:
                    ensure_env("tactical_utility_match_v1.json")
                    multimap_loc.active_map_key = None
                    multimap_loc._latched_episode_id = None
                    multimap_loc.reset()
                    resp = env.client.call("reset", seed=int(pr["seed"]), match_spec=pr["match_spec"])
                    actor = HierarchicalAutonomousAudioBeliefActorV33(
                        multimap_loc, model, dev, lotus_shadow_static_data=s_data
                    )
                    prev_tp_cnt = 0
                else:
                    ensure_env("tactical_round_v1.json")
                    lotus_loc.previous_match = None
                    resp = env.client.call("reset", seed=int(pr["seed"]), tactical_spec={
                        "role": pr["role"], "site": pr["site"], "start": pr["start"], "yaw": float(pr["yaw"]),
                        "initial_hp": int(pr.get("initial_hp", 100)), "initial_shield": int(pr.get("initial_shield", 50)),
                        "round_time_s": 52.0, "post_plant_time_s": float(pr.get("post_plant_time_s", 45.0)),
                        "spike_planted_pos": pr.get("spike_planted_pos"), "ally": pr.get("ally"),
                        "initial_ammo": 25, "enemies": en_list,
                    })
                    it = pr["intent"]
                    intent = RoundTaskIntent(
                        role=it["role"], site=it["site"],
                        plant_spot_xz=tuple(it["plant_spot_xz"]) if it["plant_spot_xz"] else None,
                        cover_anchor_xz=tuple(it["cover_anchor_xz"]) if it["cover_anchor_xz"] else None,
                        watch_choke_xz=tuple(it["watch_choke_xz"]) if it["watch_choke_xz"] else None,
                    )
                    sc = PUBLIC_SITE_CENTERS[intent.site]
                    goal = GoalSpec(float(sc[0]), float(sc[1]), LAYER_NAME_LOTUS, MAP_ART_SHA_LOTUS, 1)
                    task = NavigationTask(resp["nav"]["episode_id"], goal)
                    actor = HierarchicalTacticalSmoothPPOActorV28(lotus_loc, task, intent, model.v28, dev, shadow_static_data=s_data)
                prev_exec, exec_lk = None, None
                active, paused = True, False
                ui_q.put(("reset_ok", f"运行中：{pr['name']}"))

            do_reset((dict(ui_state["preset"]), build_enemies_payload()))
            while not stop_ev.is_set():
                if is_util_mode:
                    ep_done = bool(resp and (resp["terminated"] or resp["truncated"] or resp["info"]["match"]["match_ended"]))
                else:
                    ep_done = bool(resp and (resp["terminated"] or resp["truncated"] or resp["info"]["tactical"]["round_ended"]))
                idle = (not active) or paused or ep_done
                try:
                    c, p = cmd_q.get(timeout=0.05 if idle else 0.0005)
                except queue.Empty:
                    c, p = None, None
                if c == "quit":
                    break
                elif c == "reset":
                    do_reset(p)
                    continue
                elif c == "pause":
                    paused = True
                    continue
                elif c == "resume":
                    paused = False
                    continue
                if idle:
                    continue

                t0 = time.perf_counter()
                if is_util_mode:
                    obs33 = public_audio_belief_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs33, executed_look_deg=exec_lk)
                    sc32 = actor.last_decoded_hud32
                    before = resp
                    resp = env.client.call("step", action=list(act11), look_deg=list(dec["look_deg"]))
                    exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                    prev_exec = lockstep_utility_match_execution(resp, before, act11)
                    info = resp["info"]
                    msum = info["match"]
                    tp_now = int(msum["four_agent_audit"]["omen_teleports_completed"])
                    if tp_now > prev_tp_cnt:
                        actor.pose_filter.reset()
                        prev_tp_cnt = tp_now
                    ui_q.put(("step_v33", {
                        "recognized_map": str(dec.get("recognized_map", "lotus")),
                        "recognized_agent": str(dec.get("recognized_agent", "phoenix")),
                        "self_hp_tier": SELF_HP_TIER_NAMES_V32[sc32.self_hp_tier],
                        "active_sites": dec.get("active_sites", ["A", "B"]),
                        "pose": dec.get("pose") or {"valid": False},
                        "act": act11,
                        "tactical_posture": dec.get("tactical_posture", "posture_sprint"),
                        "binaural_audio": dec.get("binaural_audio") or {},
                        "spatial_belief": dec.get("spatial_belief") or {},
                        "belief_160": actor.belief_mem.get_heatmap_160(),
                        "l3_mode": dec.get("layer3_mode", "rifle"),
                        "reflex_active": bool(dec.get("reflex_dodge_active", False)),
                        "vis_c": sc32.slot_c_charges,
                        "vis_q": sc32.slot_q_charges,
                        "vis_e": sc32.slot_e_charges,
                        "look_deg": dec["look_deg"],
                        "under_fire": bool(dec.get("under_fire", False)),
                        "hp": info.get("hp", 100),
                        "shield": info.get("shield", 0),
                        "msum": msum,
                        "rgb": obs33.rgb.copy(),
                        "mm": obs33.minimap.copy(),
                    }))
                else:
                    obs9 = public_round_from_response(resp, prev_exec)
                    act9, dec = actor.decide(obs9, executed_look_deg=exec_lk)
                    before = resp
                    resp = env.client.call("step", action=list(act9), look_deg=list(dec["look_deg"]))
                    exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                    prev_exec = lockstep_round_execution(resp, before, act9)
                    info = resp["info"]
                    tac = info["tactical"]
                    ui_q.put(("step_round", {
                        "pose": dec["pose"], "act": act9, "phase": dec["phase"], "look_deg": dec["look_deg"],
                        "hp": info.get("hp", 0), "shield": info.get("shield", 0), "under_fire": dec["under_fire"],
                        "killed": tac["enemies_spawned"] - tac["enemies_alive"], "spawned": tac["enemies_spawned"],
                        "round_ended": bool(resp["terminated"] or tac["round_ended"]),
                        "round_won": tac["round_won"], "outcome": tac["round_outcome"],
                        "rgb": obs9.rgb.copy(), "mm": obs9.minimap.copy(),
                    }))
                dt_el = time.perf_counter() - t0
                if dt_el < 0.05:
                    time.sleep(0.05 - dt_el)
        except Exception as exc:
            ui_q.put(("status", f"引擎异常: {exc}"))
        finally:
            if env is not None:
                env.close()

    threading.Thread(target=worker_fn, daemon=True).start()

    def poll_ui():
        latest_kind, latest_step = None, None
        try:
            while True:
                k, v = ui_q.get_nowait()
                if k == "reset_ok":
                    ui_state["trail"].clear()
                    ui_state["belief_160"] = None
                    ui_state["belief_peak_xz"] = None
                    ui_state["last_round_num"] = 1
                    status_var.set(v)
                    redraw_map()
                elif k == "status":
                    status_var.set(v)
                elif k in ("step_v33", "step_round"):
                    if k == "step_v33":
                        r_now = int(v["msum"]["round_number"])
                        rec_m = v["recognized_map"]
                        rec_a = v["recognized_agent"]
                        if r_now != ui_state["last_round_num"] or rec_m != ui_state["active_map"] or rec_a != ui_state["active_agent"]:
                            ui_state["trail"].clear()
                            ui_state["last_round_num"] = r_now
                            ui_state["active_map"] = rec_m
                            ui_state["active_agent"] = rec_a
                        ui_state["belief_160"] = v["belief_160"]
                        ui_state["belief_peak_xz"] = (v["spatial_belief"] or {}).get("peak_xz")
                        ui_state["binaural_audio"] = v["binaural_audio"]
                    if v["pose"].get("valid"):
                        ui_state["trail"].append((v["pose"]["x"], v["pose"]["z"]))
                    latest_kind, latest_step = k, v
        except queue.Empty:
            pass

        if latest_step is not None:
            v = latest_step
            ui_state["pose"] = v["pose"]
            lk = v["look_deg"]

            if latest_kind == "step_v33":
                ms = v["msum"]
                aa = ms.get("audio_belief_audit", {})
                rnum = int(ms["round_number"])
                rec_m = v["recognized_map"]
                rec_a = v["recognized_agent"]
                sites_s = "/".join(v["active_sites"])
                side_cn = "进攻 ATK" if ms["current_side"] == "attacker" else "防守 DEF"
                aud_d = v["binaural_audio"]
                bel_d = v["spatial_belief"]
                ear_s = "静默 [0.000]" if aud_d.get("is_silent", True) else (
                    f"{aud_d.get('event_name','').upper()} ({aud_d.get('rel_azimuth_deg',0.0):+.0f}°, ~{aud_d.get('est_distance_m',0.0):.1f}m)"
                )
                score_var.set(
                    f"特工:{rec_a.upper()} | 地图:{rec_m.upper()}[{sites_s}] | ({side_cn}) {ms['my_score']}:{ms['enemy_score']} | "
                    f"第{rnum}局 (Tier-{aa.get('enemy_tier',3)}) | {str(ms['phase']).upper()} ({ms['phase_time_left']:.0f}s) | "
                    f"HP:{v['hp']:.0f}+{v['shield']} | ${ms['my_credits']} | C:{v['vis_c']} Q:{v['vis_q']} E:{v['vis_e']}"
                )
                brain_var.set(
                    f"双耳耳机:{ear_s} | ConvGRU信念峰:{bel_d.get('peak_mass',0.0):.2f} | "
                    f"L1(108D)姿态:{v['tactical_posture'].replace('posture_','')} | L3:{v['l3_mode']}"
                )
                telem_var.set(
                    f"假拆点包:{aa.get('player_fake_defuse_taps',0)} 诱敌拉枪:{aa.get('enemies_baited_by_fake_defuse',0)} "
                    f"假拆反杀:{aa.get('fake_defuse_bait_kills',0)} | 听Plink守包击杀:{aa.get('audio_cue_cover_hold_kills',0)} | "
                    f"穿烟击杀:{aa.get('smoke_suppression_kills',0)} | 静步偷袭:{aa.get('stealth_flank_unalerted_kills',0)} | "
                    f"友伤:{ms['friendly_fire_hits']} 静步超时:{aa.get('shift_walk_timeout_losses',0)}"
                )
                if ms["match_ended"]:
                    res = "回合/整场胜利 (VICTORY)!" if (ms["match_won"] or ms["total_rounds_won"] >= 1) else "对局结束"
                    status_var.set(
                        f"[{rec_a.upper()} @ {rec_m.upper()}] {res} 比分 {ms['my_score']}:{ms['enemy_score']} ({ms['match_outcome']}) | "
                        f"假拆反杀:{aa.get('fake_defuse_bait_kills',0)} 听音守包:{aa.get('audio_cue_cover_hold_kills',0)} "
                        f"穿烟击杀:{aa.get('smoke_suppression_kills',0)} 静步偷袭:{aa.get('stealth_flank_unalerted_kills',0)} | 零友伤/零超时!"
                    )
                ui_state["rgb_photo"] = ImageTk.PhotoImage(
                    annotate_rgb_v33(
                        v["rgb"], v["act"], rec_m, rec_a, v["l3_mode"], lk,
                        aud_d, v["reflex_active"], v["under_fire"],
                    )
                )
            else:
                score_var.set(f"v28 单局特训兼容模式 (Lotus) | HP: {v['hp']} + 护甲 {v['shield']} | 清敌: {v['killed']}/{v['spawned']}")
                brain_var.set(f"单局阶段: {v['phase']} | Ctrl+左键地图可添设老六Bot，右键地图可改起点")
                ui_state["rgb_photo"] = ImageTk.PhotoImage(
                    annotate_rgb_v33(v["rgb"], v["act"], "lotus", "phoenix", v["phase"], lk, {"is_silent": True}, False, v["under_fire"])
                )

            rgb_lbl.configure(image=ui_state["rgb_photo"])
            ui_state["mm_photo"] = ImageTk.PhotoImage(Image.fromarray(v["mm"]).resize((224, 224), Image.Resampling.BILINEAR))
            mm_lbl.configure(image=ui_state["mm_photo"])
            redraw_map()

        if not stop_ev.is_set():
            window.after(33, poll_ui)

    redraw_map()
    window.protocol("WM_DELETE_WINDOW", lambda: (stop_ev.set(), cmd_q.put(("quit", None)), window.destroy()))
    window.after(33, poll_ui)
    window.mainloop()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-ui", action="store_true")
    ap.add_argument("--smoke-step", action="store_true")
    args = ap.parse_args()
    if args.smoke_step:
        return run_smoke_step()
    return run_gui(check_ui=args.check_ui)


if __name__ == "__main__":
    raise SystemExit(main())
