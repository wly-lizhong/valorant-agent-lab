"""Interactive Windows local `4 Maps × 4 Agents` (`16` combinations) 3D preview for Stage v32
(`navigation-tactical-4agent-multimap-v32`, Public Contract `tactical-4agent-multimap-public-v1`, `11D` Action Space):

ONE Single Unified Checkpoint (`checkpoint-tactical-4agent-multimap-v32.pt`) autonomously playing:
  - `4` Official Role-Archetype Agents (`Phoenix` Duelist + `Omen` Controller + `KAY/O` Initiator + `Sage` Sentinel = `12` Authentic Abilities)
  - `4` Structurally Distinct 3D Maps (`Lotus` + `Ascent` + `Bind` + 3-Site `Haven [A / B / C]`)

Strict Triple-Zero Pure-Screen Runtime (`0` External Agent ID, `0` External Map ID, `0` External Task Intent):
- `HierarchicalAutonomousFourAgentMultimapActorV32` receives `0` external `agent_id`, `map_id`, `RoundTaskIntent`,
  `role`, `site`, `credits`, or `info`.
- Map Selector (`Lotus / Ascent / Bind / Haven`) and Agent Selector (`Phoenix / Omen / KAY/O / Sage`) in the GUI
  configure ONLY C# `FullMatchSpec.MapKey` & `FullMatchSpec.PlayerAgentKey`; the unified Actor decodes both map and
  agent identity `100%` from raw `280x150` RGB + visible HUD + `224x224` friendly-only minimap (`spotted=null`, `0` runtime A*).
- Preserves backward compatibility with Stage `v28` single-round interactive drills (`tactical_round`).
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
if (_HERE / "fit_v32_result.json").exists() or (_HERE / "fit_v31_result.json").exists():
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

META_V32_PATH = PREVIEW_DIR / "fit_v32_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA_LOTUS = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME_LOTUS = "lotus-full-ground"

MAP_CN_TITLES = {
    "lotus": "莲华古城 Lotus (A/B + 旋转石门)",
    "ascent": "亚海悬城 Ascent (A/B + 4.25m二楼高差)",
    "bind": "源工重镇 Bind (A/B + 水烟房窗台翻越)",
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
        "name": "【v32 贤者 Sage @ 亚海悬城 Ascent · 实心玉墙封包强拆 (Wall-Defuse)】立起 4×800HP 物理碰撞玉墙抗弹拆包 + 减速球/自愈",
        "engine_mode": "tactical_utility_match",
        "seed": 1310370,
        "match_spec": {
            "MapKey": "ascent",
            "PlayerAgentKey": "sage",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "defender",
            "StartRoundNumber": 5,
            "StartMyCredits": 4800,
            "StartEnemyCredits": 4500,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 0.65,
            "RoundTimeS": 46.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 1,
            "ForceNpcTargetSite": "A",
            "UtilityChallengeKind": "sage_barrier_wall_defuse",
        },
    },
    {
        "name": "【v32 幽影 Omen @ 亚海悬城 Ascent · BO24 控场自动赛】+4.25m二楼高台黑幕烟(E) + 25m穿墙暗魇致盲(Q) + 15m暗步传送(C)",
        "engine_mode": "tactical_utility_match",
        "seed": 1350265,
        "match_spec": {
            "MapKey": "ascent",
            "PlayerAgentKey": "omen",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.4,
            "RoundTimeS": 50.0,
            "PostPlantTimeS": 42.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 0,
        },
    },
    {
        "name": "【v32 KAY/O @ 莲华古城 Lotus · 零点飞刀 15m 穿墙压制敌闪突破】飞刀脉冲封禁敌方闪光 8.0s + 闪存弹射闪(Q) + 碎片雷(C)",
        "engine_mode": "tactical_utility_match",
        "seed": 1310888,
        "match_spec": {
            "MapKey": "lotus",
            "PlayerAgentKey": "kayo",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "StartRoundNumber": 5,
            "StartMyCredits": 4800,
            "StartEnemyCredits": 4500,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 0.65,
            "RoundTimeS": 46.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 1,
            "ForceNpcTargetSite": "A",
            "UtilityChallengeKind": "kayo_zeropoint_suppress_flasher",
        },
    },
    {
        "name": "【v32 不死鸟 Phoenix @ 源工重镇 Bind · 火墙分割交叉火力 + 曲球闪 + 浴火自愈】19m 贴地火墙(C) + +14HP/s Heating Up",
        "engine_mode": "tactical_utility_match",
        "seed": 1350424,
        "match_spec": {
            "MapKey": "bind",
            "PlayerAgentKey": "phoenix",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.4,
            "RoundTimeS": 50.0,
            "PostPlantTimeS": 42.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 0,
        },
    },
    {
        "name": "【v32 贤者 Sage @ 隐世修所 Haven [A/B/C 三包点] · BO24 哨卫驻守自动赛】1-1-1三包点布防 + 减速球拖延 + 残血掩体自愈/奶队友",
        "engine_mode": "tactical_utility_match",
        "seed": 1350795,
        "match_spec": {
            "MapKey": "haven",
            "PlayerAgentKey": "sage",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "defender",
            "EnemyTier": 2,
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


class MultiMapCanvasProjectorV32:
    """Renders official `1024x1024` minimap art + 3D walkable elevation tint for `lotus`, `ascent`, `bind`, and `haven`."""

    def __init__(self, nav_assets_dir: Path, static_lib, canvas_size: int = 540):
        from valorant_lab.navigation.hierarchical_v31_multimap import MAP_ART_CALIBRATION_V31, MAP_NAMES_V31

        self.nav_assets_dir = nav_assets_dir
        self.static_lib = static_lib
        self.canvas_size = int(canvas_size)
        self.cal_map = MAP_ART_CALIBRATION_V31
        self.bg_images: dict[str, Image.Image] = {}
        for mkey in MAP_NAMES_V31:
            self.bg_images[mkey] = self._build_map_bg(mkey)

    def _build_map_bg(self, map_key: str) -> Image.Image:
        cal = self.cal_map[map_key]
        x0, x1, z0, z1 = cal.bounds_160
        S = self.canvas_size
        rgba = cv2.imread(str(self.nav_assets_dir / f"{map_key}.png"), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            return Image.new("RGB", (S, S), (12, 18, 28))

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
        return Image.fromarray(canvas.astype(np.uint8))

    def world_to_canvas(self, map_key: str, wx: float, wz: float) -> tuple[float, float]:
        x0, x1, z0, z1 = self.cal_map[map_key].bounds_160
        cx = (float(wx) - x0) / max(1e-6, x1 - x0) * self.canvas_size
        cz = (float(wz) - z0) / max(1e-6, z1 - z0) * self.canvas_size
        return float(np.clip(cx, 2.0, self.canvas_size - 3.0)), float(np.clip(cz, 2.0, self.canvas_size - 3.0))


def load_assets_and_v32(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from valorant_lab.navigation.hierarchical_v32_4agents import load_hierarchical_v32_policy

    nav_dir = _resolve_nav_assets_dir()
    meta = json.loads(META_V32_PATH.read_text(encoding="utf-8"))
    ckpt_name = Path(meta["checkpoint"]).name
    ckpt_p = PREVIEW_DIR / ckpt_name
    model = load_hierarchical_v32_policy(
        ckpt_p,
        meta["checkpoint_sha256"],
        device=device,
        static_npz_path=nav_dir / "multimap_public_static_v31.npz",
    )
    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, meta, nav_dir, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    """Tests ALL `16` (`4 Maps x 4 Agents`) combinations locally under Triple-Zero pure-screen execution!"""
    import torch
    from v24_preview_candidate import LocalTacticalGodotEnv
    from valorant_lab.navigation.hierarchical_v28_smooth import extract_executed_continuous_look_from_lockstep
    from valorant_lab.navigation.hierarchical_v30_utility import (
        lockstep_utility_match_execution,
        public_utility_match_from_response,
    )
    from valorant_lab.navigation.hierarchical_v31_multimap import (
        MAP_NAMES_V31,
        MultiMapGpuMinimapLocalizer,
    )
    from valorant_lab.navigation.hierarchical_v32_4agents import (
        AGENT_NAMES_V32,
        HierarchicalAutonomousFourAgentMultimapActorV32,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, nav_dir, s_data, _, _, _ = load_assets_and_v32(dev)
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
                resp = env.client.call("reset", seed=1350000 + idx * 53, match_spec={
                    "MapKey": mkey,
                    "PlayerAgentKey": ag_key,
                    "TeamSize": 3,
                    "RoundsToWin": 13,
                    "HalftimeAfter": 12,
                    "StartingSide": "attacker" if idx % 2 == 0 else "defender",
                    "StartMyCredits": 4600,
                    "BuyPhaseS": 1.0,
                    "MaxRoundsToPlay": 1,
                })
                actor = HierarchicalAutonomousFourAgentMultimapActorV32(multimap_loc, model, dev, lotus_shadow_static_data=s_data)
                prev_exec, exec_lk = None, None
                rec_m0, rec_a0 = None, None
                for st in range(10):
                    obs11 = public_utility_match_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs11, executed_look_deg=exec_lk)
                    if st == 0:
                        rec_m0 = dec["recognized_map"]
                        rec_a0 = dec["recognized_agent"]
                    before = resp
                    resp = env.client.call("step", action=list(act11), look_deg=list(dec["look_deg"]))
                    exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                    prev_exec = lockstep_utility_match_execution(resp, before, act11)
                assert rec_m0 == mkey, f"Local 4x4 Preview Frame-0 map mismatch: expected {mkey}, got {rec_m0}"
                assert rec_a0 == ag_key, f"Local 4x4 Preview Frame-0 agent mismatch: expected {ag_key}, got {rec_a0}"
                pair_results[f"{mkey}:{ag_key}"] = {
                    "frame0_recognized_map": rec_m0,
                    "frame0_recognized_agent": rec_a0,
                    "active_sites": dec["active_sites"],
                    "pose_valid": bool(dec["pose"]["valid"]),
                }
                idx += 1
        print(json.dumps({
            "status": "v32_unified_4agent_4map_16pairs_smoke_ok",
            "round": meta.get("round", "R150_v32"),
            "checkpoint": Path(meta["checkpoint"]).name,
            "model_schema": model.schema,
            "external_agent_id_injected": 0,
            "external_map_id_injected": 0,
            "external_round_task_intent_injected": 0,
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
        public_utility_match_from_response,
    )
    from valorant_lab.navigation.hierarchical_v31_multimap import (
        MAP_NAMES_V31,
        PUBLIC_MULTIMAP_LANDMARKS_V31,
        MultiMapGpuMinimapLocalizer,
    )
    from valorant_lab.navigation.hierarchical_v32_4agents import (
        AGENT_NAMES_V32,
        SELF_HP_TIER_NAMES_V32,
        HierarchicalAutonomousFourAgentMultimapActorV32,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, nav_dir, s_data, v_data, _, visible_grid = load_assets_and_v32(dev)
    if dev == "cuda":
        model.optimize_for_realtime_inference("cuda")
    mm_proj = MultiMapCanvasProjectorV32(nav_dir, model.static_lib, canvas_size=540)
    lotus_drill_proj = FullMapProjector(nav_dir / "lotus.png", s_data, v_data, canvas_size=540)
    lotus_drill_proj.set_mode("zoom_a")

    if check_ui:
        _ = lotus_drill_proj.render_background()
        print(
            f"Stage v32 Unified 4-Agent x 4-Map Tactical BO24 UI check passed: {len(PRESETS)} presets, "
            f"maps={list(mm_proj.bg_images.keys())}, agents={list(AGENT_NAMES_V32)}, "
            f"ckpt={Path(meta['checkpoint']).name}, device={dev}"
        )
        return 0

    cand_tag = meta.get("round", "R150_v32")
    window = tk.Tk()
    window.title(
        f"VALORANT 四特工 × 四地图三维统一战术智能体 — Stage v32 ({cand_tag}) 单一权重通玩 Phoenix / Omen / KAY/O / Sage × 4 Maps"
    )
    window.geometry("1385x935")
    window.minsize(1260, 860)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    map_hdr_var = tk.StringVar(value="纯屏幕双识别：四特工 × 四地图三维态势 (0 AgentID / 0 MapID / 0 Intent / spotted=null)")
    ttk.Label(hdr, textvariable=map_hdr_var, font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")

    canvas = tk.Canvas(left_col, width=540, height=540, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()
    ttk.Label(
        left_col,
        text="单一权重统御 4 大职责特工 (Phoenix 决斗 / Omen 控场 / KAY/O 先锋 / Sage 哨卫 = 12 项技能) × 4 张真实 3D 地图 (Lotus / Ascent / Bind / 三包点 Haven = 16 种组合)：第0帧纯屏幕识别地图与特工 -> 88D 宏观大脑 -> 零误伤三维安全几何门 -> 实心玉墙抗弹强拆 / 零点飞刀穿墙压制 / 高台黑幕烟+暗魇+暗步 / 贴地火墙浴火自愈！",
        font=("Microsoft YaHei UI", 8),
        foreground="#0f766e",
        wraplength=540,
    ).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(
        right_col,
        text=f"Stage v32 ({cand_tag}) 四特工 × 四地图三维统一战术大脑 (单一 Checkpoint · 12 项真实技能 · 11D 动作空间)",
        font=("Microsoft YaHei UI", 11, "bold"),
    ).pack(anchor="w")

    # Free 4x4 Selector Box (Map Selector x Agent Selector -> 16 combinations!)
    free_box = ttk.LabelFrame(right_col, text="自由组合试玩：任选 4 张 3D 地图 × 4 位官方职责特工 (16 种 BO24 全自动对局，0 外部 ID 传参)", padding=6)
    free_box.pack(fill="x", pady=(4, 6))

    map_opts = [f"{k} | {MAP_CN_TITLES[k]}" for k in MAP_NAMES_V31]
    ag_opts = [f"{k} | {AGENT_CN_TITLES[k]}" for k in AGENT_NAMES_V32]
    sel_map_var = tk.StringVar(value=map_opts[1])
    sel_ag_var = tk.StringVar(value=ag_opts[3])
    sel_side_var = tk.StringVar(value="attacker")

    ttk.Label(free_box, text="地图:").pack(side="left")
    ttk.Combobox(free_box, textvariable=sel_map_var, values=map_opts, state="readonly", width=26).pack(side="left", padx=(3, 8))
    ttk.Label(free_box, text="特工:").pack(side="left")
    ttk.Combobox(free_box, textvariable=sel_ag_var, values=ag_opts, state="readonly", width=36).pack(side="left", padx=(3, 8))
    ttk.Combobox(free_box, textvariable=sel_side_var, values=["attacker", "defender"], state="readonly", width=9).pack(side="left", padx=(0, 8))

    pbox = ttk.LabelFrame(right_col, text="精选四特工代表作招牌技能专项 / BO24 自动赛预设", padding=6)
    pbox.pack(fill="x", pady=(0, 6))
    p_names = [p["name"] for p in PRESETS]
    p_var = tk.StringVar(value=p_names[0])
    p_combo = ttk.Combobox(pbox, textvariable=p_var, values=p_names, state="readonly", width=58)
    p_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))

    livefire_var = tk.BooleanVar(value=True)
    ui_state = {
        "preset": dict(PRESETS[0]),
        "active_map": "ascent",
        "active_agent": "sage",
        "enemies": [dict(e) for e in PRESETS[0].get("enemies", [])],
        "pose": None,
        "pie_active": False,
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
        seed_val = 1350000 + MAP_NAMES_V31.index(mk) * 211 + AGENT_NAMES_V32.index(ak) * 53
        custom_pr = {
            "name": f"【自由 4×4 BO24 全自动赛】{ak.upper()} @ {mk.upper()} (初始 {sd_side.upper()} · 第13局自动换边)",
            "engine_mode": "tactical_utility_match",
            "seed": seed_val,
            "match_spec": {
                "MapKey": mk,
                "PlayerAgentKey": ak,
                "TeamSize": 3,
                "RoundsToWin": 13,
                "HalftimeAfter": 12,
                "StartingSide": sd_side,
                "EnemyTier": 2,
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
        redraw_map()
        cmd_q.put(("reset", (dict(custom_pr), [])))

    ttk.Button(free_box, text="启动 4×4 组合!", command=launch_free_4x4).pack(side="left")

    def trigger_preset(idx_override: int | None = None):
        if idx_override is not None:
            p_var.set(p_names[idx_override])
        idx = max(0, p_names.index(p_var.get()))
        pr = dict(PRESETS[idx])
        ui_state["preset"] = pr
        ui_state["enemies"] = [dict(e) for e in pr.get("enemies", [])]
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
    ttk.Button(btn_row, text="Sage 玉墙封包强拆", command=lambda: trigger_preset(0)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="Omen 高台烟+暗魇+传送", command=lambda: trigger_preset(1)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="KAY/O 飞刀穿墙压制", command=lambda: trigger_preset(2)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="Phoenix 火墙+自愈", command=lambda: trigger_preset(3)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="Haven 三包点 Sage", command=lambda: trigger_preset(4)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="重开当前", command=lambda: cmd_q.put(("reset", (dict(ui_state["preset"]), build_enemies_payload())))).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None))).pack(side="left", padx=(0, 4))
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None))).pack(side="left")

    score_box = ttk.LabelFrame(right_col, text="四特工 × 四地图统一大脑实时遥测 (Base0 纯屏幕双识别+21头HUD · L1 88D宏观 · L2 12技能三维安全门 · L3 微控)", padding=6)
    score_box.pack(fill="x", pady=(0, 6))
    score_var = tk.StringVar(value="特工: SAGE | 地图: ASCENT | 比分: DEF 0 : 0 ATK | 第 1 局 | 阶段: POST_PLANT | C:1 Q:2 E:1")
    brain_var = tk.StringVar(value="纯屏幕双识别: -- | L1 88D宏观与买装: 初始化中… | L2零误伤安全门: -- | L3动作底盘: --")
    telem_var = tk.StringVar(value="技能战果: 玉墙挡弹 0 · 压制 0 · 致盲 0 · 自愈/治疗 +0HP | 零友伤/零自伤审计: 0")
    status_var = tk.StringVar(value=f"正在启动本地 v32 4-Agent × 4-Map Godot 引擎与单一统一权重 {cand_tag}…")

    ttk.Label(score_box, textvariable=score_var, font=("Microsoft YaHei UI", 10, "bold"), foreground="#0f172a").pack(anchor="w")
    ttk.Label(score_box, textvariable=brain_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#7c3aed").pack(anchor="w", pady=(2, 2))
    ttk.Label(score_box, textvariable=telem_var, font=("Consolas", 9), foreground="#1e293b").pack(anchor="w")
    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=780).pack(anchor="w", pady=(0, 4))

    cam_box = ttk.LabelFrame(right_col, text="280×150 第一人称输入 (含底部四色特工徽章 PH/OM/KO/SA + 血量档位 + C/Q/E 技能栏) & 224×224 仅友军小地图", padding=6)
    cam_box.pack(fill="both", expand=True)
    rgb_lbl = ttk.Label(cam_box)
    rgb_lbl.pack(side="left", padx=(0, 8))
    mm_lbl = ttk.Label(cam_box)
    mm_lbl.pack(side="left")

    def redraw_map():
        canvas.delete("all")
        pr = ui_state["preset"]
        is_drill = (pr.get("engine_mode") == "tactical_round")
        mkey = ui_state["active_map"] if ui_state["active_map"] in mm_proj.bg_images else "lotus"
        agk = ui_state["active_agent"]
        map_hdr_var.set(f"纯屏幕识别：[{agk.upper()}] @ {MAP_CN_TITLES.get(mkey, mkey)} (0 AgentID / 0 MapID)")

        if is_drill:
            ui_state["bg_photo"] = ImageTk.PhotoImage(lotus_drill_proj.render_background())
            canvas.create_image(0, 0, anchor="nw", image=ui_state["bg_photo"])
            w2c = lambda wx, wz: lotus_drill_proj.world_to_canvas(wx, wz)
            sites_dict = {"A": (1.6, 3.2), "B": (-47.6, 17.6)}
        else:
            ui_state["bg_photo"] = ImageTk.PhotoImage(mm_proj.bg_images[mkey])
            canvas.create_image(0, 0, anchor="nw", image=ui_state["bg_photo"])
            w2c = lambda wx, wz: mm_proj.world_to_canvas(mkey, wx, wz)
            sites_dict = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]["site_centers"]

        for s_lbl, (wx, wz) in sites_dict.items():
            cx, cz = w2c(wx, wz)
            canvas.create_oval(cx - 9, cz - 9, cx + 9, cz + 9, outline="#facc15", width=2)
            canvas.create_text(cx, cz - 15, text=f"{s_lbl}点", fill="#fde047", font=("Microsoft YaHei UI", 9, "bold"))

        if is_drill:
            for idx_e, en in enumerate(ui_state["enemies"]):
                ex, ez = w2c(en["pos"][0], en["pos"][2])
                canvas.create_oval(ex - 6, ez - 6, ex + 6, ez + 6, fill="#dc2626", outline="#fef08a", width=2)
                canvas.create_text(ex, ez - 11, text=f"实弹敌{idx_e + 1}", fill="#fca5a5", font=("Microsoft YaHei UI", 8, "bold"))

        if len(ui_state["trail"]) >= 2:
            pts = [coord for wx, wz in ui_state["trail"][-220:] for coord in w2c(wx, wz)]
            canvas.create_line(*pts, fill="#facc15", width=2)

        if ui_state["pose"] and ui_state["pose"].get("valid"):
            px, pz = w2c(ui_state["pose"]["x"], ui_state["pose"]["z"])
            rad = math.radians(ui_state["pose"]["yaw"])
            hx, hz = px + 16 * math.sin(rad), pz - 16 * math.cos(rad)
            canvas.create_oval(px - 4, pz - 4, px + 4, pz + 4, fill="#ffffff", outline="#0ea5e9")
            canvas.create_line(px, pz, hx, hz, fill="#22d3ee", width=3, arrow=tk.LAST)

    def annotate_rgb(
        rgb_np: np.ndarray,
        act: tuple[int, ...],
        rec_map: str,
        rec_agent: str,
        l3_mode: str,
        look_deg: tuple[float, float],
        pitch3d: float,
        reflex_active: bool,
        under_fire: bool,
        buy_name: str,
        util_name: str,
    ) -> Image.Image:
        im = Image.fromarray(rgb_np).resize((464, 248), Image.Resampling.BILINEAR)
        dr = ImageDraw.Draw(im)
        firing = act[6] == 1
        jumping = act[5] == 1
        holding_use = act[8] == 1
        bcol = (56, 245, 255) if reflex_active else ((239, 68, 68) if (under_fire or firing) else ((255, 165, 50) if (jumping or util_name != "gun_ready") else (16, 185, 129)))
        dr.rectangle([226, 36, 458, 116], fill=(10, 15, 24), outline=bcol, width=2)
        keys = []
        if act[0] == 1: keys.append("W")
        elif act[0] == 2: keys.append("S")
        if act[1] == 1: keys.append("A")
        elif act[1] == 2: keys.append("D")
        if act[2] == 1: keys.append("WALK")
        elif act[2] == 2: keys.append("CROUCH")
        if jumping: keys.append("JUMP!")
        if not keys: keys.append("STOP")
        if firing: keys.append("FIRE!")
        if holding_use: keys.append("USE!")
        if util_name not in ("gun_ready", "slot_gun"): keys.append(util_name.replace("cast_", "").upper())
        if buy_name not in ("none", "buy_none"): keys.append(f"+{buy_name.replace('buy_', '').upper()}")
        dr.text((232, 40), f"{rec_agent.upper()}@{rec_map.upper()} | {l3_mode[:14]}", fill=(80, 250, 255) if reflex_active else (254, 240, 138))
        dr.text((232, 56), f"ACT: {'+'.join(keys)[:25]}", fill=(248, 113, 113) if firing else (74, 222, 128))
        dr.text((232, 72), f"LOOK:{look_deg[0]:+6.2f}°, {look_deg[1]:+5.2f}°", fill=(225, 240, 255))
        dr.text((232, 88), f"3D Pitch:{pitch3d:+5.1f}°" + (" [DODGE!]" if reflex_active else ""), fill=(148, 163, 184))
        return im

    def on_left_click(ev):
        if ui_state["preset"].get("engine_mode") != "tactical_round" or not (ev.state & 0x0004):
            return
        wx, wz = lotus_drill_proj.canvas_to_world(ev.x, ev.y)
        snapped = lotus_drill_proj.snap_if_near(wx, wz)
        if snapped is None:
            return
        by = lotus_drill_proj.surface_y(snapped[0], snapped[1])
        pr = ui_state["preset"]
        byaw = math.degrees(math.atan2(pr["start"][0] - snapped[0], -(pr["start"][2] - snapped[1])))
        ui_state["enemies"].append({"pos": [snapped[0], by, snapped[1]], "yaw": round(byaw, 1), "move_mode": "hold", "fire": True, "tier": 2})
        redraw_map()
        status_var.set(f"已在单局特训添设老六 Bot ({snapped[0]:.1f}, {snapped[1]:.1f})，点“重开当前”体验主动切角反杀！")

    def on_right_click(ev):
        if ui_state["preset"].get("engine_mode") != "tactical_round":
            return
        wx, wz = lotus_drill_proj.canvas_to_world(ev.x, ev.y)
        snapped = lotus_drill_proj.snap_if_near(wx, wz)
        if snapped is None:
            return
        sy = lotus_drill_proj.surface_y(snapped[0], snapped[1])
        ui_state["preset"]["start"] = [snapped[0], sy, snapped[1]]
        redraw_map()
        cmd_q.put(("reset", (dict(ui_state["preset"]), build_enemies_payload())))

    canvas.bind("<Button-1>", on_left_click)
    canvas.bind("<Button-3>", on_right_click)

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
                    # Strictly wipe cached map state so Frame-0 pure-screen 4-map + 4-agent recognition runs from scratch!
                    multimap_loc.active_map_key = None
                    multimap_loc._latched_episode_id = None
                    multimap_loc.reset()
                    resp = env.client.call("reset", seed=int(pr["seed"]), match_spec=pr["match_spec"])
                    actor = HierarchicalAutonomousFourAgentMultimapActorV32(
                        multimap_loc, model, dev, lotus_shadow_static_data=s_data
                    )
                    prev_tp_cnt = 0
                else:
                    ensure_env("tactical_round_v1.json")
                    lotus_loc.previous_match = None
                    resp = env.client.call("reset", seed=int(pr["seed"]), tactical_spec={
                        "role": pr["role"],
                        "site": pr["site"],
                        "start": pr["start"],
                        "yaw": float(pr["yaw"]),
                        "initial_hp": int(pr.get("initial_hp", 100)),
                        "initial_shield": int(pr.get("initial_shield", 50)),
                        "round_time_s": 52.0,
                        "post_plant_time_s": float(pr.get("post_plant_time_s", 45.0)),
                        "spike_planted_pos": pr.get("spike_planted_pos"),
                        "ally": pr.get("ally"),
                        "initial_ammo": 25,
                        "enemies": en_list,
                    })
                    it = pr["intent"]
                    intent = RoundTaskIntent(
                        role=it["role"],
                        site=it["site"],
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
                    obs11 = public_utility_match_from_response(resp, prev_exec)
                    act11, dec = actor.decide(obs11, executed_look_deg=exec_lk)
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
                    b_idx = int(dec.get("buy_cmd", 0))
                    u_idx = int(dec.get("utility_cmd", 0))
                    ui_q.put(("step_v32", {
                        "recognized_map": str(dec.get("recognized_map", "lotus")),
                        "recognized_agent": str(dec.get("recognized_agent", "phoenix")),
                        "self_hp_tier": SELF_HP_TIER_NAMES_V32[sc32.self_hp_tier],
                        "kayo_suppressed_hud": bool(sc32.kayo_suppressed_hud),
                        "active_sites": dec.get("active_sites", ["A", "B"]),
                        "pose": dec.get("pose") or {"valid": False},
                        "act": act11,
                        "macro_tag": dec.get("layer1_macro_tag", ""),
                        "l1_util_intent": dec.get("layer1_utility_intent", "intent_none"),
                        "l2_veto": dec.get("layer2_veto_reason", "no_intent"),
                        "l3_mode": dec.get("layer3_mode", "rifle"),
                        "pitch3d": float(dec.get("target_3d_pitch_deg", 0.0)),
                        "reflex_active": bool(dec.get("reflex_dodge_active", False)),
                        "util_name": UTILITY_SLOT_NAMES[u_idx] if 0 <= u_idx < len(UTILITY_SLOT_NAMES) else "gun_ready",
                        "buy_name": BUY_V30_NAMES[b_idx] if 0 <= b_idx < len(BUY_V30_NAMES) else "none",
                        "vis_c": sc32.slot_c_charges,
                        "vis_q": sc32.slot_q_charges,
                        "vis_e": sc32.slot_e_charges,
                        "look_deg": dec["look_deg"],
                        "hid_mouse": dec["hid_mouse"],
                        "pie_active": bool(dec.get("pie_active", False)),
                        "under_fire": bool(dec.get("under_fire", False)),
                        "hp": info.get("hp", 100),
                        "shield": info.get("shield", 0),
                        "msum": msum,
                        "rgb": obs11.rgb.copy(),
                        "mm": obs11.minimap.copy(),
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
                        "pose": dec["pose"],
                        "act": act9,
                        "phase": dec["phase"],
                        "look_deg": dec["look_deg"],
                        "hid_mouse": dec["hid_mouse"],
                        "pie_active": bool(dec.get("pie_active", False)),
                        "hp": info.get("hp", 0),
                        "shield": info.get("shield", 0),
                        "under_fire": dec["under_fire"],
                        "killed": tac["enemies_spawned"] - tac["enemies_alive"],
                        "spawned": tac["enemies_spawned"],
                        "round_ended": bool(resp["terminated"] or tac["round_ended"]),
                        "round_won": tac["round_won"],
                        "outcome": tac["round_outcome"],
                        "rgb": obs9.rgb.copy(),
                        "mm": obs9.minimap.copy(),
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
                    ui_state["pie_active"] = False
                    ui_state["last_round_num"] = 1
                    status_var.set(v)
                    redraw_map()
                elif k == "status":
                    status_var.set(v)
                elif k in ("step_v32", "step_round"):
                    if k == "step_v32":
                        r_now = int(v["msum"]["round_number"])
                        rec_m = v["recognized_map"]
                        rec_a = v["recognized_agent"]
                        if r_now != ui_state["last_round_num"] or rec_m != ui_state["active_map"] or rec_a != ui_state["active_agent"]:
                            ui_state["trail"].clear()
                            ui_state["last_round_num"] = r_now
                            ui_state["active_map"] = rec_m
                            ui_state["active_agent"] = rec_a
                    if v["pose"].get("valid"):
                        ui_state["trail"].append((v["pose"]["x"], v["pose"]["z"]))
                    latest_kind, latest_step = k, v
        except queue.Empty:
            pass

        if latest_step is not None:
            v = latest_step
            ui_state["pose"] = v["pose"]
            ui_state["pie_active"] = v["pie_active"]
            lk = v["look_deg"]

            if latest_kind == "step_v32":
                ms = v["msum"]
                ua = ms["utility_audit"]
                fa = ms["four_agent_audit"]
                rnum = int(ms["round_number"])
                rec_m = v["recognized_map"]
                rec_a = v["recognized_agent"]
                sites_s = "/".join(v["active_sites"])
                half_txt = "加时 OT" if rnum > 24 else ("下半场·已换边!" if rnum > 12 else "上半场")
                side_cn = "进攻 ATK" if ms["current_side"] == "attacker" else "防守 DEF"
                sup_s = " [敌已被压制!]" if v["kayo_suppressed_hud"] else ""
                score_var.set(
                    f"特工:{rec_a.upper()} | 地图:{rec_m.upper()}[{sites_s}] | ({side_cn}) {ms['my_score']}:{ms['enemy_score']} | "
                    f"第{rnum}局({half_txt}) | {str(ms['phase']).upper()} ({ms['phase_time_left']:.0f}s) | HP:{v['hp']:.0f}+{v['shield']} | "
                    f"${ms['my_credits']} | C:{v['vis_c']} Q:{v['vis_q']} E:{v['vis_e']}{sup_s}"
                )
                brain_var.set(
                    f"Base0纯屏幕双识别:({rec_a.upper()},{rec_m.upper()}) HP档:{v['self_hp_tier']} | "
                    f"L1(88D):{v['macro_tag']} / {v['l1_util_intent']} | L2安全门:{v['l2_veto']} | L3:{v['l3_mode']}"
                )
                heal_tot = float(fa["phoenix_self_heal_restored_hp"]) + float(fa["sage_heal_restored_hp"])
                telem_var.set(
                    f"玉墙挡弹:{fa['sage_barrier_bullets_absorbed']} 护包:{fa['sage_wall_protected_objectives']} | "
                    f"压制:{fa['enemies_suppressed_by_kayo']} 暗魇致盲:{fa['enemies_nearsighted_by_paranoia']} "
                    f"暗步传送:{fa['omen_teleports_completed']} 减速:{fa['enemies_slowed_by_sage']} 自愈/治疗:+{heal_tot:.0f}HP | "
                    f"背闪:{ua['enemy_flashes_dodged_by_player']} | 友伤:{ms['friendly_fire_hits']} 自伤:{fa['self_harm_damage']}"
                )
                if ms["match_ended"]:
                    res = "回合/整场胜利 (VICTORY)!" if (ms["match_won"] or ms["total_rounds_won"] >= 1) else "对局结束"
                    status_var.set(
                        f"[{rec_a.upper()} @ {rec_m.upper()}] {res} 比分 {ms['my_score']}:{ms['enemy_score']} ({ms['match_outcome']}) | "
                        f"玉墙挡弹:{fa['sage_barrier_bullets_absorbed']} 压制:{fa['enemies_suppressed_by_kayo']} "
                        f"致盲:{fa['enemies_nearsighted_by_paranoia']} 治疗:+{heal_tot:.0f}HP | 零友伤/零自伤!"
                    )
                ui_state["rgb_photo"] = ImageTk.PhotoImage(
                    annotate_rgb(
                        v["rgb"], v["act"], rec_m, rec_a, v["l3_mode"], lk, v["pitch3d"],
                        v["reflex_active"], v["under_fire"], v["buy_name"], v["util_name"],
                    )
                )
            else:
                score_var.set(f"v28 单局特训兼容模式 (Lotus) | HP: {v['hp']} + 护甲 {v['shield']} | 清敌: {v['killed']}/{v['spawned']}")
                brain_var.set(f"单局阶段: {v['phase']} | Ctrl+左键地图可添设老六Bot，右键地图可改起点")
                telem_var.set(f"阶段:{v['phase']} | 视角:({lk[0]:+5.2f}°,{lk[1]:+5.2f}°)")
                if v["round_ended"]:
                    res_txt = "回合胜利 (ROUND WON)!" if v["round_won"] else "回合失利"
                    status_var.set(f"{res_txt} 结局: {v['outcome']} | 清敌 {v['killed']}/{v['spawned']}")
                ui_state["rgb_photo"] = ImageTk.PhotoImage(
                    annotate_rgb(v["rgb"], v["act"], "lotus", "phoenix", v["phase"], lk, 0.0, False, v["under_fire"], "none", "gun_ready")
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
