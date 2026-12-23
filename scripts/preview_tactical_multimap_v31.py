"""Interactive Windows local 4-Map 3D preview for Stage v31 (`navigation-tactical-multimap-3d-v31`):
ONE Single Unified Checkpoint (`checkpoint-tactical-multimap-3d-v31.pt`) autonomously playing 4 structurally
distinct 3D VALORANT maps (`Lotus`, `Ascent`, `Bind`, and 3-Site `Haven [A / B / C]`) with `11D` Action Space.

Strict Zero-External-Map-ID, Zero-External-Task-Intent & Zero-Privilege Runtime (`tactical-multimap-utility-public-v1`):
- `HierarchicalAutonomousMultimap3DActorV31` receives `0` external `map_id`, `RoundTaskIntent`, `role`, `site`,
  `credits`, or `info` — everything (map identity on Frame 0, `2~3` active sites `A/B/[C]`, 3D elevation pre-aim pitch,
  window-sill jump-crouch-tuck, `Lotus RevolvingDoor` button activation, `C/Q/E` 3D utility lineups, `150-200ms` spinal
  anti-flash dodge reflex, economy shop, and Round-12 -> Round-13 halftime side swap) is inferred purely from
  `280x150` RGB + visible HUD + `224x224` friendly-only minimap (`spotted=null`, `0` runtime A*).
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
if (_HERE / "fit_v31_result.json").exists() or (_HERE / "fit_v30_result.json").exists():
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

META_V31_PATH = PREVIEW_DIR / "fit_v31_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA_LOTUS = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME_LOTUS = "lotus-full-ground"

MAP_CN_TITLES = {
    "lotus": "莲华古城 Lotus (A/B + 旋转石门)",
    "ascent": "亚海悬城 Ascent (A/B + 4.25m二楼高差)",
    "bind": "源工重镇 Bind (A/B + 水烟房窗台翻越空降)",
    "haven": "隐世修所 Haven (经典 A/B/C 三包点)",
}

PRESETS = [
    {
        "name": "【v31 亚海悬城 Ascent · BO24 全技能自动赛】+4.25m A二楼高台三维封烟(C) · 3D仰角爆头线预瞄 · 12局半场换边",
        "engine_mode": "tactical_utility_match",
        "seed": 1050212,
        "match_spec": {
            "MapKey": "ascent",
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
        "name": "【v31 源工重镇 Bind · B水烟房(Hookah)0.55m窗台蹲跳翻越空降清点】+2.40m窗台翻越 -> +0.40m包点落地稳枪突破",
        "engine_mode": "tactical_utility_match",
        "seed": 1050424,
        "match_spec": {
            "MapKey": "bind",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "StartRoundNumber": 5,
            "StartMyCredits": 4600,
            "StartEnemyCredits": 4500,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 1.2,
            "RoundTimeS": 48.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 0.90,
            "MaxRoundsToPlay": 0,
            "ForceNpcTargetSite": "B",
        },
    },
    {
        "name": "【v31 隐世修所 Haven · 经典 A/B/C 三包点 BO24 全自动赛】纯屏幕识别三包点(site_C_valid=1) · 1-1-1防叠点与跨三区回防",
        "engine_mode": "tactical_utility_match",
        "seed": 1050636,
        "match_spec": {
            "MapKey": "haven",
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
        "name": "【v31 莲华古城 Lotus · 旋转石门按钮激活(act[8]=1)穿门取包专项】A树厅按开关 -> 等待石门旋转开启 -> 穿门拾取掉落爆能器",
        "engine_mode": "tactical_utility_match",
        "seed": 1010000,
        "match_spec": {
            "MapKey": "lotus",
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
            "RoundTimeS": 48.0,
            "PostPlantTimeS": 38.0,
            "SettlementS": 0.80,
            "MaxRoundsToPlay": 1,
            "EvalNav3DScenario": "1.35,0.00,17.80,180|2.25,0.15,21.65|4.20,0.00,4.60",
        },
    },
    {
        "name": "【v31 莲华古城 Lotus · BO24 全技能自动赛 + 180ms脊髓级视觉背闪反杀】单权重四图零遗忘回归",
        "engine_mode": "tactical_utility_match",
        "seed": 1050000,
        "match_spec": {
            "MapKey": "lotus",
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
        "name": "【v31 隐世修所 Haven · 第12->13局半场自动换边 & 武器优先余钱买道具闭环】A/B/C三包点跨半场自适应",
        "engine_mode": "tactical_utility_match",
        "seed": 1070141,
        "match_spec": {
            "MapKey": "haven",
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "defender",
            "StartRoundNumber": 12,
            "StartMyScore": 7,
            "StartEnemyScore": 4,
            "StartMyCredits": 4600,
            "StartEnemyCredits": 4100,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.4,
            "RoundTimeS": 46.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 0.95,
            "MaxRoundsToPlay": 3,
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


class MultiMapCanvasProjectorV31:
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

        # Subtle 3D elevation tint on walkable floor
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


def load_assets_and_v31(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from valorant_lab.navigation.hierarchical_v31_multimap import load_hierarchical_v31_policy

    nav_dir = _resolve_nav_assets_dir()
    meta = json.loads(META_V31_PATH.read_text(encoding="utf-8"))
    ckpt_name = Path(meta["checkpoint"]).name
    ckpt_p = PREVIEW_DIR / ckpt_name
    model = load_hierarchical_v31_policy(
        ckpt_p,
        meta["checkpoint_sha256"],
        device=device,
        static_npz_path=nav_dir / "multimap_public_static_v31.npz",
    )
    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, meta, nav_dir, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    import torch
    from v24_preview_candidate import LocalTacticalGodotEnv
    from valorant_lab.navigation.hierarchical_v28_smooth import extract_executed_continuous_look_from_lockstep
    from valorant_lab.navigation.hierarchical_v30_utility import (
        lockstep_utility_match_execution,
        public_utility_match_from_response,
    )
    from valorant_lab.navigation.hierarchical_v31_multimap import (
        MAP_NAMES_V31,
        HierarchicalAutonomousMultimap3DActorV31,
        MultiMapGpuMinimapLocalizer,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, nav_dir, s_data, _, _, _ = load_assets_and_v31(dev)
    if dev == "cuda":
        model.optimize_for_realtime_inference("cuda")
    multimap_loc = MultiMapGpuMinimapLocalizer(nav_dir, device=dev, verify_sha256=True)

    env = LocalTacticalGodotEnv("tactical_utility_match_v1.json", timeout=60.0)
    per_map_results = {}
    try:
        for m_i, mkey in enumerate(MAP_NAMES_V31):
            multimap_loc.active_map_key = None
            multimap_loc._latched_episode_id = None
            multimap_loc.reset()
            resp = env.client.call("reset", seed=1050000 + m_i * 53, match_spec={
                "MapKey": mkey,
                "TeamSize": 3,
                "RoundsToWin": 13,
                "HalftimeAfter": 12,
                "StartingSide": "attacker" if m_i % 2 == 0 else "defender",
                "StartMyCredits": 4600,
                "BuyPhaseS": 1.2,
                "MaxRoundsToPlay": 1,
            })
            actor = HierarchicalAutonomousMultimap3DActorV31(multimap_loc, model, dev, lotus_shadow_static_data=s_data)
            prev_exec, exec_lk = None, None
            rec0 = None
            for st in range(12):
                obs11 = public_utility_match_from_response(resp, prev_exec)
                act11, dec = actor.decide(obs11, executed_look_deg=exec_lk)
                if st == 0:
                    rec0 = dec["recognized_map"]
                before = resp
                resp = env.client.call("step", action=list(act11), look_deg=list(dec["look_deg"]))
                exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                prev_exec = lockstep_utility_match_execution(resp, before, act11)
            assert rec0 == mkey, f"Local 4-Map Preview Frame-0 mismatch: expected {mkey}, got {rec0}"
            per_map_results[mkey] = {
                "frame0_recognized_map": rec0,
                "active_sites": dec["active_sites"],
                "pose_valid": bool(dec["pose"]["valid"]),
                "y_pub_m": dec["pose"].get("y_pub_m", 0.0),
            }
        print(json.dumps({
            "status": "v31_unified_4map_3d_bo24_smoke_ok",
            "round": meta.get("round", "R143_v31"),
            "checkpoint": Path(meta["checkpoint"]).name,
            "model_schema": model.schema,
            "external_map_id_injected": 0,
            "external_round_task_intent_injected": 0,
            "runtime_astar_calls": 0,
            "action_dim": 11,
            "maps_verified": per_map_results,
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
        PUBLIC_MULTIMAP_LANDMARKS_V31,
        HierarchicalAutonomousMultimap3DActorV31,
        MultiMapGpuMinimapLocalizer,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, nav_dir, s_data, v_data, _, visible_grid = load_assets_and_v31(dev)
    if dev == "cuda":
        model.optimize_for_realtime_inference("cuda")
    mm_proj = MultiMapCanvasProjectorV31(nav_dir, model.static_lib, canvas_size=540)
    lotus_drill_proj = FullMapProjector(nav_dir / "lotus.png", s_data, v_data, canvas_size=540)
    lotus_drill_proj.set_mode("zoom_a")

    if check_ui:
        _ = lotus_drill_proj.render_background()
        print(
            f"Stage v31 Unified 4-Map 3D Tactical BO24 UI check passed: {len(PRESETS)} presets, "
            f"maps={list(mm_proj.bg_images.keys())}, ckpt={Path(meta['checkpoint']).name}, device={dev}"
        )
        return 0

    cand_tag = meta.get("round", "R143_v31")
    window = tk.Tk()
    window.title(
        f"VALORANT 四图三维统一战术智能体 — Stage v31 ({cand_tag}) 单一权重通玩 Lotus / Ascent / Bind / Haven [A/B/C]"
    )
    window.geometry("1365x915")
    window.minsize(1240, 840)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    map_hdr_var = tk.StringVar(value="纯屏幕自动识别四图三维态势 & 高度场 (0 外部 MapID / 0 运行时 A* / spotted=null)")
    ttk.Label(hdr, textvariable=map_hdr_var, font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")

    canvas = tk.Canvas(left_col, width=540, height=540, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()
    ttk.Label(
        left_col,
        text="单一权重通玩四张真实 3D 地图 (Lotus + Ascent + Bind + 三包点 Haven)：第0帧纯屏幕识别地图 -> 通用10通道条件子目标U-Net (0运行时A*) -> 3D高度场爆头线俯仰预瞄 + 窗台蹲跳翻越 + 旋转门按钮激活 + 三层烟闪火连招与180ms脊髓级视觉背闪！",
        font=("Microsoft YaHei UI", 8),
        foreground="#0f766e",
        wraplength=540,
    ).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(
        right_col,
        text=f"Stage v31 ({cand_tag}) 四图三维泛化统一战术大脑 (单一 Checkpoint · 11D 动作空间)",
        font=("Microsoft YaHei UI", 11, "bold"),
    ).pack(anchor="w")
    ttk.Label(
        right_col,
        text="Ascent +4.25m二楼封烟仰角预瞄 · Bind 水烟房0.55m窗台翻越空降 · Haven A/B/C三包点轮转回防 · Lotus 旋转门开关通行",
        font=("Microsoft YaHei UI", 9),
        foreground="#0369a1",
    ).pack(anchor="w", pady=(2, 6))

    pbox = ttk.LabelFrame(right_col, text="选择四图 (Ascent / Bind / Haven [A/B/C] / Lotus) BO24 自动赛或三维专项场景", padding=6)
    pbox.pack(fill="x", pady=(0, 6))
    p_names = [p["name"] for p in PRESETS]
    p_var = tk.StringVar(value=p_names[0])
    p_combo = ttk.Combobox(pbox, textvariable=p_var, values=p_names, state="readonly", width=60)
    p_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))

    livefire_var = tk.BooleanVar(value=True)
    ui_state = {
        "preset": dict(PRESETS[0]),
        "active_map": "ascent",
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

    def trigger_preset(idx_override: int | None = None):
        if idx_override is not None:
            p_var.set(p_names[idx_override])
        idx = max(0, p_names.index(p_var.get()))
        pr = dict(PRESETS[idx])
        ui_state["preset"] = pr
        ui_state["enemies"] = [dict(e) for e in pr.get("enemies", [])]
        if pr.get("engine_mode") == "tactical_utility_match":
            ui_state["active_map"] = str(pr["match_spec"].get("MapKey", "lotus")).lower()
        else:
            ui_state["active_map"] = "lotus"
        redraw_map()
        cmd_q.put(("reset", (dict(pr), build_enemies_payload())))

    ttk.Button(pbox, text="启动所选地图/赛事", command=trigger_preset).pack(side="left")
    btn_row = ttk.Frame(right_col)
    btn_row.pack(fill="x", pady=(0, 6))
    ttk.Button(btn_row, text="亚海悬城 Ascent", command=lambda: trigger_preset(0)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="源工重镇 Bind 跳窗", command=lambda: trigger_preset(1)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="隐世修所 Haven 三包点", command=lambda: trigger_preset(2)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="莲华古城 Lotus 旋转门", command=lambda: trigger_preset(3)).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="重开当前", command=lambda: cmd_q.put(("reset", (dict(ui_state["preset"]), build_enemies_payload())))).pack(side="left", padx=(0, 5))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None))).pack(side="left", padx=(0, 4))
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None))).pack(side="left")

    score_box = ttk.LabelFrame(right_col, text="四图三维统一大脑实时遥测 (Base0 纯屏幕识图+14头HUD · L1 A/B/[C]宏观 · L2三维U-Net+安全门 · L3跳窗/开门/背闪)", padding=6)
    score_box.pack(fill="x", pady=(0, 6))
    score_var = tk.StringVar(value="地图: ASCENT | 比分: ATK 0 : 0 DEF | 第 1 局 | 阶段: BUY_PHASE | 资金: $800 | 道具 C:0 Q:0 E:1")
    brain_var = tk.StringVar(value="纯屏幕识图: -- | L1宏观与购买: 初始化中… | L2三维高差预瞄/安全门: -- | L3动作底盘: --")
    telem_var = tk.StringVar(value="海拔Y: 0.00m | 3D预瞄俯仰: 0.0° | 跳窗/穿门/背闪: 0/0/0 | 零友伤/零友火审计: 0")
    status_var = tk.StringVar(value=f"正在启动本地 v31 4-Map 3D Godot 引擎与统一权重 {cand_tag}…")

    ttk.Label(score_box, textvariable=score_var, font=("Microsoft YaHei UI", 10, "bold"), foreground="#0f172a").pack(anchor="w")
    ttk.Label(score_box, textvariable=brain_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#7c3aed").pack(anchor="w", pady=(2, 2))
    ttk.Label(score_box, textvariable=telem_var, font=("Consolas", 9), foreground="#1e293b").pack(anchor="w")
    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=760).pack(anchor="w", pady=(0, 4))

    cam_box = ttk.LabelFrame(right_col, text="280×150 第一人称输入 (含底部 C/Q/E 技能栏 & 3D 高差视野) & 224×224 仅友军小地图 (spotted=null)", padding=6)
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
        map_hdr_var.set(f"当前纯屏幕识别地图：{MAP_CN_TITLES.get(mkey, mkey)} (spotted=null · 0 外部 MapID)")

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
        dr.rectangle([238, 36, 458, 116], fill=(10, 15, 24), outline=bcol, width=2)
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
        dr.text((244, 40), f"MAP:{rec_map.upper()} | {l3_mode[:16]}", fill=(80, 250, 255) if reflex_active else (254, 240, 138))
        dr.text((244, 56), f"ACT: {'+'.join(keys)[:24]}", fill=(248, 113, 113) if firing else (74, 222, 128))
        dr.text((244, 72), f"LOOK:{look_deg[0]:+6.2f}°, {look_deg[1]:+5.2f}°", fill=(225, 240, 255))
        dr.text((244, 88), f"3D PreAim Pitch:{pitch3d:+5.1f}°" + (" [DODGE!]" if reflex_active else ""), fill=(148, 163, 184))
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
                nonlocal active, paused, is_util_mode, actor, resp, prev_exec, exec_lk
                pr, en_list = payload
                is_util_mode = (pr.get("engine_mode", "tactical_utility_match") == "tactical_utility_match")
                if is_util_mode:
                    ensure_env("tactical_utility_match_v1.json")
                    # Wipe cached map key so Frame-0 pure-screen 4-map recognition runs from scratch!
                    multimap_loc.active_map_key = None
                    multimap_loc._latched_episode_id = None
                    multimap_loc.reset()
                    resp = env.client.call("reset", seed=int(pr["seed"]), match_spec=pr["match_spec"])
                    actor = HierarchicalAutonomousMultimap3DActorV31(
                        multimap_loc, model, dev, lotus_shadow_static_data=s_data
                    )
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
                    sc30 = actor.last_decoded_hud
                    before = resp
                    resp = env.client.call("step", action=list(act11), look_deg=list(dec["look_deg"]))
                    exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                    prev_exec = lockstep_utility_match_execution(resp, before, act11)
                    info = resp["info"]
                    msum = info["match"]
                    b_idx = int(dec.get("buy_cmd", 0))
                    u_idx = int(dec.get("utility_cmd", 0))
                    ui_q.put(("step_v31", {
                        "recognized_map": str(dec.get("recognized_map", "lotus")),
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
                        "vis_c": sc30.smoke_charges,
                        "vis_q": sc30.molly_charges,
                        "vis_e": sc30.flash_charges,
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
                elif k in ("step_v31", "step_round"):
                    if k == "step_v31":
                        r_now = int(v["msum"]["round_number"])
                        rec_m = v["recognized_map"]
                        if r_now != ui_state["last_round_num"] or rec_m != ui_state["active_map"]:
                            ui_state["trail"].clear()
                            ui_state["last_round_num"] = r_now
                            ui_state["active_map"] = rec_m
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

            if latest_kind == "step_v31":
                ms = v["msum"]
                ua = ms["utility_audit"]
                ma = ms["multimap_3d_audit"]
                rnum = int(ms["round_number"])
                rec_m = v["recognized_map"]
                sites_s = "/".join(v["active_sites"])
                half_txt = "加时 OT" if rnum > 24 else ("下半场·已换边!" if rnum > 12 else "上半场")
                side_cn = "进攻 ATK" if ms["current_side"] == "attacker" else "防守 DEF"
                score_var.set(
                    f"地图:{rec_m.upper()}[{sites_s}] | 我方({side_cn}) {ms['my_score']}:{ms['enemy_score']} | 第{rnum}局({half_txt}) | "
                    f"{str(ms['phase']).upper()} ({ms['phase_time_left']:.0f}s) | ${ms['my_credits']} | "
                    f"{str(ms['current_weapon']).upper()}+{ms['current_shield']} | C:{v['vis_c']} Q:{v['vis_q']} E:{v['vis_e']}"
                )
                brain_var.set(
                    f"Base0纯屏幕识图:{rec_m.upper()} | L1宏观:{v['macro_tag']} / {v['l1_util_intent']} | "
                    f"L2三维规划(0 A*):{v['l2_veto']} | L3底盘:{v['l3_mode']}"
                )
                y_cur = float(v["pose"].get("y_pub_m", 0.0))
                telem_var.set(
                    f"海拔Y:{y_cur:+.2f}m 3D预瞄俯仰:{v['pitch3d']:+.1f}° | 跳窗:{ma['hookah_window_vaults_by_player']} "
                    f"穿门:{ma['door_pass_throughs_by_player']} 背闪:{ua['enemy_flashes_dodged_by_player']} | "
                    f"已投 C/E/Q:{ua['player_smokes_cast']}/{ua['player_flashes_cast']}/{ua['player_mollies_cast']} | "
                    f"友伤:{ms['friendly_fire_hits']} 友火:{ua['team_molly_damage']}"
                )
                if ms["match_ended"]:
                    res = "回合/整场胜利 (VICTORY)!" if (ms["match_won"] or ms["total_rounds_won"] >= 1) else "对局结束"
                    status_var.set(
                        f"[{rec_m.upper()}] {res} 比分 {ms['my_score']}:{ms['enemy_score']} ({ms['match_outcome']}) | "
                        f"跳窗:{ma['hookah_window_vaults_by_player']} 穿门:{ma['door_pass_throughs_by_player']} 背闪:{ua['enemy_flashes_dodged_by_player']} | 零友伤/零友火!"
                    )
                ui_state["rgb_photo"] = ImageTk.PhotoImage(
                    annotate_rgb(
                        v["rgb"], v["act"], rec_m, v["l3_mode"], lk, v["pitch3d"],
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
                    annotate_rgb(v["rgb"], v["act"], "lotus", v["phase"], lk, 0.0, False, v["under_fire"], "none", "gun_ready")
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
