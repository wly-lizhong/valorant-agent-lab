"""Interactive Windows local preview for v23 (R133) Omnidirectional Gaze-Decoupled Tactical Footwork & Full-Lotus Navigation.

Upgrades over v22 preview:
- Uses `checkpoint-hierarchical-lotus-v23.pt` (`HierarchicalDirectActorV23` + `LookSpec` dual-intent conditioning):
  1. Visualizes live 8-directional WASD keycap highlights (`W`, `A`, `S`, `D`, `WA`, `WD`, `SA`, `SD`, `Shift 静步`) + yaw bar.
  2. Visualizes decoupled tactical gaze ray (amber pre-aim / gaze anchor ray on tactical map!) separate from cyan body heading & magenta 3-scale movement subgoals.
  3. Supports interactive tactical gaze modes right on the minimap:
     - `自动战术预瞄 (auto)`: straight sprint, automatic corner exit pre-aim + lateral peek (`A/D/WA/WD`), and `<=2.5m` no-spin cover micro-shift!
     - `锁定架枪观察点 (hold_point)`: Middle-click (or Shift + Left-click) anywhere on the map to pin a crimson/amber threat crosshair anchor — character locks crosshair on that threat point while walking sideways/diagonally/backward (`W/A/S/D`) to any Left-clicked destination!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTk

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_DIR = Path(os.environ.get("VALAB_PREVIEW_DIR", str(REPO_ROOT / "runs" / "local-r130-preview")))
WORKTREE = REPO_ROOT if (REPO_ROOT / "nav-assets").exists() else (REPO_ROOT / "runs" / "nav-minimap-20261206" / "worktree")
PY_OVERLAY = PREVIEW_DIR / "py-overlay"

sys.path[:0] = [str(REPO_ROOT / "src"), str(PREVIEW_DIR), str(WORKTREE / "src"), str(PY_OVERLAY)]

CKPT_PATH = PREVIEW_DIR / "checkpoint-hierarchical-lotus-v23.pt"
META_PATH = PREVIEW_DIR / "fit_v23_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME = "lotus-full-ground"

YAW_BINS_DEG = (-12.0, -4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 4.0, 12.0)
FWD_LABELS = {0: "松开", 1: "前进(W)", 2: "后退(S)"}
STRAFE_LABELS = {0: "无横移", 1: "左横移(A)", 2: "右横移(D)"}
MODE_LABELS = {0: "奔跑", 1: "静步(Shift)", 2: "下蹲(Ctrl)"}
POSTURE_CN = {
    "cruise_sprint": "直道全向巡航",
    "corner_peek_preaim": "拐角出口预瞄横拉",
    "hold_angle_omnidirectional": "锁定架枪全向步法",
}

LANDMARKS = [
    ("A 根部", (-17.80, 30.40)),
    ("A 通道转角", (-13.00, 21.00)),
    ("A 入口", (-13.20, 11.60)),
    ("A 碎石侧道", (-6.00, 23.60)),
    ("A 树屋", (0.40, 14.40)),
    ("A 铁皮屋", (-4.60, 2.20)),
    ("A 包点", (1.80, 2.20)),
    ("A 后包点", (1.40, -3.60)),
    ("A 楼梯口", (-17.60, -1.60)),
    ("A-B 连接厅", (-28.00, 13.40)),
    ("B 包点入口", (-48.00, 18.00)),
    ("B 主道", (-56.00, 28.40)),
    ("攻方出生东", (-25.60, 45.20)),
    ("攻方出生中", (-42.00, 53.20)),
    ("C 大厅侧", (-57.80, 38.00)),
]

PRESETS = [
    {
        "name": "【NAV-07 架枪横拉绕箱】准星死锁 A 入口威胁点，脚下 A/D/S 全向绕过包点方箱",
        "start": [1.40, 0.0, 3.20],
        "yaw": -105.0,
        "goal": [-2.40, 2.20],
        "look_spec": {"mode": "hold_point", "look_at_xz": [-13.20, 11.60]},
        "seed": 638901,
        "events": [],
    },
    {
        "name": "【NAV-07 架枪倒退撤离】准星架死 A 包点正面，全程按 S/SA/SD 倒退撤回 A 入口",
        "start": [-3.60, 0.0, 6.20],
        "yaw": 62.0,
        "goal": [-13.20, 11.60],
        "look_spec": {"mode": "hold_point", "look_at_xz": [1.80, 2.20]},
        "seed": 638911,
        "events": [],
    },
    {
        "name": "【自动拐角预瞄横拉】A 后包点隔薄横墙 -> 提前预瞄出口方向并横移切角",
        "start": [1.80, 0.0, -6.80],
        "yaw": 0.0,
        "goal": [1.80, -11.80],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "seed": 638903,
        "events": [],
    },
    {
        "name": "【近距掩体微调不扭头】面向北方架枪，向身后 1.8m 直接按 S 静步退回掩体",
        "start": [1.80, 0.0, 0.40],
        "yaw": 0.0,
        "goal": [1.80, 2.20],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "seed": 638921,
        "events": [],
    },
    {
        "name": "【背向 180° 即刻起步】背对目标无需原地空转，第 1 拍即按 S->SD->D->WD->W 丝滑起跑",
        "start": [-13.20, 0.0, 11.60],
        "yaw": -75.0,
        "goal": [0.40, 14.40],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "seed": 627501,
        "events": [],
    },
    {
        "name": "【跨全图 60m+ 连续导航】B 主道 -> 连接厅 -> A 区 -> A 树屋",
        "start": [-56.00, -0.95, 28.40],
        "yaw": 90.0,
        "goal": [0.40, 14.40],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "seed": 627502,
        "events": [],
    },
]

VIEWPORTS = {
    "full_lotus": (-69.0, 11.0, -21.0, 73.0),
    "zoom_a": (-24.0, 10.0, -16.0, 34.0),
    "zoom_bc": (-68.0, -16.0, 4.0, 66.0),
}
VIEW_LABELS = [
    ("full_lotus", "全图总览 (A+B+出生点)"),
    ("zoom_a", "放大: A区+树屋+后包点"),
    ("zoom_bc", "放大: B区+连接厅+出生点"),
]


def expected_ckpt_sha() -> str | None:
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text(encoding="utf-8")).get("checkpoint_sha256")
        except Exception:
            return None
    return None


def format_wasd_combo(act: tuple[int, ...]) -> str:
    keys = []
    if act[0] == 1:
        keys.append("W")
    elif act[0] == 2:
        keys.append("S")
    if act[1] == 1:
        keys.append("A")
    elif act[1] == 2:
        keys.append("D")
    combo = "+".join(keys) if keys else "静止"
    mod = MODE_LABELS.get(act[2], str(act[2]))
    dyaw = YAW_BINS_DEG[act[3]] if 0 <= act[3] < len(YAW_BINS_DEG) else 0.0
    yaw_txt = "直视(0°)" if dyaw == 0 else (f"左转({dyaw:+.2f}°)" if dyaw < 0 else f"右转(+{dyaw:.2f}°)")
    return f"[{combo}] · {mod} · {yaw_txt}"


def cleanup_old_runtime(runtime_root: Path) -> None:
    runtime_root.mkdir(parents=True, exist_ok=True)
    for child in runtime_root.glob("engine-*"):
        try:
            shutil.rmtree(child)
        except OSError:
            pass


class FullLotusMapProjector:
    def __init__(self, atlas_path: Path, static_grid, visible_grid, canvas_size: int = 560):
        from valorant_lab.navigation.localization import METRES_PER_TEXEL, ORIGIN

        self.origin_tex = ORIGIN.copy()
        self.m_per_tex = METRES_PER_TEXEL
        self.static_grid = static_grid
        self.visible_grid = visible_grid
        self.canvas_size = canvas_size
        self.raw_rgba = Image.open(atlas_path).convert("RGBA")
        self.mode = "zoom_a"
        self._build_view()

    def is_valid_point(self, x: float, z: float) -> bool:
        pt = [float(x), float(z)]
        return bool(self.static_grid.contains(pt) and self.visible_grid.contains(pt))

    def is_valid_start(self, x: float, z: float) -> bool:
        pt = [float(x), float(z)]
        return bool(self.visible_grid.contains(pt))

    def snap_start_if_near(self, x: float, z: float, max_snap_m: float = 1.1) -> tuple[float, float] | None:
        if self.is_valid_start(x, z):
            return float(x), float(z)
        vis = self.visible_grid
        zy = np.argwhere(vis.free)
        pts = vis.origin + zy[:, ::-1] * vis.spacing
        dists = np.linalg.norm(pts - np.array([x, z]), axis=1)
        idx = int(np.argmin(dists))
        if float(dists[idx]) <= max_snap_m:
            cand = pts[idx]
            return float(cand[0]), float(cand[1])
        return None

    def snap_if_near(self, x: float, z: float, max_snap_m: float = 1.1) -> tuple[float, float] | None:
        if self.is_valid_point(x, z):
            return float(x), float(z)
        st = self.static_grid
        zy = np.argwhere(st.free)
        pts = st.origin + zy[:, ::-1] * st.spacing
        dists = np.linalg.norm(pts - np.array([x, z]), axis=1)
        idx = int(np.argmin(dists))
        if float(dists[idx]) <= max_snap_m:
            cand = pts[idx]
            if self.is_valid_point(float(cand[0]), float(cand[1])):
                return float(cand[0]), float(cand[1])
        return None

    def surface_y(self, x: float, z: float) -> float:
        st = self.static_grid
        if st.heights is None:
            return 0.0
        ix, iz = np.rint((np.array([x, z]) - st.origin) / st.spacing).astype(int)
        if 0 <= iz < st.heights.shape[0] and 0 <= ix < st.heights.shape[1]:
            h = float(st.heights[iz, ix])
            return h if (math.isfinite(h) and h > -50.0) else 0.0
        return 0.0

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._build_view()

    def _build_view(self) -> None:
        x0, x1, z0, z1 = VIEWPORTS[self.mode]
        span = max(x1 - x0, z1 - z0)
        cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        self.wx0, self.wx1 = cx - 0.5 * span, cx + 0.5 * span
        self.wz0, self.wz1 = cz - 0.5 * span, cz + 0.5 * span

        W = self.canvas_size
        bg = Image.new("RGBA", (W, W), (10, 15, 22, 255))
        tx0 = self.wx0 / self.m_per_tex + self.origin_tex[0]
        tx1 = self.wx1 / self.m_per_tex + self.origin_tex[0]
        ty0 = self.wz0 / self.m_per_tex + self.origin_tex[1]
        ty1 = self.wz1 / self.m_per_tex + self.origin_tex[1]

        cropped = self.raw_rgba.crop((int(round(tx0)), int(round(ty0)), int(round(tx1)), int(round(ty1))))
        resized = cropped.resize((W, W), Image.Resampling.BILINEAR)
        composed = Image.alpha_composite(bg, resized)

        xs = np.linspace(self.wx0, self.wx1, W)
        zs = np.linspace(self.wz0, self.wz1, W)
        gx, gz = np.meshgrid(xs, zs)
        st = self.static_grid
        vis = self.visible_grid
        ix = np.rint((gx - st.origin[0]) / st.spacing).astype(int)
        iz = np.rint((gz - st.origin[1]) / st.spacing).astype(int)
        in_grid = (iz >= 0) & (iz < st.free.shape[0]) & (ix >= 0) & (ix < st.free.shape[1])
        walkable = np.zeros((W, W), dtype=bool)
        walkable[in_grid] = st.free[iz[in_grid], ix[in_grid]]

        vix = np.rint((gx - vis.origin[0]) / vis.spacing).astype(int)
        viz = np.rint((gz - vis.origin[1]) / vis.spacing).astype(int)
        in_vgrid = (viz >= 0) & (viz < vis.free.shape[0]) & (vix >= 0) & (vix < vis.free.shape[1])
        wall_margin = np.zeros((W, W), dtype=bool)
        wall_margin[in_vgrid] = vis.free[viz[in_vgrid], vix[in_vgrid]]
        wall_margin &= ~walkable

        overlay_arr = np.zeros((W, W, 4), dtype=np.uint8)
        overlay_arr[walkable] = [16, 185, 129, 88]
        overlay_arr[wall_margin] = [56, 189, 248, 54]
        composed = Image.alpha_composite(composed, Image.fromarray(overlay_arr, mode="RGBA"))

        draw = ImageDraw.Draw(composed)
        step_m = 10 if span > 60 else 5
        for gm in range(int(math.ceil(self.wx0 / step_m)) * step_m, int(math.floor(self.wx1 / step_m)) * step_m + 1, step_m):
            px, _ = self.world_to_canvas(gm, self.wz0)
            draw.line([(px, 0), (px, W)], fill=(255, 255, 255, 22), width=1)
        for gm in range(int(math.ceil(self.wz0 / step_m)) * step_m, int(math.floor(self.wz1 / step_m)) * step_m + 1, step_m):
            _, py = self.world_to_canvas(self.wx0, gm)
            draw.line([(0, py), (W, py)], fill=(255, 255, 255, 22), width=1)

        self.base_image = composed.convert("RGB")

    def world_to_canvas(self, x: float, z: float) -> tuple[float, float]:
        u = (x - self.wx0) / (self.wx1 - self.wx0) * self.canvas_size
        v = (z - self.wz0) / (self.wz1 - self.wz0) * self.canvas_size
        return u, v

    def canvas_to_world(self, u: float, v: float) -> tuple[float, float]:
        x = self.wx0 + (u / self.canvas_size) * (self.wx1 - self.wx0)
        z = self.wz0 + (v / self.canvas_size) * (self.wz1 - self.wz0)
        return float(x), float(z)


def run_smoke_step() -> int:
    import cv2
    import torch
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import NOOP, lockstep_execution, public_from_response
    from valorant_lab.navigation.planning import StaticAccessibility
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from hierarchical_v23 import HierarchicalDirectActorV23, LookSpec, load_hierarchical_v23_policy

    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    runtime_root = PREVIEW_DIR / "runtime"
    cleanup_old_runtime(runtime_root)
    os.environ["VALAB_RUN_ROOT"] = str(runtime_root)
    os.environ["VALORANT_LAB_SEQUENCE_PIPELINE"] = "1"

    static_grid = StaticAccessibility(json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8")))
    visible_grid = StaticAccessibility(json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8")))
    model = load_hierarchical_v23_policy(CKPT_PATH, expected_ckpt_sha(), "cpu")
    preset = PRESETS[0]  # NAV-07 decoupled gaze-hold box detour!

    with ValorantNavigationEnv(WORKTREE / "configs/navigation_preview_v1.json", root=WORKTREE, timeout=30) as env:
        response = env.client.call("reset", seed=preset["seed"], nav_spawn=preset["start"], nav_yaw=preset["yaw"])
        goal = GoalSpec(preset["goal"][0], preset["goal"][1], LAYER_NAME, MAP_ART_SHA, 1).validate_supported(
            map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
        )
        task = NavigationTask(response["nav"]["episode_id"], goal)
        loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
        loc.static_region = visible_grid
        loc.static_layer = LAYER_NAME
        ls = LookSpec(mode="hold_point", look_at_xz=tuple(preset["look_spec"]["look_at_xz"]))
        actor = HierarchicalDirectActorV23(loc, task, model, "cpu", look_spec=ls)
        previous = NOOP
        acts = []
        gaze_errs = []
        step_ms = []
        for _ in range(18):
            t0 = time.perf_counter()
            obs = public_from_response(response, previous)
            action, decision = actor.decide(obs)
            pose = decision["pose"]
            assert pose["valid"], f"Localization invalid: {pose}"
            acts.append((action[0], action[1], action[3]))
            gaze_errs.append(round(float(decision["gaze_error_deg"]), 2))
            before = response
            response = env.client.call("step", action=list(action))
            previous = lockstep_execution(response, before, action)
            step_ms.append(round((time.perf_counter() - t0) * 1000, 1))
        has_non_w = any(a[0] == 2 or a[1] != 0 for a in acts)
        print(json.dumps({
            "status": "v23_smoke_ok",
            "preset": preset["name"],
            "model_schema": model.schema,
            "has_omnidirectional_non_w": has_non_w,
            "mean_gaze_err_deg": round(float(np.mean(gaze_errs[3:])), 2),
            "sample_actions": acts[:10],
            "median_step_ms": float(np.median(step_ms[1:])),
        }, ensure_ascii=False, indent=2))
    return 0


def launch_gui(*, check_ui: bool = False) -> int:
    import tkinter as tk
    from tkinter import ttk
    import cv2
    import torch
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import NOOP, lockstep_execution, public_from_response
    from valorant_lab.navigation.planning import StaticAccessibility
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from hierarchical_v23 import HierarchicalDirectActorV23, LookSpec, load_hierarchical_v23_policy

    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    runtime_root = PREVIEW_DIR / "runtime"
    cleanup_old_runtime(runtime_root)
    os.environ["VALAB_RUN_ROOT"] = str(runtime_root)
    os.environ["VALORANT_LAB_SEQUENCE_PIPELINE"] = "1"

    static_grid = StaticAccessibility(json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8")))
    visible_grid = StaticAccessibility(json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8")))
    model = load_hierarchical_v23_policy(CKPT_PATH, expected_ckpt_sha(), "cpu")
    projector = FullLotusMapProjector(WORKTREE / "nav-assets/lotus.png", static_grid, visible_grid, canvas_size=560)

    window = tk.Tk()
    window.title("VALORANT Agent Lab · v23 视移解耦全向战术步法与莲华古城全图纯学习导航 (W/A/S/D 八向 + 拐角预瞄 + 架枪走位)")
    window.geometry("1180x765")
    window.minsize(1120, 720)
    if check_ui:
        window.withdraw()

    style = ttk.Style(window)
    try:
        style.theme_use("vista")
    except tk.TclError:
        pass

    outer = ttk.Frame(window, padding=12)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 14))

    map_header = ttk.Frame(left_col)
    map_header.pack(fill="x", pady=(0, 6))
    ttk.Label(map_header, text="莲华古城全图 (2,012m²) 视移解耦战术面板", font=("Microsoft YaHei UI", 12, "bold")).pack(side="left")

    view_frame = ttk.Frame(map_header)
    view_frame.pack(side="right")
    for v_key, v_lbl in VIEW_LABELS:
        ttk.Button(view_frame, text=v_lbl, command=lambda k=v_key: (projector.set_mode(k), redraw_map())).pack(side="left", padx=2)

    canvas = tk.Canvas(left_col, width=560, height=560, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()

    hover_var = tk.StringVar(
        value="左键 = 设移动终点 G  |  Shift+左键(或鼠标中键) = 钉住架枪观察点 L (准星锁死该点、脚下 A/D/S 全向走位!)  |  右键 = 设新起点 S"
    )
    ttk.Label(left_col, textvariable=hover_var, font=("Microsoft YaHei UI", 9), foreground="#0f766e", wraplength=560).pack(anchor="w", pady=(6, 2))
    legend_text = "图例：橙色准星线=目标视线/拐角预瞄方向 | 亮粉菱形=1.5m外摆点 | 红环(G)=移动终点 | 青箭头+黄线=自定位与实走轨迹"
    ttk.Label(left_col, text=legend_text, font=("Microsoft YaHei UI", 8), foreground="#475569", wraplength=560).pack(anchor="w")

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)

    ttk.Label(right_col, text="v23 视移解耦全向战术步法底盘 (W/A/S/D/WA/WD/SA/SD + LookSpec)", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
    ttk.Label(
        right_col,
        text="100% 神经网络独立推理 · 自动拐角预瞄横拉 · 支持锁定架枪点全向横移/倒退 · 近距微调不乱甩头",
        font=("Microsoft YaHei UI", 9),
        foreground="#0369a1",
    ).pack(anchor="w", pady=(2, 8))

    preset_box = ttk.LabelFrame(right_col, text="NAV-07 架枪解耦、拐角预瞄横拉与背向即刻起步代表场景", padding=8)
    preset_box.pack(fill="x", pady=(0, 8))
    preset_names = [p["name"] for p in PRESETS]
    preset_var = tk.StringVar(value=preset_names[0])
    preset_combo = ttk.Combobox(preset_box, textvariable=preset_var, values=preset_names, state="readonly", width=50)
    preset_combo.pack(side="left", fill="x", expand=True, padx=(0, 8))

    pending_new_start = [False]
    two_point_var = tk.BooleanVar(value=True)
    look_mode_var = tk.StringVar(value="hold_point")

    ctrl_box = ttk.LabelFrame(right_col, text="战术视线模式 (LookSpec) 与双点直达控制", padding=8)
    ctrl_box.pack(fill="x", pady=(0, 8))

    mode_row = ttk.Frame(ctrl_box)
    mode_row.pack(fill="x", pady=(0, 6))
    ttk.Label(mode_row, text="准星视线模式:", font=("Microsoft YaHei UI", 9, "bold")).pack(side="left", padx=(0, 6))

    ui_state = {
        "start_xz": [PRESETS[0]["start"][0], PRESETS[0]["start"][2]],
        "start_yaw": PRESETS[0]["yaw"],
        "goal_xz": [PRESETS[0]["goal"][0], PRESETS[0]["goal"][1]],
        "look_mode": PRESETS[0]["look_spec"]["mode"],
        "look_at_xz": list(PRESETS[0]["look_spec"]["look_at_xz"]) if PRESETS[0]["look_spec"]["look_at_xz"] else [-13.20, 11.60],
        "look_rev": 1,
        "pose": None,
        "look_target": None,
        "posture": "hold_angle_omnidirectional",
        "gaze_err": 0.0,
        "subgoal_step": None,
        "subgoal_near": None,
        "subgoal_mid": None,
        "trail": [],
        "right_drag_origin": None,
        "bg_photo": None,
        "cam_rgb_photo": None,
        "cam_mm_photo": None,
        "last_act": (0, 0, 0, 4),
    }

    cmd_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    def apply_look_mode_from_radio():
        m = look_mode_var.get()
        ui_state["look_mode"] = m
        ui_state["look_rev"] += 1
        cmd_q.put(("change_look", {
            "mode": m,
            "look_at_xz": list(ui_state["look_at_xz"]) if m == "hold_point" else None,
            "revision": ui_state["look_rev"],
        }))
        redraw_map()

    ttk.Radiobutton(mode_row, text="自动战术预瞄 (直道巡航 + 拐角横拉 + 近距不扭头)", value="auto", variable=look_mode_var, command=apply_look_mode_from_radio).pack(side="left", padx=4)
    ttk.Radiobutton(mode_row, text="锁定架枪观察点 L (Shift+左键改架枪点)", value="hold_point", variable=look_mode_var, command=apply_look_mode_from_radio).pack(side="left", padx=4)

    ttk.Checkbutton(
        ctrl_box,
        text="右键设新起点后，下一次左键点任意终点立即传送出发（双点测试模式）",
        variable=two_point_var,
    ).pack(anchor="w", pady=(0, 6))

    btn_row = ttk.Frame(ctrl_box)
    btn_row.pack(fill="x")

    tele_box = ttk.LabelFrame(right_col, text="实时八向步法按键高亮、视线误差与子目标遥测", padding=8)
    tele_box.pack(fill="x", pady=(0, 8))

    status_var = tk.StringVar(value="就绪：默认已载入【NAV-07 架枪横拉绕箱】场景，点“载入预设并开走”即可观看准星架死 A 入口、脚下横移绕箱！")
    pose_var = tk.StringVar(value="像素自定位: --  |  机身朝向: --  |  视线偏差: --  |  距终点: --")
    posture_var = tk.StringVar(value="当前战术姿态: --  |  q_step(1.5m)=--")
    action_var = tk.StringVar(value="八向键盘与鼠标输出: --")
    perf_var = tk.StringVar(value="步数 / 模拟时间: 0 步 (0.00s)  |  CPU 推理耗时: --")

    ttk.Label(tele_box, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), wraplength=540, foreground="#1e293b").pack(anchor="w", pady=(0, 4))

    # Visual live WASD keycap strip in GUI!
    key_canvas = tk.Canvas(tele_box, width=520, height=34, bg="#0f172a", highlightthickness=1, highlightbackground="#334155")
    key_canvas.pack(anchor="w", pady=(2, 4))

    ttk.Label(tele_box, textvariable=pose_var, font=("Consolas", 9)).pack(anchor="w", pady=1)
    ttk.Label(tele_box, textvariable=posture_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309").pack(anchor="w", pady=1)
    ttk.Label(tele_box, textvariable=action_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#0f766e").pack(anchor="w", pady=1)
    ttk.Label(tele_box, textvariable=perf_var, font=("Consolas", 9), foreground="#64748b").pack(anchor="w", pady=1)

    cam_box = ttk.LabelFrame(right_col, text="模型实时消费的公开视觉输入（左: 280×150 第一人称画面 | 右: 北向 HUD 小地图）", padding=6)
    cam_box.pack(fill="both", expand=True)
    cam_canvas = tk.Canvas(cam_box, width=446, height=156, bg="#0f172a", highlightthickness=0)
    cam_canvas.pack(anchor="center")

    def draw_key_strip(act):
        key_canvas.delete("all")
        items = [
            ("W 前进", act[0] == 1, "#10b981", 8, 64),
            ("A 左移", act[1] == 1, "#38bdf8", 78, 64),
            ("S 后退", act[0] == 2, "#f59e0b", 148, 64),
            ("D 右移", act[1] == 2, "#38bdf8", 218, 64),
            ("Shift 静步", act[2] == 1, "#a855f7", 288, 82),
        ]
        for lbl, on, col, x0, w in items:
            bg = col if on else "#1e293b"
            fg = "#090d16" if on else "#94a3b8"
            key_canvas.create_rectangle(x0, 5, x0 + w, 29, fill=bg, outline="#e2e8f0" if on else "#475569")
            key_canvas.create_text(x0 + w / 2, 17, text=lbl, fill=fg, font=("Microsoft YaHei UI", 8, "bold"))
        dyaw = YAW_BINS_DEG[act[3]] if 0 <= act[3] < len(YAW_BINS_DEG) else 0.0
        cx, cy, hw = 445, 17, 60
        key_canvas.create_line(cx - hw, cy, cx + hw, cy, fill="#475569", width=3)
        kx = cx + max(-1.0, min(1.0, dyaw / 12.0)) * hw
        key_canvas.create_line(cx, cy, kx, cy, fill="#38bdf8", width=3)
        key_canvas.create_oval(kx - 4, cy - 4, kx + 4, cy + 4, fill="#f8fafc", outline="#0284c7", width=2)

    draw_key_strip((0, 0, 0, 4))

    def redraw_map():
        canvas.delete("all")
        ui_state["bg_photo"] = ImageTk.PhotoImage(projector.base_image)
        canvas.create_image(0, 0, image=ui_state["bg_photo"], anchor="nw")

        for lm_name, (nx, nz) in LANDMARKS:
            u, v = projector.world_to_canvas(nx, nz)
            if 4 <= u <= 556 and 4 <= v <= 556:
                canvas.create_oval(u - 2.5, v - 2.5, u + 2.5, v + 2.5, fill="#e2e8f0", outline="#0f172a")
                canvas.create_text(u + 5, v - 6, text=lm_name, fill="#f8fafc", anchor="w", font=("Microsoft YaHei UI", 8, "bold"))

        trail = ui_state["trail"]
        if len(trail) >= 2:
            coords = []
            for tx, tz in trail[-500:]:
                u, v = projector.world_to_canvas(tx, tz)
                coords.extend([u, v])
            canvas.create_line(*coords, fill="#facc15", width=2)

        pose = ui_state["pose"]
        qs = ui_state["subgoal_step"]
        qn = ui_state["subgoal_near"]
        qm = ui_state["subgoal_mid"]
        lt = ui_state["look_target"]

        # Draw pinned threat anchor L if in hold_point mode
        if ui_state["look_mode"] == "hold_point" and ui_state["look_at_xz"] is not None:
            lx, lz = ui_state["look_at_xz"]
            lu, lv = projector.world_to_canvas(lx, lz)
            canvas.create_oval(lu - 9, lv - 9, lu + 9, lv + 9, outline="#f59e0b", width=2)
            canvas.create_line(lu - 12, lv, lu + 12, lv, fill="#fbbf24", width=1.5)
            canvas.create_line(lu, lv - 12, lu, lv + 12, fill="#fbbf24", width=1.5)
            canvas.create_text(lu, lv - 15, text="架枪点 L", fill="#fde68a", font=("Microsoft YaHei UI", 8, "bold"))

        if pose and pose.get("valid"):
            pu, pv = projector.world_to_canvas(pose["x"], pose["z"])
            if lt is not None:
                ltu, ltv = projector.world_to_canvas(lt[0], lt[1])
                canvas.create_line(pu, pv, ltu, ltv, fill="#f59e0b", dash=(4, 2), width=2)
            if qs is not None:
                qsu, qsv = projector.world_to_canvas(qs[0], qs[1])
                pts_line = [pu, pv, qsu, qsv]
                if qn is not None:
                    qnu, qnv = projector.world_to_canvas(qn[0], qn[1])
                    pts_line.extend([qnu, qnv])
                if qm is not None:
                    qmu, qmv = projector.world_to_canvas(qm[0], qm[1])
                    pts_line.extend([qmu, qmv])
                    canvas.create_oval(qmu - 3.5, qmv - 3.5, qmu + 3.5, qmv + 3.5, fill="#a855f7", outline="#faf5ff")
                canvas.create_line(*pts_line, fill="#d946ef", dash=(3, 2), width=2)
                if qn is not None:
                    canvas.create_oval(qnu - 4, qnv - 4, qnu + 4, qnv + 4, fill="#c084fc", outline="#faf5ff")
                canvas.create_polygon([qsu, qsv - 6, qsu + 6, qsv, qsu, qsv + 6, qsu - 6, qsv], fill="#f472b6", outline="#fdf2f8", width=1.5)

        sx, sz = ui_state["start_xz"]
        su, sv = projector.world_to_canvas(sx, sz)
        syaw_rad = math.radians(ui_state["start_yaw"])
        canvas.create_line(su, sv, su + math.sin(syaw_rad) * 16.0, sv - math.cos(syaw_rad) * 16.0, fill="#38bdf8", width=2, arrow=tk.LAST)
        canvas.create_oval(su - 5.5, sv - 5.5, su + 5.5, sv + 5.5, fill="#0284c7", outline="#e0f2fe", width=2)
        canvas.create_text(su, sv - 11, text="起点 S", fill="#7dd3fc", font=("Microsoft YaHei UI", 8, "bold"))

        gx, gz = ui_state["goal_xz"]
        gu, gv = projector.world_to_canvas(gx, gz)
        canvas.create_oval(gu - 9, gv - 9, gu + 9, gv + 9, outline="#fb7185", width=2)
        canvas.create_oval(gu - 4, gv - 4, gu + 4, gv + 4, fill="#f43f5e", outline="#fff1f2", width=1.5)
        canvas.create_text(gu, gv - 14, text="终点 G", fill="#fda4af", font=("Microsoft YaHei UI", 8, "bold"))

        if pose and pose.get("valid"):
            pu, pv = projector.world_to_canvas(pose["x"], pose["z"])
            yr = math.radians(pose["yaw"])
            dx, dy = math.sin(yr), -math.cos(yr)
            px_n, py_n = -dy, dx
            tip = (pu + dx * 11, pv + dy * 11)
            lw = (pu - dx * 6 + px_n * 6, pv - dy * 6 + py_n * 6)
            rw = (pu - dx * 6 - px_n * 6, pv - dy * 6 - py_n * 6)
            canvas.create_polygon([tip[0], tip[1], lw[0], lw[1], rw[0], rw[1]], fill="#38bdf8", outline="#0f172a", width=1.5)

    def engine_worker():
        env = None
        try:
            first_cmd = cmd_q.get()
            if first_cmd[0] == "quit":
                return
            ui_q.put(("status", "正在启动本地 Godot 3D 莲华古城引擎与 v23 全向战术导航模型…"))
            env = ValorantNavigationEnv(WORKTREE / "configs/navigation_preview_v1.json", root=WORKTREE, timeout=30)
            loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
            loc.static_region = visible_grid
            loc.static_layer = LAYER_NAME

            active = False
            paused = False
            task = None
            actor = None
            response = None
            previous = NOOP
            step_idx = 0
            notified_state = None
            scripted_events = {}

            def make_look_spec(ls_dict):
                m = ls_dict.get("mode", "auto")
                pt = tuple(ls_dict["look_at_xz"]) if ls_dict.get("look_at_xz") is not None else None
                return LookSpec(mode=m, look_at_xz=pt, target_yaw_deg=ls_dict.get("target_yaw_deg"), revision=int(ls_dict.get("revision", 1)))

            def do_reset(spec):
                nonlocal active, paused, task, actor, response, previous, step_idx, notified_state, scripted_events
                sx, sz = spec["start_xz"]
                sy = projector.surface_y(sx, sz)
                syaw = spec["start_yaw"]
                gx, gz = spec["goal_xz"]
                seed = spec.get("seed", 638901)
                ls_obj = make_look_spec(spec.get("look_spec", {"mode": ui_state["look_mode"], "look_at_xz": ui_state["look_at_xz"], "revision": ui_state["look_rev"]}))
                response = env.client.call("reset", seed=seed, nav_spawn=[sx, sy, sz], nav_yaw=syaw)
                goal = GoalSpec(float(gx), float(gz), LAYER_NAME, MAP_ART_SHA, 1).validate_supported(
                    map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
                )
                task = NavigationTask(response["nav"]["episode_id"], goal)
                actor = HierarchicalDirectActorV23(loc, task, model, "cpu", look_spec=ls_obj)
                previous = NOOP
                step_idx = 0
                paused = False
                active = True
                notified_state = None
                scripted_events = {int(e["step"]): e for e in spec.get("events", [])}
                ui_q.put(("episode_reset", {"start_xz": [sx, sz], "start_yaw": syaw, "goal_xz": [gx, gz]}))
                ui_q.put(("status", f"v23 全向导航中：({sx:.1f}, {sz:.1f}) -> ({gx:.1f}, {gz:.1f}) | 视线模式: {ls_obj.mode}"))

            def do_change_goal(gx: float, gz: float, label_prefix: str = "已无缝切换终点"):
                nonlocal previous, response, paused, notified_state
                if not active or task is None or actor is None or response is None:
                    do_reset({
                        "start_xz": ui_state["start_xz"],
                        "start_yaw": ui_state["start_yaw"],
                        "goal_xz": [gx, gz],
                    })
                    return
                before = response
                response = env.client.call("step", action=list(NOOP))
                previous = lockstep_execution(response, before, NOOP)
                new_goal = GoalSpec(float(gx), float(gz), LAYER_NAME, MAP_ART_SHA, task.goal.revision + 1).validate_supported(
                    map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
                )
                task.replace_goal(new_goal)
                actor.reason = ""
                actor.invalid = 0.0
                paused = False
                notified_state = None
                ui_q.put(("goal_updated", [float(gx), float(gz)]))
                ui_q.put(("status", f"{label_prefix} -> ({gx:.1f}, {gz:.1f}) [rev={new_goal.revision}]，八向步法与视线意图实时更新！"))

            c0, p0 = first_cmd
            if c0 == "reset_episode":
                do_reset(p0)
            elif c0 == "change_goal":
                do_change_goal(p0[0], p0[1])

            while not stop_event.is_set():
                idle_wait = (not active) or paused or (task is not None and task.state in ("arrived", "failed", "cancelled"))
                try:
                    cmd, payload = cmd_q.get(timeout=0.05 if idle_wait else 0.0005)
                except queue.Empty:
                    cmd, payload = None, None

                if cmd == "quit":
                    break
                elif cmd == "reset_episode":
                    do_reset(payload)
                    continue
                elif cmd == "change_goal":
                    do_change_goal(payload[0], payload[1])
                    continue
                elif cmd == "change_look" and actor is not None:
                    actor.set_look_spec(make_look_spec(payload))
                    ui_q.put(("status", f"已实时切换准星视线意图 -> {payload.get('mode')}"))
                    continue
                elif cmd == "pause" and active and task is not None and not paused:
                    before = response
                    response = env.client.call("step", action=list(NOOP))
                    previous = lockstep_execution(response, before, NOOP)
                    paused = True
                    ui_q.put(("status", "已暂停并释放按键；点“继续”或左键点小地图新终点即可恢复。"))
                    continue
                elif cmd == "resume" and active and task is not None and paused:
                    before = response
                    response = env.client.call("step", action=list(NOOP))
                    previous = lockstep_execution(response, before, NOOP)
                    paused = False
                    ui_q.put(("status", "继续 v23 全向战术导航…"))
                    continue
                elif cmd == "stop" and active and response is not None:
                    before = response
                    response = env.client.call("step", action=list(NOOP))
                    previous = lockstep_execution(response, before, NOOP)
                    paused = True
                    ui_q.put(("status", "已停止移动；左键点任意位置继续走，或 Shift+左键改架枪观察点。"))
                    continue

                if idle_wait:
                    continue

                ev = scripted_events.pop(step_idx, None)
                if ev is not None:
                    if ev["kind"] == "pause":
                        before = response
                        response = env.client.call("step", action=list(NOOP))
                        previous = lockstep_execution(response, before, NOOP)
                        step_idx += 1
                        continue
                    elif ev["kind"] == "goal":
                        do_change_goal(ev["goal"][0], ev["goal"][1], label_prefix=f"[预设半路跨区换目标 step={step_idx}]")
                        step_idx += 1
                        continue

                t0 = time.perf_counter()
                obs = public_from_response(response, previous)
                t_inf0 = time.perf_counter()
                action, decision = actor.decide(obs)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0

                before = response
                response = env.client.call("step", action=list(action))
                previous = lockstep_execution(response, before, action)
                step_idx += 1

                elapsed = time.perf_counter() - t0
                if elapsed < 0.05:
                    time.sleep(0.05 - elapsed)

                pose = decision["pose"]
                dist = math.hypot(pose["x"] - task.goal.x, pose["z"] - task.goal.z) if pose["valid"] else float("nan")
                cam_pair = (obs.rgb.copy(), obs.minimap.copy()) if (step_idx % 2 == 1 or task.state != "running") else None

                ui_q.put((
                    "telemetry",
                    {
                        "pose": pose,
                        "dist": dist,
                        "posture": decision.get("posture", ""),
                        "look_target": decision.get("look_target"),
                        "gaze_err": decision.get("gaze_error_deg", 0.0),
                        "subgoal_step": decision.get("subgoal_step"),
                        "subgoal_near": decision.get("subgoal_near"),
                        "subgoal_mid": decision.get("subgoal_mid"),
                        "action": action,
                        "step": step_idx,
                        "sim_s": step_idx * 0.05,
                        "inf_ms": inf_ms,
                        "state": task.state,
                        "reason": decision.get("reason", ""),
                        "cam": cam_pair,
                    },
                ))

                if task.state in ("arrived", "failed") and task.state != notified_state:
                    notified_state = task.state
                    before = response
                    response = env.client.call("step", action=list(NOOP))
                    previous = lockstep_execution(response, before, NOOP)
                    if task.state == "arrived":
                        ui_q.put(("status", f"已精准到达并停稳（终距 {dist:.2f}m，用时 {step_idx * 0.05:.1f}s）！左键点下一位置，或 Shift+左键钉住架枪点全向走位！"))
                    else:
                        ui_q.put(("status", f"当前目标未完成（{decision.get('reason') or task.state}）。可左键点新终点或右键换起点重试。"))

                if response.get("terminated") or response.get("truncated"):
                    paused = True
                    ui_q.put(("status", "本局最长步数已到；请点击“按当前起终点新开一局”继续体验。"))

        except Exception as exc:
            ui_q.put(("status", f"运行异常已安全停止：{exc}"))
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    worker = threading.Thread(target=engine_worker, daemon=True)
    worker.start()

    def set_pinned_look_point(event):
        wx, wz = projector.canvas_to_world(event.x, event.y)
        ui_state["look_at_xz"] = [round(wx, 2), round(wz, 2)]
        ui_state["look_mode"] = "hold_point"
        ui_state["look_rev"] += 1
        look_mode_var.set("hold_point")
        redraw_map()
        cmd_q.put(("change_look", {
            "mode": "hold_point",
            "look_at_xz": list(ui_state["look_at_xz"]),
            "revision": ui_state["look_rev"],
        }))
        status_var.set(f"已锁定架枪观察点 L ({wx:.1f}, {wz:.1f})！现在左键点任意终点 G，角色将架死该点并用 W/A/S/D 全向走位！")

    def on_mouse_move(event):
        wx, wz = projector.canvas_to_world(event.x, event.y)
        ok = projector.is_valid_point(wx, wz)
        tag = "可通行地面（左键设终点 / Shift+左键设架枪点 / 右键设起点）" if ok else "墙体/掩体区（Shift+左键仍可设为架枪观察点）"
        hover_var.set(f"坐标: x={wx:+.1f}m, z={wz:+.1f}m (y={projector.surface_y(wx, wz):+.2f}m) · {tag}")

    def on_left_click(event):
        # Shift + Left Click pins threat gaze point!
        if event.state & 0x0001:
            set_pinned_look_point(event)
            return
        wx, wz = projector.canvas_to_world(event.x, event.y)
        snapped = projector.snap_if_near(wx, wz, max_snap_m=1.1)
        if snapped is None:
            status_var.set(f"所点位置 ({wx:.1f}, {wz:.1f}) 位于厚墙或未开放高台内，请点击绿色区域。")
            return
        wx, wz = snapped
        ui_state["goal_xz"] = [wx, wz]
        redraw_map()
        if pending_new_start[0] and two_point_var.get():
            pending_new_start[0] = False
            cmd_q.put((
                "reset_episode",
                {
                    "start_xz": list(ui_state["start_xz"]),
                    "start_yaw": float(ui_state["start_yaw"]),
                    "goal_xz": [wx, wz],
                    "look_spec": {
                        "mode": ui_state["look_mode"],
                        "look_at_xz": list(ui_state["look_at_xz"]) if ui_state["look_mode"] == "hold_point" else None,
                        "revision": ui_state["look_rev"],
                    },
                },
            ))
        else:
            cmd_q.put(("change_goal", (wx, wz)))

    def on_right_press(event):
        wx, wz = projector.canvas_to_world(event.x, event.y)
        snapped = projector.snap_start_if_near(wx, wz, max_snap_m=1.1)
        if snapped is None:
            status_var.set(f"所点起点 ({wx:.1f}, {wz:.1f}) 位于实体墙内，请右键点击地面区域。")
            ui_state["right_drag_origin"] = None
            return
        wx, wz = snapped
        ui_state["right_drag_origin"] = (wx, wz, event.x, event.y)
        ui_state["start_xz"] = [wx, wz]
        gx, gz = ui_state["goal_xz"]
        if math.hypot(gx - wx, gz - wz) > 0.2:
            ui_state["start_yaw"] = math.degrees(math.atan2(gx - wx, -(gz - wz)))
        pending_new_start[0] = True
        redraw_map()
        status_var.set(f"已设新起点 S ({wx:.1f}, {wz:.1f})；按住右键拖动可设初始朝向，左键点任意终点 G 即刻出发！")

    def on_right_drag(event):
        orig = ui_state["right_drag_origin"]
        if orig is None:
            return
        wx, wz, ox, oy = orig
        if math.hypot(event.x - ox, event.y - oy) >= 6:
            tx, tz = projector.canvas_to_world(event.x, event.y)
            ui_state["start_yaw"] = math.degrees(math.atan2(tx - wx, -(tz - wz)))
            redraw_map()

    def on_right_release(_event):
        ui_state["right_drag_origin"] = None

    canvas.bind("<Motion>", on_mouse_move)
    canvas.bind("<Button-1>", on_left_click)
    canvas.bind("<Button-2>", set_pinned_look_point)
    canvas.bind("<Button-3>", on_right_press)
    canvas.bind("<B3-Motion>", on_right_drag)
    canvas.bind("<ButtonRelease-3>", on_right_release)

    def start_from_current_points():
        pending_new_start[0] = False
        cmd_q.put((
            "reset_episode",
            {
                "start_xz": list(ui_state["start_xz"]),
                "start_yaw": float(ui_state["start_yaw"]),
                "goal_xz": list(ui_state["goal_xz"]),
                "look_spec": {
                    "mode": ui_state["look_mode"],
                    "look_at_xz": list(ui_state["look_at_xz"]) if ui_state["look_mode"] == "hold_point" else None,
                    "revision": ui_state["look_rev"],
                },
            },
        ))

    def load_selected_preset():
        idx = max(0, preset_combo.current())
        p = PRESETS[idx]
        pending_new_start[0] = False
        ui_state["start_xz"] = [p["start"][0], p["start"][2]]
        ui_state["start_yaw"] = p["yaw"]
        ui_state["goal_xz"] = [p["goal"][0], p["goal"][1]]
        ls = p.get("look_spec", {"mode": "auto", "look_at_xz": None})
        ui_state["look_mode"] = ls["mode"]
        if ls.get("look_at_xz") is not None:
            ui_state["look_at_xz"] = list(ls["look_at_xz"])
        ui_state["look_rev"] += 1
        look_mode_var.set(ui_state["look_mode"])
        redraw_map()
        cmd_q.put((
            "reset_episode",
            {
                "start_xz": [p["start"][0], p["start"][2]],
                "start_yaw": p["yaw"],
                "goal_xz": [p["goal"][0], p["goal"][1]],
                "look_spec": {**ls, "revision": ui_state["look_rev"]},
                "seed": p["seed"],
                "events": p.get("events", []),
            },
        ))

    ttk.Button(preset_box, text="载入预设并开走", command=load_selected_preset).pack(side="left")
    ttk.Button(btn_row, text="按当前起终点新开一局", command=start_from_current_points).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None)), width=8).pack(side="left", padx=4)
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None)), width=8).pack(side="left", padx=4)
    ttk.Button(btn_row, text="停止移动", command=lambda: cmd_q.put(("stop", None)), width=10).pack(side="left", padx=4)

    def pump_ui():
        needs_redraw = False
        while True:
            try:
                kind, data = ui_q.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                status_var.set(data)
            elif kind == "episode_reset":
                ui_state["start_xz"] = data["start_xz"]
                ui_state["start_yaw"] = data["start_yaw"]
                ui_state["goal_xz"] = data["goal_xz"]
                ui_state["trail"] = []
                ui_state["pose"] = None
                ui_state["look_target"] = None
                ui_state["subgoal_step"] = None
                ui_state["subgoal_near"] = None
                ui_state["subgoal_mid"] = None
                needs_redraw = True
            elif kind == "goal_updated":
                ui_state["goal_xz"] = data
                needs_redraw = True
            elif kind == "telemetry":
                pose = data["pose"]
                ui_state["pose"] = pose
                ui_state["look_target"] = data.get("look_target")
                ui_state["subgoal_step"] = data.get("subgoal_step")
                ui_state["subgoal_near"] = data.get("subgoal_near")
                ui_state["subgoal_mid"] = data.get("subgoal_mid")
                act = tuple(data["action"])
                ui_state["last_act"] = act
                draw_key_strip(act)
                if pose.get("valid"):
                    pt = (pose["x"], pose["z"])
                    if not ui_state["trail"] or math.hypot(pt[0] - ui_state["trail"][-1][0], pt[1] - ui_state["trail"][-1][1]) >= 0.10:
                        ui_state["trail"].append(pt)
                    pose_var.set(
                        f"像素自定位: ({pose['x']:+6.2f}m, {pose['z']:+6.2f}m) | 机身朝向: {pose['yaw']:+6.1f}° | 视线误差: {data['gaze_err']:4.1f}° | 距终点: {data['dist']:5.2f}m"
                    )
                else:
                    pose_var.set(f"像素自定位暂不可用 ({pose.get('reason', 'unknown')})")
                qs = data.get("subgoal_step")
                p_cn = POSTURE_CN.get(data.get("posture", ""), data.get("posture", ""))
                if qs:
                    posture_var.set(f"当前战术姿态: 【{p_cn}】  |  1.5m外摆点 q_step=({qs[0]:+5.1f}m, {qs[1]:+5.1f}m)")
                action_var.set(f"八向键盘与鼠标输出: {format_wasd_combo(act)}")
                perf_var.set(f"步数 / 模拟时间: {data['step']} 步 ({data['sim_s']:.2f}s)  |  CPU 推理耗时: {data['inf_ms']:.1f} ms")
                cam = data["cam"]
                if cam is not None:
                    rgb_arr, mm_arr = cam
                    ui_state["cam_rgb_photo"] = ImageTk.PhotoImage(Image.fromarray(rgb_arr).resize((280, 150), Image.Resampling.NEAREST))
                    ui_state["cam_mm_photo"] = ImageTk.PhotoImage(Image.fromarray(mm_arr).resize((150, 150), Image.Resampling.BILINEAR))
                    cam_canvas.delete("all")
                    cam_canvas.create_image(3, 3, image=ui_state["cam_rgb_photo"], anchor="nw")
                    cam_canvas.create_image(293, 3, image=ui_state["cam_mm_photo"], anchor="nw")
                needs_redraw = True
        if needs_redraw:
            redraw_map()
        window.after(40, pump_ui)

    def on_close():
        stop_event.set()
        cmd_q.put(("quit", None))
        window.after(150, window.destroy)

    window.protocol("WM_DELETE_WINDOW", on_close)
    redraw_map()

    if check_ui:
        assert projector.is_valid_point(-17.8, 30.4)
        assert projector.is_valid_start(1.4, 3.2)
        assert projector.is_valid_point(-2.4, 2.2)
        stop_event.set()
        cmd_q.put(("quit", None))
        window.destroy()
        print(f"v23 Omnidirectional UI check passed: {len(PRESETS)} presets, model={model.schema}")
        return 0

    pump_ui()
    window.deiconify()
    window.lift()
    window.attributes("-topmost", True)
    window.after(1200, lambda: window.attributes("-topmost", False))
    window.focus_force()
    window.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-ui", action="store_true", help="Verify v23 UI, model, and map projection")
    parser.add_argument("--smoke-step", action="store_true", help="Run 18 real 3D Godot steps of v23 on NAV-07 decoupled gaze box detour")
    args = parser.parse_args()
    if args.smoke_step:
        return run_smoke_step()
    return launch_gui(check_ui=args.check_ui)


if __name__ == "__main__":
    raise SystemExit(main())
