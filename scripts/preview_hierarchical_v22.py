"""Interactive Windows local preview for v22 (R132) Full-Lotus Anti-Corner-Snag & Thin-Wall Detour Learned Navigation.

Upgrades over v21 preview:
- Uses `checkpoint-hierarchical-lotus-v22.pt` (`HierarchicalDirectActorV22` + `GlobalTopologicalSubgoalNetV2` 160x160):
  1. Eliminates short-Euclidean thin-wall / cover-box short-circuiting via learned `clear_head` (100.0% held-out accuracy).
  2. Eliminates 50/50 left-right detour averaging through boxes via Local-Peak DSNT (`argmax` + 7x7 subpixel expectation).
  3. Adds `q_step` (~1.5m outer-swing corner-clearing subgoal) + diagonal back-strafe peel-off (`Head-0=2` + `Head-1=1/2`)
     when pressed up against walls or box corners.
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
WORKTREE = REPO_ROOT
PREVIEW_DIR = REPO_ROOT / "runs" / "local-r130-preview"
PY_OVERLAY = PREVIEW_DIR / "py-overlay"

sys.path[:0] = [str(REPO_ROOT / "src")] + ([str(PY_OVERLAY)] if PY_OVERLAY.exists() else [])

CKPT_PATH = Path(os.environ.get("VALAB_V22_CHECKPOINT", str(PREVIEW_DIR / "checkpoint-hierarchical-lotus-v22.pt")))
CKPT_SHA = "f3830ac472249db5c6b2f84597c8039e78bfcbafdca72a7b47ea991d76700fde"
STATIC_FULL_PATH = REPO_ROOT / "configs" / "navigation_static_lotus_full_v1.json"
VISIBLE_FULL_PATH = REPO_ROOT / "configs" / "navigation_visible_lotus_full_v2.json"
MAP_ART_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME = "lotus-full-ground"

YAW_BINS_DEG = (-12.0, -4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 4.0, 12.0)
FWD_LABELS = {0: "静止", 1: "前进(W)", 2: "后退脱困(S)"}
STRAFE_LABELS = {0: "无横移", 1: "左横移绕角(A)", 2: "右横移绕角(D)"}
MODE_LABELS = {0: "奔跑", 1: "静步", 2: "下蹲"}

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
        "name": "【截图1原位复验】A 包点方箱贴角 -> 隔箱铁皮屋侧（自动向南外摆绕箱）",
        "start": [1.40, 0.0, 3.20],
        "yaw": 180.0,
        "goal": [-2.40, 2.20],
        "seed": 638901,
        "events": [],
    },
    {
        "name": "【截图2原位复验】A 后包点薄横墙南侧 -> 垂直隔墙北侧（自动从侧翼绕墙）",
        "start": [1.80, 0.0, -6.80],
        "yaw": 0.0,
        "goal": [1.80, -11.80],
        "seed": 638903,
        "events": [],
    },
    {
        "name": "【跨厚墙绕障】A 入口 -> A 树屋（自动沿北侧开口绕进树屋）",
        "start": [-13.20, 0.0, 11.60],
        "yaw": 104.0,
        "goal": [0.40, 14.40],
        "seed": 627501,
        "events": [],
    },
    {
        "name": "【跨全图 60m+】B 主道 -> A 树屋（横穿 B连接厅 -> A区 -> 树屋）",
        "start": [-56.00, -0.95, 28.40],
        "yaw": 90.0,
        "goal": [0.40, 14.40],
        "seed": 627502,
        "events": [],
    },
    {
        "name": "【跨包点远征】A 后包点 -> B 包点入口（横跨整张地图）",
        "start": [-16.00, 0.0, -3.00],
        "yaw": 61.5,
        "goal": [-59.20, 16.20],
        "seed": 631015,
        "events": [],
    },
    {
        "name": "【180°背向防摆头】原死锁复现题 pair_05（156°大背角零摆头调头）",
        "start": [-10.94, 0.0, 7.47],
        "yaw": 156.0,
        "goal": [-12.90, 15.41],
        "seed": 627600,
        "events": [],
    },
    {
        "name": "【A区全纵深】A 根部 -> A 后包点（穿主道进包点绕至后点停稳）",
        "start": [-17.80, 0.0, 30.40],
        "yaw": -165.0,
        "goal": [1.40, -3.60],
        "seed": 628101,
        "events": [],
    },
    {
        "name": "【半路跨区换令】A 区 -> 出生点 -> 第47步改去 B 区 (eval-29)",
        "start": [-7.80, 0.0, 5.40],
        "yaw": -107.5,
        "goal": [-51.60, 62.60],
        "seed": 631029,
        "events": [
            {"step": 45, "kind": "pause"},
            {"step": 47, "kind": "goal", "goal": [-51.80, 19.00]},
        ],
    },
]

VIEWPORTS = {
    "full_lotus": (-69.0, 11.0, -21.0, 73.0),
    "zoom_a":     (-24.0, 10.0, -16.0, 34.0),
    "zoom_bc":    (-68.0, -16.0, 4.0, 66.0),
}
VIEW_LABELS = [
    ("full_lotus", "全图总览 (A+B+出生点)"),
    ("zoom_a",     "放大: A区+树屋+后包点"),
    ("zoom_bc",    "放大: B区+连接厅+出生点"),
]


def format_action(act: tuple[int, ...]) -> str:
    fwd = FWD_LABELS.get(act[0], str(act[0]))
    stf = STRAFE_LABELS.get(act[1], str(act[1]))
    mod = MODE_LABELS.get(act[2], str(act[2]))
    dyaw = YAW_BINS_DEG[act[3]] if 0 <= act[3] < len(YAW_BINS_DEG) else 0.0
    yaw_txt = "直视(0°)" if dyaw == 0 else (f"左转({dyaw:+.2f}°)" if dyaw < 0 else f"右转(+{dyaw:.2f}°)")
    return f"{fwd} · {stf} · {mod} · {yaw_txt}"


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
        self.mode = "zoom_a"  # Start zoomed on A-Site/Tree/Back-Site so user can test Screenshot 1 & 2 right away!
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

    def metres_to_pixels(self, metres: float) -> float:
        return metres / (self.wx1 - self.wx0) * self.canvas_size


def run_smoke_step() -> int:
    import cv2
    import torch
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import NOOP, lockstep_execution, public_from_response
    from valorant_lab.navigation.planning import StaticAccessibility
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from valorant_lab.navigation.hierarchical_v22 import HierarchicalDirectActorV22, load_hierarchical_v22_policy

    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    runtime_root = PREVIEW_DIR / "runtime"
    cleanup_old_runtime(runtime_root)
    os.environ["VALAB_RUN_ROOT"] = str(runtime_root)
    os.environ["VALORANT_LAB_SEQUENCE_PIPELINE"] = "1"

    static_grid = StaticAccessibility(json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8")))
    visible_grid = StaticAccessibility(json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8")))
    model = load_hierarchical_v22_policy(CKPT_PATH, CKPT_SHA, "cpu")
    preset = PRESETS[0]  # Screenshot 1: A-Site Default Box E->W!

    with ValorantNavigationEnv(WORKTREE / "configs/navigation_preview_v1.json", root=WORKTREE, timeout=30) as env:
        response = env.client.call("reset", seed=preset["seed"], nav_spawn=preset["start"], nav_yaw=preset["yaw"])
        goal = GoalSpec(preset["goal"][0], preset["goal"][1], LAYER_NAME, MAP_ART_SHA, 1).validate_supported(
            map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
        )
        task = NavigationTask(response["nav"]["episode_id"], goal)
        loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
        loc.static_region = visible_grid
        loc.static_layer = LAYER_NAME
        actor = HierarchicalDirectActorV22(loc, task, model, "cpu")
        previous = NOOP
        acts = []
        subgoals_step = []
        step_ms = []
        for _ in range(16):
            t0 = time.perf_counter()
            obs = public_from_response(response, previous)
            action, decision = actor.decide(obs)
            pose = decision["pose"]
            assert pose["valid"], f"Localization invalid: {pose}"
            acts.append((action[0], action[1], action[3]))
            subgoals_step.append([round(v, 2) for v in decision["subgoal_step"]])
            before = response
            response = env.client.call("step", action=list(action))
            previous = lockstep_execution(response, before, action)
            step_ms.append(round((time.perf_counter() - t0) * 1000, 1))
        flips = sum(1 for a, b in zip(acts, acts[1:]) if a[0] == 0 and b[0] == 0 and (a[2] - 4) * (b[2] - 4) < 0)
        print(json.dumps({
            "status": "v22_smoke_ok",
            "preset": preset["name"],
            "model_schema": model.schema,
            "learned_subgoal_step_0": subgoals_step[0],
            "lr_flips": flips,
            "sample_actions": acts[:8],
            "median_step_ms": float(np.median(step_ms)),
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
    from valorant_lab.navigation.hierarchical_v22 import HierarchicalDirectActorV22, load_hierarchical_v22_policy

    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    runtime_root = PREVIEW_DIR / "runtime"
    cleanup_old_runtime(runtime_root)
    os.environ["VALAB_RUN_ROOT"] = str(runtime_root)
    os.environ["VALORANT_LAB_SEQUENCE_PIPELINE"] = "1"

    static_grid = StaticAccessibility(json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8")))
    visible_grid = StaticAccessibility(json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8")))
    model = load_hierarchical_v22_policy(CKPT_PATH, CKPT_SHA, "cpu")
    projector = FullLotusMapProjector(WORKTREE / "nav-assets/lotus.png", static_grid, visible_grid, canvas_size=560)

    window = tk.Tk()
    window.title("VALORANT Agent Lab · v22 莲华古城全图纯学习导航（防贴墙蹭角 + 隔薄墙外摆绕行 + 退步横移脱困）")
    window.geometry("1160x745")
    window.minsize(1100, 700)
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
    ttk.Label(
        map_header,
        text="莲华古城全图 (2,012m²) 双点直达面板",
        font=("Microsoft YaHei UI", 12, "bold"),
    ).pack(side="left")

    view_frame = ttk.Frame(map_header)
    view_frame.pack(side="right")
    for v_key, v_lbl in VIEW_LABELS:
        ttk.Button(
            view_frame,
            text=v_lbl,
            command=lambda k=v_key: (projector.set_mode(k), redraw_map()),
        ).pack(side="left", padx=2)

    canvas = tk.Canvas(left_col, width=560, height=560, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()

    hover_var = tk.StringVar(value="操作：左键点任意绿区 = 设终点（隔薄墙/方箱自动外摆绕行！） | 右键点/拖动 = 设任意起点与初始朝向")
    ttk.Label(left_col, textvariable=hover_var, font=("Microsoft YaHei UI", 9), foreground="#0f766e", wraplength=560).pack(
        anchor="w", pady=(6, 2)
    )
    legend_text = "图例：亮粉菱形=1.5m防蹭角外摆点 | 紫圆点=3.5m/7.6m绕墙路径 | 蓝点(S)=起点 | 红环(G)=终点 | 青箭头+黄线=自定位与轨迹"
    ttk.Label(left_col, text=legend_text, font=("Microsoft YaHei UI", 8), foreground="#475569", wraplength=560).pack(anchor="w")

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)

    ttk.Label(
        right_col,
        text="v22 全图纯学习导航模型 (局部峰值三尺度外摆 + 退步横移脱困)",
        font=("Microsoft YaHei UI", 12, "bold"),
    ).pack(anchor="w")
    ttk.Label(
        right_col,
        text="100% 神经网络独立推理 · 阻断短距穿墙短路 · 消除双侧对称穿箱平均 · 支持贴角退步横移绕行",
        font=("Microsoft YaHei UI", 9),
        foreground="#0369a1",
    ).pack(anchor="w", pady=(2, 8))

    preset_box = ttk.LabelFrame(right_col, text="截图 1 & 截图 2 原位复验与全图跨区代表场景", padding=8)
    preset_box.pack(fill="x", pady=(0, 8))
    preset_names = [p["name"] for p in PRESETS]
    preset_var = tk.StringVar(value=preset_names[0])
    preset_combo = ttk.Combobox(preset_box, textvariable=preset_var, values=preset_names, state="readonly", width=50)
    preset_combo.pack(side="left", fill="x", expand=True, padx=(0, 8))

    pending_new_start = [False]
    two_point_var = tk.BooleanVar(value=True)
    ctrl_box = ttk.LabelFrame(right_col, text="控制与双点直达模式", padding=8)
    ctrl_box.pack(fill="x", pady=(0, 8))

    ttk.Checkbutton(
        ctrl_box,
        text="右键设新起点后，下一次左键点任意房间终点立即传送出发（双点测试模式）",
        variable=two_point_var,
    ).pack(anchor="w", pady=(0, 6))

    btn_row = ttk.Frame(ctrl_box)
    btn_row.pack(fill="x")

    tele_box = ttk.LabelFrame(right_col, text="实时自定位、三尺度绕角子目标与四头动作遥测", padding=8)
    tele_box.pack(fill="x", pady=(0, 8))

    status_var = tk.StringVar(value="就绪：默认已对准你的【截图1】A 包点方箱隔箱绕行场景，点“载入预设并开走”即可直接复验！")
    pose_var = tk.StringVar(value="像素自定位: --  |  朝向: --  |  距终点: --")
    subgoal_var = tk.StringVar(value="三尺度外摆子目标: q_step(1.5m)=--  |  q_near(3.5m)=--")
    action_var = tk.StringVar(value="底层网络输出动作: --")
    perf_var = tk.StringVar(value="步数 / 模拟时间: 0 步 (0.00s)  |  CPU 推理耗时: --")

    ttk.Label(tele_box, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), wraplength=520, foreground="#1e293b").pack(
        anchor="w", pady=(0, 4)
    )
    ttk.Label(tele_box, textvariable=pose_var, font=("Consolas", 9)).pack(anchor="w", pady=1)
    ttk.Label(tele_box, textvariable=subgoal_var, font=("Consolas", 9), foreground="#7e22ce").pack(anchor="w", pady=1)
    ttk.Label(tele_box, textvariable=action_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#0f766e").pack(anchor="w", pady=2)
    ttk.Label(tele_box, textvariable=perf_var, font=("Consolas", 9), foreground="#64748b").pack(anchor="w", pady=1)

    cam_box = ttk.LabelFrame(right_col, text="模型实时消费的视觉输入（左: 280×150 第一人称画面 | 右: 北向 HUD 小地图）", padding=6)
    cam_box.pack(fill="both", expand=True)
    cam_canvas = tk.Canvas(cam_box, width=446, height=156, bg="#0f172a", highlightthickness=0)
    cam_canvas.pack(anchor="center")

    ui_state = {
        "start_xz": [PRESETS[0]["start"][0], PRESETS[0]["start"][2]],
        "start_yaw": PRESETS[0]["yaw"],
        "goal_xz": [PRESETS[0]["goal"][0], PRESETS[0]["goal"][1]],
        "pose": None,
        "subgoal_step": None,
        "subgoal_near": None,
        "subgoal_mid": None,
        "trail": [],
        "right_drag_origin": None,
        "bg_photo": None,
        "cam_rgb_photo": None,
        "cam_mm_photo": None,
    }

    cmd_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    stop_event = threading.Event()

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
        if pose and pose.get("valid") and qs is not None:
            pu, pv = projector.world_to_canvas(pose["x"], pose["z"])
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
        r08 = max(6.0, projector.metres_to_pixels(0.8))
        r05 = max(4.0, projector.metres_to_pixels(0.5))
        canvas.create_oval(gu - r08, gv - r08, gu + r08, gv + r08, outline="#f43f5e", width=2)
        canvas.create_oval(gu - r05, gv - r05, gu + r05, gv + r05, outline="#fb7185", dash=(2, 2), width=1)
        canvas.create_oval(gu - 3, gv - 3, gu + 3, gv + 3, fill="#f43f5e", outline="#fff1f2")
        canvas.create_text(gu, gv - r08 - 8, text="终点 G", fill="#fda4af", font=("Microsoft YaHei UI", 8, "bold"))

        if pose and pose.get("valid"):
            pu, pv = projector.world_to_canvas(pose["x"], pose["z"])
            ang = math.radians(pose["yaw"])
            fx, fy = math.sin(ang), -math.cos(ang)
            rx, ry = -fy, fx
            tip = (pu + fx * 11, pv + fy * 11)
            left = (pu - fx * 6 - rx * 6, pv - fy * 6 - ry * 6)
            right = (pu - fx * 6 + rx * 6, pv - fy * 6 + ry * 6)
            canvas.create_polygon([tip, left, right], fill="#22d3ee", outline="#083344", width=2)

    def engine_worker():
        env = None
        try:
            first_cmd = None
            while not stop_event.is_set():
                try:
                    c, payload = cmd_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if c in ("reset_episode", "change_goal"):
                    first_cmd = (c, payload)
                    break
                elif c == "quit":
                    return
            if first_cmd is None or stop_event.is_set():
                return

            ui_q.put(("status", "正在启动 3D 游戏窗口与莲华古城全图场景（首次约需 3~6 秒）…"))
            env = ValorantNavigationEnv(WORKTREE / "configs/navigation_preview_v1.json", root=WORKTREE, timeout=45)

            active = False
            paused = False
            response = None
            previous = NOOP
            task = None
            actor = None
            loc = None
            step_idx = 0
            scripted_events = {}
            notified_state = None
            seed_counter = 639500

            def do_reset(spec: dict):
                nonlocal active, paused, response, previous, task, actor, loc, step_idx, scripted_events, notified_state, seed_counter
                seed_counter += 1
                sx, sz = float(spec["start_xz"][0]), float(spec["start_xz"][1])
                sy = projector.surface_y(sx, sz)
                syaw = float(spec["start_yaw"])
                gx, gz = float(spec["goal_xz"][0]), float(spec["goal_xz"][1])
                seed = int(spec.get("seed", seed_counter))
                goal = GoalSpec(gx, gz, LAYER_NAME, MAP_ART_SHA, 1).validate_supported(
                    map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
                )
                response = env.client.call("reset", seed=seed, nav_spawn=[sx, sy, sz], nav_yaw=syaw)
                task = NavigationTask(response["nav"]["episode_id"], goal)
                loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
                loc.static_region = visible_grid
                loc.static_layer = LAYER_NAME
                actor = HierarchicalDirectActorV22(loc, task, model, "cpu")
                previous = NOOP
                step_idx = 0
                paused = False
                active = True
                notified_state = None
                scripted_events = {int(e["step"]): e for e in spec.get("events", [])}
                ui_q.put(("episode_reset", {"start_xz": [sx, sz], "start_yaw": syaw, "goal_xz": [gx, gz]}))
                ui_q.put(("status", f"v22 导航中：({sx:.1f}, {sz:.1f}) -> ({gx:.1f}, {gz:.1f})。隔薄墙/掩体箱将自动从旁边外摆绕行！"))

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
                ui_q.put(("status", f"{label_prefix} -> ({gx:.1f}, {gz:.1f}) [rev={new_goal.revision}]，三尺度外摆子目标已实时重算！"))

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
                    ui_q.put(("status", "继续 v22 纯学习导航…"))
                    continue
                elif cmd == "stop" and active and response is not None:
                    before = response
                    response = env.client.call("step", action=list(NOOP))
                    previous = lockstep_execution(response, before, NOOP)
                    paused = True
                    ui_q.put(("status", "已停止移动并保持当前位置；左键点小地图任意位置可继续走。"))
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
                        ui_q.put(("status", f"✅ 已精准到达并停稳（终距 {dist:.2f}m，模拟用时 {step_idx * 0.05:.1f}s）！直接在左侧小地图左键点下一个位置继续走！"))
                    else:
                        ui_q.put(("status", f"⚠️ 当前目标未完成（{decision.get('reason') or task.state}）。可左键点新终点或右键换起点重试。"))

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

    def on_mouse_move(event):
        wx, wz = projector.canvas_to_world(event.x, event.y)
        ok = projector.is_valid_point(wx, wz)
        tag = "✅ 可通行地面（左键设终点 / 右键设起点）" if ok else "⛔ 墙体 / 掩体箱 / 禁区（不可直接落点）"
        hover_var.set(f"鼠标坐标: x={wx:+.1f}m, z={wz:+.1f}m (高程 y={projector.surface_y(wx, wz):+.2f}m)  ·  {tag}")

    def on_left_click(event):
        wx, wz = projector.canvas_to_world(event.x, event.y)
        snapped = projector.snap_if_near(wx, wz, max_snap_m=1.1)
        if snapped is None:
            status_var.set(f"⛔ 所点位置 ({wx:.1f}, {wz:.1f}) 位于厚墙或未开放高台内，请点击绿色高亮通行区域。")
            return
        note = "" if (abs(snapped[0] - wx) < 0.05 and abs(snapped[1] - wz) < 0.05) else f"（已从墙边自动微调 {math.hypot(snapped[0]-wx, snapped[1]-wz):.2f}m 至安全站立点）"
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
                },
            ))
        else:
            cmd_q.put(("change_goal", (wx, wz)))
        if note:
            status_var.set(f"终点已设为 ({wx:.1f}, {wz:.1f}) {note}")

    def on_right_press(event):
        wx, wz = projector.canvas_to_world(event.x, event.y)
        snapped = projector.snap_start_if_near(wx, wz, max_snap_m=1.1)
        if snapped is None:
            status_var.set(f"⛔ 所点起点 ({wx:.1f}, {wz:.1f}) 位于实体墙体或掩体箱内部，请右键点击地面区域。")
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
        if two_point_var.get():
            status_var.set(f"已设新起点 S ({wx:.1f}, {wz:.1f})；现在左键点击任意终点 G 即刻传送开走！（按住右键拖动可设出生朝向）")
        else:
            status_var.set(f"已设新起点 S ({wx:.1f}, {wz:.1f})；点击“按当前起终点新开一局”开始。")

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
            },
        ))

    def load_selected_preset():
        idx = max(0, preset_combo.current())
        p = PRESETS[idx]
        pending_new_start[0] = False
        ui_state["start_xz"] = [p["start"][0], p["start"][2]]
        ui_state["start_yaw"] = p["yaw"]
        ui_state["goal_xz"] = [p["goal"][0], p["goal"][1]]
        redraw_map()
        cmd_q.put((
            "reset_episode",
            {
                "start_xz": [p["start"][0], p["start"][2]],
                "start_yaw": p["yaw"],
                "goal_xz": [p["goal"][0], p["goal"][1]],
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
                ui_state["subgoal_step"] = data.get("subgoal_step")
                ui_state["subgoal_near"] = data.get("subgoal_near")
                ui_state["subgoal_mid"] = data.get("subgoal_mid")
                if pose.get("valid"):
                    pt = (pose["x"], pose["z"])
                    if not ui_state["trail"] or math.hypot(pt[0] - ui_state["trail"][-1][0], pt[1] - ui_state["trail"][-1][1]) >= 0.10:
                        ui_state["trail"].append(pt)
                    pose_var.set(
                        f"像素自定位: ({pose['x']:+6.2f}m, {pose['z']:+6.2f}m)  |  朝向: {pose['yaw']:+6.1f}°  |  距终点: {data['dist']:5.2f}m"
                    )
                else:
                    pose_var.set(f"像素自定位暂不可用 ({pose.get('reason', 'unknown')})")
                qs = data.get("subgoal_step")
                qn = data.get("subgoal_near")
                if qs and qn:
                    subgoal_var.set(
                        f"三尺度外摆子目标: q_step(1.5m)=({qs[0]:+5.1f}m, {qs[1]:+5.1f}m)  |  q_near(3.5m)=({qn[0]:+5.1f}m, {qn[1]:+5.1f}m)"
                    )
                action_var.set(f"底层网络输出动作: {format_action(tuple(data['action']))}")
                perf_var.set(
                    f"步数 / 模拟时间: {data['step']} 步 ({data['sim_s']:.2f}s)  |  CPU 推理耗时: {data['inf_ms']:.1f} ms"
                )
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
        print(f"v22 Full-Lotus UI check passed: {len(PRESETS)} presets, model={model.schema}")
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
    parser.add_argument("--check-ui", action="store_true", help="Verify full-Lotus v22 UI, model, and map projection")
    parser.add_argument("--smoke-step", action="store_true", help="Run 16 real 3D Godot steps of v22 on Screenshot 1 A-Site Box wrap")
    args = parser.parse_args()
    if args.smoke_step:
        return run_smoke_step()
    return launch_gui(check_ui=args.check_ui)


if __name__ == "__main__":
    raise SystemExit(main())
