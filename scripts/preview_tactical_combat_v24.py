"""Interactive Windows local preview for Stage N3 (v24 / R135):
Full-Lotus Clear-Route Navigation + Pure-Visual Enemy Lock & Counter-Strafe Stop-Shoot + Seamless Continuation.

 strict Zero-Privilege Runtime:
- Actor `HierarchicalTacticalActorV24` ONLY receives `PublicObservation` (`280x150` RGB + `224x224` clean north-up minimap + own 8D executed action).
- Enemy bots are NEVER drawn on the engine minimap (`spotted=null`) and privileged coordinates never enter the policy.
- Interactive controls:
  - Left-click: set/switch destination G live without resetting!
  - Ctrl + Left-click: add a custom corner/jiggle enemy Bot on the map (applied on next episode reset)!
  - Shift + Left-click (or Middle-click): pin decoupled LookSpec threat anchor L!
  - Right-click / drag: set new start S & yaw!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageTk

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_DIR = Path(os.environ.get("VALAB_PREVIEW_DIR", str(REPO_ROOT / "runs" / "local-r130-preview")))
WORKTREE = REPO_ROOT if (REPO_ROOT / "nav-assets").exists() else (REPO_ROOT / "runs" / "nav-minimap-20261206" / "worktree")
TAC_ENV_ROOT = PREVIEW_DIR / "tactical_env_root"
PY_OVERLAY = PREVIEW_DIR / "py-overlay"

sys.path[:0] = [str(REPO_ROOT / "src"), str(PREVIEW_DIR), str(WORKTREE / "src"), str(PY_OVERLAY)]

CKPT_PATH = PREVIEW_DIR / "checkpoint-tactical-lotus-v24.pt"
META_PATH = PREVIEW_DIR / "fit_v24_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME = "lotus-full-ground"

YAW_BINS_DEG = (-12.0, -4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 4.0, 12.0)

PRESETS = [
    {
        "name": "【COMBO-01 A主道排点进包点】沿途 2 名守角+横移晃身 Bot -> 急停击杀 -> 无缝续行停稳 A 包点",
        "start": [-13.20, 0.0, 18.00],
        "yaw": 165.0,
        "goal": [1.80, 2.20],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "enemies": [
            {"pos": [-11.80, 0.0, 10.20], "yaw": -10.0, "move_mode": "jiggle", "patrol_to": [-9.60, 0.0, 10.20], "move_speed": 2.8, "fire": False},
            {"pos": [-1.40, 0.0, 5.20], "yaw": -115.0, "move_mode": "hold", "crouch": False, "fire": False},
        ],
        "seed": 735101,
    },
    {
        "name": "【COMBO-01 A碎石清树屋】拐角预瞄切入 -> 视觉锁敌急停清 2 敌 -> 续行入 A 树屋",
        "start": [-15.20, 0.0, 27.60],
        "yaw": 65.0,
        "goal": [0.40, 14.40],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "enemies": [
            {"pos": [-6.40, 0.5, 22.80], "yaw": -115.0, "move_mode": "hold", "crouch": False, "fire": False},
            {"pos": [-0.40, 0.5, 17.60], "yaw": -155.0, "move_mode": "jiggle", "patrol_to": [1.40, 0.5, 17.60], "move_speed": 2.6, "fire": False},
        ],
        "seed": 735102,
    },
    {
        "name": "【COMBO-01 B主道突入B包点】清掉 B 门横移靶与包点柱旁蹲姿靶 -> 无缝停稳 B 包点",
        "start": [-55.60, -0.95, 29.00],
        "yaw": 155.0,
        "goal": [-47.20, 16.60],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "enemies": [
            {"pos": [-51.80, 0.0, 22.20], "yaw": -25.0, "move_mode": "jiggle", "patrol_to": [-49.60, 0.0, 22.20], "move_speed": 2.7, "fire": False},
            {"pos": [-46.40, 0.0, 18.20], "yaw": -35.0, "move_mode": "hold", "crouch": True, "fire": False},
        ],
        "seed": 735103,
    },
    {
        "name": "【COMBO-01 跨区清 3 敌长途推进】攻方东 -> A 根部 -> A 入口 -> A 包点连续排点",
        "start": [-24.80, 0.0, 43.20],
        "yaw": 35.0,
        "goal": [1.80, 2.20],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "enemies": [
            {"pos": [-17.40, 0.0, 28.80], "yaw": -155.0, "move_mode": "hold", "fire": False},
            {"pos": [-12.60, 0.0, 13.40], "yaw": -10.0, "move_mode": "jiggle", "patrol_to": [-10.60, 0.0, 13.40], "move_speed": 2.9, "fire": False},
            {"pos": [-1.60, 0.0, 4.60], "yaw": -110.0, "move_mode": "hold", "fire": False},
        ],
        "seed": 735104,
    },
    {
        "name": "【纯导航零误开火回归】无敌人隔薄横墙绕行 A 后包点（全程 0 误开火、100% v23 步法）",
        "start": [1.80, 0.0, -6.80],
        "yaw": 0.0,
        "goal": [1.80, -11.80],
        "look_spec": {"mode": "auto", "look_at_xz": None},
        "enemies": [],
        "seed": 735105,
    },
    {
        "name": "【NAV-07 架枪绕箱 + 遇敌即时接管】准星架死 A 入口横移绕箱，遇突袭靶即刻急停击杀续行",
        "start": [1.40, 0.0, 3.20],
        "yaw": -105.0,
        "goal": [-2.40, 2.20],
        "look_spec": {"mode": "hold_point", "look_at_xz": [-10.80, 9.60]},
        "enemies": [
            {"pos": [-7.80, 0.0, 7.20], "yaw": 60.0, "move_mode": "hold", "fire": False},
        ],
        "seed": 735106,
    },
]

VIEWPORTS = {
    "full_lotus": (-69.0, 11.0, -21.0, 73.0),
    "zoom_a": (-24.0, 10.0, -16.0, 34.0),
    "zoom_bc": (-68.0, -16.0, 4.0, 66.0),
}


class LocalTacticalGodotEnv:
    """Isolated tactical Godot launcher (never modifies default Rule A worktree)."""

    def __init__(self, mode_cfg: str = "tactical_combat_v1.json", timeout: float = 35.0):
        from valorant_lab.protocol import RpcClient
        tac_win = json.loads((TAC_ENV_ROOT / "local.windows.json").read_text(encoding="utf-8"))
        self.rdir = TAC_ENV_ROOT / f"preview_rt_{uuid.uuid4().hex[:8]}"
        self.rdir.mkdir(parents=True, exist_ok=True)
        ready = self.rdir / "ready.json"
        self.log_f = (self.rdir / "engine.log").open("wb")
        env = os.environ.copy()
        dotnet_dir = str(Path(tac_win["dotnet"]).parent)
        env.update(DOTNET_ROOT=dotnet_dir, DOTNET_CLI_TELEMETRY_OPTOUT="1", PATH=dotnet_dir + os.pathsep + env.get("PATH", ""))
        cmd = [
            tac_win["godot"], "--path", tac_win["project"],
            "--rendering-method", "gl_compatibility", "--audio-driver", "Dummy",
            "--resolution", "960x540", "--", "--dev",
            "--data-dir", str(self.rdir / "data"),
            "--agent-config", str(TAC_ENV_ROOT / "configs" / mode_cfg),
            "--agent-port", "0", "--agent-ready", str(ready),
            "--maps-dir", tac_win["maps_dir"],
        ]
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log_f, stderr=subprocess.STDOUT)
        self.client = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                err_txt = (self.rdir / "engine.log").read_text(errors="replace")[-900:]
                self.close()
                raise RuntimeError(f"Tactical Godot exited: {err_txt}")
            if ready.is_file():
                try:
                    d = json.loads(ready.read_text(encoding="utf-8"))
                    self.client = RpcClient(int(d["port"]), 30.0)
                    return
                except Exception:
                    pass
            time.sleep(0.05)
        self.close()
        raise TimeoutError("Tactical Godot startup timed out")

    def close(self):
        if self.client is not None:
            try:
                self.client.call("close")
                self.client.close()
            except Exception:
                pass
            self.client = None
        try:
            self.log_f.close()
        except Exception:
            pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass
        shutil.rmtree(self.rdir, ignore_errors=True)


class FullMapProjector:
    ORIGIN_TEX = np.array([875.43, 369.46], dtype=np.float64)
    METRES_PER_TEXEL = 0.135634

    def __init__(self, atlas_path: Path, static_data: dict, visible_data: dict, canvas_size: int = 540):
        self.size = canvas_size
        self.atlas = Image.open(atlas_path).convert("RGBA")
        self.origin = np.asarray(static_data["origin"], dtype=np.float64)
        self.spacing = float(static_data["spacing"])
        self.w = int(static_data["width"])
        self.h = int(static_data["height"])
        self.heights = np.asarray(static_data["surface_heights"], dtype=np.float32)

        self.free_goal = np.zeros((self.h, self.w), dtype=bool)
        for z, spans in enumerate(static_data["free_rows"]):
            for a, b in spans:
                self.free_goal[z, a : b + 1] = True

        self.free_vis = np.zeros((self.h, self.w), dtype=bool)
        for z, spans in enumerate(visible_data["free_rows"]):
            for a, b in spans:
                self.free_vis[z, a : b + 1] = True

        zz, xx = np.nonzero(self.free_goal)
        self.valid_world_pts = np.stack(
            [self.origin[0] + xx * self.spacing, self.origin[1] + zz * self.spacing], axis=-1
        )
        self.mode = "zoom_a"
        self._bg_cache: dict[str, Image.Image] = {}

    def set_mode(self, mode: str) -> None:
        if mode in VIEWPORTS:
            self.mode = mode

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return VIEWPORTS[self.mode]

    def world_to_canvas(self, x: float, z: float) -> tuple[float, float]:
        x0, x1, z0, z1 = self.bounds
        return (x - x0) / (x1 - x0) * self.size, (z - z0) / (z1 - z0) * self.size

    def canvas_to_world(self, cx: float, cy: float) -> tuple[float, float]:
        x0, x1, z0, z1 = self.bounds
        return x0 + (cx / self.size) * (x1 - x0), z0 + (cy / self.size) * (z1 - z0)

    def is_valid_point(self, x: float, z: float) -> bool:
        ix, iz = np.rint((np.array([x, z]) - self.origin) / self.spacing).astype(int)
        return bool(0 <= ix < self.w and 0 <= iz < self.h and self.free_goal[iz, ix])

    def snap_if_near(self, x: float, z: float, max_snap_m: float = 1.2) -> tuple[float, float] | None:
        if self.is_valid_point(x, z):
            return round(x, 2), round(z, 2)
        d = np.linalg.norm(self.valid_world_pts - np.array([x, z]), axis=-1)
        idx = int(np.argmin(d))
        if float(d[idx]) <= max_snap_m:
            return round(float(self.valid_world_pts[idx, 0]), 2), round(float(self.valid_world_pts[idx, 1]), 2)
        return None

    def surface_y(self, x: float, z: float) -> float:
        ix, iz = np.rint((np.array([x, z]) - self.origin) / self.spacing).astype(int)
        ix = int(np.clip(ix, 0, self.w - 1))
        iz = int(np.clip(iz, 0, self.h - 1))
        y = float(self.heights[iz, ix])
        return y if (math.isfinite(y) and y > -50.0) else 0.0

    def render_background(self) -> Image.Image:
        if self.mode in self._bg_cache:
            return self._bg_cache[self.mode].copy()
        x0, x1, z0, z1 = self.bounds
        tx0 = x0 / self.METRES_PER_TEXEL + self.ORIGIN_TEX[0]
        tx1 = x1 / self.METRES_PER_TEXEL + self.ORIGIN_TEX[0]
        ty0 = z0 / self.METRES_PER_TEXEL + self.ORIGIN_TEX[1]
        ty1 = z1 / self.METRES_PER_TEXEL + self.ORIGIN_TEX[1]

        bg = Image.new("RGBA", (self.size, self.size), (12, 18, 28, 255))
        cropped = self.atlas.crop((int(math.floor(tx0)), int(math.floor(ty0)), int(math.ceil(tx1)), int(math.ceil(ty1))))
        cropped = cropped.resize((self.size, self.size), Image.Resampling.BILINEAR)
        bg = Image.alpha_composite(bg, cropped)

        xs = np.linspace(x0, x1, self.size)
        zs = np.linspace(z0, z1, self.size)
        gx, gz = np.meshgrid(xs, zs)
        ix = np.rint((gx - self.origin[0]) / self.spacing).astype(int)
        iz = np.rint((gz - self.origin[1]) / self.spacing).astype(int)
        inb = (ix >= 0) & (ix < self.w) & (iz >= 0) & (iz < self.h)
        mask = np.zeros((self.size, self.size), dtype=bool)
        mask[inb] = self.free_goal[iz[inb], ix[inb]]

        tint = np.zeros((self.size, self.size, 4), dtype=np.uint8)
        tint[mask] = [34, 197, 94, 48]
        bg = Image.alpha_composite(bg, Image.fromarray(tint, mode="RGBA")).convert("RGB")
        self._bg_cache[self.mode] = bg
        return bg.copy()


def load_assets_and_v24(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from hierarchical_v24 import load_hierarchical_v24_policy

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    model = load_hierarchical_v24_policy(CKPT_PATH, meta["checkpoint_sha256"], device)
    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import NOOP
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from hierarchical_v24 import HierarchicalTacticalActorV24, lockstep_combat_execution, public_combat_from_response

    model, _, _, static_grid, visible_grid = load_assets_and_v24("cpu")
    p = PRESETS[0]
    env = LocalTacticalGodotEnv("tactical_combat_v1.json", timeout=35.0)
    try:
        loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
        loc.static_region = visible_grid
        loc.static_layer = LAYER_NAME
        resp = env.client.call("reset", seed=p["seed"], tactical_spec={
            "role": "clear_route",
            "start": p["start"],
            "yaw": p["yaw"],
            "goal": [p["goal"][0], 0.0, p["goal"][1]],
            "enemies": p["enemies"],
        })
        goal = GoalSpec(float(p["goal"][0]), float(p["goal"][1]), LAYER_NAME, MAP_ART_SHA, 1).validate_supported(
            map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
        )
        task = NavigationTask(resp["nav"]["episode_id"], goal)
        actor = HierarchicalTacticalActorV24(loc, task, model, "cpu")
        prev = NOOP
        owners = set()
        for _ in range(18):
            obs = public_combat_from_response(resp, prev)
            act, dec = actor.decide(obs)
            owners.add(dec["control_owner"])
            before = resp
            resp = env.client.call("step", action=list(act))
            prev = lockstep_combat_execution(resp, before, act)
        print(json.dumps({
            "status": "v24_smoke_ok",
            "model_schema": model.schema,
            "enemies_spawned": resp["info"]["tactical"]["enemies_spawned"],
            "owners_seen": sorted(owners),
        }, ensure_ascii=False, indent=2))
    finally:
        env.close()
    return 0


def run_gui(check_ui: bool = False) -> int:
    import tkinter as tk
    from tkinter import ttk
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import NOOP
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from hierarchical_v23 import LookSpec
    from hierarchical_v24 import HierarchicalTacticalActorV24, lockstep_combat_execution, public_combat_from_response

    model, s_data, v_data, static_grid, visible_grid = load_assets_and_v24("cpu")
    projector = FullMapProjector(WORKTREE / "nav-assets/lotus.png", s_data, v_data, canvas_size=540)

    if check_ui:
        _ = projector.render_background()
        print(f"v24 Tactical Combat UI check passed: {len(PRESETS)} presets, model={model.schema}")
        return 0

    window = tk.Tk()
    window.title("VALORANT 莲华古城 — Stage N3 (v24) 纯视觉锁敌急停射击 + 无缝续行实战预览")
    window.geometry("1280x840")
    window.minsize(1180, 780)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    ttk.Label(hdr, text="莲华古城战术地图 (左键终点 / Ctrl+左键布设敌Bot / 右键起点)", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")
    for vk, vl in [("zoom_a", "A区"), ("zoom_bc", "B/C区"), ("full_lotus", "全图")]:
        ttk.Button(hdr, text=vl, width=5, command=lambda k=vk: (projector.set_mode(k), redraw_map())).pack(side="right", padx=2)

    canvas = tk.Canvas(left_col, width=540, height=540, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()
    info_lbl = tk.StringVar(value="左键 = 实时改终点 G | Ctrl+左键 = 在点击处添设敌方靶位 (新开局生效，游戏小地图绝不显示敌人!) | Shift+左键 = 架枪点 L")
    ttk.Label(left_col, textvariable=info_lbl, font=("Microsoft YaHei UI", 8), foreground="#0f766e", wraplength=540).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(right_col, text="Stage N3 (v24) 排点移动 · 纯视觉锁敌急停点射 · 击杀无缝续行", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
    ttk.Label(right_col, text="100% 零后台真值泄漏 · 224×224 小地图无敌点 · 遇敌急停消除散布开火 · 清敌自动回水平视线恢复 v23 寻路", font=("Microsoft YaHei UI", 9), foreground="#0369a1").pack(anchor="w", pady=(2, 6))

    pbox = ttk.LabelFrame(right_col, text="COMBO-01 排点交战与纯导航零误开火代表场景", padding=6)
    pbox.pack(fill="x", pady=(0, 6))
    p_names = [p["name"] for p in PRESETS]
    p_var = tk.StringVar(value=p_names[0])
    p_combo = ttk.Combobox(pbox, textvariable=p_var, values=p_names, state="readonly", width=52)
    p_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))

    ui_state = {
        "start_xz": [PRESETS[0]["start"][0], PRESETS[0]["start"][2]],
        "start_yaw": PRESETS[0]["yaw"],
        "goal_xz": list(PRESETS[0]["goal"]),
        "look_spec": dict(PRESETS[0]["look_spec"]),
        "enemies": [dict(e) for e in PRESETS[0]["enemies"]],
        "pose": None,
        "subgoal_step": None,
        "trail": [],
        "bg_photo": None,
        "rgb_photo": None,
        "mm_photo": None,
    }

    cmd_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    stop_ev = threading.Event()

    btn_row = ttk.Frame(right_col)
    btn_row.pack(fill="x", pady=(0, 6))
    status_var = tk.StringVar(value="正在初始化本地 Tactical Godot 3D 引擎与 v24 模型…")
    telem_var = tk.StringVar(value="状态: 待命 | 控制权: - | 视觉敌情概率: 0.0% | 已清敌: 0/0")

    def trigger_preset():
        idx = max(0, p_names.index(p_var.get()))
        pr = PRESETS[idx]
        ui_state["start_xz"] = [pr["start"][0], pr["start"][2]]
        ui_state["start_yaw"] = pr["yaw"]
        ui_state["goal_xz"] = list(pr["goal"])
        ui_state["look_spec"] = dict(pr["look_spec"])
        ui_state["enemies"] = [dict(e) for e in pr["enemies"]]
        redraw_map()
        cmd_q.put(("reset", dict(ui_state)))

    ttk.Button(pbox, text="运行所选场景", command=trigger_preset).pack(side="left")
    ttk.Button(btn_row, text="按当前点位与敌群重开一局", command=lambda: cmd_q.put(("reset", dict(ui_state)))).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="清空自定义敌方Bot(纯导航)", command=lambda: (ui_state["enemies"].clear(), redraw_map(), cmd_q.put(("reset", dict(ui_state))))).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None))).pack(side="left", padx=(0, 4))
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None))).pack(side="left")

    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=660).pack(anchor="w", pady=(2, 2))
    ttk.Label(right_col, textvariable=telem_var, font=("Consolas", 10), foreground="#1e293b").pack(anchor="w", pady=(0, 6))

    cam_box = ttk.LabelFrame(right_col, text="模型真实第一人称 280×150 输入 (右上角实时键鼠/开火状态) & 无敌点纯净 224×224 小地图", padding=6)
    cam_box.pack(fill="both", expand=True)
    rgb_lbl = ttk.Label(cam_box)
    rgb_lbl.pack(side="left", padx=(0, 8))
    mm_lbl = ttk.Label(cam_box)
    mm_lbl.pack(side="left")

    def redraw_map():
        canvas.delete("all")
        bg = projector.render_background()
        ui_state["bg_photo"] = ImageTk.PhotoImage(bg)
        canvas.create_image(0, 0, anchor="nw", image=ui_state["bg_photo"])
        # Draw configured enemy spawn icons on external preview canvas ONLY (never on policy's 224x224 minimap!)
        for idx_e, en in enumerate(ui_state["enemies"]):
            ex, ez = projector.world_to_canvas(en["pos"][0], en["pos"][2])
            canvas.create_oval(ex - 6, ez - 6, ex + 6, ez + 6, fill="#dc2626", outline="#fef08a", width=2)
            canvas.create_text(ex, ez - 11, text=f"敌{idx_e+1}({en.get('move_mode','hold')})", fill="#fca5a5", font=("Microsoft YaHei UI", 8, "bold"))
        if len(ui_state["trail"]) >= 2:
            pts = [coord for wx, wz in ui_state["trail"] for coord in projector.world_to_canvas(wx, wz)]
            canvas.create_line(*pts, fill="#facc15", width=2)
        sx, sz = projector.world_to_canvas(*ui_state["start_xz"])
        canvas.create_oval(sx - 5, sz - 5, sx + 5, sz + 5, fill="#0284c7", outline="white", width=2)
        gx, gz = projector.world_to_canvas(*ui_state["goal_xz"])
        canvas.create_oval(gx - 8, gz - 8, gx + 8, gz + 8, outline="#f43f5e", width=2)
        canvas.create_text(gx, gz - 13, text="终点G", fill="#fda4af", font=("Microsoft YaHei UI", 8, "bold"))
        if ui_state["pose"] and ui_state["pose"]["valid"]:
            px, pz = projector.world_to_canvas(ui_state["pose"]["x"], ui_state["pose"]["z"])
            rad = math.radians(ui_state["pose"]["yaw"])
            hx, hz = px + 14 * math.sin(rad), pz - 14 * math.cos(rad)
            canvas.create_line(px, pz, hx, hz, fill="#22d3ee", width=3, arrow=tk.LAST)

    def annotate_rgb(rgb_np: np.ndarray, act8: tuple[int, ...], owner: str, eprob: float) -> Image.Image:
        im = Image.fromarray(rgb_np).resize((448, 240), Image.Resampling.NEAREST)
        dr = ImageDraw.Draw(im)
        firing = act8[6] == 1
        badge_col = (220, 38, 38) if owner == "combat_engage" else (14, 116, 144)
        dr.rectangle([280, 6, 442, 62], fill=(10, 15, 24), outline=badge_col, width=2)
        keys = []
        if act8[0] == 1: keys.append("W")
        elif act8[0] == 2: keys.append("S")
        if act8[1] == 1: keys.append("A")
        elif act8[1] == 2: keys.append("D")
        if not keys: keys.append("STOP")
        if firing: keys.append("FIRE!")
        if act8[7] == 1: keys.append("RELOAD")
        dr.text((288, 12), f"MODE: {'COMBAT' if owner=='combat_engage' else 'NAV v23'}", fill=(254, 240, 138) if firing else (165, 243, 252))
        dr.text((288, 30), f"KEYS: {'+'.join(keys)}", fill=(248, 113, 113) if firing else (74, 222, 128))
        dr.text((288, 46), f"ENEMY_P: {eprob*100:4.1f}%", fill=(255, 255, 255))
        return im

    def on_left_click(ev):
        wx, wz = projector.canvas_to_world(ev.x, ev.y)
        snapped = projector.snap_if_near(wx, wz)
        if snapped is None:
            return
        # Ctrl + Left-click adds an enemy bot!
        if ev.state & 0x0004:
            by = projector.surface_y(snapped[0], snapped[1])
            dx = ui_state["start_xz"][0] - snapped[0]
            dz = ui_state["start_xz"][1] - snapped[1]
            byaw = math.degrees(math.atan2(dx, -dz))
            ui_state["enemies"].append({"pos": [snapped[0], by, snapped[1]], "yaw": round(byaw, 1), "move_mode": "hold", "fire": False})
            redraw_map()
            status_var.set(f"已在 ({snapped[0]:.1f}, {snapped[1]:.1f}) 添加守角敌方 Bot（共 {len(ui_state['enemies'])} 名），点“按当前点位重开”生效！")
            return
        if ev.state & 0x0001:
            ui_state["look_spec"] = {"mode": "hold_point", "look_at_xz": [snapped[0], snapped[1]], "revision": int(time.time() * 10) % 10000}
            cmd_q.put(("look", dict(ui_state["look_spec"])))
            return
        ui_state["goal_xz"] = [snapped[0], snapped[1]]
        redraw_map()
        cmd_q.put(("goal", [snapped[0], snapped[1]]))

    def on_right_click(ev):
        wx, wz = projector.canvas_to_world(ev.x, ev.y)
        snapped = projector.snap_if_near(wx, wz)
        if snapped is None:
            return
        ui_state["start_xz"] = [snapped[0], snapped[1]]
        redraw_map()
        cmd_q.put(("reset", dict(ui_state)))

    canvas.bind("<Button-1>", on_left_click)
    canvas.bind("<Button-3>", on_right_click)

    def worker_fn():
        env = None
        try:
            env = LocalTacticalGodotEnv("tactical_combat_v1.json", timeout=40.0)
            loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
            loc.static_region = visible_grid
            loc.static_layer = LAYER_NAME

            active, paused = False, False
            task, actor, resp = None, None, None
            prev = NOOP
            step_i = 0

            def do_reset(st):
                nonlocal active, paused, task, actor, resp, prev, step_i
                sx, sz = st["start_xz"]
                sy = projector.surface_y(sx, sz)
                gx, gz = st["goal_xz"]
                gy = projector.surface_y(gx, gz)
                loc.previous_match = None
                resp = env.client.call("reset", seed=735100 + int(time.time()) % 900, tactical_spec={
                    "role": "clear_route",
                    "start": [sx, sy, sz],
                    "yaw": float(st["start_yaw"]),
                    "goal": [gx, gy, gz],
                    "goal_radius": 0.9,
                    "initial_ammo": 25,
                    "enemies": st["enemies"],
                })
                goal = GoalSpec(float(gx), float(gz), LAYER_NAME, MAP_ART_SHA, 1).validate_supported(
                    map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
                )
                ls = st.get("look_spec") or {"mode": "auto"}
                ls_obj = LookSpec(mode=ls.get("mode", "auto"), look_at_xz=tuple(ls["look_at_xz"]) if ls.get("look_at_xz") else None)
                task = NavigationTask(resp["nav"]["episode_id"], goal)
                actor = HierarchicalTacticalActorV24(loc, task, model, "cpu", look_spec=ls_obj)
                prev = NOOP
                step_i = 0
                active, paused = True, False
                ui_q.put(("reset_ok", f"v24 实战运行中：({sx:.1f}, {sz:.1f}) -> ({gx:.1f}, {gz:.1f}) | 场内敌方 Bot: {len(st['enemies'])} 名"))

            do_reset(dict(ui_state))
            while not stop_ev.is_set():
                idle = (not active) or paused or (task is not None and task.state in ("arrived", "failed"))
                try:
                    c, p = cmd_q.get(timeout=0.05 if idle else 0.001)
                except queue.Empty:
                    c, p = None, None
                if c == "quit":
                    break
                elif c == "reset":
                    do_reset(p)
                    continue
                elif c == "goal" and active and task is not None:
                    ng = GoalSpec(float(p[0]), float(p[1]), LAYER_NAME, MAP_ART_SHA, task.goal.revision + 1).validate_supported(
                        map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=static_grid
                    )
                    task.replace_goal(ng)
                    paused = False
                    ui_q.put(("status", f"已无缝切换终点 -> ({p[0]:.1f}, {p[1]:.1f})"))
                    continue
                elif c == "look" and actor is not None:
                    actor.set_look_spec(LookSpec(mode=p.get("mode", "auto"), look_at_xz=tuple(p["look_at_xz"]) if p.get("look_at_xz") else None, revision=p.get("revision", 2)))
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
                obs = public_combat_from_response(resp, prev)
                act, dec = actor.decide(obs)
                before = resp
                resp = env.client.call("step", action=list(act))
                prev = lockstep_combat_execution(resp, before, act)
                step_i += 1
                tac = resp["info"]["tactical"]
                ui_q.put(("step", {
                    "pose": dec["pose"],
                    "act": act,
                    "owner": dec["control_owner"],
                    "eprob": dec["enemy_prob"],
                    "spawned": tac["enemies_spawned"],
                    "killed": tac["enemies_spawned"] - tac["enemies_alive"],
                    "stat_shots": tac["stationary_shots"],
                    "mov_shots": tac["moving_shots"],
                    "state": task.state,
                    "rgb": obs.rgb.copy() if step_i % 2 == 1 else None,
                    "mm": obs.minimap.copy() if step_i % 2 == 1 else None,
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
        try:
            while True:
                k, v = ui_q.get_nowait()
                if k == "reset_ok":
                    ui_state["trail"].clear()
                    status_var.set(v)
                    redraw_map()
                elif k == "status":
                    status_var.set(v)
                elif k == "step":
                    ui_state["pose"] = v["pose"]
                    if v["pose"]["valid"]:
                        ui_state["trail"].append((v["pose"]["x"], v["pose"]["z"]))
                    telem_var.set(
                        f"状态: {v['state']} | 控制权: {v['owner']} | 视觉敌情: {v['eprob']*100:4.1f}% | "
                        f"已清敌: {v['killed']}/{v['spawned']} | 急停精准弹/移动弹: {v['stat_shots']}/{v['mov_shots']}"
                    )
                    if v["state"] == "arrived":
                        status_var.set(f"任务完成！已清敌 {v['killed']}/{v['spawned']} 并无缝抵达终点停稳！左键可继续点新目标！")
                    if v["rgb"] is not None:
                        ui_state["rgb_photo"] = ImageTk.PhotoImage(annotate_rgb(v["rgb"], v["act"], v["owner"], v["eprob"]))
                        rgb_lbl.configure(image=ui_state["rgb_photo"])
                        ui_state["mm_photo"] = ImageTk.PhotoImage(Image.fromarray(v["mm"]).resize((224, 224), Image.Resampling.NEAREST))
                        mm_lbl.configure(image=ui_state["mm_photo"])
                    redraw_map()
        except queue.Empty:
            pass
        if not stop_ev.is_set():
            window.after(40, poll_ui)

    redraw_map()
    window.protocol("WM_DELETE_WINDOW", lambda: (stop_ev.set(), cmd_q.put(("quit", None)), window.destroy()))
    window.after(40, poll_ui)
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
