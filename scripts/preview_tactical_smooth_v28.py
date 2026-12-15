"""Interactive Windows local preview for Stage v28 (R139):
Continuous Human-Smooth USB-HID Keyboard/Mouse Control Chassis + 60Hz Sub-Tick Interpolation +
Kinematic Minimap Pose Filter + Biomechanical Anti-Jitter + Zero-Privilege 2D Shadow-Frontier Blind-Corner Pie-Slicing.

Strict Zero-Privilege Runtime (`tactical-round-public-v1` / `navigation-tactical-smooth-lotus-v28`):
- Actor `HierarchicalTacticalSmoothPPOActorV28` consumes ONLY `PublicRoundObservation` (`280x150` RGB + visible HUD + `224x224` clean minimap + own executed action) + public `RoundTaskIntent`.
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

import numpy as np
from PIL import Image, ImageDraw, ImageTk

_HERE = Path(__file__).resolve().parent
if (_HERE / "fit_v28_result.json").exists():
    PREVIEW_DIR = _HERE
    REPO_ROOT = PREVIEW_DIR.parents[1]
else:
    REPO_ROOT = _HERE.parent
    PREVIEW_DIR = Path(os.environ.get("VALAB_PREVIEW_DIR", str(REPO_ROOT / "runs" / "local-r130-preview")))
WORKTREE = REPO_ROOT if (REPO_ROOT / "nav-assets").exists() else (REPO_ROOT / "runs" / "nav-minimap-20261206" / "worktree")
TAC_ENV_ROOT = PREVIEW_DIR / "tactical_env_root"
PY_OVERLAY = PREVIEW_DIR / "py-overlay"

_EXTRA_PATHS = [str(PREVIEW_DIR), str(WORKTREE / "src"), str(PY_OVERLAY)]
if (REPO_ROOT / "src" / "valorant_lab" / "navigation").exists():
    _EXTRA_PATHS.insert(0, str(REPO_ROOT / "src"))
sys.path[:0] = _EXTRA_PATHS

META_PATH = PREVIEW_DIR / "fit_v28_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME = "lotus-full-ground"

PRESETS = [
    {
        "name": "【v28 丝滑拟人键鼠 · 路过死角近大远小主动切角反杀老六】A主道推进 -> 2D阴影边界自动切角揪出墙后实弹老六 -> 秒停爆头下包",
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
    {
        "name": "【v28 拆包架枪守口 · A点回防遇实弹偷袭秒停反杀续拆】未知包位视觉寻包 -> 按4同时平视架死要道 -> 闪击偷袭者无缝续拆!",
        "role": "defender_retake",
        "site": "A",
        "start": [-16.00, 0.0, 4.00],
        "yaw": 95.0,
        "initial_hp": 100,
        "initial_shield": 50,
        "post_plant_time_s": 42.0,
        "intent": {"role": "defender_retake", "site": "A", "plant_spot_xz": None, "cover_anchor_xz": None, "watch_choke_xz": [-3.00, 12.60]},
        "spike_planted_pos": [1.60, 0.0, 4.20],
        "ally": None,
        "enemies": [
            {"pos": [-2.40, 0.0, 4.40], "yaw": -85.0, "move_mode": "hold", "fire": True, "tier": 2},
            {"pos": [-3.00, 0.0, 12.60], "yaw": 160.0, "move_mode": "push_on_defuse", "trigger_progress_s": 2.10, "trigger_delay_s": 0.05, "waypoints": [[0.2, 0.0, 7.2]], "move_speed": 4.6, "fire": True, "tier": 2},
        ],
        "seed": 798102,
    },
    {
        "name": "【v28 友军突破协同 · A点清点下包守包】跟随青绿队友静步推进 -> 60Hz丝滑微调急停反杀守军 -> 4s下包胜回防",
        "role": "attacker",
        "site": "A",
        "start": [-13.20, 0.0, 18.00],
        "yaw": 165.0,
        "initial_hp": 100,
        "initial_shield": 50,
        "post_plant_time_s": 45.0,
        "intent": {"role": "attacker", "site": "A", "plant_spot_xz": [1.40, 3.80], "cover_anchor_xz": [5.80, 4.80], "watch_choke_xz": [-3.00, 12.60]},
        "spike_planted_pos": None,
        "ally": {"pos": [-11.40, 0.0, 13.80], "yaw": 150.0, "waypoints": [[-5.0, 0.0, 10.2], [0.6, 0.0, 4.6]], "move_speed": 4.4, "pause_at_each_s": 0.45},
        "enemies": [
            {"pos": [-1.20, 0.0, 4.80], "yaw": -115.0, "move_mode": "hold", "fire": True, "tier": 2},
            {"pos": [-11.50, 0.0, 3.80], "yaw": 95.0, "move_mode": "push_on_plant", "trigger_delay_s": 1.0, "waypoints": [[-5.0, 0.0, 4.0], [0.8, 0.0, 4.2]], "move_speed": 4.4, "fire": True, "tier": 2},
        ],
        "seed": 785101,
    },
    {
        "name": "【v28 零抽搐横移拉扯 · 1v2 双人交叉火力防守架枪 A点】东侧掩体丝滑巡航 -> 稳定横移急停连斩两名实弹突击手",
        "role": "defender_hold",
        "site": "A",
        "start": [0.00, 0.0, -8.20],
        "yaw": 175.0,
        "initial_hp": 100,
        "initial_shield": 50,
        "post_plant_time_s": 45.0,
        "intent": {"role": "defender_hold", "site": "A", "plant_spot_xz": None, "cover_anchor_xz": [5.80, 4.80], "watch_choke_xz": [-3.00, 12.60]},
        "spike_planted_pos": None,
        "ally": None,
        "enemies": [
            {"pos": [-8.40, 0.0, 16.50], "yaw": 145.0, "move_mode": "push_after_s", "trigger_delay_s": 2.4, "waypoints": [[-3.0, 0.0, 12.6], [1.4, 0.0, 5.0]], "move_speed": 4.3, "fire": True, "tier": 2},
            {"pos": [-11.20, 0.0, 18.00], "yaw": 145.0, "move_mode": "push_after_s", "trigger_delay_s": 4.8, "waypoints": [[-3.0, 0.0, 12.6], [1.8, 0.0, 4.6]], "move_speed": 4.3, "fire": True, "tier": 2},
        ],
        "seed": 785103,
    },
    {
        "name": "【v28 残局高压 · 55HP残血 + 25s读秒 B点跨区切角回防拆包】远墙切角清掉B区死角守军 -> 视觉锁定爆能器读秒强拆!",
        "role": "defender_retake",
        "site": "B",
        "start": [-46.20, 1.0, 10.20],
        "yaw": 175.0,
        "initial_hp": 55,
        "initial_shield": 0,
        "post_plant_time_s": 25.0,
        "intent": {"role": "defender_retake", "site": "B", "plant_spot_xz": None, "cover_anchor_xz": None, "watch_choke_xz": [-48.50, 24.50]},
        "spike_planted_pos": [-45.00, -0.95, 18.60],
        "ally": None,
        "enemies": [
            {"pos": [-50.80, -0.95, 19.00], "yaw": 85.0, "move_mode": "hold", "fire": True, "tier": 1},
        ],
        "seed": 785104,
    },
]


def load_assets_and_v28(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from hierarchical_v28_smooth import load_hierarchical_v28_policy

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    ckpt_p = PREVIEW_DIR / meta["checkpoint"]
    model = load_hierarchical_v28_policy(ckpt_p, meta["checkpoint_sha256"], device)
    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, meta, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from v24_preview_candidate import LocalTacticalGodotEnv
    from hierarchical_v25 import PUBLIC_SITE_CENTERS, RoundTaskIntent, lockstep_round_execution, public_round_from_response
    from hierarchical_v28_smooth import HierarchicalTacticalSmoothPPOActorV28, extract_executed_continuous_look_from_lockstep

    model, meta, s_data, _, _, visible_grid = load_assets_and_v28("cpu")
    p = PRESETS[0]
    env = LocalTacticalGodotEnv("tactical_round_v1.json", timeout=35.0)
    try:
        loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
        loc.static_region = visible_grid
        loc.static_layer = LAYER_NAME
        resp = env.client.call("reset", seed=p["seed"], tactical_spec={
            "role": p["role"],
            "site": p["site"],
            "start": p["start"],
            "yaw": p["yaw"],
            "initial_hp": p["initial_hp"],
            "initial_shield": p["initial_shield"],
            "round_time_s": 50.0,
            "post_plant_time_s": p["post_plant_time_s"],
            "ally": p["ally"],
            "enemies": p["enemies"],
        })
        it = p["intent"]
        intent = RoundTaskIntent(
            role=it["role"],
            site=it["site"],
            plant_spot_xz=tuple(it["plant_spot_xz"]) if it["plant_spot_xz"] else None,
            cover_anchor_xz=tuple(it["cover_anchor_xz"]) if it["cover_anchor_xz"] else None,
            watch_choke_xz=tuple(it["watch_choke_xz"]) if it["watch_choke_xz"] else None,
        )
        sc = PUBLIC_SITE_CENTERS[intent.site]
        goal = GoalSpec(float(sc[0]), float(sc[1]), LAYER_NAME, MAP_ART_SHA, 1).validate_supported(
            map_version=MAP_ART_SHA, layer=LAYER_NAME, static_region=visible_grid
        )
        task = NavigationTask(resp["nav"]["episode_id"], goal)
        actor = HierarchicalTacticalSmoothPPOActorV28(loc, task, intent, model, "cpu", shadow_static_data=s_data)
        prev_exec = None
        exec_lk = None
        phases = set()
        subtick_dyaws = []
        for _ in range(18):
            obs9 = public_round_from_response(resp, prev_exec)
            act9, dec = actor.decide(obs9, executed_look_deg=exec_lk)
            phases.add(dec["phase"])
            before = resp
            resp = env.client.call("step", action=list(act9), look_deg=list(dec["look_deg"]))
            exec_lk = extract_executed_continuous_look_from_lockstep(resp)
            for tk in (resp.get("nav_execution") or {}).get("ticks") or []:
                subtick_dyaws.append(round(float(tk.get("dyaw", 0.0)), 3))
            prev_exec = lockstep_round_execution(resp, before, act9)
        print(json.dumps({
            "status": "v28_smooth_hid_pieslice_smoke_ok",
            "round": meta.get("round", "R139_v28"),
            "checkpoint": meta["checkpoint"],
            "model_schema": model.schema,
            "phases_seen": sorted(phases),
            "sample_60hz_subtick_dyaws": subtick_dyaws[:9],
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
    from hierarchical_v25 import PUBLIC_SITE_CENTERS, RoundTaskIntent, lockstep_round_execution, public_round_from_response
    from hierarchical_v28_smooth import HierarchicalTacticalSmoothPPOActorV28, extract_executed_continuous_look_from_lockstep

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, s_data, v_data, _, visible_grid = load_assets_and_v28(dev)
    if dev == "cuda":
        model.optimize_for_realtime_inference("cuda")
    projector = FullMapProjector(WORKTREE / "nav-assets/lotus.png", s_data, v_data, canvas_size=540)
    if check_ui:
        _ = projector.render_background()
        print(f"Stage v28 Smooth HID + Pie-Slice UI check passed: {len(PRESETS)} presets, ckpt={meta['checkpoint']}, device={dev}")
        return 0

    cand_tag = meta.get("round", "v28_R139")
    window = tk.Tk()
    window.title(f"VALORANT 莲华古城 — Stage v28 ({cand_tag}) 60Hz丝滑拟人键鼠 · 近大远小2D阴影盲区切角 · 实弹PPO预览")
    window.geometry("1310x865")
    window.minsize(1195, 795)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    ttk.Label(hdr, text="莲华古城全图态势 & 2D盲区阴影切角射线 (Ctrl+左键加敌Bot / 右键改起点)", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")

    bg_cache: dict[str, Image.Image] = {}

    def set_zoom(mode_k: str):
        projector.set_mode(mode_k)
        redraw_map()

    for vk, vl in [("zoom_a", "A区"), ("zoom_bc", "B/C区"), ("full_lotus", "全图")]:
        ttk.Button(hdr, text=vl, width=5, command=lambda k=vk: set_zoom(k)).pack(side="right", padx=2)

    canvas = tk.Canvas(left_col, width=540, height=540, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()
    ttk.Label(
        left_col,
        text="100% 零后台真值泄漏：仅凭公开静态可走地图 + 自身历史视锥射线构建2D阴影地图，路过墙后死角自动偏向远墙并切角扫清老六（洋红射线=当前切角焦点）！",
        font=("Microsoft YaHei UI", 8),
        foreground="#0f766e",
        wraplength=540,
    ).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(right_col, text=f"Stage v28 ({cand_tag}) 连续相对鼠标 USB-HID · 60Hz 子帧插值防抖 · 盲区主动切角全闭环", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
    ttk.Label(right_col, text="消除 9 档离散视角跳变与左右抽搐 · 拆下包平视架口防偷袭 · 物理级丝滑拟人操控", font=("Microsoft YaHei UI", 9), foreground="#0369a1").pack(anchor="w", pady=(2, 6))

    pbox = ttk.LabelFrame(right_col, text="Stage v28 丝滑拟人键鼠 & 盲区切角实弹场景", padding=6)
    pbox.pack(fill="x", pady=(0, 6))
    p_names = [p["name"] for p in PRESETS]
    p_var = tk.StringVar(value=p_names[0])
    p_combo = ttk.Combobox(pbox, textvariable=p_var, values=p_names, state="readonly", width=56)
    p_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))

    livefire_var = tk.BooleanVar(value=True)
    ui_state = {
        "preset": dict(PRESETS[0]),
        "enemies": [dict(e) for e in PRESETS[0]["enemies"]],
        "pose": None,
        "pie_active": False,
        "pie_look_xz": None,
        "trail": [],
        "bg_photo": None,
        "rgb_photo": None,
        "mm_photo": None,
    }
    cmd_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    stop_ev = threading.Event()

    def build_enemies_payload():
        return [{**dict(e), "fire": bool(livefire_var.get())} for e in ui_state["enemies"]]

    def trigger_preset():
        idx = max(0, p_names.index(p_var.get()))
        pr = dict(PRESETS[idx])
        ui_state["preset"] = pr
        ui_state["enemies"] = [dict(e) for e in pr["enemies"]]
        projector.set_mode("zoom_bc" if pr["site"] == "B" else "zoom_a")
        redraw_map()
        cmd_q.put(("reset", (dict(pr), build_enemies_payload())))

    ttk.Button(pbox, text="运行所选回合", command=trigger_preset).pack(side="left")
    btn_row = ttk.Frame(right_col)
    btn_row.pack(fill="x", pady=(0, 6))
    ttk.Button(btn_row, text="重开当前回合", command=lambda: cmd_q.put(("reset", (dict(ui_state["preset"]), build_enemies_payload())))).pack(side="left", padx=(0, 6))
    ttk.Checkbutton(btn_row, text="敌方Bot实弹开火(Live-Fire)", variable=livefire_var).pack(side="left", padx=(0, 10))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None))).pack(side="left", padx=(0, 4))
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None))).pack(side="left")

    status_var = tk.StringVar(value=f"正在启动本地 v28 60Hz Smooth Tactical Godot 引擎与 {cand_tag} 模型…")
    telem_var = tk.StringVar(value="阶段: 待命 | 视角: (0.00°, 0.00°) | HID: (0, 0) | 盲区切角: OFF | 清敌: 0/0")
    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=700).pack(anchor="w", pady=(2, 2))
    ttk.Label(right_col, textvariable=telem_var, font=("Consolas", 10), foreground="#1e293b").pack(anchor="w", pady=(0, 6))

    cam_box = ttk.LabelFrame(right_col, text="280×150 第一人称输入 (右上角实时显示连续视角微调、USB-HID 脉冲与切角状态) & 224×224 无敌点小地图", padding=6)
    cam_box.pack(fill="both", expand=True)
    rgb_lbl = ttk.Label(cam_box)
    rgb_lbl.pack(side="left", padx=(0, 8))
    mm_lbl = ttk.Label(cam_box)
    mm_lbl.pack(side="left")

    def redraw_map():
        canvas.delete("all")
        m_key = getattr(projector, "mode", "zoom_a")
        if m_key not in bg_cache:
            bg_cache[m_key] = projector.render_background()
        ui_state["bg_photo"] = ImageTk.PhotoImage(bg_cache[m_key])
        canvas.create_image(0, 0, anchor="nw", image=ui_state["bg_photo"])
        pr = ui_state["preset"]
        if pr.get("ally"):
            ax, az = projector.world_to_canvas(pr["ally"]["pos"][0], pr["ally"]["pos"][2])
            canvas.create_oval(ax - 6, az - 6, ax + 6, az + 6, fill="#10b981", outline="white", width=2)
            canvas.create_text(ax, az - 11, text="友军(突破)", fill="#6ee7b7", font=("Microsoft YaHei UI", 8, "bold"))
        for idx_e, en in enumerate(ui_state["enemies"]):
            ex, ez = projector.world_to_canvas(en["pos"][0], en["pos"][2])
            canvas.create_oval(ex - 6, ez - 6, ex + 6, ez + 6, fill="#dc2626", outline="#fef08a", width=2)
            canvas.create_text(ex, ez - 11, text=f"实弹敌{idx_e+1}" if livefire_var.get() else f"靶敌{idx_e+1}", fill="#fca5a5", font=("Microsoft YaHei UI", 8, "bold"))
        if pr.get("spike_planted_pos"):
            bx, bz = projector.world_to_canvas(pr["spike_planted_pos"][0], pr["spike_planted_pos"][2])
            canvas.create_rectangle(bx - 6, bz - 6, bx + 6, bz + 6, fill="#f59e0b", outline="#fef08a", width=2)
        if len(ui_state["trail"]) >= 2:
            pts = [coord for wx, wz in ui_state["trail"] for coord in projector.world_to_canvas(wx, wz)]
            canvas.create_line(*pts, fill="#facc15", width=2)
        sx, sz = projector.world_to_canvas(pr["start"][0], pr["start"][2])
        canvas.create_oval(sx - 5, sz - 5, sx + 5, sz + 5, fill="#0284c7", outline="white", width=2)
        if ui_state["pose"] and ui_state["pose"]["valid"]:
            px, pz = projector.world_to_canvas(ui_state["pose"]["x"], ui_state["pose"]["z"])
            if ui_state["pie_active"] and ui_state["pie_look_xz"] is not None:
                tx, tz = projector.world_to_canvas(ui_state["pie_look_xz"][0], ui_state["pie_look_xz"][1])
                canvas.create_line(px, pz, tx, tz, fill="#f472b6", width=2, dash=(4, 2))
                canvas.create_oval(tx - 5, tz - 5, tx + 5, tz + 5, outline="#f472b6", width=2)
            rad = math.radians(ui_state["pose"]["yaw"])
            hx, hz = px + 15 * math.sin(rad), pz - 15 * math.cos(rad)
            canvas.create_line(px, pz, hx, hz, fill="#22d3ee", width=3, arrow=tk.LAST)

    def annotate_rgb(rgb_np: np.ndarray, act9: tuple[int, ...], phase: str, look_deg: tuple[float, float], hid_mouse: tuple[int, int], pie_active: bool, under_fire: bool) -> Image.Image:
        im = Image.fromarray(rgb_np).resize((448, 240), Image.Resampling.BILINEAR)
        dr = ImageDraw.Draw(im)
        firing = act9[6] == 1
        holding_use = act9[8] == 1
        bcol = (239, 68, 68) if (under_fire or firing) else ((244, 114, 182) if pie_active else ((245, 158, 11) if holding_use else (16, 185, 129)))
        dr.rectangle([246, 6, 442, 78], fill=(10, 15, 24), outline=bcol, width=2)
        keys = []
        if act9[0] == 1: keys.append("W")
        elif act9[0] == 2: keys.append("S")
        if act9[1] == 1: keys.append("A")
        elif act9[1] == 2: keys.append("D")
        if act9[2] == 1: keys.append("WALK")
        elif act9[2] == 2: keys.append("CROUCH")
        if not keys: keys.append("STOP")
        if firing: keys.append("FIRE!")
        if holding_use: keys.append("USE(4)!")
        dr.text((252, 10), f"v28: {phase[:19]}", fill=(254, 240, 138))
        dr.text((252, 26), f"KEY: {'+'.join(keys)[:19]}", fill=(248, 113, 113) if firing else (74, 222, 128))
        dr.text((252, 42), f"LOOK:{look_deg[0]:+5.2f}°, {look_deg[1]:+5.2f}°", fill=(225, 240, 255))
        tag = f"HID:({hid_mouse[0]:+d},{hid_mouse[1]:+d})" + (" [PIE!]" if pie_active else "")
        dr.text((252, 58), tag, fill=(244, 114, 182) if pie_active else (148, 163, 184))
        return im

    def on_left_click(ev):
        if not (ev.state & 0x0004):
            return
        wx, wz = projector.canvas_to_world(ev.x, ev.y)
        snapped = projector.snap_if_near(wx, wz)
        if snapped is None:
            return
        by = projector.surface_y(snapped[0], snapped[1])
        pr = ui_state["preset"]
        byaw = math.degrees(math.atan2(pr["start"][0] - snapped[0], -(pr["start"][2] - snapped[1])))
        ui_state["enemies"].append({"pos": [snapped[0], by, snapped[1]], "yaw": round(byaw, 1), "move_mode": "hold", "fire": bool(livefire_var.get()), "tier": 2})
        redraw_map()
        status_var.set(f"已添设敌方实弹老六 Bot ({snapped[0]:.1f}, {snapped[1]:.1f})，点“重开当前回合”即刻体验主动切角反杀！")

    def on_right_click(ev):
        wx, wz = projector.canvas_to_world(ev.x, ev.y)
        snapped = projector.snap_if_near(wx, wz)
        if snapped is None:
            return
        sy = projector.surface_y(snapped[0], snapped[1])
        ui_state["preset"]["start"] = [snapped[0], sy, snapped[1]]
        redraw_map()
        cmd_q.put(("reset", (dict(ui_state["preset"]), build_enemies_payload())))

    canvas.bind("<Button-1>", on_left_click)
    canvas.bind("<Button-3>", on_right_click)

    def worker_fn():
        env = None
        try:
            env = LocalTacticalGodotEnv("tactical_round_v1.json", timeout=40.0)
            loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
            loc.static_region = visible_grid
            loc.static_layer = LAYER_NAME

            active, paused = False, False
            actor, resp, prev_exec, exec_lk = None, None, None, None

            def do_reset(payload):
                nonlocal active, paused, actor, resp, prev_exec, exec_lk
                pr, en_list = payload
                loc.previous_match = None
                resp = env.client.call("reset", seed=int(pr["seed"]) + int(time.time()) % 50, tactical_spec={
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
                goal = GoalSpec(float(sc[0]), float(sc[1]), LAYER_NAME, MAP_ART_SHA, 1)
                task = NavigationTask(resp["nav"]["episode_id"], goal)
                actor = HierarchicalTacticalSmoothPPOActorV28(loc, task, intent, model, dev, shadow_static_data=s_data)
                prev_exec = None
                exec_lk = None
                active, paused = True, False
                ui_q.put(("reset_ok", f"v28 丝滑拟人操控运行中：{pr['name']}"))

            do_reset((dict(ui_state["preset"]), build_enemies_payload()))
            while not stop_ev.is_set():
                tac_end = bool(resp and (resp["terminated"] or resp["truncated"] or resp["info"]["tactical"]["round_ended"]))
                idle = (not active) or paused or tac_end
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
                obs9 = public_round_from_response(resp, prev_exec)
                act9, dec = actor.decide(obs9, executed_look_deg=exec_lk)
                before = resp
                resp = env.client.call("step", action=list(act9), look_deg=list(dec["look_deg"]))
                exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                prev_exec = lockstep_round_execution(resp, before, act9)
                info = resp["info"]
                tac = info["tactical"]
                ui_q.put(("step", {
                    "pose": dec["pose"],
                    "act9": act9,
                    "phase": dec["phase"],
                    "look_deg": dec["look_deg"],
                    "hid_mouse": dec["hid_mouse"],
                    "pie_active": bool(dec.get("pie_active", False)),
                    "pie_look_xz": dec.get("pie_look_xz"),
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
        latest_step = None
        try:
            while True:
                k, v = ui_q.get_nowait()
                if k == "reset_ok":
                    ui_state["trail"].clear()
                    ui_state["pie_active"] = False
                    ui_state["pie_look_xz"] = None
                    status_var.set(v)
                    redraw_map()
                elif k == "status":
                    status_var.set(v)
                elif k == "step":
                    if v["pose"]["valid"]:
                        ui_state["trail"].append((v["pose"]["x"], v["pose"]["z"]))
                    latest_step = v
        except queue.Empty:
            pass

        if latest_step is not None:
            v = latest_step
            ui_state["pose"] = v["pose"]
            ui_state["pie_active"] = v["pie_active"]
            ui_state["pie_look_xz"] = v["pie_look_xz"]
            lk = v["look_deg"]
            hm = v["hid_mouse"]
            pie_str = "ACTIVE(切角扫清中)" if v["pie_active"] else "CLEAR"
            telem_var.set(
                f"阶段:{v['phase']} | HP:{v['hp']}+{v['shield']} | 视角:({lk[0]:+5.2f}°,{lk[1]:+5.2f}°) | "
                f"HID:({hm[0]:+d},{hm[1]:+d}) | 盲区:{pie_str} | 清敌:{v['killed']}/{v['spawned']}"
            )
            if v["round_ended"]:
                res_txt = "回合胜利 (ROUND WON)!" if v["round_won"] else "回合失利"
                status_var.set(f"{res_txt} 结局: {v['outcome']} | 剩余HP:{v['hp']}+{v['shield']} | 清敌 {v['killed']}/{v['spawned']}")
            ui_state["rgb_photo"] = ImageTk.PhotoImage(
                annotate_rgb(v["rgb"], v["act9"], v["phase"], lk, hm, v["pie_active"], v["under_fire"])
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
