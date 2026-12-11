"""Interactive Windows local preview for Stage N4 (v25 / R136):
Full Tactical 9D Spike Round Closed Loop — Attacker Clear & 4.0s Plant + Post-Plant Cover Hold,
Defender Rotate & Anchor Hold, and Cross-Map Retake + Pure-Visual 3D Spike Search & 7.0s/3.5s Defuse Interrupt/Resume.

Strict Zero-Privilege Runtime (`tactical-round-public-v1`):
- Actor `HierarchicalTacticalRoundActorV25` consumes ONLY `PublicRoundObservation` (`280x150` RGB + visible HUD + `224x224` clean minimap + own 9D executed action) + public `RoundTaskIntent`.
- Never receives hidden enemy coordinates or exact planted Spike coordinates (`plant_spot_xz=None` during `defender_retake`).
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

CKPT_PATH = PREVIEW_DIR / "checkpoint-tactical-round-lotus-v25.pt"
META_PATH = PREVIEW_DIR / "fit_v25_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME = "lotus-full-ground"

PRESETS = [
    {
        "name": "【进攻下包守包 A点】A主道清点进包点 -> 4.0s按住安装爆能器 -> 转掩体架枪击毙回防Bot",
        "role": "attacker",
        "site": "A",
        "start": [-13.20, 0.0, 18.00],
        "yaw": 165.0,
        "intent": {"role": "attacker", "site": "A", "plant_spot_xz": [1.40, 3.80], "cover_anchor_xz": [5.80, 4.80], "watch_choke_xz": [-3.00, 12.60]},
        "spike_planted_pos": None,
        "enemies": [
            {"pos": [-1.20, 0.0, 4.80], "yaw": -115.0, "move_mode": "hold", "fire": False},
            {"pos": [-11.50, 0.0, 3.80], "yaw": 95.0, "move_mode": "push_on_plant", "trigger_delay_s": 1.0, "waypoints": [[-5.0, 0.0, 4.0], [0.8, 0.0, 4.2]], "move_speed": 4.3, "fire": False},
        ],
        "seed": 765101,
    },
    {
        "name": "【跨区回防拆包+中途反杀续拆 A点】未知下包坐标纯视觉寻包 -> 3.65s过半拆包遇偷袭 -> 松手急停反杀 -> 续拆半程通关!",
        "role": "defender_retake",
        "site": "A",
        "start": [-16.00, 0.0, 4.00],
        "yaw": 95.0,
        "intent": {"role": "defender_retake", "site": "A", "plant_spot_xz": None, "cover_anchor_xz": None, "watch_choke_xz": None},
        "spike_planted_pos": [1.60, 0.0, 4.20],
        "enemies": [
            {"pos": [-2.40, 0.0, 4.40], "yaw": -85.0, "move_mode": "hold", "fire": False},
            {"pos": [-3.00, 0.0, 12.60], "yaw": 160.0, "move_mode": "push_on_defuse", "trigger_progress_s": 3.65, "trigger_delay_s": 0.05, "waypoints": [[0.2, 0.0, 7.2]], "move_speed": 4.6, "fire": False},
        ],
        "seed": 765102,
    },
    {
        "name": "【防守转点架枪 A点】从A后包点转至东侧掩体 -> 架死A主道入口 -> 急停歼灭两波推进进攻方",
        "role": "defender_hold",
        "site": "A",
        "start": [0.00, 0.0, -8.20],
        "yaw": 175.0,
        "intent": {"role": "defender_hold", "site": "A", "plant_spot_xz": None, "cover_anchor_xz": [5.80, 4.80], "watch_choke_xz": [-3.00, 12.60]},
        "spike_planted_pos": None,
        "enemies": [
            {"pos": [-8.40, 0.0, 16.50], "yaw": 145.0, "move_mode": "push_after_s", "trigger_delay_s": 2.4, "waypoints": [[-3.0, 0.0, 12.6], [1.4, 0.0, 5.0]], "move_speed": 4.3, "fire": False},
            {"pos": [-11.20, 0.0, 18.00], "yaw": 145.0, "move_mode": "push_after_s", "trigger_delay_s": 5.0, "waypoints": [[-3.0, 0.0, 12.6], [1.8, 0.0, 4.6]], "move_speed": 4.3, "fire": False},
        ],
        "seed": 765103,
    },
    {
        "name": "【进攻下包守包 B点】B主道清点突入B包点 -> 4.0s下包 -> 转东侧掩体击毙回防Bot",
        "role": "attacker",
        "site": "B",
        "start": [-54.80, -0.95, 28.20],
        "yaw": 155.0,
        "intent": {"role": "attacker", "site": "B", "plant_spot_xz": [-45.00, 18.60], "cover_anchor_xz": [-44.20, 17.20], "watch_choke_xz": [-48.50, 24.50]},
        "spike_planted_pos": None,
        "enemies": [
            {"pos": [-46.80, -0.95, 19.00], "yaw": -25.0, "move_mode": "hold", "fire": False},
            {"pos": [-48.50, -0.95, 26.80], "yaw": 175.0, "move_mode": "push_on_plant", "trigger_delay_s": 1.0, "waypoints": [[-46.8, -0.95, 19.0], [-45.0, -0.95, 18.6]], "move_speed": 4.4, "fire": False},
        ],
        "seed": 765104,
    },
    {
        "name": "【跨区回防拆包 B点】从B北高台跨区回防 -> 清点 + 3D视觉锁定地面爆能器 -> 7.0s完整拆包获胜",
        "role": "defender_retake",
        "site": "B",
        "start": [-46.20, 1.0, 10.20],
        "yaw": 175.0,
        "intent": {"role": "defender_retake", "site": "B", "plant_spot_xz": None, "cover_anchor_xz": None, "watch_choke_xz": None},
        "spike_planted_pos": [-45.00, -0.95, 18.60],
        "enemies": [
            {"pos": [-50.80, -0.95, 19.00], "yaw": 85.0, "move_mode": "hold", "fire": False},
        ],
        "seed": 765105,
    },
]


def load_assets_and_v25(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from hierarchical_v25 import load_hierarchical_v25_policy

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    model = load_hierarchical_v25_policy(CKPT_PATH, meta["checkpoint_sha256"], device)
    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from preview_tactical_combat_v24 import LocalTacticalGodotEnv
    from hierarchical_v25 import (
        HierarchicalTacticalRoundActorV25,
        PUBLIC_SITE_CENTERS,
        RoundTaskIntent,
        lockstep_round_execution,
        public_round_from_response,
    )

    model, _, _, static_grid, visible_grid = load_assets_and_v25("cpu")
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
            "round_time_s": 50.0,
            "post_plant_time_s": 45.0,
            "spike_planted_pos": p["spike_planted_pos"],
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
        actor = HierarchicalTacticalRoundActorV25(loc, task, intent, model, "cpu")
        prev_exec = None
        phases = set()
        for _ in range(18):
            obs9 = public_round_from_response(resp, prev_exec)
            act9, dec = actor.decide(obs9)
            phases.add(dec["phase"])
            before = resp
            resp = env.client.call("step", action=list(act9))
            prev_exec = lockstep_round_execution(resp, before, act9)
        print(json.dumps({
            "status": "v25_round_smoke_ok",
            "model_schema": model.schema,
            "action_dim": len(act9),
            "phases_seen": sorted(phases),
            "has_spike": resp["info"]["tactical"]["has_spike"],
        }, ensure_ascii=False, indent=2))
    finally:
        env.close()
    return 0


def run_gui(check_ui: bool = False) -> int:
    import tkinter as tk
    from tkinter import ttk
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from v24_preview_candidate import FullMapProjector, LocalTacticalGodotEnv
    from hierarchical_v25 import (
        HierarchicalTacticalRoundActorV25,
        PUBLIC_SITE_CENTERS,
        RoundTaskIntent,
        lockstep_round_execution,
        public_round_from_response,
    )

    model, s_data, v_data, static_grid, visible_grid = load_assets_and_v25("cpu")
    projector = FullMapProjector(WORKTREE / "nav-assets/lotus.png", s_data, v_data, canvas_size=540)
    if check_ui:
        _ = projector.render_background()
        print(f"v25 Tactical Round UI check passed: {len(PRESETS)} presets, model={model.schema}")
        return 0

    window = tk.Tk()
    window.title("VALORANT 莲华古城 — Stage N4 (v25) 9D全回合清点下包 · 转点架枪 · 跨区回防纯视觉寻包拆包预览")
    window.geometry("1290x850")
    window.minsize(1180, 780)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    ttk.Label(hdr, text="莲华古城攻防全图 (Ctrl+左键加敌Bot / 右键改起点重开)", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")
    for vk, vl in [("zoom_a", "A区"), ("zoom_bc", "B/C区"), ("full_lotus", "全图")]:
        ttk.Button(hdr, text=vl, width=5, command=lambda k=vk: (projector.set_mode(k), redraw_map())).pack(side="right", padx=2)

    canvas = tk.Canvas(left_col, width=540, height=540, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()
    ttk.Label(
        left_col,
        text="严格零真值泄漏：回防拆包模式下模型绝不读取爆能器后台坐标，完全凭3D第一人称视觉搜索发光爆能器与HUD进度条读秒拆包！",
        font=("Microsoft YaHei UI", 8),
        foreground="#0f766e",
        wraplength=540,
    ).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(right_col, text="Stage N4 (v25) 9D 战术回合闭环：清点下包(4s) · 守包架枪 · 跨区回防拆包(7s/3.5s过半续拆)", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
    ttk.Label(right_col, text="新增第 9 维独立交互键 interact[2] · 拆包中途遇偷袭自动松手急停反杀并按半程检查点续拆", font=("Microsoft YaHei UI", 9), foreground="#0369a1").pack(anchor="w", pady=(2, 6))

    pbox = ttk.LabelFrame(right_col, text="Stage N4 攻防回合代表场景", padding=6)
    pbox.pack(fill="x", pady=(0, 6))
    p_names = [p["name"] for p in PRESETS]
    p_var = tk.StringVar(value=p_names[0])
    p_combo = ttk.Combobox(pbox, textvariable=p_var, values=p_names, state="readonly", width=56)
    p_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))

    ui_state = {
        "preset": dict(PRESETS[0]),
        "enemies": [dict(e) for e in PRESETS[0]["enemies"]],
        "pose": None,
        "trail": [],
        "bg_photo": None,
        "rgb_photo": None,
        "mm_photo": None,
    }
    cmd_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    stop_ev = threading.Event()

    def trigger_preset():
        idx = max(0, p_names.index(p_var.get()))
        pr = dict(PRESETS[idx])
        ui_state["preset"] = pr
        ui_state["enemies"] = [dict(e) for e in pr["enemies"]]
        projector.set_mode("zoom_bc" if pr["site"] == "B" else "zoom_a")
        redraw_map()
        cmd_q.put(("reset", (dict(pr), list(ui_state["enemies"]))))

    ttk.Button(pbox, text="运行所选回合", command=trigger_preset).pack(side="left")
    btn_row = ttk.Frame(right_col)
    btn_row.pack(fill="x", pady=(0, 6))
    ttk.Button(btn_row, text="重开当前回合", command=lambda: cmd_q.put(("reset", (dict(ui_state["preset"]), list(ui_state["enemies"]))))).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None))).pack(side="left", padx=(0, 4))
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None))).pack(side="left")

    status_var = tk.StringVar(value="正在启动本地 9D Tactical Round Godot 3D 引擎与 v25 模型…")
    telem_var = tk.StringVar(value="阶段: 待命 | 角色: - | 敌情: 0.0% | 视觉寻包: 0.0% | 进度: 0.0s")
    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=680).pack(anchor="w", pady=(2, 2))
    ttk.Label(right_col, textvariable=telem_var, font=("Consolas", 10), foreground="#1e293b").pack(anchor="w", pady=(0, 6))

    cam_box = ttk.LabelFrame(right_col, text="280×150 第一人称视觉输入 (含顶部回合钟/SPIKE警报、底部下包拆包进度条与键位指示) & 224×224 纯净小地图", padding=6)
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
        pr = ui_state["preset"]
        for idx_e, en in enumerate(ui_state["enemies"]):
            ex, ez = projector.world_to_canvas(en["pos"][0], en["pos"][2])
            canvas.create_oval(ex - 6, ez - 6, ex + 6, ez + 6, fill="#dc2626", outline="#fef08a", width=2)
            canvas.create_text(ex, ez - 11, text=f"敌{idx_e+1}", fill="#fca5a5", font=("Microsoft YaHei UI", 8, "bold"))
        if pr.get("spike_planted_pos"):
            bx, bz = projector.world_to_canvas(pr["spike_planted_pos"][0], pr["spike_planted_pos"][2])
            canvas.create_rectangle(bx - 6, bz - 6, bx + 6, bz + 6, fill="#f59e0b", outline="#fef08a", width=2)
            canvas.create_text(bx, bz - 12, text="爆能器(仅预览可见)", fill="#fde047", font=("Microsoft YaHei UI", 8, "bold"))
        if len(ui_state["trail"]) >= 2:
            pts = [coord for wx, wz in ui_state["trail"] for coord in projector.world_to_canvas(wx, wz)]
            canvas.create_line(*pts, fill="#facc15", width=2)
        sx, sz = projector.world_to_canvas(pr["start"][0], pr["start"][2])
        canvas.create_oval(sx - 5, sz - 5, sx + 5, sz + 5, fill="#0284c7", outline="white", width=2)
        if ui_state["pose"] and ui_state["pose"]["valid"]:
            px, pz = projector.world_to_canvas(ui_state["pose"]["x"], ui_state["pose"]["z"])
            rad = math.radians(ui_state["pose"]["yaw"])
            hx, hz = px + 14 * math.sin(rad), pz - 14 * math.cos(rad)
            canvas.create_line(px, pz, hx, hz, fill="#22d3ee", width=3, arrow=tk.LAST)

    def annotate_rgb(rgb_np: np.ndarray, act9: tuple[int, ...], phase: str, eprob: float, sprob: float) -> Image.Image:
        im = Image.fromarray(rgb_np).resize((448, 240), Image.Resampling.NEAREST)
        dr = ImageDraw.Draw(im)
        firing = act9[6] == 1
        holding_use = act9[8] == 1
        bcol = (220, 38, 38) if "combat" in phase else ((245, 158, 11) if holding_use else (14, 116, 144))
        dr.rectangle([268, 6, 442, 74], fill=(10, 15, 24), outline=bcol, width=2)
        keys = []
        if act9[0] == 1: keys.append("W")
        elif act9[0] == 2: keys.append("S")
        if act9[1] == 1: keys.append("A")
        elif act9[1] == 2: keys.append("D")
        if not keys: keys.append("STOP")
        if firing: keys.append("FIRE!")
        if act9[7] == 1: keys.append("RELOAD")
        if holding_use: keys.append("USE(4)!")
        dr.text((274, 10), f"PHASE: {phase[:16]}", fill=(254, 240, 138))
        dr.text((274, 26), f"KEYS: {'+'.join(keys)}", fill=(248, 113, 113) if firing else (74, 222, 128))
        dr.text((274, 42), f"ENEMY:{eprob*100:4.1f}% SPIKE:{sprob*100:4.1f}%", fill=(255, 255, 255))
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
        ui_state["enemies"].append({"pos": [snapped[0], by, snapped[1]], "yaw": round(byaw, 1), "move_mode": "hold", "fire": False})
        redraw_map()
        status_var.set(f"已添设敌方守角 Bot ({snapped[0]:.1f}, {snapped[1]:.1f})，点“重开当前回合”生效！")

    def on_right_click(ev):
        wx, wz = projector.canvas_to_world(ev.x, ev.y)
        snapped = projector.snap_if_near(wx, wz)
        if snapped is None:
            return
        sy = projector.surface_y(snapped[0], snapped[1])
        ui_state["preset"]["start"] = [snapped[0], sy, snapped[1]]
        redraw_map()
        cmd_q.put(("reset", (dict(ui_state["preset"]), list(ui_state["enemies"]))))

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
            actor, resp, prev_exec = None, None, None
            step_i = 0

            def do_reset(payload):
                nonlocal active, paused, actor, resp, prev_exec, step_i
                pr, en_list = payload
                loc.previous_match = None
                resp = env.client.call("reset", seed=int(pr["seed"]) + int(time.time()) % 50, tactical_spec={
                    "role": pr["role"],
                    "site": pr["site"],
                    "start": pr["start"],
                    "yaw": float(pr["yaw"]),
                    "round_time_s": 52.0,
                    "post_plant_time_s": 45.0,
                    "spike_planted_pos": pr.get("spike_planted_pos"),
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
                actor = HierarchicalTacticalRoundActorV25(loc, task, intent, model, "cpu")
                prev_exec = None
                step_i = 0
                active, paused = True, False
                ui_q.put(("reset_ok", f"v25 回合进行中：{pr['name']}"))

            do_reset((dict(ui_state["preset"]), list(ui_state["enemies"])))
            while not stop_ev.is_set():
                tac_end = bool(resp and resp["info"]["tactical"]["round_ended"])
                idle = (not active) or paused or tac_end
                try:
                    c, p = cmd_q.get(timeout=0.05 if idle else 0.001)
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
                act9, dec = actor.decide(obs9)
                before = resp
                resp = env.client.call("step", action=list(act9))
                prev_exec = lockstep_round_execution(resp, before, act9)
                step_i += 1
                tac = resp["info"]["tactical"]
                ui_q.put(("step", {
                    "pose": dec["pose"],
                    "act9": act9,
                    "phase": dec["phase"],
                    "role": tac["role"],
                    "site": tac["site"],
                    "eprob": dec["enemy_prob"],
                    "sprob": dec["spike_vis_prob"],
                    "killed": tac["enemies_spawned"] - tac["enemies_alive"],
                    "spawned": tac["enemies_spawned"],
                    "plant_p": tac["plant_progress"],
                    "defuse_p": tac["defuse_progress"],
                    "round_ended": tac["round_ended"],
                    "round_won": tac["round_won"],
                    "outcome": tac["round_outcome"],
                    "rgb": obs9.rgb.copy() if step_i % 2 == 1 else None,
                    "mm": obs9.minimap.copy() if step_i % 2 == 1 else None,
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
                        f"阶段: {v['phase']} | {v['role']}({v['site']}) | 敌情:{v['eprob']*100:4.1f}% | 寻包:{v['sprob']*100:4.1f}% | "
                        f"清敌:{v['killed']}/{v['spawned']} | 下包:{v['plant_p']:.1f}s/4s 拆包:{v['defuse_p']:.1f}s/7s"
                    )
                    if v["round_ended"]:
                        res_txt = "回合胜利 (ROUND WON)!" if v["round_won"] else "回合失利"
                        status_var.set(f"{res_txt} 结局: {v['outcome']} | 清敌 {v['killed']}/{v['spawned']}")
                    if v["rgb"] is not None:
                        ui_state["rgb_photo"] = ImageTk.PhotoImage(annotate_rgb(v["rgb"], v["act9"], v["phase"], v["eprob"], v["sprob"]))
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
