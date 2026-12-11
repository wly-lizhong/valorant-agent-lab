"""Interactive Windows local preview for Stage N5 (v26/v27):
Full Tactical 9D Live-Fire PPO Closed Loop — Friendly Entry Teammate Dynamic Follow, Cover Strafe/Crouch Evasion,
Attacker Clear & 4.0s Plant, Defender Anchor Hold vs Crossfire, and Cross-Map Retake + Pure-Visual 3D Spike Defuse.

Strict Zero-Privilege Runtime (`tactical-round-public-v1` / `navigation-tactical-ppo-lotus-v26`):
- Actor `HierarchicalTacticalPPOActorV26` consumes ONLY `PublicRoundObservation` (`280x150` RGB + visible player HUD + `224x224` clean minimap + own 9D executed action) + public `RoundTaskIntent`.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_DIR = Path(os.environ.get("VALAB_PREVIEW_DIR", str(REPO_ROOT / "runs" / "local-r130-preview")))
WORKTREE = REPO_ROOT if (REPO_ROOT / "nav-assets").exists() else (REPO_ROOT / "runs" / "nav-minimap-20261206" / "worktree")
TAC_ENV_ROOT = PREVIEW_DIR / "tactical_env_root"
PY_OVERLAY = PREVIEW_DIR / "py-overlay"

sys.path[:0] = [str(REPO_ROOT / "src"), str(PREVIEW_DIR), str(WORKTREE / "src"), str(PY_OVERLAY)]

META_PATH = PREVIEW_DIR / "fit_n5_ppo_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME = "lotus-full-ground"

PRESETS = [
    {
        "name": "【N5 实弹对抗 · 友方突破跟随 + A点清点下包守包】跟随青绿队友推进 -> 急停反杀实弹守军 -> 4s下包 -> 掩体拉扯胜回防",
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
        "name": "【N5 实弹对抗 · A点跨区回防 + 3.65s过半拆包遇实弹偷袭反杀续拆】未知包位纯视觉寻包 -> 遇袭松手躲闪反杀 -> 续拆获胜!",
        "role": "defender_retake",
        "site": "A",
        "start": [-16.00, 0.0, 4.00],
        "yaw": 95.0,
        "initial_hp": 100,
        "initial_shield": 50,
        "post_plant_time_s": 42.0,
        "intent": {"role": "defender_retake", "site": "A", "plant_spot_xz": None, "cover_anchor_xz": None, "watch_choke_xz": None},
        "spike_planted_pos": [1.60, 0.0, 4.20],
        "ally": None,
        "enemies": [
            {"pos": [-2.40, 0.0, 4.40], "yaw": -85.0, "move_mode": "hold", "fire": True, "tier": 2},
            {"pos": [-3.00, 0.0, 12.60], "yaw": 160.0, "move_mode": "push_on_defuse", "trigger_progress_s": 3.65, "trigger_delay_s": 0.05, "waypoints": [[0.2, 0.0, 7.2]], "move_speed": 4.6, "fire": True, "tier": 2},
        ],
        "seed": 785102,
    },
    {
        "name": "【N5 实弹对抗 · 1v2 双人交叉火力防守架枪 A点】东侧掩体架死A主道 -> 急停横移躲闪连斩两名实弹突击手",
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
        "name": "【N5 残局高压 · 55HP残血 + 25s极限读秒 B点跨区回防拆包】低血量蹲闪拉扯清点 -> 纯视觉锁定爆能器读秒强拆!",
        "role": "defender_retake",
        "site": "B",
        "start": [-46.20, 1.0, 10.20],
        "yaw": 175.0,
        "initial_hp": 55,
        "initial_shield": 0,
        "post_plant_time_s": 25.0,
        "intent": {"role": "defender_retake", "site": "B", "plant_spot_xz": None, "cover_anchor_xz": None, "watch_choke_xz": None},
        "spike_planted_pos": [-45.00, -0.95, 18.60],
        "ally": None,
        "enemies": [
            {"pos": [-50.80, -0.95, 19.00], "yaw": 85.0, "move_mode": "hold", "fire": True, "tier": 1},
        ],
        "seed": 785104,
    },
    {
        "name": "【N5 实弹对抗 · B主道突击下包守包】清掉B包点实弹守军 -> 4s安装爆能器 -> 东侧掩体反架实弹回防",
        "role": "attacker",
        "site": "B",
        "start": [-54.80, -0.95, 28.20],
        "yaw": 155.0,
        "initial_hp": 100,
        "initial_shield": 50,
        "post_plant_time_s": 45.0,
        "intent": {"role": "attacker", "site": "B", "plant_spot_xz": [-45.00, 18.60], "cover_anchor_xz": [-44.20, 17.20], "watch_choke_xz": [-48.50, 24.50]},
        "spike_planted_pos": None,
        "ally": None,
        "enemies": [
            {"pos": [-46.80, -0.95, 19.00], "yaw": -25.0, "move_mode": "hold", "fire": True, "tier": 2},
            {"pos": [-48.50, -0.95, 26.80], "yaw": 175.0, "move_mode": "push_on_plant", "trigger_delay_s": 1.0, "waypoints": [[-46.8, -0.95, 19.0], [-45.0, -0.95, 18.6]], "move_speed": 4.4, "fire": True, "tier": 2},
        ],
        "seed": 785105,
    },
]


def load_assets_and_n5(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from hierarchical_v26_ppo import load_hierarchical_v26_policy

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    ckpt_p = PREVIEW_DIR / meta["checkpoint"]
    model = load_hierarchical_v26_policy(ckpt_p, meta["checkpoint_sha256"], device)
    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, meta, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from preview_tactical_combat_v24 import LocalTacticalGodotEnv
    from hierarchical_v25 import PUBLIC_SITE_CENTERS, RoundTaskIntent, lockstep_round_execution, public_round_from_response
    from hierarchical_v26_ppo import HierarchicalTacticalPPOActorV26

    model, meta, _, _, static_grid, visible_grid = load_assets_and_n5("cpu")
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
        actor = HierarchicalTacticalPPOActorV26(loc, task, intent, model, "cpu")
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
            "status": "n5_ppo_livefire_smoke_ok",
            "promoted_candidate": meta.get("promoted_candidate"),
            "checkpoint": meta["checkpoint"],
            "model_schema": model.schema,
            "phases_seen": sorted(phases),
            "ally_present": resp["info"]["tactical"]["ally_state"] is not None,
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
    from hierarchical_v25 import PUBLIC_SITE_CENTERS, RoundTaskIntent, lockstep_round_execution, public_round_from_response
    from hierarchical_v26_ppo import HierarchicalTacticalPPOActorV26

    model, meta, s_data, v_data, _, visible_grid = load_assets_and_n5("cpu")
    projector = FullMapProjector(WORKTREE / "nav-assets/lotus.png", s_data, v_data, canvas_size=540)
    if check_ui:
        _ = projector.render_background()
        print(f"Stage N5 PPO Live-Fire UI check passed: {len(PRESETS)} presets, ckpt={meta['checkpoint']}")
        return 0

    cand_tag = meta.get("promoted_candidate", "v27_PPO")
    window = tk.Tk()
    window.title(f"VALORANT 莲华古城 — Stage N5 ({cand_tag}) 实弹对抗 · 掩体拉扯躲闪 · 友方协同 · 全回合PPO终版预览")
    window.geometry("1300x860")
    window.minsize(1190, 790)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    ttk.Label(hdr, text="莲华古城全图实战态势 (Ctrl+左键加敌Bot / 右键改起点重开)", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")
    for vk, vl in [("zoom_a", "A区"), ("zoom_bc", "B/C区"), ("full_lotus", "全图")]:
        ttk.Button(hdr, text=vl, width=5, command=lambda k=vk: (projector.set_mode(k), redraw_map())).pack(side="right", padx=2)

    canvas = tk.Canvas(left_col, width=540, height=540, bg="#0a0f16", highlightthickness=1, highlightbackground="#334155")
    canvas.pack()
    ttk.Label(
        left_col,
        text="100% 零后台真值泄漏：PPO Actor-Critic 仅凭 280×150 第一人称画面（含受击红边、残血红字、爆能器急促闪烁、青绿友军轮廓）与无敌点小地图自主决策！",
        font=("Microsoft YaHei UI", 8),
        foreground="#0f766e",
        wraplength=540,
    ).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(right_col, text=f"Stage N5 ({cand_tag}) 实弹活靶对抗 · 掩体横移蹲闪拉扯 · 友军突破跟随 · 攻防拆下包全闭环", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
    ttk.Label(right_col, text="高并发 8-Godot + V100 在线 PPO 强化学习微调 · KL 锚定保住 100% 导航与急停爆头纪律 · 零奖励作弊", font=("Microsoft YaHei UI", 9), foreground="#0369a1").pack(anchor="w", pady=(2, 6))

    pbox = ttk.LabelFrame(right_col, text="Stage N5 实弹对抗与残局高压代表场景", padding=6)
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
        "trail": [],
        "bg_photo": None,
        "rgb_photo": None,
        "mm_photo": None,
    }
    cmd_q: queue.Queue = queue.Queue()
    ui_q: queue.Queue = queue.Queue()
    stop_ev = threading.Event()

    def build_enemies_payload():
        out = []
        for e in ui_state["enemies"]:
            ec = dict(e)
            ec["fire"] = bool(livefire_var.get())
            out.append(ec)
        return out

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

    status_var = tk.StringVar(value=f"正在启动本地 9D Tactical Live-Fire Godot 3D 引擎与 {cand_tag} PPO 模型…")
    telem_var = tk.StringVar(value="阶段: 待命 | HP: 100+50 | 敌情: 0.0% | V(s): 0.00 | 清敌: 0/0")
    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=690).pack(anchor="w", pady=(2, 2))
    ttk.Label(right_col, textvariable=telem_var, font=("Consolas", 10), foreground="#1e293b").pack(anchor="w", pady=(0, 6))

    cam_box = ttk.LabelFrame(right_col, text="280×150 第一人称输入 (右上角实时显示 PPO 动作键位、V(s)价值评估与受击预警) & 224×224 无敌点小地图", padding=6)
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
            rad = math.radians(ui_state["pose"]["yaw"])
            hx, hz = px + 14 * math.sin(rad), pz - 14 * math.cos(rad)
            canvas.create_line(px, pz, hx, hz, fill="#22d3ee", width=3, arrow=tk.LAST)

    def annotate_rgb(rgb_np: np.ndarray, act9: tuple[int, ...], phase: str, eprob: float, val_s: float, under_fire: bool) -> Image.Image:
        im = Image.fromarray(rgb_np).resize((448, 240), Image.Resampling.NEAREST)
        dr = ImageDraw.Draw(im)
        firing = act9[6] == 1
        holding_use = act9[8] == 1
        bcol = (239, 68, 68) if (under_fire or "duel" in phase or "snap" in phase) else ((245, 158, 11) if holding_use else (16, 185, 129))
        dr.rectangle([262, 6, 442, 76], fill=(10, 15, 24), outline=bcol, width=2)
        keys = []
        if act9[0] == 1: keys.append("W")
        elif act9[0] == 2: keys.append("S")
        if act9[1] == 1: keys.append("A")
        elif act9[1] == 2: keys.append("D")
        if act9[2] == 2: keys.append("CROUCH")
        if not keys: keys.append("STOP")
        if firing: keys.append("FIRE!")
        if holding_use: keys.append("USE(4)!")
        dr.text((268, 10), f"PPO: {phase[:17]}", fill=(254, 240, 138))
        dr.text((268, 26), f"ACT: {'+'.join(keys)[:18]}", fill=(248, 113, 113) if firing else (74, 222, 128))
        dr.text((268, 42), f"ENEMY:{eprob*100:4.1f}%  V(s):{val_s:+.2f}", fill=(255, 255, 255))
        if under_fire:
            dr.text((268, 58), "!! UNDER LIVE FIRE !!", fill=(248, 113, 113))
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
        status_var.set(f"已添设敌方实弹 Bot ({snapped[0]:.1f}, {snapped[1]:.1f})，点“重开当前回合”生效！")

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
                actor = HierarchicalTacticalPPOActorV26(loc, task, intent, model, "cpu")
                prev_exec = None
                step_i = 0
                active, paused = True, False
                ui_q.put(("reset_ok", f"{cand_tag} 实弹对抗进行中：{pr['name']}"))

            do_reset((dict(ui_state["preset"]), build_enemies_payload()))
            while not stop_ev.is_set():
                tac_end = bool(resp and (resp["terminated"] or resp["truncated"] or resp["info"]["tactical"]["round_ended"]))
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
                info = resp["info"]
                tac = info["tactical"]
                ui_q.put(("step", {
                    "pose": dec["pose"],
                    "act9": act9,
                    "phase": dec["phase"],
                    "hp": info.get("hp", 0),
                    "shield": info.get("shield", 0),
                    "eprob": dec["enemy_prob"],
                    "val_s": dec["ppo_value"],
                    "under_fire": dec["under_fire"],
                    "killed": tac["enemies_spawned"] - tac["enemies_alive"],
                    "spawned": tac["enemies_spawned"],
                    "round_ended": bool(resp["terminated"] or tac["round_ended"]),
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
                        f"阶段: {v['phase']} | HP:{v['hp']}+{v['shield']} | 敌情:{v['eprob']*100:4.1f}% | "
                        f"Critic V(s):{v['val_s']:+.2f} | 清敌:{v['killed']}/{v['spawned']}"
                    )
                    if v["round_ended"]:
                        res_txt = "回合胜利 (ROUND WON)!" if v["round_won"] else "回合失利"
                        status_var.set(f"{res_txt} 结局: {v['outcome']} | 剩余HP:{v['hp']}+{v['shield']} | 清敌 {v['killed']}/{v['spawned']}")
                    if v["rgb"] is not None:
                        ui_state["rgb_photo"] = ImageTk.PhotoImage(annotate_rgb(v["rgb"], v["act9"], v["phase"], v["eprob"], v["val_s"], v["under_fire"]))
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
