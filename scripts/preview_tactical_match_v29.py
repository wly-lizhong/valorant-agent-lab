"""Interactive Windows local preview for Stage v29 (`navigation-tactical-match-lotus-v29`):
Full-Match Autonomous BO24 (First-to-13 Wins + Round-12 Automatic Halftime Side Swap + 12:12 Overtime) Gameplay
on top of the `v28` 60Hz Smooth USB-HID + 2D Shadow-Frontier Pie-Slicing Control Chassis.

Strict Zero-External-Task-Injection & Zero-Privilege Runtime (`tactical-match-public-v1`):
- In `tactical_match` modes, `HierarchicalAutonomousMatchActorV29` receives `0` external `RoundTaskIntent`, `role`, `site`,
  `credits`, or `info` — everything (side, phase, economy, weapon, shield, teammates, casualties, halftime swap) is
  decoded purely from `280x150` RGB + visible HUD + `224x224` friendly-only minimap (`spotted=null`).
- Also preserves seamless backward compatibility with Stage `v28` single-round drills (`tactical_round`).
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
if (_HERE / "fit_v29_result.json").exists() or (_HERE / "fit_v28_result.json").exists():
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

META_V29_PATH = PREVIEW_DIR / "fit_v29_result.json"
STATIC_FULL_PATH = PREVIEW_DIR / "static_full.json"
VISIBLE_FULL_PATH = PREVIEW_DIR / "visible_full.json"
MAP_ART_SHA = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2"
LAYER_NAME = "lotus-full-ground"

PRESETS = [
    {
        "name": "【v29 一键开打 BO24 13胜整场自动模拟赛】零外部传参 · 12局半场自动攻防换边 · 全自动经济买枪与3v3实弹对抗",
        "engine_mode": "tactical_match",
        "zoom": "full_lotus",
        "seed": 929100,
        "match_spec": {
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.6,
            "RoundTimeS": 52.0,
            "PostPlantTimeS": 42.0,
            "SettlementS": 0.95,
            "MaxRoundsToPlay": 0,
        },
    },
    {
        "name": "【v29 第12->13局半场自动换边实况】R12半场收官强起 -> 自动攻防互换重置$800 -> R13手枪局买半甲推进下包",
        "engine_mode": "tactical_match",
        "zoom": "full_lotus",
        "seed": 969504,
        "match_spec": {
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "defender",
            "StartRoundNumber": 12,
            "StartMyScore": 7,
            "StartEnemyScore": 4,
            "StartMyCredits": 4300,
            "StartEnemyCredits": 3900,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.6,
            "RoundTimeS": 48.0,
            "PostPlantTimeS": 40.0,
            "SettlementS": 1.0,
            "MaxRoundsToPlay": 4,
        },
    },
    {
        "name": "【v29 防守小地图阵亡感知 · A点弃守跨区回防B点拆包】零指令纯靠小地图B点队友X标+SPIKE红灯自主转点拆包",
        "engine_mode": "tactical_match",
        "zoom": "full_lotus",
        "seed": 959400,
        "match_spec": {
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "defender",
            "StartRoundNumber": 6,
            "StartMyScore": 3,
            "StartEnemyScore": 2,
            "StartMyCredits": 4300,
            "StartEnemyCredits": 4300,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.4,
            "RoundTimeS": 50.0,
            "PostPlantTimeS": 44.0,
            "SettlementS": 1.0,
            "MaxRoundsToPlay": 2,
            "ForceNpcTargetSite": "B",
            "ForceDefenseAllyStackSite": "b",
        },
    },
    {
        "name": "【v29 进攻小队尾随补枪 · 掉包拾取接管突破下包】零误伤跟随突破手 -> 视觉识别紫框掉包自动拾取接管4s下包",
        "engine_mode": "tactical_match",
        "zoom": "zoom_a",
        "seed": 949300,
        "match_spec": {
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "StartRoundNumber": 5,
            "StartMyScore": 2,
            "StartEnemyScore": 2,
            "StartMyCredits": 4200,
            "StartEnemyCredits": 4200,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.4,
            "RoundTimeS": 52.0,
            "PostPlantTimeS": 42.0,
            "SettlementS": 1.0,
            "MaxRoundsToPlay": 2,
            "ForceNpcTargetSite": "A",
            "ForcePlayerSpikeCarrier": 0,
            "ForceEntryAllyEarlyAmbush": True,
        },
    },
    {
        "name": "【v29 经济纪律与多枪械自适应】半起Spectre短点射翻盘 -> 下局幸存保枪零重复购买仅补护甲",
        "engine_mode": "tactical_match",
        "zoom": "full_lotus",
        "seed": 939262,
        "match_spec": {
            "TeamSize": 3,
            "RoundsToWin": 13,
            "HalftimeAfter": 12,
            "StartingSide": "attacker",
            "StartRoundNumber": 4,
            "StartMyScore": 2,
            "StartEnemyScore": 1,
            "StartMyCredits": 2350,
            "StartEnemyCredits": 3900,
            "EnemyTier": 2,
            "AllyTier": 1,
            "BuyPhaseS": 2.6,
            "RoundTimeS": 50.0,
            "PostPlantTimeS": 42.0,
            "SettlementS": 1.0,
            "MaxRoundsToPlay": 3,
        },
    },
    {
        "name": "【v28 单局特训兼容 · A主道2D阴影盲区切角反杀老六】支持右键改起点 & Ctrl+左键自定义添设老六Bot",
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


def load_assets_and_v29(device: str = "cpu"):
    from valorant_lab.navigation.planning import StaticAccessibility
    from hierarchical_v29_match import load_hierarchical_v29_policy

    meta = json.loads(META_V29_PATH.read_text(encoding="utf-8"))
    ckpt_name = Path(meta["checkpoint"]).name
    ckpt_p = PREVIEW_DIR / ckpt_name
    model = load_hierarchical_v29_policy(ckpt_p, meta["checkpoint_sha256"], device)
    s_data = json.loads(STATIC_FULL_PATH.read_text(encoding="utf-8"))
    v_data = json.loads(VISIBLE_FULL_PATH.read_text(encoding="utf-8"))
    return model, meta, s_data, v_data, StaticAccessibility(s_data), StaticAccessibility(v_data)


def run_smoke_step() -> int:
    from valorant_lab.navigation.localization import MinimapLocalizer
    from v24_preview_candidate import LocalTacticalGodotEnv
    from hierarchical_v28_smooth import extract_executed_continuous_look_from_lockstep
    from hierarchical_v29_match import (
        HierarchicalAutonomousMatchActorV29,
        lockstep_match_execution,
        public_match_from_response,
    )

    model, meta, s_data, _, _, visible_grid = load_assets_and_v29("cpu")
    p = PRESETS[0]
    env = LocalTacticalGodotEnv("tactical_match_v1.json", timeout=40.0)
    try:
        loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
        loc.static_region = visible_grid
        loc.static_layer = LAYER_NAME
        resp = env.client.call("reset", seed=p["seed"], match_spec=p["match_spec"])
        # ZERO external RoundTaskIntent passed!
        actor = HierarchicalAutonomousMatchActorV29(loc, model, "cpu", shadow_static_data=s_data)
        prev_exec = None
        exec_lk = None
        macro_intents = set()
        buys = []
        for _ in range(20):
            obs10 = public_match_from_response(resp, prev_exec)
            act10, dec = actor.decide(obs10, executed_look_deg=exec_lk)
            macro_intents.add(dec["macro_intent"])
            if dec["buy_cmd"] > 0:
                buys.append(dec["buy_name"])
            before = resp
            resp = env.client.call("step", action=list(act10), look_deg=list(dec["look_deg"]))
            exec_lk = extract_executed_continuous_look_from_lockstep(resp)
            prev_exec = lockstep_match_execution(resp, before, act10)
        msum = resp["info"]["match"]
        print(json.dumps({
            "status": "v29_autonomous_bo24_match_smoke_ok",
            "round": meta.get("round", "R141_v29"),
            "checkpoint": Path(meta["checkpoint"]).name,
            "model_schema": model.schema,
            "external_round_task_intent_injected": 0,
            "visual_side": dec["visual_side"],
            "visual_phase": dec["visual_phase"],
            "macro_intents_seen": sorted(macro_intents),
            "buys_triggered": buys,
            "equipped_weapon_after_buy": msum["current_weapon"],
            "equipped_shield_after_buy": msum["current_shield"],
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
    from hierarchical_v29_match import (
        HierarchicalAutonomousMatchActorV29,
        lockstep_match_execution,
        public_match_from_response,
    )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, s_data, v_data, _, visible_grid = load_assets_and_v29(dev)
    if dev == "cuda":
        model.optimize_for_realtime_inference("cuda")
    projector = FullMapProjector(WORKTREE / "nav-assets/lotus.png", s_data, v_data, canvas_size=540)
    projector.set_mode("full_lotus")
    if check_ui:
        _ = projector.render_background()
        print(f"Stage v29 Autonomous BO24 Match UI check passed: {len(PRESETS)} presets, ckpt={Path(meta['checkpoint']).name}, device={dev}")
        return 0

    cand_tag = meta.get("round", "v29_R141")
    window = tk.Tk()
    window.title(f"VALORANT 莲华古城 — Stage v29 ({cand_tag}) 零外部传参 BO24 13胜整场自动模拟赛 · 半场换边 · 经济多枪械闭环")
    window.geometry("1345x895")
    window.minsize(1220, 820)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)

    left_col = ttk.Frame(outer)
    left_col.pack(side="left", fill="y", padx=(0, 12))
    hdr = ttk.Frame(left_col)
    hdr.pack(fill="x", pady=(0, 4))
    ttk.Label(hdr, text="莲华古城全图态势 & 2D盲区阴影切角射线 (全程 spotted=null 零敌点小地图)", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")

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
        text="100% 零外部任务传参 + 零后台真值：Agent 仅凭 280×150 画面 HUD 与 224×224 友军小地图自主识别攻防阵营、12局半场换边、经济买枪、队友掉包与异点阵亡回防！",
        font=("Microsoft YaHei UI", 8),
        foreground="#0f766e",
        wraplength=540,
    ).pack(anchor="w", pady=(4, 0))

    right_col = ttk.Frame(outer)
    right_col.pack(side="left", fill="both", expand=True)
    ttk.Label(right_col, text=f"Stage v29 ({cand_tag}) 零指令整场 BO24 自动游玩大脑 · 12局半场换边 · 全自动经济与多枪械协同", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
    ttk.Label(right_col, text="纯屏幕像素自主推演战术 · 手枪/半起Spectre/满起Vandal/保枪自适应 · 60Hz 丝滑 USB-HID 操控底盘", font=("Microsoft YaHei UI", 9), foreground="#0369a1").pack(anchor="w", pady=(2, 6))

    pbox = ttk.LabelFrame(right_col, text="选择自动模拟赛模式 / 专项验证场景", padding=6)
    pbox.pack(fill="x", pady=(0, 6))
    p_names = [p["name"] for p in PRESETS]
    p_var = tk.StringVar(value=p_names[0])
    p_combo = ttk.Combobox(pbox, textvariable=p_var, values=p_names, state="readonly", width=58)
    p_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))

    livefire_var = tk.BooleanVar(value=True)
    ui_state = {
        "preset": dict(PRESETS[0]),
        "enemies": [dict(e) for e in PRESETS[0].get("enemies", [])],
        "pose": None,
        "pie_active": False,
        "pie_look_xz": None,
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

    def trigger_preset():
        idx = max(0, p_names.index(p_var.get()))
        pr = dict(PRESETS[idx])
        ui_state["preset"] = pr
        ui_state["enemies"] = [dict(e) for e in pr.get("enemies", [])]
        projector.set_mode(pr.get("zoom", "full_lotus"))
        redraw_map()
        cmd_q.put(("reset", (dict(pr), build_enemies_payload())))

    ttk.Button(pbox, text="启动所选赛事/场景", command=trigger_preset).pack(side="left")
    btn_row = ttk.Frame(right_col)
    btn_row.pack(fill="x", pady=(0, 6))
    ttk.Button(btn_row, text="一键开打新一场 BO24 13胜自动赛", command=lambda: (p_var.set(p_names[0]), trigger_preset())).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="重开当前", command=lambda: cmd_q.put(("reset", (dict(ui_state["preset"]), build_enemies_payload())))).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="暂停", command=lambda: cmd_q.put(("pause", None))).pack(side="left", padx=(0, 4))
    ttk.Button(btn_row, text="继续", command=lambda: cmd_q.put(("resume", None))).pack(side="left")

    # Live BO24 Scoreboard & Autonomous Brain Dashboard
    score_box = ttk.LabelFrame(right_col, text="BO24 实时比分牌 · 经济武器库 · 纯视觉大脑自主战术推演 (0 外部传参)", padding=6)
    score_box.pack(fill="x", pady=(0, 6))
    score_var = tk.StringVar(value="比分: ATK 0 : 0 DEF | 第 1 / 24 局 (上半场) | 阶段: BUY_PHASE | 经济: $800 | 装备: CLASSIC + NONE")
    brain_var = tk.StringVar(value="纯画面解码: 阵营=-- 阶段=-- 友存=-- 敌存=-- | 大脑自主意图: 初始化中… | 买枪动作: NONE")
    telem_var = tk.StringVar(value="底盘动作: 待命 | 视角微调: (0.00°, 0.00°) | HID脉冲: (0, 0) | 2D阴影切角: CLEAR")
    status_var = tk.StringVar(value=f"正在启动本地 v29 Autonomous BO24 Match Godot 引擎与 {cand_tag} 模型…")

    ttk.Label(score_box, textvariable=score_var, font=("Microsoft YaHei UI", 10, "bold"), foreground="#0f172a").pack(anchor="w")
    ttk.Label(score_box, textvariable=brain_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#7c3aed").pack(anchor="w", pady=(2, 2))
    ttk.Label(score_box, textvariable=telem_var, font=("Consolas", 9), foreground="#1e293b").pack(anchor="w")
    ttk.Label(right_col, textvariable=status_var, font=("Microsoft YaHei UI", 9, "bold"), foreground="#b45309", wraplength=740).pack(anchor="w", pady=(0, 4))

    cam_box = ttk.LabelFrame(right_col, text="280×150 第一人称输入 (含比分/阶段/存活灯/经济档位 HUD) & 224×224 仅友军小地图 (敌点严格 spotted=null)", padding=6)
    cam_box.pack(fill="both", expand=True)
    rgb_lbl = ttk.Label(cam_box)
    rgb_lbl.pack(side="left", padx=(0, 8))
    mm_lbl = ttk.Label(cam_box)
    mm_lbl.pack(side="left")

    def redraw_map():
        canvas.delete("all")
        m_key = getattr(projector, "mode", "full_lotus")
        if m_key not in bg_cache:
            bg_cache[m_key] = projector.render_background()
        ui_state["bg_photo"] = ImageTk.PhotoImage(bg_cache[m_key])
        canvas.create_image(0, 0, anchor="nw", image=ui_state["bg_photo"])

        # Draw Site A & Site B tactical zones
        for s_lbl, (wx, wz) in [("A包点", (1.6, 3.2)), ("B包点", (-47.6, 17.6))]:
            cx, cz = projector.world_to_canvas(wx, wz)
            canvas.create_oval(cx - 8, cz - 8, cx + 8, cz + 8, outline="#facc15", width=2)
            canvas.create_text(cx, cz - 14, text=s_lbl, fill="#fde047", font=("Microsoft YaHei UI", 8, "bold"))

        pr = ui_state["preset"]
        if pr.get("engine_mode") == "tactical_round":
            for idx_e, en in enumerate(ui_state["enemies"]):
                ex, ez = projector.world_to_canvas(en["pos"][0], en["pos"][2])
                canvas.create_oval(ex - 6, ez - 6, ex + 6, ez + 6, fill="#dc2626", outline="#fef08a", width=2)
                canvas.create_text(ex, ez - 11, text=f"实弹敌{idx_e+1}", fill="#fca5a5", font=("Microsoft YaHei UI", 8, "bold"))

        if len(ui_state["trail"]) >= 2:
            pts = [coord for wx, wz in ui_state["trail"] for coord in projector.world_to_canvas(wx, wz)]
            canvas.create_line(*pts, fill="#facc15", width=2)
        if ui_state["pose"] and ui_state["pose"]["valid"]:
            px, pz = projector.world_to_canvas(ui_state["pose"]["x"], ui_state["pose"]["z"])
            if ui_state["pie_active"] and ui_state["pie_look_xz"] is not None:
                tx, tz = projector.world_to_canvas(ui_state["pie_look_xz"][0], ui_state["pie_look_xz"][1])
                canvas.create_line(px, pz, tx, tz, fill="#f472b6", width=2, dash=(4, 2))
                canvas.create_oval(tx - 5, tz - 5, tx + 5, tz + 5, outline="#f472b6", width=2)
            rad = math.radians(ui_state["pose"]["yaw"])
            hx, hz = px + 15 * math.sin(rad), pz - 15 * math.cos(rad)
            canvas.create_line(px, pz, hx, hz, fill="#22d3ee", width=3, arrow=tk.LAST)

    def annotate_rgb(rgb_np: np.ndarray, act: tuple[int, ...], macro_txt: str, look_deg: tuple[float, float], hid_mouse: tuple[int, int], pie_active: bool, under_fire: bool, buy_name: str) -> Image.Image:
        im = Image.fromarray(rgb_np).resize((464, 248), Image.Resampling.BILINEAR)
        dr = ImageDraw.Draw(im)
        firing = act[6] == 1
        holding_use = act[8] == 1
        bcol = (239, 68, 68) if (under_fire or firing) else ((244, 114, 182) if pie_active else ((245, 158, 11) if holding_use else (16, 185, 129)))
        dr.rectangle([254, 42, 458, 114], fill=(10, 15, 24), outline=bcol, width=2)
        keys = []
        if act[0] == 1: keys.append("W")
        elif act[0] == 2: keys.append("S")
        if act[1] == 1: keys.append("A")
        elif act[1] == 2: keys.append("D")
        if act[2] == 1: keys.append("WALK")
        elif act[2] == 2: keys.append("CROUCH")
        if not keys: keys.append("STOP")
        if firing: keys.append("FIRE!")
        if holding_use: keys.append("USE(4)!")
        if buy_name != "none": keys.append(f"BUY:{buy_name.upper()}")
        dr.text((260, 46), f"INTENT: {macro_txt[:19]}", fill=(254, 240, 138))
        dr.text((260, 62), f"KEY: {'+'.join(keys)[:21]}", fill=(248, 113, 113) if firing else (74, 222, 128))
        dr.text((260, 78), f"LOOK:{look_deg[0]:+5.2f}°, {look_deg[1]:+5.2f}°", fill=(225, 240, 255))
        tag = f"HID:({hid_mouse[0]:+d},{hid_mouse[1]:+d})" + (" [PIE!]" if pie_active else "")
        dr.text((260, 94), tag, fill=(244, 114, 182) if pie_active else (148, 163, 184))
        return im

    def on_left_click(ev):
        if ui_state["preset"].get("engine_mode") != "tactical_round" or not (ev.state & 0x0004):
            return
        wx, wz = projector.canvas_to_world(ev.x, ev.y)
        snapped = projector.snap_if_near(wx, wz)
        if snapped is None:
            return
        by = projector.surface_y(snapped[0], snapped[1])
        pr = ui_state["preset"]
        byaw = math.degrees(math.atan2(pr["start"][0] - snapped[0], -(pr["start"][2] - snapped[1])))
        ui_state["enemies"].append({"pos": [snapped[0], by, snapped[1]], "yaw": round(byaw, 1), "move_mode": "hold", "fire": True, "tier": 2})
        redraw_map()
        status_var.set(f"已在单局特训添设老六 Bot ({snapped[0]:.1f}, {snapped[1]:.1f})，点“重开当前”体验主动切角反杀！")

    def on_right_click(ev):
        if ui_state["preset"].get("engine_mode") != "tactical_round":
            return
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
        cur_cfg_name = None
        try:
            loc = MinimapLocalizer(WORKTREE / "nav-assets/lotus.png")
            loc.static_region = visible_grid
            loc.static_layer = LAYER_NAME

            active, paused = False, False
            is_match_mode = True
            actor, resp, prev_exec, exec_lk = None, None, None, None

            def ensure_env(cfg_file: str):
                nonlocal env, cur_cfg_name
                if env is not None and cur_cfg_name == cfg_file:
                    return
                if env is not None:
                    env.close()
                    env = None
                env = LocalTacticalGodotEnv(cfg_file, timeout=45.0)
                cur_cfg_name = cfg_file

            def do_reset(payload):
                nonlocal active, paused, is_match_mode, actor, resp, prev_exec, exec_lk
                pr, en_list = payload
                loc.previous_match = None
                is_match_mode = (pr.get("engine_mode", "tactical_match") == "tactical_match")
                if is_match_mode:
                    ensure_env("tactical_match_v1.json")
                    resp = env.client.call("reset", seed=int(pr["seed"]) + int(time.time()) % 37, match_spec=pr["match_spec"])
                    # Strictly ZERO external task intent passed!
                    actor = HierarchicalAutonomousMatchActorV29(loc, model, dev, shadow_static_data=s_data)
                else:
                    ensure_env("tactical_round_v1.json")
                    resp = env.client.call("reset", seed=int(pr["seed"]) + int(time.time()) % 37, tactical_spec={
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
                    actor = HierarchicalTacticalSmoothPPOActorV28(loc, task, intent, model.v28, dev, shadow_static_data=s_data)
                prev_exec = None
                exec_lk = None
                active, paused = True, False
                ui_q.put(("reset_ok", f"运行中：{pr['name']}"))

            do_reset((dict(ui_state["preset"]), build_enemies_payload()))
            while not stop_ev.is_set():
                if is_match_mode:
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
                if is_match_mode:
                    obs10 = public_match_from_response(resp, prev_exec)
                    act10, dec = actor.decide(obs10, executed_look_deg=exec_lk)
                    before = resp
                    resp = env.client.call("step", action=list(act10), look_deg=list(dec["look_deg"]))
                    exec_lk = extract_executed_continuous_look_from_lockstep(resp)
                    prev_exec = lockstep_match_execution(resp, before, act10)
                    info = resp["info"]
                    msum = info["match"]
                    ui_q.put(("step_match", {
                        "pose": dec.get("pose") or {"valid": False},
                        "act": act10,
                        "phase": dec.get("phase", ""),
                        "macro_intent": dec.get("macro_intent", ""),
                        "visual_side": dec.get("visual_side", ""),
                        "visual_phase": dec.get("visual_phase", ""),
                        "visual_weapon": dec.get("visual_weapon", ""),
                        "visual_shield": dec.get("visual_shield", ""),
                        "visual_min_credits": dec.get("visual_min_credits", 0),
                        "visual_ally_alive": dec.get("visual_ally_alive", 0),
                        "visual_enemy_alive": dec.get("visual_enemy_alive", 0),
                        "buy_name": dec.get("buy_name", "none"),
                        "allies_A": dec.get("allies_minimap_A", 0),
                        "allies_B": dec.get("allies_minimap_B", 0),
                        "look_deg": dec["look_deg"],
                        "hid_mouse": dec["hid_mouse"],
                        "pie_active": bool(dec.get("pie_active", False)),
                        "pie_look_xz": dec.get("pie_look_xz"),
                        "under_fire": bool(dec.get("under_fire", False)),
                        "hp": info.get("hp", 100),
                        "shield": info.get("shield", 0),
                        "msum": msum,
                        "rgb": obs10.rgb.copy(),
                        "mm": obs10.minimap.copy(),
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
        latest_kind, latest_step = None, None
        try:
            while True:
                k, v = ui_q.get_nowait()
                if k == "reset_ok":
                    ui_state["trail"].clear()
                    ui_state["pie_active"] = False
                    ui_state["pie_look_xz"] = None
                    ui_state["last_round_num"] = 1
                    status_var.set(v)
                    redraw_map()
                elif k == "status":
                    status_var.set(v)
                elif k in ("step_match", "step_round"):
                    if k == "step_match":
                        r_now = int(v["msum"]["round_number"])
                        if r_now != ui_state["last_round_num"]:
                            ui_state["trail"].clear()
                            ui_state["last_round_num"] = r_now
                    if v["pose"].get("valid"):
                        ui_state["trail"].append((v["pose"]["x"], v["pose"]["z"]))
                    latest_kind, latest_step = k, v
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

            if latest_kind == "step_match":
                ms = v["msum"]
                rnum = int(ms["round_number"])
                half_txt = "加时赛 OT" if rnum > 24 else ("下半场·已自动换边!" if rnum > 12 else "上半场")
                side_cn = "进攻方 ATK" if ms["current_side"] == "attacker" else "防守方 DEF"
                score_var.set(
                    f"比分: 我方({side_cn}) {ms['my_score']} : {ms['enemy_score']} 敌方 | 第 {rnum} 局 ({half_txt}) | "
                    f"阶段: {str(ms['phase']).upper()} ({ms['phase_time_left']:.0f}s) | 资金: ${ms['my_credits']} | "
                    f"武器: {str(ms['current_weapon']).upper()} + 护甲 {ms['current_shield']}"
                )
                brain_var.set(
                    f"纯画面解码: 阵营={v['visual_side'].upper()} 阶段={v['visual_phase'].upper()} "
                    f"存活={v['visual_ally_alive']}v{v['visual_enemy_alive']} 友军小地图(A:{v['allies_A']},B:{v['allies_B']}) | "
                    f"自主意图: {v['macro_intent']} | 买枪: {v['buy_name'].upper()}"
                )
                telem_var.set(
                    f"底盘:{v['phase']} | HP:{v['hp']}+{v['shield']} | 视角:({lk[0]:+5.2f}°,{lk[1]:+5.2f}°) | "
                    f"HID:({hm[0]:+d},{hm[1]:+d}) | 盲区:{pie_str} | 累计胜局:{ms['total_rounds_won']}/{ms['total_rounds_completed']} | 经济合规:{ms['econ_compliant_rounds']}/{ms['econ_audited_rounds']}"
                )
                if ms["match_ended"]:
                    res = "整场 BO24 比赛夺冠胜利 (MATCH VICTORY)!" if ms["match_won"] else "整场比赛结束"
                    status_var.set(f"{res} 最终比分 {ms['my_score']} : {ms['enemy_score']} ({ms['match_outcome']}) | 半场换边 {ms['halftime_swap_count']} 次 | 友伤 {ms['friendly_fire_hits']}")
                ui_state["rgb_photo"] = ImageTk.PhotoImage(
                    annotate_rgb(v["rgb"], v["act"], v["macro_intent"], lk, hm, v["pie_active"], v["under_fire"], v["buy_name"])
                )
            else:
                score_var.set(f"v28 单局特训兼容模式 | HP: {v['hp']} + 护甲 {v['shield']} | 清敌: {v['killed']}/{v['spawned']}")
                brain_var.set(f"单局阶段: {v['phase']} | Ctrl+左键地图可添设老六Bot，右键地图可改起点")
                telem_var.set(f"阶段:{v['phase']} | 视角:({lk[0]:+5.2f}°,{lk[1]:+5.2f}°) | HID:({hm[0]:+d},{hm[1]:+d}) | 盲区:{pie_str}")
                if v["round_ended"]:
                    res_txt = "回合胜利 (ROUND WON)!" if v["round_won"] else "回合失利"
                    status_var.set(f"{res_txt} 结局: {v['outcome']} | 清敌 {v['killed']}/{v['spawned']}")
                ui_state["rgb_photo"] = ImageTk.PhotoImage(
                    annotate_rgb(v["rgb"], v["act"], v["phase"], lk, hm, v["pie_active"], v["under_fire"], "none")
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
