"""Chinese desktop launcher. Tk owns the UI thread; capture/upload run on a worker."""
import json
import queue
import shutil
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from .env import ROOT
from .native_capture import record_native
from .corrections import load_case
from .exchange import pull, push, DEFAULT_REPO
from .capture_presets import PRESETS, completed_presets, preset_request

COURSES = [
    ("路线行走", "lotus_route", "只走路：跟随旁边的路线示意图，从 A Root 走到绿色终点圈（A 入口训练区）。不用逐个踩中中途点。"),
    ("停稳射击", "lotus_shooting", "沿路线寻找可见敌人，停稳后瞄准射击；没命中就继续修正准星，确认击杀后再前进到绿色终点圈。"),
    ("补录 · 近距有敌", "lotus_close_engagement", "从路线中段开始，敌人在前方约 3 米。看清画面再行动：发现敌人就停稳瞄准，确认击杀后再继续到绿色终点圈；不必刻意先按 W，也不用回头补前面的路线点。变化编号按本批补录清单填写。"),
    ("补录 · 近距无人", "lotus_close_clear", "与“近距有敌”从同一位置开始，但没有敌人。确认前方无人后直接沿通道前进，不开枪，走到绿色终点圈。变化编号按本批补录清单填写。"),
    ("换弹与前进", "lotus_reload", "先换弹，再处理敌人并完成路线。"),
    ("调整视角", "lotus_recovery", "将视角恢复到正常高度，再完成路线。"),
    ("组合交战", "lotus_movement_combat", "移动、停稳射击、换弹并完成路线。"),
]
ISSUES = {"window_lost_focus": "切换了窗口", "render_or_disk_too_slow": "本机出现明显卡顿",
          "sustained_render_lag": "画面处理连续或严重延迟，已保留具体耗时日志",
          "writer_queue_full": "硬盘保存跟不上", "capture_failed": "获取画面失败",
          "guide_failed": "路线引导窗口未能启动，请重新启动本关",
          "user_aborted": "主动放弃", "window_closed": "关闭了游戏窗口"}


def main():
    root = tk.Tk(); root.title("Agent Lab · Windows 本机示范台")
    root.geometry("860x760"); root.minsize(820, 740)
    panel = ttk.Frame(root, padding=24); panel.pack(fill="both", expand=True)
    ttk.Label(panel, text="本机玩游戏，云端训练", font=("Microsoft YaHei", 20, "bold")).pack(anchor="w")
    ttk.Label(panel, text="选择课程或云端发来的纠错题。游戏、画面和按键全部在这台电脑运行。").pack(anchor="w", pady=10)
    selected = tk.StringVar(); picker = ttk.Combobox(panel, textvariable=selected, state="readonly", width=65)
    picker.pack(fill="x", pady=8)
    hint = tk.StringVar(); ttk.Label(panel, textvariable=hint, wraplength=710).pack(anchor="w", pady=8)
    batch_progress = tk.StringVar()
    ttk.Label(panel, textvariable=batch_progress, wraplength=730, foreground="#175b55").pack(anchor="w")
    row = ttk.Frame(panel); row.pack(fill="x", pady=8)
    ttk.Label(row, text="变化编号").pack(side="left")
    seed = tk.StringVar(value="42"); seed_input = ttk.Entry(row, textvariable=seed, width=9); seed_input.pack(side="left", padx=8)
    split = tk.StringVar(value="训练示范")
    split_box = ttk.Combobox(row, textvariable=split, values=["训练示范", "独立验证"], state="readonly", width=12)
    split_box.pack(side="left"); ttk.Label(row, text="验证集不用于学习；仅训练分区的纠错题可录制。").pack(side="left", padx=8)
    ttk.Label(panel, text="本轮 01–08 自动固定编号和训练用途，每项保存一条即可。01–06 从中段开始，07–08 从 A Root 开始。\n先录 01、03 检查手感，再录其余项目；目标是绿色终点圈，不是整个 A Site。",
              wraplength=710).pack(anchor="w", pady=4)
    controls = ttk.Frame(panel); controls.pack(fill="x", pady=12)
    status = tk.StringVar(value="准备就绪。先选关，再点击开始。")
    ttk.Label(panel, textvariable=status, wraplength=710, foreground="#175b55").pack(anchor="w", pady=8)
    ttk.Separator(panel).pack(fill="x", pady=12)
    ttk.Label(panel, text="GitHub 数据交换", font=("Microsoft YaHei", 12, "bold")).pack(anchor="w")
    repo = tk.StringVar(value=DEFAULT_REPO)
    ttk.Entry(panel, textvariable=repo).pack(fill="x", pady=6)
    ttk.Label(panel, text="当前仓库公开：上传的游戏画面、操作和题目附件也会公开。不会上传密码、桌面或配置文件。",
              wraplength=710).pack(anchor="w")
    transfers = ttk.Frame(panel); transfers.pack(fill="x", pady=12)
    ttk.Label(panel, text="游戏中 Enter 开始；成功后 Enter 确认保存；Esc 放弃返回。\n上传需要 GitHub CLI（gh）已登录。首次请运行 gh auth login。",
              wraplength=710).pack(anchor="w", pady=8)
    results = queue.Queue(); busy = False; items = []; buttons = []

    def refresh():
        previous = selected.get()
        items.clear()
        for preset in PRESETS:
            items.append((preset.title, ROOT / "configs" / (preset.scenario + ".json"),
                          None, preset.instruction, preset))
        for title, key, description in COURSES:
            items.append((title, ROOT / "configs" / (key + ".json"), None, description, None))
        for path in sorted((ROOT / "runs/corrections-v215").glob("*/case.json")):
            try:
                c = load_case(path)
            except ValueError:
                continue  # Older-engine tasks remain on disk; do not relabel them as current tasks.
            if c.get("status") != "model_passed_once":
                items.append(("纠错 · " + c["title"] + " · " + c["id"][:6], None, path,
                              c["note"] + " 需要完整重做，不是直接从卡住的一帧开始。", None))
        done = completed_presets(ROOT)
        pending = [str(i + 1).zfill(2) for i, p in enumerate(PRESETS) if p.title not in done]
        batch_progress.set(f"本批本地已保存 {len(done)}/8 项；"
                           + ("待录：" + "、".join(pending) if pending else "可核对操作规范后上传。")
                           + "（已保存不等于已上传或人工审核通过）")
        titles = [x[0] for x in items]
        picker["values"] = titles
        picker.current(titles.index(previous) if previous in titles else 0); describe()

    def describe(*_):
        if picker.current() >= 0:
            _, _, case, description, preset = items[picker.current()]
            hint.set(description)
            if preset:
                seed.set(str(preset.seed)); split.set("训练示范")
            elif case:
                split.set("训练示范")
            seed_input.configure(state="disabled" if case or preset else "normal")
            split_box.configure(state="disabled" if case or preset else "readonly")

    def work(function, message):
        nonlocal busy
        if busy: return
        busy = True; status.set(message)
        for b in buttons: b.configure(state="disabled")
        picker.configure(state="disabled")
        seed_input.configure(state="disabled"); split_box.configure(state="disabled")
        def target():
            try: results.put((True, function()))
            except Exception as e: results.put((False, str(e)))
        threading.Thread(target=target, daemon=True).start()

    def record():
        if shutil.disk_usage(ROOT).free < 1024 ** 3:
            messagebox.showerror("录制空间不足", "项目所在磁盘剩余不足 1 GB。请先释放空间或迁移项目，避免录制中途保存失败；不要删除未备份的示范。")
            return
        _, scenario, case, _, preset = items[picker.current()]
        try:
            number = preset.seed if preset else int(seed.get())
            if not 0 <= number < 100000: raise ValueError()
        except ValueError:
            messagebox.showerror("变化编号", "请输入 0 到 99999 之间的整数。"); return
        chosen_split = "train" if case or preset or split.get() == "训练示范" else "validation"
        request = (preset_request(preset, ROOT) if preset else
                   dict(scenario=scenario, case=case, seed=number, split=chosen_split))
        def capture():
            path = record_native(**request)
            m = json.loads((path / "episode.json").read_text(encoding="utf-8"))
            reasons = "、".join(ISSUES.get(x, "数据校验未通过") for x in m["quality_issues"])
            return "示范已保存，可上传供云端训练。" if m["accepted"] else "本次记录已保存供检查，未进入训练。" + reasons
        work(capture, "正在打开本机游戏。请在游戏窗口按 Enter 开始；结束后会自动回到这里。")

    def download():
        chosen_repo = repo.get().strip()
        def receive():
            result = pull(ROOT / "runs/corrections-v215", "tasks", chosen_repo)
            archived = result.get("archived", 0)
            return (f"题目同步完成：新增 {result['imported']} 题，已有 {result['skipped']} 题。"
                    + (f"另有 {archived} 道旧开发题已归档，仅供分析。" if archived else ""))
        work(receive, "正在从 GitHub 下载尚未接收的纠错题包…")

    def upload():
        chosen_repo = repo.get().strip()
        work(lambda: "已上传示范批次：" + push(ROOT / "runs/demonstrations-v215", "demos", chosen_repo), "正在校验并上传成功示范附件…")

    def instructions():
        window = tk.Toplevel(root); window.title("本轮录制操作说明 · 先阅读，再开始")
        window.geometry("880x760")
        frame = ttk.Frame(window, padding=14); frame.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(frame); scroll.pack(side="right", fill="y")
        text = tk.Text(frame, wrap="word", font=("Microsoft YaHei", 11),
                       padx=12, pady=12, yscrollcommand=scroll.set)
        text.pack(fill="both", expand=True); scroll.configure(command=text.yview)
        text.tag_configure("heading", font=("Microsoft YaHei", 14, "bold"), spacing1=12, spacing3=8)
        text.tag_configure("item", font=("Microsoft YaHei", 11, "bold"), spacing1=8)
        table_headers = None
        for line in (ROOT / "docs/local-capture-20261130.md").read_text(encoding="utf-8").splitlines():
            line = line.replace("**", "").replace("`", "")
            if line.startswith("#"):
                text.insert("end", line.lstrip("# ") + "\n", "heading")
            elif line.startswith("|"):
                cells = [part.strip() for part in line.strip("|").split("|")]
                if all(set(cell) <= set("-: ") for cell in cells):
                    continue
                if table_headers is None:
                    table_headers = cells
                    continue
                text.insert("end", cells[0] + "\n", "item")
                for heading, value in zip(table_headers[1:], cells[1:]):
                    text.insert("end", heading + "：" + value + "\n")
                text.insert("end", "\n")
            else:
                table_headers = None
                text.insert("end", line + "\n")
        text.configure(state="disabled")

    for parent, text, action in [(controls, "开始本机录制", record), (controls, "刷新题目", refresh),
                                  (controls, "本轮操作说明", instructions),
                                  (transfers, "下载云端纠错题", download), (transfers, "上传成功示范", upload)]:
        b = ttk.Button(parent, text=text, command=action); b.pack(side="left", padx=(0, 12)); buttons.append(b)
    picker.bind("<<ComboboxSelected>>", describe)

    def poll():
        nonlocal busy
        try:
            ok, value = results.get_nowait(); busy = False
            for b in buttons: b.configure(state="normal")
            picker.configure(state="readonly")
            if ok: refresh(); status.set(str(value))
            else:
                describe(); status.set("操作失败：" + value); messagebox.showerror("操作失败", value)
        except queue.Empty: pass
        root.after(150, poll)

    def close():
        if busy: messagebox.showinfo("任务进行中", "请先在游戏中按 Esc 返回，或等待当前传输结束。")
        else: root.destroy()
    root.protocol("WM_DELETE_WINDOW", close)
    refresh(); poll(); root.mainloop()


if __name__ == "__main__": main()
