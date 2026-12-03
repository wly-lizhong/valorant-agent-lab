"""Chinese formal v2 recording and immutable Release data exchange."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from valorant_lab.env import ROOT
from valorant_lab.resources import root as resource_root
from valorant_lab.plan_capture import TASKS, trials, load_plan_clip

ISSUES = {
    'task_not_completed': '没有完成路线和敌人目标',
    'initial_window_not_neutral': '开始太急：准备结束后先停半秒再操作',
    'no_movement': '没有记录到行走', 'no_turning': '无人路线没有转向',
    'no_target_firing': '无人关出现开火', 'move_before_fire_missing': '开火前没有先移动',
    'engagement_not_completed': '敌人没有被击杀', 'post_kill_movement_missing': '击杀后没有继续行走',
    'human_engagement_not_completed': '接管后没有完成剩余敌人的瞄准击杀',
    'sustained_firing_while_moving': '仍按着移动键持续开火，请停稳再射击',
    'post_kill_fire_not_released': '击杀后持续开火过久，请先松开左键再走',
    'incomplete_capture': '录制未正常结束', 'not_human': '不是人工录制',
}


def completed_recordings(output, *, corrections=False):
    """Only verified captures block a retake; keep invalid raw data for review."""
    from valorant_lab.plan_capture import reject_plan_clip
    done=set();errors=[]
    for path in sorted(Path(output).glob('plan-*/capture.json')):
        try:
            if not json.loads(path.read_text(encoding='utf-8-sig')).get('accepted'):continue
            meta,_=load_plan_clip(path.parent,require_accepted=True)
            done.add(meta.get('correction_case_id') if corrections else meta.get('trial'))
        except (OSError,ValueError,EOFError,KeyError,TypeError) as error:
            reject_plan_clip(path.parent,error)
            errors.append(dict(clip_id=path.parent.name,error=repr(error)))
    return done,errors


def gui(root=ROOT, output=None, *, tasks=None):
    import queue
    import threading
    import tkinter as tk
    from tkinter import ttk, messagebox
    from valorant_lab.native_plan import record_plan, record_correction
    from valorant_lab.plan_takeover import load_case
    from valorant_lab.source_capture import read_json
    from valorant_lab.exchange import push
    root = Path(root)
    output = Path(output) if output else resource_root('run', root)/'source-plan-clips'
    specs = {p.parent.name:load_case(p) for p in sorted(Path(tasks).glob('plan-case-*/case.json'))} if tasks else trials()
    if not specs:
        raise ValueError('本机没有新版纠错题。请先运行 pull-tasks 下载已发布题包，或导入维护者提供的 source-plan-tasks 包。旧版纠错题不能混用。')
    ids = list(specs)
    win = tk.Tk(); win.title('真实失败接管纠正 · 动作协议 v2' if tasks else '连续操作正式录制 · 动作协议 v2'); win.geometry('850x700')
    frame = ttk.Frame(win, padding=24); frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='走路 → 瞄准点射 → 停火继续走', font=('Microsoft YaHei', 18, 'bold')).pack(anchor='w')
    ttk.Label(frame, text=f'本批 {len(specs)} 个真实训练失败现场；每题一条成功纠正即可。' if tasks else '本批 8 条训练 + 4 条独立验证。旧六条技术片保留，不会改成训练数据。').pack(anchor='w', pady=8)
    choices = ([specs[key]['title'] for key in ids] if tasks else
               [f'{key} · {"训练" if specs[key]["split"] == "train" else "独立验证"} · {TASKS[specs[key]["task"]][0]}' for key in ids])
    box = ttk.Combobox(frame, values=choices, state='readonly'); box.current(0); box.pack(fill='x', pady=10)
    directions = tk.StringVar(); ttk.Label(frame, textvariable=directions, wraplength=755, justify='left').pack(fill='x', pady=10)
    common = ('游戏内 Enter 开始。准备完成后先静止半秒，再按题目操作。\n'
              '优先瞄头，打中身体并完成击杀也有效；不要为了好看补开两枪。\n'
              '敌人倒下后松开左键，再移动到终点。看到“任务完成”后 Enter 确认。\n'
              'Esc 放弃；切窗口、丢失鼠标或明显卡顿的片段不进入学习。\n'
              '只用 WASD、鼠标、左键和 R；暂不录静步、蹲伏、开镜、切枪。')
    if tasks:
        common = ('Enter 启动自动重放，期间不要操作。看到“核对通过/按 Enter 接管”后再按 Enter。\n'
                  '准备完成先松开所有键停半秒，再纠正当前状态；不用回起点，也不用刻意先按 W。\n'
                  '停稳、瞄准可见敌人，优先头部但身体击杀也有效；短点射，倒下立即松开左键，不补枪。\n'
                  '击杀后继续走到原终点，看到任务完成后 Enter 保存。Esc 放弃；失败和卡顿会保留供检查。\n'
                  '只用 WASD、鼠标、左键和 R。自动重放不会作为正确示范训练。')
    ttk.Label(frame, text=common, wraplength=755, justify='left').pack(fill='x', pady=8)
    progress = tk.StringVar(); ttk.Label(frame, textvariable=progress).pack(anchor='w', pady=8)
    status = tk.StringVar(value='选择一道纠错题，自动重放到模型出错处后接管。' if tasks else '先录 T01 一条，核对手感与保存成功后，再录本批剩余题。')
    ttk.Label(frame, textvariable=status, wraplength=755).pack(fill='x', pady=8)
    messages = queue.Queue(); busy = False; buttons = []
    def refresh():
        done,errors=completed_recordings(output,corrections=bool(tasks))
        if errors:status.set(f'{len(errors)} 条旧片段未通过文件核验，原始文件已保留；对应题可以重新录制。')
        if tasks: progress.set(f'本机已保存：{len(done.intersection(ids))}/{len(ids)} 条纠正')
        else: progress.set(f'本机已保存：训练 {sum(isinstance(k,str) and k.startswith("T") for k in done)}/8，独立验证 {sum(isinstance(k,str) and k.startswith("V") for k in done)}/4')
        return done
    def describe(*_):
        key = ids[box.current()]; spec = specs[key]
        directions.set(f'固定场景编号 {spec["engine_seed"]} · '+(spec['instructions'] if tasks else TASKS[spec['task']][2]))
    box.bind('<<ComboboxSelected>>', describe); describe(); refresh()
    def work(fn, text):
        nonlocal busy
        if busy: return
        busy = True; status.set(text); box.configure(state='disabled')
        for button in buttons: button.configure(state='disabled')
        def execute():
            try: messages.put(('ok', fn()))
            except Exception as error: messages.put(('error', str(error)))
        threading.Thread(target=execute, daemon=True).start()
    def record():
        key = ids[box.current()]
        if key in refresh():
            status.set(f'{key} 已保存成功，请先选择未完成题或上传。本批每题只需要一条有效示范。')
            return
        def job():
            path = (record_correction(Path(tasks)/key/'case.json',root=root,output=output) if tasks
                    else record_plan(key, root=root, output=output))
            meta = read_json(path/'capture.json')
            if meta['accepted']: return f'{key} 已确认保存。\n{path}'
            issues = [ISSUES.get(issue, issue) for issue in meta['audit']['issues']]
            return f'{key} 未进入有效示范，原始片段保留。'+('；'.join(issues) or '未人工确认')+f'\n{path}'
        work(job, '正在打开游戏。请在游戏内操作，完成并确认保存后再回到此窗口。')
    def upload():
        work(lambda: '已上传正式示范批次：'+push(output, 'source-plans'), '正在校验并上传所有已确认示范，可一次上传全部录制。')
    actions = ttk.Frame(frame); actions.pack(fill='x', pady=14)
    for text, callback in [('开始本题录制', record), ('上传全部已保存示范', upload)]:
        button = ttk.Button(actions, text=text, command=callback); button.pack(side='left', padx=(0, 16)); buttons.append(button)
    def poll():
        nonlocal busy
        try:
            kind, value = messages.get_nowait(); busy = False; status.set(value)
            box.configure(state='readonly')
            for button in buttons: button.configure(state='normal')
            done = refresh()
            if kind == 'error': messagebox.showerror('需要处理', value)
            elif ids[box.current()] in done:
                remaining = [key for key in ids if key not in done]
                if remaining: box.current(ids.index(remaining[0])); describe()
        except queue.Empty: pass
        win.after(150, poll)
    def close():
        if busy: messagebox.showinfo('正在操作', '请先在游戏内按 Esc 返回，或等待上传完成，再关闭。')
        else: win.destroy()
    win.protocol('WM_DELETE_WINDOW', close); poll(); win.mainloop()


def main():
    parser = argparse.ArgumentParser(description='正式连续动作录制；不加载模型，不启动学习')
    parser.add_argument('action', choices=['gui', 'gui-corrections', 'list', 'record', 'correct', 'audit', 'push', 'pull', 'pull-tasks', 'import-tasks'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--trial', choices=list(trials()), default='T01')
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--tag')
    parser.add_argument('--tasks',type=Path)
    parser.add_argument('--case',type=Path)
    parser.add_argument('--archive',type=Path)
    args = parser.parse_args()
    correction=args.action in ('gui-corrections','correct')
    output = args.output or resource_root('run', args.root)/('source-plan-corrections' if correction else 'source-plan-clips')
    tasks=args.tasks or resource_root('run',args.root)/'source-plan-tasks'
    if args.action == 'gui': return gui(args.root, output)
    if args.action == 'gui-corrections':return gui(args.root,output,tasks=tasks)
    if args.action == 'correct':
        if not args.case:parser.error('--case required')
        from valorant_lab.native_plan import record_correction
        return print(record_correction(args.case,root=args.root,output=output))
    if args.action in ('pull-tasks','import-tasks'):
        from valorant_lab.exchange import pull,unpack
        if args.action=='import-tasks' and not args.archive:parser.error('--archive required')
        return print(pull(tasks,'source-plan-tasks',tag=args.tag) if args.action=='pull-tasks' else unpack(args.archive,tasks,'source-plan-tasks'))
    if args.action == 'list':
        print(json.dumps([{**spec, 'trial': key, 'title': TASKS[spec['task']][0], 'instructions': TASKS[spec['task']][2]} for key, spec in trials().items()], ensure_ascii=False, indent=2))
    elif args.action == 'record':
        from valorant_lab.native_plan import record_plan
        print(record_plan(args.trial, root=args.root, output=output))
    elif args.action == 'audit':
        if not args.directory: parser.error('--directory required')
        meta, rows = load_plan_clip(args.directory, require_accepted=True)
        print(json.dumps({'clip_id': meta['clip_id'], 'split': meta['split'], 'train_eligible': meta['train_eligible'], 'windows': len(rows), 'audit': meta['audit']}, ensure_ascii=False, indent=2))
    else:
        from valorant_lab.exchange import push, pull
        print(push(output, 'source-plans') if args.action == 'push' else pull(output, 'source-plans', tag=args.tag))


if __name__ == '__main__': main()
