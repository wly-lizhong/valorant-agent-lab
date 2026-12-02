"""Chinese technical recorder/replay command entry, without model loading."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from valorant_lab.env import ROOT


def gui():
    import queue
    import threading
    import tkinter as tk
    from tkinter import ttk,messagebox
    from valorant_lab.native_source import TRIALS,record_source
    from valorant_lab.source_capture import read_json
    from valorant_lab.exchange import push
    win=tk.Tk();win.title('源策略录制 · 六条技术试片');win.geometry('780x480')
    frame=ttk.Frame(win,padding=24);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='先检查操作是否被准确记录',font=('Microsoft YaHei',18,'bold')).pack(anchor='w')
    ttk.Label(frame,text='每条约20秒。这6条仅用于录制协议验收，不会自动进入训练。').pack(anchor='w',pady=8)
    selected=tk.StringVar(value=next(iter(TRIALS)))
    choices=[f'{k} · {v[0]}' for k,v in TRIALS.items()]
    box=ttk.Combobox(frame,values=choices,state='readonly');box.current(0);box.pack(fill='x',pady=10)
    instructions=tk.StringVar();ttk.Label(frame,textvariable=instructions,wraplength=720,justify='left').pack(fill='x',pady=10)
    status=tk.StringVar(value='请选择一项，点击开始。游戏内按 Enter 开始，结束后 Enter 保存；Esc 放弃。')
    ttk.Label(frame,textvariable=status,wraplength=720).pack(fill='x',pady=12)
    messages=queue.Queue();busy=False;buttons=[];output=ROOT/'runs/source-technical-clips'
    def describe(*_):
        key=box.get().split(' · ')[0];selected.set(key)
        instructions.set(TRIALS[key][2]+'\n\n只需WASD、鼠标、左键、R及空格；本版不录静步、蹲伏、开镜或切枪。')
    box.bind('<<ComboboxSelected>>',describe);describe()
    def work(fn,text):
        nonlocal busy
        if busy:return
        busy=True;status.set(text)
        for b in buttons:b.configure(state='disabled')
        def execute():
            try:messages.put(('ok',fn()))
            except Exception as error:messages.put(('error',str(error)))
        threading.Thread(target=execute,daemon=True).start()
    def record():
        trial=selected.get()
        def job():
            path=record_source(trial)
            m=read_json(path/'capture.json')
            return f'第{trial}条'+('已确认保存。' if m['accepted'] else '未保存为有效技术片；保留了检查证据。')+'\n'+str(path)
        work(job,'游戏正在打开。第06条会先重放，请等待中文接管提示；录制时不用操作此窗口。')
    def upload():work(lambda:'已上传技术片批次：'+push(output,'source-clips'),'正在校验并上传所有已保存的有效技术片……')
    actions=ttk.Frame(frame);actions.pack(fill='x',pady=18)
    for text,fn in [('开始本机试录',record),('上传已保存技术片',upload)]:
        b=ttk.Button(actions,text=text,command=fn);b.pack(side='left',padx=(0,16));buttons.append(b)
    def poll():
        nonlocal busy
        try:
            kind,value=messages.get_nowait();busy=False;status.set(value)
            for b in buttons:b.configure(state='normal')
            if kind=='error':messagebox.showerror('需要处理',value)
        except queue.Empty:pass
        win.after(150,poll)
    def close():
        if busy:messagebox.showinfo('操作进行中','请先在游戏内按Esc返回，或等待上传结束，再关闭此窗口。')
        else:win.destroy()
    win.protocol('WM_DELETE_WINDOW',close);poll();win.mainloop()


def main():
    parser=argparse.ArgumentParser(description='源策略技术录制：原生输入、回放与验收，不启动训练')
    parser.add_argument('action',choices=['gui','record','replay','prefix'])
    parser.add_argument('--trial',choices=['01','02','03','04','05','06'],default='01')
    parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--directory',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--prefix',type=Path)
    parser.add_argument('--windows',type=int);parser.add_argument('--script-test',action='store_true')
    parser.add_argument('--mode',choices=['raw','derived'],default='raw');parser.add_argument('--delay-ms',type=int,choices=[0,25],default=0)
    a=parser.parse_args()
    if a.action=='gui':return gui()
    if a.action=='record':
        from valorant_lab.native_source import record_source
        print(record_source(a.trial,root=a.root,output=a.output,script_test=a.script_test,windows=a.windows,prefix=a.prefix))
    elif a.action=='prefix':
        if not a.directory or not a.output:parser.error('--directory and --output required')
        from valorant_lab.source_capture import prepare_prefix
        print(prepare_prefix(a.directory,a.output,windows=a.windows or 32))
    else:
        if not a.directory or not a.output:parser.error('--directory and --output required')
        from valorant_lab.source_replay import replay_clip
        print(replay_clip(a.directory,a.output,root=a.root,mode=a.mode,delay_ms=a.delay_ms))


if __name__=='__main__':main()
