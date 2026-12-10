"""Chinese destination controls. No route/debug marks are drawn in policy RGB.

Runs the same public-pixel rule A locally, without Torch/model downloads.
The game/engine must already be built with navigation HUD support.
"""
import argparse
from pathlib import Path
import queue
import threading
import os,time


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--ui-only',action='store_true');p.add_argument('--check-ui',action='store_true')
    p.add_argument('--graph',default='configs/navigation_graph_lotus_a_shortcuts_v5.json');a=p.parse_args()
    import tkinter as tk
    from tkinter import ttk
    from .planning import CorridorGraph
    graph=CorridorGraph(a.root/a.graph)
    window=tk.Tk();window.title('Agent Lab · 地图导航 · 规则 A');window.geometry('720x430')
    if a.check_ui:window.withdraw()
    frame=ttk.Frame(window,padding=24);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='选择目的地，让角色自己走过去',font=('Microsoft YaHei UI',17,'bold')).pack(anchor='w',pady=(0,16))
    names={v['name']:k for k,v in graph.targets().items()};choice=tk.StringVar(value=next((n for n,k in names.items() if k!='a_root'),next(iter(names))))
    ttk.Combobox(frame,textvariable=choice,values=list(names),state='readonly',width=35).pack(anchor='w')
    mode=tk.StringVar(value='兼容试玩（可能慢放）' if os.name=='nt' else '实时实验（可能因延迟停止）')
    ttk.Combobox(frame,textvariable=mode,values=['兼容试玩（可能慢放）','实时实验（可能因延迟停止）'],state='readonly',width=35).pack(anchor='w',pady=8)
    status=tk.StringVar(value='仅新开局从 A 根部出发；到达后更换目的地，会从当前位置继续。')
    ttk.Label(frame,textvariable=status,wraplength=580,font=('Microsoft YaHei UI',11)).pack(anchor='w',pady=18)
    controls=ttk.Frame(frame);controls.pack(anchor='w')
    commands=queue.Queue();messages=queue.Queue();worker=None

    def run(goal,compatibility):
        env=None;client=None
        try:
            import cv2
            cv2.setNumThreads(1)
            from ..env import ValorantNavigationEnv
            from .localization import MinimapLocalizer
            from .controller import VisualFollower
            from .realtime import NavigationRealtimeClient,public_from_realtime
            from .observation import NOOP
            messages.put('正在打开地图…')
            os.environ['VALORANT_LAB_SEQUENCE_PIPELINE']='1'
            if compatibility:
                from .compatibility import CompatibilitySession
                from ..resources import preflight,tree_bytes
                preflight(a.root/'runs/navigation-preview',128*1024**2,
                    occupied_bytes=sum(tree_bytes(a.root/name) for name in
                        ('runs/navigation-preview','runs/source-plan-windows','runs/navigation-python','.cache/managed')))
                env=ValorantNavigationEnv(a.root/'configs/navigation_preview_v1.json',root=a.root,timeout=10)
                player=CompatibilitySession(env,graph,a.root,goal,record=True)
                messages.put('规则 A 兼容试玩中；低配电脑可能慢放。这不是实时性能验收。')
                notified=None
                try:
                    while True:
                        try:command,value=commands.get(timeout=.05 if player.paused or player.actor.state in ('arrived','failed') else .001)
                        except queue.Empty:command=None;value=None
                        if command:
                            player.control(command,value);notified=None
                            if command=='cancel':messages.put('已取消，操作已释放。');break
                            if command=='pause':messages.put('已暂停，点击“继续”或更换目标。')
                            else:messages.put('正在导航到：'+graph.data['nodes'][player.goal]['name'])
                        state=player.advance()
                        if state in ('arrived','failed') and state!=notified:
                            messages.put('已到达并停稳，可以选择下一目的地。' if state=='arrived' else '本次未完成：'+player.actor.reason)
                            notified=state
                finally:
                    destination=a.root/'runs/navigation-preview'/time.strftime('%Y%m%d-%H%M%S')
                    player.save(destination)
                return
            env=ValorantNavigationEnv(a.root/'configs/navigation_preview_v1.json',root=a.root,timeout=10,realtime=True)
            client=NavigationRealtimeClient(env.client);client.reset_scenario(626101,graph.data['nodes']['a_root']['point'],0)
            loc=MinimapLocalizer(a.root/'nav-assets/lotus.png');loc.locate(public_from_realtime(client.frame))
            actor=VisualFollower(loc,graph);actor.set_goal(goal);actor.decide(public_from_realtime(client.frame))
            actor=VisualFollower(loc,graph);actor.set_goal(goal);current=client.start();previous=None;paused=False
            messages.put('导航中。可以更换目的地；暂停会立即松开所有操作。');notified=None;leg_ticks=0
            while True:
                try:command,value=commands.get_nowait()
                except queue.Empty:command=None;value=None
                if command=='cancel':messages.put('已取消，操作已释放。');break
                if command in ('pause','goal','resume'):
                    # The engine invalidates queued inputs before accepting a new goal.
                    client.cancel()
                    # Do not invent the unavailable pre-cancel action window. Wait for
                    # one actually observed complete neutral window in the new epoch.
                    current=client.observe();previous=None
                    notified=None
                    if command=='goal':leg_ticks=0
                    if command=='pause':actor.pause();paused=True;messages.put('已暂停控制；点击“继续”恢复。')
                    elif command=='resume':actor.resume();paused=False;messages.put('继续导航。')
                    else:actor.set_goal(value);paused=False;messages.put('已更换目的地，正在重新规划。')
                obs=public_from_realtime(current,previous)
                action,decision=actor.decide(obs)
                if not paused and actor.state not in ('arrived','failed') and leg_ticks>=3600:
                    actor.state='failed';actor.reason='当前目标超过60秒';action=NOOP
                if actor.state in ('arrived','failed') and actor.state!=notified:
                    messages.put('已到达并停稳；可从当前位置更换目的地。' if actor.state=='arrived' else '本次未完成：'+actor.reason+'；可更换目标。')
                    notified=actor.state
                previous=current;current=client.exchange(NOOP if paused else action)
                if not paused and actor.state not in ('arrived','failed'):leg_ticks+=current['tick']-previous['tick']
                if current['terminated'] or current['truncated']:messages.put('本次场景已结束。可以重新选择目的地并开始。');break
        except Exception as exc:
            messages.put('本次已停止：'+str(exc)+'。可使用兼容试玩；失败记录会保留。')
        finally:
            if client:
                try:client.pause()
                except Exception:pass
            if env:env.close()

    def start():
        nonlocal worker
        if a.ui_only:status.set('界面预览：尚未启动引擎。');return
        goal=names[choice.get()]
        if worker and worker.is_alive():commands.put(('goal',goal));return
        while not commands.empty():commands.get_nowait()
        worker=threading.Thread(target=run,args=(goal,mode.get().startswith('兼容')),daemon=True);worker.start()
    ttk.Button(controls,text='开始 / 更换目标',command=start).pack(side='left',padx=(0,8))
    ttk.Button(controls,text='暂停',command=lambda:commands.put(('pause',None))).pack(side='left',padx=4)
    ttk.Button(controls,text='继续',command=lambda:commands.put(('resume',None))).pack(side='left',padx=4)
    ttk.Button(controls,text='取消',command=lambda:commands.put(('cancel',None))).pack(side='left',padx=4)
    notice=graph.data.get('ui_notice','当前入口使用已核查通路的规则导航。学习候选需通过独立验收后才可替换。\n未开放的区域不会出现在目的地列表中。')
    ttk.Label(frame,text=notice,wraplength=580).pack(anchor='w',pady=18)
    def pump():
        while not messages.empty():status.set(messages.get_nowait())
        window.after(100,pump)
    def close():
        commands.put(('cancel',None))
        if worker and worker.is_alive():
            status.set('正在释放操作并关闭…');window.after(100,close_when_done)
        else:window.destroy()
    def close_when_done():
        if worker and worker.is_alive():window.after(100,close_when_done)
        else:window.destroy()
    window.protocol('WM_DELETE_WINDOW',close)
    if a.check_ui:
        assert names and len(controls.winfo_children())==4
        print(f'Chinese UI constructed:{len(names)} destinations/4 controls; no engine/model started')
        window.destroy();return
    pump();window.mainloop()


if __name__=='__main__':main()
