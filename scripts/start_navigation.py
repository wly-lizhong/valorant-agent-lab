"""Chinese navigation entry; reuses tools/maps and isolated fingerprinted build.

--plan-only performs no install, copy, build, model load or engine launch.
First actual launch may compile the isolated navigation engine, subject to the
existing 2 GiB local cache and peak-space checks. Never overwrites old recorder.
"""
import argparse,json,os,subprocess,sys
from pathlib import Path
from prepare_source_plan_windows import build_plan,prepare
from prepare_navigation_python import prepare_python


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--graph',default='configs/navigation_graph_lotus_a_shortcuts_v5.json')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();root=args.root.resolve();plan=build_plan(root)
    if args.plan_only:
        print(json.dumps({k:plan.get(k) for k in ('mode','expected_peak_bytes','source_project_bytes','fingerprint')},ensure_ascii=False,indent=2));return
    if os.name!='nt':raise RuntimeError('此入口用于 Windows；Linux 请使用文档中的云端评估命令。')
    if plan['mode']!='reuse':raise RuntimeError('没有找到既有录制环境。请先运行 start_windows.cmd 完成基础安装；不会自动下载大批资源。')
    env=prepare_python(root,plan['python'])
    print('正在核验并准备独立导航引擎，首次需要一点时间。',flush=True)
    python=prepare(root)
    if args.prepare_only:return
    subprocess.run([str(python),'-m','valorant_lab.navigation.desktop','--root',str(root),
                    '--graph',args.graph],cwd=root,env=env,check=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('地图导航未启动：'+str(exc),file=sys.stderr);raise SystemExit(1)
