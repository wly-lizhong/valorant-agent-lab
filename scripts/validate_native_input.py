"""Bounded Windows input regression for the native recorder.

This briefly controls a synthetic game window. Never run alongside human recording.
All output is script_test and cannot enter the expert training set. A manual focus
change aborts input delivery; no keys are sent to a different foreground process.
"""
from pathlib import Path
import argparse,ctypes as C,json,os,re,subprocess,sys,time
from ctypes import wintypes as W
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
if os.name != 'nt':raise RuntimeError('This input probe requires Windows')
from valorant_lab.native_capture import local_config,import_capture
from valorant_lab.dataset import write_json
from valorant_lab.scenario import load_scenario,contract
parser=argparse.ArgumentParser();parser.add_argument('name');parser.add_argument('--no-guide',action='store_true');parser.add_argument('--pan',action='store_true');parser.add_argument('--internal',action='store_true');parser.add_argument('--skip-prepare',action='store_true');parser.add_argument('--wait-for-active',action='store_true');args=parser.parse_args()
if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',args.name):parser.error('Use a unique simple run name')
job=root/'runs/native-input-qa'/args.name;job.mkdir(parents=True)
print('Synthetic input test: keep the test game focused; do not record human demonstrations concurrently.',flush=True)
local=local_config();config=load_scenario(root/'configs/lotus_route.json');config['max_steps']=120
write_json(job/'scenario.json',config);write_json(job/'request.json',{'engine_seed':42,'split':'train','engine_contract':contract(config),'case_id':None})
env=os.environ.copy();env['DOTNET_ROOT']=str(Path(local['dotnet']).parent);env['PATH']=env['DOTNET_ROOT']+os.pathsep+env.get('PATH','')
cmd=[local['godot'],'--path',local['project'],'--rendering-method','gl_compatibility','--audio-driver','Dummy','--windowed','--resolution','960x540','--','--dev','--data-dir',str(job/'settings'),'--maps-dir',local['maps_dir'],'--agent-config',str(job/'scenario.json'),'--agent-human',str(job/'capture'),'--agent-seed','42','--agent-human-test','--agent-human-test-steps','120']
cmd+=['--agent-human-test-pan'] if args.pan else ['--agent-human-test-real-input']
if args.skip_prepare:cmd+=['--agent-human-test-no-prepare']
if args.internal:cmd+=['--agent-human-test-pointer']
if args.no_guide:cmd+=['--agent-human-test-no-guide']
u=C.WinDLL('user32',use_last_error=True)
u.GetForegroundWindow.restype=W.HWND
u.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
u.SetForegroundWindow.argtypes=[W.HWND]
u.SetFocus.argtypes=[W.HWND];u.SetFocus.restype=W.HWND
u.BringWindowToTop.argtypes=[W.HWND]
u.AttachThreadInput.argtypes=[W.DWORD,W.DWORD,W.BOOL]
u.AttachThreadInput.restype=W.BOOL
u.GetWindowTextW.argtypes=[W.HWND,W.LPWSTR,C.c_int]
u.GetWindowRect.argtypes=[W.HWND,C.POINTER(W.RECT)]
u.IsWindowVisible.argtypes=[W.HWND]
class MI(C.Structure):_fields_=[('dx',W.LONG),('dy',W.LONG),('mouseData',W.DWORD),('dwFlags',W.DWORD),('time',W.DWORD),('dwExtraInfo',C.c_size_t)]
class KI(C.Structure):_fields_=[('wVk',W.WORD),('wScan',W.WORD),('dwFlags',W.DWORD),('time',W.DWORD),('dwExtraInfo',C.c_size_t)]
class U(C.Union):_fields_=[('mi',MI),('ki',KI)]
class INPUT(C.Structure):_anonymous_=('data',);_fields_=[('type',W.DWORD),('data',U)]
u.SendInput.argtypes=[W.UINT,C.POINTER(INPUT),C.c_int]
def mouse(dx):
 e=INPUT(type=0,mi=MI(dx=dx,dy=0,dwFlags=1))
 if u.SendInput(1,C.byref(e),C.sizeof(e))!=1:raise C.WinError(C.get_last_error())
def key(up=False):
 e=INPUT(type=1,ki=KI(wVk=0,wScan=0x11,dwFlags=8 | (2 if up else 0)))
 if u.SendInput(1,C.byref(e),C.sizeof(e))!=1:raise C.WinError(C.get_last_error())
def pid_of(hwnd):
 pid=W.DWORD();u.GetWindowThreadProcessId(hwnd,C.byref(pid));return pid.value
old_focus=u.GetForegroundWindow();old_cursor=W.POINT();u.GetCursorPos(C.byref(old_cursor))
events=[];key_down=False;interrupted=False
with (job/'engine.log').open('wb') as log:
 proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
 try:
  deadline=time.monotonic()+60
  if not args.pan and not args.internal:
   while '[native-input-probe]' not in (job/'engine.log').read_text(encoding='utf-8',errors='replace'):
    if proc.poll() is not None or time.monotonic()>deadline:raise RuntimeError('input probe did not start')
    time.sleep(.025)
   engine_pid=int(re.search(r"\[native-input-probe\] (?:active|preparing) pid=(\d+)",(job/"engine.log").read_text(encoding="utf-8",errors="replace")).group(1))
   windows=[]
   @C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
   def enum(hwnd,_):
    rect=W.RECT();u.GetWindowRect(hwnd,C.byref(rect))
    if pid_of(hwnd)==engine_pid and u.IsWindowVisible(hwnd) and rect.right-rect.left>500:windows.append(hwnd)
    return True
   u.EnumWindows(enum,0)
   if not windows:raise RuntimeError('no game window')
   hwnd=windows[0]
   u.SetForegroundWindow(hwnd)
   if pid_of(u.GetForegroundWindow())!=engine_pid:
    foreground=u.GetForegroundWindow()
    other_thread=u.GetWindowThreadProcessId(foreground,None)
    this_thread=C.WinDLL('kernel32').GetCurrentThreadId()
    attached=u.AttachThreadInput(this_thread,other_thread,True)
    try:
     u.BringWindowToTop(hwnd);u.SetForegroundWindow(hwnd);u.SetFocus(hwnd)
    finally:
     if attached:u.AttachThreadInput(this_thread,other_thread,False)
   print('focus_probe',{'engine_pid':engine_pid,'foreground_pid':pid_of(u.GetForegroundWindow())},flush=True)
   if args.wait_for_active:
    while '[native-input-probe] active' not in (job/'engine.log').read_text(encoding='utf-8',errors='replace'):
     if proc.poll() is not None or time.monotonic()>deadline:raise RuntimeError('active phase missing before first pointer event')
     time.sleep(.025)
   start=time.perf_counter()
   for i in range(36):
    target=start+.35+i*.05
    while time.perf_counter()<target:time.sleep(.005)
    if proc.poll() is not None:break
    if pid_of(u.GetForegroundWindow())!=engine_pid:
     interrupted=True
     raise RuntimeError('foreground changed; no input sent to another app')
    dx=36 if (i//6)%2==0 else -36
    mouse(dx);events.append({'at':time.perf_counter(),'dx':dx})
    if i==14:key();key_down=True;events.append({'at':time.perf_counter(),'key':'W_down'})
    if i==27:key(True);key_down=False;events.append({'at':time.perf_counter(),'key':'W_up'})
   while '[native-input-probe] active' not in (job/'engine.log').read_text(encoding='utf-8',errors='replace'):
    if proc.poll() is not None or time.monotonic()>deadline:raise RuntimeError('active phase missing')
    time.sleep(.025)
   for i in range(22):
    if proc.poll() is not None:break
    if pid_of(u.GetForegroundWindow())!=engine_pid:
     interrupted=True
     raise RuntimeError('foreground changed in active phase')
    mouse(18 if i<11 else -18);events.append({'at':time.perf_counter(),'dx':18 if i<11 else -18,'phase':'active'})
    if i==3:key();key_down=True;events.append({'at':time.perf_counter(),'key':'W_down','phase':'active'})
    if i==17:key(True);key_down=False;events.append({'at':time.perf_counter(),'key':'W_up','phase':'active'})
    time.sleep(.05)
  proc.wait(timeout=max(1,deadline-time.monotonic()))
 finally:
  if key_down:key(True)
  if proc.poll() is None:
   subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
   proc.wait(timeout=5)
  if not interrupted:
   if old_focus:u.SetForegroundWindow(old_focus)
   u.SetCursorPos(old_cursor.x,old_cursor.y)
write_json(job/'input-events.json',events)
episode=import_capture(job,root/'runs/native-input-qa/episodes')
m=json.loads((episode/'episode.json').read_text())
assert proc.returncode==0 and m['source']=='script_test' and not m['accepted']
rows=[json.loads(line) for line in (job/'capture/steps.jsonl').read_text().splitlines()]
report={'job':job.relative_to(root).as_posix(),'exit':proc.returncode,'source':m['source'],'steps':m['steps'],'accepted':m['accepted'],'issues':m['quality_issues'],'performance':m['collection'].get('performance'),'events':len(events),'turn_steps':sum(r['action'][3]!=4 for r in rows),'move_steps':sum(r['action'][0]!=0 for r in rows),'first_state':rows[0]['before']}
write_json(job/'validation.json',report)
print(json.dumps(report))
for line in (job/'engine.log').read_text(encoding='utf-8',errors='replace').splitlines():
 if '[native-' in line:print(line)
