"""Chinese standalone short trial; uses recorder environment, never imports Torch."""
import argparse
from pathlib import Path
import sys
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from valorant_lab.env import ROOT
from valorant_lab.native_capture import record_native


def main():
    parser=argparse.ArgumentParser(description="连续任务短试录：走路→遇敌停稳射击→停火继续到青色立柱。")
    parser.add_argument("--split",choices=["train","validation"],default="train")
    parser.add_argument("--seed",type=int,default=701)
    parser.add_argument("--session",default=None)
    parser.add_argument("--script-test",action="store_true",help="工程测试，不会成为真人示范")
    parser.add_argument("--test-steps",type=int,default=40)
    args=parser.parse_args()
    print("按 Enter 开始；看到敌人再停稳瞄准，击杀立即停火，继续走到青色立柱；成功后 Enter 保存。")
    print("不用等满30秒，不额外补枪。先完成短样本审核，再安排10–15分钟试录。")
    print(record_native(scenario=ROOT/"configs/lotus_continuous.json",seed=args.seed,split=args.split,
                       recording_session_id=args.session or "session-"+uuid.uuid4().hex,
                       script_test=args.script_test,test_steps=args.test_steps if args.script_test else None))


if __name__=="__main__": main()
