"""Cloud-only bounded BC; no PPO or automatic promotion."""
import argparse
from pathlib import Path
from valorant_lab.navigation.training import train

p=argparse.ArgumentParser()
for name in ('root','manifest','parent','config','dev-panel','output'):
    p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--source-identity',required=True)
p.add_argument('--device',default='cuda')
p.add_argument('--feature-cache',type=Path)
p.add_argument('--feature-cache-source',type=Path)
p.add_argument('--resume-checkpoint',type=Path)
p.add_argument('--resume-sha')
p.add_argument('--resume-manifest',type=Path)
p.add_argument('--feature-cache-manifest',type=Path)
p.add_argument('--yaw-balance-manifest',type=Path)
if __name__=='__main__':raise SystemExit(train(p.parse_args()))
