"""Stage explicitly selected small summaries for return; never collect full runs."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from valorant_lab.resources import collect_small_artifacts

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--file',required=True,action='append')
    a=p.parse_args()
    print(json.dumps(collect_small_artifacts(a.source,a.output,a.file),indent=2))
