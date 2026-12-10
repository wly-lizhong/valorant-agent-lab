import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from navigation_history_coverage import select_coverage,check_context


def test_coverage_has_32_training_and_eight_disjoint_frozen_contexts():
    tasks=[dict(id=f'{f}-{i}',split='train',family=f'branch-{f}') for f in range(4) for i in range(10)]
    class Data:
        episodes=[dict(id=t['id'],frames=8,sha256=t['id']) for t in tasks]
        def episode(self,i):
            goals=np.zeros((8,16));goals[:,2]=.06;actions=np.zeros((8,8),int);actions[:,0]=1
            return dict(goals=goals,actions=actions,valid=np.ones(8,bool),expert=np.ones(8,bool))
    groups=select_coverage(dict(split='train',tasks=tasks),Data())
    assert len(groups['learning'])==32 and len(groups['confirmation'])==8
    assert {s['task']['id'] for s in groups['confirmation']}=={f'{f}-{i}' for f in range(4) for i in (8,9)}


def test_cached_teacher_requires_exact_source_and_cut():
    source=dict(task={'id':'train-1'},source_sha256='abc',cut=12)
    row=dict(id='train-1',controller='controlled-history-teacher',replay_verified=True,
        history_context=dict(source_sha256='abc',prefix_frames=12,neutral_windows=40))
    check_context(row,source)
    row['history_context']['prefix_frames']=13
    with pytest.raises(ValueError,match='identity mismatch'):check_context(row,source)
