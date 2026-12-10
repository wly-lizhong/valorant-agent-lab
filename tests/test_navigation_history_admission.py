import importlib.util
from pathlib import Path
import numpy as np
import pytest
from valorant_lab.navigation.observation import NOOP

spec=importlib.util.spec_from_file_location('history_admission',Path(__file__).parents[1]/'scripts/admit_navigation_history.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def sample():
    a=np.tile(NOOP,(60,1));a[46:50,0]=1
    expert=np.arange(60)>=46
    data=dict(actions=a,previous_actions=np.vstack([NOOP,a[:-1]]),expert=expert,valid=np.ones(60,bool),phase=np.where(expert,2,0))
    row=dict(controller='controlled-history-teacher',replay_verified=True,strict_success=True,false_arrival=False,
        recovery_interventions=0,longest_no_displacement_seconds=2.,stationary_oscillation_seconds=0.,
        history_context=dict(resume_step=46,neutral_windows=40,controlled_frames_expert=False))
    return row,data


def test_prefix_is_only_context_and_actual_suffix_is_required():
    row,d=sample();assert module.suffix_gate(row,d,40)==46
    d['expert'][45]=True
    with pytest.raises(ValueError,match='not qualified'):module.suffix_gate(row,d,40)
    row,d=sample();row['controller']='controlled-history-model-diagnostic'
    with pytest.raises(ValueError,match='not qualified'):module.suffix_gate(row,d,40)


def test_bad_quality_or_misaligned_history_cannot_enter_learning():
    row,d=sample();row['longest_no_displacement_seconds']=4
    with pytest.raises(ValueError,match='not qualified'):module.suffix_gate(row,d,40)
    row,d=sample();d['previous_actions'][48,0]=0
    with pytest.raises(ValueError,match='alignment'):module.suffix_gate(row,d,40)
