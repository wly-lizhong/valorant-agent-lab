from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.evaluation import stack_frame, evaluate


def test_default_zero_history_is_unchanged():
    history=deque(maxlen=4);frame=np.full((2,3,3),7,np.uint8)
    x=stack_frame(history,frame)
    assert x.shape==(12,2,3) and not x[:9].any()
    assert (x[9:]==7).all()


def test_repeat_first_uses_only_seen_frame_and_expires_after_three_steps():
    history=deque(maxlen=4);frame=np.full((2,3,3),7,np.uint8)
    original=frame.copy()
    x=stack_frame(history,frame,initial_padding='repeat-first')
    assert (x==7).all() and np.array_equal(frame,original)
    for i in (8,9,10): x=stack_frame(history,np.full_like(frame,i),initial_padding='repeat-first')
    assert [int(x[i*3,0,0]) for i in range(4)]==[7,8,9,10]
    x=stack_frame(history,np.full_like(frame,11),initial_padding='repeat-first')
    assert [int(x[i*3,0,0]) for i in range(4)]==[8,9,10,11]
    history.clear()
    assert (stack_frame(history,frame,initial_padding='repeat-first')==7).all()


def test_unknown_padding_fails_before_engine_launch():
    with pytest.raises(ValueError,match='history padding'):
        evaluate(SimpleNamespace(history_padding='future-frames'))
