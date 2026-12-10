import numpy as np
import pytest
from PIL import Image
from valorant_lab.navigation.replay import save_replay


def test_replay_keeps_real_gaps_and_separates_training(tmp_path):
    a=np.zeros((150,280,3),np.uint8);b=np.zeros((224,224,3),np.uint8)
    rows=[(1.,a,b),(1.05,a+50,b+50),(1.20,a+100,b+100)]
    p=tmp_path/'view.webp';receipt=save_replay(p,rows,label='test')
    with Image.open(p) as im:assert im.n_frames==3
    assert receipt['capture_span_seconds']==pytest.approx(.2)
    assert receipt['presentation_seconds']==pytest.approx(.3)
    assert receipt['max_observation_gap_seconds']==pytest.approx(.15)
    assert not receipt['train_eligible']
    with pytest.raises(ValueError):save_replay(tmp_path/'bad.webp',rows[::-1],label='bad')
