import numpy as np
import pytest
from valorant_lab.sequence.visual_combat_probe import red_image_components

pytest.importorskip('scipy')


@pytest.mark.parametrize('seed',range(4))
def test_compiled_components_preserve_reference_order_boxes_centers_and_counts(seed):
    rng=np.random.default_rng(seed)
    frame=rng.integers(0,256,(40,61,3),dtype=np.uint8)
    frame[4:18,20:26]=[240,0,0]
    frame[19:22,27:33]=[240,0,0]
    frame[-4:,5:20]=[240,0,0]
    assert red_image_components(frame,backend='scipy')==red_image_components(frame)


def test_touching_crop_edge_empty_and_separate_regions_are_preserved():
    for h,w in [(16,16),(144,256)]:
        frame=np.zeros((h,w,3),np.uint8)
        assert red_image_components(frame,backend='scipy')==[]
        frame[1:6,0:2]=[220,10,10]
        frame[h//2:,w//2:w//2+2]=[220,10,10]
        assert red_image_components(frame,backend='scipy')==red_image_components(frame)
