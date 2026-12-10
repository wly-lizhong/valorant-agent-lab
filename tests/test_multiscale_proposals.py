import numpy as np
import pytest
from valorant_lab.sequence.visual_combat_probe import red_image_components,visible_proposals


def test_separated_regions_survive_dilation_merge_without_removing_legacy():
    rgb=np.zeros((32,32,3),np.uint8)
    rgb[6:11,10:13]=[200,10,10]
    rgb[13:19,10:13]=[200,10,10]
    old=visible_proposals(rgb)
    assert len(old)==1
    new=visible_proposals(rgb,mode='multiscale_components_v1')
    assert old[0] in new
    assert {d.box for d in new}=={(10,6,12,18),(10,6,12,10),(10,13,12,18)}
    assert len(new)==len({d.box for d in new})


def test_raw_diagonal_is_connected_and_default_stays_legacy():
    rgb=np.zeros((32,32,3),np.uint8)
    for i in range(8,12):rgb[i,i]=[200,10,10]
    assert red_image_components(rgb,connectivity='raw8')[0].red_pixels==4
    assert visible_proposals(rgb)==sorted(red_image_components(rgb),key=lambda d:d.red_pixels,reverse=True)[:64]


def test_modes_are_explicit_and_bounded():
    rgb=np.zeros((144,256,3),np.uint8)
    for y in range(5,115,7):
        for x in range(5,245,7):rgb[y:y+2,x:x+2]=[200,10,10]
    assert len(visible_proposals(rgb,mode='multiscale_components_v1'))==64
    with pytest.raises(ValueError):visible_proposals(rgb,mode='unknown')
    with pytest.raises(ValueError):red_image_components(rgb,connectivity='unknown')
