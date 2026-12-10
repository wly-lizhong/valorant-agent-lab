import hashlib,io,zipfile
import numpy as np
import pytest
from PIL import Image
from valorant_lab.sequence.diagnostic_capture import FullObservationTrace


def test_lossless_pre_action_frame_and_actual_previous_are_preserved(tmp_path):
    frame=np.arange(32*48*3,dtype=np.uint8).reshape(32,48,3)
    expected=frame.copy();actual=[1,0,0,3,4,0,0,0];info=dict(frame_id=0,action_applied=actual,simulation_time=0.)
    view={'targets':[{'test':'diagnostic-only'}]}
    with FullObservationTrace(tmp_path,max_frames=2) as archive:
        meta=archive.record(0,frame,info,view,client_consumed_wall=12.)
        frame[:]=0;info['action_applied'][0]=0;view['targets'].clear()
        assert meta['actual_previous_action'][0]==1 and meta['info']['action_applied'][0]==1
        assert meta['view']['targets'] and meta['rgb_sha256']==hashlib.sha256(expected.tobytes()).hexdigest()
        assert meta['expert'] is False and meta['train_eligible'] is False
        with pytest.raises(ValueError):archive.record(0,frame,info,view,client_consumed_wall=13.)
        with pytest.raises(ValueError):archive.record(1,frame,info,view,client_consumed_wall=13.)
    with zipfile.ZipFile(tmp_path/'action-observations.zip') as z:
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(z.read('000000.png')))),expected)


def test_archive_budget_and_existing_evidence_are_protected(tmp_path):
    frame=np.zeros((16,16,3),np.uint8);info=dict(frame_id=0,action_applied=[0]*8)
    with FullObservationTrace(tmp_path,max_frames=1,byte_limit=1) as archive:
        with pytest.raises(ValueError,match='budget'):archive.record(0,frame,info,{},client_consumed_wall=1.)
    with pytest.raises(FileExistsError):
        with FullObservationTrace(tmp_path,max_frames=1):pass


def test_full_capture_cannot_be_expert_correction():
    from valorant_lab.sequence.coverage_evaluation import run_panel
    with pytest.raises(ValueError,match='separate from expert'):
        run_panel({'cases':[]},root='.',output='unused',corrections=True,record_observations=True)
