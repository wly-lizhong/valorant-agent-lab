"""Pure source-policy action mapping; no stuck recovery or scripted aiming."""
from __future__ import annotations
import math
import numpy as np

MOUSE_X = np.array([-1000,-500,-300,-200,-100,-60,-30,-20,-10,-4,-2,0,2,4,10,20,30,60,100,200,300,500,1000], dtype=float)
MOUSE_Y = np.array([-200,-100,-50,-20,-10,-4,-2,0,2,4,10,20,50,100,200], dtype=float)
TARGET_LOOK = np.array([-12,-4,-1,-.25,0,.25,1,4,12], dtype=float)
# Author dm_infer_actions.py explicitly uses radians delta /0.00096 at90FOV.
RADIANS_PER_MOUSE_UNIT = .00096


def axis_probabilities(positive, negative):
    """Map independent key probabilities onto neutral/positive/negative actions."""
    return np.array([(1-positive)*(1-negative)+positive*negative,
                     positive*(1-negative), negative*(1-positive)])


def mouse_probabilities(probabilities, source_values, *, target_hz=20, source_hz=16, sign=1):
    probabilities = np.asarray(probabilities, dtype=float)
    if (target_hz <= 0 or source_hz <= 0 or probabilities.shape != source_values.shape
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.isclose(probabilities.sum(), 1, atol=1e-4)):
        raise ValueError("Invalid source mouse probability distribution or clock")
    degrees = source_values * math.degrees(RADIANS_PER_MOUSE_UNIT) * source_hz / target_hz * sign
    indices = np.abs(degrees[:, None] - TARGET_LOOK).argmin(1)
    mapped = np.bincount(indices, probabilities, minlength=len(TARGET_LOOK))
    return mapped, {"clipped_probability": float(probabilities[np.abs(degrees)>12].sum()),
                    "expected_source_degrees_per_target_step": float(degrees @ probabilities),
                    "expected_discrete_degrees_per_target_step": float(TARGET_LOOK @ mapped)}


def map_source_outputs(outputs, *, target_hz=20):
    p = np.asarray(outputs, dtype=float).reshape(-1)
    if p.shape != (52,) or not np.isfinite(p).all() or np.any(p[:51] < 0) or np.any(p[:51] > 1):
        raise ValueError("Source contract requires11keys,2clicks,23yaw,15pitch,1value")
    # Actual actions_to_onehot/onehot_to_actions use W,A,S,D (the header comment is wrong).
    forward = axis_probabilities(p[0], p[2]); strafe = axis_probabilities(p[1], p[3])
    yaw, yaw_info = mouse_probabilities(p[13:36], MOUSE_X, target_hz=target_hz)
    pitch, pitch_info = mouse_probabilities(p[36:51], MOUSE_Y, target_hz=target_hz, sign=-1)
    # Decode as the original runner does before the unavoidable target-bin
    # quantization. Taking argmax AFTER summing probabilities into larger bins
    # changes the source decision and can manufacture extra neutral actions.
    def axis(positive, negative):
        return 1 if positive > .5 and negative <= .5 else 2 if negative > .5 and positive <= .5 else 0
    def look(probabilities, values, sign):
        angle=values[int(np.argmax(probabilities))]*math.degrees(RADIANS_PER_MOUSE_UNIT)*16/target_hz*sign
        return int(np.abs(TARGET_LOOK-angle).argmin())
    stance = 2 if p[5] > .5 else 1 if p[6] > .5 else 0
    action = np.array([axis(p[0],p[2]), axis(p[1],p[3]), stance,
                       look(p[13:36],MOUSE_X,1), look(p[36:51],MOUSE_Y,-1),
                       p[4] > .5, p[11] > .5, p[10] > .5], dtype=np.int64)
    return action, {"yaw": yaw_info, "pitch": pitch_info,
                    "ignored_outputs": ["secondary_click", "weapon1", "weapon2", "weapon3", "value"],
                    "assistance_count": 0, "source_hz": 16, "target_hz": target_hz,
                    "mapping_revision": "source-decision-engine-contract-v3",
                    "selection": "source_binary_threshold_mouse_argmax_then_target_quantization",
                    "mapped_axis_probabilities": [forward.tolist(),strafe.tolist()]}


class SourceClock:
    """Run source memory16times/second on20Hz observations; hold mapped controls."""
    def __init__(self, source_hz=16, target_hz=20):
        if not 0 < source_hz <= target_hz:
            raise ValueError("Unsupported source/target rates")
        self.source_hz, self.target_hz = source_hz, target_hz
        self.reset()

    def reset(self): self.phase = self.target_hz

    def tick(self):
        update = self.phase >= self.target_hz
        if update: self.phase -= self.target_hz
        self.phase += self.source_hz
        return update
