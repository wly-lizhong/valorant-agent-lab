import pytest
from valorant_lab.navigation.controller import discrete_turn,wrap
from valorant_lab.sequence.contract import TURN_BINS


def test_delayed_quantized_feedback_is_bounded_without_changing_old_default():
    # Two-window observation-to-effect delay, deliberately opposite initial
    # headings. This tests feedback stability, not engine navigation success.
    for heading in [-85.,85.]:
        def trial(gain):
            yaw=heading;queued=[0.,0.];errors=[]
            for _ in range(100):
                queued.append(float(TURN_BINS[discrete_turn(wrap(-yaw),gain)]))
                yaw=wrap(yaw+queued.pop(0));errors.append(abs(yaw))
            return max(errors[-20:])
        assert trial(.4)<=2. and trial(1.)>8.
    assert discrete_turn(30)==discrete_turn(30,1.)==8
    assert discrete_turn(0,.4)==4
    with pytest.raises(ValueError):discrete_turn(1,float('nan'))
