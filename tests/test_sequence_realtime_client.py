import copy

import pytest

from valorant_lab.sequence.realtime_client import (
    IncompleteExecutionHistory, NOOP, RealtimeClient, previous_executed_action,
    observed_execution_windows,
)


def sample(tick=3, action=None, action_id=1):
    action = list(NOOP) if action is None else action
    return dict(protocol="sequence-realtime-v1", train_eligible=False, epoch=1, episode="one",
                tick=tick, observation=tick // 3, sample_wall=10., draw_wall=10.1,
                capture_wall=10.2, encode_wall=10.3, width=2, height=2,
                _rgb_bytes=bytes(range(12)), terminated=False, truncated=False,
                history_from_tick=max(0, tick-3), history_to_tick=tick, history_complete=True,
                history=[dict(tick=i, epoch=1, episode="one", action_id=action_id,
                              action=list(action), disposition="executed", target_start=tick-3,
                              target_end=tick, first=i==tick-3, begin_wall=1., end_wall=2.)
                         for i in range(max(0, tick-3), tick)])


class FakeRpc:
    def __init__(self, frames): self.frames = iter(frames); self.requests = []
    def call(self, command, **kwargs):
        self.requests.append((command, kwargs))
        return dict(frame=next(self.frames))


def test_cancel_requests_unconsumed_tail_and_retains_old_generation_receipt():
    closed={'schema':'realtime-closure-v1','epoch':1,'episode':'one','final_tick':4}
    class CancelRpc(FakeRpc):
        def call(self,command,**kwargs):
            result=super().call(command,**kwargs)
            if command=='realtime_cancel':result['closure']=closed
            return result
    new=sample(6,action_id=0);new['epoch']=2;new['history_complete']=True
    for e in new['history']:e['epoch']=2
    rpc=CancelRpc([sample(0),sample(3),new]);client=RealtimeClient(rpc)
    client.reset(42);client.observe();client.cancel()
    assert rpc.requests[-1]==('realtime_cancel',{'after_tick':3})
    assert client.last_closure==closed and client.frame['epoch']==2
    assert client.action_id==0 and client._scheduled is None


def test_cancel_without_new_rgb_cannot_reuse_old_frame_silently():
    class CancelRpc(FakeRpc):
        def call(self,command,**kwargs):
            if command=='realtime_cancel':return dict(frame=None,closure={'reason':'controller_cancel'})
            return super().call(command,**kwargs)
    client=RealtimeClient(CancelRpc([sample(0)]));client.reset(42)
    with pytest.raises(IncompleteExecutionHistory,match='new generation'):
        client.cancel()


def test_full_window_and_not_last_command():
    action = [1, 0, 0, 6, 5, 0, 1, 0]
    f = sample(action=action)
    assert previous_executed_action(f) == action
    f["history"][0]["action"] = list(NOOP)
    with pytest.raises(IncompleteExecutionHistory): previous_executed_action(f)
    assert previous_executed_action(sample(action_id=0)) == list(NOOP)


def test_missing_tick_and_partial_reload_not_fabricated():
    f = sample(action=[0, 0, 0, 4, 4, 0, 0, 1])
    f["history"][0]["first"] = False
    with pytest.raises(IncompleteExecutionHistory): previous_executed_action(f)
    f["history"].pop(0)
    with pytest.raises(IncompleteExecutionHistory): previous_executed_action(f)


def test_actual_history_and_future_window_command():
    rpc = FakeRpc([sample(0), sample(3), sample(6)])
    client = RealtimeClient(rpc)
    client.reset(42)
    f = client.exchange(list(NOOP))
    assert f["rgb_array"].shape == (2, 2, 3)
    c = rpc.requests[1][1]["action"]
    assert (c["observation_tick"], c["start"], c["end"]) == (0, 3, 6)
    client.observe()
    assert client.skipped_observations == 0


@pytest.mark.parametrize("failure", ["epoch", "future", "hole", "overflow", "expert", "pixels", "duplicate"])
def test_invalid_stream_fails_closed(failure):
    f = sample(3)
    if failure == "epoch": f["epoch"] = 2
    elif failure == "future": f["history"][2]["end_wall"] = 11.
    elif failure == "hole": f["history"].pop(1)
    elif failure == "overflow": f["history_complete"] = False
    elif failure == "expert": f["train_eligible"] = True
    elif failure == "pixels": f["_rgb_bytes"] = b""
    else: f = sample(0)
    client = RealtimeClient(FakeRpc([sample(0), f])); client.reset(1)
    with pytest.raises(RuntimeError): client.observe()


def test_skipped_observation_keeps_real_history_and_counts_gap():
    f = sample(6)
    first = sample(3)["history"]
    f["history"] = first + f["history"]; f["history_from_tick"] = 0
    client = RealtimeClient(FakeRpc([sample(0), f])); client.reset(1); client.observe()
    assert client.skipped_observations == 1
    assert len(client.frame["history"]) == 6


def test_actual_observation_gap_is_not_last_window_duration():
    before = sample(0)
    later = sample(9, action=[1, 0, 0, 6, 4, 0, 0, 0], action_id=3)
    later['history'] = sample(3)['history'] + sample(6)['history'] + later['history']
    later['history_from_tick'] = 0
    assert observed_execution_windows(before, sample(3)) == 1
    assert observed_execution_windows(before, later) == 3
    assert previous_executed_action(later) == [1, 0, 0, 6, 4, 0, 0, 0]
    assert len(later['history']) == 9  # Earlier executed actions remain evidence.


def test_actor_acknowledgement_propagates_gap_and_never_submitted_proposal():
    class Actor:
        def __init__(self): self.calls = []
        def acknowledge(self,slot,action,*,observation_windows):
            self.calls.append((slot,action,observation_windows))
    first=sample(0);later=sample(9,action=[1,0,0,6,4,0,0,0],action_id=3)
    later['history']=sample(3)['history']+sample(6)['history']+later['history']
    later['history_from_tick']=0
    client=RealtimeClient(FakeRpc([first,later]));before=client.reset(42)
    frame=client.exchange([0,0,1,8,0,0,0,0]);actor=Actor()
    receipt=client.acknowledge_actor(actor,before,slot=2)
    assert actor.calls==[(2,[1,0,0,6,4,0,0,0],3)]
    assert receipt['observation_windows']==3 and receipt['to_tick']==9
    assert len(frame['history'])==9 and client.skipped_observations==2
    frame['history'].pop(0)
    with pytest.raises(IncompleteExecutionHistory):client.acknowledge_actor(actor,before)
    assert len(actor.calls)==1


def test_terminal_frame_is_not_another_actor_observation():
    client=RealtimeClient(FakeRpc([sample(0)]));before=client.reset(42)
    client.frame['terminated']=True
    with pytest.raises(IncompleteExecutionHistory):client.acknowledge_actor(None,before)


@pytest.mark.parametrize('fault', ['reset', 'hole', 'duplicate', 'overflow', 'old_event'])
def test_observation_gap_rejects_unusable_history(fault):
    before, later = sample(0), sample(3)
    if fault == 'reset': later['epoch'] += 1
    elif fault == 'hole': later['history'].pop(0)
    elif fault == 'duplicate': later = sample(0)
    elif fault == 'overflow': later['history_complete'] = False
    else: later['history'][0]['episode'] = 'old'
    with pytest.raises(IncompleteExecutionHistory):
        observed_execution_windows(before, later)


def test_explicit_generation_start_and_old_history_rejected():
    f = sample(0); f["epoch"] = 2
    client = RealtimeClient(FakeRpc([sample(0), f])); client.reset(1); client.start()
    old = sample(3)
    with pytest.raises(RuntimeError): client._accept(dict(frame=old))


def test_preparation_never_submits_or_keeps_warm_memory():
    class Actor:
        def __init__(self): self.states = {5: "untouched"}; self.seen = []; self.resets = []
        def reset(self, slot): self.states.pop(slot, None); self.resets.append(slot)
        def act(self, slots, frames):
            assert slots == [0] and 0 not in self.states
            self.states[0] = "warm-memory"
            self.seen.append(frames[0].copy())
    rpc = FakeRpc([sample(0), sample(0)])
    client = RealtimeClient(rpc); actor = Actor()
    with pytest.raises(RuntimeError): client.prepare_actor(actor)
    frame = client.reset(42); receipt = client.prepare_actor(actor, passes=3)
    assert actor.states == {5: "untouched"} and actor.resets == [0] * 4
    assert all((rgb == frame["rgb_array"]).all() for rgb in actor.seen)
    assert rpc.requests == [("realtime_reset", {"seed": 42})]
    assert receipt["submitted_actions"] == 0 and receipt["train_eligible"] is False
    assert receipt["state_reset"] and len(receipt["inference_ms"]) == 3
    client.start()
    with pytest.raises(RuntimeError): client.prepare_actor(actor)


def test_preparation_failure_also_clears_slot_and_is_bounded():
    class Actor:
        resets = 0
        def reset(self, slot): self.resets += 1
        def act(self, slots, frames): raise RuntimeError("first inference failed")
    client = RealtimeClient(FakeRpc([sample(0)])); client.reset(42); actor = Actor()
    for count in [0, 17, True]:
        with pytest.raises(ValueError): client.prepare_actor(actor, passes=count)
    with pytest.raises(RuntimeError, match="first inference failed"):
        client.prepare_actor(actor, passes=3)
    assert actor.resets == 2 and len(client.rpc.requests) == 1


@pytest.mark.parametrize('accepted', [True, False])
def test_queued_turn_is_only_own_accepted_future_window(accepted):
    class ReceiptRpc(FakeRpc):
        def call(self, command, **kwargs):
            r = super().call(command, **kwargs)
            if command == 'realtime_exchange':
                c = kwargs['action']
                r['receipt'] = dict(disposition='accepted' if accepted else 'late_whole_command',
                                    action_id=c['action_id'], epoch=c['epoch'], episode=c['episode'])
            return r
    bins = [-12., -4., -1., -.25, 0., .25, 1., 4., 12.]
    rpc = ReceiptRpc([sample(0), sample(3), sample(6)])
    client = RealtimeClient(rpc); client.reset(42)
    assert client.queued_look(bins, bins) == (0., 0.)
    client.exchange([0, 0, 0, 6, 3, 0, 0, 0])
    assert client.queued_look(bins, bins) == ((1., -.25) if accepted else (0., 0.))
    # The estimate never rewrites past actual NOOP history.
    assert previous_executed_action(client.frame) == list(NOOP)
    client.observe()
    assert client.queued_look(bins, bins) == (0., 0.)


def test_queued_turn_rejects_stale_generation_and_invalid_bins():
    client = RealtimeClient(FakeRpc([sample(0)])); client.reset(42)
    bins = [-12., -4., -1., -.25, 0., .25, 1., 4., 12.]
    client._scheduled = dict(epoch=0, episode='old', start=0, end=3,
                             values=[0, 0, 0, 8, 8, 0, 0, 0])
    assert client.queued_look(bins, bins) == (0., 0.)
    with pytest.raises(ValueError): client.queued_look(bins[:8], bins)
