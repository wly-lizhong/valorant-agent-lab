"""Pre-episode transport exercise cannot become a partial evaluated episode."""
import copy
import pytest
from test_sequence_realtime_client import sample
from valorant_lab.sequence.realtime_client import NOOP, RealtimeClient


class Rpc:
    def __init__(self, *, fail=False, changed=False, fail_reset=False, stale_reset=False):
        self.calls=[];self.epoch=0;self.tick=0;self.seed=None
        self.fail=fail;self.changed=changed;self.fail_reset=fail_reset
        self.stale_reset=stale_reset

    def call(self, command, **kwargs):
        self.calls.append((command,kwargs))
        if command=='realtime_reset':
            if self.epoch and self.fail_reset:raise RuntimeError('cleanup failed')
            self.epoch+=int(not(self.stale_reset and self.epoch));self.tick=0;self.seed=kwargs['seed']
        elif command=='realtime_start':self.epoch+=1
        elif command=='realtime_exchange':
            if self.fail:raise RuntimeError('first exchange failed')
            self.tick+=3
            assert kwargs['action']['values']==list(NOOP)
        f=sample(self.tick);f['epoch']=self.epoch;f['episode']='episode'+str(self.epoch)
        for h in f['history']:h.update(epoch=self.epoch,episode=f['episode'])
        f['info']=dict(seed=self.seed,simulation_time=self.tick/60,position=[1.,0.,2.],yaw=3.,pitch=0.,
                       hp=100,shield=50,ammo=25,reserve=50,shots=0,hits=0,kills=0,waypoint=0,enemy_states=[])
        if self.changed and self.epoch>=3:f['info']['ammo']=24
        receipt=None
        if command=='realtime_exchange':
            c=kwargs['action'];receipt=dict(disposition='accepted',action_id=c['action_id'],epoch=c['epoch'],episode=c['episode'])
        return dict(frame=f,receipt=receipt)


def test_all_warm_actions_are_noop_then_same_seed_full_reset():
    rpc=Rpc();c=RealtimeClient(rpc);c.reset(4200);before=copy.deepcopy(c.frame)
    receipt=c.prepare_transport(passes=4)
    assert receipt['submitted_actions']==4 and receipt['actor_observations']==0
    assert receipt['initial_state_matches'] and receipt['reset_rgb_matches'] and not receipt['train_eligible']
    assert c.frame['info']==before['info'] and c.frame['episode']!=before['episode']
    assert c.frame['history']==[] and c.action_id==0 and c.skipped_observations==0 and c._scheduled is None
    assert rpc.calls[-1]==('realtime_reset',{'seed':4200})
    assert len([x for x in rpc.calls if x[0]=='realtime_exchange'])==4
    # Actual episode starts from fresh observation0; no warm events enter it.
    c.start();assert c.frame['tick']==0 and c.frame['history']==[]


def test_default_reset_performs_no_hidden_transport_exchanges():
    rpc=Rpc();c=RealtimeClient(rpc);c.reset(42)
    assert rpc.calls==[('realtime_reset',{'seed':42})]
    for count in [0,9,True]:
        with pytest.raises(ValueError):c.prepare_transport(passes=count)
    for value in [0.,6.,float('nan'),True]:
        with pytest.raises(ValueError):c.prepare_transport(max_seconds=value)
    assert len(rpc.calls)==1
    c.start()
    with pytest.raises(RuntimeError):c.prepare_transport()


def test_exchange_failure_resets_without_hiding_first_error():
    rpc=Rpc(fail=True);c=RealtimeClient(rpc);c.reset(42)
    with pytest.raises(RuntimeError,match='first exchange failed'):c.prepare_transport()
    assert rpc.calls[-1]==('realtime_reset',{'seed':42})
    assert c.frame['tick']==0 and not c._before_start


def test_cleanup_failure_preserves_first_error_and_invalidates_frame():
    rpc=Rpc(fail=True,fail_reset=True);c=RealtimeClient(rpc);c.reset(42)
    with pytest.raises(RuntimeError,match='first exchange failed'):c.prepare_transport()
    assert c.frame is None and not c._before_start


def test_changed_initial_state_fails_closed():
    c=RealtimeClient(Rpc(changed=True));c.reset(42)
    with pytest.raises(RuntimeError,match='original initial state'):c.prepare_transport()
    assert not c._before_start


def test_old_generation_history_is_still_rejected():
    c=RealtimeClient(Rpc());c.reset(42);old=copy.deepcopy(c.frame);c.prepare_transport()
    with pytest.raises(RuntimeError,match='generation'):c._accept(dict(frame=old))


def test_reset_cannot_reuse_the_preparation_generation():
    c=RealtimeClient(Rpc(stale_reset=True));c.reset(42)
    with pytest.raises(RuntimeError,match='original initial state'):c.prepare_transport()
    assert not c._before_start
