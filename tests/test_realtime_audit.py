import pytest
from valorant_lab.sequence.realtime_audit import audit_execution, NOOP
from valorant_lab.sequence.realtime_audit import append_pause_history

ACTION = [1, 0, 0, 5, 4, 0, 0, 0]

def receipt(i=1, start=3, disposition="accepted", replaced=0):
    return dict(action_id=i, epoch=2, episode="test", target_start=start,
                target_end=start+3, disposition=disposition, replaced=replaced)

def events():
    return [dict(tick=t, epoch=2, episode="test", action_id=1 if t>=3 else 0,
                 action=ACTION.copy() if t>=3 else NOOP.copy(),
                 target_start=3 if t>=3 else t, target_end=6 if t>=3 else t+1,
                 disposition="executed" if t>=3 else "noop", first=t==3)
            for t in range(6)]

def expire(rows, at, *, partial=False):
    for t in range(at, 6):
        rows[t].update(action_id=0, action=NOOP.copy(), disposition="expired_slot" if t==at else "noop", first=False)
    rows[at].update(cancelled_action_id=1,
        cancellation="deadline_after_partial_execution" if partial else "deadline_before_execution")
    return rows

def run(receipts, rows):
    return audit_execution(receipts, rows, final_tick=6, terminal=True)

def test_full_execution_and_terminal_pending_are_separate():
    r=run({1:receipt(),2:receipt(2,6)},events())
    assert r["executed_whole"]==[1] and r["terminal_pending"]==[2]
    assert not r["missed_commands"] and r["eligible_commands"]==1

def test_accepted_expiry_and_next_late_both_count_as_real_misses():
    r=run({1:receipt(),2:receipt(2,6,"late_whole_command")},expire(events(),3))
    assert r["accepted_cancelled_before_execution"]==[1]
    assert r["late_commands"]==[2] and r["missed_commands"]==[1,2]
    assert r["miss_fraction_submitted"]==1 and not r["unexplained_unexecuted"]

def test_partial_expiry_not_double_counted_or_reported_as_whole():
    r=run({1:receipt()},expire(events(),4,partial=True))
    assert r["accepted_partial"]==[1] and r["accepted_cancelled_after_partial"]==[1]
    assert r["missed_commands"]==[1] and not r["executed_whole"]

def test_explicit_replacement_is_not_a_silent_miss():
    rows=events()
    for e in rows:
        if e["action_id"]:e["action_id"]=2
    r=run({1:receipt(),2:receipt(2,replaced=1)},rows)
    assert r["replaced_before_execution"]==[1] and r["executed_whole"]==[2]
    assert not r["missed_commands"]

@pytest.mark.parametrize("fault",["missing_tick","generation","unknown_action","cancel_id","cancel_range","cancel_reason","nonneutral","duplicate_first"])
def test_corrupt_facts_fail_closed(fault):
    rows=events()
    if fault.startswith("cancel"):
        rows=expire(rows,3)
        if fault=="cancel_id":rows[3].pop("cancelled_action_id")
        elif fault=="cancel_range":rows[3]["target_end"]=9
        else:rows[3]["cancellation"]="deadline_after_partial_execution"
    elif fault=="missing_tick":rows.pop(2)
    elif fault=="generation":rows[4]["epoch"]=3
    elif fault=="unknown_action":rows[3]["action_id"]=99
    elif fault=="nonneutral":rows[1]["action"]=ACTION.copy()
    else:rows[4]["first"]=True
    with pytest.raises(ValueError):run({1:receipt()},rows)

def test_unexplained_accepted_nonexecution_stays_a_failure():
    rows=events()
    for e in rows[3:]:e.update(action_id=0,action=NOOP.copy(),first=False,disposition="noop")
    r=run({1:receipt()},rows)
    assert r["unexplained_unexecuted"]==[1] and r["missed_commands"]==[1]


def test_terminal_rejection_needs_factual_final_tick_and_future_interval():
    stopped=receipt(2,6,"episode_not_running")
    stopped.update(received_tick=6,wall_tick=6)
    r=run({1:receipt(),2:stopped},events())
    assert r["terminal_not_running"]==[2] and r["eligible_commands"]==1
    assert not r["missed_commands"] and r["submitted"]==2


@pytest.mark.parametrize("bad",["not_terminal","past_window","not_at_final_tick","late"])
def test_terminal_boundary_never_excuses_other_misses(bad):
    stopped=receipt(2,6,"episode_not_running")
    stopped.update(received_tick=6,wall_tick=6)
    if bad=="past_window":stopped.update(target_start=3,target_end=6)
    elif bad=="not_at_final_tick":stopped["received_tick"]=5
    elif bad=="late":stopped["disposition"]="late_whole_command"
    r=audit_execution({1:receipt(),2:stopped},events(),final_tick=6,terminal=bad!="not_terminal")
    assert not r["terminal_not_running"] and r["missed_commands"]==[2]


def closure(tick,cid=2,start=6):
    return dict(schema='realtime-closure-v1',epoch=2,episode='test',final_tick=tick,
        running=False,reset_required=True,held_action=NOOP.copy(),reason='controller_pause',
        unfinished=[dict(action_id=cid,target_start=start,target_end=start+3,reason='controller_pause')])


def test_final_noop_not_claimed_executed_but_has_explicit_stop_reason():
    c=closure(6)
    r=audit_execution({1:receipt(),2:receipt(2,6)},events(),final_tick=6,terminal=False,closure=c)
    assert r['executed_whole']==[1] and r['controller_stopped_before_execution']==[2]
    assert r['stop_acknowledged'] and not r['unexplained_unexecuted']
    assert r['submitted']==2 and r['eligible_commands']==1


def test_pause_mid_command_keeps_the_one_executed_tick():
    c=closure(4,1,3)
    r=audit_execution({1:receipt()},events()[:4],final_tick=4,terminal=False,closure=c)
    assert r['accepted_partial']==[1] and not r['executed_whole']
    assert r['controller_stopped_after_partial']==[1] and not r['missed_commands']


def test_cancel_carries_old_generation_tail_before_new_generation():
    c=closure(4,1,3)
    c.update(reason='controller_cancel',running=True,reset_required=False,
        history_complete=True,history_from_tick=3,history_to_tick=4,history=events()[3:4])
    c['unfinished'][0]['reason']='controller_cancel'
    history,closed=append_pause_history(dict(epoch=2,episode='test',tick=3),events()[:3],{'closure':c})
    r=audit_execution({1:receipt()},history,final_tick=4,terminal=False,closure=closed)
    assert r['accepted_partial']==[1] and r['controller_stopped_after_partial']==[1]
    assert not r['executed_whole'] and not r['unexplained_unexecuted']
    with pytest.raises(ValueError):
        append_pause_history(dict(epoch=3,episode='test',tick=3),events()[:3],{'closure':c})


@pytest.mark.parametrize('bad',['epoch','held','expired','missing_tail'])
def test_stop_receipt_cannot_cover_malformed_or_missing_facts(bad):
    c=closure(4,1,3)
    c.update(history_complete=True,history_from_tick=3,history_to_tick=4,history=events()[3:4])
    if bad=='epoch':c['epoch']=3
    elif bad=='held':c['held_action']=ACTION
    elif bad=='missing_tail':c['history']=[]
    else:
        c['final_tick']=6
        with pytest.raises(ValueError):audit_execution({1:receipt()},events(),final_tick=6,terminal=False,closure=c)
        return
    with pytest.raises(ValueError):append_pause_history(dict(epoch=2,episode='test',tick=3),events()[:3],{'closure':c})

