"""Post-run audit of factual realtime receipts and physical execution.

Acceptance is not execution. Explicit deadline cancellations remain misses,
even though they are safely explained. No result from this module enters a policy.
"""
from collections.abc import Mapping

NOOP = [0, 0, 0, 4, 4, 0, 0, 0]


def append_pause_history(frame, history, reply):
    """Close a run or cancelled generation, including ticks after the last RGB.

    These trailing ticks have no observation and must NOT enter BC/actor inputs.
    Older engines without the extension fail explicitly in this new entry point.
    """
    closure = reply.get('closure') or {}
    stopped=closure.get('reason')=='controller_pause'
    if (closure.get('schema') != 'realtime-closure-v1'
            or (closure.get('epoch'), closure.get('episode')) != (frame['epoch'], frame['episode'])
            or (stopped and (closure.get('running') is not False or closure.get('reset_required') is not True))
            or closure.get('held_action') != NOOP or closure.get('reason') not in ('controller_pause','controller_cancel')
            or closure.get('history_complete') is not True
            or closure.get('history_from_tick') != frame['tick']
            or closure.get('history_to_tick') != closure.get('final_tick')):
        raise ValueError('Missing/inconsistent engine stop acknowledgement')
    tail = closure.get('history', [])
    if [e['tick'] for e in tail] != list(range(frame['tick'], closure['final_tick'])):
        raise ValueError('Stop acknowledgement lost physical ticks')
    combined = [*history, *tail]
    if [e['tick'] for e in combined] != list(range(closure['final_tick'])):
        raise ValueError('Cannot fill missing history with a stop acknowledgement')
    return combined, closure


def audit_execution(receipts, history, *, final_tick, terminal, closure=None):
    if not isinstance(receipts, Mapping) or type(final_tick) is not int or final_tick < 0 or type(terminal) is not bool:
        raise ValueError("Explicit receipts, final tick and terminal state required")
    if [e["tick"] for e in history] != list(range(final_tick)):
        raise ValueError("Audit needs every actual physical tick exactly once")
    generations = {(r["epoch"], r["episode"]) for r in receipts.values()}
    if len(generations) != 1 or not next(iter(generations))[1]:
        raise ValueError("Exactly one episode generation required")
    generation = next(iter(generations))
    stopped = {}
    if closure is not None:
        stopped_run=closure.get('reason')=='controller_pause'
        if (closure.get('schema') != 'realtime-closure-v1'
                or (closure.get('epoch'), closure.get('episode')) != generation
                or closure.get('final_tick') != final_tick or closure.get('held_action') != NOOP
                or (stopped_run and (closure.get('running') is not False or closure.get('reset_required') is not True))
                or closure.get('reason') not in ('controller_pause','controller_cancel')):
            raise ValueError('Invalid stop generation/state')
        for item in closure['unfinished']:
            cid = item['action_id']
            if cid in stopped or cid not in receipts:
                raise ValueError('Unknown/duplicate stopped command')
            r = receipts[cid]
            if (r['disposition'] != 'accepted' or item['reason'] != closure['reason']
                    or (item['target_start'], item['target_end']) != (r['target_start'], r['target_end'])
                    or r['target_end'] <= final_tick):
                raise ValueError('Stop cannot excuse an expired/completed command')
            stopped[cid] = item
    actual = {}
    cancelled = {}
    replaced = {}
    accepted = set()
    late = set()
    rejected = set()
    terminal_rejected = set()
    for key, receipt in receipts.items():
        if type(key) is not int or key <= 0 or receipt["action_id"] != key:
            raise ValueError("Receipt identity mismatch")
        start, end = receipt["target_start"], receipt["target_end"]
        if type(start) is not int or start < 3 or start % 3 or end != start + 3:
            raise ValueError("Expected unchanged three-tick command windows")
        if receipt["disposition"] == "accepted":
            accepted.add(key)
            old = receipt.get("replaced", 0)
            if old:
                if old not in receipts or old >= key or old in replaced:
                    raise ValueError("Invalid explicit replacement receipt")
                if receipts[old]["disposition"] != "accepted" or receipts[old]["target_start"] != start:
                    raise ValueError("Replacement must refer to an accepted same-window command")
                replaced[old] = key
        elif receipt["disposition"] == "late_whole_command":
            late.add(key)
        elif (receipt["disposition"] == "episode_not_running" and terminal
              and start >= final_tick and receipt.get("received_tick") == final_tick
              and receipt.get("wall_tick") == final_tick):
            # The last observed image was nonterminal, but continuous physics
            # ended before this future-window command reached the handler.
            # Retain the explicit rejection; do not count an action that no
            # longer had a game interval to execute as a deadline failure.
            terminal_rejected.add(key)
        else:
            rejected.add(key)
    for event in history:
        if (event["epoch"], event["episode"]) != generation:
            raise ValueError("Physical history crossed episode generation")
        command = event["action_id"]
        if command:
            if command not in accepted or event["disposition"] != "executed":
                raise ValueError("Execution lacks an accepted source receipt")
            receipt = receipts[command]
            if (event["target_start"], event["target_end"]) != (receipt["target_start"], receipt["target_end"]):
                raise ValueError("Execution interval differs from source receipt")
            if not receipt["target_start"] <= event["tick"] < receipt["target_end"]:
                raise ValueError("Command executed outside its interval")
            actual.setdefault(command, []).append(event)
        elif event["action"] != NOOP:
            raise ValueError("Unowned input is not a factual neutral tick")
        cid = event.get("cancelled_action_id", 0)
        if event["disposition"] == "expired_slot":
            if cid not in accepted or cid in cancelled or command:
                raise ValueError("Expired command must name its accepted source once")
            receipt = receipts[cid]
            if (event["target_start"], event["target_end"]) != (receipt["target_start"], receipt["target_end"]):
                raise ValueError("Cancellation interval differs from accepted source")
            if not receipt["target_start"] <= event["tick"] < receipt["target_end"]:
                raise ValueError("Cancellation tick outside command window")
            expected = "deadline_after_partial_execution" if actual.get(cid) else "deadline_before_execution"
            if event.get("cancellation") != expected:
                raise ValueError("Cancellation reason conflicts with actual execution")
            cancelled[cid] = event
        elif cid:
            raise ValueError("Cancellation identity attached to a non-expired tick")
    whole = []
    partial = []
    pending = []
    unexplained = []
    for cid in sorted(accepted):
        events = actual.get(cid, [])
        r = receipts[cid]
        if cid in replaced:
            if events or cid in cancelled or cid in stopped:
                raise ValueError("Replaced-before-execution command has contradictory facts")
            continue
        if events:
            ticks = [e["tick"] for e in events]
            if ticks != list(range(r["target_start"], r["target_start"] + len(events))) or len(events) > 3:
                raise ValueError("Executed suffix/duplicate is not a canonical action")
            if [e["first"] for e in events] != [True] + [False] * (len(events) - 1):
                raise ValueError("Relative look must start exactly once")
            if any(e["action"] != events[0]["action"] for e in events):
                raise ValueError("Action values changed within an accepted window")
            if cid in cancelled and ticks[-1] >= cancelled[cid]["tick"]:
                raise ValueError("Execution occurred after explicit cancellation")
            (whole if len(events) == 3 else partial).append(cid)
            if len(events) == 3 and cid in cancelled:
                raise ValueError("Completed command cannot also be expired")
            if cid in stopped and (len(events) == 3 or ticks[-1] != final_tick - 1):
                raise ValueError('Stopped partial must end at the actual stop boundary')
        elif cid in cancelled:
            pass
        elif cid in stopped:
            if r['target_start'] < final_tick:
                raise ValueError('Stop cannot explain earlier unrecorded execution')
        elif terminal and r["target_start"] >= final_tick:
            pending.append(cid)
        else:
            unexplained.append(cid)
    if set(stopped) & set(cancelled):raise ValueError('Contradictory stop and deadline cancellation')
    misses = sorted(late | set(cancelled) | (set(partial) - set(stopped)) | set(unexplained) | rejected)
    eligible = len(receipts) - len(pending) - len(replaced) - len(terminal_rejected) - len(stopped)
    return dict(schema="realtime-command-audit-v3" if closure is not None else "realtime-command-audit-v2", submitted=len(receipts), accepted=len(accepted),
                executed_whole=whole, accepted_partial=partial,
                controller_stopped_before_execution=sorted(c for c in stopped if not actual.get(c)),
                controller_stopped_after_partial=sorted(c for c in stopped if actual.get(c)),
                stop_acknowledged=closure is not None,
                accepted_cancelled_before_execution=sorted(c for c in cancelled if not actual.get(c)),
                accepted_cancelled_after_partial=sorted(c for c in cancelled if actual.get(c)),
                late_commands=sorted(late), rejected_commands=sorted(rejected),
                terminal_not_running=sorted(terminal_rejected),
                replaced_before_execution=sorted(replaced), terminal_pending=pending,
                unexplained_unexecuted=unexplained, missed_commands=misses,
                miss_fraction_submitted=len(misses) / max(1, len(receipts)),
                eligible_commands=eligible, miss_fraction_eligible=len(misses) / max(1, eligible),
                complete_physical_history=True, terminal=terminal,
                train_eligible=False, policy_inputs_unchanged=True)

