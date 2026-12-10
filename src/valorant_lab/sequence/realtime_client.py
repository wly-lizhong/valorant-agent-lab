"""Opt-in transport for continuous physics, with factual execution feedback.

This is a diagnostic runtime, not an expert-data adapter. Missing observations,
partial commands and history overflow remain explicit; no frames/actions are
invented to make the stream appear 20 Hz. One owner uses a connection at a time.
"""
from __future__ import annotations

import numpy as np
import time

PROTOCOL = "sequence-realtime-v1"
NOOP = (0, 0, 0, 4, 4, 0, 0, 0)
SIZES = (3, 3, 3, 9, 9, 2, 2, 2)


class IncompleteExecutionHistory(RuntimeError):
    pass


def checked_action(values):
    values = list(values)
    if len(values) != 8 or any(type(v) is not int or not 0 <= v < n for v, n in zip(values, SIZES)):
        raise ValueError("Expected eight categorical action values, including nine-bin look")
    return values


def previous_executed_action(frame: dict) -> list[int]:
    """Collapse ONLY a complete canonical three-tick window, never its last tick."""
    tick = frame["tick"]
    if tick == 0:
        return list(NOOP)
    history = [h for h in frame["history"] if tick - 3 <= h["tick"] < tick]
    if tick % 3 or [h["tick"] for h in history] != list(range(tick - 3, tick)):
        raise IncompleteExecutionHistory("Previous three physical ticks are unavailable")
    actions = [checked_action(h["action"]) for h in history]
    if all(a == list(NOOP) for a in actions):
        return list(NOOP)
    if (any(a != actions[0] for a in actions[1:])
            or len({h["action_id"] for h in history}) != 1 or history[0]["action_id"] <= 0
            or any(h["disposition"] != "executed" for h in history)
            or any(h["target_start"] != tick - 3 or h["target_end"] != tick for h in history)
            or [h["first"] for h in history] != [True, False, False]):
        raise IncompleteExecutionHistory("Mixed or partially executed window cannot be represented by the old action head")
    return actions[0]


def observed_execution_windows(previous: dict, frame: dict) -> int:
    """Actual elapsed policy windows, including skipped RGB observations.

    Pass this count to the combat actor's acknowledgement so a two-image aim
    filter never transports an old point using only the final window's action.
    This does not synthesize missing images or additional recurrent updates.
    """
    generation = (previous.get('epoch'), previous.get('episode'))
    if not generation[1] or generation != (frame.get('epoch'), frame.get('episode')):
        raise IncompleteExecutionHistory('Observation gap crossed a reset generation')
    start, end = previous['tick'], frame['tick']
    if (type(start) is not int or type(end) is not int or start < 0
            or start % 3 or end % 3 or end <= start):
        raise IncompleteExecutionHistory('Expected increasing physical observation boundaries')
    events = frame['history']
    if (not frame['history_complete'] or frame['history_from_tick'] != start
            or frame['history_to_tick'] != end
            or [event['tick'] for event in events] != list(range(start, end))
            or any((event['epoch'], event['episode']) != generation for event in events)):
        raise IncompleteExecutionHistory('Observation gap needs complete connected execution history')
    return (end - start) // 3


class RealtimeClient:
    def __init__(self, rpc):
        self.rpc = rpc
        rpc.allow_binary_rgb = True
        self.frame = None
        self.action_id = 0
        self.last_receipt = None
        self.last_closure = None
        self.skipped_observations = 0
        self._before_start = False
        self._scheduled = None
        self._reset_seed = None

    def _accept(self, response, *, new_generation=False):
        frame = response.get("frame")
        self.last_receipt = response.get("receipt")
        if frame is None:
            return None
        if frame.get("protocol") != PROTOCOL or frame.get("train_eligible") is not False:
            raise RuntimeError("Wrong protocol or supervision boundary")
        tick, obs = frame["tick"], frame["observation"]
        if type(tick) is not int or tick < 0 or tick % 3 or type(obs) is not int or obs < 0:
            raise RuntimeError("Invalid physical observation boundary")
        if not frame.get("episode") or type(frame.get("epoch")) is not int:
            raise RuntimeError("Missing episode generation")
        stamp = [frame[k] for k in ("sample_wall", "draw_wall", "capture_wall", "encode_wall")]
        if not all(np.isfinite(stamp)) or stamp != sorted(stamp):
            raise RuntimeError("Inconsistent capture timestamps")
        previous = self.frame
        expected = 0 if new_generation or previous is None else previous["tick"]
        if previous is not None and not new_generation:
            if (frame["epoch"], frame["episode"]) != (previous["epoch"], previous["episode"]):
                raise RuntimeError("Unrequested episode generation change")
            if obs < previous["observation"] or tick < expected:
                raise RuntimeError("Observation reordered")
            if obs == previous["observation"] and not (frame["terminated"] or frame["truncated"]):
                raise RuntimeError("Duplicate nonterminal observation")
            self.skipped_observations += max(0, (tick - expected) // 3 - 1)
        start = frame["history_from_tick"]
        events = frame["history"]
        if (frame["history_to_tick"] != tick
                or [h["tick"] for h in events] != list(range(start, tick))):
            raise IncompleteExecutionHistory("Execution events are missing, repeated or reordered")
        if not new_generation and not frame["history_complete"]:
            raise IncompleteExecutionHistory("Server execution history overflow or invalid cursor")
        if not new_generation and start != expected:
            raise IncompleteExecutionHistory("History is not connected to the previous observation")
        for event in events:
            if (event["epoch"], event["episode"]) != (frame["epoch"], frame["episode"]):
                raise RuntimeError("Execution history crossed a reset generation")
            checked_action(event["action"])
            if event["begin_wall"] > event["end_wall"] or event["end_wall"] > frame["sample_wall"]:
                raise RuntimeError("Execution history includes future or invalid timing")
        pixels = frame.get("_rgb_bytes")
        width, height = frame["width"], frame["height"]
        if type(width) is not int or type(height) is not int or width < 1 or height < 1:
            raise RuntimeError("Invalid RGB dimensions")
        if not isinstance(pixels, bytes) or len(pixels) != width * height * 3:
            raise RuntimeError("Missing actual RGB pixels")
        frame["rgb_array"] = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
        # Actual history is retained independently of model input. Privileged
        # diagnostics remain outside rgb_array and previous_executed_action.
        self.frame = frame
        return frame

    def reset(self, seed):
        self.last_closure = None
        self._before_start = False
        self._reset_seed = None
        self._scheduled = None
        self.frame = None
        self.action_id = self.skipped_observations = 0
        frame = self._accept(self.rpc.call("realtime_reset", seed=int(seed)), new_generation=True)
        self._before_start = frame is not None and frame["tick"] == 0
        if self._before_start:
            self._reset_seed = int(seed)
        return frame

    def prepare_transport(self, *, passes=4, max_seconds=2.0):
        """Opt-in first-use transport exercise, outside the evaluated episode.

        Send only NOOPs through real continuous physics and factual history,
        then reset the original seed before any actor is prepared or run.
        This never relaxes a deadline or discards early evaluation observations.
        The elapsed-time bound is checked between calls; each RPC also retains
        its configured socket timeout. A failure is not automatically retried.
        """
        if not self._before_start or self.frame is None or self._reset_seed is None:
            raise RuntimeError('Transport preparation requires a fresh reset before start')
        if type(passes) is not int or not 1 <= passes <= 8:
            raise ValueError('Transport preparation requires 1 to 8 bounded exchanges')
        if isinstance(max_seconds, bool) or not np.isfinite(max_seconds) or not .1 <= max_seconds <= 5:
            raise ValueError('Explicit bounded transport preparation time required')
        original = self.frame
        fields = ('seed', 'simulation_time', 'position', 'yaw', 'pitch', 'hp', 'shield',
                  'ammo', 'reserve', 'shots', 'hits', 'kills', 'waypoint', 'enemy_states')
        initial = original.get('info', {})
        if any(k not in initial for k in fields) or initial['simulation_time'] != 0 or original['tick'] != 0:
            raise RuntimeError('Complete initial state required for preparation reset audit')
        seed = self._reset_seed
        if initial['seed'] != seed:
            raise RuntimeError('Reset seed identity changed')
        started = time.perf_counter()
        receipts = []
        error = None
        prepared_generation = None
        try:
            warm = self.start()
            prepared_generation = (warm['epoch'], warm['episode'])
            for _ in range(passes):
                if time.perf_counter() - started >= max_seconds:
                    raise TimeoutError('Transport preparation elapsed limit')
                frame = self.exchange(NOOP)
                receipts.append(dict(self.last_receipt or {}))
                if any(event['action'] != list(NOOP) for event in frame['history']):
                    raise RuntimeError('Unexpected input during NOOP transport preparation')
                if frame['terminated'] or frame['truncated']:
                    raise RuntimeError('Preparation scene terminated; evaluated episode not started')
            if time.perf_counter() - started >= max_seconds:
                raise TimeoutError('Transport preparation elapsed limit')
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                restored = self.reset(seed)
            except BaseException as reset_error:
                self.frame = None
                self._before_start = False
                if error is None:
                    raise
                if hasattr(error, 'add_note'):
                    error.add_note('Preparation cleanup reset also failed: ' + repr(reset_error))
            if error is not None:
                self._before_start = False
        restored_info = restored.get('info', {})
        if (any(restored_info.get(k) != initial[k] for k in fields)
                or restored['tick'] != 0 or restored['history']
                or (restored['epoch'], restored['episode']) in (
                    prepared_generation, (original['epoch'], original['episode']))):
            self._before_start = False
            raise RuntimeError('Transport preparation did not restore the original initial state')
        return dict(kind='same-seed-noop-transport-preparation-v1', passes=passes,
                    wall_seconds=time.perf_counter()-started, submitted_actions=len(receipts),
                    receipts=receipts, original_episode=original['episode'],
                    restored_episode=restored['episode'], restored_epoch=restored['epoch'],
                    restored_tick=0, initial_state_matches=True,
                    reset_rgb_matches=bool(np.array_equal(original['rgb_array'], restored['rgb_array'])),
                    actor_observations=0, train_eligible=False)

    def prepare_actor(self, actor, *, slot=0, passes=8):
        """Warm only on the reset RGB, before continuous physics starts.

        Predictions are discarded, never submitted or acknowledged as execution.
        Every pass and the final cleanup reset this slot's recurrent/control state.
        This is explicit preparation, not repeated observations in an episode.
        """
        if not self._before_start or self.frame is None or self.frame["tick"] != 0:
            raise RuntimeError("Actor preparation requires a fresh reset before start")
        if type(passes) is not int or not 1 <= passes <= 16:
            raise ValueError("Preparation requires 1 to 16 bounded passes")
        started = time.perf_counter()
        durations = []
        try:
            for _ in range(passes):
                actor.reset(slot)
                began = time.perf_counter()
                actor.act([slot], [self.frame["rgb_array"]])
                durations.append((time.perf_counter() - began) * 1000)
        finally:
            actor.reset(slot)
        return dict(kind="reset-rgb-inference-only-v1", passes=passes,
                    wall_seconds=time.perf_counter() - started,
                    inference_ms=durations, episode=self.frame["episode"],
                    epoch=self.frame["epoch"], tick=0, submitted_actions=0,
                    state_reset=True, train_eligible=False)

    def start(self):
        self._before_start = False
        self._scheduled = None
        self.action_id = self.skipped_observations = 0
        return self._accept(self.rpc.call("realtime_start"), new_generation=True)

    def command(self, action):
        self._before_start = False
        if self.frame is None:
            raise RuntimeError("No issued observation")
        self.action_id += 1
        f = self.frame
        return dict(schema=PROTOCOL, epoch=f["epoch"], episode=f["episode"],
                    action_id=self.action_id, observation=f["observation"], observation_tick=f["tick"],
                    start=f["tick"] + 3, end=f["tick"] + 6, values=checked_action(action))

    def exchange(self, action):
        c = self.command(action)
        frame = self._accept(self.rpc.call("realtime_exchange", action=c, after_tick=self.frame["tick"]))
        receipt = self.last_receipt
        self._scheduled = (c if receipt and receipt.get("disposition") == "accepted"
                           and receipt.get("action_id") == c["action_id"]
                           and receipt.get("epoch") == c["epoch"]
                           and receipt.get("episode") == c["episode"] else None)
        return frame

    def queued_look(self, yaw_bins, pitch_bins):
        """Estimated next-window turn from OUR accepted command, not a fact.

        Used only by opt-in image feedback. This must never replace executed
        history or enter the learned policy's previous-action input. A future
        deadline cancellation can invalidate this prediction and stays audited.
        """
        for bins in (yaw_bins, pitch_bins):
            if len(bins) != 9 or not all(np.isfinite(bins)) or bins[4] != 0:
                raise ValueError("The fixed nine-bin turn contract is required")
        c, f = self._scheduled, self.frame
        if (c is None or f is None or f["terminated"] or f["truncated"]
                or (c["epoch"], c["episode"]) != (f["epoch"], f["episode"])
                or c["start"] != f["tick"] or c["end"] != f["tick"] + 3):
            return (0., 0.)
        return (float(yaw_bins[c["values"][3]]), float(pitch_bins[c["values"][4]]))

    def observe(self):
        self._before_start = False
        if self.frame is None:
            raise RuntimeError("No issued observation")
        return self._accept(self.rpc.call("realtime_observe", after=self.frame["observation"], after_tick=self.frame["tick"]))

    def acknowledge_actor(self, actor, previous_frame, *, slot=0):
        """Feed factual last action AND full observation gap to a combat actor.

        Call once after exchange/observe and before the next inference. Invalid
        history raises before actor mutation; the owner must pause/close on error.
        Neither queued commands nor backend diagnostic state reach the actor.
        """
        frame = self.frame
        if frame is None or frame['terminated'] or frame['truncated']:
            raise IncompleteExecutionHistory('No continuing frame to acknowledge')
        windows = observed_execution_windows(previous_frame, frame)
        action = previous_executed_action(frame)
        actor.acknowledge(slot, action, observation_windows=windows)
        return dict(actual_previous_action=action, observation_windows=windows,
                    from_tick=previous_frame['tick'], to_tick=frame['tick'])

    def cancel(self):
        self._before_start = False
        self._scheduled = None
        self.action_id = 0
        reply=self.rpc.call("realtime_cancel",after_tick=self.frame['tick'] if self.frame else 0)
        self.last_closure=reply.get('closure')
        if reply.get('frame') is None:
            raise IncompleteExecutionHistory('Cancellation did not return a new generation observation')
        return self._accept(reply, new_generation=True)

    def pause(self):
        self._before_start = False
        self._scheduled = None
        return self.rpc.call("realtime_pause", after_tick=self.frame['tick'] if self.frame else 0)
