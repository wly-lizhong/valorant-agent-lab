"""Privileged scoring only; never an actor input. V1 results remain historical."""
from collections import deque
import numpy as np

SCORING_VERSION = 'navigation-score-v2'
SELECTION_VERSION = 'success-false-arrival-translation-stall-v2'


class NavigationScore:
    def __init__(self, goal, radius=.8, layer_tolerance=.4):
        self.goal = np.asarray(goal); self.radius = radius; self.layer_tolerance = layer_tolerance
        self.rows = []; self.stationary = 0.; self.no_progress = 0.; self.longest = 0.; self.first_move = None
        self.distance = 0.; self.previous = None; self.turn_reversals = 0; self.turn_sign = 0; self.pulses = 0
        self.anchor = None; self.anchor_time = None; self.legacy_stall = self.legacy_longest = 0.
        self.route = None; self.best_route = None; self.route_time = None; self.longest_route = 0.
        self.turn_window = deque(); self.oscillating_seconds = self.max_oscillation = 0.; self.oscillation_run = 0.
        self.turn_degrees = 0.; self.state_seconds = {}; self.state_changes = 0

    def set_route(self, points):
        """Freeze initial planned centreline; a genuine detour may regress.
        Never rebase during recovery or use this privileged metric for control.
        """
        if self.route is not None:return
        route = np.asarray(points, dtype=float)
        if route.ndim != 2 or route.shape[1] != 2 or len(route) < 2 or not np.isfinite(route).all():
            raise ValueError('A finite XZ route with at least two points is required')
        self.route = route.copy()

    def _route_progress(self, p):
        if self.route is None:return None
        best = None; offset = 0.
        for a, b in zip(self.route, self.route[1:]):
            delta = b-a; length = float(np.linalg.norm(delta))
            if length < 1e-8:continue
            fraction = float(np.clip((p-a)@delta/(length*length), 0, 1))
            candidate = (float(np.linalg.norm(p-a-fraction*delta)), offset+fraction*length)
            if best is None or candidate[0] < best[0]:best = candidate
            offset += length
        return best[1] if best else 0.

    def add(self, info, action, controller_state, dt=.05, execution_actions=()):
        actual = execution_actions or (action,)
        if any(a is None for a in actual):raise ValueError('Scoring requires actual actions')
        if not 0 < dt <= .5:raise ValueError('Scoring requires a bounded real observation interval')
        moving = any(a[0] or a[1] for a in actual)
        p = np.asarray(info['position']); yaw = info['yaw']; speed = info['speed']; t = info['simulation_time']
        in_zone = np.linalg.norm((p-self.goal)[[0,2]]) <= self.radius and abs(p[1]-self.goal[1]) <= self.layer_tolerance
        if self.previous:
            old, old_yaw, old_action = self.previous
            moved = float(np.linalg.norm(p-old)); self.distance += moved
            signed = (yaw-old_yaw+180)%360-180; rotated = abs(signed); self.turn_degrees += rotated
            self.legacy_stall = self.legacy_stall+dt if moved < .015 and rotated < .3 else 0.
            self.legacy_longest = max(self.legacy_longest, self.legacy_stall)
            if moved > .015 and self.first_move is None:self.first_move = t
            if old_action and not moving:self.pulses += 1
            self.turn_window.append((t, signed))
        if self.anchor is None or np.linalg.norm(p[[0,2]]-self.anchor) >= .08:
            self.anchor = p[[0,2]].copy(); self.anchor_time = t
        self.no_progress = max(0., t-self.anchor_time)
        # Rotation never resets translation time; state durations remain separate.
        self.longest = max(self.longest, self.no_progress)
        route_progress = self._route_progress(p[[0,2]])
        if route_progress is not None:
            if self.best_route is None or route_progress >= self.best_route+.08:
                self.best_route = route_progress; self.route_time = t
            self.longest_route = max(self.longest_route, t-self.route_time)
        for executed in actual:
            sign = int(np.sign(executed[3]-4))
            if sign and self.turn_sign and sign != self.turn_sign:self.turn_reversals += 1
            if sign:self.turn_sign = sign
        while self.turn_window and self.turn_window[0][0] < t-1.5:self.turn_window.popleft()
        turns = [a for _,a in self.turn_window if abs(a) >= .3]
        reversals = sum(a*b < 0 for a,b in zip(turns, turns[1:]))
        amplitude = sum(abs(a) for a in turns)
        oscillating = bool(self.no_progress >= 1. and reversals >= 4 and amplitude >= 48
                           and abs(sum(turns)) < amplitude*.35)
        self.oscillation_run = self.oscillation_run+dt if oscillating else 0.
        self.oscillating_seconds += dt if oscillating else 0.
        self.max_oscillation = max(self.max_oscillation, self.oscillation_run)
        self.state_seconds[controller_state] = self.state_seconds.get(controller_state, 0.)+dt
        if self.rows and self.rows[-1]['state'] != controller_state:self.state_changes += 1
        self.stationary = self.stationary+dt if in_zone and speed <= .1 and all(tuple(a[:2]) == (0,0) for a in actual) and dt <= .050001 else 0.
        self.previous = (p,yaw,moving)
        self.rows.append(dict(time=t,position=p.tolist(),yaw=yaw,speed=speed,state=controller_state,
            action=action,execution_actions=execution_actions,in_correct_region=bool(in_zone),stationary_seconds=self.stationary,
            no_displacement_seconds=self.no_progress,route_progress_metres=route_progress,
            route_stall_seconds=(t-self.route_time if self.route_time is not None else None),turn_oscillation=oscillating))

    def result(self, claimed, reason):
        valid = bool(claimed and self.stationary >= .5-1e-6)
        return dict(scoring_version=SCORING_VERSION,selection_version=SELECTION_VERSION,
            strict_success=valid,false_arrival=bool(claimed and not valid),reason=reason,
            first_move_seconds=self.first_move,longest_no_progress_seconds=self.longest,
            longest_no_displacement_seconds=self.longest,
            longest_no_route_progress_seconds=self.longest_route if self.route is not None else None,
            route_progress_reference='initial_public_centreline' if self.route is not None else 'not_available',
            legacy_v1_longest_no_progress_seconds=self.legacy_longest,
            stationary_oscillation_seconds=self.oscillating_seconds,longest_stationary_oscillation_seconds=self.max_oscillation,
            elapsed_sim_seconds=self.rows[-1]['time'] if self.rows else 0.,path_metres=self.distance,
            parking_error_metres=float(np.linalg.norm((np.array(self.rows[-1]['position'])-self.goal)[[0,2]])) if self.rows else None,
            turn_reversals=self.turn_reversals,total_absolute_turn_degrees=self.turn_degrees,
            movement_releases=self.pulses,state_changes=self.state_changes,state_seconds=self.state_seconds)

