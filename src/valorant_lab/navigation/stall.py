"""Bounded detection from public pose, RGB motion and actual inputs only."""
from collections import deque
import numpy as np


class VisibleStall:
    version = 'visible-stall-v2'

    def __init__(self):self.clear()

    def clear(self):
        self.time = 0.; self.anchor = None; self.anchor_time = 0.; self.best = None; self.progress_time = 0.
        self.samples = deque(); self.last_yaw = None

    def update(self, p, yaw, remaining, heading_error, moved, looked, rgb_motion, dt):
        self.time += dt
        p = np.asarray(p)
        if self.anchor is None or np.linalg.norm(p-self.anchor) >= .12:
            self.anchor = p.copy(); self.anchor_time = self.time
        if self.best is None or remaining < self.best-.12:
            self.best = remaining; self.progress_time = self.time
        turn = 0. if self.last_yaw is None else (yaw-self.last_yaw+180)%360-180
        self.last_yaw = yaw
        self.samples.append((self.time,turn,moved,looked,rgb_motion,abs(heading_error)))
        while self.samples and self.samples[0][0] < self.time-1.5:self.samples.popleft()
        still = self.time-self.anchor_time; route_stall = self.time-self.progress_time
        if len(self.samples) < 3 or still < 1.5:return None
        turns = [s[1] for s in self.samples if abs(s[1]) >= .3]
        reversals = sum(a*b < 0 for a,b in zip(turns,turns[1:]))
        amplitude = sum(abs(x) for x in turns)
        if reversals >= 4 and amplitude >= 48 and abs(sum(turns)) < amplitude*.35:return 'turn_oscillation'
        moving = np.mean([s[2] for s in self.samples]); looking = np.mean([s[3] for s in self.samples])
        if moving > .7 and looking < .25 and np.median([s[4] for s in self.samples]) < 2.:return 'wall_contact'
        if still >= 2.5 and moving < .25 and looking < .25:return 'no_input'
        improving_turn = self.samples[0][5]-self.samples[-1][5] > 8 and reversals < 2
        if still >= 3. and not improving_turn:return 'no_translation'
        if route_stall >= 4. and still >= 1.5:return 'no_route_progress'
        return None

