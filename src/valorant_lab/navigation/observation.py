"""The sole policy observation boundary. Engine diagnostics never cross it."""
from dataclasses import dataclass
import base64
import math
import numpy as np
from ..sequence.contract import ACTION_SIZES, NOOP

VERSION = 'nav-observation-v1'
HUD = 'lotus-northup-centred-52m-224-v2'
ROI = (12, 12, 224, 224)
EXECUTION_VERSION = 'nav-execution-facts-v1'


def pixels(encoded, width, height):
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != width * height * 3:
        raise ValueError('Pixel size mismatch')
    result = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    result.flags.writeable = False
    return result


@dataclass(frozen=True, slots=True)
class PublicObservation:
    rgb: np.ndarray
    minimap: np.ndarray
    episode_id: str
    frame_id: int
    capture_time: float
    previous_action: tuple | None
    dt: float
    hud: str = HUD
    execution_actions: tuple = ()
    execution_version: str | None = None

    def __post_init__(self):
        if (self.rgb.dtype != np.uint8 or self.rgb.shape != (150, 280, 3)
                or self.minimap.dtype != np.uint8 or self.minimap.shape != (224, 224, 3)
                or self.hud != HUD or not self.episode_id or self.frame_id < 0
                or not math.isfinite(self.capture_time) or not 0 < self.dt <= .5
                or (self.previous_action is not None and
                    (len(self.previous_action) != 8 or any(type(x) is not int or not 0 <= x < n
                       for x, n in zip(self.previous_action, ACTION_SIZES))))):
            raise ValueError('Invalid public navigation observation')
        if self.execution_version not in (None,EXECUTION_VERSION):
            raise ValueError('Unknown actual-execution extension')
        if self.execution_actions:
            if (self.execution_version!=EXECUTION_VERSION or len(self.execution_actions)%3
                    or len(self.execution_actions)!=round(self.dt*60)):
                raise ValueError('Actual ticks must cover the complete observation interval')
            for action in self.execution_actions:navigation_action(action)
        if self.previous_action is None and not self.execution_actions:
            raise ValueError('An unrepresentable action window needs factual per-tick actions')
        if self.execution_actions:
            tail=self.execution_actions[-3:]
            if self.previous_action is None and len(set(tail))==1:
                raise ValueError('Uniform execution is a canonical action, not partial')
            if self.previous_action is not None and any(a!=self.previous_action for a in tail):
                raise ValueError('Canonical previous action contradicts the actual ticks')


def public_from_response(response, previous_action=NOOP, dt=.05):
    """Extract an explicit whitelist; do not pass response/info/view to actor."""
    nav = response['nav']
    if (nav['version'] != VERSION or nav['hud'] != HUD or tuple(nav['roi']) != ROI
            or nav['width'] != 224 or nav['height'] != 224
            or response['width'] != 280 or response['height'] != 150):
        raise ValueError('Observation/HUD version mismatch')
    return PublicObservation(pixels(response['rgb'], 280, 150), pixels(nav['rgb'], 224, 224),
        str(nav['episode_id']), int(nav['frame_id']), float(nav['capture_time']),
        navigation_action(previous_action), float(dt), nav['hud'])


class ObservationOrder:
    def __init__(self): self.last = None

    def accept(self, obs):
        if self.last and obs.episode_id == self.last.episode_id:
            if obs.frame_id <= self.last.frame_id or obs.capture_time <= self.last.capture_time:
                raise ValueError('Stale/duplicate/out-of-order observation')
        self.last = obs


def navigation_action(action):
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in action):
        raise ValueError('Navigation actions must be integer categories')
    result = tuple(int(x) for x in action)
    if (len(result) != 8 or any(not 0 <= x < n for x, n in zip(result, ACTION_SIZES))
            or result[4:] != (4, 0, 0, 0)):
        raise ValueError('Navigation action cannot fire/reload/jump/change pitch')
    return result


def lockstep_execution(response,previous_response,requested):
    """Only collapse a factual complete window. Never fill missing ticks."""
    record=response.get('nav_execution',{})
    old=previous_response.get('nav_execution',{})
    begin,end=record.get('from_tick'),record.get('to_tick')
    events=record.get('ticks',[])
    if (record.get('schema')!='navigation-lockstep-execution-v1'
            or record.get('physics_hz')!=60 or record.get('episode_id')!=response['nav']['episode_id']
            or record.get('episode_id')!=previous_response['nav']['episode_id']
            or type(begin) is not int or type(end) is not int or end-begin!=3
            or begin!=old.get('to_tick') or [e['tick'] for e in events]!=list(range(begin,end))):
        raise ValueError('Missing/reordered/cross-reset navigation execution window')
    actual=[navigation_action(e['action']) for e in events]
    if any(a!=actual[0] for a in actual) or actual[0]!=navigation_action(requested):
        raise ValueError('Planned navigation action differs from actual tick execution')
    if any(e['end_wall']<e['begin_wall'] for e in events):raise ValueError('Invalid execution timing')
    return actual[0]
