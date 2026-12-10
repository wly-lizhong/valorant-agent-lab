"""Versioned public goals and exclusive control; no engine-state dependency."""
from dataclasses import dataclass, replace
import math
import numpy as np
from .observation import VERSION, navigation_action

GOAL_VERSION = 'continuous-navigation-goal-v1'
FEATURE_VERSION = 'direct-goal-features-v1'
FEATURE_SIZE = 16


@dataclass(frozen=True, slots=True)
class GoalSpec:
    x: float
    z: float
    layer: str
    map_version: str
    revision: int
    radius: float = .8
    schema: str = GOAL_VERSION
    observation: str = VERSION
    purpose: str = 'navigate'
    facing: float | None = None

    def __post_init__(self):
        if (self.schema != GOAL_VERSION or self.observation != VERSION or
                not all(math.isfinite(v) for v in (self.x, self.z, self.radius)) or
                type(self.revision) is not int or self.revision < 1 or
                self.radius != .8 or not self.layer or not self.map_version):
            raise ValueError('Invalid/unsupported continuous GoalSpec')
        if self.purpose != 'navigate' or self.facing is not None:
            raise ValueError('Unsupported task/arrival-facing; not silently ignored')

    def validate_supported(self, *, map_version, layer, static_region):
        """Input admission using fixed public map knowledge, not live self pose.

        An unsupported point is refused; never silently snapped across a wall.
        This checks standability only, not whether a learned policy can get there.
        """
        if self.map_version!=map_version or self.layer!=layer:
            raise ValueError('Unsupported goal map/layer version')
        if not static_region.contains([self.x,self.z]):
            raise ValueError('Unsupported goal: outside verified standable area')
        return self


@dataclass(frozen=True, slots=True)
class OwnedAction:
    action: tuple
    episode: str
    goal_revision: int
    generation: int
    owner: str
    frame: int


class NavigationTask:
    """Authority token invalidation precedes release/transfer in the runner.

    This does not pretend to be a physical actuator. Runners must execute and
    retain the release receipt before starting a new owner or goal.
    """
    def __init__(self, episode, goal):
        self.episode = episode; self.goal = goal; self.generation = 0
        self.owner = 'navigation'; self.state = 'running'; self.reason = ''

    def replace_goal(self, goal):
        if (goal.revision <= self.goal.revision or goal.map_version != self.goal.map_version
                or goal.layer != self.goal.layer):
            raise ValueError('Stale/incompatible goal replacement')
        self.goal = goal; self.generation += 1; self.state = 'running'; self.owner = 'navigation'

    def suspend(self, owner='manual-test'):
        if owner not in ('manual-test', 'pause'):
            raise ValueError('Unimplemented control owner')
        self.generation += 1; self.owner = owner; self.state = 'suspended'

    def resume(self):
        if self.state != 'suspended':
            raise ValueError('Only a suspended task can resume')
        self.generation += 1; self.owner = 'navigation'; self.state = 'running'

    def cancel(self):
        self.generation += 1; self.owner = 'none'; self.state = 'cancelled'

    def issue(self, action, obs):
        if obs.episode_id != self.episode or self.state not in ('running', 'suspended'):
            raise ValueError('Inactive/cross-reset task')
        return OwnedAction(navigation_action(action), self.episode, self.goal.revision,
                           self.generation, self.owner, obs.frame_id)

    def accepts(self, command, obs):
        return (self.state in ('running','suspended') and command.episode == self.episode == obs.episode_id
                and command.goal_revision == self.goal.revision and command.generation == self.generation
                and command.owner == self.owner and command.frame == obs.frame_id)


def direct_goal_features(pose, goal, dt):
    """Final public goal + pixel localization. No waypoint/path/teacher action."""
    if not pose.valid or pose.layer != goal.layer:
        raise ValueError('Invalid/unsupported pixel localization')
    delta = np.array([goal.x-pose.x, goal.z-pose.z]); yaw = math.radians(pose.yaw)
    forward = np.array([math.sin(yaw), -math.cos(yaw)]); right = np.array([math.cos(yaw), math.sin(yaw)])
    distance = float(np.linalg.norm(delta))
    angle = math.atan2(delta[0], -delta[1])-yaw
    return np.array([delta@forward/25, delta@right/25, distance/25, math.sin(angle), math.cos(angle),
        pose.x/50, pose.z/50, goal.x/50, goal.z/50, math.sin(yaw), math.cos(yaw),
        pose.confidence, pose.yaw_confidence, goal.radius, dt, 1.], np.float32)
