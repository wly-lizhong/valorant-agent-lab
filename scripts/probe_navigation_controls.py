"""Real-engine cancellation/goal/pause/reset checks; never expert data.

Uses the same transitions as the Chinese desktop. Diagnostics check outcomes,
but only public observations and requested destinations reach the controller.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from valorant_lab.env import ValorantNavigationEnv
from valorant_lab.navigation.controller import VisualFollower
from valorant_lab.navigation.localization import MinimapLocalizer
from valorant_lab.navigation.observation import NOOP
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.realtime import NavigationRealtimeClient, public_from_realtime


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import cv2
    cv2.setNumThreads(1)
    os.environ['VALORANT_LAB_SEQUENCE_PIPELINE'] = '1'
    began = time.monotonic()
    events = []
    checks = {}
    error = None
    try:
        graph = CorridorGraph(a.root/'configs/navigation_graph_lotus_a_v2.json')
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json', root=a.root,
                                  timeout=10, realtime=True) as env:
            client = NavigationRealtimeClient(env.client)
            initial = client.reset_scenario(626901, graph.data['nodes']['a_root']['point'], 0)
            localizer = MinimapLocalizer(a.root/'nav-assets/lotus.png')
            localizer.locate(public_from_realtime(initial))
            actor = VisualFollower(localizer, graph)
            actor.set_goal('a_entry')
            frame = client.start()
            previous = None

            def step():
                nonlocal previous, frame
                if time.monotonic()-began > 90:
                    raise TimeoutError('Control probe wall bound')
                obs = public_from_realtime(frame, previous)
                action, decision = actor.decide(obs)
                previous = frame
                frame = client.exchange(action)
                events.append({'phase': actor.state, 'goal': actor.goal,
                    'epoch': frame['epoch'], 'episode': frame['episode'],
                    'tick': frame['tick'], 'action': action,
                    'receipt': client.last_receipt, 'history': frame['history']})
                if actor.state == 'failed':
                    raise RuntimeError(actor.reason)
                return decision

            for _ in range(24):
                step()
            assert any(h['action'][0] for e in events for h in e['history']), 'No actual movement before switch'
            episode, epoch = frame['episode'], frame['epoch']
            stale = client.command((1, 0, 0, 8, 4, 0, 0, 0))
            client.cancel()
            frame = client.observe()
            previous = None
            assert frame['episode'] == episode and frame['epoch'] > epoch
            # An old delayed response must not reacquire control after the switch.
            rejection = env.client.call('realtime_submit', action=stale, after_tick=frame['tick'])['receipt']
            assert rejection['disposition'] != 'accepted', rejection
            checks['old_epoch_rejected'] = rejection
            actor.set_goal('a_root')
            for _ in range(4):
                decision = step()
            assert actor.goal == 'a_root' and actor.episode == episode
            checks['goal_change_preserves_episode'] = True
            epoch = frame['epoch']
            client.cancel()
            frame = client.observe()
            previous = None
            actor.pause()
            paused_start = len(events)
            for _ in range(14):
                step()
            paused = events[paused_start:]
            assert all(h['action'] == list(NOOP) for e in paused for h in e['history'])
            assert frame['epoch'] > epoch and frame['episode'] == episode
            checks['pause_releases_actual_inputs'] = True
            client.cancel()
            frame = client.observe()
            previous = None
            actor.resume()
            for _ in range(500):
                step()
                if actor.state == 'arrived':
                    break
            assert actor.state == 'arrived', 'Resume did not finish return route'
            checks['resume_return_completed'] = True
            client.cancel()
            actor.cancel()
            frame = client.observe()
            previous = None
            for _ in range(4):
                step()
            assert actor.goal is None and actor.state == 'cancelled'
            checks['cancel_releases_goal_and_inputs'] = all(
                h['action'] == list(NOOP) for e in events[-4:] for h in e['history'])
            assert checks['cancel_releases_goal_and_inputs']
            reset = client.reset_scenario(626902, graph.data['nodes']['a_entry']['point'], 180)
            assert reset['episode'] != episode and reset['tick'] == 0 and not reset['history']
            checks['reset_new_episode_no_previous_actions'] = True
            client.pause()
    except BaseException as exc:
        error = repr(exc)
        (a.output/'first-error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    (a.output/'events.json').write_text(json.dumps(events), encoding='utf-8')
    result = {'status': 'failed' if error else 'complete', 'error': error,
              'checks': checks, 'wall_seconds': time.monotonic()-began,
              'train_eligible': False, 'learning_updates': 0,
              'scope': 'real engine desktop transitions; not Windows rendering or throughput'}
    (a.output/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
    return int(error is not None)


if __name__ == '__main__':
    raise SystemExit(main())
