"""Read-only audit of approved labels and public-state coverage.

Development traces are queried, never added to the supervised data. Nearest
neighbours are descriptive diagnostics, not a controller or ground-truth label.
"""
import argparse
import json
import time
from pathlib import Path


def stationary(actions):
    return (actions[..., 0] == 0) & (actions[..., 1] == 0) & (actions[..., 3] == 4)


def main():
    p = argparse.ArgumentParser()
    for name in ('manifest', 'evaluation', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--seconds', type=int, default=180)
    a = p.parse_args()
    if a.output.exists() or not 0 < a.seconds <= 300:
        raise ValueError('Fresh bounded audit required')
    import numpy as np
    from valorant_lab.navigation.data import NavigationDataset, file_sha
    start = time.monotonic()
    data = NavigationDataset(a.manifest)
    observations, labels, previous, ids, frames, families = [], [], [], [], [], []
    label_groups = {}
    for i, e in enumerate(data.episodes):
        if time.monotonic() - start > a.seconds:
            raise TimeoutError('Coverage audit budget')
        d = data.episode(i)
        mask = d['valid'] & d['expert']
        indices = np.flatnonzero(mask)
        # Only pixel pose, public goal, and actual labelled input are used.
        features = np.concatenate((d['public_pose'][mask, :3], d['goal_coordinates'][mask, :2]), -1)
        observations.append(features); labels.append(d['actions'][mask])
        previous.append(d['previous_actions'][mask])
        ids.extend([e['id']] * len(indices)); frames.extend(indices.tolist())
        families.extend([e['family']] * len(indices))
        distance = d['goals'][mask, 2] * 25
        stop = stationary(d['actions'][mask])
        group = ('correction' if e['id'].startswith('correction-') else
                 'contrast' if e['id'].startswith('contrast-') else 'original')
        entry = label_groups.setdefault(group, dict(frames=0, stationary=0, stationary_beyond_055=0,
            stationary_beyond_1=0, nonzero_yaw=0, first_stationary_far=[]))
        entry['frames'] += len(indices); entry['stationary'] += int(stop.sum())
        entry['stationary_beyond_055'] += int((stop & (distance > .55)).sum())
        entry['stationary_beyond_1'] += int((stop & (distance > 1)).sum())
        entry['nonzero_yaw'] += int((d['actions'][mask, 3] != 4).sum())
        bad = np.flatnonzero(stop & (distance > .55))
        if len(bad):
            j = bad[0]
            entry['first_stationary_far'].append(dict(id=e['id'], frame=int(indices[j]),
                distance=float(distance[j]), action=d['actions'][indices[j]].tolist()))
    x = np.concatenate(observations); y = np.concatenate(labels); prev = np.concatenate(previous)
    source_ids = np.asarray(ids); frame_ids = np.asarray(frames)
    pose_cells = np.round(x[:, :2] / .5).astype(int)
    goal_cells = np.round(x[:, 3:5] / .5).astype(int)
    cells = {}
    for q, g in zip(pose_cells, goal_cells):
        cells.setdefault(tuple(q), set()).add(tuple(g))
    coverage = dict(expert_frames=len(x), episodes=len(data.episodes),
        position_cells_05m=len(cells), cells_with_one_goal=sum(len(g) == 1 for g in cells.values()),
        cells_with_three_or_more_goals=sum(len(g) >= 3 for g in cells.values()))
    evaluation = json.loads((a.evaluation / 'result.json').read_text())
    if evaluation['status'] != 'complete' or any(e['split'] != 'dev' for e in evaluation['episodes']):
        raise ValueError('Only an already consumed development panel is permitted')
    reports = []
    for episode in evaluation['episodes']:
        trace = json.loads((a.evaluation / episode['id'] / 'actor.json').read_text())
        chosen = {'first_active': next((i for i,r in enumerate(trace) if r['phase']==2 and r['pose']['valid']), None)}
        streak = 0
        for i, row in enumerate(trace):
            distance = np.hypot(row['goal']['x']-row['pose']['x'], row['goal']['z']-row['pose']['z'])
            eligible = row['phase']==2 and row['pose']['valid'] and distance>.55 and bool(stationary(np.asarray(row['action'])))
            streak = streak + 1 if eligible else 0
            if streak == 20:
                chosen['first_one_second_stationary_far'] = i-19
                break
        queries = {}
        for name, index in chosen.items():
            if index is None: continue
            row = trace[index]
            q = np.array([row['pose']['x'], row['pose']['z'], row['pose']['yaw'], row['goal']['x'], row['goal']['z']])
            pos = np.linalg.norm(x[:, :2]-q[:2], axis=1)
            target = np.linalg.norm(x[:, 3:5]-q[3:5], axis=1)
            yaw = np.abs((x[:, 2]-q[2]+180)%360-180)
            # Physical bins are explicit, not a learned similarity or a promise
            # that hidden history/path dependence matches within a bin.
            near = (pos <= .5) & (target <= .5) & (yaw <= 30)
            nearest = np.argsort((pos/.5)**2+(target/.5)**2+(yaw/30)**2)[:5]
            queries[name] = dict(frame=index, public_state=q.tolist(), actual_action=row['action'],
                actual_previous=row['actual_previous_action'], distance=float(np.linalg.norm(q[:2]-q[3:])),
                within_half_metre_30deg=int(near.sum()), nearby_stationary=int(stationary(y[near]).sum()),
                nearest=[dict(id=str(source_ids[k]), frame=int(frame_ids[k]), position_error=float(pos[k]),
                    goal_error=float(target[k]), yaw_error=float(yaw[k]), expert_action=y[k].tolist(),
                    actual_previous=prev[k].tolist()) for k in nearest])
        reports.append(dict(id=episode['id'],success=episode['strict_success'],queries=queries))
    result = dict(schema='navigation-public-coverage-audit-v1', status='complete', learning_updates=0,
        train_manifest_sha256=file_sha(a.manifest), development_result_sha256=file_sha(a.evaluation/'result.json'),
        labels=label_groups, coverage=coverage, development_queries=reports,
        elapsed_seconds=time.monotonic()-start,
        limitation='Nearest public states do not certify equivalent memory or teacher route; no new labels generated')
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(status='complete', coverage=coverage, labels={k:{n:v for n,v in val.items() if n!='first_stationary_far'} for k,val in label_groups.items()},elapsed_seconds=result['elapsed_seconds'])))


if __name__ == '__main__':
    main()
