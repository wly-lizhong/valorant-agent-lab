"""Zero-update engine diagnosis: exact train prefix, then each model acts alone."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    for name in ('root', 'manifest', 'panel', 'contexts', 'models', 'output', 'localization-region'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--localization-region-sha', required=True)
    parser.add_argument('--seconds', type=int, default=240)
    args = parser.parse_args()
    if not 0 < args.seconds <= 600:
        raise ValueError('A bounded diagnostic is required')
    import cv2
    import numpy as np
    import torch
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check, gpu_display
    from valorant_lab.navigation.data import NavigationDataset, file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.failure_prefix import TrainFailurePrefix
    from valorant_lab.navigation.localization_region import load_region
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.scoring import NavigationScore
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    rows = []
    try:
        dataset = NavigationDataset(args.manifest, cache_mib=0)
        panel = json.loads(args.panel.read_text())
        tasks = panel['tasks']
        specs = json.loads(args.models.read_text())
        if (panel['schema'] != 'continuous-navigation-panel-v1' or len(tasks) != 2
                or set(specs) != {'parent', 'candidate'} or any(t['split'] != 'train' for t in tasks)):
            raise ValueError('Exactly two train tasks and two frozen models required')
        graph = CorridorGraph(args.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        region = load_region(args.localization_region, args.localization_region_sha, graph=graph)
        source_result = json.loads((args.contexts/'result.json').read_text())
        if source_result['status'] != 'complete' or source_result['model_sha256'] != specs['parent']['sha256']:
            raise ValueError('Failure prefix source model mismatch')
        sources = []
        for task in tasks:
            found = [e for e in dataset.episodes if e['id'] == 'correction-r56collection-'+task['id']+'-post-backward-return']
            if len(found) != 1:
                raise ValueError('Exact admitted correction source missing')
            entry = found[0]
            if (entry['source_model_sha256'] != specs['parent']['sha256']
                    or entry['localization_region_sha256'] != args.localization_region_sha):
                raise ValueError('Wrong source model or pixel localization identity')
            path = args.manifest.parent/entry['file']
            original = args.contexts/task['id']/'trajectory.npz'
            if file_sha(path) != entry['sha256'] or file_sha(original) != entry['source_context_sha256']:
                raise ValueError('Actual prefix identity mismatch')
            with np.load(path, allow_pickle=False) as raw:
                data = {key: raw[key] for key in raw.files}
            truth = json.loads((args.contexts/task['id']/'diagnostics.json').read_text())
            context = TrainFailurePrefix(entry, data, truth)
            with np.load(original, allow_pickle=False) as raw:
                for key in ('actions', 'previous_actions', 'rgb', 'minimap'):
                    if not np.array_equal(raw[key][:context.cut], data[key][:context.cut]):
                        raise ValueError('Recorded correction prefix differs from actual source: '+key)
            if any(e['step'] >= context.cut or e['kind'] == 'goal' for e in task.get('events', [])):
                raise ValueError('Only already executed non-goal controls may be replayed')
            sources.append((task, entry, data, truth))
        frozen = dict(schema='train-failure-model-continuation-probe-v1',
                      manifest_sha256=file_sha(args.manifest), panel_sha256=file_sha(args.panel),
                      models=specs, region_sha256=args.localization_region_sha,
                      sources=[dict(id=e['id'], sha256=e['sha256'], cut=e['automatic_prefix_frames']) for _,e,_,_ in sources],
                      max_games=4, max_seconds=args.seconds, learning_updates=0,
                      neutral_windows=0, runtime_policy_unchanged=True,
                      model_independent_whole_episode=False, data_admission=False)
        (args.output/'frozen.json').write_text(json.dumps(frozen, indent=2))
        models = {name: load_direct_policy(Path(v['path']), v['sha256'], 'cuda') for name,v in specs.items()}
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display)
            os.environ['VALORANT_LAB_GPU_REQUIRED'] = '1'
            with ValorantNavigationEnv(args.root/'configs/navigation_lotus_v1.json', root=args.root) as env:
                for number, (task,entry,data,truth) in enumerate(sources):
                    for name in (('parent','candidate') if number % 2 == 0 else ('candidate','parent')):
                        context = TrainFailurePrefix(entry,data,truth)
                        dest = args.output/(task['id']+'-'+name)
                        # Their actual effects are already in the frozen prefix.
                        case = {**task, 'events':[], 'max_sim_seconds':25}
                        result = run_episode(env,args.root,graph,case,dest,began+args.seconds,
                                             model=models[name], device='cuda', collect=True,
                                             history_context=context, localization_region=region,
                                             record_train_context=True)
                        actors = json.loads((dest/'actor.json').read_text())
                        diagnostics = json.loads((dest/'diagnostics.json').read_text())
                        if len(actors) <= context.cut or not result['replay_verified']:
                            raise ValueError('No verified model-owned continuation')
                        if (actors[context.cut]['history_controlled']
                                or actors[context.cut]['actual_previous_action'] != data['previous_actions'][context.cut].tolist()):
                            raise ValueError('Handoff changed actual action history')
                        with np.load(dest/'trajectory.npz',allow_pickle=False) as raw:
                            if raw['expert'].any():
                                raise ValueError('Diagnostic actions became expert labels')
                        suffix = NavigationScore([task['goal'][0],0,task['goal'][1]],actors[context.cut]['goal']['radius'])
                        for d in diagnostics[context.cut:]:
                            suffix.add(dict(position=d['position'],yaw=d['yaw'],speed=d['speed'],simulation_time=d['time']),
                                       d['action'],d['state'])
                        suffix_result = suffix.result(result['reason']=='arrived',result['reason'])
                        row = dict(model=name, source_id=task['id'], result=result, suffix=suffix_result,
                                   first_model_actions=[x['action'] for x in actors[context.cut:context.cut+10]],
                                   suffix_seconds=diagnostics[-1]['time']-diagnostics[context.cut-1]['time'],
                                   suffix_success_gate=bool(suffix_result['strict_success'] and not suffix_result['false_arrival']
                                       and suffix_result['longest_no_displacement_seconds']<=3 and result['recovery_interventions']==0))
                        rows.append(row)
                        (args.output/'progress.json').write_text(json.dumps(dict(completed=len(rows),max_games=4)))
        result = dict(status='complete', frozen=frozen, rows=rows, learning_updates=0,
                      engine_games=len(rows), independent_full_episode_score=None,
                      elapsed_seconds=time.monotonic()-began)
        (args.output/'result.json').write_text(json.dumps(result,indent=2))
        return 0
    except BaseException as exc:
        (args.output/'first-error.txt').write_text(traceback.format_exc())
        (args.output/'result.json').write_text(json.dumps(dict(status='failed',error=str(exc),completed=len(rows))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
