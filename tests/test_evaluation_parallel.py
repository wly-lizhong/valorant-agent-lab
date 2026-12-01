import copy
import json
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from valorant_lab.dataset import split_seed
from valorant_lab.env import ROOT
from valorant_lab.evaluation_parallel import evaluate_parallel, merge_reports, partitions
from valorant_lab.scenario import load_scenario


@pytest.mark.parametrize('episodes,workers', [(7,3),(20,4),(2,8),(1,1)])
def test_partitions_cover_each_episode_once_in_order(episodes,workers):
    groups=partitions(episodes,workers)
    assert [i for start,count in groups for i in range(start,start+count)] == list(range(episodes))
    assert len(groups)==min(episodes,workers)
    assert max(n for _,n in groups)-min(n for _,n in groups)<=1


@pytest.fixture
def shards(tmp_path):
    config=load_scenario(ROOT/'configs/lotus_route.json')
    args=SimpleNamespace(output=str(tmp_path/'eval'),queue=None,
                         split='train',seed=0,episodes=2)
    pieces=[]
    for offset in range(2):
        relative=f'workers/worker-{offset:03d}'
        directory=tmp_path/'eval'/relative/'episode-0000'
        directory.mkdir(parents=True)
        info={'position':[1,0,1],'pitch':0,'waypoint':0,
              'action_applied':[1,0,0,4,4,0,0,0]}
        (directory/'trace.jsonl').write_text('\n'.join(json.dumps({'info':info}) for _ in range(40)))
        Image.fromarray(np.zeros((144,256,3),dtype=np.uint8)).save(directory/'final.png')
        report={'model_sha256':'model-hash','model_test_only':False,'clock':'lockstep',
                'action_selection':{'mode':'mode','temperature':1.,'sampling_seed':0},
                'scenario':config,'split':'train','episodes':[
                    {'engine_seed':split_seed('train',offset),'success':False,'reward':0,'final':info}]}
        pieces.append((offset,relative,report))
    return args,config,pieces


def test_merge_orders_seeds_without_issuing_incomplete_correction_tasks(shards):
    args,config,pieces=shards
    report=merge_reports(args,list(reversed(pieces)),'model-hash',config,3.5)
    assert [r['engine_seed'] for r in report['episodes']]==[0,1]
    assert [r['episode_index'] for r in report['episodes']]==[0,1]
    assert report['evaluation_workers']==2 and report['success_rate']==0
    from pathlib import Path
    assert all('correction_case' not in record for record in report['episodes'])
    assert json.loads((Path(args.output)/'report.json').read_text(encoding='utf-8'))==report


def test_parallel_queue_rejected_at_dispatch_and_merge_before_any_writes(shards):
    from pathlib import Path
    from valorant_lab.evaluation import evaluate
    args,config,pieces=shards
    args.queue=str(Path(args.output).parent/'queue')
    args.workers=2; args.case=None; args.realtime=False
    for call in (lambda: evaluate(args), lambda: evaluate_parallel(args),
                 lambda: merge_reports(args,pieces,'model-hash',config,1.)):
        with pytest.raises(ValueError,match='--workers 1'):
            call()
    assert not Path(args.queue).exists()
    assert not (Path(args.output)/'report.json').exists()


def test_history_padding_identity_is_preserved_and_cannot_mix(shards):
    args,config,pieces=shards
    args.queue=None
    args.history_padding='repeat-first'
    with pytest.raises(ValueError,match='identity'):
        merge_reports(args,pieces,'model-hash',config,1.)
    for _,_,report in pieces:report['history_padding']='repeat-first'
    merged=merge_reports(args,pieces,'model-hash',config,1.)
    assert merged['history_padding']=='repeat-first'


@pytest.mark.parametrize('fault',['model','seed','missing','clock','selection','sampling_seed'])
def test_bad_shard_never_publishes_aggregate_or_corrections(shards,fault):
    args,config,pieces=shards
    pieces=copy.deepcopy(pieces)
    if fault=='model':pieces[-1][2]['model_sha256']='another-model'
    elif fault=='seed':pieces[-1][2]['episodes'][0]['engine_seed']=300000
    elif fault=='missing':pieces.pop()
    elif fault=='selection':pieces[-1][2]['action_selection']['mode']='sample'
    elif fault=='sampling_seed':pieces[-1][2]['episodes'][0]['policy_sampling_seed']=1
    else:pieces[-1][2]['clock']='realtime'
    with pytest.raises(ValueError):merge_reports(args,pieces,'model-hash',config,3.5)
    from pathlib import Path
    assert not (Path(args.output)/'report.json').exists()
    assert not (Path(args.output).parent/'queue').exists()


@pytest.mark.parametrize('realtime,case,split,queue',[(True,None,'dev',None),
    (False,'case.json','dev',None),(False,None,'test','queue'),(False,None,'validation','queue')])
def test_protected_modes_fail_before_launch(realtime,case,split,queue):
    with pytest.raises(ValueError):
        evaluate_parallel(SimpleNamespace(realtime=realtime,case=case,split=split,queue=queue))


def test_sampling_metadata_survives_parallel_merge(shards):
    from valorant_lab.policy_actions import selection_settings, episode_sampling_seed
    args,config,pieces=shards
    args.action_selection,args.action_temperature,args.sampling_seed='sample',.5,7
    settings=selection_settings(args)
    for _,_,report in pieces:
        report['action_selection']=settings
        for record in report['episodes']:
            record['policy_sampling_seed']=episode_sampling_seed(settings,record['engine_seed'])
    report=merge_reports(args,pieces,'model-hash',config,3.5)
    assert report['action_selection']==settings
    assert [x['policy_sampling_seed'] for x in report['episodes']]==[8000024,8000025]
