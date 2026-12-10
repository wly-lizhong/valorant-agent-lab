"""Sampling changes visits, never source labels, chronology or split admission."""
import copy
import json
from collections import Counter
from types import SimpleNamespace
import pytest
from valorant_lab.sequence.sampling import episode_order, validate_repeats


def dataset():
    return SimpleNamespace(episodes=[dict(id='episode-'+str(i), split='train', steps=n)
                                    for i,n in enumerate((3,9,2,6,1))])


@pytest.mark.parametrize('bad',[{}, {'episode-a':True}, {'episode-a':0}, {'episode-a':5},
                               {'episode-a':1.5}, {'episode-../bad':2}, ['episode-a']])
def test_repetition_config_bounds(bad):
    with pytest.raises(ValueError):validate_repeats(bad)


def test_default_order_and_explicit_one_are_unchanged():
    d=dataset();before=copy.deepcopy(d.episodes)
    assert episode_order(d,None) is None
    assert episode_order(d,{'episode-1':1}) is None
    assert d.episodes==before


def test_order_is_bounded_reproducible_and_train_only():
    d=dataset();before=copy.deepcopy(d.episodes)
    order=episode_order(d,{'episode-1':2,'episode-3':3})
    assert Counter(order)==Counter({0:1,1:2,2:1,3:3,4:1})
    assert order==episode_order(d,json.loads(json.dumps({'episode-3':3,'episode-1':2})))
    assert d.episodes==before
    with pytest.raises(ValueError):episode_order(d,{'episode-validation':2})
    d.episodes[0]['split']='validation'
    with pytest.raises(ValueError):episode_order(d,{'episode-1':2})


def test_repeated_streams_keep_every_frame_and_resume_cursor():
    pytest.importorskip('torch')
    from valorant_lab.sequence.batching import stream_items,advance_streams
    d=dataset()
    def chunk(i,start,length):
        end=min(start+length,d.episodes[i]['steps'])
        return dict(index=i,start=start,end=end,episode_end=end==d.episodes[i]['steps'])
    d.chunk=chunk;order=episode_order(d,{'episode-1':2,'episode-3':3})
    state={'epoch':0};visits=[];starts=Counter()
    while state['epoch']<1:
        items=stream_items(d,state,batch_size=3,length=2,episode_order=order)
        for item in items:
            if item is not None:
                starts[item['index']]+=int(item['start']==0)
                visits.extend((item['index'],n) for n in range(item['start'],item['end']))
        advance_streams(d,state,items,episode_count=len(order))
        state=json.loads(json.dumps(state))
    assert starts==Counter(order)
    assert Counter(visits)==Counter((i,n) for i in order for n in range(d.episodes[i]['steps']))
    assert all(x is None for x in state['streams']) and state['next_episode']==0


def test_repetition_does_not_combine_with_initial_crop():
    pytest.importorskip('torch')
    from valorant_lab.sequence.training import TrainConfig
    with pytest.raises(ValueError):TrainConfig(trajectory_repeats={'episode-a':2},initial_idle_jitter=1).validate()
