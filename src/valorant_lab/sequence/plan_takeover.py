"""Collect a bounded, causal model prefix for native human takeover.

Only this server-side collector receives an actor. No model is shipped to the
Windows recorder. Environment diagnostic fields are retained as evidence and
filtered out of every policy call.
"""
import copy
import time
from ..plan_takeover import write_model_case, MAX_PREFIX_WINDOWS
from .plan_evaluation import policy_frame
from .source_runtime import boundary


def collect_model_case(env, actor, output, *, provenance, windows, title, instructions,
                       failure_reason, max_seconds=120):
    if type(windows)is not int or not 4<=windows<=MAX_PREFIX_WINDOWS:
        raise ValueError('Bounded full-prefix window count required')
    if type(max_seconds)not in (int,float) or not 0<max_seconds<=240:
        raise ValueError('Bounded collector wall time required')
    request=provenance['origin_request']
    if request['split']!='train' or provenance.get('partition')!='train':
        raise ValueError('Only train failures may enter correction collection')
    start=time.monotonic();seed=request['engine_seed']
    frame=env.reset(seed);actor.reset(0,policy_frame(frame),seed)
    initial_episode=frame['episode'];initial_epoch=frame['epoch']
    rows=[];commands=[];anchors={}
    for i in range(windows):
        if time.monotonic()-start>max_seconds:raise TimeoutError('Model prefix collection budget exhausted')
        if (frame['observation']!=i or frame['tick']!=boundary(i) or frame['episode']!=initial_episode
                or frame['epoch']!=initial_epoch or frame.get('terminated') or frame.get('truncated')):
            raise ValueError('Incomplete/terminal/changed model episode')
        if i>=windows-3:anchors[i]=bytes(frame['_rgb_bytes'])
        before=frame
        command=actor.act([0],[policy_frame(frame)])[0]
        reply=env.call('source_plan_step',action=command)
        frame=reply['frame']
        if (reply['receipt']['disposition']!='accepted' or frame['tick']!=boundary(i+1)
                or frame['observation']!=i+1 or frame.get('terminated') or frame.get('truncated')):
            raise ValueError('Model prefix not fully executable/recoverable')
        ticks=copy.deepcopy(frame['events'])
        if [t['tick'] for t in ticks]!=list(range(boundary(i),boundary(i+1))):
            raise ValueError('Missing or repeated actual physics facts')
        rows.append(dict(index=i,episode=initial_episode,control_generation=1,role='replay_context',
                         start_tick=boundary(i),end_tick=boundary(i+1),
                         before=copy.deepcopy(before['info']),after=copy.deepcopy(frame['info']),ticks=ticks))
        commands.append(dict(command=copy.deepcopy(command),receipt=copy.deepcopy(reply['receipt'])))
    anchors[windows]=bytes(frame['_rgb_bytes'])
    return write_model_case(output,rows=rows,commands=commands,anchors=anchors,provenance=provenance,
                            title=title,instructions=instructions,failure_reason=failure_reason)
