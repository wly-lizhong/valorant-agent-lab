"""Zero-update exact joint-action diagnostic. Not the runtime default decoder.

Enumerates this protocol's finite action space for one frozen recurrent state.
No future image, environment state, expert action or manual movement override
is used in search. A fire constraint retains the original probability mass;
it does not renormalize or increase the likelihood of permitted actions.
"""
import math
import torch
from .contract import ACTION_SIZES


@torch.inference_mode()
def exact_joint_diagnostic(decoder, memory, previous_action, goal, *, fire_zero=False):
    if decoder.training:
        raise ValueError('Frozen evaluation decoder required')
    if (memory.ndim != 4 or memory.shape[0] != 1 or previous_action.shape != (1,8)
            or previous_action.dtype != torch.long or goal.shape != (1,)
            or goal.dtype != torch.long or bool((goal!=0).any())
            or not bool(torch.isfinite(memory).all())
            or bool((previous_action<0).any())
            or bool((previous_action>=torch.tensor(ACTION_SIZES,device=previous_action.device)).any())
            or type(fire_zero) is not bool):
        raise ValueError('One finite causal memory state, actual previous action and public goal required')
    if len(decoder.heads)!=8 or [h.out_features for h in decoder.heads]!=list(ACTION_SIZES):
        raise ValueError('Exact diagnostic is bounded to the unchanged eight-head protocol')
    flat=memory.permute(0,2,3,1).reshape(1,-1)
    prior=torch.cat([embed(previous_action[:,i]) for i,embed in enumerate(decoder.previous)],-1)
    context=decoder.context(torch.cat((flat,prior,decoder.goal(goal)),-1))
    prefixes=torch.empty((1,0),dtype=torch.long,device=memory.device)
    scores=torch.zeros(1,device=memory.device,dtype=context.dtype)
    for i,head in enumerate(decoder.heads):
        condition=[decoder.current[j](prefixes[:,j]) for j in range(i)] if decoder.related else []
        logits=head(torch.cat([context.expand(len(prefixes),-1),*condition],-1))
        allowed=torch.zeros(1,dtype=torch.long,device=memory.device) if fire_zero and i==6 else torch.arange(ACTION_SIZES[i],device=memory.device)
        values=logits.log_softmax(-1)[:,allowed]
        scores=(scores[:,None]+values).reshape(-1)
        prefixes=torch.cat((prefixes.repeat_interleave(len(allowed),dim=0),allowed.repeat(len(prefixes))[:,None]),-1)
    expected=math.prod(ACTION_SIZES)//(2 if fire_zero else 1)
    if len(prefixes)!=expected or not bool(torch.isfinite(scores).all()):
        raise ValueError('Invalid exhaustive distribution')
    # Full enumeration in class-index order gives a stable tie rule.
    best=int(scores.argmax())
    _,greedy=decoder._decode_validated(memory,previous_action,goal)
    logits,_=decoder._decode_validated(memory,previous_action,goal,labels=greedy)
    greedy_score=sum(v.log_softmax(-1).gather(1,greedy[:,i,None]).squeeze(1) for i,v in enumerate(logits))[0]
    return dict(actions=prefixes,log_probabilities=scores,best_action=prefixes[best].clone(),
        best_log_probability=scores[best],greedy_action=greedy[0],greedy_log_probability=greedy_score,
        allowed_log_mass=scores.logsumexp(0),fire_zero=fire_zero)
