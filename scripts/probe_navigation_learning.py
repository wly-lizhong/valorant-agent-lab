"""Real parent on CLOUD only; zero optimizer updates, no checkpoint writes."""
import argparse,json,time
from pathlib import Path
import torch
from valorant_lab.navigation.policy import NavigationPolicy,masked_bc_loss
from valorant_lab.navigation.observation import NOOP

p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--conditioning',choices=['raw-v1','normalized-v2'],default='raw-v1')

def run(a):
    torch.set_num_threads(4);began=time.monotonic();model,receipt=NavigationPolicy.from_b003(a.parent,conditioning=a.conditioning)
    model=model.cuda().eval();torch.manual_seed(61)
    rgb=torch.randint(0,255,(1,4,3,150,280),dtype=torch.uint8,device='cuda')
    mm=torch.randint(0,255,(1,4,3,224,224),dtype=torch.uint8,device='cuda')
    goals=torch.randn(1,4,12,device='cuda');prev=torch.tensor(NOOP,device='cuda').expand(1,4,8).clone();dt=torch.full((1,4,1),.05,device='cuda')
    with torch.no_grad():
        full=model(rgb,mm,goals,prev,dt)
        one=model(rgb[:,:1],mm[:,:1],goals[:,:1],prev[:,:1],dt[:,:1])
        rest=model(rgb[:,1:],mm[:,1:],goals[:,1:],prev[:,1:],dt[:,1:],state=one.state)
        assert all(torch.allclose(x[:,1:],y,rtol=1e-5,atol=1e-5) for x,y in zip(full.logits,rest.logits))
        invalid=model(rgb[:,:1],mm[:,:1],goals[:,:1],prev[:,:1],dt[:,:1],state=one.state,valid=torch.zeros(1,1,dtype=torch.bool,device='cuda'))
        assert all(torch.equal(x,y) for x,y in zip(one.state,invalid.state))
        reset=model(rgb[:,:1],mm[:,:1],goals[:,:1],prev[:,:1],dt[:,:1],state=one.state,reset=torch.ones(1,1,dtype=torch.bool,device='cuda'))
        assert all(torch.allclose(x,y,rtol=1e-5,atol=1e-5) for x,y in zip(one.state,reset.state))
        changed=model(rgb,mm,-goals,prev,dt)
        assert any(not torch.allclose(x,y) for x,y in zip(full.logits,changed.logits))
    valid=torch.ones(1,4,dtype=torch.bool,device='cuda');expert=valid.clone();expert[:,:2]=False
    labels=prev.clone();labels[:,2:,0]=1
    model.train();out=model(rgb,mm,goals,prev,dt,labels=labels)
    loss=masked_bc_loss(out,labels,expert,valid);loss.backward()
    assert all(p.grad is None for p in model.vision.parameters())
    for module in (model.memory,model.minimap,model.fusion,model.heads):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in module.parameters())
    other=labels.clone();other[:,:2,0]=2
    with torch.no_grad():
        changed=model(rgb,mm,goals,prev,dt,labels=other)
        ignored=masked_bc_loss(changed,other,expert,valid)
        assert torch.allclose(loss,ignored,atol=1e-7)
    torch.cuda.synchronize()
    receipt.update(status='passed',checks=['strict_parent_load','sequence_chunk_state','padding_no_state_update','episode_reset',
        'goal_changes_logits','prefix_not_supervised','frozen_RGB','finite_memory_minimap_head_gradients'],
        optimizer_updates=0,elapsed_seconds=time.monotonic()-began,cuda_peak_bytes=torch.cuda.max_memory_allocated())
    a.output.write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in receipt.items() if k not in ('loaded','frozen','trainable','initialized','excluded_parent_heads')}))

if __name__=='__main__':run(p.parse_args())
