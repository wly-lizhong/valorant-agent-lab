"""Matched old/new sequence batches with an optional old-policy KL anchor."""
import argparse,json,random,time,traceback,hashlib,copy
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','parent','feature-cache','cache-source','output'):
        p.add_argument('--'+n,type=Path,required=True)
    for n in ('manifest-sha','parent-sha','source-sha'):p.add_argument('--'+n,required=True)
    p.add_argument('--admission',type=Path)
    p.add_argument('--admission-sha')
    p.add_argument('--weight-recipe',type=Path)
    p.add_argument('--weight-recipe-sha')
    p.add_argument('--anchor',type=float,choices=(0.,1.),required=True)
    p.add_argument('--anchor-mask',choices=('all','reference-correct-expert-heads-v1'),default='all')
    p.add_argument('--retention-barrier',choices=('none','reference-correct-worst-margin-v1'),default='none')
    p.add_argument('--continue-v7',action='store_true')
    p.add_argument('--output-heads-only',action='store_true')
    p.add_argument('--unseen-backward-midpoint',action='store_true')
    p.add_argument('--isolated-backward-row',action='store_true')
    p.add_argument('--backward-conditioned-residual',action='store_true')
    p.add_argument('--retained-output-heads',action='store_true')
    p.add_argument('--adapt-condition-fusion',action='store_true')
    p.add_argument('--recalibrate-backward-residual',action='store_true')
    p.add_argument('--state-action-residual',action='store_true')
    p.add_argument('--local-support',type=Path)
    p.add_argument('--local-support-sha')
    p.add_argument('--resume',type=Path)
    p.add_argument('--resume-sha')
    p.add_argument('--resume-reference-states',type=Path)
    p.add_argument('--resume-reference-states-sha')
    p.add_argument('--sequence-plan',type=Path)
    p.add_argument('--sequence-plan-sha')
    p.add_argument('--reference-states',type=Path)
    p.add_argument('--reference-states-sha')
    p.add_argument('--retain-reference-actions',action='store_true')
    p.add_argument('--project-reference-step',action='store_true')
    p.add_argument('--max-updates',type=int,default=384)
    p.add_argument('--max-presentations',type=int,default=65536)
    p.add_argument('--fit-seconds',type=int,default=600)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    a=p.parse_args()
    if bool(a.resume_reference_states)!=bool(a.resume_reference_states_sha) or (a.resume_reference_states and not (a.resume and a.reference_states)):
        raise ValueError('Explicit original and expanded reference identities require continuation')
    if bool(a.resume)!=bool(a.resume_sha) or (a.resume and (not a.state_action_residual or a.local_support or a.retain_reference_actions or a.project_reference_step)):
        raise ValueError('Continuation requires exact v16 checkpoint identity and unguarded residual recipe')
    if not (1<=a.max_updates<=384 and 1<=a.max_presentations<=65536 and
            1<=a.fit_seconds<=600 and 0<a.learning_rate<=(.03 if a.local_support else (1e-3 if (a.output_heads_only or a.backward_conditioned_residual or a.recalibrate_backward_residual or a.state_action_residual) else 1e-4))):
        raise ValueError('Explicit bounded continuation recipe required')
    if bool(a.local_support)!=bool(a.local_support_sha) or (a.local_support and (not a.state_action_residual or a.retain_reference_actions)):
        raise ValueError('Local support requires its explicit identity and residual scope; no proposal guard')
    if a.continue_v7 and a.output_heads_only:raise ValueError('Select one explicit parameter scope')
    if a.unseen_backward_midpoint and (not a.output_heads_only or not a.admission):
        raise ValueError('Backward initialization requires output-only scope and audited admission')
    if a.isolated_backward_row and not a.unseen_backward_midpoint:
        raise ValueError('Isolated row recipe requires audited unseen-class initialization')
    if a.backward_conditioned_residual and (a.continue_v7 or a.output_heads_only or a.unseen_backward_midpoint or a.isolated_backward_row or not a.admission):
        raise ValueError('Residual requires its own parameter scope and audited admission')
    if a.retained_output_heads and (a.continue_v7 or a.output_heads_only or a.unseen_backward_midpoint or a.isolated_backward_row or a.backward_conditioned_residual or not a.admission):
        raise ValueError('Retained heads require their own scope and audited new coverage')
    if a.output.exists():raise ValueError('Isolated fresh output required')
    if bool(a.sequence_plan)!=bool(a.sequence_plan_sha):raise ValueError('Frozen sequence plan path/hash pair required')
    if a.state_action_residual and (not a.admission or any((a.continue_v7,a.output_heads_only,a.unseen_backward_midpoint,a.isolated_backward_row,a.backward_conditioned_residual,a.retained_output_heads,a.adapt_condition_fusion,a.recalibrate_backward_residual))):
        raise ValueError('State residual requires its own frozen-parent scope and audited admission')
    if a.sequence_plan and not ((a.retained_output_heads or a.state_action_residual) and a.admission):raise ValueError('Explicit plan requires audited continuation')
    if a.anchor_mask!='all' and not (a.anchor==1 and (a.retained_output_heads or a.state_action_residual) and a.sequence_plan):
        raise ValueError('Selective anchor requires frozen audited retained-head plan')
    if a.adapt_condition_fusion and not (a.retained_output_heads and a.sequence_plan and a.anchor_mask=='reference-correct-expert-heads-v1'):
        raise ValueError('Condition adaptation requires explicit selective-retention comparison recipe')
    if a.recalibrate_backward_residual and (a.adapt_condition_fusion or not (a.retained_output_heads and a.sequence_plan and a.anchor_mask=='reference-correct-expert-heads-v1')):
        raise ValueError('Backward recalibration requires its own explicit selective-retention recipe')
    if a.retention_barrier!='none' and not ((a.adapt_condition_fusion or a.state_action_residual) and a.anchor==1 and a.sequence_plan):
        raise ValueError('Margin preservation requires the explicit matched fusion adaptation recipe')
    if bool(a.reference_states)!=bool(a.reference_states_sha):raise ValueError('Reference path/hash pair required')
    if a.reference_states and not (a.state_action_residual and a.sequence_plan and a.anchor==0 and a.retention_barrier=='none'):
        raise ValueError('State-reference consistency is a separate frozen-residual retention recipe')
    if a.retain_reference_actions and (not a.reference_states or a.max_updates>128):
        raise ValueError('Action retention requires the bounded actual-state reference recipe')
    if a.project_reference_step and not a.retain_reference_actions:
        raise ValueError('Projection requires full nonlinear reference action checking')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha,family_weights,cap_expert_mask
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,warm_memory,atomic_json
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.travel import frozen_digest,action_supervision,initialize_candidate,initialize_output_candidate,initialize_unseen_backward_candidate
    from valorant_lab.navigation.supervision import event_multipliers
    from valorant_lab.navigation.retention import retained_correction_loss
    from valorant_lab.navigation.observation import VERSION,HUD
    if file_sha(a.manifest)!=a.manifest_sha or file_sha(a.parent)!=a.parent_sha:raise ValueError('Frozen inputs differ')
    if not torch.cuda.is_available():raise RuntimeError('Cloud CUDA required')
    torch.set_num_threads(4);torch.manual_seed(627321);torch.cuda.manual_seed_all(627321)
    start=time.monotonic();a.output.mkdir();save=lambda n,v:atomic_json(a.output/n,v)
    updates=presented=0;residual_presentations=residual_active_batches=0;by_group=[0,0];stages={k:0. for k in ('data','transfer','warmup','reference','optimization','checkpoint')}
    try:
        data=NavigationDataset(a.manifest,split='train',cache_mib=0)
        if any(e['split']!='train' for e in data.manifest['episodes']):raise ValueError('Exact approved train set required')
        if any((a.admission,a.admission_sha,a.weight_recipe,a.weight_recipe_sha)):
            if not all((a.admission,a.admission_sha,a.weight_recipe,a.weight_recipe_sha)):
                raise ValueError('Explicit admission and frozen weight recipe required together')
            from valorant_lab.navigation.correction_admission import verify_correction_admission
            new_ids,admission=verify_correction_admission(data,a.admission,a.admission_sha)
            if file_sha(a.weight_recipe)!=a.weight_recipe_sha:raise ValueError('Weight recipe identity mismatch')
            recipe=a.weight_recipe
        else:
            if len(data.episodes)!=338:raise ValueError('Exact approved train set required')
            new_ids={i for i,e in enumerate(data.episodes) if e['id'].startswith('correction-r25-')}
            if len(new_ids)!=5 or sum(data.episodes[i]['expert_frames'] for i in new_ids)!=113:raise ValueError('Exact five suffixes required')
            admission={'mode':'legacy-exact-r25-five'};recipe=a.feature_cache.parent/'frozen-inputs.json'
        parent=load_direct_policy(a.parent,a.parent_sha,'cpu')
        initialize=(lambda p:initialize_output_candidate(p)) if a.output_heads_only else (lambda p:initialize_candidate(p,627321,continue_v7=a.continue_v7))
        if a.state_action_residual:
            if a.local_support:
                from valorant_lab.navigation.local_residual import initialize_candidate as initialize_local
                model,transfer=initialize_local(parent,627321,a.local_support,a.local_support_sha,
                    parent_sha=a.parent_sha,manifest_sha=a.manifest_sha)
            else:
                from valorant_lab.navigation.state_action_residual import initialize_candidate as initialize_state_residual
                model,transfer=initialize_state_residual(parent,627321)
        elif a.recalibrate_backward_residual:
            from valorant_lab.navigation.backward_recalibration import initialize_candidate as initialize_recalibration
            model,transfer=initialize_recalibration(parent,627321)
        elif a.adapt_condition_fusion:
            from valorant_lab.navigation.condition_adaptation import initialize_candidate as initialize_condition
            model,transfer=initialize_condition(parent,627321)
        elif a.retained_output_heads:
            from valorant_lab.navigation.retained_heads import initialize_candidate as initialize_heads
            model,transfer=initialize_heads(parent,627321)
        elif a.backward_conditioned_residual:
            from valorant_lab.navigation.backward_residual import initialize_candidate as initialize_residual
            model,transfer=initialize_residual(parent,627321)
        elif a.unseen_backward_midpoint:
            backward_counts=[0,0]
            for episode_index,episode in enumerate(data.episodes):
                with np.load(data.path.parent/episode['file'],allow_pickle=False) as raw:
                    expert,valid,actions,phase=raw['expert'],raw['valid'],raw['actions'],raw['phase']
                    if expert.dtype!=bool or valid.dtype!=bool or np.any(expert&(phase!=2)):
                        raise ValueError('Invalid expert provenance for unseen-class audit')
                    backward_counts[int(episode_index in new_ids)]+=int((expert&valid&(actions[:,0]==2)).sum())
            model,transfer=initialize_unseen_backward_candidate(parent,
                old_backward_frames=backward_counts[0],new_backward_frames=backward_counts[1])
        else:model,transfer=initialize(parent)
        if a.isolated_backward_row:
            from valorant_lab.navigation.backward_constraint import enable_constraint,BackwardRowConstraint
            model,transfer=enable_constraint(model,transfer)
        if a.backward_conditioned_residual or a.retained_output_heads or a.state_action_residual:reference=copy.deepcopy(parent)
        else:reference,_=initialize(parent)
        parent_receipt=torch.load(a.parent,map_location='cpu',weights_only=True)['travel_training'] if (a.backward_conditioned_residual or a.retained_output_heads or a.state_action_residual) else None
        del parent
        model.to('cuda');reference.to('cuda').requires_grad_(False);reference.train()
        row_constraint=BackwardRowConstraint(model) if a.isolated_backward_row else None
        frozen=frozen_digest(model);features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
        view=ValidatedBatchView(data,cache_mib=4096);weights=family_weights(data)
        prior_recipe=json.loads(recipe.read_text())
        yaw=np.asarray(prior_recipe['yaw_weights'],np.float32);yaw_tensor=torch.from_numpy(yaw).to('cuda')
        windows=list(data.windows(40));old=[q for q in windows if q[0] not in new_ids];new=[q for q in windows if q[0] in new_ids]
        masses={};counts=[0,0];totals=np.zeros((2,2),np.float64)
        for i,e in enumerate(data.episodes):
            d=view.episode(i);mask=d['valid']&d['expert'];mass=mask*weights[e['family']]*event_multipliers(d['actions'],d['previous_actions'],d['expert'],d['valid'],8)
            masses[i]=(mass,mass*yaw[d['actions'][:,3]])
        for i,lo,hi in windows:
            group=int(i in new_ids);counts[group]+=1
            totals[group]+=[float(v[lo:hi].sum()) for v in masses[i]]
        normalizers=((totals[0]*3/counts[0]).tolist(),(totals[1]/counts[1]).tolist())
        # Deterministic, identical row plan for both candidates; no replacement
        # within each stratum's shuffled pass and no adjacent-frame split.
        def stream(values,seed):
            cycle=0
            while True:
                order=list(values);random.Random(seed+cycle).shuffle(order);cycle+=1
                yield from order
        old_stream=stream(old,627321);new_stream=stream(new,628321)
        plan=[[next(old_stream) for _ in range(3)]+[next(new_stream)] for _ in range(a.max_updates)]
        plan_receipt=None
        if a.sequence_plan:
            from valorant_lab.navigation.transition_plan import load_plan
            plan,normalizers,plan_receipt=load_plan(a.sequence_plan,a.sequence_plan_sha,data,new_ids,masses,a.max_updates)
        plan_sha=hashlib.sha256(json.dumps(plan).encode()).hexdigest();save('batch-plan.json',plan)
        cfg=dict(seed=627321,anchor=a.anchor,temperature=1.,max_updates=a.max_updates,max_seconds=a.fit_seconds,max_presentations=a.max_presentations,
            batch_size=max(map(len,plan)),batch_sizes=sorted(set(map(len,plan))),
            old_windows_per_batch=(len(plan[0])-sum(q[0] in new_ids for q in plan[0]) if len({sum(q[0] not in new_ids for q in batch) for batch in plan})==1 else None),
            old_window_counts=sorted({sum(q[0] not in new_ids for q in batch) for batch in plan}),
            correction_windows_per_batch=(sum(q[0] in new_ids for q in plan[0]) if len({sum(q[0] in new_ids for q in batch) for batch in plan})==1 else None),
            correction_window_counts=sorted({sum(q[0] in new_ids for q in batch) for batch in plan}),sequence_steps=40,full_actual_prefix=True,
            learning_rate=a.learning_rate,weight_decay=.01,event_weight=8,old_ce_mixture=.5,correction_ce_mixture=.5,
            normalizers=normalizers,window_counts=counts,weighted_masses=totals.tolist(),
            batch_plan_sha256=plan_sha,trainable_scope=model.architecture.get('navigation_head_continuation',model.architecture.get('navigation_backward_residual',model.architecture['navigation_travel_conditioning'])),precision='FP32',clip_grad_norm=1.,
            source_sha256=a.source_sha,parent_sha256=a.parent_sha,manifest_sha256=a.manifest_sha,
            cache_identity_sha256=file_sha(a.feature_cache/'identity.json'),transfer=transfer,
            admission=admission,weight_recipe_sha256=file_sha(recipe),
            anchor_scope='old valid expert only; same current-label head conditions; no new pseudo expert',
            checkpoint_selection='last only',runtime_action_override='unchanged learned parking')
        cfg['sequence_plan']=plan_receipt
        cfg['anchor_mask']=a.anchor_mask
        if a.retention_barrier!='none':
            cfg['retention_barrier']=dict(version=a.retention_barrier,coefficient=1.,
                margin_cap=1.,reduction='max over old eligible batch/time, mean over four heads')
        if a.adapt_condition_fusion:cfg['trainable_scope']=model.architecture['navigation_condition_adaptation']
        if a.recalibrate_backward_residual:cfg['trainable_scope']=model.architecture['navigation_backward_recalibration']
        if a.state_action_residual:cfg['trainable_scope']=model.architecture['navigation_state_action_residual']
        if a.anchor_mask!='all':
            cfg['anchor_scope']='old valid expert heads where frozen reference argmax matches actual expert; full expert CE unchanged; no renormalization'
        references=None;reference_presentations=backward_reference_presentations=0
        if a.reference_states:
            from valorant_lab.navigation.reference_retention import ReferenceStates,backward_reference_loss
            references=ReferenceStates(a.reference_states,a.reference_states_sha);references.bind(model)
            if references.manifest['parent_sha256']!=a.parent_sha:raise ValueError('Reference parent identity mismatch')
            reference_stream=stream(list(range(references.count)),637321)
            reference_plan=[[next(reference_stream) for _ in range(32)] for _ in plan]
            save('reference-plan.json',reference_plan)
            cfg['state_reference']=dict(version='owned-state-and-backward-consistency-v1',
                manifest_sha256=a.reference_states_sha,base_sha256=references.manifest['base_sha256'],
                states=references.count,reference_plan_sha256=hashlib.sha256(json.dumps(reference_plan).encode()).hexdigest(),
                owned_state_kl_coefficient=.5,old_correct_backward_kl_coefficient=.5,
                reference_states_per_update=32,max_reference_presentations=32*len(plan),
                expert_labels_added=0,cache_scope='all inherited tensors frozen; complete actual-history fusion')
        save('frozen-inputs.json',cfg)
        params=[v for v in model.parameters() if v.requires_grad];opt=torch.optim.AdamW(params,lr=a.learning_rate,weight_decay=.01)
        continuation=None;resumed_reference=None
        if a.resume:
            from valorant_lab.navigation.residual_continuation import apply_continuation
            if file_sha(a.resume)!=a.resume_sha:raise ValueError('Resume checkpoint identity mismatch')
            # The standard loader validates versioned observation/action receipts.
            verified=load_direct_policy(a.resume,a.resume_sha,'cpu');del verified
            saved=torch.load(a.resume,map_location='cpu',weights_only=True)
            expansion=None
            if a.resume_reference_states:
                from valorant_lab.navigation.reference_expansion import certify
                expansion=certify(a.resume_reference_states,a.resume_reference_states_sha,a.reference_states,a.reference_states_sha)
                if expansion['parent_sha256']!=a.parent_sha:raise ValueError('Expanded reference parent identity mismatch')
            continuation=apply_continuation(model,opt,saved,cfg,a.resume_sha,reference_expansion=expansion)
            resumed_reference=copy.deepcopy(model).requires_grad_(False)
            del saved
            cfg['continuation']=continuation;save('frozen-inputs.json',cfg)
        history=[];stop='update_limit';proposals=0;guard_history=[];rejections=consecutive_rejections=0
        if a.retain_reference_actions:
            from valorant_lab.navigation.proposal_guard import guarded_step,VERSION as GUARD_VERSION,SCALES
            initial_violations=references.action_violations('cuda')
            if initial_violations:raise ValueError('Initial policy differs from frozen actual reference actions')
            cfg['proposal_guard']=dict(version=GUARD_VERSION,scales=list(SCALES),max_proposals=len(plan),
                consecutive_rejection_limit=8,total_rejection_limit=32,reference_role='non-expert-retention-constraint')
            if a.project_reference_step:
                from valorant_lab.navigation.proposal_guard import PROJECTION,project_reference_proposal
                cfg['proposal_guard']['projection']=PROJECTION
            save('frozen-inputs.json',cfg)
        for group_index,group in enumerate(plan):
            if time.monotonic()-start>=a.fit_seconds or presented>=a.max_presentations:
                stop='wall_limit' if time.monotonic()-start>=a.fit_seconds else 'presentation_limit';break
            t=time.monotonic();warm,b=batch_arrays(view,features,group,weights,memory_only_warmup=True,event_weight=8)
            old_rows=torch.tensor([q[0] not in new_ids for q in group],device='cuda')
            n=cap_expert_mask(b,a.max_presentations-presented);stages['data']+=time.monotonic()-t
            t=time.monotonic();warm,b=move(warm,'cuda'),move(b,'cuda');torch.cuda.synchronize();stages['transfer']+=time.monotonic()-t
            t=time.monotonic();state=warm_memory(model,warm) if warm['valid'].shape[1] else None
            torch.cuda.synchronize();stages['warmup']+=time.monotonic()-t
            model.train();opt.zero_grad(set_to_none=True)
            t=time.monotonic();ref=None
            if a.anchor or references is not None or group_index==0:
                with torch.no_grad():
                    ref_state=warm_memory(reference,warm) if warm['valid'].shape[1] else None
                    ref=reference(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=ref_state,
                        valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
                torch.cuda.synchronize()
            stages['reference']+=time.monotonic()-t
            t=time.monotonic();out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,
                valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
            if group_index==0:
                state_equal=all(torch.equal(value,other) for value,other in zip(out.state,ref.state))
                if continuation is not None:
                    with torch.no_grad():
                        resume_state=warm_memory(resumed_reference,warm) if warm['valid'].shape[1] else None
                        restored=resumed_reference(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=resume_state,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
                    if not state_equal or not all(torch.equal(v,w) for v,w in zip(out.logits,restored.logits)):
                        raise ValueError('Resumed model does not reproduce checkpoint outputs')
                    save('mechanism.json',dict(zero_update_parity=False,resumed_parameter_parity=True,
                        each_model_rebuilt_actual_prefix=True,parent_anchor_unchanged=True,
                        continuation=continuation))
                    del resumed_reference
                elif a.unseen_backward_midpoint:
                    retained_equal=(torch.equal(out.logits[0][...,:2],ref.logits[0][...,:2]) and
                        all(torch.equal(value,other) for value,other in zip(out.logits[1:],ref.logits[1:])))
                    margin=out.logits[0][...,:2].max(-1).values-out.logits[0][...,2]
                    if not state_equal or not retained_equal or not torch.isfinite(margin).all() or margin.min()<.69:
                        raise ValueError('Unexpected initial changes outside unseen backward row')
                    save('mechanism.json',dict(zero_update_parity=False,retained_logits_and_memory_equal=True,
                        backward_initialization=transfer['backward_initialization'],minimum_initial_margin=float(margin.min()),
                        each_model_rebuilt_actual_prefix=True,reference_labels_not_expert_source=True,reference_original_parent=True))
                else:
                    if not all(torch.equal(value,other) for value,other in zip(out.logits,ref.logits)) or not state_equal:
                        raise ValueError('Initial paired/reference parity failed')
                    save('mechanism.json',dict(zero_update_parity=True,each_model_rebuilt_actual_prefix=True,reference_labels_not_expert_source=True))
            mask=action_supervision(b['actions'],b['expert'],b['valid'],b['goals'],mode='all-expert')
            if a.backward_conditioned_residual or a.recalibrate_backward_residual:
                active=int((mask&(b['actions'][...,0]==2)).sum())
                residual_presentations+=active;residual_active_batches+=int(active>0)
            loss,parts=retained_correction_loss(out,ref,b['actions'],mask,b['valid'],b['weights'],yaw_tensor,old_rows,normalizers,a.anchor,anchor_mask=a.anchor_mask)
            if a.retention_barrier!='none':
                from valorant_lab.navigation.retention import retained_margin_barrier
                barrier=retained_margin_barrier(out,ref,b['actions'],mask,b['valid'],b['weights'],old_rows)
                loss=loss+barrier;parts['retention_barrier']=barrier
            if references is not None:
                owned=references.loss(reference_plan[group_index],'cuda')
                rare,rare_count=backward_reference_loss(out,ref,b['actions'],mask,b['valid'],old_rows)
                loss=loss+.5*owned+.5*rare
                parts.update(owned_state_kl=owned,old_backward_kl=rare)
                reference_presentations+=len(reference_plan[group_index]);backward_reference_presentations+=rare_count
            if not torch.isfinite(loss):raise FloatingPointError('First nonfinite retention loss')
            loss.backward()
            if row_constraint is not None:row_constraint.mask_gradients()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError('First nonfinite gradient')
            accepted=True
            if a.retain_reference_actions:
                guard=guarded_step(opt,params,lambda:references.action_violations('cuda'),
                    expired=lambda:time.monotonic()-start>=a.fit_seconds,
                    transform=(lambda params,old,proposed:project_reference_proposal(references,params,old,proposed)) if a.project_reference_step else None)
                accepted=guard['accepted'];guard_history.append(dict(proposal=proposals+1,**guard))
                rejections+=int(not accepted);consecutive_rejections=0 if accepted else consecutive_rejections+1
                save('proposal-history.json',guard_history)
            else:opt.step()
            if row_constraint is not None:row_constraint.restore_fixed_rows()
            torch.cuda.synchronize();stages['optimization']+=time.monotonic()-t
            proposals+=1;updates+=int(accepted);presented+=n;by_group[0]+=int(mask[old_rows].sum());by_group[1]+=int(mask[~old_rows].sum())
            if proposals%16==0:
                row=dict(updates=updates,proposals=proposals,presentations=presented,old_presentations=by_group[0],correction_presentations=by_group[1],
                    loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in parts.items()},elapsed_seconds=time.monotonic()-start)
                history.append(row);save('status.json',dict(phase='training',**row));save('history.json',history)
            if a.retain_reference_actions and (consecutive_rejections>=8 or rejections>=32 or guard['reason']=='deadline'):
                stop='wall_limit' if guard['reason']=='deadline' else 'retention_feasibility_limit';break
        if frozen_digest(model)!=frozen or file_sha(a.parent)!=a.parent_sha:raise ValueError('Frozen parent components changed')
        receipt=dict(version=model.architecture['navigation_travel_conditioning'],mode='all-expert',frozen_sha256=frozen,frozen_parameters_unchanged=True,
            parking_parent_verified=True,parent_sha256=a.parent_sha,source_sha256=a.source_sha,manifest_sha256=a.manifest_sha,
            updates=updates,raw_expert_presentations=presented,action_expert_presentations=presented,terminal_only_noop_audit=True,
            supervised_recipe='matched-correction-retention-v1',anchor=a.anchor,batch_plan_sha256=plan_sha)
        receipt['anchor_mask']=a.anchor_mask
        if a.anchor_mask!='all':receipt['supervised_recipe']='matched-correction-retention-v2'
        if a.retention_barrier!='none':
            receipt['supervised_recipe']='matched-correction-retention-v3'
            receipt['retention_barrier']=cfg['retention_barrier']
        if references is not None:
            receipt['state_reference']=dict(**cfg['state_reference'],
                actual_reference_presentations=reference_presentations,
                old_backward_reference_presentations=backward_reference_presentations)
            receipt['supervised_recipe']='matched-correction-state-reference-v1'
        if a.retain_reference_actions:
            receipt['proposal_guard']=dict(**cfg['proposal_guard'],initial_violations=initial_violations,
                final_violations=references.action_violations('cuda'),proposals=proposals,accepted=updates,
                rejected=rejections,scaled=sum(q['accepted'] and q['scale']<1 for q in guard_history))
            receipt['supervised_recipe']='matched-correction-state-reference-v2'
        if a.unseen_backward_midpoint:receipt['backward_initialization']=transfer['backward_initialization']
        if a.isolated_backward_row:
            receipt.update(backward_constraint=transfer['backward_constraint'],retained_rows_restored_each_step=True)
        if a.backward_conditioned_residual:
            receipt.update(backward_initialization=parent_receipt['backward_initialization'],
                backward_residual=transfer['version'],all_parent_tensors_unchanged=True,
                residual_presentations=residual_presentations,residual_active_batches=residual_active_batches)
        if a.retained_output_heads:
            from valorant_lab.navigation.retained_heads import VERSION as HEAD_VERSION
            receipt.update(backward_initialization=parent_receipt['backward_initialization'],
                backward_residual=parent_receipt['backward_residual'],head_continuation=HEAD_VERSION,
                non_head_parameters_unchanged=True,backward_residual_retained=True)
            if a.adapt_condition_fusion:
                receipt.pop('non_head_parameters_unchanged')
                receipt.update(condition_adaptation=transfer['version'],unadapted_parameters_unchanged=True)
            if a.recalibrate_backward_residual:
                receipt.pop('non_head_parameters_unchanged');receipt.pop('backward_residual_retained')
                receipt.update(condition_adaptation=parent_receipt['condition_adaptation'],unadapted_parameters_unchanged=True,
                    backward_recalibration=transfer['version'],all_non_residual_parameters_unchanged=True,
                    residual_presentations=residual_presentations,residual_active_batches=residual_active_batches)
        if a.state_action_residual:
            receipt.update(backward_initialization=parent_receipt['backward_initialization'],
                backward_residual=parent_receipt['backward_residual'],all_parent_tensors_unchanged=True,
                state_action_residual=transfer['version'])
            if a.local_support:receipt['local_support']=transfer['local_support']
        cumulative_updates=updates+(continuation['previous_updates'] if continuation else 0)
        cumulative_presentations=presented+(continuation['previous_expert_presentations'] if continuation else 0)
        if continuation:
            if file_sha(a.resume)!=a.resume_sha:raise ValueError('Read-only resume checkpoint changed')
            receipt.update(continuation=continuation,stage_updates=updates,cumulative_updates=cumulative_updates,
                stage_expert_presentations=presented,cumulative_expert_presentations=cumulative_presentations)
            from valorant_lab.navigation.residual_continuation import validate_stage_accounting
            validate_stage_accounting(receipt)
        if updates==0:
            save('result.json',dict(status='complete',updates=0,proposals=proposals,raw_expert_presentations=presented,
                old_presentations=by_group[0],correction_presentations=by_group[1],batch_plan_sha256=plan_sha,
                stop=stop,receipt=receipt,checkpoint=None,checkpoint_sha256=None,
                elapsed_seconds=time.monotonic()-start,stage_seconds=stages))
            return
        t=time.monotonic();checkpoint=a.output/('checkpoint-last-'+model.schema.rsplit('-',1)[-1]+'.pt')
        torch.save(dict(schema=model.schema,architecture=model.architecture,model={k:v.cpu() for k,v in model.state_dict().items()},
            observation=VERSION,hud=HUD,input_channels=model.input_channels,seed=627321,config=cfg,optimizer=opt.state_dict(),updates=cumulative_updates,
            data_sha256=a.manifest_sha,parent_sha256=a.parent_sha,travel_training=receipt),checkpoint)
        saved_sha=file_sha(checkpoint);loaded=load_direct_policy(checkpoint,saved_sha,'cpu')
        if any(not torch.equal(v.cpu(),loaded.state_dict()[k]) for k,v in model.state_dict().items()):raise ValueError('Roundtrip mismatch')
        stages['checkpoint']+=time.monotonic()-t
        save('result.json',dict(status='complete',updates=updates,proposals=proposals,raw_expert_presentations=presented,old_presentations=by_group[0],
            cumulative_updates=cumulative_updates,cumulative_expert_presentations=cumulative_presentations,continuation=continuation,
            correction_presentations=by_group[1],batch_plan_sha256=plan_sha,stop=stop,receipt=receipt,anchor=a.anchor,
            checkpoint=checkpoint.name,checkpoint_sha256=saved_sha,elapsed_seconds=time.monotonic()-start,stage_seconds=stages,
            batch_view_cache=view.stats(),cuda_peak_bytes=torch.cuda.max_memory_allocated()))
    except BaseException:
        (a.output/'first-error.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
