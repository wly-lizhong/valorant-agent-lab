"""Train-only weak image-candidate annotation, separate from runtime policy.

World state is permitted here for offline label diagnostics only. Neither this
module nor its state/projected coordinates is imported by the inference head.
"""
from pathlib import Path
import json, math, time
import numpy as np
from PIL import Image, ImageDraw
from ..dataset import sha256, write_json
from .data import SequenceDataset
from ..scenario import digest
from .visual_combat_probe import visible_proposals


def projected_heads(info,h,w):
    """Verified standing eye/head1.65m cancel; ignore crouch/airborne geometry."""
    if not info['grounded'] or info['crouching']:return None
    pos=np.asarray(info['position'],float);yaw=math.radians(info['view_yaw']);pitch=math.radians(info['view_pitch'])
    forward=np.array([math.sin(yaw)*math.cos(pitch),math.sin(pitch),-math.cos(yaw)*math.cos(pitch)])
    right=np.array([math.cos(yaw),0,math.sin(yaw)]);up=np.cross(right,forward)
    result=[];fx=w/2/math.tan(math.radians(103)/2)
    for enemy in info['enemy_states']:
        if not enemy['exists'] or enemy['dead'] or enemy['hp']<=0:continue
        d=np.asarray(enemy['position'],float)-pos;z=float(d@forward)
        if z>.01:result.append([w/2+fx*float(d@right)/z,h/2-fx*float(d@up)/z])
    return result


def weak_label(info,target,h,w):
    live=[e for e in info['enemy_states'] if e['exists'] and not e['dead'] and e['hp']>0]
    if not live:return ('dead' if info['enemies_spawned'] else 'empty'),[]
    points=projected_heads(info,h,w)
    if points is None:return 'geometry_unknown',[]
    matched=any(abs(x-target.aim[0])<=max(4.,target.box[2]-target.box[0]+1)
                and abs(y-target.aim[1])<=max(5.,(target.box[3]-target.box[1]+1)*.5) for x,y in points)
    return ('positive' if matched else 'off_target'),points


def build_candidate_annotations(sources,output,*,max_seconds=180,max_samples=20000,proposal_mode='all_components'):
    if not 1<=max_seconds<=300 or not 1<=max_samples<=40000:raise ValueError('Bounded annotation audit')
    if proposal_mode not in ('all_components','multiscale_components_v1'):raise ValueError('Explicit proposal protocol')
    out=Path(output)
    if out.exists():raise FileExistsError('Preserve previous annotation version')
    out.mkdir(parents=True);start=time.monotonic();samples=[];proofs=[];counts={};tiles={k:[] for k in ['positive','dead','empty','off_target']}
    for source in sources:
        ds=Path(source['dataset']);rawroot=Path(source['raw']);data=SequenceDataset(ds,split='train')
        proofs.append(dict(dataset=str(ds),identity=data.manifest['identity_sha256']))
        for ei,e in enumerate(data.episodes):
            if e['id'] in counts:raise ValueError('Duplicate approved train episode')
            raw=rawroot/e['id'];meta=json.loads((raw/'episode.json').read_text())
            if meta['split']!='train' or not meta['accepted'] or meta['source']!='human':raise ValueError('Approved human train only')
            if digest({'meta_sha256':sha256(raw/'episode.json'),'chunks':meta['chunks']})!=e['source_fingerprint']:
                raise ValueError('Raw identity changed')
            path=raw/'diagnostics.jsonl';diags=[json.loads(t) for t in path.read_text().splitlines()];arrays=data.arrays(ei)
            if len(diags)!=e['steps']:raise ValueError('Complete observation diagnostics required')
            c=dict(expert=0,context_skipped=0,no_candidate=0,positive=0,dead=0,empty=0,off_target=0,geometry_unknown=0)
            counts[e['id']]=c;proofs.append(dict(episode=e['id'],metadata_sha256=sha256(raw/'episode.json'),diagnostics_sha256=sha256(path),frames_sha256=e['files']['frames.npy']))
            for step in range(e['steps']):
                if time.monotonic()-start>max_seconds:raise TimeoutError('Annotation audit cap')
                if not arrays['expert'][step] or not arrays['valid'][step]:c['context_skipped']+=1;continue
                c['expert']+=1;d=diags[step]
                if not (d['index']==step and d['before']['step']==step and d['after']['step']==step+1
                        and d['timing']['alignment']=='rendered_pre_action_v1'
                        and arrays['actions'][step].tolist()==d['after']['action_applied']):
                    raise ValueError('Pre-action observation/actual execution mismatch')
                frame=np.array(arrays['frames'][step]);h,w=frame.shape[:2];info=d['before']
                proposals=visible_proposals(frame,mode=proposal_mode)
                if not proposals:c['no_candidate']+=1
                for target in proposals:
                    kind,points=weak_label(info,target,h,w);c[kind]+=1
                    if kind=='geometry_unknown':continue
                    if len(samples)>=max_samples:raise ValueError('Annotation sample count budget')
                    samples.append(dict(episode=e['id'],index=step,split='train',label=int(kind=='positive'),reason=kind,
                        box=list(target.box),aim=list(target.aim),projected_heads=points,dataset=str(ds),raw=str(raw),proposal_mode=proposal_mode))
                    if len(tiles[kind])<12 and not any(t['episode']==e['id'] and abs(t['index']-step)<15 for t in tiles[kind]):
                        tiles[kind].append(dict(episode=e['id'],index=step,frame=frame,box=target.box,points=points))
    for kind,rows in tiles.items():
        if not rows:continue
        sheet=Image.new('RGB',(256*4,170*math.ceil(len(rows)/4)),(20,20,20));draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(rows):
            ox=i%4*256;oy=i//4*170;sheet.paste(Image.fromarray(row['frame']),(ox,oy))
            draw.rectangle([ox+row['box'][0],oy+row['box'][1],ox+row['box'][2],oy+row['box'][3]],outline=(0,255,255))
            for x,y in row['points']:draw.ellipse([ox+x-2,oy+y-2,ox+x+2,oy+y+2],outline=(255,255,0))
            draw.text((ox+2,oy+145),row['episode'][-8:]+':'+str(row['index'])+' '+kind,fill='white')
        sheet.save(out/(kind+'.png'))
    write_json(out/'samples.json',samples);write_json(out/'identity.json',proofs)
    result=dict(status='completed',schema='all-visible-candidates-weak-labels-v2',proposal_mode=proposal_mode,
        episodes=counts,totals={k:sum(c[k] for c in counts.values()) for k in next(iter(counts.values()))},
        samples=len(samples),samples_sha256=sha256(out/'samples.json'),identity_sha256=sha256(out/'identity.json'),
        seconds=time.monotonic()-start,policy_updates=0,raw_actions_modified=False,
        limitations='Offline weak projection/death labels, not human box labels; manually inspect representative images before fitting')
    write_json(out/'result.json',result);return result
