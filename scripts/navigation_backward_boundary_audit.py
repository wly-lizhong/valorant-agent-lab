"""Read-only TRAIN action-boundary audit; no re-labelling or policy updates."""
from pathlib import Path
import argparse, hashlib, json, time


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import numpy as np
    from PIL import Image,ImageDraw
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.training import atomic_json
    start=time.monotonic()
    if a.output.exists():raise ValueError('Fresh evidence directory required')
    a.output.mkdir()
    manifest=a.base/'r42-observed-history-return/recovery-r1/collection/dataset/manifest.json'
    report=a.base/'r47-backward-precision/summary.json';ref=json.loads(report.read_text())
    assert not ref['precision_gate'] and file_sha(manifest)==ref['manifest_sha256']
    data=NavigationDataset(manifest,cache_mib=0);wanted={}
    for fold in ref['folds']:
        for partition in ('train','held'):
            for row in fold[partition]['false_positive_examples']:
                wanted.setdefault(row['episode'],set()).add(row['frame'])
    rows=[];pictures=[]
    for ei,e in enumerate(data.episodes):
        if e['id'] not in wanted:continue
        if time.monotonic()-start>50:raise TimeoutError('Boundary audit budget')
        d=data.episode(ei);n=len(d['actions']);positive=np.flatnonzero(d['expert']&d['valid']&(d['actions'][:,0]==2))
        selected=set(wanted[e['id']])
        for i in positive:
            selected.update(range(max(0,int(i)-2),min(n,int(i)+8)))
        return_info=e.get('quality',{}).get('observed_return')
        trace=[]
        for i in sorted(selected):
            pose=d['public_pose'][i];lo=max(0,i-20)
            delta=pose[:2]-d['public_pose'][lo,:2]
            trace.append(dict(frame=i,expert=bool(d['expert'][i]),valid=bool(d['valid'][i]),phase=int(d['phase'][i]),
                action=d['actions'][i].tolist(),previous=d['previous_actions'][i].tolist(),public_pose=pose.astype(float).tolist(),
                goal=d['goal_coordinates'][i].astype(float).tolist(),goal_revision=int(d['goal_revision'][i]),
                public_goal_features=d['goals'][i].astype(float).tolist(),last_second_visible_delta=delta.astype(float).tolist(),
                last_second_move_windows=int((d['actions'][lo:i,0]!=0).sum()),
                selected_false_positive=i in wanted[e['id']],
                distance_to_return_target=float(np.linalg.norm(pose[:2]-return_info['plan']['target'])) if return_info else None))
        rows.append(dict(episode=e['id'],group=e['group_id'],family=e['family'],sha256=e['sha256'],
            backward_frames=positive.tolist(),return_info=return_info,trace=trace))
        picture_indices=(list(positive[:1])+[int(positive[-1])+2,int(positive[-1])+5]) if len(positive) else sorted(wanted[e['id']])[:2]
        for i in picture_indices:
            if not 0<=i<n:continue
            card=Image.new('RGB',(400,200),(18,24,31));card.paste(Image.fromarray(d['rgb'][i]),(0,45))
            card.paste(Image.fromarray(d['minimap'][i]).resize((112,112)),(284,45));draw=ImageDraw.Draw(card)
            draw.text((4,3),e['id'][-52:],fill='white');draw.text((4,19),f"f={i} action={d['actions'][i,:4].tolist()} expert={bool(d['expert'][i])}",fill='white')
            pictures.append(card)
    sheet=Image.new('RGB',(1200,200*((len(pictures)+2)//3)),(10,14,19))
    for j,card in enumerate(pictures):sheet.paste(card,((j%3)*400,(j//3)*200))
    sheet.save(a.output/'boundary-contact.png')
    atomic_json(a.output/'result.json',dict(status='complete',policy_updates=0,diagnostic_classifier_updates=0,engine_episodes=0,
        manifest_sha256=file_sha(manifest),precision_report_sha256=file_sha(report),episodes=rows,
        screenshot_sha256=file_sha(a.output/'boundary-contact.png'),seconds=time.monotonic()-start,
        limitation='Offline existing train only; selected diagnostic truth/teacher plan never becomes actor input; labels unchanged.'))
    print(json.dumps(dict(status='complete',episodes=len(rows),seconds=time.monotonic()-start)))


if __name__=='__main__':main()
