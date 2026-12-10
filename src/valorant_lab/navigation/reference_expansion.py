"""Explicit additive reference coverage; no expert labels or recipe bypass."""
from pathlib import Path
import hashlib
import json
import shutil
from .reference_retention import ReferenceStates

VERSION='additive-actual-reference-coverage-v1'
IDENTITY_KEYS=('id','split','sha256','strict_success','false_arrival','max_stall','frames','eligible','expert_frames')
CHANGED_KEYS={'manifest_sha256','states','reference_plan_sha256'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_certificate(c):
    if (c.get('version')!=VERSION or c.get('all_original_entries_preserved') is not True
            or c.get('expert_labels_added')!=0 or c.get('split')!='train'
            or type(c.get('old_states')) is not int or type(c.get('new_states')) is not int
            or not 0<c['old_states']<c['new_states']<=20000
            or not c.get('added_ids') or len(set(c['added_ids']))!=len(c['added_ids'])):
        raise ValueError('Invalid additive reference certificate')
    for key in ('old_manifest_sha256','new_manifest_sha256','base_sha256','parent_sha256'):
        value=c.get(key,'')
        if len(value)!=64 or any(x not in '0123456789abcdef' for x in value):
            raise ValueError('Exact reference identities required')
    if c['old_manifest_sha256']==c['new_manifest_sha256']:
        raise ValueError('Reference expansion must change coverage')


def certify(old_path,old_sha,new_path,new_sha):
    old=ReferenceStates(old_path,old_sha);new=ReferenceStates(new_path,new_sha)
    for key in ('base_sha256','parent_sha256'):
        if old.manifest[key]!=new.manifest[key]:raise ValueError('Reference base or parent changed')
    def entries(m):
        result={e['id']:{k:e[k] for k in IDENTITY_KEYS} for e in m['episodes']}
        if len(result)!=len(m['episodes']):raise ValueError('Duplicate reference episode')
        return result
    before=entries(old.manifest);after=entries(new.manifest)
    if any(after.get(k)!=v for k,v in before.items()):raise ValueError('Original reference removed or relabelled')
    c=dict(version=VERSION,old_manifest_sha256=old_sha,new_manifest_sha256=new_sha,
        base_sha256=old.manifest['base_sha256'],parent_sha256=old.manifest['parent_sha256'],
        old_states=old.count,new_states=new.count,added_ids=sorted(set(after)-set(before)),
        all_original_entries_preserved=True,expert_labels_added=0,split='train')
    validate_certificate(c)
    return c


def validate_transition(old,new,certificate):
    validate_certificate(certificate)
    if set(old)!=set(new) or any(old[k]!=new[k] for k in old if k not in CHANGED_KEYS):
        raise ValueError('Reference loss or sampling budget changed')
    for value,prefix in ((old,'old'),(new,'new')):
        if (value['manifest_sha256']!=certificate[prefix+'_manifest_sha256']
                or value['states']!=certificate[prefix+'_states']
                or value['base_sha256']!=certificate['base_sha256']):
            raise ValueError('Reference transition identities disagree')
    if new['reference_plan_sha256']==old['reference_plan_sha256']:
        raise ValueError('Expanded reference requires a new verified sample plan')


def merge(old_path,old_sha,addition_path,addition_sha,output):
    """Copy only tiny frozen features; keep original files and metadata immutable."""
    old_path,addition_path,output=map(Path,(old_path,addition_path,output))
    old=ReferenceStates(old_path,old_sha);addition=ReferenceStates(addition_path,addition_sha)
    if any(old.manifest[k]!=addition.manifest[k] for k in ('parent_sha256','base_sha256')):
        raise ValueError('Reference origins disagree')
    all_entries=old.manifest['episodes']+addition.manifest['episodes']
    if len(all_entries)>32 or len({e['id'] for e in all_entries})!=len(all_entries):
        raise ValueError('Duplicate or excessive reference episodes')
    output.mkdir(parents=True,exist_ok=False);entries=[]
    for origin,m in ((old_path,old.manifest),(addition_path,addition.manifest)):
        for index,e in enumerate(m['episodes']):
            dest=output/f'{len(entries):02d}.npz'
            shutil.copyfile(origin.parent/e['file'],dest)
            if sha(dest)!=e['sha256']:raise ValueError('Copied reference identity mismatch')
            entries.append({**e,'file':dest.name})
    manifest={**old.manifest,'episodes':entries,'source_manifest_sha256':[old_sha,addition_sha]}
    path=output/'reference-manifest.json';path.write_text(json.dumps(manifest,indent=2))
    certificate=certify(old_path,old_sha,path,sha(path))
    (output/'certificate.json').write_text(json.dumps(certificate,indent=2))
    return path,certificate
