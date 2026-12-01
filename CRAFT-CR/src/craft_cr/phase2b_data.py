"""Shared, scene-disjoint mirror dataset; file hashes and prior-use integrity guards."""
import csv,hashlib,json,re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .preprocessing import normalize_s1,normalize_s2
ID=re.compile(r'^(spring|summer|fall|winter)_(\d+)_(p\d+)$')
REQUIRED={'sample_id','scene_group','season','split','path','sha256','content_sha256','status','source_revision'}
REV='67cc2d43724a15167c050dd3060ede0e52d71e55'

def verify_manifest_freeze(paths,freeze_path,prior_use_inventory=None):
    with Path(freeze_path).open() as f:freeze=json.load(f)
    if freeze.get('status')!='candidate_hash_frozen_geographic_and_source_unverified':raise ValueError('Unexpected manifest freeze status')
    for split,path in paths.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=freeze['manifest_sha256'].get(split):raise ValueError(f'Frozen {split} manifest checksum mismatch')
    if prior_use_inventory is not None and hashlib.sha256(Path(prior_use_inventory).read_bytes()).hexdigest()!=freeze['prior_inventory_sha256']:raise ValueError('Frozen prior-use inventory checksum mismatch')

def read_manifest(path,split):
    path=Path(path).resolve()
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        if not REQUIRED.issubset(reader.fieldnames or []):raise ValueError(f'{path}: missing required columns')
        rows=list(reader)
    for row in rows:
        match=ID.fullmatch(row['sample_id'])
        if not match:raise ValueError(f"Invalid sample ID: {row['sample_id']}")
        season,scene,_=match.groups()
        if row['season']!=season or row['scene_group']!=f'{season}:{scene}' or row['split']!=split:raise ValueError(f"Identity/split mismatch: {row['sample_id']}")
        p=Path(row['path']);p=p if p.is_absolute() else path.parent/p
        row['path']=str(p.resolve())
        if p.stem!=row['sample_id']:raise ValueError(f"Path/identity mismatch: {row['sample_id']}")
        if row['source_revision']!=REV:raise ValueError(f"Unpinned source: {row['sample_id']}")
        if not re.fullmatch(r'[a-f0-9]{64}',row['sha256']):raise ValueError(f"Invalid checksum: {row['sample_id']}")
        if not re.fullmatch(r'[a-f0-9]{64}',row['content_sha256']):raise ValueError(f"Invalid content checksum: {row['sample_id']}")
    return rows

def validate_manifests(paths,expected_counts=None,require_complete=True,check_files=True,prior_use_inventory=None):
    parts={split:read_manifest(paths[split],split) for split in ('train','val','test')};ids=set();scenes={};hashes={};contents={}
    for split,rows in parts.items():
        if expected_counts is not None and len(rows)!=expected_counts[split]:raise ValueError(f'{split}: expected {expected_counts[split]} samples; found {len(rows)}; draft is incomplete')
        for row in rows:
            sid=row['sample_id'];scene=row['scene_group']
            if sid in ids:raise ValueError(f'Duplicate sample ID: {sid}')
            ids.add(sid)
            if scene in scenes and scenes[scene]!=split:raise ValueError(f'Scene group across splits: {scene}')
            scenes[scene]=split
            if row['sha256'] in hashes:raise ValueError(f"Duplicate file hash: {sid} and {hashes[row['sha256']]}")
            hashes[row['sha256']]=sid
            if row['content_sha256'] in contents:raise ValueError(f"Duplicate array content: {sid} and {contents[row['content_sha256']]}")
            contents[row['content_sha256']]=sid
            if require_complete and row['status']!='candidate_complete_unverified':raise ValueError(f'{split}: data still marked as draft/not complete')
            path=Path(row['path'])
            if check_files and not path.is_file():raise FileNotFoundError(path)
    if prior_use_inventory is not None:
        with Path(prior_use_inventory).open(newline='') as f:prior=list(csv.DictReader(f))
        prior_ids={r['sample_id'] for r in prior};prior_scenes={r['scene_group'] for r in prior}
        for row in parts['test']:
            if row['sample_id'] in prior_ids or row['scene_group'] in prior_scenes:raise ValueError(f"Test scene/sample appears in prior-use inventory: {row['sample_id']}")
    return parts

class Phase2BMirrorDataset(Dataset):
    def __init__(self,paths,split,expected_counts,seed=42,augment=False,prior_use_inventory=None):
        self.rows=validate_manifests(paths,expected_counts,prior_use_inventory=prior_use_inventory)[split];self.seed=int(seed);self.augment=bool(augment)
        if self.augment and split!='train':raise ValueError('Augmentation is training-only')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i];path=Path(row['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError(f"Checksum mismatch: {row['sample_id']}")
        with np.load(path,allow_pickle=False) as d:
            try:
                arrays=[np.asarray(d[k]) for k in ('sar','cloudy','target')]
                if [x.dtype for x in arrays]!=[np.dtype('float32'),np.dtype('int16'),np.dtype('int16')]:raise ValueError(f"Unexpected stored dtypes: {row['sample_id']}")
                fingerprint=hashlib.sha256()
                for key,x in zip(('sar','cloudy','target'),arrays):
                    fingerprint.update(key.encode());fingerprint.update(str(x.dtype).encode());fingerprint.update(x.tobytes(order='C'))
                if fingerprint.hexdigest()!=row['content_sha256']:raise ValueError(f"Content checksum mismatch: {row['sample_id']}")
                s,o,t=[np.asarray(x,dtype=np.float32) for x in arrays]
            except KeyError as e:raise ValueError(f'Missing modality in {path}') from e
        if s.shape!=(2,256,256) or o.shape!=(13,256,256) or t.shape!=(13,256,256):raise ValueError(f"Invalid band count/shape: {row['sample_id']}")
        inp=np.isfinite(s).all(0)&np.isfinite(o).all(0);valid=inp&np.isfinite(t).all(0)
        s,o,t=[torch.from_numpy(np.nan_to_num(x,nan=0,posinf=0,neginf=0).copy()) for x in (s,o,t)]
        result={'s1_sar':normalize_s1(s),'s2_cloudy':normalize_s2(o),'s2_clear':normalize_s2(t),'input_valid_mask':torch.from_numpy(inp[None].astype('float32')),'valid_mask':torch.from_numpy(valid[None].astype('float32')),'sample_id':row['sample_id'],'roi':row['scene_group']}
        if self.augment:
            key=hashlib.sha256(f"{self.seed}:{row['sample_id']}".encode()).digest();rng=np.random.default_rng(int.from_bytes(key[:8],'big'));flip_x,flip_y,k=int(rng.integers(2)),int(rng.integers(2)),int(rng.integers(4))
            for field in ('s1_sar','s2_cloudy','s2_clear','input_valid_mask','valid_mask'):
                x=result[field]
                if flip_x:x=x.flip(-1)
                if flip_y:x=x.flip(-2)
                result[field]=torch.rot90(x,k,(-2,-1)).contiguous()
        return result
