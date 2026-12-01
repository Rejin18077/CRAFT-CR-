#!/usr/bin/env python3
"""Preflight manifest structure and split integrity; never reads test pixels."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path

def validate(manifest,require_training_masks=False,require_test=True):
    path=Path(manifest)
    if not path.is_file():raise FileNotFoundError(f'No manifest at {path}. Prepare original TIFFs and a verified ROI split first.')
    with path.open(newline='') as f:
        reader=csv.DictReader(f);columns=set(reader.fieldnames or []);required={'id','roi','season','split','s1','cloudy','clear'}
        if not required<=columns:raise ValueError(f'Missing manifest columns: {sorted(required-columns)}')
        rows=list(reader)
    if not rows:raise ValueError('Manifest is empty')
    splits=Counter();rois={};ids=set();missing=[]
    for r in rows:
        if r['split'] not in ('train','val','test'):raise ValueError('Invalid split')
        if not r['roi'].strip() or not r['id'].strip():raise ValueError('Empty ROI or sample ID')
        if r['id'] in ids:raise ValueError(f"Duplicate sample ID: {r['id']}")
        ids.add(r['id']);roi=r['roi'];part=r['split'];splits[part]+=1
        if roi in rois and rois[roi]!=part:raise ValueError(f'ROI crosses splits: {roi}')
        rois[roi]=part
        for key in ('s1','cloudy','clear'):
            if not Path(r[key]).is_file():missing.append((r['id'],key,r[key]))
        if require_training_masks and part=='train' and (not r.get('training_mask') or not r.get('training_mask_provenance') or not Path(r['training_mask']).is_file()):raise ValueError(f"Missing documented training mask: {r['id']}")
    if missing:raise FileNotFoundError(f'{len(missing)} missing paths; first: {missing[0]}')
    for split in ('train','val')+ (('test',) if require_test else ()):
        if not splits[split]:raise ValueError(f'No {split} rows')
    return {'manifest':str(path.resolve()),'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'samples':dict(splits),'roi_counts':{s:sum(v==s for v in rois.values()) for s in splits},'warning':'Manifest checks cannot verify official split membership, geographic independence, sensor band order, georegistration or nodata metadata; confirm against authoritative sources and original TIFFs.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--require-training-masks',action='store_true');p.add_argument('--allow-no-test',action='store_true');a=p.parse_args()
    print(json.dumps(validate(a.manifest,a.require_training_masks,not a.allow_no_test),indent=2))
if __name__=='__main__':main()
