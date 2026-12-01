#!/usr/bin/env python3
"""Index SEN12MS-CR by filename identity with an explicitly supplied ROI split."""
import argparse,collections,csv,hashlib,json,random,re
from pathlib import Path
PATTERN=re.compile(r'^(ROIs\d+_(?:spring|summer|fall|winter))_(s1|s2_cloudy|s2)_(\d+)_p(\d+)\.tif$',re.I)
SEASON_PREFIX={'spring':'ROIs1158_spring','summer':'ROIs1868_summer','fall':'ROIs1970_fall','winter':'ROIs2017_winter'}

def prepare(root,split_file,output,seed=42,val_fraction=.1,max_per_train_roi=None):
    if not 0<val_fraction<1: raise ValueError('validation fraction must lie between zero and one')
    with open(split_file,newline='') as f:
        split_rows=list(csv.DictReader(f))
    assignment={}; geographic_splits={}
    for r in split_rows:
        season=r['season'].strip()
        season=SEASON_PREFIX.get(season.lower(),season)
        if season not in SEASON_PREFIX.values(): raise ValueError(f'unknown season: {season}')
        key=(season,str(int(r['scene_id'])))
        if key in assignment: raise ValueError(f'duplicate ROI in split file: {key}')
        if r['split'] not in ('train','test'): raise ValueError('split must be train or test; validation comes from train')
        roi=r.get('roi','').strip()
        if not roi: raise ValueError('split file must supply a verified geographic roi identifier')
        if roi in geographic_splits and geographic_splits[roi]!=r['split']: raise ValueError(f'geographic ROI {roi} crosses train/test')
        geographic_splits[roi]=r['split']; assignment[key]=(r['split'],roi)
    train_rois=sorted(roi for roi,part in geographic_splits.items() if part=='train')
    if len(train_rois)<2: raise ValueError('at least two train ROIs required for disjoint validation')
    random.Random(seed).shuffle(train_rois); val=set(train_rois[:max(1,min(len(train_rois)-1,round(len(train_rois)*val_fraction)))])
    seen={}
    for path in sorted(Path(root).rglob('*.tif')):
        match=PATTERN.match(path.name)
        if not match: continue
        season,modality,scene,patch=match.groups(); scene=str(int(scene)); patch=str(int(patch)); key=(season,scene,patch)
        if key[:2] not in assignment: raise ValueError(f'ROI {key[:2]} absent from supplied split file')
        if modality in seen.setdefault(key,{}): raise ValueError(f'duplicate {modality} for {key}')
        seen[key][modality]=str(path.resolve())
    if not seen: raise ValueError('no matching SEN12MS-CR TIFFs found; check layout')
    rows=[]
    for key,paths in sorted(seen.items()):
        if set(paths)!={'s1','s2','s2_cloudy'}: raise ValueError(f'incomplete triplet {key}: {sorted(paths)}')
        season,scene,patch=key; part,roi=assignment[key[:2]]; split='val' if roi in val else part
        rows.append(dict(id=f'{season}_{scene}_p{patch}',roi=roi,season=season,split=split,s1=paths['s1'],cloudy=paths['s2_cloudy'],clear=paths['s2']))
    full_counts=dict(collections.Counter(r['split'] for r in rows))
    if max_per_train_roi is not None:
        if max_per_train_roi<1: raise ValueError('max-per-train-roi must be positive')
        groups=collections.defaultdict(list)
        for r in rows:
            if r['split']=='train': groups[r['roi']].append(r)
        rng=random.Random(seed); selected=set()
        for roi,items in sorted(groups.items()):
            for r in rng.sample(items,min(max_per_train_roi,len(items))): selected.add(r['id'])
        rows=[r for r in rows if r['split']!='train' or r['id'] in selected]
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report={'seed':seed,'val_fraction':val_fraction,'source_split_file':str(Path(split_file).resolve()),'split_sha256':hashlib.sha256(Path(split_file).read_bytes()).hexdigest(),'counts':dict(collections.Counter(r['split'] for r in rows)),'available_counts':full_counts,'max_per_train_roi':max_per_train_roi,'coverage_balance':'not evaluated: independent coverage metadata required','roi_counts':{s:len({r['roi'] for r in rows if r['split']==s}) for s in ('train','val','test')},'warning':'User must verify supplied ROI split file matches the intended official release; no split equivalence is assumed.'}
    output.with_suffix('.json').write_text(json.dumps(report,indent=2)); return report

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--roi-splits',required=True,help='CSV columns season,scene_id,roi,split (train/test), verified geographic ROI and official split'); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=42); p.add_argument('--val-fraction',type=float,default=.1); p.add_argument('--max-per-train-roi',type=int); a=p.parse_args(); print(json.dumps(prepare(a.root,a.roi_splits,a.output,a.seed,a.val_fraction,a.max_per_train_roi),indent=2))
if __name__=='__main__': main()
