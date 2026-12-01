#!/usr/bin/env python3
"""Build a pinned scene-separated exploratory subset; no model training."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from fetch_holdout import author_splits, PREFIX, REV
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'data/larger_pilot'
# New author-training scenes only; previous validation and explored holdout scenes excluded.
SCENES={'train':{'spring':9,'summer':25,'fall':11,'winter':47},'val':{'spring':21,'summer':27,'fall':14,'winter':49}}

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--limit-scenes',type=int,default=0,help='Optional preflight only; does not create a training manifest unless all scenes are ready');args=p.parse_args()
    import fsspec,pyarrow.parquet as pq
    official=author_splits();old=list(csv.DictReader((ROOT/'data/training_manifest.csv').open()));explored=list(csv.DictReader((ROOT/'data/expanded_validation/manifest.csv').open()))
    seen={r['roi'] for r in old+explored};dest=DEST/'samples';dest.mkdir(parents=True,exist_ok=True)
    items=[(split,season,scene) for split,seasons in SCENES.items() for season,scene in seasons.items()]
    for split,season,scene in items:
        key=f'{PREFIX[season]}_{season}_s1/s1_{scene}'
        if key not in official['train'] or any(key in official[k] for k in ('val','test')) or f'{season}:{scene}' in seen:raise ValueError(f'Split contamination: {key}')
    results=[]
    for split,season,scene in (items[:args.limit_scenes] if args.limit_scenes else items):
        receipt=DEST/f'{season}_{scene}_receipt.json'
        if receipt.exists():
            rows=json.loads(receipt.read_text())
            if all(Path(r['path']).is_file() and hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256'] for r in rows):
                print(f'Reusing {len(rows)} checked samples from {season}:{scene}',flush=True);results.extend(rows);continue
            raise ValueError(f'Cached sample checksum failed: {receipt}')
        url=f'https://huggingface.co/datasets/Hermanni/sen12mscr/resolve/{REV}/{season}/scene_{scene}.parquet'
        print(f'Fetching {split} {season}:{scene}; first/last row groups (may take several minutes)',flush=True)
        rows=[]
        with fsspec.open(url,'rb',block_size=1024*1024,cache_type='readahead') as file:
            parquet=pq.ParquetFile(file)
            for group in dict.fromkeys((0,parquet.num_row_groups-1)):
                table=parquet.read_row_group(group)
                for source in table.take(np.unique(np.linspace(0,len(table)-1,min(8,len(table)),dtype=int))).to_pylist():
                    if source['season']!=season or int(source['scene'])!=scene:raise ValueError('Unexpected source scene')
                    arrays={}
                    for name,dtype,shape in [('sar',np.float32,source['sar_shape']),('cloudy',np.int16,source['opt_shape']),('target',np.int16,source['opt_shape'])]:
                        arr=np.frombuffer(source[name],dtype=dtype).reshape(shape).transpose(2,0,1).copy()
                        if arr.shape!=((2 if name=='sar' else 13),256,256) or not np.isfinite(arr).all():raise ValueError('Invalid sample')
                        arrays[name]=arr
                    sid=f"{season}_{scene}_{source['patch']}";path=dest/(sid+'.npz')
                    if path.exists():
                        with np.load(path,allow_pickle=False) as cached:
                            if any(k not in cached or not np.array_equal(cached[k],v) for k,v in arrays.items()):
                                raise ValueError(f'Existing sample differs from pinned source: {path}')
                    else:
                        np.savez_compressed(path,**arrays)
                    rows.append(dict(id=sid,roi=f'{season}:{scene}',split=split,season=season,path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source=url))
        if not rows or len({r['id'] for r in rows})!=len(rows):raise ValueError(f'Empty or duplicate IDs in {season}:{scene}')
        receipt.write_text(json.dumps(rows,indent=2));results.extend(rows);print(f'Saved {len(rows)} samples from {season}:{scene}',flush=True)
    if args.limit_scenes:
        print('Preflight only: no combined manifest was created.',flush=True);return
    for row in old:
        if row['split']=='train':
            path=Path(row['path']);results.append(dict(id=path.stem,roi=row['roi'],split='train',season=row['roi'].split(':')[0],path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source='existing seasonal pilot'))
    if len({r['id'] for r in results})!=len(results):raise ValueError('Duplicate IDs')
    by_roi={}
    for r in results:
        if r['roi'] in by_roi and by_roi[r['roi']]!=r['split']:raise ValueError('ROI overlaps splits')
        by_roi[r['roi']]=r['split']
    results.sort(key=lambda r:(r['split'],r['season'],r['roi'],r['id']));write_csv(DEST/'manifest.csv',results)
    validation=[dict(r,cohort='checkpoint_selection') for r in results if r['split']=='val']
    write_csv(DEST/'validation_manifest.csv',validation)
    metadata={'revision':REV,'sources':SCENES,'sampling':'Up to 8 evenly spaced rows from each of first and last parquet row groups per new scene; 64 existing pilot training samples included. Sampling is not statistically representative.','counts':{s:sum(r['split']==s for r in results) for s in ('train','val')},'warning':'Author training scene IDs disjoint; geospatial independence and original GeoTIFF alignment, band order, SAR units and nodata not independently verified. New validation has not been used to select pilot checkpoints; original official val/test untouched. Mirror only, no full dataset claims.'}
    (DEST/'provenance.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2),flush=True)
if __name__=='__main__':main()
