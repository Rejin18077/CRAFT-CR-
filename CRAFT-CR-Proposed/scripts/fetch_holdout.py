#!/usr/bin/env python3
"""Fetch revision-pinned, author-train scene samples reserved as new holdout.

The source mirror lacks original CRS/nodata metadata. Scene identity is checked
against the dataset authors' published scene lists, not geometric overlap.
"""
import ast,csv,json,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import fsspec,numpy as np,pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT.parent/'CRAFT-CR'
REV='67cc2d43724a15167c050dd3060ede0e52d71e55'
SOURCES={'spring':15,'summer':15,'fall':6,'winter':42}
PREFIX={'spring':'ROIs1158','summer':'ROIs1868','fall':'ROIs1970','winter':'ROIs2017'}
DEST=ROOT/'data/expanded_validation'

def author_splits():
    file=PREV/'external/UnCRtainTS/data/dataLoader.py'; tree=ast.parse(file.read_text()); found={}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1: continue
        t=node.targets[0]
        if not isinstance(t,ast.Subscript) or not isinstance(t.value,ast.Attribute) or t.value.attr!='splits':continue
        if not isinstance(t.slice,ast.Constant) or t.slice.value not in ('train','val','test'):continue
        try: data=ast.literal_eval(node.value)
        except (ValueError,TypeError):continue
        if isinstance(data,list) and data and str(data[0]).startswith('ROIs'):found[t.slice.value]=set(data)
    if len(found)!=3:raise ValueError('Could not audit author scene lists')
    return found

def fetch(item):
    season,scene=item;path=f'{season}/scene_{scene}.parquet';url=f'https://huggingface.co/datasets/Hermanni/sen12mscr/resolve/{REV}/{path}'
    output=[]
    with fsspec.open(url,'rb',block_size=1024*1024,cache_type='readahead') as f:
        p=pq.ParquetFile(f)
        for group in dict.fromkeys((0,p.num_row_groups-1)):
            t=p.read_row_group(group)
            for row in t.take(np.linspace(0,len(t)-1,4,dtype=int)).to_pylist():
                if row['season']!=season or int(row['scene'])!=scene:raise ValueError('scene mismatch')
                arrays={}
                for name,dtype,shape in [('sar',np.float32,row['sar_shape']),('cloudy',np.int16,row['opt_shape']),('target',np.int16,row['opt_shape'])]:
                    arr=np.frombuffer(row[name],dtype=dtype).reshape(shape)
                    if arr.shape[:2]!=(256,256):raise ValueError(f'bad shape {arr.shape}')
                    arrays[name]=arr.transpose(2,0,1).copy()
                if arrays['sar'].shape!=(2,256,256) or any(arrays[k].shape!=(13,256,256) for k in ('cloudy','target')):raise ValueError('bad channel count')
                if any(not np.isfinite(v).all() for v in arrays.values()):raise ValueError('nonfinite input')
                sid=f"{season}_{scene}_{row['patch']}"; out=DEST/'samples'/f'{sid}.npz';np.savez_compressed(out,**arrays)
                output.append({'id':sid,'roi':f'{season}:{scene}','season':season,'split':'holdout','cohort':'new_scene_holdout','path':str(out.resolve()),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()})
    print(f'Fetched {len(output)} samples: {season} scene {scene}',flush=True)
    return output

def main():
    DEST.joinpath('samples').mkdir(parents=True,exist_ok=True);split=author_splits()
    old=PREV/'data/seasonal_pilot/manifest.csv'
    with old.open(newline='') as f: original=list(csv.DictReader(f))
    seen={r['roi'] for r in original}
    for season,scene in SOURCES.items():
        key=f'{PREFIX[season]}_{season}_s1/s1_{scene}'
        if key not in split['train'] or key in split['val'] or key in split['test'] or f'{season}:{scene}' in seen:raise ValueError(f'unexpected scene split {key}')
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(fetch,x) for x in SOURCES.items()]):rows.extend(future.result())
    for r in original:
        if r['split']=='val':rows.append({'id':r['id'],'roi':r['roi'],'season':r['season'],'split':'val','cohort':'checkpoint_selection','path':r['path'],'sha256':hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()})
    rows.sort(key=lambda x:(x['cohort'],x['season'],x['id']))
    with (DEST/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    provenance={'mirror':'https://huggingface.co/datasets/Hermanni/sen12mscr','revision':REV,'author_split_source':'https://github.com/PatrickTUM/UnCRtainTS/blob/5e1f1b58e993645e765b64e10b6e9c7ff828b36f/data/dataLoader.py','new_scenes':SOURCES,'counts':{'checkpoint_selection':16,'new_scene_holdout':len(rows)-16},'limitations':'Scene IDs are disjoint but geographic independence, CRS, registration, SAR metadata and valid masks are not verified. Mirror preserves neither CRS nor original nodata metadata. No untouched official validation or test split used. The 16 original validation crops selected the checkpoint; only the 32 new-scene crops were not used in its selection.'}
    (DEST/'provenance.json').write_text(json.dumps(provenance,indent=2));print(json.dumps(provenance,indent=2))
if __name__=='__main__':main()
