#!/usr/bin/env python3
"""Create a small, scene-balanced subset from revision-pinned public Parquet files."""
import ast,csv,hashlib,json,re,threading,urllib.request
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import fsspec,numpy as np,pyarrow.parquet as pq

ROOT=Path('data/seasonal_pilot')
REV='67cc2d43724a15167c050dd3060ede0e52d71e55'
SOURCES={'train':{'spring':[1,6],'summer':[4,7],'fall':[1,3],'winter':[8,21]},'val':{'spring':[8],'summer':[11],'fall':[4],'winter':[25]}}
PREFIX={'spring':'ROIs1158','summer':'ROIs1868','fall':'ROIs1970','winter':'ROIs2017'}

def upstream_splits():
    tree=ast.parse(Path('external/UnCRtainTS/data/dataLoader.py').read_text())
    found={}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1: continue
        t=node.targets[0]
        if not isinstance(t,ast.Subscript) or not isinstance(t.value,ast.Attribute) or t.value.attr!='splits': continue
        if not isinstance(t.slice,ast.Constant) or t.slice.value not in ('train','val','test'): continue
        try: data=ast.literal_eval(node.value)
        except (ValueError,TypeError): continue
        if isinstance(data,list) and data and str(data[0]).startswith('ROIs'): found[t.slice.value]=set(data)
    if not all(x in found for x in ('train','val','test')): raise RuntimeError('Could not read author split lists')
    return found

def get_scene(item):
    split,season,scene=item
    path=f'{season}/scene_{scene}.parquet'
    existing=sorted((ROOT/'samples').glob(f'{season}_{scene}_p*.npz'))
    expected=8 if split=='train' else 4
    if len(existing)==expected:
        try:
            for file in existing:
                with np.load(file,allow_pickle=False) as arrays:
                    if arrays['sar'].shape!=(2,256,256) or any(arrays[k].shape!=(13,256,256) for k in ('cloudy','target')): raise ValueError('cached shape')
        except Exception:
            existing=[]
    if len(existing)==expected:
        print(f'{split} {season} scene {scene}: reusing {len(existing)} shape-checked local files',flush=True)
        return [{'id':x.stem,'roi':f'{season}:{scene}','season':season,'scene':scene,'split':split,'path':str(x.resolve()),'source_file':path} for x in existing]
    url=f'https://huggingface.co/datasets/Hermanni/sen12mscr/resolve/{REV}/{path}'
    with fsspec.open(url,'rb',block_size=1024*1024,cache_type='readahead') as f:
        parquet=pq.ParquetFile(f); count=4 if split=='train' else 2; rows=[]
        for group in dict.fromkeys((0,parquet.num_row_groups-1)):
            table=parquet.read_row_group(group)
            indices=np.linspace(0,len(table)-1,count,dtype=int)
            rows.extend(table.take(indices).to_pylist())
    results=[]
    for row in rows:
        arrays={}
        for name,dtype,shape in [('sar',np.float32,row['sar_shape']),('cloudy',np.int16,row['opt_shape']),('target',np.int16,row['opt_shape'])]:
            arr=np.frombuffer(row[name],dtype=dtype).reshape(shape)
            if arr.shape[:2]!=(256,256): raise ValueError(f'unexpected shape {arr.shape}')
            arrays[name]=arr.transpose(2,0,1).copy()
        if arrays['sar'].shape[0]!=2 or any(arrays[x].shape[0]!=13 for x in ('cloudy','target')): raise ValueError('channel count')
        if str(row['season'])!=season or int(row['scene'])!=scene: raise ValueError('scene mismatch')
        sample_id=f"{season}_{scene}_{row['patch']}"; dest=ROOT/'samples'/f'{sample_id}.npz'
        np.savez_compressed(dest,**arrays)
        results.append({'id':sample_id,'roi':f'{season}:{scene}','season':season,'scene':scene,'split':split,'path':str(dest.resolve()),'source_file':path})
    print(f'{split} {season} scene {scene}: {len(results)} patches',flush=True)
    return results

def main():
    ROOT.joinpath('samples').mkdir(parents=True,exist_ok=True); splits=upstream_splits(); items=[]
    for split,seasons in SOURCES.items():
        for season,scenes in seasons.items():
            for scene in scenes:
                key=f'{PREFIX[season]}_{season}_s1/s1_{scene}'
                if key not in splits['train']: raise ValueError(f'{key} not in author train split')
                if any(key in splits[other] for other in ('val','test')): raise ValueError(f'{key} occurs in author hold-out split')
                items.append((split,season,scene))
    results=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(get_scene,i) for i in items]): results.extend(future.result())
    results.sort(key=lambda x:(x['split'],x['season'],x['scene'],x['id']))
    if len({r['id'] for r in results})!=len(results): raise ValueError('duplicate sample IDs')
    with (ROOT/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    provenance={'dataset':'https://huggingface.co/datasets/Hermanni/sen12mscr','revision':REV,'original_split_source':'https://github.com/PatrickTUM/UnCRtainTS/blob/main/data/dataLoader.py','validation_policy':'Reserved from original author training split; author validation and test remain untouched','sampling':'4 train or 2 validation samples from each of the first and last parquet row groups per selected scene, equally spaced in each row group','counts':{split:sum(r['split']==split for r in results) for split in SOURCES},'scenes':SOURCES,'warning':'Scene membership checked against author training list; validation reserved from that list. Original rasters/CRS unavailable, so grid alignment, invalid masks, exact mirror-to-original correspondence and geographical overlap across different scene IDs remain unverified. This is a deliberately small subset; no coverage balance assumed.'}
    (ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2)); print(json.dumps(provenance,indent=2))
if __name__=='__main__':main()
