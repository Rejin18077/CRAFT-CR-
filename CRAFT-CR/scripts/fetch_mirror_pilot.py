#!/usr/bin/env python3
"""Fetch a small, explicitly unverified subset from the public dataset viewer."""
import base64,csv,json,urllib.parse,urllib.request,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT=Path('data/mirror_pilot')
REQUESTS=[('train',0),('train',600),('train',1200),('validation',0)]

def fetch(item):
    split,offset=item
    query=urllib.parse.urlencode({'dataset':'Hermanni/sen12mscr','config':'default','split':split,'offset':offset,'length':1})
    request=urllib.request.Request('https://datasets-server.huggingface.co/rows?'+query,headers={'User-Agent':'curl/8.0'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request,timeout=120) as response: payload=json.load(response)
            break
        except Exception:
            if attempt==3: raise
            time.sleep(2*(attempt+1))
    row=payload['rows'][0]['row']
    arrays={}
    for name,dtype,shape in [('sar',np.float32,row['sar_shape']),('cloudy',np.int16,row['opt_shape']),('target',np.int16,row['opt_shape'])]:
        values=np.frombuffer(base64.b64decode(row[name]),dtype=dtype).reshape(shape)
        if values.ndim!=3 or values.shape[:2]!=(256,256): raise ValueError(f'unexpected HWC shape {name}: {values.shape}')
        arrays[name]=values.transpose(2,0,1).copy()
    if arrays['sar'].shape[0]!=2 or arrays['cloudy'].shape[0]!=13 or arrays['target'].shape[0]!=13: raise ValueError('wrong channel count')
    sample_id=f"{row['season']}_{row['scene']}_{row['patch']}"; dest=ROOT/'samples'/f'{sample_id}.npz'; dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,**arrays)
    return {'id':sample_id,'roi':f"{row['season']}:{row['scene']}",'season':row['season'],'scene':row['scene'],'split':'val' if split=='validation' else split,'path':str(dest.resolve()),'source_offset':offset}

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen('https://huggingface.co/api/datasets/Hermanni/sen12mscr',timeout=30) as response: revision=json.load(response)['sha']
    with ThreadPoolExecutor(max_workers=3) as pool: rows=list(pool.map(fetch,REQUESTS))
    train={r['roi'] for r in rows if r['split']=='train'}; val={r['roi'] for r in rows if r['split']=='val'}
    if train & val: raise ValueError('scene identifiers overlap train/validation')
    with (ROOT/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    (ROOT/'provenance.json').write_text(json.dumps({'dataset':'https://huggingface.co/datasets/Hermanni/sen12mscr','mirror_revision_at_fetch':revision,'viewer_endpoint':'https://datasets-server.huggingface.co/rows','caveat':'Viewer response is not revision-pinned; verify data against revision and official release. Sample grouping and official split equivalence not verified; TIFF CRS and registration metadata absent. This subset is not benchmark representative.','license':'CC BY 4.0 per mirror card','requests':REQUESTS},indent=2))
    print(json.dumps(rows,indent=2))
if __name__=='__main__': main()
