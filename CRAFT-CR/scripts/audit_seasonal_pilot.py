#!/usr/bin/env python3
import csv,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np

root=Path('data/seasonal_pilot')
with (root/'manifest.csv').open(newline='') as f: rows=list(csv.DictReader(f))
seen={}; summary=Counter(); stats={'sar':{'min':float('inf'),'max':float('-inf')},'cloudy':{'min':float('inf'),'max':float('-inf')},'target':{'min':float('inf'),'max':float('-inf')}}; hashes={}
for row in rows:
    if row['roi'] in seen and seen[row['roi']]!=row['split']:raise ValueError('scene split leakage')
    seen[row['roi']]=row['split']; path=Path(row['path']);hashes[row['id']]=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as record:
        for k,ch in [('sar',2),('cloudy',13),('target',13)]:
            x=record[k]
            if x.shape!=(ch,256,256):raise ValueError(f'{path}: {k} bad shape {x.shape}')
            if not np.isfinite(x).all():raise ValueError(f'{path}: {k} nonfinite')
            stats[k]['min']=min(stats[k]['min'],float(x.min()));stats[k]['max']=max(stats[k]['max'],float(x.max()))
    summary[f"{row['split']}:{row['season']}"]+=1
out={'counts':dict(summary),'scene_count':len(seen),'raw_ranges':stats,'sample_sha256':hashes,'caveats':'No original CRS/transform or nodata metadata; finite values do not prove registration or physical validity. Coverage and cross-scene geographic independence unverified.'}
Path('outputs/seasonal_pilot').mkdir(parents=True,exist_ok=True)
Path('outputs/seasonal_pilot/data_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='sample_sha256'},indent=2))
