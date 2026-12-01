#!/usr/bin/env python3
"""Audit local mirror files; does not assert geospatial registration or sensor metadata."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    manifest=ROOT/'data/larger_pilot/manifest.csv'
    with manifest.open(newline='') as f:rows=list(csv.DictReader(f))
    seen=set();rois={};stats=[]
    for n,r in enumerate(rows,1):
        if r['id'] in seen:raise ValueError('Duplicate sample ID')
        seen.add(r['id']);roi=r['roi'];split=r['split']
        if roi in rois and rois[roi]!=split:raise ValueError('Scene split overlap')
        rois[roi]=split;path=Path(r['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:raise ValueError(f'Checksum mismatch {path}')
        with np.load(path,allow_pickle=False) as d:
            item={'id':r['id'],'split':split,'roi':roi}
            for name,count in [('sar',2),('cloudy',13),('target',13)]:
                x=np.asarray(d[name]);
                if x.shape!=(count,256,256):raise ValueError(f'Unexpected shape {path} {name}')
                item[name+'_nonfinite']=int((~np.isfinite(x)).sum())
                if item[name+'_nonfinite']:raise ValueError(f'Nonfinite values in {path}')
                item[name+'_min']=float(x.min());item[name+'_max']=float(x.max())
            stats.append(item)
        if n%32==0 or n==len(rows):print(f'Audited {n}/{len(rows)} patches',flush=True)
    out=ROOT/'reports/larger_pilot_audit.csv'
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
    counts=Counter((r['split'],r['season']) for r in rows)
    result={'samples':len(rows),'by_split_and_season':{f'{k[0]}:{k[1]}':v for k,v in sorted(counts.items())},'scene_counts':dict(Counter(rois.values())),'scene_ids_disjoint':True,'sha256_shape_finite':'pass','not_verified':['original GeoTIFF correspondence','CRS and grid alignment','subpixel registration','geographic overlap across scene IDs','nodata masks','band order','SAR units'],'warning':'Shapes and finite values do not establish physical validity or registration.'}
    (ROOT/'reports/larger_pilot_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
