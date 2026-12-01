#!/usr/bin/env python3
"""Compare downloaded original GeoTIFF triplets with the mirror arrays."""
import argparse,csv,re,sys
from pathlib import Path
import numpy as np
import rasterio

ROOT=Path(__file__).resolve().parents[1]
PREFIX={'spring':'ROIs1158','summer':'ROIs1868','fall':'ROIs1970','winter':'ROIs2017'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-root',required=True,help='Directory containing extracted original SEN12MS-CR TIFF patches')
    args=p.parse_args(); original=Path(args.original_root)
    if not original.is_dir():raise SystemExit(f'Original data directory not found: {original}')
    with (ROOT/'outputs/c3_followup/saved_pilot/per_sample.csv').open(newline='') as f:
        cases=[x for x in csv.DictReader(f) if x['cohort']=='new_scene_holdout' and float(x['mae'])>float(x['input_mae'])]
    with (ROOT/'data/expanded_validation/manifest.csv').open(newline='') as f:
        manifest={x['id']:x for x in csv.DictReader(f)}
    paths={}
    for f in original.rglob('*.tif'):
        if f.name in paths:raise ValueError(f'Duplicate GeoTIFF basename: {f.name}')
        paths[f.name]=f
    rows=[]
    for case in cases:
        sid=case['sample_id']; m=re.fullmatch(r'(spring|summer|fall|winter)_(\d+)_(p\d+)',sid)
        if not m:raise ValueError(f'Unexpected sample ID: {sid}')
        season,scene,patch=m.groups();stem=f'{PREFIX[season]}_{season}'
        names=[f'{stem}_s1_{scene}_{patch}.tif',f'{stem}_s2_cloudy_{scene}_{patch}.tif',f'{stem}_s2_{scene}_{patch}.tif']
        missing=[n for n in names if n not in paths]
        if missing:
            rows.append({'sample_id':sid,'status':'missing originals','crs':'','same_grid':'','nodata_pixels':'','max_s1_difference':'','max_cloudy_difference':'','max_clear_difference':'','detail':', '.join(missing)});continue
        grids=[];arrays=[];invalid=[]
        for name,count in zip(names,(2,13,13)):
            with rasterio.open(paths[name]) as ds:
                if ds.count!=count:raise ValueError(f'{name}: expected {count} bands')
                grids.append((str(ds.crs) if ds.crs else None,tuple(ds.transform),ds.width,ds.height))
                arrays.append(ds.read().astype('float32'));invalid.append((ds.read_masks()==0).any(axis=0))
        if any(x.shape[-2:]!=(256,256) for x in arrays):raise ValueError(f'{sid}: original patch is not 256x256')
        with np.load(manifest[sid]['path'],allow_pickle=False) as mirror:
            src=[mirror['sar'],mirror['cloudy'],mirror['target']]
            differences=[float(np.max(np.abs(a-b))) for a,b in zip(arrays,src)]
        valid_crs=all(g[0] is not None for g in grids);same_grid=valid_crs and grids[0]==grids[1]==grids[2]
        nodata=int(np.logical_or.reduce(invalid).sum());status='checked' if same_grid and all(x==0 for x in differences) else 'review required'
        rows.append({'sample_id':sid,'status':status,'crs':grids[0][0] or 'missing','same_grid':same_grid,'nodata_pixels':nodata,'max_s1_difference':differences[0],'max_cloudy_difference':differences[1],'max_clear_difference':differences[2],'detail':'Grid equality does not prove subpixel registration or geographic independence.'})
    output=ROOT/'reports/original_geotiff_audit.csv'
    with output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    matched=sum(r['status']!='missing originals' for r in rows)
    print(f'Audited {matched}/{len(rows)} original triplets; results: {output}')
    if matched==0:raise SystemExit('No original triplets found. Obtain and extract the matching original GeoTIFFs before running this audit.')
if __name__=='__main__':main()
