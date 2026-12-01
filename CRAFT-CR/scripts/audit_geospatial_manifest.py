#!/usr/bin/env python3
"""Inspect original GeoTIFF metadata and approximate cross-split ROI overlaps."""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import rasterio
from rasterio.warp import transform_bounds

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    with open(a.manifest,newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty manifest')
    boxes={};errors=[];nodata=Counter();count=0
    for r in rows:
        grids=[]
        for key,channels in [('s1',2),('cloudy',13),('clear',13)]:
            with rasterio.open(r[key]) as ds:
                if ds.count!=channels or ds.crs is None:errors.append({'id':r['id'],'issue':f'{key} missing CRS or expected band count'});continue
                grids.append((ds.crs,ds.transform,ds.width,ds.height))
                nodata[key+'_has_nodata_value']+=int(ds.nodata is not None)
                if key=='cloudy':
                    b=transform_bounds(ds.crs,'EPSG:4326',*ds.bounds,densify_pts=21);k=(r['roi'],r['split']);old=boxes.get(k)
                    boxes[k]=b if old is None else (min(old[0],b[0]),min(old[1],b[1]),max(old[2],b[2]),max(old[3],b[3]))
        if len(grids)==3 and not (grids[0]==grids[1]==grids[2]):errors.append({'id':r['id'],'issue':'modalities have different CRS, transform or dimensions'})
        count+=1
        if count%1000==0:print(f'Inspected metadata for {count}/{len(rows)} triplets',flush=True)
    overlaps=[];keys=sorted(boxes)
    for i,k in enumerate(keys):
        for l in keys[i+1:]:
            if k[1]==l[1]:continue
            b,c=boxes[k],boxes[l]
            if b[0]<c[2] and c[0]<b[2] and b[1]<c[3] and c[1]<b[3]:overlaps.append({'roi_a':k[0],'split_a':k[1],'roi_b':l[0],'split_b':l[1]})
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    result={'triplets':count,'mismatched_or_missing_grids':len(errors),'roi_boxes':len(boxes),'cross_split_box_overlaps':len(overlaps),'nodata_metadata_counts':dict(nodata),'warning':'Metadata-only; no test imagery pixels read. Bounding boxes are conservative, may produce false positives and can be unreliable near the antimeridian. Matching grids do not prove subpixel registration, temporal matching, band order, nodata validity or geographic independence.'}
    (output/'geospatial_audit.json').write_text(json.dumps(result,indent=2));(output/'geospatial_issues.json').write_text(json.dumps({'grid_errors':errors,'possible_overlap':overlaps},indent=2));print(json.dumps(result,indent=2))
    if errors or overlaps:raise SystemExit('Audit detected issues or potential cross-split overlaps; review details before training.')
if __name__=='__main__':main()
