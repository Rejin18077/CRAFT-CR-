#!/usr/bin/env python3
"""Create model-blind optical images to support independent cloud review.

Only the cloudy optical input is read. No model output, clear target, or
predicted cloud map is displayed or used to create labels.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default=str(ROOT/'data/expanded_validation/manifest.csv'))
    p.add_argument('--cohort',default='new_scene_holdout')
    p.add_argument('--output',default=str(ROOT/'outputs/cloud_annotation_inputs'))
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with open(a.manifest,newline='') as f:rows=[r for r in csv.DictReader(f) if r['cohort']==a.cohort]
    if not rows:raise ValueError('No matching samples')
    records=[]
    for index,row in enumerate(rows,1):
        with np.load(row['path'],allow_pickle=False) as data:x=np.asarray(data['cloudy'],dtype=np.float32)
        if x.shape!=(13,256,256) or not np.isfinite(x).all():raise ValueError(f"{row['id']}: unexpected optical data")
        x=np.clip(x[:,96:160,96:160],0,10000)/10000.
        outputs=[]
        for suffix,bands in [('rgb',(3,2,1)),('swir_nir_red',(11,7,3))]:
            view=np.clip(x[list(bands)].transpose(1,2,0)*2.5,0,1)
            path=out/f"{row['id']}_{suffix}.png";Image.fromarray((view*255).round().astype('uint8'),'RGB').save(path);outputs.append(str(path.resolve()))
        records.append({'sample_id':row['id'],'roi':row['roi'],'cohort':row['cohort'],'rgb_path':outputs[0],'swir_nir_red_path':outputs[1]})
        print(f'Prepared {index}/{len(rows)}: {row["id"]}',flush=True)
    with (out/'index.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (out/'metadata.json').write_text(json.dumps({'source':'cloudy optical input only','crop':'[96:160,96:160]','shape':[64,64],'rgb':'B04 B03 B02','swir_nir_red':'B11 B08 B04','stretch':'reflectance * 2.5, clipped for display','warning':'Band order, registration, CRS and nodata not independently verified; visual review is not automatically ground truth.'},indent=2))
    print(f'Input images saved in {out}; no annotations have been created.',flush=True)
if __name__=='__main__':main()
