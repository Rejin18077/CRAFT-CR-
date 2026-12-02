#!/usr/bin/env python3
"""Evaluate C3 only with user-provided, explicitly reviewed 64x64 cloud masks."""
import argparse,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from craft_cr import CraftCR
from craft_cr.preprocessing import normalize_s1,normalize_s2

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--masks',required=True,help='CSV columns sample_id,mask_path,mask_provenance,reviewer,verified; NPY masks with 1=cloud and 0=clear')
    p.add_argument('--device',default='cpu');args=p.parse_args()
    with open(args.masks,newline='') as f:review=[r for r in csv.DictReader(f) if r.get('verified','').strip().lower()=='yes']
    if not review:raise SystemExit('No masks are marked verified=yes. Automatic detector outputs are not verified masks; provide independently reviewed, aligned masks first.')
    with (ROOT/'data/expanded_validation/manifest.csv').open(newline='') as f: samples={r['id']:r for r in csv.DictReader(f)}
    if len({r['sample_id'] for r in review})!=len(review):raise ValueError('Duplicate sample IDs in mask manifest')
    device=torch.device(args.device);torch.set_num_threads(2)
    checkpoint=torch.load(ROOT/'checkpoints/c3_pilot_best.pt',map_location='cpu',weights_only=True)
    model=CraftCR().to(device).eval();model.load_state_dict(checkpoint['model'],strict=True)
    output=[]
    with torch.no_grad():
        for item in review:
            if not item.get('mask_provenance','').strip() or not item.get('reviewer','').strip():raise ValueError('Every verified mask needs provenance and a reviewer')
            sample=samples[item['sample_id']]
            mask=np.load(item['mask_path'],allow_pickle=False)
            if mask.shape!=(64,64) or not np.isfinite(mask).all() or not np.isin(mask,[0,1]).all():raise ValueError(f"{item['sample_id']}: expected binary 64x64 mask")
            with np.load(sample['path'],allow_pickle=False) as data:
                sar,optical,target=[np.asarray(data[k],dtype=np.float32)[:,96:160,96:160] for k in ('sar','cloudy','target')]
            if not all(np.isfinite(x).all() for x in (sar,optical,target)):raise ValueError('Invalid values; resolve nodata before evaluation')
            o=normalize_s2(torch.from_numpy(optical.copy())).unsqueeze(0).to(device);s=normalize_s1(torch.from_numpy(sar.copy())).unsqueeze(0).to(device)
            t=normalize_s2(torch.from_numpy(target.copy())).numpy();y,aux=model(o,s);y=y[0].cpu().numpy();x=o[0].cpu().numpy();score=aux['M'][0,0].cpu().numpy()
            row={'sample_id':item['sample_id'],'roi':sample['roi'],'cohort':sample['cohort'],'mask_provenance':item['mask_provenance'],'reviewer':item['reviewer']}
            for label,region in [('cloud',mask==1),('clear',mask==0)]:
                row[label+'_pixels']=int(region.sum())
                row[label+'_output_mae']=float(np.abs(y-t)[:,region].mean()) if region.any() else ''
                row[label+'_input_mae']=float(np.abs(x-t)[:,region].mean()) if region.any() else ''
                row[label+'_M_mean']=float(score[region].mean()) if region.any() else ''
            output.append(row)
            print('Evaluated reviewed mask:',item['sample_id'],flush=True)
    dest=ROOT/'outputs/verified_cloud_mask_evaluation.csv';dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    print('Saved',dest,'; mask quality and original geospatial/nodata metadata remain the reviewer’s responsibility.')
if __name__=='__main__':main()
