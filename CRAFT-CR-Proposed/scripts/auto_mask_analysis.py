#!/usr/bin/env python3
"""Explore saved s2cloudless scores; optional foreground C3 inference, no training."""
import argparse,csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'data/expanded_validation/manifest.csv'
PROXIES=ROOT/'outputs/c3_followup/cloud_proxy'
OUT=ROOT/'outputs/automatic_mask_analysis'
THRESHOLDS={'strict':(.1,.9),'medium':(.2,.8),'loose':(.3,.7)}

def read_csv(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score_for(row):
    with np.load(PROXIES/(row['id']+'.npz'),allow_pickle=False) as p:
        score=np.asarray(p['score'])
    if score.shape!=(256,256) or not np.isfinite(score).all() or score.min()<0 or score.max()>1:raise ValueError(f"Bad score map: {row['id']}")
    return score[96:160,96:160]
def sample_for(row):
    path=Path(row['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError(f"Sample checksum mismatch: {row['id']}")
    with np.load(path,allow_pickle=False) as d:
        return [np.asarray(d[k],dtype=np.float32)[:,96:160,96:160] for k in ('sar','cloudy','target')]
def masks(score,low,high):return score<=low,score>=high

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'overlays').mkdir(exist_ok=True)
    rows=read_csv(MANIFEST);manual={r['sample_id']:r for r in read_csv(ROOT/'data/user_mask_import/mask_manifest.csv')};coverage=[];agreement=[]
    for i,row in enumerate(rows,1):
        score=score_for(row);sar,optical,target=sample_for(row)
        if optical.shape!=(13,64,64) or not np.isfinite(optical).all():raise ValueError('Invalid optical data')
        for name,(low,high) in THRESHOLDS.items():
            clear,cloud=masks(score,low,high)
            coverage.append(dict(sample_id=row['id'],cohort=row['cohort'],scene=row['roi'],threshold=name,clear_threshold=low,cloud_threshold=high,clear_pixels=int(clear.sum()),cloud_pixels=int(cloud.sum()),unknown_pixels=int((~(clear|cloud)).sum())))
            if row['id'] in manual:
                labels=np.load(manual[row['id']]['mask_path'],allow_pickle=False)
                if labels.shape!=(64,64) or not np.isin(labels,[0,1,255]).all():raise ValueError('Invalid manual labels')
                for category,sel in [('user_cloud',labels==1),('user_clear',labels==0)]:
                    agreement.append(dict(sample_id=row['id'],threshold=name,user_label=category,user_labeled_pixels=int(sel.sum()),auto_cloud=int((sel&cloud).sum()),auto_clear=int((sel&clear).sum()),auto_unknown=int((sel&~(clear|cloud)).sum())))
        if row['id'] in manual:
            labels=np.load(manual[row['id']]['mask_path'],allow_pickle=False)
            rgb=np.clip(optical[[3,2,1]].transpose(1,2,0)/10000*2.5,0,1)
            clear,cloud=masks(score,*THRESHOLDS['medium']); overlay=rgb.copy();overlay[clear]=.5*overlay[clear]+.5*np.array([0,.7,1]);overlay[cloud]=.5*overlay[cloud]+.5*np.array([1,0,0])
            fig,ax=plt.subplots(1,4,figsize=(13,3));ax[0].imshow(rgb);ax[0].set_title('Cloudy RGB (stretched)');ax[1].imshow(score,vmin=0,vmax=1,cmap='viridis');ax[1].set_title('s2cloudless score');ax[2].imshow(overlay);ax[2].set_title('Auto: red cloud, blue clear');ax[3].imshow(labels,cmap=matplotlib.colors.ListedColormap(['#3498db','#e74c3c','#999999']),norm=matplotlib.colors.BoundaryNorm([-.5,.5,1.5,255.5],3));ax[3].set_title('User: blue clear, red cloud, gray unknown')
            for a in ax:a.axis('off')
            fig.suptitle(row['id']+' — automatic masks and user labels are not ground truth');fig.tight_layout();fig.savefig(OUT/'overlays'/(row['id']+'.png'),dpi=120);plt.close(fig)
        if i%8==0:print(f'Checked {i}/{len(rows)} scores and source checksums',flush=True)
    write_csv(OUT/'coverage.csv',coverage);write_csv(OUT/'manual_agreement.csv',agreement)
    provenance=json.loads((PROXIES/'provenance.json').read_text());info={'thresholds':THRESHOLDS,'crop':'rows and columns 96:160 of saved 256x256 sample and score','alignment':'IDs, shapes, bounds and input manifest sample SHA256 checked; score creation provenance has no sample checksums, so source alignment cannot be independently proven. Original CRS/registration unavailable.','manual':'Five user-painted cloud-only masks; unknown is not clear. One all-clear mask is based on user statement, not independent expert review.','warnings':'Detector outputs and manual annotations are unverified, selected exploratory data; threshold sensitivity is not accuracy or calibration.','detector_provenance':provenance}
    (OUT/'method.json').write_text(json.dumps(info,indent=2));print(f'Preparation complete: {OUT}',flush=True)

def evaluate(device):
    import torch
    sys.path.insert(0,str(ROOT/'scripts'));from compare_preservation import CHECKPOINTS,preserve
    from craft_cr import CraftCR
    from craft_cr.preprocessing import normalize_s1,normalize_s2
    rows=read_csv(MANIFEST);device=torch.device(device);torch.set_num_threads(2);records=[];examples=[]
    (OUT/'examples').mkdir(parents=True,exist_ok=True)
    for seed,ckpt in CHECKPOINTS.items():
        state=torch.load(ckpt,map_location='cpu',weights_only=False)
        if state.get('input_mask_policy','none')!='none':raise ValueError('This analysis supports legacy unmasked checkpoints only')
        model=CraftCR(**state.get('model_config',{})).to(device).eval();model.load_state_dict(state['model'],strict=True)
        with torch.no_grad():
            for i,row in enumerate(rows,1):
                sar,optical,target=sample_for(row);score=score_for(row)
                x=normalize_s2(torch.from_numpy(optical.copy())).unsqueeze(0).to(device);s=normalize_s1(torch.from_numpy(sar.copy())).unsqueeze(0).to(device);t=normalize_s2(torch.from_numpy(target.copy())).numpy()
                raw,aux=model(x,s);on=preserve(x,raw,aux['M']);images={'input':x[0].cpu().numpy(),'off':raw[0].cpu().numpy(),'on':on[0].cpu().numpy()}
                for name,(low,high) in THRESHOLDS.items():
                    clear,cloud=masks(score,low,high)
                    for region,sel in [('whole',np.ones(score.shape,dtype=bool)),('auto_clear',clear),('auto_cloud',cloud)]:
                        rec=dict(seed=seed,sample_id=row['id'],scene=row['roi'],cohort=row['cohort'],threshold=name,region=region,pixels=int(sel.sum()))
                        for variant,image in images.items():rec[variant+'_mae']=float(np.abs(image-t)[:,sel].mean()) if sel.any() else ''
                        records.append(rec)
                if seed=='seed42' and row['cohort']=='new_scene_holdout':
                    diff=float(np.abs(images['on']-t).mean()-np.abs(images['off']-t).mean());examples.append((diff,row['id'],{k:v.copy() for k,v in images.items()},t.copy(),score.copy()))
                if (i+1)%8==0 or i+1==len(rows):print(f'{seed}: {i+1}/{len(rows)} crops',flush=True)
    write_csv(OUT/'per_sample_region.csv',records);groups=defaultdict(list)
    for rec in records:groups[(rec['seed'],rec['cohort'],rec['threshold'],rec['region'])].append(rec)
    summary=[]
    for key,items in sorted(groups.items()):
        valid=[r for r in items if r['pixels']];result=dict(zip(('seed','cohort','threshold','region'),key));result.update(crops_with_region=len(valid),total_crops=len(items),scenes_with_region=len({r['scene'] for r in valid}),pixels=sum(r['pixels'] for r in valid))
        for variant in ('input','off','on'):result[variant+'_mae_macro']=float(np.mean([r[variant+'_mae'] for r in valid])) if valid else ''
        summary.append(result)
    write_csv(OUT/'region_summary.csv',summary)
    examples.sort(key=lambda x:x[0]);chosen=examples[:2]+examples[-2:]
    for diff,sid,imgs,target,score in chosen:
        rgb=lambda a:np.clip(a[[3,2,1]].transpose(1,2,0)*2.5,0,1)
        fig,ax=plt.subplots(1,6,figsize=(17,3));panels=[('Input',rgb(imgs['input']),None),('Reference',rgb(target),None),('Off',rgb(imgs['off']),None),('On',rgb(imgs['on']),None),('Auto cloud score',score,'viridis'),('On minus off error',np.abs(imgs['on']-target).mean(0)-np.abs(imgs['off']-target).mean(0),'coolwarm')]
        for a,(title,img,cmap) in zip(ax,panels):a.imshow(img,cmap=cmap);a.set_title(title);a.axis('off')
        fig.suptitle(f'{sid}, seed42; on minus off whole-image MAE={diff:+.4f}; selected examples');fig.tight_layout();fig.savefig(OUT/'examples'/(sid+'.png'),dpi=120);plt.close(fig)
    (OUT/'report.md').write_text('# Exploratory automatic-mask comparison\n\nSaved C3 weights; no training. s2cloudless scores are unverified estimates, not cloud ground truth. User masks are unverified and selected for debugging. Thresholds are sensitivity choices, not validated probabilities. The score crop uses [96:160,96:160]; original CRS and registration remain unverified. Cohorts have been inspected and are not a fresh test set; crops within scenes are dependent.\n\nSee `region_summary.csv` for equally weighted mean per-crop MAE (only crops with at least one pixel in the region); `per_sample_region.csv` for pixels and per-crop results; `coverage.csv`, `manual_agreement.csv`, `overlays/` and `examples/` for diagnostics. Regions and crop populations change with thresholds, so comparisons across thresholds can reflect selection changes. MAE uses normalized 13-band data and references only for evaluation. The same checkpoints are used for preservation off/on; this is not training with preservation.\n')
    print(f'Complete: {OUT}/report.md',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate']);p.add_argument('--device',default='cpu');a=p.parse_args()
    if a.action=='prepare':prepare()
    else:evaluate(a.device)
if __name__=='__main__':main()
