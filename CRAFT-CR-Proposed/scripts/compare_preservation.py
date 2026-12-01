#!/usr/bin/env python3
"""Compare a fixed C3 checkpoint with preservation off/on; inference only."""
import argparse,csv,json,math,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from craft_cr import CraftCR
from craft_cr.preprocessing import normalize_s1,normalize_s2

ROOT=Path(__file__).resolve().parents[1]
CHECKPOINTS={'seed42':ROOT/'checkpoints/c3_pilot_best.pt','seed123':ROOT/'outputs/c3_followup/seed_123/best.pt','seed2024':ROOT/'outputs/c3_followup/seed_2024/best.pt'}

def preserve(optical,raw,score):
    """Same optional output operation as CraftCR(preserve=True)."""
    return optical+score*(raw-optical)

def metrics(image,target):
    error=image-target;mse=float(np.mean(error**2));dot=np.sum(image*target,axis=0)
    denom=np.linalg.norm(image,axis=0)*np.linalg.norm(target,axis=0);valid=denom>1e-8
    sam=float(np.degrees(np.arccos(np.clip(dot[valid]/denom[valid],-1,1))).mean()) if valid.any() else None
    return float(np.mean(np.abs(error))), (10*math.log10(1/mse) if mse else float('inf')), sam

def load_reviewed_masks(path):
    if not path:return {}
    with Path(path).open(newline='') as f:rows=[r for r in csv.DictReader(f) if r.get('verified','').strip().lower()=='yes']
    if not rows:raise ValueError('No reviewed masks marked verified=yes. Detector predictions are not verified masks.')
    result={}
    for row in rows:
        sid=row['sample_id'].strip()
        if sid in result:raise ValueError(f'Duplicate mask: {sid}')
        if not row.get('reviewer','').strip() or not row.get('mask_provenance','').strip():raise ValueError(f'{sid}: mask provenance and reviewer required')
        mask=np.load(row['mask_path'],allow_pickle=False)
        if mask.shape!=(64,64) or not np.isfinite(mask).all() or not np.isin(mask,[0,1,255]).all():raise ValueError(f'{sid}: expected 64x64 mask, with 0 clear, 1 cloud, 255 unknown')
        result[sid]=(mask,row)
    return result

def run(manifest,output,device,mask_manifest=None):
    with Path(manifest).open(newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty input manifest')
    masks=load_reviewed_masks(mask_manifest)
    unknown=set(masks)-{r['id'] for r in rows}
    if unknown:raise ValueError(f'Mask IDs not in sample manifest: {sorted(unknown)}')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);(output/'images').mkdir(exist_ok=True)
    device=torch.device(device);torch.set_num_threads(2);all_rows=[]
    for seed,checkpoint in CHECKPOINTS.items():
        if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state.get('input_mask_policy','none')!='none':raise ValueError('This preservation comparison supports legacy unmasked checkpoints only')
        model=CraftCR(**state.get('model_config',{})).to(device).eval();model.load_state_dict(state['model'],strict=True)
        print(f'{seed}: evaluating preservation off and on',flush=True)
        with torch.no_grad():
            for index,row in enumerate(rows,1):
                with np.load(row['path'],allow_pickle=False) as data:
                    sar,optical,target=[np.asarray(data[k],dtype=np.float32) for k in ('sar','cloudy','target')]
                if sar.shape!=(2,256,256) or optical.shape!=(13,256,256) or target.shape!=(13,256,256):raise ValueError(f"{row['id']}: invalid input shape")
                sar,optical,target=[x[:,96:160,96:160] for x in (sar,optical,target)]
                if not all(np.isfinite(x).all() for x in (sar,optical,target)):raise ValueError(f"{row['id']}: invalid input")
                x=normalize_s2(torch.from_numpy(optical.copy())).unsqueeze(0).to(device)
                s=normalize_s1(torch.from_numpy(sar.copy())).unsqueeze(0).to(device)
                target=normalize_s2(torch.from_numpy(target.copy())).numpy()
                # Target is never passed into the model or used to create M.
                raw,aux=model(x,s);on=preserve(x,raw,aux['M'])
                x=x[0].cpu().numpy();raw=raw[0].cpu().numpy();on=on[0].cpu().numpy();m=aux['M'][0,0].cpu().numpy()
                result={'seed':seed,'sample_id':row['id'],'roi':row['roi'],'season':row['season'],'cohort':row['cohort'],'mask_provenance':'','mask_reviewer':''}
                for label,image in [('input',x),('off',raw),('on',on)]:
                    result[label+'_mae'],result[label+'_psnr'],result[label+'_sam_degrees']=metrics(image,target)
                result['M_mean']=float(m.mean());result['change_off_mae']=float(np.abs(raw-x).mean());result['change_on_mae']=float(np.abs(on-x).mean())
                for region in ('cloud','clear'):
                    result[region+'_pixels']=''
                    for variant in ('input','off','on'):result[variant+'_'+region+'_mae']=''
                if row['id'] in masks:
                    mask,annotation=masks[row['id']];result['mask_provenance']=annotation['mask_provenance'];result['mask_reviewer']=annotation['reviewer']
                    for region,selector in [('cloud',mask==1),('clear',mask==0)]:
                        result[region+'_pixels']=int(selector.sum())
                        if selector.any():
                            for variant,image in [('input',x),('off',raw),('on',on)]:result[variant+'_'+region+'_mae']=float(np.abs(image-target)[:,selector].mean())
                all_rows.append(result)
                # One figure for each saved-seed case where off worsened against unchanged input.
                if seed=='seed42' and row['cohort']=='new_scene_holdout' and result['off_mae']>result['input_mae']:
                    rgb=lambda v:np.clip(v[[3,2,1]].transpose(1,2,0)*2.5,0,1)
                    fig,axes=plt.subplots(1,7,figsize=(20,3.5))
                    panels=[('Cloudy input',rgb(x),None),('Clear reference',rgb(target),None),('Preservation off',rgb(raw),None),('Preservation on',rgb(on),None),('Off error',np.abs(raw-target).mean(0),'magma'),('On error',np.abs(on-target).mean(0),'magma'),('M score (uncalibrated)',m,'viridis')]
                    vmax=max(float(np.abs(raw-target).mean(0).max()),float(np.abs(on-target).mean(0).max()),1e-6)
                    for ax,(title,image,cmap) in zip(axes,panels):
                        kw={'vmin':0,'vmax':vmax} if 'error' in title else ({'vmin':0,'vmax':1} if title.startswith('M ') else {})
                        ax.imshow(image,cmap=cmap,**kw);ax.set_title(title,fontsize=9);ax.axis('off')
                    fig.suptitle(f"{row['id']}: same checkpoint, no retraining; RGB display stretched",fontsize=10);fig.tight_layout();fig.savefig(output/'images'/f"{row['id']}.png",dpi=130);plt.close(fig)
                if index%8==0 or index==len(rows):print(f'{seed}: {index}/{len(rows)} crops',flush=True)
        del model
        if device.type=='cuda':torch.cuda.empty_cache()
    with (output/'per_sample.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    groups=defaultdict(list)
    for row in all_rows:groups[(row['seed'],row['cohort'])].append(row)
    summary=[]
    for (seed,cohort),items in sorted(groups.items()):
        record={'seed':seed,'cohort':cohort,'crops':len(items),'scenes':len({x['roi'] for x in items})}
        for variant in ('input','off','on'):
            for key in ('mae','psnr','sam_degrees'):
                values=[x[f'{variant}_{key}'] for x in items if x[f'{variant}_{key}'] is not None and math.isfinite(x[f'{variant}_{key}'])]
                record[f'{variant}_{key}']=float(np.mean(values)) if values else None
        record['on_lower_mae_than_off_count']=sum(x['on_mae']<x['off_mae'] for x in items)
        record['reviewed_mask_count']=sum(bool(x['mask_reviewer']) for x in items)
        summary.append(record)
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    metadata={'design':'Same weights and same inputs; optional output preservation applied after the same C3 forward pass. No training.','selection_warning':'All existing cohorts are exploratory: checkpoint_selection selected checkpoints and new_scene_holdout was already inspected to choose the hypothesis. Do not treat these as a fresh test set.','m_warning':'M is uncalibrated; neither lower correction nor lower error establishes reliable cloud detection.','mask_warning':'Cloud/clear metrics are blank without explicitly user-reviewed masks; reviewer verification is not independently audited by this script.','data_warning':'Original CRS, nodata, registration, SAR ordering and cross-scene geographic independence are not independently verified.','checkpoint_paths':{k:str(v) for k,v in CHECKPOINTS.items()},'mask_manifest':str(mask_manifest) if mask_manifest else None}
    (output/'method.json').write_text(json.dumps(metadata,indent=2))
    lines=['# C3 preservation: exploratory inference-only comparison','','Same saved weights for off/on; no retraining. The already-inspected crops are exploratory, not a fresh test set. Metrics are per-image means over normalized 13 bands. Neither cloud-mask accuracy nor clear-region preservation can be established without independently reviewed masks and original metadata.','', '| Seed | Cohort | Crops/scenes | Input MAE | Off MAE | On MAE | On lower than off |','|---|---|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['seed']} | {r['cohort']} | {r['crops']}/{r['scenes']} | {r['input_mae']:.4f} | {r['off_mae']:.4f} | {r['on_mae']:.4f} | {r['on_lower_mae_than_off_count']}/{r['crops']} |")
    lines+=['','On/off uses the learned M score from the same checkpoint, which is not a calibrated cloud mask. Results do not validate M or show that a model trained with preservation would behave the same way. Cloud/clear-region metrics are NA unless independently reviewed masks are supplied. See `per_sample.csv` and `method.json` for full details.','', 'Visual comparisons for the originally identified worse cases are saved under `images/`.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'Complete: {output / "report.md"}',flush=True)
    return all_rows,summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',default=str(ROOT/'data/expanded_validation/manifest.csv'));p.add_argument('--output',default=str(ROOT/'outputs/preservation_comparison'));p.add_argument('--device',default='cpu');p.add_argument('--verified-masks',help='CSV with sample_id,mask_path,mask_provenance,reviewer,verified; 0 clear, 1 cloud, 255 unknown')
    a=p.parse_args();run(a.manifest,a.output,a.device,a.verified_masks)
if __name__=='__main__':main()
