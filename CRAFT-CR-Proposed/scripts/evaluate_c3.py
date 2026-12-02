"""C3-only per-sample error and diagnostics; never feeds the clear target to model."""
import argparse,csv,json,math,sys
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
BANDS=('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12')

def evaluate(checkpoint,manifest,out,device,save_gallery=False,gallery_all=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);dev=torch.device(device);torch.set_num_threads(2)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);model=CraftCR(**state.get('model_config',{})).to(dev).eval();model.load_state_dict(state['model'],strict=True)
    policy=state.get('input_mask_policy','none')
    if policy not in ('none','attention_v1'):raise ValueError(f'Unknown checkpoint input mask policy: {policy}')
    with open(manifest,newline='') as f:rows=list(csv.DictReader(f))
    results=[];seen=set()
    with torch.no_grad():
        for idx,row in enumerate(rows,1):
            with np.load(row['path'],allow_pickle=False) as npz:
                sar,optical,target=[np.asarray(npz[k],dtype=np.float32) for k in ('sar','cloudy','target')]
            if sar.shape!=(2,256,256) or optical.shape!=(13,256,256) or target.shape!=(13,256,256):raise ValueError('Invalid shapes')
            start=96;end=160;sar,optical,target=[x[:,start:end,start:end] for x in (sar,optical,target)]
            valid=np.isfinite(sar).all(0)&np.isfinite(optical).all(0)&np.isfinite(target).all(0)
            if not valid.all():raise ValueError('Finite-only guard failed; no verified nodata metadata available')
            o=normalize_s2(torch.from_numpy(optical.copy())).unsqueeze(0).to(dev)
            s=normalize_s1(torch.from_numpy(sar.copy())).unsqueeze(0).to(dev)
            target=normalize_s2(torch.from_numpy(target.copy())).numpy()
            input_mask=torch.ones((1,1,*optical.shape[-2:]),dtype=torch.bool,device=dev) if policy=='attention_v1' else None
            pred,aux=model(o,s,input_valid_mask=input_mask);y=pred[0].cpu().numpy();m=aux['M'][0,0].cpu().numpy();err=y-target
            mse=float(np.mean(err**2)); dots=np.sum(y*target,axis=0);den=np.linalg.norm(y,axis=0)*np.linalg.norm(target,axis=0);valid_sam=den>1e-8
            sam=float(np.degrees(np.arccos(np.clip(dots[valid_sam]/den[valid_sam],-1,1))).mean()) if valid_sam.any() else float('nan')
            input_arr=o[0].cpu().numpy(); input_mae=float(np.abs(input_arr-target).mean())
            item={'sample_id':row['id'],'roi':row['roi'],'season':row['season'],'cohort':row['cohort'],'mae':float(np.abs(err).mean()),'input_mae':input_mae,'output_change_mae':float(np.abs(y-input_arr).mean()),'rmse':math.sqrt(mse),'psnr':10*math.log10(1/mse) if mse else float('inf'),'sam_degrees':sam,'score_mean':float(m.mean())}
            for b,name in enumerate(BANDS):item['mae_'+name]=float(np.abs(err[b]).mean())
            proxy=ROOT/'outputs/c3_followup/cloud_proxy'/f"{row['id']}.npz"
            if proxy.exists():
                with np.load(proxy,allow_pickle=False) as d:q=np.asarray(d['score'])[start:end,start:end]
                if np.std(m)>1e-8 and np.std(q)>1e-8:item['score_pearson_vs_unverified_detector']=float(np.corrcoef(m.ravel(),q.ravel())[0,1])
                else:item['score_pearson_vs_unverified_detector']=float('nan')
                item['detector_score_mean']=float(q.mean())
            else:q=None;item['score_pearson_vs_unverified_detector']=float('nan');item['detector_score_mean']=float('nan')
            results.append(item)
            key=(row['cohort'],row['season'])
            if save_gallery and (gallery_all or key not in seen):
                seen.add(key);rgb=lambda x:np.clip(x[[3,2,1]].transpose(1,2,0)*2.5,0,1)
                fig,axs=plt.subplots(1,7,figsize=(20,3.2))
                tiles=[('Cloudy optical',rgb(o[0].cpu().numpy()),None),('SAR VV',s[0,0].cpu().numpy(),'gray'),('Clear reference',rgb(target),None),('C3 output',rgb(y),None),('Mean absolute error',np.abs(err).mean(0),'magma'),('Learned M (uncalibrated)',m,'viridis'),('Cloud detector (unverified)',q,'viridis')]
                for ax,(title,image,cmap) in zip(axs,tiles):
                    if image is not None:
                        kwargs={'vmin':0,'vmax':1} if title in ('Learned M (uncalibrated)','Cloud detector (unverified)') else {}
                        ax.imshow(image,cmap=cmap,**kwargs)
                    ax.set_title(title,fontsize=9);ax.axis('off')
                fig.suptitle(f"{row['id']} | {row['cohort']} | RGB display stretched; detector is not ground truth",fontsize=10);fig.tight_layout()
                name=f"case_{row['id']}.png" if gallery_all else f"example_{row['cohort']}_{row['season']}.png"
                fig.savefig(out/name,dpi=130);plt.close(fig)
            if gallery_all or idx%8==0 or idx==len(rows):print(f"Evaluated {idx}/{len(rows)}: {row['id']} ({out.name})",flush=True)
    with (out/'per_sample.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    groups={}
    for cohort in sorted({r['cohort'] for r in results}):
        subset=[r for r in results if r['cohort']==cohort]; groups[cohort]={'n':len(subset),'scenes':len({r['roi'] for r in subset})}
        groups[cohort]['improved_vs_input_count']=sum(r['mae']<r['input_mae'] for r in subset)
        for k in ('mae','input_mae','output_change_mae','rmse','psnr','sam_degrees','score_mean','detector_score_mean','score_pearson_vs_unverified_detector'):
            vals=[r[k] for r in subset if math.isfinite(r[k])];groups[cohort][k]=float(np.mean(vals)) if vals else None
        groups[cohort]['band_mae']={name:float(np.mean([r['mae_'+name] for r in subset])) for name in BANDS}
    (out/'summary.json').write_text(json.dumps({'checkpoint':str(checkpoint),'input_mask_policy':policy,'groups':groups,'warning':'Only finite data verified. CRS, geographic overlap, registration, band ordering and nodata are not independently verified. Detector scores and score correlations are uncalibrated, unverified proxies; no cloud-only metric or benchmark claim.'},indent=2))
    return groups

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--manifest',default='data/expanded_validation/manifest.csv');p.add_argument('--out',required=True);p.add_argument('--device',default='cuda');p.add_argument('--gallery',action='store_true');p.add_argument('--gallery-all',action='store_true');a=p.parse_args();evaluate(a.checkpoint,a.manifest,a.out,a.device,a.gallery or a.gallery_all,a.gallery_all)
if __name__=='__main__':main()
