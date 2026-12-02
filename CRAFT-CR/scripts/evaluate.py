#!/usr/bin/env python3
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from craft_cr.experiment import make_model,make_loader,to_device,write_json,forward_model
from craft_cr.train import load_checkpoint
from craft_cr.metrics import metrics,attcr_reference_metrics,author_reference_metrics

BANDS=('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12')

def run(checkpoint,split='test',attcr_metrics=False,author_metrics=False):
    raw=torch.load(checkpoint,map_location='cpu',weights_only=False); cfg=raw['config']; device=torch.device(cfg.get('device','cpu')); model=make_model(cfg).to(device); load_checkpoint(checkpoint,model); model.eval(); rows=[]; torch.set_num_threads(cfg.get('threads',1))
    with torch.no_grad():
        for batch in make_loader(cfg,split):
            batch=to_device(batch,device); pred,_=forward_model(model,batch)
            for i in range(pred.shape[0]):
                evaluation_mask=batch.get('mask_for_evaluation'); evaluation_mask=None if evaluation_mask is None else evaluation_mask[i:i+1]
                row=metrics(pred[i:i+1],batch['s2_clear'][i:i+1],batch['valid_mask'][i:i+1],evaluation_mask=evaluation_mask); row.update(sample_id=batch['sample_id'][i],roi=batch['roi'][i],model=cfg['model'],seed=cfg.get('seed',42))
                valid=batch['valid_mask'][i,0].bool()
                input_error=(batch['s2_cloudy'][i]-batch['s2_clear'][i]).abs()
                row['input_mae']=input_error[:,valid].mean().item() if valid.any() else float('nan')
                for band,name in enumerate(BANDS):
                    err=(pred[i,band]-batch['s2_clear'][i,band]).abs()
                    row['mae_'+name]=err[valid].mean().item() if valid.any() else float('nan')
                row['evaluation_cloud_coverage']=float('nan')
                if evaluation_mask is not None and valid.any(): row['evaluation_cloud_coverage']=evaluation_mask[0,0][valid].float().mean().item()
                if attcr_metrics:
                    if not torch.all(batch['valid_mask'][i:i+1]==1): raise ValueError('ATT-CR reference metric requires all pixels valid')
                    ref=attcr_reference_metrics(pred[i:i+1],batch['s2_clear'][i:i+1]); row.update(attcr_psnr=ref['psnr'],attcr_ssim=ref['ssim'])
                if author_metrics:
                    if not torch.all(batch['valid_mask'][i:i+1]==1): raise ValueError('Author reference metrics require all pixels valid')
                    ref=author_reference_metrics(pred[i:i+1],batch['s2_clear'][i:i+1]); row.update({f'author_{k.lower()}':v for k,v in ref.items()})
                rows.append(row)
    out=Path(cfg['output_dir']); out.mkdir(parents=True,exist_ok=True)
    with (out/f'{split}_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(out/f'{split}_metrics.json',{'split':split,'mode':cfg['mode'],'mask_metrics':'Only calculated when an independent evaluation mask is supplied; otherwise NaN','samples':rows})
    print(f'{len(rows)} {cfg["mode"]} samples evaluated; saved to {out}'); return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default='outputs/debug/best.pt'); p.add_argument('--split',choices=['val','test'],default='test'); p.add_argument('--attcr-metrics',action='store_true'); p.add_argument('--author-metrics',action='store_true'); args=p.parse_args(); run(args.checkpoint,args.split,args.attcr_metrics,args.author_metrics)
if __name__=='__main__': main()
