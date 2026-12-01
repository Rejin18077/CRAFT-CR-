#!/usr/bin/env python3
"""Run author-linked UnCRtainTS image evaluator on full-valid pilot crops."""
import csv,importlib.util,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
root=Path('external/UnCRtainTS').resolve();sys.path.insert(0,str(root))
import torch
from craft_cr.experiment import make_model,make_loader,to_device,forward_model
from craft_cr.train import load_checkpoint

spec=importlib.util.spec_from_file_location('official_image_metrics',root/'model/src/learning/metrics.py');official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
output=Path('outputs/seasonal_pilot');summaries=[];torch.set_num_threads(2)
for name in ('A1','B','C1','C2','C3','C7_SAM'):
    checkpoint=output/name/'best.pt'; raw=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=raw['config'];device=torch.device(cfg['device']);model=make_model(cfg).to(device);load_checkpoint(checkpoint,model);model.eval();records=[]
    with torch.no_grad():
        for batch in make_loader(cfg,'val'):
            batch=to_device(batch,device)
            if not torch.all(batch['valid_mask']==1): raise ValueError('author evaluator does not support invalid pixels')
            pred,_=forward_model(model,batch)
            for i in range(len(pred)):
                vals=official.img_metrics(batch['s2_clear'][i:i+1],pred[i:i+1]);vals.update(sample_id=batch['sample_id'][i],roi=batch['roi'][i]);records.append(vals)
    with (output/name/'author_val_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    row={'model':name,'samples':len(records)}
    for key in ('RMSE','MAE','PSNR','SAM','SSIM'):row[key]=statistics.fmean(x[key] for x in records)
    summaries.append(row);print(row,flush=True)
with (output/'author_val_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summaries[0]);w.writeheader();w.writerows(summaries)
(output/'author_eval_metadata.json').write_text(json.dumps({'source':'https://github.com/PatrickTUM/UnCRtainTS/blob/5e1f1b58e993645e765b64e10b6e9c7ff828b36f/model/src/learning/metrics.py','aggregation':'mean of per-image metric results','limitations':'Selected 64x64 validation crops from author training scenes, no original georeferencing or reliable nodata masks. Raw un-clamped predictions. No official test or benchmark claim.'},indent=2))
