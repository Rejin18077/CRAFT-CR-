#!/usr/bin/env python3
"""Seeded small-subset experiment, evaluated on held-out training scenes only."""
import csv,json,sys,statistics,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch,yaml
from train import run as train_run
from evaluate import run as eval_run
from craft_cr.experiment import make_model

with open('configs/seasonal_pilot.yaml') as f: base=yaml.safe_load(f)
models=['A1','B','C1','C2','C3','C7_SAM']; output=Path('outputs/seasonal_pilot');output.mkdir(parents=True,exist_ok=True)
summary=[]
for name in models:
    cfg=dict(base,model='C7' if name=='C7_SAM' else name,output_dir=str(output/name))
    if name=='C7_SAM': cfg['loss_weights']={'sam':0.1}
    print(f'Experiment {name}',flush=True)
    model=make_model(cfg); nparams=sum(x.numel() for x in model.parameters());del model
    start=time.perf_counter();last=Path(cfg['output_dir'])/'last.pt';checkpoint=train_run(cfg,str(last) if last.exists() else None); rows=eval_run(checkpoint,split='val')
    keys=('mae','rmse','psnr','sam_degrees','ssim','ndvi_mae','ndvi_rmse')
    result={'model':name,'parameters':nparams,'validation_samples':len(rows),'seconds':time.perf_counter()-start}
    for k in keys: result[k]=statistics.fmean(row[k] for row in rows)
    summary.append(result)
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    print('Saved held-out subset metrics; comparison is preliminary, no statistical claim.',flush=True)
(output/'summary_metadata.json').write_text(json.dumps({'warning':'Small selected mirror subset, 64x64 center crops, ten epochs, seed 42; not a benchmark. No reliable independent cloud masks. Different model parameter counts. Original test and validation sets untouched. Geospatial metadata and registration not independently verified.','device':torch.cuda.get_device_name(0),'torch_version':torch.__version__,'manifest':str(Path(base['manifest']).resolve())},indent=2))
