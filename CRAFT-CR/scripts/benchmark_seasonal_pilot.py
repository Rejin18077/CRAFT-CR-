#!/usr/bin/env python3
"""Batch-one 64x64 CUDA inference measurements for pilot model configurations."""
import gc,json,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch,yaml
from craft_cr.experiment import make_model

with open('configs/seasonal_pilot.yaml') as f:base=yaml.safe_load(f)
torch.set_num_threads(2);device=torch.device('cuda');o=torch.rand(1,13,64,64,device=device);s=torch.rand(1,2,64,64,device=device);results=[]
for name in ('A1','B','C1','C2','C3','C7_SAM'):
    cfg=dict(base,model='C7' if name=='C7_SAM' else name);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model=make_model(cfg).to(device).eval()
    with torch.no_grad():
        for _ in range(3):model(o,s)
        times=[]
        for _ in range(8):
            torch.cuda.synchronize();start=time.perf_counter();model(o,s);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
    row={'model':name,'parameters':sum(p.numel() for p in model.parameters()),'median_latency_ms':statistics.median(times),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'device':torch.cuda.get_device_name(0),'batch_size':1,'height':64,'width':64,'dtype':'float32','macs':None,'flops':None}
    results.append(row);print(row,flush=True);del model;gc.collect()
Path('outputs/seasonal_pilot/benchmark.json').write_text(json.dumps(results,indent=2))
