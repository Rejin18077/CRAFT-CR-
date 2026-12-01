#!/usr/bin/env python3
import argparse,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch,yaml
from craft_cr.experiment import make_model,write_json,forward_model

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/debug.yaml'); p.add_argument('--size',type=int,default=16); p.add_argument('--warmup',type=int,default=2); p.add_argument('--iterations',type=int,default=5); a=p.parse_args()
    with open(a.config) as f: cfg=yaml.safe_load(f)
    device=torch.device(cfg.get('device','cpu')); torch.set_num_threads(cfg.get('threads',1)); model=make_model(cfg).to(device).eval(); o=torch.rand(1,13,a.size,a.size,device=device); s=torch.rand(1,2,a.size,a.size,device=device)
    batch={'s2_cloudy':o,'s1_sar':s,'input_valid_mask':torch.ones(1,1,a.size,a.size,device=device)}
    sync=torch.cuda.synchronize if device.type=='cuda' else lambda: None
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(a.warmup): forward_model(model,batch)
        sync(); start=time.perf_counter()
        for _ in range(a.iterations): forward_model(model,batch)
        sync(); latency=(time.perf_counter()-start)*1000/a.iterations
    result={'model':cfg['model'],'parameters':sum(p.numel() for p in model.parameters()),'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'input_size':a.size,'batch_size':1,'dtype':str(o.dtype),'latency_ms':latency,'peak_cuda_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None,'macs':None,'flops':None,'note':'MACs/FLOPs not measured; custom attention must be counted separately.'}
    print(result); write_json(Path(cfg['output_dir'])/'benchmark.json',result)
if __name__=='__main__': main()
