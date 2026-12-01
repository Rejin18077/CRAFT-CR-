#!/usr/bin/env python3
"""Measure synthetic forward/backward/optimizer step time; no real-data training."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch,yaml
from craft_cr.experiment import make_model
from craft_cr.train import compute_loss

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--size',type=int,default=256);p.add_argument('--warmup',type=int,default=2);p.add_argument('--iterations',type=int,default=5);p.add_argument('--output',required=True);a=p.parse_args()
    if a.size<4 or a.iterations<1 or a.warmup<0:raise ValueError('Invalid benchmark parameters')
    with open(a.config) as f:cfg=yaml.safe_load(f)
    device=torch.device(cfg.get('device','cpu'));amp=bool(cfg.get('amp',False))
    if amp and device.type!='cuda':raise ValueError('AMP needs CUDA')
    torch.set_num_threads(cfg.get('threads',1));model=make_model(cfg).to(device).train();opt=torch.optim.AdamW(model.parameters(),lr=cfg.get('learning_rate',1e-4));scaler=torch.amp.GradScaler('cuda',enabled=amp)
    batch={'s2_cloudy':torch.rand(1,13,a.size,a.size,device=device),'s1_sar':torch.rand(1,2,a.size,a.size,device=device),'s2_clear':torch.rand(1,13,a.size,a.size,device=device),'valid_mask':torch.ones(1,1,a.size,a.size,device=device),'input_valid_mask':torch.ones(1,1,a.size,a.size,device=device)}
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,enabled=amp):loss,_=compute_loss(model,batch,cfg.get('loss_weights'))
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);scaler.step(opt);scaler.update()
    sync=torch.cuda.synchronize if device.type=='cuda' else lambda:None
    for _ in range(a.warmup):step()
    sync()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for _ in range(a.iterations):step()
    sync();elapsed=time.perf_counter()-start
    result={'model':cfg['model'],'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'size':a.size,'batch_size':1,'amp':amp,'iterations':a.iterations,'seconds_per_step':elapsed/a.iterations,'peak_cuda_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None,'note':'Synthetic repeated batch only; excludes real TIFF IO, validation, scheduler, checkpoint writes, allocation wait, and accumulation effects. No trained weights saved. Full run timing must be measured separately.'}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
