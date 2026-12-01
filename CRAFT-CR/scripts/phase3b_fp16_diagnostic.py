#!/usr/bin/env python3
"""Trace first nonfinite synthetic FP16 tensor on an allocated GPU."""
import argparse,json,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from phase3_gpu_smoke import build_config,training_sample
from craft_cr.experiment import make_model,forward_model

class FirstNonfinite(RuntimeError):pass
class Trace(TorchDispatchMode):
 def __init__(self):self.first=None
 def __torch_dispatch__(self,func,types,args=(),kwargs=None):
  result=func(*args,**(kwargs or {}))
  def inspect(x):
   if isinstance(x,torch.Tensor) and (x.is_floating_point() or x.is_complex()) and x.numel() and not torch.isfinite(x).all():
    self.first={'operator':str(func),'shape':list(x.shape),'dtype':str(x.dtype),'finite_count':int(torch.isfinite(x).sum()),'elements':x.numel()};raise FirstNonfinite(str(func))
   if isinstance(x,(tuple,list)):
    for y in x:inspect(y)
  inspect(result);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--size',type=int,default=32);p.add_argument('--tiny',action='store_true');a=p.parse_args();out=Path(a.output)
 if out.exists():raise FileExistsError(out)
 if a.device=='cuda' and not torch.cuda.is_available():raise SystemExit('No GPU allocation')
 device=torch.device(a.device);torch.set_num_threads(2);out.mkdir(parents=True);reports=[]
 for name in ('A1','C3'):
  torch.manual_seed(42);model=make_model(build_config(name,a.tiny)).to(device).eval();batch,_=training_sample(device,True,a.size);tracer=Trace();result={'model':name,'size':a.size,'input':'synthetic','precision':'fp16'}
  try:
   with torch.no_grad(),torch.autocast(device_type=a.device,dtype=torch.float16),tracer:pred,_=forward_model(model,batch)
   result.update(status='no_nonfinite_detected',output_shape=list(pred.shape))
  except FirstNonfinite:result.update(status='nonfinite_detected',first=tracer.first)
  except Exception as e:result.update(status='error',reason=str(e),traceback=traceback.format_exc())
  reports.append(result);print(json.dumps(result),flush=True)
 (out/'fp16_trace.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
