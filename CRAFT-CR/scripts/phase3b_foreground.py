#!/usr/bin/env python3
"""User-run GPU stability and actual trainer epoch-boundary resume checks."""
import argparse,csv,gc,json,sys,tempfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import torch
from craft_cr.experiment import make_loader,make_model,to_device,forward_model
from craft_cr.losses import masked_l1
from craft_cr.train import seed_all
from phase3_gpu_smoke import build_config
from train import run

def compare(a,b,path='root'):
 if isinstance(a,torch.Tensor):
  torch.testing.assert_close(a,b,rtol=0,atol=1e-6,msg=lambda m:f'{path}: {m}');return
 if isinstance(a,dict):
  assert a.keys()==b.keys(),path
  for k in a:compare(a[k],b[k],f'{path}.{k}')
 elif isinstance(a,(tuple,list)):
  assert len(a)==len(b),path
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,f'{path}.{i}')
 elif hasattr(a,'shape') and hasattr(a,'dtype'):
  import numpy as np
  np.testing.assert_array_equal(a,b,err_msg=path)
 else:assert a==b,(path,a,b)

def stability(output,steps):
 device=torch.device('cuda');results=[]
 for name in ('A1','C3','B','C1','C2'):
  for precision in ('fp32','bf16'):
   if precision=='bf16' and not torch.cuda.is_bf16_supported():results.append(dict(model=name,precision=precision,status='unsupported'));continue
   cfg=build_config(name);cfg.update(device='cuda',augment=False,workers=0)
   seed_all(42);model=make_model(cfg).to(device).train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);loader=make_loader(cfg,'train',shuffle=False);records=[];torch.cuda.reset_peak_memory_stats()
   print(f'{name} {precision}: {steps} different training batches',flush=True)
   try:
    for i,b in enumerate(loader):
     if i>=steps:break
     b=to_device(b,device);opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
     with torch.autocast('cuda',enabled=precision=='bf16',dtype=torch.bfloat16): pred,_=forward_model(model,b)
     loss=masked_l1(pred.float(),b['s2_clear'].float(),b['valid_mask'].float())
     if pred.shape!=b['s2_clear'].shape or not torch.isfinite(pred).all() or not torch.isfinite(loss):raise FloatingPointError('invalid shape or nonfinite prediction or loss')
     loss.backward()
     grads=[p.grad for p in model.parameters() if p.grad is not None]
     if not grads or not all(torch.isfinite(g).all() for g in grads):raise FloatingPointError('missing or nonfinite gradients')
     tracked=next(p for p in model.parameters() if p.grad is not None);before=tracked.detach().clone()
     torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
     if torch.equal(before,tracked.detach()):raise RuntimeError('tracked parameter did not change')
     records.append(dict(sample_id=b['sample_id'][0],loss=loss.item(),seconds=time.perf_counter()-start));print(f"  {i+1}/{steps} {records[-1]['sample_id']} loss={loss.item():.6f} {records[-1]['seconds']:.2f}s",flush=True)
    assert len(records)==steps and len({x['sample_id'] for x in records})==steps
    result=dict(model=name,precision=precision,status='passed',updates=records,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
   except Exception as e:result=dict(model=name,precision=precision,status='failed',reason=str(e),traceback=traceback.format_exc(),updates=records)
   results.append(result);(output/'stability.json').write_text(json.dumps(results,indent=2));del model,opt,loader;gc.collect();torch.cuda.empty_cache()
 return results

def resume_probe(output,synthetic=False):
 cfg=build_config('C3',tiny=synthetic)
 cfg.update(experiment_ready=True,device='cpu' if synthetic else 'cuda',seed=42,threads=2,workers=0,batch_size=1,accumulate_steps=2,steps_per_epoch=4,epochs=2,augment=True,learning_rate=1e-4,weight_decay=1e-4,milestones=[1],lr_gamma=.5,amp=False,progress_every=1)
 if synthetic:cfg.update(mode='synthetic',size=8,samples=4)
 with tempfile.TemporaryDirectory(prefix='phase3b_resume_') as tmp:
  a=dict(cfg,output_dir=str(Path(tmp)/'continuous'));b=dict(cfg,epochs=1,output_dir=str(Path(tmp)/'resumed'))
  run(a);run(b);run(dict(b,epochs=2),str(Path(b['output_dir'])/'last.pt'))
  x=torch.load(Path(a['output_dir'])/'last.pt',map_location='cpu',weights_only=False);y=torch.load(Path(b['output_dir'])/'last.pt',map_location='cpu',weights_only=False)
  for key in ('model','optimizer','scheduler','scaler','global_step','sampler_state','torch_rng','cuda_rng','numpy_rng','python_rng','manifest_sha256','source_sha256','config_sha256'):compare(x[key],y[key],key)
  with open(Path(a['output_dir'])/'history.csv') as f:ha=list(csv.DictReader(f))
  with open(Path(b['output_dir'])/'history.csv') as f:hb=list(csv.DictReader(f))
  compare(ha,hb,'epoch_history_and_sample_order')
  result={'status':'passed','precision':'fp32','epochs':2,'batches_per_epoch':4,'gradient_accumulation':2,'global_step':x['global_step'],'tolerance':1e-6,'sample_order_hashes':[z['sample_order_sha256'] for z in ha],'limitation':'epoch-boundary restart, not mid-epoch; CPU vs GPU bitwise equality is not claimed'}
 (output/'trainer_resume.json').write_text(json.dumps(result,indent=2));return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=4);p.add_argument('--synthetic-cpu-resume',action='store_true');a=p.parse_args();out=Path(a.output)
 if out.exists():raise FileExistsError(out)
 out.mkdir(parents=True);torch.set_num_threads(2)
 if a.synthetic_cpu_resume:print(resume_probe(out,True));return
 if not torch.cuda.is_available():raise SystemExit('No CUDA allocation; run the foreground Slurm command')
 if not 2<=a.steps<=16:raise ValueError('steps must be 2 through 16')
 results=stability(out,a.steps)
 try:print('Actual trainer resume:',resume_probe(out),flush=True)
 except Exception as e:(out/'trainer_resume.json').write_text(json.dumps(dict(status='failed',reason=str(e),traceback=traceback.format_exc()),indent=2));raise
 if any(x['status']=='failed' for x in results):raise SystemExit('One or more stability checks failed')
if __name__=='__main__':main()
