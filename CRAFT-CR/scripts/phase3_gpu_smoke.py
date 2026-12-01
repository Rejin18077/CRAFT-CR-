#!/usr/bin/env python3
"""Short from-scratch five-model GPU smoke on one frozen training sample; no test pixels."""
import argparse,gc,hashlib,json,os,sys,tempfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch,yaml
from craft_cr.experiment import make_model,make_loader,to_device,forward_model
from craft_cr.losses import masked_l1
from craft_cr.train import seed_all,save_checkpoint,load_checkpoint
from craft_cr.phase2b_data import verify_manifest_freeze
MODELS=('A1','B','C1','C2','C3')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def sync(device):
 if device.type=='cuda':torch.cuda.synchronize(device)
def elapsed(device,fn):
 sync(device);start=time.perf_counter();value=fn();sync(device);return value,time.perf_counter()-start

def env_info(device):
 data={'torch':torch.__version__,'torch_cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'device':str(device),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'gpu':'not available','bf16_supported':False,'fp16_supported':'not tested'}
 if device.type=='cuda':
  prop=torch.cuda.get_device_properties(device);free,total=torch.cuda.mem_get_info(device);data.update(gpu=prop.name,compute_capability=[prop.major,prop.minor],vram_total_bytes=total,vram_free_bytes=free,bf16_supported=torch.cuda.is_bf16_supported(),fp16_supported='requires numerical smoke test')
 return data

def build_config(name,tiny=False):
 cfg=yaml.safe_load((ROOT/f'configs/phase2b_draft/{name}.yaml').read_text());cfg.update(device='cpu',augment=False)
 if tiny:cfg.update(channels=8,blocks=[1]*5,heads=[2]*5,scales=[3],tiny_baseline=True)
 return cfg

def training_sample(device,synthetic,size):
 if synthetic:
  torch.manual_seed(90);batch={'s2_cloudy':torch.rand(1,13,size,size),'s1_sar':torch.rand(1,2,size,size),'s2_clear':torch.rand(1,13,size,size),'valid_mask':torch.ones(1,1,size,size),'input_valid_mask':torch.ones(1,1,size,size),'sample_id':['synthetic'],'roi':['synthetic']}
  return to_device(batch,device),None
 cfg=build_config('C3');paths={s:cfg[s+'_manifest'] for s in ('train','val','test')}
 verify_manifest_freeze(paths,cfg['manifest_freeze'],cfg['prior_use_inventory'])
 if size!=256:raise ValueError('Real-data GPU smoke must use full 256x256 training patches')
 batch=next(iter(make_loader(cfg,'train',shuffle=False)))
 if tuple(batch['s2_cloudy'].shape)!=(1,13,256,256) or tuple(batch['s1_sar'].shape)!=(1,2,256,256) or tuple(batch['s2_clear'].shape)!=(1,13,256,256):raise ValueError('Unexpected input shapes')
 return to_device(batch,device),{s:digest(p) for s,p in paths.items()}

def run_case(name,precision,batch,device,updates,tiny,reference=None):
 seed_all(42);cfg=build_config(name,tiny);model=make_model(cfg).to(device).train();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
 enabled=precision!='fp32';dtype=torch.bfloat16 if precision=='bf16' else torch.float16;scaler=torch.amp.GradScaler('cuda',enabled=precision=='fp16')
 if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
 results=[];first_output=first_grad=None;grad_name=None
 for index in range(updates):
  total_start=time.perf_counter();sync(device);optimizer.zero_grad(set_to_none=True)
  def fwd():
   with torch.autocast(device_type=device.type,enabled=enabled,dtype=dtype):pred,_=forward_model(model,batch)
   loss=masked_l1(pred.float(),batch['s2_clear'].float(),batch['valid_mask'].float())
   return pred,loss
  (pred,loss),forward_s=elapsed(device,fwd)
  if pred.shape!=batch['s2_clear'].shape or not torch.isfinite(pred).all() or not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss or output / invalid output shape')
  _,backward_s=elapsed(device,lambda:scaler.scale(loss).backward());scaler.unscale_(optimizer)
  participating=[];missing=[]
  for n,p in model.named_parameters():
   if p.requires_grad and p.grad is None:missing.append(n)
   elif p.grad is not None:
    if not torch.isfinite(p.grad).all():raise FloatingPointError(f'Nonfinite gradient: {n}')
    participating.append((n,p))
  if not participating:raise RuntimeError('No active gradients')
  grad_name,tracked=participating[0]
  if index==0:first_output=pred.detach().float().cpu();first_grad=tracked.grad.detach().float().cpu()
  before=tracked.detach().clone();before_scale=scaler.get_scale()
  def update():
   torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);scaler.step(optimizer);scaler.update()
  _,optimizer_s=elapsed(device,update);sync(device);total_s=time.perf_counter()-total_start
  changed=not torch.equal(before,tracked.detach());scale_dropped=scaler.get_scale()<before_scale
  if not changed or scale_dropped:raise FloatingPointError('Optimizer update skipped or tracked parameter did not change')
  results.append({'step':index+1,'loss':float(loss.detach()),'forward_seconds':forward_s,'backward_seconds':backward_s,'optimizer_seconds':optimizer_s,'update_total_seconds':total_s,'tracked_parameter':grad_name,'optimizer_update_changed_parameter':changed,'gradient_participating_parameters':sum(p.numel() for _,p in participating),'parameters_without_gradient':sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and p.grad is None),'no_gradient_names':missing})
  print(f'  update {index+1}/{updates}: loss={loss.item():.6f}, total={total_s:.2f}s',flush=True)
 model.eval()
 with torch.no_grad():
  def infer():
   with torch.autocast(device_type=device.type,enabled=enabled,dtype=dtype):return forward_model(model,batch)[0]
  _,inference_s=elapsed(device,infer)
 report={'status':'passed','model':name,'precision':precision,'sample_id':batch['sample_id'][0],'input_optical_shape':list(batch['s2_cloudy'].shape),'input_sar_shape':list(batch['s1_sar'].shape),'output_shape':list(pred.shape),'registered_parameters':sum(p.numel() for p in model.parameters()),'registered_trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'updates':results,'inference_latency_seconds_single_unwarmed':inference_s,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,'peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,'timing_caveat':'Synchronized wall-clock; first update includes initialization/cold-start effects. Same resident batch; excludes real DataLoader and epoch validation.'}
 if reference is not None:
  refout,refgrad,refloss=reference;out_mae=(first_output-refout).abs().mean().item();den=refout.abs().mean().item()+1e-8;grad_mae=(first_grad-refgrad).abs().mean().item();gden=refgrad.abs().mean().item()+1e-8
  report['fp32_comparison']={'output_relative_mean_abs_difference':out_mae/den,'tracked_gradient_relative_mean_abs_difference':grad_mae/gden,'loss_relative_difference':abs(results[0]['loss']-refloss)/(abs(refloss)+1e-8),'tracked_gradient_parameter':grad_name,'interpretation':'Descriptive small-batch comparison; no validated universal acceptable threshold. Expert review required.'}
 return report,(first_output,first_grad,results[0]['loss'])

def checkpoint_probe(batch,device,tiny,manifest_hashes,output):
 seed_all(77);cfg=build_config('C3',tiny);cfg['checkpoint_probe']='synthetic_cpu' if tiny else 'one_real_training_batch';model=make_model(cfg).to(device).train();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4);scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,[1],gamma=.5);scaler=torch.amp.GradScaler('cuda',enabled=False)
 sources=[ROOT/'scripts/phase3_gpu_smoke.py']+[ROOT/'src/craft_cr'/n for n in ('models.py','phase2b_data.py','experiment.py','train.py','official_attcr.py','data.py')]+[ROOT.parent/'CRAFT-CR-Proposed/src/craft_cr'/n for n in ('blocks.py','attention.py','losses.py','preprocessing.py','validity.py')]
 source_hashes={str(p):digest(p) for p in sources};preprocess={'optical':'clip 0..10000 /10000','sar':'first clip -25..0, second -35..0, map 0..2; units unverified','crop':list(batch['s2_cloudy'].shape[-2:]),'input_mask_policy':'none','preservation':False,'single_scale_projection':'legacy_v1'}
 def step(m,opt,sch):
  opt.zero_grad(set_to_none=True);pred,_=forward_model(m,batch);loss=masked_l1(pred.float(),batch['s2_clear'].float(),batch['valid_mask'].float());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step();sch.step();return float(loss.detach())
 with tempfile.TemporaryDirectory(prefix='resume_check_',dir=output) as tmp:
  step(model,optimizer,scheduler);ckpt=Path(tmp)/'probe.pt';save_checkpoint(ckpt,model,optimizer,0,cfg,{'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'global_step':1,'manifest_hashes':manifest_hashes,'preprocessing':preprocess,'source_hashes':source_hashes})
  expected_loss=step(model,optimizer,scheduler);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};del model,optimizer,scheduler;gc.collect()
  if device.type=='cuda':torch.cuda.empty_cache()
  if source_hashes!={str(p):digest(p) for p in sources}:raise ValueError('Source changed during resume probe')
  if manifest_hashes is not None:
   cfgcheck=build_config('C3');paths={s:cfgcheck[s+'_manifest'] for s in ('train','val','test')};verify_manifest_freeze(paths,cfgcheck['manifest_freeze'],cfgcheck['prior_use_inventory'])
   if manifest_hashes!={s:digest(p) for s,p in paths.items()}:raise ValueError('Manifest changed during resume probe')
  resumed=make_model(cfg).to(device).train();opt=torch.optim.AdamW(resumed.parameters(),lr=1e-4);sch=torch.optim.lr_scheduler.MultiStepLR(opt,[1],gamma=.5);state=load_checkpoint(ckpt,resumed,opt)
  if state['config']!=cfg or state['source_hashes']!=source_hashes or state['manifest_hashes']!=manifest_hashes:raise ValueError('Checkpoint provenance differs')
  sch.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler']);actual_loss=step(resumed,opt,sch)
  maxdiff=max((v.detach().cpu()-expected[k]).abs().max().item() for k,v in resumed.state_dict().items());tol=1e-6
  if maxdiff>tol or abs(actual_loss-expected_loss)>tol:raise AssertionError(f'Checkpoint continuation differs: {maxdiff}')
 return {'status':'passed','precision':'fp32','sample_id':batch['sample_id'][0],'steps_before_checkpoint':1,'steps_after_resume':1,'max_weight_absolute_difference':maxdiff,'loss_absolute_difference':abs(actual_loss-expected_loss),'tolerance':tol,'limitations':'Single repeated batch, no DataLoader/augmentation/epoch transition. Dedicated temporary probe; full trainer resume provenance must also be validated separately.'}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--synthetic',action='store_true');p.add_argument('--tiny',action='store_true');p.add_argument('--size',type=int,default=256);p.add_argument('--updates',type=int,default=2);p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));p.add_argument('--precisions',nargs='+',choices=['fp32','bf16','fp16'],default=['fp32','bf16','fp16']);a=p.parse_args()
 if a.device=='cpu' and (not a.synthetic or not a.tiny):raise SystemExit('CPU is limited to --synthetic --tiny smoke checks')
 if a.device=='cuda' and not torch.cuda.is_available():raise SystemExit('No active CUDA allocation. Run the foreground srun command from the report.')
 if a.updates<1 or a.updates>4:raise ValueError('updates must be 1–4')
 if not a.synthetic and (a.tiny or a.size!=256):raise ValueError('Real smoke requires full architectures and 256x256')
 out=Path(a.output)
 if out.exists():raise FileExistsError(f'Refusing overwrite: {out}')
 out.mkdir(parents=True);device=torch.device(a.device);torch.set_num_threads(2);environment=env_info(device);batch,manifests=training_sample(device,a.synthetic,a.size)
 print('Using one fixed',batch['sample_id'][0],'training sample for all cases; candidate test pixels are not loaded.',flush=True)
 summary={'environment':environment,'sample_id':batch['sample_id'][0],'manifest_hashes':manifests,'training_policy':{'seed':42,'input_mask_policy':'none','preservation':False,'single_scale_projection':'legacy_v1','microbatch':1,'pretrained_weights':False,'smoke_lr':1e-4,'preprocessing':'shared Phase 2B loader; SAR units and geographic metadata unverified'},'results':[],'checkpoint_resume':{'status':'pending'},'native_cuda_parity':'Run phase3_cuda_parity.py separately','caveat':'Smoke only; do not infer generalization, final hyperparameters, or official benchmark equivalence.'}
 for name in a.models:
  reference=None
  for precision in a.precisions:
   if precision=='bf16' and (device.type!='cuda' or not environment['bf16_supported']):summary['results'].append({'model':name,'precision':precision,'status':'unsupported','reason':'BF16 not reported by current CUDA device'});continue
   if precision=='fp16' and device.type!='cuda':summary['results'].append({'model':name,'precision':precision,'status':'unsupported','reason':'FP16 AMP probe requires CUDA'});continue
   print(f'{name} {precision}: running {a.updates} from-scratch updates',flush=True)
   try:
    result,current=run_case(name,precision,batch,device,a.updates,a.tiny,reference)
    if precision=='fp32':reference=current
   except Exception as e:
    result={'model':name,'precision':precision,'status':'failed','reason':f'{type(e).__name__}: {e}','traceback':traceback.format_exc()};print(result['reason'],flush=True)
   summary['results'].append(result);(out/'smoke_results.json').write_text(json.dumps(summary,indent=2));gc.collect()
   if device.type=='cuda':torch.cuda.empty_cache()
 try:summary['checkpoint_resume']=checkpoint_probe(batch,device,a.tiny,manifests,out)
 except Exception as e:summary['checkpoint_resume']={'status':'failed','reason':f'{type(e).__name__}: {e}','traceback':traceback.format_exc()}
 (out/'smoke_results.json').write_text(json.dumps(summary,indent=2));print('Smoke results:',out/'smoke_results.json',flush=True)
 if any(r['status']=='failed' for r in summary['results']) or summary['checkpoint_resume']['status']!='passed':raise SystemExit('One or more smoke checks failed; inspect results before any training.')
if __name__=='__main__':main()
