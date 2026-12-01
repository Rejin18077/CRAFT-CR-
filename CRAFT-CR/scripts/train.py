#!/usr/bin/env python3
"""Seeded training with optional mixed precision, accumulation, and safe resume."""
import argparse,csv,hashlib,json,platform,subprocess,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import yaml,torch
from craft_cr.experiment import make_model,make_loader,to_device,write_json,forward_model
from craft_cr.train import seed_all,compute_loss,save_checkpoint,load_checkpoint
from craft_cr.losses import masked_l1

def run(cfg,resume=None):
    if cfg.get('experiment_ready') is False:raise ValueError('Experiment configuration is a Phase 2B draft; finalize data and Phase 3 training settings first')
    torch.set_num_threads(cfg.get('threads',1));seed_all(cfg.get('seed',42));device=torch.device(cfg.get('device','cpu'))
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; choose device: cpu for debugging')
    accum=int(cfg.get('accumulate_steps',1))
    if accum<1:raise ValueError('accumulate_steps must be positive')
    amp=bool(cfg.get('amp',False));amp_name=cfg.get('amp_dtype','float16')
    if amp_name not in ('float16','bfloat16'):raise ValueError('amp_dtype must be float16 or bfloat16')
    amp_dtype={'float16':torch.float16,'bfloat16':torch.bfloat16}[amp_name]
    if amp and device.type!='cuda':raise ValueError('AMP in this workflow requires CUDA')
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    if not resume and ((out/'last.pt').exists() or (out/'history.csv').exists()):raise FileExistsError(f'Existing run in {out}; choose a new output or explicitly resume')
    manifest=Path(cfg['manifest']) if cfg.get('manifest') else None
    manifest_hash=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest else None
    manifest_hashes={}
    if cfg.get('mode')=='phase2b_mirror':
        manifest_hashes={part:hashlib.sha256(Path(cfg[part+'_manifest']).read_bytes()).hexdigest() for part in ('train','val','test')}
        if cfg.get('prior_use_inventory'):manifest_hashes['prior_use_inventory']=hashlib.sha256(Path(cfg['prior_use_inventory']).read_bytes()).hexdigest()
        if cfg.get('manifest_freeze'):manifest_hashes['manifest_freeze']=hashlib.sha256(Path(cfg['manifest_freeze']).read_bytes()).hexdigest()
        manifest_hash=hashlib.sha256(json.dumps(manifest_hashes,sort_keys=True).encode()).hexdigest()
    model=make_model(cfg).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg.get('learning_rate',1e-4),weight_decay=cfg.get('weight_decay',1e-4))
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=cfg.get('milestones',[]),gamma=cfg.get('lr_gamma',0.5))
    scaler=torch.amp.GradScaler('cuda',enabled=amp and amp_dtype==torch.float16);start=0;best=float('inf');stale=0;history=[];history_path=out/'history.csv';global_step=0
    mutable_config={'output_dir'} if cfg.get('fixed_budget',False) else {'epochs','output_dir'}
    config_identity=hashlib.sha256(json.dumps({k:v for k,v in cfg.items() if k not in mutable_config},sort_keys=True).encode()).hexdigest()
    root=Path(__file__).resolve().parents[1];shared=root.parent/'CRAFT-CR-Proposed'
    files=[root/'scripts/train.py']+[root/'src/craft_cr'/name for name in ('models.py','metrics.py','experiment.py','data.py','phase2b_data.py','train.py','official_attcr.py')]+[shared/'src/craft_cr'/name for name in ('attention.py','blocks.py','validity.py','losses.py','preprocessing.py')]
    files += [root/'external/ATT-CR/basicsr/models/archs'/name for name in ('ATT_CR_Model.py','causal_linear_attention.py')]+[root/'external/ATT-CR/basicsr/models/feature_maps/base.py']
    source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}
    if resume:
        provenance_path=out/'provenance.json'
        if not provenance_path.is_file():raise FileNotFoundError('Resume requires provenance.json; refusing unsafe resume')
        original=json.loads(provenance_path.read_text())
        if original.get('file_sha256')!=source_hashes:raise ValueError('Source provenance missing or changed; refusing unsafe resume')
        if original.get('config_sha256')!=config_identity:raise ValueError('Configuration provenance missing or changed; refusing unsafe resume')
        if original.get('manifest_sha256')!=manifest_hash or original.get('split_manifest_sha256')!=manifest_hashes:raise ValueError('Manifest provenance missing or changed; refusing unsafe resume')
        preview=torch.load(resume,map_location='cpu',weights_only=False)
        required=('config','scheduler','scaler','manifest_sha256','source_sha256','config_sha256','global_step','torch_rng','numpy_rng','python_rng','sampler_state')
        if any(key not in preview for key in required):raise ValueError('Checkpoint lacks required resume provenance or state')
        if preview['source_sha256']!=source_hashes or preview['config_sha256']!=config_identity or preview['manifest_sha256']!=manifest_hash:raise ValueError('Checkpoint provenance differs; refusing unsafe resume')
        if preview['sampler_state']!={'next_epoch':preview['epoch']+1,'epoch_boundary':True}:raise ValueError('Unsupported checkpoint sampler position')
    if resume:
        state=load_checkpoint(resume,model,opt);previous=state['config']
        for key in sorted((set(previous)|set(cfg)) - mutable_config):
            if previous.get(key)!=cfg.get(key):raise ValueError(f'Resume configuration differs: {key}')
        if state.get('manifest_sha256') and state['manifest_sha256']!=manifest_hash:raise ValueError('Resume manifest content differs')
        if state.get('scheduler') is not None:scheduler.load_state_dict(state['scheduler'])
        if state.get('scaler') is not None:scaler.load_state_dict(state['scaler'])
        start=state['epoch']+1;best=state.get('best_val',float('inf'));stale=state.get('stale_epochs',0);global_step=state['global_step']
        if not history_path.exists():raise FileNotFoundError('Resume requires existing history.csv')
        with history_path.open(newline='') as f:history=list(csv.DictReader(f))
        # A crash may occur after checkpoint write but before history write. Preserve only committed epochs.
        history=[row for row in history if int(row['epoch'])<start]
        if len(history)!=start:raise RuntimeError('History and checkpoint disagree; cannot resume safely')
        if best==float('inf') and history:best=min(float(x['val_l1']) for x in history)
    write_json(out/'config.json',cfg)
    def revision(path):
        result=subprocess.run(['git','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True)
        return result.stdout.strip() if result.returncode==0 else None
    provenance={'python':platform.python_version(),'torch':torch.__version__,'cuda_build':torch.version.cuda,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'manifest_sha256':manifest_hash,'split_manifest_sha256':manifest_hashes,'config_sha256':config_identity,'commits':{'project':revision(root),'attcr':revision(root/'external/ATT-CR') if (root/'external/ATT-CR').exists() else None},'file_sha256':source_hashes}
    if not resume: write_json(out/'provenance.json',provenance)
    elif (out/'provenance.json').exists():
        original=json.loads((out/'provenance.json').read_text())
        if original.get('file_sha256')!=provenance['file_sha256']: raise ValueError('Source files changed since this run began; refusing unsafe resume')
    val_loader=make_loader(cfg,'val')
    for epoch in range(start,cfg.get('epochs',1)):
        epoch_cfg=dict(cfg,seed=cfg.get('seed',42)+epoch);loader=make_loader(epoch_cfg,'train',shuffle=True)
        limit=min(len(loader),cfg.get('steps_per_epoch',len(loader)));totals=defaultdict(float);sample_order=[];model.train();opt.zero_grad(set_to_none=True)
        for index,batch in enumerate(loader):
            if index>=limit:break
            sample_order.extend(str(x) for x in batch.get('sample_id',[]))
            group_start=(index//accum)*accum;group_size=min(accum,limit-group_start)
            with torch.autocast(device_type=device.type,enabled=amp,dtype=amp_dtype):
                loss,parts=compute_loss(model,to_device(batch,device),cfg.get('loss_weights'))
            scaler.scale(loss/group_size).backward()
            if (index+1)%accum==0 or index+1==limit:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('gradient_clip',5.),error_if_nonfinite=True)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);global_step+=1
            totals['total']+=float(loss.detach())
            for key,value in parts.items():totals[key]+=float(value.detach())
            if (index+1)%cfg.get('progress_every',32)==0 or index+1==limit:print(f'epoch {epoch+1}: {index+1}/{limit} batches',flush=True)
        model.eval();vals=[]
        with torch.no_grad():
            for batch in val_loader:
                batch=to_device(batch,device)
                with torch.autocast(device_type=device.type,enabled=amp,dtype=amp_dtype):pred,_=forward_model(model,batch)
                vals.append(masked_l1(pred.float(),batch['s2_clear'].float(),batch['valid_mask'].float()).item())
        if not limit or not vals:raise ValueError('train or validation loader is empty')
        train_loss=totals['total']/limit;val_loss=sum(vals)/len(vals);improved=val_loss<best;best=min(best,val_loss);stale=0 if improved else stale+1
        history.append({'epoch':epoch,'train_l1':totals['l1']/limit,'train_total':train_loss,'train_sam':totals['sam']/limit,'train_cloud':totals['cloud']/limit,'train_clear':totals['clear']/limit,'train_mask':totals['mask']/limit,'val_l1':val_loss,'learning_rate':opt.param_groups[0]['lr'],'sample_order_sha256':hashlib.sha256(json.dumps(sample_order).encode()).hexdigest(),'global_step':global_step})
        print(f'epoch {epoch+1}: train={train_loss:.6f}, validation={val_loss:.6f}',flush=True)
        scheduler.step();extra={'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'best_val':best,'stale_epochs':stale,'manifest_sha256':manifest_hash,'source_sha256':source_hashes,'config_sha256':config_identity,'global_step':global_step,'sampler_state':{'next_epoch':epoch+1,'epoch_boundary':True}}
        # Write the history before checkpoint so the checkpoint is the commit point.
        with history_path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(history[-1]));writer.writeheader();writer.writerows(history)
        if improved:save_checkpoint(out/'best.pt',model,opt,epoch,cfg,extra)
        save_checkpoint(out/'last.pt',model,opt,epoch,cfg,extra)
        if cfg.get('early_stopping_patience') and stale>=cfg['early_stopping_patience']:
            print(f'Early stopping after {stale} epochs without validation improvement',flush=True);break
    return out/'best.pt'

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/debug.yaml');p.add_argument('--resume');args=p.parse_args()
    with open(args.config) as f:cfg=yaml.safe_load(f)
    run(cfg,args.resume)
if __name__=='__main__':main()
