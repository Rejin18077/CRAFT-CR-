"""Train only CRAFT-CR from an explicit NPZ manifest; no automatic downloads."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from craft_cr import CraftCR
from craft_cr.losses import masked_l1
from craft_cr.preprocessing import normalize_s1,normalize_s2

class Triplets(Dataset):
    def __init__(self,manifest,split,crop):
        with open(manifest,newline='') as f:
            all_rows=list(csv.DictReader(f))
        # Explicit scene identifiers prevent accidental scene overlap.
        by_roi={}
        for row in all_rows:
            if row['roi'] in by_roi and by_roi[row['roi']]!=row['split']:
                raise ValueError(f"ROI occurs in multiple splits: {row['roi']}")
            by_roi[row['roi']]=row['split']
        self.rows=[r for r in all_rows if r['split']==split]
        if not self.rows: raise ValueError(f'No {split} samples in manifest')
        self.crop=crop
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        with np.load(self.rows[index]['path'],allow_pickle=False) as src:
            a,b,c=[np.asarray(src[k],dtype=np.float32) for k in ('sar','cloudy','target')]
        if a.ndim!=3 or b.ndim!=3 or c.shape!=b.shape or a.shape[0]!=2 or b.shape[0]!=13 or a.shape[-2:]!=b.shape[-2:]:
            raise ValueError('Expected aligned CHW arrays sar=2, cloudy=13, target=13')
        h,w=a.shape[-2:]
        if self.crop>min(h,w): raise ValueError('Crop exceeds input dimensions')
        top=(h-self.crop)//2;left=(w-self.crop)//2
        a,b,c=[x[:,top:top+self.crop,left:left+self.crop] for x in (a,b,c)]
        input_valid=np.isfinite(a).all(0)&np.isfinite(b).all(0)
        valid=input_valid&np.isfinite(c).all(0)
        a,b,c=[torch.from_numpy(np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.).copy()) for x in (a,b,c)]
        return normalize_s2(b),normalize_s1(a),normalize_s2(c),torch.from_numpy(valid[None].astype('float32')),torch.from_numpy(input_valid[None].astype('float32'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,help='CSV columns path,roi,split; NPZ keys sar,cloudy,target in CHW order')
    p.add_argument('--output',default='outputs/c3');p.add_argument('--epochs',type=int,default=1);p.add_argument('--crop-size',type=int,default=64)
    p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=42);p.add_argument('--resume');p.add_argument('--init-weights',help='Initialize model weights only; optimizer and epoch start fresh');p.add_argument('--small',action='store_true',help='Tiny model for synthetic smoke checks')
    p.add_argument('--input-mask-policy',choices=['none','attention_v1'],default='none');p.add_argument('--single-scale-projection',choices=['legacy_v1','source_v2'],default='legacy_v1')
    a=p.parse_args(); random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA was requested but is unavailable')
    config={'channels':8,'blocks':(1,1,1,1,1),'heads':(2,2,2,2,2),'scales':(3,)} if a.small else {}
    if a.single_scale_projection!='legacy_v1':config['single_scale_projection']=a.single_scale_projection
    if a.resume and a.init_weights: raise ValueError('Choose resume or init-weights, not both')
    model=CraftCR(**config).to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);start=0;out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if not a.resume and any(out.iterdir()): raise FileExistsError(f'Output folder is not empty: {out}; choose a new output or explicitly resume')
    manifest_sha=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
    if a.init_weights:
        initial=torch.load(a.init_weights,map_location='cpu',weights_only=False)
        if (initial.get('model_config') or {})!=config: raise ValueError('Initialization model configuration differs')
        model.load_state_dict(initial['model'],strict=True)
    if not a.resume:
        (out/'run_config.json').write_text(json.dumps({'manifest':str(Path(a.manifest).resolve()),'manifest_sha256':manifest_sha,'crop_size':a.crop_size,'seed':a.seed,'model_config':config,'input_mask_policy':a.input_mask_policy,'preservation':False,'initial_weights':str(Path(a.init_weights).resolve()) if a.init_weights else None,'initial_weights_sha256':hashlib.sha256(Path(a.init_weights).read_bytes()).hexdigest() if a.init_weights else None,'optimizer':'new AdamW, lr=1e-4, weight_decay=1e-4'},indent=2))
    if a.resume:
        state=torch.load(a.resume,map_location='cpu',weights_only=False)
        run_config=out/'run_config.json'
        if run_config.exists():
            previous=json.loads(run_config.read_text())
            if previous['manifest_sha256']!=manifest_sha or previous['crop_size']!=a.crop_size or previous['seed']!=a.seed: raise ValueError('Resume manifest, crop size or seed differs from original run')
            if previous.get('input_mask_policy','none')!=a.input_mask_policy: raise ValueError('Resume input mask policy differs')
        if state.get('model_config',{})!=config: raise ValueError('Resume model configuration differs')
        model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);start=state['epoch']+1
        torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda' and state['cuda_rng'] is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
    train=Triplets(a.manifest,'train',a.crop_size);val=Triplets(a.manifest,'val',a.crop_size);best=float('inf')
    if a.resume: best=state.get('best_validation',best)
    history_file=out/'history.csv'
    if start and not history_file.exists(): raise FileNotFoundError('Resume requires existing history.csv in the output folder')
    for epoch in range(start,a.epochs):
        model.train(); losses=[]
        loader=DataLoader(train,batch_size=1,shuffle=True,generator=torch.Generator().manual_seed(a.seed+epoch))
        for step,(optical,sar,target,valid,input_valid) in enumerate(loader,1):
            optical,sar,target,valid,input_valid=(x.to(device) for x in (optical,sar,target,valid,input_valid))
            opt.zero_grad(set_to_none=True);prediction,_=model(optical,sar,input_valid_mask=input_valid if a.input_mask_policy=='attention_v1' else None);loss=masked_l1(prediction,target,valid)
            if not torch.isfinite(loss): raise FloatingPointError('non-finite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(loss.item())
            if step%32==0 or step==len(loader): print(f'epoch {epoch+1}: training {step}/{len(loader)} crops',flush=True)
        model.eval(); validation=[]
        with torch.no_grad():
            for optical,sar,target,valid,input_valid in DataLoader(val,batch_size=1):
                optical,sar,target,valid,input_valid=(x.to(device) for x in (optical,sar,target,valid,input_valid))
                validation.append(masked_l1(model(optical,sar,input_valid_mask=input_valid if a.input_mask_policy=='attention_v1' else None)[0],target,valid).item())
        train_loss=float(np.mean(losses));val_loss=float(np.mean(validation));improved=val_loss<best;best=min(best,val_loss)
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'model_config':config,'input_mask_policy':a.input_mask_policy,'epoch':epoch,'best_validation':best,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        torch.save(state,out/'last.pt')
        if improved: torch.save(state,out/'best.pt')
        with history_file.open('a' if epoch else 'w',newline='') as f:
            w=csv.writer(f)
            if epoch==0:w.writerow(['epoch','train_l1','val_l1'])
            w.writerow([epoch,train_loss,val_loss])
        print(f'epoch {epoch+1}: train L1={train_loss:.6f}, validation L1={val_loss:.6f}',flush=True)
if __name__=='__main__': main()
