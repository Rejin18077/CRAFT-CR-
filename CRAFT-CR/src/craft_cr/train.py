import random
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import numpy as np
import torch
from .losses import masked_l1,sam_loss,mask_loss
from .experiment import forward_model

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)

def compute_loss(model,batch,weights=None):
    weights=weights or {}
    prediction,aux=forward_model(model,batch); valid=batch['valid_mask']; target=batch['s2_clear']
    prediction=prediction.float(); target=target.float(); valid=valid.float()
    components={'l1':masked_l1(prediction,target,valid)}
    if weights.get('sam',0): components['sam']=sam_loss(prediction,target,valid)*weights['sam']
    label=batch.get('mask_for_training')
    if label is not None:
        if weights.get('cloud',0): components['cloud']=weights['cloud']*masked_l1(prediction,target,valid*label)
        if weights.get('clear',0): components['clear']=weights['clear']*masked_l1(prediction,target,valid*(1-label))
        if weights.get('mask',0):
            if 'mask_logits' not in aux: raise ValueError('mask loss requested but model has no mask logits')
            components['mask']=weights['mask']*mask_loss(aux['mask_logits'].float(),label,valid)
    elif any(weights.get(k,0) for k in ('cloud','clear','mask')): raise ValueError('mask loss requested without training mask provenance')
    loss=sum(components.values())
    if not torch.isfinite(loss): raise FloatingPointError('non-finite training loss')
    return loss,components

def step(model,batch,optimizer,weights=None):
    model.train(); optimizer.zero_grad(set_to_none=True)
    loss,_=compute_loss(model,batch,weights)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step(); return loss.item()

def save_checkpoint(path,model,optimizer,epoch,config,extra=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'config':config,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
    if extra: state.update(extra)
    temp=path.with_name(path.name+'.tmp')
    torch.save(state,temp); temp.replace(path)

def load_checkpoint(path,model,optimizer=None):
    data=torch.load(path,map_location='cpu',weights_only=False); model.load_state_dict(data['model'],strict=True)
    if optimizer is not None: optimizer.load_state_dict(data['optimizer'])
    torch.set_rng_state(data['torch_rng']); np.random.set_state(data['numpy_rng']); random.setstate(data['python_rng'])
    if data.get('cuda_rng') is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(data['cuda_rng'])
    return data
