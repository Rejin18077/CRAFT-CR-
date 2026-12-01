"""Configuration-driven experiment helpers."""
from pathlib import Path
import json
import torch
from torch.utils.data import DataLoader
from .data import SyntheticDataset,ManifestDataset,AlignedAugmentation,MirrorPilotDataset
from .phase2b_data import Phase2BMirrorDataset,verify_manifest_freeze
from .models import CraftCR
from .official_attcr import OfficialATTCR

def make_model(cfg):
    name=cfg['model']; c=cfg.get('channels',16)
    policy=cfg.get('input_mask_policy','none')
    if policy not in ('none','attention_v1'): raise ValueError('input_mask_policy must be none or attention_v1')
    if name in ('A0','A1'):
        if policy!='none': raise ValueError('Official A0/A1 has no source-compatible attention validity-mask policy; use none consistently for this comparison')
        kwargs={}
        if cfg.get('tiny_baseline',False): kwargs=dict(dim=8,num_blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=((3,),)*5)
        return OfficialATTCR(cfg.get('official_root','external/ATT-CR'),cfg.get('official_weights'),optical_only=name=='A0',**kwargs)
    modes={'B':'concat','C1':'gate','C2':'cloud','C3':'full','C4':'full','C5':'full','C6':'full','C7':'full'}
    if name not in modes: raise ValueError(f'unsupported model {name}; ensemble remains unimplemented')
    model=CraftCR(channels=c,mode=modes[name],preserve=cfg.get('preserve',False) or name=='C6',selector=name!='C4',triangular=name!='C5',scales=(1,) if name=='C5' else tuple(cfg.get('scales',[3])),blocks=tuple(cfg.get('blocks',[1,1,1,1,1])),heads=tuple(cfg.get('heads',[2,2,2,2,2])),single_scale_projection=cfg.get('single_scale_projection','legacy_v1'))
    model.input_mask_policy=policy
    return model

def forward_model(model,batch):
    policy=getattr(model,'input_mask_policy','none')
    if policy=='attention_v1':
        if 'input_valid_mask' not in batch: raise ValueError('attention_v1 requires input_valid_mask derived only from input observations')
        return model(batch['s2_cloudy'],batch['s1_sar'],input_valid_mask=batch['input_valid_mask'])
    return model(batch['s2_cloudy'],batch['s1_sar'])

def make_loader(cfg,split,shuffle=False):
    if cfg['mode']=='synthetic':
        length=cfg.get('samples',4); size=cfg.get('size',16); seeds={'train':0,'val':1000,'test':2000}
        dataset=SyntheticDataset(length,size,cfg.get('seed',42)+seeds[split])
    elif cfg['mode']=='mirror_pilot':
        dataset=MirrorPilotDataset(cfg['manifest'],split,cfg.get('crop_size',64))
    elif cfg['mode']=='phase2b_mirror':
        if cfg.get('input_mask_policy','none')!='none':raise ValueError('Phase 2B common policy is none for all models')
        if cfg.get('crop_size')!=256:raise ValueError('Phase 2B requires full 256x256 patches')
        paths={name:cfg[name+'_manifest'] for name in ('train','val','test')}
        if cfg.get('manifest_freeze'):verify_manifest_freeze(paths,cfg['manifest_freeze'],cfg.get('prior_use_inventory'))
        dataset=Phase2BMirrorDataset(paths,split,cfg.get('expected_counts',{'train':512,'val':128,'test':128}),cfg.get('seed',42),augment=bool(cfg.get('augment',False) and split=='train'),prior_use_inventory=cfg.get('prior_use_inventory'))
    elif cfg['mode'] in ('pilot','full'):
        if not cfg.get('manifest'): raise ValueError('pilot/full mode requires a verified ROI manifest')
        dataset=ManifestDataset(cfg['manifest'],split)
    else: raise ValueError('mode must be synthetic, mirror_pilot, phase2b_mirror, pilot, or full')
    if split=='train' and cfg.get('augment',False) and cfg['mode']!='phase2b_mirror': dataset=AlignedAugmentation(dataset)
    if split!='train' and shuffle:raise ValueError('Validation/test must not be shuffled')
    generator=torch.Generator().manual_seed(cfg.get('seed',42))
    return DataLoader(dataset,batch_size=cfg.get('batch_size',1),shuffle=shuffle,num_workers=cfg.get('workers',0),generator=generator,pin_memory=str(cfg.get('device','cpu')).startswith('cuda'))

def to_device(batch,device): return {k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}

def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,indent=2,allow_nan=True))
