#!/usr/bin/env python3
"""Read-only Phase 4 config/data/budget validation; never loads candidate test pixels."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import yaml
from craft_cr.phase2b_data import verify_manifest_freeze,validate_manifests
from craft_cr.experiment import make_loader

def validate(allow_pending=False,require_empty=False):
 models=('A1','B','C1','C2','C3');seeds=(42,123,2024);base=None;outputs=set();orders={}
 results=json.loads((ROOT/'outputs/phase3b/20261114T194951Z_13652/stability.json').read_text())
 assert {(r['model'],r['precision']) for r in results if r['status']=='passed' and len(r['updates'])==4}=={(m,p) for m in models for p in ('fp32','bf16')}
 assert json.loads((ROOT/'outputs/phase3b/20261114T194951Z_13652/trainer_resume.json').read_text())['status']=='passed'
 for seed in seeds:
  for name in models:
   cfg=yaml.safe_load((ROOT/f'configs/phase4_v1/{name}_seed{seed}.yaml').read_text())
   assert cfg['model']==name and cfg['seed']==seed and cfg['official_weights'] is None
   assert cfg['experiment_ready']==(seed==42 and not allow_pending)
   assert cfg['output_dir'] not in outputs;outputs.add(cfg['output_dir'])
   if require_empty:assert not Path(cfg['output_dir']).exists(),f"Output path already exists: {cfg['output_dir']}"
   expected={'mode':'phase2b_mirror','crop_size':256,'input_mask_policy':'none','preserve':False,'single_scale_projection':'legacy_v1','augment':True,'batch_size':1,'accumulate_steps':2,'epochs':20,'fixed_budget':True,'amp':False,'learning_rate':0.0001,'weight_decay':0.0001,'milestones':[10,16],'lr_gamma':0.5,'workers':0,'loss_weights':{},'expected_counts':{'train':512,'val':128,'test':128}}
   for key,value in expected.items():assert cfg[key]==value,(name,seed,key,cfg.get(key))
   assert 'steps_per_epoch' not in cfg and not cfg.get('early_stopping_patience')
   common={k:v for k,v in cfg.items() if k not in ('model','seed','output_dir','experiment_ready')}
   if base is None:base=common
   assert common==base,(name,seed,'different settings')
   paths={s:cfg[s+'_manifest'] for s in ('train','val','test')};verify_manifest_freeze(paths,cfg['manifest_freeze'],cfg['prior_use_inventory'])
   loader=make_loader(cfg,'train',shuffle=True);order=list(iter(loader.sampler))
   assert len(order)==len(set(order))==512
   if seed not in orders:orders[seed]=order
   assert order==orders[seed],(name,seed,'sampler differs')
   assert len(make_loader(cfg,'val'))==128
 print('PASS: 15 configs, 5 models/3 seeds; same per-seed order, 512 train, 128 validation, 20 epochs, 5120 updates; frozen manifest hashes match; candidate test pixels not read.')
if __name__=='__main__':validate(allow_pending='--pending' in sys.argv,require_empty='--require-empty' in sys.argv)
