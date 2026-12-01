#!/usr/bin/env python3
"""Run fixed configs on validation; test set requires a separate explicit command."""
import argparse,copy,csv,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import yaml
from train import run
from evaluate import run as evaluate
from validate_experiment import validate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/ablations.yaml'); args=p.parse_args()
    with open(args.config) as f: plan=yaml.safe_load(f)
    with open(plan['base_config']) as f: base=yaml.safe_load(f)
    if base.get('input_mask_policy','none')!='none' and any(name in ('A0','A1') for name in plan['models']):
        raise ValueError('The official A0/A1 adapter does not support attention_v1; use the same supported mask policy for every comparison model')
    if base.get('mode')=='full':
        print(validate(base['manifest'],require_training_masks='C7_MASK' in plan['models']),flush=True)
    for name in plan['models']:
        for seed in plan['seeds']:
            cfg=copy.deepcopy(base); variant='C7' if name.startswith('C7_') else name; cfg.update(model=variant,seed=seed,output_dir=f"{plan.get('output_root','outputs/ablations')}/{name}_seed{seed}")
            if name=='C7_MASK': cfg['loss_weights']={'cloud':1.0,'clear':1.0}
            if name=='C7_SAM': cfg['loss_weights']={'sam':0.1}
            if name=='A1':
                cfg['official_weights']=None
                if cfg['mode']=='synthetic': cfg['tiny_baseline']=True
            print(f'Running {name}, seed {seed}',flush=True)
            checkpoint=run(cfg)
            rows=evaluate(checkpoint,split='val')
            # Validation is used for checkpoint selection. No test evaluation occurs here.
            for row in rows: row.update(model=name,seed=seed)
            result=Path(cfg['output_dir'])/'validation_results.csv'
            with result.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            print(f'Validation summary {name} seed {seed}: MAE={statistics.fmean(r["mae"] for r in rows):.6f}; selection data, not test',flush=True)
if __name__=='__main__': main()
