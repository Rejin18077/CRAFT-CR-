import csv
import importlib.util
from pathlib import Path
import numpy as np
import torch
from craft_cr import CraftCR

def test_evaluation_uses_saved_model_and_preserves_cohorts(tmp_path):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('eval_c3',root/'scripts/evaluate_c3.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    npz=tmp_path/'sample.npz';np.savez(npz,sar=np.full((2,256,256),-12,dtype=np.float32),cloudy=np.full((13,256,256),4000,dtype=np.float32),target=np.full((13,256,256),3500,dtype=np.float32))
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','roi','season','cohort','path']);w.writeheader();w.writerow({'id':'test','roi':'r','season':'spring','cohort':'new_scene_holdout','path':str(npz)})
    cfg={'channels':8,'blocks':(1,1,1,1,1),'heads':(2,2,2,2,2),'scales':(3,)}
    model=CraftCR(**cfg);checkpoint=tmp_path/'model.pt';torch.save({'model':model.state_dict(),'model_config':cfg},checkpoint)
    result=mod.evaluate(checkpoint,manifest,tmp_path/'out','cpu')
    assert result['new_scene_holdout']['n']==1 and np.isfinite(result['new_scene_holdout']['mae'])
    assert (tmp_path/'out/per_sample.csv').exists()
