import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

def test_training_and_resume_with_synthetic_data(tmp_path):
    root=Path(__file__).resolve().parents[1]
    rows=[]
    for split in ('train','val'):
        path=tmp_path/f'{split}.npz'
        np.savez(path,sar=np.full((2,8,8),-12,dtype='float32'),cloudy=np.full((13,8,8),4000,dtype='float32'),target=np.full((13,8,8),3500,dtype='float32'))
        rows.append({'path':str(path),'roi':split,'split':split})
    manifest=tmp_path/'samples.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','roi','split']);w.writeheader();w.writerows(rows)
    output=tmp_path/'output'
    cmd=[sys.executable,str(root/'scripts/train.py'),'--manifest',str(manifest),'--output',str(output),'--crop-size','8','--small']
    subprocess.run(cmd+['--epochs','1'],cwd=root,check=True,capture_output=True,text=True)
    subprocess.run(cmd+['--epochs','2','--resume',str(output/'last.pt')],cwd=root,check=True,capture_output=True,text=True)
    checkpoint=torch.load(output/'last.pt',map_location='cpu',weights_only=False)
    assert checkpoint['epoch']==1 and len((output/'history.csv').read_text().splitlines())==3
    warm=tmp_path/'warm'
    warm_cmd=[sys.executable,str(root/'scripts/train.py'),'--manifest',str(manifest),'--output',str(warm),'--crop-size','8','--small','--epochs','1','--init-weights',str(output/'best.pt')]
    subprocess.run(warm_cmd,cwd=root,check=True,capture_output=True,text=True)
    config=json.loads((warm/'run_config.json').read_text())
    assert config['initial_weights']==str((output/'best.pt').resolve())
    assert torch.load(warm/'last.pt',map_location='cpu',weights_only=False)['epoch']==0

def test_opt_in_mask_and_source_projection_round_trip(tmp_path):
    root=Path(__file__).resolve().parents[1];rows=[]
    for split in ('train','val'):
        path=tmp_path/(split+'.npz');optical=np.full((13,8,8),4000,dtype='float32');optical[:,2,2]=np.nan
        np.savez(path,sar=np.full((2,8,8),-12,dtype='float32'),cloudy=optical,target=np.full((13,8,8),3500,dtype='float32'))
        rows.append({'path':str(path),'roi':split,'split':split})
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    out=tmp_path/'run'
    cmd=[sys.executable,str(root/'scripts/train.py'),'--manifest',str(manifest),'--output',str(out),'--crop-size','8','--small','--epochs','1','--input-mask-policy','attention_v1','--single-scale-projection','source_v2']
    subprocess.run(cmd,cwd=root,check=True,capture_output=True,text=True)
    ckpt=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    assert ckpt['input_mask_policy']=='attention_v1' and ckpt['model_config']['single_scale_projection']=='source_v2'
    assert not any(k.endswith('attn.proj.weight') for k in ckpt['model'])
