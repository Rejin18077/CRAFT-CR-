import csv,importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('compare_preservation',ROOT/'scripts/compare_preservation.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def test_preservation_formula():
    o=torch.tensor([[[[.2,.3]]]]);raw=torch.tensor([[[[.8,.9]]]]);m=torch.tensor([[[[0.,1.]]]])
    torch.testing.assert_close(mod.preserve(o,raw,m),torch.tensor([[[[.2,.9]]]]))

def test_masks_require_review_and_allow_unknown(tmp_path):
    path=tmp_path/'mask.npy';np.save(path,np.array([[0]*64]*64,dtype='uint8'))
    manifest=tmp_path/'review.csv'
    fields=['sample_id','mask_path','mask_provenance','reviewer','verified']
    def write(verified,reviewer='independent reviewer'):
        with manifest.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow({'sample_id':'a','mask_path':str(path),'mask_provenance':'manual optical annotation','reviewer':reviewer,'verified':verified})
    write('no')
    with pytest.raises(ValueError,match='No reviewed masks'):mod.load_reviewed_masks(manifest)
    write('yes','')
    with pytest.raises(ValueError,match='provenance and reviewer'):mod.load_reviewed_masks(manifest)
    write('yes');labels=np.zeros((64,64),dtype='uint8');labels[0,0]=255;np.save(path,labels)
    assert mod.load_reviewed_masks(manifest)['a'][0][0,0]==255

def test_end_to_end_synthetic_comparison_without_training(tmp_path,monkeypatch):
    from torch import nn
    class FakeC3(nn.Module):
        def forward(self,optical,sar):
            return optical+.2,{'M':torch.full_like(optical[:,:1],.5)}
    fake_checkpoints={}
    for seed in ('seed42','seed123','seed2024'):
        path=tmp_path/(seed+'.pt');torch.save({'model':{}},path);fake_checkpoints[seed]=path
    monkeypatch.setattr(mod,'CHECKPOINTS',fake_checkpoints)
    monkeypatch.setattr(mod,'CraftCR',FakeC3)
    patch=tmp_path/'sample.npz'
    np.savez(patch,sar=np.full((2,256,256),-12,dtype='float32'),cloudy=np.full((13,256,256),4000,dtype='float32'),target=np.full((13,256,256),4000,dtype='float32'))
    manifest=tmp_path/'samples.csv'
    with manifest.open('w',newline='') as f:
        fields=['id','roi','season','cohort','path'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow({'id':'sample','roi':'r','season':'spring','cohort':'new_scene_holdout','path':str(patch)})
    labels=np.zeros((64,64),dtype='uint8');labels[0,0]=1;labels[0,1]=255
    mask=tmp_path/'mask.npy';np.save(mask,labels);masks=tmp_path/'masks.csv'
    with masks.open('w',newline='') as f:
        fields=['sample_id','mask_path','mask_provenance','reviewer','verified'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow({'sample_id':'sample','mask_path':str(mask),'mask_provenance':'independent test annotation','reviewer':'test','verified':'yes'})
    result,summary=mod.run(manifest,tmp_path/'out','cpu',masks)
    assert len(result)==len(summary)==3
    assert abs(result[0]['off_mae']-.2)<1e-6 and abs(result[0]['on_mae']-.1)<1e-6
    assert result[0]['cloud_pixels']==1 and result[0]['clear_pixels']==4094
    assert (tmp_path/'out/images/sample.png').is_file()
