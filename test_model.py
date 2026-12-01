from pathlib import Path
import torch
from craft_cr import CraftCR

def test_c3_forward_and_gradients():
    torch.set_num_threads(1); torch.manual_seed(2)
    model=CraftCR(channels=8,blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=(3,))
    o=torch.rand(1,13,8,8); s=torch.rand(1,2,8,8)
    y,aux=model(o,s); assert y.shape==o.shape and aux['M'].shape==(1,1,8,8)
    assert len(aux['R'])==len(aux['G'])==len(aux['fused'])==3
    y.mean().backward()
    assert model.optical_stem.weight.grad.abs().sum()>0
    assert model.sar_stem.weight.grad.abs().sum()>0

def test_saved_pilot_weights_load_strictly():
    path=Path(__file__).resolve().parents[1]/'checkpoints/c3_pilot_best.pt'
    model=CraftCR()
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model'],strict=True)
