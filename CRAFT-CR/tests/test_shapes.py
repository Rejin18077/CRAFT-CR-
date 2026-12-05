import torch
import pytest
from craft_cr.models import CraftCR

@pytest.mark.parametrize('mode',['concat','gate','cloud','full'])
def test_shapes_and_gradients(mode):
    torch.manual_seed(3); torch.set_num_threads(1)
    model=CraftCR(channels=8,mode=mode,scales=(3,)); o=torch.rand(1,13,8,8); s=torch.rand(1,2,8,8)
    y,aux=model(o,s); assert y.shape==o.shape and aux['M'].shape==(1,1,8,8)
    y.mean().backward(); assert model.sar_stem.weight.grad.abs().sum()>0 and model.optical_stem.weight.grad.abs().sum()>0
    with torch.no_grad(): y2,_=model(o,s+1)
    assert not torch.allclose(y,y2)

def test_checkpoint(tmp_path):
    from craft_cr.train import save_checkpoint,load_checkpoint
    torch.set_num_threads(1); model=CraftCR(channels=8); opt=torch.optim.AdamW(model.parameters()); model.eval()
    x=torch.rand(1,13,8,8); s=torch.rand(1,2,8,8)
    y,_=model(x,s); save_checkpoint(tmp_path/'ckpt.pt',model,opt,1,{})
    other=CraftCR(channels=8); load_checkpoint(tmp_path/'ckpt.pt',other); other.eval()
    torch.testing.assert_close(y,other(x,s)[0])

def test_nonlinear_ablation():
    from craft_cr.experiment import make_model
    torch.set_num_threads(1)
    m=make_model({'model':'C5','channels':8}); y,_=m(torch.rand(1,13,8,8),torch.rand(1,2,8,8))
    assert y.shape==(1,13,8,8) and torch.isfinite(y).all()

@pytest.mark.parametrize('mode',['concat','gate','cloud','full'])
def test_debug_shape_32_batch2(mode):
    torch.set_num_threads(1)
    model=CraftCR(channels=8,mode=mode).eval()
    with torch.no_grad():
        out,aux=model(torch.rand(2,13,32,32),torch.rand(2,2,32,32))
    assert out.shape==(2,13,32,32) and aux['M'].shape==(2,1,32,32)
    assert [tuple(x.shape[-2:]) for x in aux['fused']]==[(32,32),(16,16),(8,8)]
