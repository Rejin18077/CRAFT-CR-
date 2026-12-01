from pathlib import Path
import pytest
import torch
from craft_cr.official_attcr import OfficialATTCR

ROOT=Path(__file__).parents[1]/'external/ATT-CR'
@pytest.mark.skipif(not (ROOT/'experiments/sen12ms/models/model_best.pth').exists(),reason='official checkout and checkpoint unavailable')
def test_official_checkpoint_and_cpu_forward():
    torch.set_num_threads(1)
    model=OfficialATTCR(ROOT,ROOT/'experiments/sen12ms/models/model_best.pth').eval()
    assert sum(p.numel() for p in model.parameters())==6943884
    with torch.no_grad(): y,_=model(torch.rand(1,13,8,8),torch.rand(1,2,8,8))
    assert y.shape==(1,13,8,8) and torch.isfinite(y).all()

def test_runtime_scan_matches_dense_causal_reference():
    from craft_cr.official_attcr import _scan
    torch.manual_seed(9)
    q,k,v=[torch.rand(1,6,2,3,dtype=torch.double,requires_grad=True) for _ in range(3)]
    out=_scan(q,k,v,chunk=2)
    weight=torch.einsum('bihd,bjhd->bhij',q,k)
    mask=torch.ones(6,6,dtype=torch.bool).tril()
    weight=weight*mask
    expected=torch.einsum('bhij,bjhd->bihd',weight,v)/(weight.sum(-1).permute(0,2,1).unsqueeze(-1)+1e-6)
    torch.testing.assert_close(out,expected)
    a=torch.autograd.grad(out.square().sum(),(q,k,v),retain_graph=True)
    b=torch.autograd.grad(expected.square().sum(),(q,k,v))
    for x,y in zip(a,b): torch.testing.assert_close(x,y)
