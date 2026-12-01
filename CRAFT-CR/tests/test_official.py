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

