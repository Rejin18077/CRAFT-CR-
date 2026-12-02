import torch
from craft_cr.losses import masked_l1,sam_loss,mask_loss
from craft_cr.metrics import metrics,ndvi

def test_empty_masks_and_ndvi():
    x=torch.ones(1,13,4,4,requires_grad=True); zero=torch.zeros(1,1,4,4)
    loss=masked_l1(x,x,zero)+sam_loss(x,x,zero)+mask_loss(zero,zero,zero); assert torch.isfinite(loss); loss.backward()
    img=torch.ones(1,13,1,1); img[:,7]=3; assert torch.allclose(ndvi(img),torch.tensor([[[[.5]]]]))
    m=metrics(img,img,torch.ones(1,1,1,1)); assert m['mae']==0 and m['psnr']==float('inf')

def test_ssim_and_masked_metrics():
    from craft_cr.metrics import ssim
    x=torch.full((1,13,12,12),.5); v=torch.ones(1,1,12,12)
    assert abs(ssim(x,x,v)-1)<1e-5
    assert ssim(x,x+.1,v)<ssim(x,x,v)
    assert torch.isnan(torch.tensor(metrics(x,x,v)['cloud_mae']))

def test_attcr_metric_parity(monkeypatch):
    import importlib.util
    from pathlib import Path
    import pytest
    from craft_cr.metrics import attcr_reference_metrics
    path=Path(__file__).parents[1]/'external/ATT-CR/basicsr/utils/metrics_glf_cr.py'
    if not path.exists(): pytest.skip('official source unavailable')
    spec=importlib.util.spec_from_file_location('original_metrics',path); original=importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    torch.manual_seed(3); x=torch.rand(1,13,16,16); y=torch.rand_like(x)
    values=attcr_reference_metrics(x,y)
    assert abs(values['ssim']-original.SSIM(x,y).item())<1e-6
    assert abs(values['psnr']-original.PSNR(x,y))<1e-6

def test_author_linked_metrics_parity(monkeypatch):
    import importlib.util
    from pathlib import Path
    import pytest
    root=Path(__file__).parents[1]/'external/UnCRtainTS'
    path=root/'model/src/learning/metrics.py'
    if not path.exists(): pytest.skip('dataset-author evaluator checkout unavailable')
    monkeypatch.syspath_prepend(str(root))
    spec=importlib.util.spec_from_file_location('author_metrics_for_test',path); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    torch.manual_seed(2); target=.05+.9*torch.rand(1,13,16,16); prediction=.05+.9*torch.rand(1,13,16,16)
    author=mod.img_metrics(target,prediction); ours=metrics(prediction,target,torch.ones(1,1,16,16))
    from craft_cr.metrics import author_reference_metrics
    reference=author_reference_metrics(prediction,target)
    for key in ('MAE','RMSE','PSNR','SAM','SSIM'):
        assert abs(reference[key]-author[key])<1e-5
    for local,official in [('mae','MAE'),('rmse','RMSE'),('psnr','PSNR'),('sam_degrees','SAM')]:
        assert abs(ours[local]-author[official])<1e-4
    # Our default SSIM omits boundary windows; official SSIM includes padded ones.
    assert abs(ours['ssim']-author['SSIM'])>1e-7
