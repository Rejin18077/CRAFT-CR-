import torch,pytest
from craft_cr.blocks import MultiScaleAttention,GDFN,TransformerBlock
from craft_cr.attention import triangular_attention
from craft_cr.validity import downsample_input_validity

torch.set_num_threads(1)
@pytest.mark.parametrize('scales',[(3,),(3,5)])
@pytest.mark.parametrize('version',['legacy_v1','source_v2'])
def test_scale_modes_shapes_and_gradient(scales,version):
    torch.manual_seed(2);m=MultiScaleAttention(8,2,scales,single_scale_projection=version)
    x=torch.randn(1,8,4,4,requires_grad=True);y=m(x);y.square().mean().backward()
    assert y.shape==x.shape and torch.isfinite(y).all() and x.grad.abs().sum()>0
    assert ('proj.weight' in m.state_dict())==(len(scales)>1 or version=='legacy_v1')
    assert len(m.kv)==len(scales) and m.query.weight.grad is not None
    assert all(branch[0].weight.grad is not None for branch in m.kv)
    assert all(p.grad is not None for p in m.selector.parameters())

def test_legacy_default_and_two_scale_source_are_unchanged():
    a=MultiScaleAttention(8,2,(3,));b=MultiScaleAttention(8,2,(3,),single_scale_projection='legacy_v1');b.load_state_dict(a.state_dict(),strict=True)
    x=torch.randn(1,8,4,4);torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
    a=MultiScaleAttention(8,2,(3,5));b=MultiScaleAttention(8,2,(3,5),single_scale_projection='source_v2');b.load_state_dict(a.state_dict(),strict=True)
    torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)

def test_gdfn_grad_and_attention_query_mask():
    torch.manual_seed(3);m=MultiScaleAttention(8,2,(3,5));x=torch.randn(1,8,4,4,requires_grad=True);mask=torch.ones(1,1,4,4,dtype=torch.bool);mask[:,:,1,1]=False
    y=m(x,mask);assert torch.equal(y[:,:,1,1],torch.zeros_like(y[:,:,1,1]))
    y.square().sum().backward();assert x.grad[:,:,1,1].abs().sum()==0
    g=GDFN(8);z=g(torch.rand(1,8,4,4));z.mean().backward();assert all(p.grad is not None for p in g.parameters())

@pytest.mark.parametrize('triangular',[True,False])
def test_all_invalid_attention_finite_zero(triangular):
    a=MultiScaleAttention(8,2,(3,),triangular=triangular);x=torch.full((1,8,4,4),float('nan'),requires_grad=True);mask=torch.zeros(1,1,4,4,dtype=torch.bool)
    y=a(x,mask);assert torch.isfinite(y).all() and not y.any();y.sum().backward();assert torch.isfinite(x.grad).all()

def test_mask_downsample_conservative():
    m=torch.ones(1,1,8,8,dtype=torch.bool);m[:,:,3,3]=False
    y=downsample_input_validity(m);assert y.shape==(1,1,4,4) and not y[0,0,1,1] and not y[0,0,2,2] and y[0,0,0,0]
