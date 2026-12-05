import torch,pytest
from craft_cr import CraftCR

torch.set_num_threads(1)
def tiny(**kw):return CraftCR(channels=8,blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=(3,5),**kw)

def test_mask_entire_model_and_legacy_behavior():
    torch.manual_seed(5);m=tiny().eval();o=torch.rand(1,13,16,16);s=torch.rand(1,2,16,16);valid=torch.ones(1,1,16,16,dtype=torch.bool);valid[:,:,7:9,7:9]=False
    o2=o.clone();s2=s.clone();o2[:,:,7:9,7:9]=float('nan');s2[:,:,7:9,7:9]=10000
    with torch.no_grad():
        y,a=m(o,s,input_valid_mask=valid);z,b=m(o2,s2,input_valid_mask=valid)
        torch.testing.assert_close(y,z,rtol=0,atol=0); assert torch.isfinite(z).all()
        assert a['M'].shape==(1,1,16,16)
        for i,(f,r,g) in enumerate(zip(a['fused'],a['R'],a['G'])):
            assert f.shape==g.shape and r.shape==(1,1,16//2**i,16//2**i)
        empty=m(o2,s2,input_valid_mask=torch.zeros_like(valid))[0];assert torch.isfinite(empty).all()
        old=m(o,s)[0];all_valid=m(o,s,input_valid_mask=torch.ones_like(valid))[0]
        torch.testing.assert_close(old,all_valid,rtol=1e-6,atol=1e-7)
    with pytest.raises(ValueError,match='input_valid_mask'):m(o,s,input_valid_mask=torch.full_like(valid.float(),.5))

def test_old_and_source_model_checkpoint_keys():
    old=CraftCR();state=torch.load('checkpoints/c3_pilot_best.pt',map_location='cpu',weights_only=True)['model'];old.load_state_dict(state,strict=True)
    larger=torch.load('outputs/larger_pilot/best.pt',map_location='cpu',weights_only=False)
    CraftCR(**larger.get('model_config',{})).load_state_dict(larger['model'],strict=True)
    new=CraftCR(single_scale_projection='source_v2');new.load_state_dict(state,strict=True)
    one=tiny(single_scale_projection='source_v2')
    assert set(one.state_dict())==set(tiny().state_dict())
    a=CraftCR(channels=8,blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=(3,))
    b=CraftCR(channels=8,blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=(3,),single_scale_projection='source_v2')
    assert set(a.state_dict())-set(b.state_dict()) and not set(b.state_dict())-set(a.state_dict())

def test_mask_reaches_encoder_and_decoder_at_expected_resolutions():
    from craft_cr.blocks import MultiScaleAttention
    from craft_cr.validity import downsample_input_validity
    m=tiny();seen=[];hooks=[]
    for name,module in m.named_modules():
        if isinstance(module,MultiScaleAttention):
            hooks.append(module.register_forward_pre_hook(lambda module,args,n=name:seen.append((n,args[1].clone()))))
    valid=torch.ones(1,1,16,16,dtype=torch.bool);valid[:,:,7,7]=False
    with torch.no_grad():m(torch.rand(1,13,16,16),torch.rand(1,2,16,16),input_valid_mask=valid)
    for h in hooks:h.remove()
    m2=downsample_input_validity(valid);m3=downsample_input_validity(m2)
    expected=[valid,m2,m3,m2,valid]
    assert len(seen)==5
    for (name,actual),want in zip(seen,expected):assert torch.equal(actual,want),name
