import importlib.util,sys
from pathlib import Path
import pytest,torch
from craft_cr.experiment import make_model,forward_model
from craft_cr.blocks import MultiScaleAttention
from craft_cr.official_attcr import load_upstream_class

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)

def test_source_faithful_single_scale_and_two_scale_parity():
    torch.manual_seed(89);cls=load_upstream_class(ROOT/'external/ATT-CR');up=sys.modules[cls.__module__]
    for scales in ((3,),(3,5)):
        a=up.MS_Linear_Attention(in_ch=8,num_head=2,scales=list(scales)).double()
        b=MultiScaleAttention(8,heads=2,scales=scales,single_scale_projection='source_v2').double()
        with torch.no_grad():
            b.query.load_state_dict(a.query.state_dict());b.kv.load_state_dict(a.aggreg.state_dict());b.selector.load_state_dict(a.gate.state_dict());b.output.load_state_dict(a.output_linear.state_dict())
            if len(scales)>1:b.proj.weight.copy_(a.proj.weight[:,:,None,None]);b.proj.bias.copy_(a.proj.bias)
        x=torch.randn(1,8,4,4,dtype=torch.double,requires_grad=True);z=x.detach().clone().requires_grad_();y=a(x);w=b(z)
        gy=torch.autograd.grad(y.square().sum(),(x,a.query.weight,a.aggreg[0][0].weight,a.gate[0].weight,a.output_linear.weight))
        gw=torch.autograd.grad(w.square().sum(),(z,b.query.weight,b.kv[0][0].weight,b.selector[0].weight,b.output.weight))
        torch.testing.assert_close(y,w,rtol=1e-8,atol=1e-9)
        for left,right in zip(gy,gw):torch.testing.assert_close(left,right,rtol=1e-8,atol=1e-9)

@pytest.mark.parametrize('name', ['B','C1','C2','C3'])
def test_ablation_paths_and_shapes(name):
    torch.manual_seed(7);cfg={'model':name,'channels':8,'blocks':[1]*5,'heads':[2]*5,'scales':[3,5]};m=make_model(cfg)
    o=torch.rand(1,13,8,8);s=torch.rand(1,2,8,8);y,aux=m(o,s);y.square().mean().backward()
    assert y.shape==o.shape and len(aux['fused'])==3
    assert m.optical_stem.weight.grad is not None and m.sar_stem.weight.grad is not None
    assert (m.cloud[0].weight.grad is not None)==(name in ('C2','C3'))
    for f in m.fusions:
        if name=='B':assert f.mix.weight.grad is not None
        else:
            assert f.gate[0].weight.grad is not None
            assert (f.rel[0].weight.grad is not None)==(name=='C3')

@pytest.mark.parametrize('version,scales',[('legacy_v1',(3,5)),('source_v2',(3,))])
def test_c3_cross_project_output_and_gradients(version,scales):
    spec=importlib.util.spec_from_file_location('craft_cr._phase2a_proposed',ROOT.parent/'CRAFT-CR-Proposed/src/craft_cr/models.py');proposed=importlib.util.module_from_spec(spec);spec.loader.exec_module(proposed)
    kw={'channels':8,'blocks':(1,1,1,1,1),'heads':(2,2,2,2,2),'scales':scales,'single_scale_projection':version}
    a=make_model({'model':'C3',**kw});b=proposed.CraftCR(**kw);b.load_state_dict(a.state_dict(),strict=True)
    o=torch.rand(1,13,16,16);s=torch.rand(1,2,16,16);mask=torch.ones(1,1,16,16,dtype=torch.bool);mask[:,:,4,4]=False
    for valid in (None,mask):
        a.zero_grad();b.zero_grad();x=o.clone().requires_grad_();z=o.clone().requires_grad_()
        ya,aa=a(x,s,input_valid_mask=valid);yb,ab=b(z,s,input_valid_mask=valid)
        torch.testing.assert_close(ya,yb,rtol=0,atol=0)
        for key in ('M','fused','R','G'):
            va=aa[key] if isinstance(aa[key],list) else [aa[key]];vb=ab[key] if isinstance(ab[key],list) else [ab[key]]
            for left,right in zip(va,vb):assert left.shape==right.shape;torch.testing.assert_close(left,right,rtol=0,atol=0)
        ya.square().mean().backward();yb.square().mean().backward();torch.testing.assert_close(x.grad,z.grad,rtol=0,atol=0)
        for (na,pa),(nb,pb) in zip(a.named_parameters(),b.named_parameters()):
            assert na==nb and (pa.grad is None)==(pb.grad is None)
            if pa.grad is not None:torch.testing.assert_close(pa.grad,pb.grad,rtol=0,atol=0)

def test_a1_shape_validation_and_policy_guard():
    from craft_cr.official_attcr import OfficialATTCR
    m=OfficialATTCR(ROOT/'external/ATT-CR',dim=8,num_blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=((3,),)*5).eval()
    for n in (32,64):
        with torch.no_grad():assert m(torch.rand(1,13,n,n),torch.rand(1,2,n,n))[0].shape==(1,13,n,n)
    with pytest.raises(ValueError,match='divisible by 4'):m(torch.rand(1,13,9,9),torch.rand(1,2,9,9))
    with pytest.raises(ValueError,match='no source-compatible'):make_model({'model':'A1','input_mask_policy':'attention_v1'})

def test_train_forward_policy_and_no_target_leak():
    cfg={'model':'C3','channels':8,'input_mask_policy':'attention_v1'};m=make_model(cfg)
    o=torch.rand(1,13,8,8);s=torch.rand(1,2,8,8);mask=torch.ones(1,1,8,8);mask[:,:,2,2]=0
    batch={'s2_cloudy':o,'s1_sar':s,'input_valid_mask':mask,'valid_mask':torch.zeros_like(mask)}
    y=forward_model(m,batch)[0];batch['valid_mask'].fill_(1);z=forward_model(m,batch)[0];torch.testing.assert_close(y,z)
    with pytest.raises(ValueError,match='requires input_valid_mask'):forward_model(m,{'s2_cloudy':o,'s1_sar':s,'valid_mask':mask})

def test_input_validity_excludes_target_nodata(tmp_path):
    import csv,numpy as np,rasterio
    from rasterio.transform import from_origin
    from craft_cr.data import ManifestDataset,AlignedAugmentation
    paths={}
    for name,count in [('s1',2),('cloudy',13),('clear',13)]:
        path=tmp_path/(name+'.tif');paths[name]=str(path)
        arr=np.full((count,8,8),-10 if name=='s1' else 5000,dtype='float32')
        if name=='s1':arr[:,1,1]=-9999
        if name=='clear':arr[:,2,2]=-9999
        with rasterio.open(path,'w',driver='GTiff',height=8,width=8,count=count,dtype='float32',nodata=-9999,crs='EPSG:4326',transform=from_origin(10,10,1,1)) as ds:ds.write(arr)
    manifest=tmp_path/'samples.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','roi','split','s1','cloudy','clear']);w.writeheader();w.writerow(dict(id='x',roi='r',split='train',**paths))
    d=ManifestDataset(manifest,'train')[0]
    assert d['input_valid_mask'][0,1,1]==0 and d['input_valid_mask'][0,2,2]==1
    assert d['valid_mask'][0,1,1]==0 and d['valid_mask'][0,2,2]==0
    # A spatial transform must carry both masks along with the inputs/target.
    torch.manual_seed(4);a=AlignedAugmentation(ManifestDataset(manifest,'train'))[0]
    assert int(a['input_valid_mask'].sum())==63 and int(a['valid_mask'].sum())==62
