import torch
from craft_cr.data import SyntheticDataset
from craft_cr.preprocessing import normalize_s1,normalize_s2

def test_synthetic_determinism():
    ds=SyntheticDataset(size=8); x=ds[0]; y=ds[0]
    assert torch.equal(x['s2_cloudy'],y['s2_cloudy']); assert x['s1_sar'].shape==(2,8,8); assert x['s2_clear'].shape==(13,8,8)
    assert normalize_s2(torch.tensor([10000.])).item()==1
    assert torch.equal(normalize_s1(torch.tensor([[[-25.]], [[-35.]]])),torch.zeros(2,1,1))

def test_indexer_identity_and_roi_split(tmp_path):
    import importlib.util,csv
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('prepare_data',Path(__file__).parents[1]/'scripts/prepare_data.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    root=tmp_path/'data'; root.mkdir()
    for scene in (1,2,3):
        for modality in ('s1','s2','s2_cloudy'):
            (root/f'ROIs1158_spring_{modality}_{scene}_p4.tif').touch()
    split=tmp_path/'split.csv'; split.write_text('season,scene_id,roi,split\nROIs1158_spring,1,r1,train\nROIs1158_spring,2,r2,train\nROIs1158_spring,3,r3,test\n')
    out=tmp_path/'manifest.csv'; report=mod.prepare(root,split,out)
    with out.open() as f: rows=list(csv.DictReader(f))
    assert report['counts']=={'train':1,'val':1,'test':1}
    assert len({r['roi'] for r in rows})==3 and len({r['id'] for r in rows})==3
    (root/'ROIs1158_spring_s2_3_p4.tif').unlink()
    import pytest
    with pytest.raises(ValueError,match='incomplete triplet'): mod.prepare(root,split,out)

def test_geotiff_reader_and_grid_guard(tmp_path):
    import csv
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from craft_cr.data import ManifestDataset
    paths={}
    for name,bands in [('s1',2),('cloudy',13),('clear',13)]:
        path=tmp_path/f'{name}.tif'; paths[name]=str(path)
        with rasterio.open(path,'w',driver='GTiff',height=8,width=8,count=bands,dtype='float32',crs='EPSG:4326',transform=from_origin(10,10,1,1)) as dst:
            dst.write(np.full((bands,8,8),-10 if name=='s1' else 5000,dtype='float32'))
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','roi','split','s1','cloudy','clear']); w.writeheader(); w.writerow(dict(id='one',roi='r',split='train',**paths))
    x=ManifestDataset(manifest,'train')[0]
    assert x['s2_cloudy'].shape==(13,8,8) and torch.allclose(x['s2_cloudy'],torch.full((13,8,8),.5))
    with rasterio.open(paths['clear'],'r+') as dst: dst.transform=from_origin(11,10,1,1)
    import pytest
    with pytest.raises(ValueError,match='dimensions do not match'): ManifestDataset(manifest,'train')[0]

def test_aligned_augmentation():
    from craft_cr.data import AlignedAugmentation
    class Same:
        def __len__(self): return 1
        def __getitem__(self,i):
            x=torch.arange(64).reshape(1,8,8).float()
            return {'s2_cloudy':x.clone(),'s1_sar':x.clone(),'s2_clear':x.clone(),'valid_mask':x.clone()}
    x=AlignedAugmentation(Same())[0]
    assert torch.equal(x['s2_cloudy'],x['s1_sar']) and torch.equal(x['valid_mask'],x['s2_clear'])

def test_mirror_dataset_crop(tmp_path):
    import csv
    import numpy as np
    from craft_cr.data import MirrorPilotDataset
    path=tmp_path/'sample.npz'
    np.savez(path,sar=np.full((2,256,256),-10,dtype=np.float32),cloudy=np.full((13,256,256),5000,dtype=np.int16),target=np.full((13,256,256),6000,dtype=np.int16))
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','roi','split','path']);w.writeheader();w.writerow({'id':'a','roi':'r','split':'train','path':str(path)})
    d=MirrorPilotDataset(manifest,'train',32)[0]
    assert d['s2_clear'].shape==(13,32,32) and torch.allclose(d['s2_clear'],torch.full((13,32,32),.6))
