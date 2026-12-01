import csv,hashlib,importlib.util,sys
from pathlib import Path
import numpy as np,pytest,torch,yaml
from craft_cr.phase2b_data import Phase2BMirrorDataset,validate_manifests,REV
from craft_cr.experiment import make_loader,make_model
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))

def content(arrays):
 h=hashlib.sha256()
 for k in ('sar','cloudy','target'):
  x=arrays[k];h.update(k.encode());h.update(str(x.dtype).encode());h.update(x.tobytes(order='C'))
 return h.hexdigest()

def fixture(tmp_path):
 paths={};rows={}
 for i,split in enumerate(('train','val','test'),1):
  sid=f'spring_{i}_p1';path=tmp_path/(sid+'.npz');opt=np.full((13,256,256),1000*i,dtype='int16');sar=np.full((2,256,256),-20+i,dtype='float32');sar[:,3,4]=np.nan
  arr={'sar':sar,'cloudy':opt,'target':opt.copy()};np.savez_compressed(path,**arr)
  row={'sample_id':sid,'scene_group':f'spring:{i}','season':'spring','split':split,'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'content_sha256':content(arr),'status':'candidate_complete_unverified','source_revision':REV}
  manifest=tmp_path/(split+'.csv');paths[split]=str(manifest);rows[split]=row
 def save():
  for split,row in rows.items():
   with open(paths[split],'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
 save();return paths,rows,save

def test_shapes_dtypes_finite_masks_and_paths(tmp_path):
 paths,rows,save=fixture(tmp_path);ds=Phase2BMirrorDataset(paths,'train',{'train':1,'val':1,'test':1});x=ds[0]
 assert x['s1_sar'].shape==(2,256,256) and x['s2_cloudy'].shape==x['s2_clear'].shape==(13,256,256)
 assert x['s1_sar'].dtype==x['s2_cloudy'].dtype==torch.float32
 assert all(torch.isfinite(x[k]).all() for k in ('s1_sar','s2_cloudy','s2_clear'))
 assert x['input_valid_mask'][0,3,4]==0 and x['valid_mask'][0,3,4]==0
 assert x['sample_id']==rows['train']['sample_id']

def test_duplicate_identity_scene_path_and_hash_guards(tmp_path):
 paths,rows,save=fixture(tmp_path);want={'train':1,'val':1,'test':1}
 rows['val']['sample_id']=rows['train']['sample_id'];rows['val']['scene_group']=rows['train']['scene_group'];rows['val']['path']=rows['train']['path'];save()
 with pytest.raises(ValueError,match='Duplicate sample ID'):validate_manifests(paths,want)
 paths,rows,save=fixture(tmp_path);rows['val']['sample_id']='spring_1_p2';rows['val']['scene_group']='spring:1';rows['val']['path']='spring_1_p2.npz';save()
 with pytest.raises(ValueError,match='Scene group across splits'):validate_manifests(paths,want,check_files=False)
 paths,rows,save=fixture(tmp_path);rows['val']['content_sha256']=rows['train']['content_sha256'];save()
 with pytest.raises(ValueError,match='Duplicate array content'):validate_manifests(paths,want)
 paths,rows,save=fixture(tmp_path);rows['val']['path']='incorrect.npz';save()
 with pytest.raises(ValueError,match='Path/identity mismatch'):validate_manifests(paths,want)
 paths,rows,save=fixture(tmp_path);rows['train']['sha256']='0'*64;save();ds=Phase2BMirrorDataset(paths,'train',want)
 with pytest.raises(ValueError,match='Checksum mismatch'):ds[0]

def test_unfinished_draft_rejected(tmp_path):
 paths,rows,save=fixture(tmp_path);rows['test']['status']='draft_not_final';save()
 with pytest.raises(ValueError,match='draft/not complete'):validate_manifests(paths,{'train':1,'val':1,'test':1})
 with pytest.raises(ValueError,match='expected 512'):validate_manifests(paths,{'train':512,'val':128,'test':128})

def test_deterministic_order_and_synchronized_augmentation(tmp_path):
 paths,rows,save=fixture(tmp_path);cfg={'mode':'phase2b_mirror','model':'C3','crop_size':256,'input_mask_policy':'none','augment':True,'seed':42,'expected_counts':{'train':1,'val':1,'test':1},**{k+'_manifest':v for k,v in paths.items()}}
 a=next(iter(make_loader(cfg,'train',shuffle=True)));b=next(iter(make_loader(cfg,'train',shuffle=True)))
 for k in ('s1_sar','s2_cloudy','s2_clear','input_valid_mask','valid_mask'):assert torch.equal(a[k],b[k])
 assert torch.equal(a['s2_cloudy'],a['s2_clear']) and torch.equal(a['input_valid_mask'],a['valid_mask'])
 v1=next(iter(make_loader(cfg,'val')));v2=next(iter(make_loader(cfg,'val')))
 assert torch.equal(v1['s2_cloudy'],v2['s2_cloudy'])
 with pytest.raises(ValueError,match='must not be shuffled'):make_loader(cfg,'test',shuffle=True)

def test_draft_configs_common_and_training_disabled():
 from train import run
 configs=[yaml.safe_load((ROOT/f'configs/phase2b_draft/{name}.yaml').read_text()) for name in ('A1','B','C1','C2','C3')]
 for c in configs:
  assert c['input_mask_policy']=='none' and c['crop_size']==256 and c['single_scale_projection']=='legacy_v1'
  with pytest.raises(ValueError,match='Phase 2B draft'):run(c)
 common=[{k:v for k,v in c.items() if k!='model'} for c in configs]
 assert all(x==common[0] for x in common)

def test_selective_selection_is_deterministic_and_no_network(tmp_path):
 spec=importlib.util.spec_from_file_location('p2b_expand',ROOT/'scripts/phase2b_expand_foreground.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 rows=[{'season':'spring','scene':'26','patch':f'p{i}'} for i in range(64)]
 a=m.select_indices(rows,20,'spring:26','spring',26);b=m.select_indices(rows,20,'spring:26','spring',26)
 assert a==b and len(set(a))==20
 with pytest.raises(ValueError,match='Insufficient'):m.select_indices(rows,65,'spring:26','spring',26)
 with pytest.raises(ValueError,match='Scene mismatch'):m.select_indices(rows,2,'spring:27','spring',27)

def test_invalid_band_count_and_stored_dtype(tmp_path):
 paths,rows,save=fixture(tmp_path);want={'train':1,'val':1,'test':1};path=tmp_path/rows['train']['path']
 arrays={'sar':np.zeros((2,256,256),dtype='float32'),'cloudy':np.zeros((12,256,256),dtype='int16'),'target':np.zeros((13,256,256),dtype='int16')}
 np.savez_compressed(path,**arrays);rows['train']['sha256']=hashlib.sha256(path.read_bytes()).hexdigest();rows['train']['content_sha256']=content(arrays);save()
 with pytest.raises(ValueError,match='band count/shape'):Phase2BMirrorDataset(paths,'train',want)[0]
 arrays['cloudy']=np.zeros((13,256,256),dtype='float32');np.savez_compressed(path,**arrays);rows['train']['sha256']=hashlib.sha256(path.read_bytes()).hexdigest();rows['train']['content_sha256']=content(arrays);save()
 with pytest.raises(ValueError,match='stored dtypes'):Phase2BMirrorDataset(paths,'train',want)[0]

def test_existing_real_samples_load_no_model_or_training(tmp_path):
 inv=ROOT/'data/phase2b_draft/sample_inventory.csv'
 if not inv.exists():pytest.skip('local Phase 2B inventory not available')
 with inv.open(newline='') as f:allrows=list(csv.DictReader(f))
 scenes=['fall:1','spring:1','winter:8'];used=[];paths={}
 for split,scene in zip(('train','val','test'),scenes):
  entry=next(r for r in allrows if r['scene_group']==scene and 'seasonal_pilot' in r['path']);sid=entry['sample_id'];p=tmp_path/(split+'.csv')
  row={'sample_id':sid,'scene_group':scene,'season':entry['season'],'split':split,'path':entry['path'],'sha256':entry['file_sha256'],'content_sha256':entry['content_sha256'],'status':'candidate_complete_unverified','source_revision':REV}
  with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
  paths[split]=str(p);used.append(sid)
 d=Phase2BMirrorDataset(paths,'train',{'train':1,'val':1,'test':1});sample=d[0]
 assert sample['sample_id']==used[0] and sample['s2_cloudy'].shape==(13,256,256) and sample['s1_sar'].shape==(2,256,256)
 assert torch.isfinite(sample['s1_sar']).all() and torch.isfinite(sample['s2_cloudy']).all() and sample['valid_mask'].shape==(1,256,256)

def test_prior_use_test_scene_rejected(tmp_path):
 paths,rows,save=fixture(tmp_path);prior=tmp_path/'prior.csv'
 with prior.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['sample_id','scene_group']);w.writeheader();w.writerow({'sample_id':'spring_3_p99','scene_group':'spring:3'})
 with pytest.raises(ValueError,match='prior-use'):validate_manifests(paths,{'train':1,'val':1,'test':1},prior_use_inventory=prior)

def test_selective_downloader_fake_parquet_resume(tmp_path,monkeypatch):
    import json,fsspec,pyarrow as pa,pyarrow.parquet as pq
    spec=importlib.util.spec_from_file_location('p2b_resume_test',ROOT/'scripts/phase2b_expand_foreground.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    draft=tmp_path/'draft';out=tmp_path/'prepared';draft.mkdir()
    monkeypatch.setattr(m,'D',draft);monkeypatch.setattr(m,'O',out)
    scene={'split':'train','season':'spring','scene_id':26,'scene_group':'spring:26','requested_samples':2,'parquet_path':'spring/scene_26.parquet','parquet_bytes':1,'parquet_lfs_sha256':'x'}
    (draft/'split_plan.json').write_text(json.dumps({'planned_additions':[scene],'target':{'train':2,'val':0,'test':0},'frozen_sha256':{}}))
    for split in ('train','val','test'):
        with (draft/(split+'_manifest.csv')).open('w',newline='') as f:csv.DictWriter(f,fieldnames=m.FIELDS).writeheader()
    with (draft/'sample_inventory.csv').open('w',newline='') as f:csv.DictWriter(f,fieldnames=['sample_id','scene_group']).writeheader()
    rows=[]
    for i in range(4):
        sar=np.full((256,256,2),i-10,dtype='float32');opt=np.full((256,256,13),100+i,dtype='int16')
        rows.append({'sar':sar.tobytes(),'cloudy':opt.tobytes(),'target':opt.tobytes(),'sar_shape':[256,256,2],'opt_shape':[256,256,13],'season':'spring','scene':'26','patch':f'p{i}'})
    parquet=tmp_path/'fake.parquet';pq.write_table(pa.Table.from_pylist(rows),parquet,row_group_size=2)
    calls=[]
    def local_open(*args,**kwargs):calls.append(args[0]);return parquet.open('rb')
    monkeypatch.setattr(fsspec,'open',local_open);monkeypatch.setattr(sys,'argv',['phase2b_expand_foreground.py','--approve-bulk-download'])
    original_select=m.select_indices;selections=[]
    def interrupted(*args,**kwargs):
        selections.append(1)
        if len(selections)==2:raise RuntimeError('simulated interruption')
        return original_select(*args,**kwargs)
    monkeypatch.setattr(m,'select_indices',interrupted)
    with pytest.raises(RuntimeError,match='simulated interruption'):m.main()
    assert (out/'receipts/spring_26_group_0.json').exists()
    monkeypatch.setattr(m,'select_indices',original_select)
    m.main();assert len(calls)==2
    first=(out/'train_manifest.csv').read_bytes();assert len(list((out/'samples').glob('*.npz')))==2
    m.main();assert len(calls)==2 and (out/'train_manifest.csv').read_bytes()==first
    next((out/'samples').glob('*.npz')).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='hash mismatch'):m.main()
    assert len(calls)==2

def test_inventory_and_plan_snapshot_are_frozen(tmp_path,monkeypatch):
 for name in ('phase2b_inventory','phase2b_make_draft'):
  spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  (tmp_path/'split_plan.json').write_text('{}')
  if name=='phase2b_inventory':
   monkeypatch.setattr(mod,'OUT',tmp_path)
   with pytest.raises(FileExistsError,match='frozen'):mod.inventory()
  else:
   monkeypatch.setattr(mod,'D',tmp_path)
   with pytest.raises(FileExistsError,match='Draft already exists'):mod.main()

def test_chunked_reader_retries_without_skipping_bytes(monkeypatch):
 import io
 spec=importlib.util.spec_from_file_location('p2b_chunk_test',ROOT/'scripts/phase2b_expand_foreground.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 class Flaky(io.BytesIO):
  def __init__(self,data):super().__init__(data);self.failed=False;self.requests=[]
  def read(self,n=-1):
   self.requests.append(n)
   if not self.failed:self.failed=True;raise TimeoutError('temporary')
   return super().read(n)
 source=Flaky(b'abcdefghijk');monkeypatch.setattr(m.time,'sleep',lambda _:None)
 reader=m.ChunkedReader(source,chunk_bytes=3,retries=2,progress_seconds=999)
 assert reader.read(8)==b'abcdefgh' and reader.tell()==8
 assert reader.read()==b'ijk' and max(source.requests)<=3
 reader.seek(2);assert reader.read(3)==b'cde'

def test_frozen_manifest_checksums_guard(tmp_path):
 import json
 from craft_cr.phase2b_data import verify_manifest_freeze
 paths,rows,save=fixture(tmp_path);prior=tmp_path/'prior.csv';prior.write_text('sample_id,scene_group\n')
 freeze=tmp_path/'freeze.json';freeze.write_text(json.dumps({'status':'candidate_hash_frozen_geographic_and_source_unverified','manifest_sha256':{s:hashlib.sha256(Path(p).read_bytes()).hexdigest() for s,p in paths.items()},'prior_inventory_sha256':hashlib.sha256(prior.read_bytes()).hexdigest()}))
 verify_manifest_freeze(paths,freeze,prior)
 Path(paths['val']).write_text(Path(paths['val']).read_text()+'\n')
 with pytest.raises(ValueError,match='Frozen val manifest checksum mismatch'):verify_manifest_freeze(paths,freeze,prior)
