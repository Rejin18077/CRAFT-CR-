import csv,importlib.util,sys
from pathlib import Path
import pytest,torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_experiment import validate
from train import run

def test_full_manifest_preflight_and_leakage(tmp_path):
    paths=[]
    for n in range(9):
        path=tmp_path/f'{n}.tif';path.touch();paths.append(str(path))
    rows=[dict(id=str(i),roi=f'r{i}',season='spring',split=split,s1=paths[3*i],cloudy=paths[3*i+1],clear=paths[3*i+2]) for i,split in enumerate(('train','val','test'))]
    manifest=tmp_path/'manifest.csv'
    def save():
        with manifest.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save();report=validate(manifest);assert report['samples']=={'train':1,'val':1,'test':1}
    rows[2]['roi']=rows[0]['roi'];save()
    with pytest.raises(ValueError,match='crosses splits'):validate(manifest)

def test_accumulation_scheduler_and_resume(tmp_path):
    cfg={'seed':4,'mode':'synthetic','model':'C3','size':8,'channels':8,'samples':3,'batch_size':1,'accumulate_steps':2,'epochs':2,'learning_rate':1e-4,'milestones':[1],'lr_gamma':.5,'device':'cpu','threads':1,'progress_every':10,'output_dir':str(tmp_path/'continuous')}
    run(cfg)
    partial=dict(cfg,epochs=1,output_dir=str(tmp_path/'resume'));run(partial)
    run(dict(partial,epochs=2),str(tmp_path/'resume'/'last.pt'))
    x=torch.load(tmp_path/'continuous'/'last.pt',map_location='cpu',weights_only=False)
    y=torch.load(tmp_path/'resume'/'last.pt',map_location='cpu',weights_only=False)
    assert x['epoch']==y['epoch']==1 and x['scheduler']['last_epoch']==y['scheduler']['last_epoch']==2
    for k in x['model']:torch.testing.assert_close(x['model'][k],y['model'][k],rtol=0,atol=0)
    with pytest.raises(FileExistsError):run(cfg)

def test_geo_audit_reports_overlap(tmp_path):
    import subprocess,numpy as np,rasterio
    from rasterio.transform import from_origin
    rows=[]
    for i,split in enumerate(('train','test')):
        paths={}
        for name,count in [('s1',2),('cloudy',13),('clear',13)]:
            path=tmp_path/f'{i}_{name}.tif';paths[name]=str(path)
            with rasterio.open(path,'w',driver='GTiff',height=4,width=4,count=count,dtype='float32',crs='EPSG:4326',transform=from_origin(10,10,0.01,0.01)) as dst:
                dst.write(np.zeros((count,4,4),dtype='float32'))
        rows.append(dict(id=str(i),roi=f'r{i}',split=split,**paths))
    manifest=tmp_path/'geo.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=subprocess.run([sys.executable,str(ROOT/'scripts/audit_geospatial_manifest.py'),'--manifest',str(manifest),'--output',str(tmp_path/'report')],capture_output=True,text=True)
    assert result.returncode!=0 and 'cross_split_box_overlaps' in result.stdout
    import json
    assert json.loads((tmp_path/'report'/'geospatial_audit.json').read_text())['cross_split_box_overlaps']==1

def test_roi_bootstrap_and_unknown_coverage():
    from summarize_experiment import summarize
    rows=[{'model':'C3','seed':'42','roi':'a','mae':'0.2','evaluation_cloud_coverage':'nan'}, {'model':'C3','seed':'42','roi':'b','mae':'0.4','evaluation_cloud_coverage':'0.7'}]
    summary,bins=summarize(rows,repetitions=20)
    assert summary[0]['rois']==2 and summary[0]['mae']==pytest.approx(.3)
    assert sum(b['samples'] for b in bins)==1
