from pathlib import Path
import subprocess,sys
import numpy as np
from PIL import Image

def test_browser_style_mask_round_trip(tmp_path):
    root=Path(__file__).resolve().parents[1];values=np.full((64,64),127,dtype=np.uint8);values[0,0]=0;values[0,1]=255
    rgba=np.repeat(values[:,:,None],4,axis=2);rgba[:,:,3]=255
    png=tmp_path/'mask.png';npy=tmp_path/'mask.npy';Image.fromarray(rgba,'RGBA').save(png)
    subprocess.run([sys.executable,str(root/'scripts/convert_review_mask.py'),str(png),str(npy)],check=True,capture_output=True,text=True)
    result=np.load(npy,allow_pickle=False)
    assert result[0,0]==0 and result[0,1]==1 and result[0,2]==255

def test_import_requires_explicit_review_attestation(tmp_path):
    import csv
    root=Path(__file__).resolve().parents[1];png_dir=tmp_path/'png';png_dir.mkdir()
    values=np.full((64,64),127,dtype='uint8');values[0,0]=255
    Image.fromarray(values).save(png_dir/'winter_42_p165_manual_mask.png')
    out=tmp_path/'imported'
    cmd=[sys.executable,str(root/'scripts/import_reviewed_masks.py'),'--png-dir',str(png_dir),'--reviewer','test reviewer','--provenance','independent synthetic test','--output',str(out)]
    subprocess.run(cmd,cwd=root,check=True,capture_output=True,text=True)
    with (out/'mask_manifest.csv').open(newline='') as f:row=next(csv.DictReader(f))
    assert row['verified']=='no'
    labels=np.load(row['mask_path'],allow_pickle=False)
    assert labels[0,0]==1 and labels[0,1]==255
