import os, sys, shutil
from pathlib import Path
P=Path('/scratch')/os.environ['USER']/'CRAFT-CR'; sys.path.insert(0,str(P/'src')); os.chdir(P)
import numpy as np, torch, yaml
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from craft_cr.experiment import make_loader
torch.set_num_threads(2)
O=Path.home()/'CRAFT-CR-results'/'test_inputs'
if O.exists(): raise SystemExit('STOP: test_inputs already exists')
(O/'sheets').mkdir(parents=True)
cfg=yaml.safe_load(open('configs/phase4_v1/A1_seed42.yaml'))
rows={}
for b in make_loader(cfg,'test'):
    sid=b['sample_id'][0]
    rows[sid]=(b['roi'][0], b['s1_sar'][0,0].numpy().copy(), b['s2_cloudy'][0,[3,2,1]].numpy().copy(), b['s2_clear'][0,[3,2,1]].numpy().copy())
assert len(rows)==128
F=font_manager.findfont('DejaVu Sans'); font=ImageFont.truetype(F,18); head=ImageFont.truetype(F,22)
S,G,L,H=256,6,28,40
for scene in sorted({v[0] for v in rows.values()}):
    ids=sorted(k for k,v in rows.items() if v[0]==scene)
    sheet=Image.new('RGB',(3*S+2*G,H+len(ids)*(L+S)),'white'); d=ImageDraw.Draw(sheet)
    for c,t in enumerate(['SAR (VV)','Cloudy input','Ground truth']): d.text((c*(S+G)+8,8),t,fill='black',font=head)
    sd=scene.replace(':','_')
    for r,sid in enumerate(ids):
        _,sar,cl,gt=rows[sid]; sc=max(0.2,float(np.percentile(gt,99)))
        col=lambda a:Image.fromarray((np.clip(a/sc,0,1).transpose(1,2,0)*255).round().astype(np.uint8))
        tiles=[Image.fromarray((np.clip(sar/2,0,1)*255).round().astype(np.uint8)).convert('RGB'),col(cl),col(gt)]
        f=O/'individual'/sd/sid.replace(':','_'); f.mkdir(parents=True)
        y=H+r*(L+S); d.text((8,y+3),sid,fill='black',font=font)
        for c,(im,n) in enumerate(zip(tiles,['1_sar_vv','2_cloudy_input','3_ground_truth'])):
            im.save(f/(n+'.png')); sheet.paste(im,(c*(S+G),y+L))
    sheet.save(O/'sheets'/f'inputs_{sd}.jpg',quality=92); print(scene,len(ids))
shutil.make_archive(str(O/'individual_png'),'zip',O/'individual')
print('DONE')
