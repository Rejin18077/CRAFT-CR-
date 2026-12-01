"""Generate an independent detector's provisional scores from cloudy S2 only."""
import csv,json
from pathlib import Path
import numpy as np
from s2cloudless import S2PixelCloudDetector

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'data/expanded_validation/manifest.csv'
OUT=ROOT/'outputs/c3_followup/cloud_proxy'
OUT.mkdir(parents=True,exist_ok=True)
detector=S2PixelCloudDetector(threshold=0.4,average_over=4,dilation_size=2,all_bands=True)
with MANIFEST.open(newline='') as f: rows=list(csv.DictReader(f))
for i,row in enumerate(rows,1):
    with np.load(row['path'],allow_pickle=False) as data:
        # This detector uses the cloudy optical observation only; no target.
        optical=np.asarray(data['cloudy'],dtype=np.float32).transpose(1,2,0)
    reflectance=np.clip(optical,0,10000)/10000.
    scores=detector.get_cloud_probability_maps(reflectance[None])[0]
    labels=detector.get_cloud_masks(reflectance[None])[0]
    np.savez_compressed(OUT/f"{row['id']}.npz",score=scores.astype('float32'),mask=labels.astype('uint8'))
    if i%8==0 or i==len(rows):print(f'Cloud proxy {i}/{len(rows)}',flush=True)
(OUT/'provenance.json').write_text(json.dumps({'detector':'Sentinel Hub s2cloudless','source':'https://github.com/sentinel-hub/sentinel2-cloud-detector','license':'CC BY-SA 4.0','input':'cloudy S2 only; 13 bands /10000; original scene metadata unavailable','params':{'threshold':0.4,'average_over':4,'dilation_size':2,'all_bands':True},'warning':'Independent algorithm is not ground truth. Masks have not been visually or independently verified; predictions may be wrong. Not used for training, hyperparameter selection, or definitive cloud-region metrics.'},indent=2))
