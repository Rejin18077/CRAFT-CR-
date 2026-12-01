#!/usr/bin/env python3
"""Convert manually painted masks and record reviewer-provided provenance."""
import argparse,csv
from pathlib import Path
import numpy as np
from convert_review_mask import read_labels

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--png-dir',required=True,help='Directory containing <sample_id>_manual_mask.png files')
    p.add_argument('--reviewer',required=True,help='Identity of the independent human reviewer')
    p.add_argument('--provenance',required=True,help='Specific source and review method')
    p.add_argument('--mark-reviewed',action='store_true',help='Reviewer explicitly attests these supplied masks were independently reviewed')
    p.add_argument('--output',default=str(ROOT/'data/manual_mask_import'))
    a=p.parse_args()
    if not a.reviewer.strip() or not a.provenance.strip():raise ValueError('Reviewer and method must not be empty')
    folder=Path(a.png_dir);output=Path(a.output)
    if not folder.is_dir():raise FileNotFoundError(folder)
    if output.exists():raise FileExistsError(f'{output} already exists; choose a new --output to avoid overwriting review work')
    with (ROOT/'reports/priority_mask_review.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    masks=[]
    for row in rows:
        sid=row['sample_id'];source=folder/f'{sid}_manual_mask.png'
        if not source.is_file():continue
        labels=read_labels(source)
        if (labels!=255).sum()==0:raise ValueError(f'{source}: all pixels remain unknown; nothing to review')
        masks.append((sid,source,labels))
    if not masks:raise ValueError('No expected <sample_id>_manual_mask.png files found; no labels were created')
    output.mkdir(parents=True);manifest=[]
    for sid,source,labels in masks:
        dest=output/f'{sid}.npy';np.save(dest,labels)
        manifest.append({'sample_id':sid,'mask_path':str(dest.resolve()),'mask_provenance':f'{a.provenance}; source {source.name}','reviewer':a.reviewer,'verified':'yes' if a.mark_reviewed else 'no'})
        print(f"{sid}: clear={(labels==0).sum()} cloud={(labels==1).sum()} unknown={(labels==255).sum()}",flush=True)
    path=output/'mask_manifest.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest[0]));writer.writeheader();writer.writerows(manifest)
    print(f'Saved {len(manifest)} supplied masks and {path}.')
    if not a.mark_reviewed:print('Masks remain unverified; no cloud/clear evaluation can use this manifest.')
    else:print('verified=yes records your explicit attestation; this script cannot independently verify annotation quality.')
if __name__=='__main__':main()
