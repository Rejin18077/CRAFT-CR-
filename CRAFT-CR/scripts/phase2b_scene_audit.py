#!/usr/bin/env python3
"""Summarize observed sample/scene reuse against author loader scene lists."""
import csv,json,sys
from collections import defaultdict
from pathlib import Path
from phase2b_make_draft import author_splits,PREFIX
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/phase2b_draft'
def main():
 author=author_splits()
 with (D/'sample_inventory.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 scenes=defaultdict(list)
 for row in rows:scenes[row['scene_group']].append(row)
 out=[]
 for scene,items in sorted(scenes.items()):
  season,n=scene.split(':');key=f'{PREFIX[season]}_{season}_s1/s1_{n}';partition=[k for k in ('train','val','test') if key in author[k]]
  uses=sorted({u for row in items for u in row['prior_uses'].split(';') if u})
  out.append({'scene_group':scene,'season':season,'scene_id':n,'unique_samples':len({r['sample_id'] for r in items}),'file_count':len(items),'author_loader_partition':'|'.join(partition) or 'unknown','prior_uses':' | '.join(uses),'geographic_independence':'unverified'})
 with (D/'scene_inventory.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 print('Wrote scene inventory:',len(out),'scenes')
if __name__=='__main__':main()
