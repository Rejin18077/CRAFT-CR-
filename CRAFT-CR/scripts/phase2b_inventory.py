#!/usr/bin/env python3
"""Inventory existing local real-data NPZ files and documented prior uses."""
import csv,hashlib,json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; PROPOSED=ROOT.parent/'CRAFT-CR-Proposed'; OUT=ROOT/'data/phase2b_draft'
MANIFESTS={'viewer_pilot':ROOT/'data/mirror_pilot/manifest.csv','seasonal_pilot':ROOT/'data/seasonal_pilot/manifest.csv','c3_pilot_training':PROPOSED/'data/training_manifest.csv','c3_exploratory':PROPOSED/'data/expanded_validation/manifest.csv','c3_larger_pilot':PROPOSED/'data/larger_pilot/manifest.csv'}
PATTERN=re.compile(r'^(spring|summer|fall|winter)_(\d+)_(p\d+)$')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,rows,fields=None):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def inventory():
 if (OUT/'split_plan.json').exists():raise FileExistsError('The prior-use snapshot is frozen by split_plan.json; create a separate version rather than overwriting it')
 OUT.mkdir(parents=True,exist_ok=True);uses=defaultdict(list);by_path=defaultdict(list)
 for label,path in MANIFESTS.items():
  with path.open(newline='') as f:
   for r in csv.DictReader(f):
    p=Path(r['path']);sid=r.get('id') or p.stem;role=r.get('cohort') or r.get('split','unknown');uses[sid].append(f'{label}:{role}');by_path[str(p.resolve())].append(label)
 files=sorted((ROOT/'data').glob('*/samples/*.npz'))+sorted((PROPOSED/'data').glob('*/samples/*.npz'));rows=[]
 for i,path in enumerate(files,1):
  sid=path.stem;match=PATTERN.fullmatch(sid)
  if not match:raise ValueError(f'Unexpected sample filename: {path}')
  season,scene,patch=match.groups();fingerprint=hashlib.sha256();stats={};invalid={}
  with np.load(path,allow_pickle=False) as d:
   for key,count in [('sar',2),('cloudy',13),('target',13)]:
    x=np.asarray(d[key]);expected=(count,256,256)
    if x.shape!=expected:raise ValueError(f'{path}: {key} {x.shape} != {expected}')
    fingerprint.update(key.encode());fingerprint.update(str(x.dtype).encode());fingerprint.update(x.tobytes(order='C'))
    invalid[key]=int((~np.isfinite(x)).sum());stats[key+'_dtype']=str(x.dtype);stats[key+'_min']=float(np.nanmin(x));stats[key+'_max']=float(np.nanmax(x))
  source='viewer_unpinned' if 'mirror_pilot' in path.parts else 'pinned_mirror_revision'
  rows.append(dict(sample_id=sid,season=season,scene_id=scene,scene_group=f'{season}:{scene}',path=str(path.resolve()),file_sha256=digest(path),content_sha256=fingerprint.hexdigest(),file_bytes=path.stat().st_size,source_kind=source,mirror_revision='67cc2d43724a15167c050dd3060ede0e52d71e55' if source!='viewer_unpinned' else 'viewer_not_revision_pinned',prior_uses=';'.join(sorted(set(uses[sid]))),manifest_references=';'.join(by_path[str(path.resolve())]),nonfinite_sar=invalid['sar'],nonfinite_cloudy=invalid['cloudy'],nonfinite_target=invalid['target'],**stats))
  if i%64==0:print(f'Inventoried {i}/{len(files)} local files',flush=True)
 write(OUT/'sample_inventory.csv',rows)
 ids=defaultdict(list);content=defaultdict(list)
 for r in rows:ids[r['sample_id']].append(r);content[r['content_sha256']].append(r)
 collisions=[{'sample_id':sid,'paths':' | '.join(r['path'] for r in group),'same_content':len({r['content_sha256'] for r in group})==1} for sid,group in ids.items() if len(group)>1]
 exact=[{'content_sha256':key,'sample_ids':' | '.join(r['sample_id'] for r in group),'paths':' | '.join(r['path'] for r in group)} for key,group in content.items() if len(group)>1]
 write(OUT/'duplicate_ids.csv',collisions,['sample_id','paths','same_content']);write(OUT/'duplicate_content.csv',exact,['content_sha256','sample_ids','paths'])
 status={'local_npz_files':len(rows),'unique_sample_ids':len(ids),'duplicate_id_groups':len(collisions),'same_id_different_array_groups':sum(not x['same_content'] for x in collisions),'duplicate_content_groups':len(exact),'local_scene_groups':len({r['scene_group'] for r in rows}),'by_season_files':dict(Counter(r['season'] for r in rows)),'nonfinite_files':sum(any(r[k]>0 for k in ('nonfinite_sar','nonfinite_cloudy','nonfinite_target')) for r in rows),'missing_geospatial_metadata':True,'note':'Source checksums are hashes of local files; not an upstream checksum or proof of physical alignment. IDs deduplicate prior uses across manifests.'}
 (OUT/'inventory_summary.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2));return rows
if __name__=='__main__':inventory()
