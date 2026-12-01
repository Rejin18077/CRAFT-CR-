#!/usr/bin/env python3
"""Pre-register scene-only candidate split; no remote data or model scores."""
import ast,csv,hashlib,json,re,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];P=ROOT.parent/'CRAFT-CR-Proposed';D=ROOT/'data/phase2b_draft';REV='67cc2d43724a15167c050dd3060ede0e52d71e55'
PREFIX={'spring':'ROIs1158','summer':'ROIs1868','fall':'ROIs1970','winter':'ROIs2017'}
def author_splits():
 tree=ast.parse((ROOT/'external/UnCRtainTS/data/dataLoader.py').read_text());found={}
 for n in ast.walk(tree):
  if not isinstance(n,ast.Assign) or len(n.targets)!=1:continue
  t=n.targets[0]
  if not isinstance(t,ast.Subscript) or not isinstance(t.value,ast.Attribute) or t.value.attr!='splits' or not isinstance(t.slice,ast.Constant) or t.slice.value not in ('train','val','test'):continue
  try:v=ast.literal_eval(n.value)
  except (ValueError,TypeError):continue
  if isinstance(v,list) and v and str(v[0]).startswith('ROIs'):found[t.slice.value]=set(v)
 if len(found)!=3:raise ValueError('Cannot parse author scene lists')
 return found

def main():
 if (D/'split_plan.json').exists():raise FileExistsError('Draft already exists; create a separately versioned plan rather than overwriting candidate test selection')
 with (D/'sample_inventory.csv').open(newline='') as f:inventory=list(csv.DictReader(f))
 with (P/'data/larger_pilot/manifest.csv').open(newline='') as f:old=list(csv.DictReader(f))
 author=author_splits();tree=json.loads((D/'mirror_tree_67cc2d43724a.json').read_text());files={x['path']:x for x in tree if x.get('path','').endswith('.parquet')};seen={r['scene_group'] for r in inventory};chosen=[]
 for season in ('spring','summer','fall','winter'):
  candidates=[]
  for item in author['train']:
   match=re.fullmatch(rf'{PREFIX[season]}_{season}_s1/s1_(\d+)',item)
   if match:
    n=int(match.group(1));path=f'{season}/scene_{n}.parquet'
    if f'{season}:{n}' not in seen and path in files and not any(item in author[s] for s in ('val','test')):candidates.append(n)
  candidates.sort()
  if len(candidates)<3:raise ValueError(f'Not enough unused scenes in {season}')
  for role,n,want in zip(('train','val','test'),candidates[:3],(96,16,32)):
   path=f'{season}/scene_{n}.parquet';info=files[path]
   chosen.append({'split':role,'season':season,'scene_id':n,'scene_group':f'{season}:{n}','requested_samples':want,'author_partition':'UnCRtainTS_train','parquet_path':path,'parquet_bytes':info['size'],'parquet_lfs_sha256':info.get('lfs',{}).get('oid'),'selection':'smallest unused numeric scene IDs per season; assigned train, val, test in ascending order; no model scores used'})
 roles={};out=[]
 for r in old:
  sid=r['id'];role=r['split'];group=r['roi'];path=Path(r['path'])
  if group in roles and roles[group]!=role:raise ValueError('Existing scene crosses splits')
  roles[group]=role
  if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:raise ValueError(f'Existing file checksum mismatch {sid}')
  record=next((item for item in inventory if item['path']==str(path.resolve())),None)
  if record is None:raise ValueError(f'Missing inventory for {sid}')
  out.append({'sample_id':sid,'scene_group':group,'season':r['season'],'split':role,'path':str(path.resolve()),'sha256':r['sha256'],'content_sha256':record['content_sha256'],'origin':'existing_larger_pilot','status':'draft_not_final','source_revision':REV})
 if len({r['sample_id'] for r in out})!=len(out):raise ValueError('Duplicate in existing rows')
 for r in chosen:
  if r['scene_group'] in roles:raise ValueError('Candidate scene overlap')
  roles[r['scene_group']]=r['split']
 fields=['sample_id','scene_group','season','split','path','sha256','content_sha256','origin','status','source_revision']
 for role in ('train','val','test'):
  with (D/(role+'_manifest.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(r for r in out if r['split']==role)
 plan={'status':'DRAFT_NOT_FINAL_NO_TEST_PIXELS_DOWNLOADED','revision':REV,'author_scene_lists_commit':'5e1f1b58e993645e765b64e10b6e9c7ff828b36f','target':{'train':512,'val':128,'test':128},'available':dict(Counter(r['split'] for r in out)),'planned_additions':chosen,'test_rule':'New candidate test scenes exclude every scene in the local prior-use inventory and are chosen without model output or evaluation; geographic independence and source split equivalence remain unverified.','sample_selection':'Within each new scene select the earliest and latest row groups that each contain at least half the requested count, then hash-rank patch IDs with a fixed seed within each group; exact samples are not selected until metadata retrieval. Fail if there are fewer than two eligible groups rather than silently substitute. This is not representative random sampling of all scene patches.','warning':'Incomplete draft, not a finalized test split; original geographic/band/nodata metadata unavailable; all candidate scenes are author-loader training partition, not official test. Geographic and checkpoint-split independence are unverified.'}
 plan['frozen_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [D/'sample_inventory.csv',D/'mirror_tree_67cc2d43724a.json',D/'train_manifest.csv',D/'val_manifest.csv',D/'test_manifest.csv',ROOT/'external/UnCRtainTS/data/dataLoader.py']}
 (D/'split_plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps({'available':plan['available'],'planned_scenes':chosen},indent=2))
if __name__=='__main__':main()
