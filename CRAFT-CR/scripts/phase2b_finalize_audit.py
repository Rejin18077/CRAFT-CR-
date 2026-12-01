#!/usr/bin/env python3
"""Verify and hash the completed mirror subset; no model inference or training."""
import csv,hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch,yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from craft_cr.phase2b_data import validate_manifests,Phase2BMirrorDataset
D=ROOT/'data/phase2b_draft';P=ROOT/'data/phase2b_prepared';REPORT=ROOT/'reports/phase2b_verified_data.json';FREEZE=P/'manifest_freeze.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readcsv(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
 torch.set_num_threads(1);plan_path=D/'split_plan.json';plan=json.loads(plan_path.read_text());plan_hash=sha(plan_path)
 for path,digest in plan['frozen_sha256'].items():
  if sha(ROOT/path)!=digest:raise ValueError(f'Frozen draft input changed: {path}')
 paths={s:P/(s+'_manifest.csv') for s in ('train','val','test')}
 parts=validate_manifests(paths,plan['target'],prior_use_inventory=D/'sample_inventory.csv')
 rows={r['sample_id']:r for split in parts.values() for r in split}
 configs=[yaml.safe_load((ROOT/f'configs/phase2b_draft/{n}.yaml').read_text()) for n in ('A1','B','C1','C2','C3')]
 reference={k:v for k,v in configs[0].items() if k!='model'}
 if any({k:v for k,v in c.items() if k!='model'}!=reference for c in configs):raise ValueError('Model data configs differ')
 if reference['input_mask_policy']!='none' or reference['crop_size']!=256 or reference['single_scale_projection']!='legacy_v1' or reference['experiment_ready'] is not False:raise ValueError('Unexpected policy/readiness')
 for split in ('train','val','test'):
  for old in readcsv(D/(split+'_manifest.csv')):
   r=rows.get(old['sample_id'])
   if not r or any(r[k]!=old[k] for k in ('scene_group','split','path','sha256','content_sha256','source_revision')):raise ValueError(f"Draft sample mismatch {old['sample_id']}")
 expected_new={}
 for scene in plan['planned_additions']:
  season=scene['season'];n=scene['scene_id'];receipt=P/'receipts'/f'{season}_{n}.json';data=json.loads(receipt.read_text())
  if data['plan_sha256']!=plan_hash or len(data['samples'])!=scene['requested_samples']:raise ValueError(f'Receipt differs: {receipt}')
  for r in data['samples']:
   sid=r['sample_id']
   if sid in expected_new or sid not in rows:raise ValueError(f'Unexpected receipt ID: {sid}')
   if r['split']!=scene['split'] or r['scene_group']!=scene['scene_group']:raise ValueError(f'Receipt scene mismatch: {sid}')
   if any(rows[sid][k]!=r[k] for k in ('path','sha256','content_sha256','source_revision','split','scene_group','origin')):raise ValueError(f'Manifest differs from receipt: {sid}')
   expected_new[sid]=1
 existing_ids={r['sample_id'] for s in ('train','val','test') for r in readcsv(D/(s+'_manifest.csv'))}
 if set(rows)!=existing_ids|set(expected_new) or existing_ids&set(expected_new):raise ValueError('Missing/extra samples across draft and receipts')
 stats={};total=0
 for split in ('train','val','test'):
  ds=Phase2BMirrorDataset(paths,split,plan['target'],prior_use_inventory=D/'sample_inventory.csv');seasons=Counter();scenes=set();invalid_inputs=invalid_targets=0;ranges={k:[float('inf'),float('-inf')] for k in ('sar','cloudy','target')}
  for i,r in enumerate(parts[split]):
   sample=ds[i]
   if sample['s1_sar'].shape!=(2,256,256) or sample['s2_cloudy'].shape!=(13,256,256) or sample['s2_clear'].shape!=(13,256,256):raise ValueError('Bad normalized output shape')
   if any(x.dtype!=torch.float32 or not torch.isfinite(x).all() for x in (sample['s1_sar'],sample['s2_cloudy'],sample['s2_clear'])):raise ValueError('Nonfinite normalized data')
   invalid_inputs+=int((sample['input_valid_mask']==0).sum());invalid_targets+=int((sample['valid_mask']==0).sum());seasons[r['season']]+=1;scenes.add(r['scene_group'])
   with np.load(r['path'],allow_pickle=False) as archive:
    for key in ranges:
     x=archive[key];ranges[key][0]=min(ranges[key][0],float(x.min()));ranges[key][1]=max(ranges[key][1],float(x.max()))
   total+=1
   if total%64==0 or total==sum(plan['target'].values()):print(f'Verified {total}/{sum(plan["target"].values())} files (integrity only; no model inference)',flush=True)
  stats[split]={'samples':len(ds),'scenes':len(scenes),'by_season':dict(seasons),'input_invalid_pixels_finite_only':invalid_inputs,'loss_invalid_pixels_finite_only':invalid_targets,'raw_ranges':ranges}
 freeze={'status':'candidate_hash_frozen_geographic_and_source_unverified','manifest_sha256':{s:sha(path) for s,path in paths.items()},'plan_sha256':plan_hash,'prior_inventory_sha256':sha(D/'sample_inventory.csv'),'mirror_tree_sha256':sha(D/'mirror_tree_67cc2d43724a.json'),'description':'Hash freeze detects changes; it does not make files immutable or certify official test status.'}
 body=json.dumps(freeze,indent=2)+'\n'
 if FREEZE.exists() and FREEZE.read_text()!=body:raise FileExistsError('Existing manifest freeze differs; refusing overwrite')
 if not FREEZE.exists():FREEZE.write_text(body)
 report={'manifest_status':freeze['status'],'counts':stats,'source_receipt_scenes':len(plan['planned_additions']),'source_receipt_samples':len(expected_new),'reused_existing_samples':len(existing_ids),'duplicate_sample_ids':0,'duplicate_file_hashes':0,'duplicate_content_hashes':0,'cross_split_scene_overlap':0,'known_prior_test_scene_overlap':0,'frozen_hashes':freeze,'warning':'Integrity and scene IDs verified, not geographic independence, original TIFF correspondence, registration, physical band/SAR interpretation, nodata semantics, cloud masks or official benchmark equivalence. Candidate test pixels inspected only for integrity, never model outputs. Training configs remain disabled.'}
 if REPORT.exists():raise FileExistsError(f'Report already exists, refusing overwrite: {REPORT}')
 REPORT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
