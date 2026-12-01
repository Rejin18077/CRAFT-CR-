#!/usr/bin/env python3
"""Select and download pinned mirror row groups only after explicit bulk approval."""
import argparse,csv,hashlib,io,json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/phase2b_draft';O=ROOT/'data/phase2b_prepared';REV='67cc2d43724a15167c050dd3060ede0e52d71e55';SEED='phase2b-v1-42'
FIELDS=['sample_id','scene_group','season','split','path','sha256','content_sha256','origin','status','source_revision']

class ChunkedReader(io.RawIOBase):
 """Bound each file read and retry transient errors; reports bytes delivered, not network bytes."""
 def __init__(self,source,chunk_bytes=4*1024*1024,retries=8,progress_seconds=5):
  super().__init__();self.source=source;self.chunk_bytes=chunk_bytes;self.retries=retries;self.progress_seconds=progress_seconds
  self.total=0;self.last_total=0;self.last_time=time.monotonic();self.context='opening'
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.source.tell()
 def seek(self,offset,whence=io.SEEK_SET):return self.source.seek(offset,whence)
 def read(self,size=-1):
  import aiohttp
  if size is None or size<0:
   position=self.tell();self.seek(0,io.SEEK_END);size=self.tell()-position;self.seek(position)
  pieces=[];remaining=size
  while remaining>0:
   length=min(remaining,self.chunk_bytes);position=self.tell()
   for attempt in range(self.retries+1):
    try:
     self.seek(position);data=self.source.read(length);break
    except (TimeoutError,ConnectionError,aiohttp.ClientConnectionError,aiohttp.ServerTimeoutError) as exc:
     if attempt==self.retries:raise
     delay=min(2**attempt,30)
     print(f'{self.context}: transient read error ({type(exc).__name__}); retry {attempt+1}/{self.retries} after {delay}s',flush=True);time.sleep(delay)
   if not data:break
   pieces.append(data);remaining-=len(data);self.total+=len(data);now=time.monotonic()
   if now-self.last_time>=self.progress_seconds:
    rate=(self.total-self.last_total)/(now-self.last_time)/1_048_576
    print(f'{self.context}: {self.total/1_048_576:.1f} MiB delivered to reader, recent {rate:.2f} MiB/s (includes cached/repeated reads)',flush=True)
    self.last_total=self.total;self.last_time=now
  return b''.join(pieces)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def arrhash(arrays):
 h=hashlib.sha256()
 for k in ('sar','cloudy','target'):
  a=arrays[k];h.update(k.encode());h.update(str(a.dtype).encode());h.update(a.tobytes(order='C'))
 return h.hexdigest()
def csvread(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def rank(scene,patch):return hashlib.sha256(f'{SEED}:{scene}:{patch}'.encode()).hexdigest()
def select_indices(meta,requested,scene,season,scene_id):
 if any(r['season']!=season or int(r['scene'])!=scene_id for r in meta):raise ValueError('Scene mismatch in metadata')
 if len({r['patch'] for r in meta})!=len(meta) or len(meta)<requested:raise ValueError(f'Insufficient or duplicate patch IDs for {scene}')
 return sorted(range(len(meta)),key=lambda i:rank(scene,meta[i]['patch']))[:requested]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--approve-bulk-download',action='store_true',help='Explicit approval for potentially multi-GB transfers');p.add_argument('--estimate',action='store_true',help='Print preflight estimate without any network access');p.add_argument('--read-retries',type=int,default=8,help='Retries for each timed-out read (default: 8)');a=p.parse_args()
 if a.read_retries<0:raise ValueError('read-retries must be nonnegative')
 plan_path=D/'split_plan.json';plan=json.loads(plan_path.read_text());plan_hash=sha(plan_path);scenes=plan['planned_additions']
 print('Scene files:',len(scenes),'combined whole-file reference GB:',round(sum(s['parquet_bytes'] for s in scenes)/1e9,2))
 footer=D/'selected_scene_footer_metadata.json'
 if footer.exists():
  metadata=json.loads(footer.read_text())
  if len(metadata)==len(scenes) and all('compressed_selected_groups_bytes' in x for x in metadata):print('Nominal selected row-group compressed bytes:',sum(x['compressed_selected_groups_bytes'] for x in metadata))
 print('Reading selected Parquet row groups may transfer multiple GB; exact bytes are unknown. Source revision is pinned.')
 if a.estimate:return
 if not a.approve_bulk_download:raise SystemExit('No transfer started. Re-run in the foreground with --approve-bulk-download only after explicit user approval.')
 if 'frozen_sha256' not in plan:raise ValueError('Plan lacks frozen provenance hashes')
 for path,digest in plan['frozen_sha256'].items():
  if sha(ROOT/path)!=digest:raise ValueError(f'Frozen plan input changed: {path}')
 import aiohttp,fsspec,pyarrow.parquet as pq
 existing=[]
 for split in ('train','val','test'):existing+=csvread(D/(split+'_manifest.csv'))
 for row in existing:
  if row['source_revision']!=REV or not Path(row['path']).is_file() or sha(row['path'])!=row['sha256']:raise ValueError(f"Existing draft file verification failed: {row['sample_id']}")
 prior_scenes={r['scene_group'] for r in csvread(D/'sample_inventory.csv')}
 groups=[s['scene_group'] for s in scenes]
 if len(groups)!=len(set(groups)) or set(groups)&prior_scenes:raise ValueError('Candidate scenes overlap prior-use inventory or each other')
 ids={r['sample_id'] for r in existing};contents={r['content_sha256'] for r in existing}
 if len(ids)!=len(existing) or len(contents)!=len(existing):raise ValueError('Existing draft contains duplicate identity/content')
 (O/'samples').mkdir(parents=True,exist_ok=True);(O/'receipts').mkdir(exist_ok=True);all_new=[]
 for item in scenes:
  scene=item['scene_group'];season=item['season'];n=int(item['scene_id']);receipt=O/'receipts'/f'{season}_{n}.json'
  reused=receipt.exists()
  if reused:
   data=json.loads(receipt.read_text())
   if data['plan_sha256']!=plan_hash:raise ValueError(f'Plan changed since receipt: {receipt}')
   rows=data['samples']
   if any(not Path(r['path']).is_file() or sha(r['path'])!=r['sha256'] for r in rows):raise ValueError(f'Receipt file hash mismatch: {receipt}')
   print(f'Reusing {len(rows)} checked samples {scene}',flush=True)
  else:
   url=f'https://huggingface.co/datasets/Hermanni/sen12mscr/resolve/{REV}/{item["parquet_path"]}'
   print(f'Opening {scene}; selected row groups may be large',flush=True)
   rows=[]
   timeout=aiohttp.ClientTimeout(total=None,sock_connect=60,sock_read=120)
   with fsspec.open(url,'rb',block_size=1024*1024,cache_type='readahead',client_kwargs={'timeout':timeout}) as source:
    f=ChunkedReader(source,retries=a.read_retries);f.context=f'{scene}: metadata'
    parquet=pq.ParquetFile(f);need=item['requested_samples']
    eligible=[i for i in range(parquet.num_row_groups) if parquet.metadata.row_group(i).num_rows >= (need+1)//2]
    if len(eligible)<2:raise ValueError(f'{scene}: fewer than two row groups with enough samples; revise and document the draft plan')
    groups=[eligible[0],eligible[-1]];counts=[(need+1)//2,need//2]
    for group,requested in zip(groups,counts):
     f.context=f'{scene}: row group {group}'
     group_receipt=O/'receipts'/f'{season}_{n}_group_{group}.json'
     if group_receipt.exists():
      saved=json.loads(group_receipt.read_text())
      if saved['plan_sha256']!=plan_hash or saved['scene_group']!=scene or saved['group']!=group:raise ValueError(f'Group receipt mismatch: {group_receipt}')
      group_rows=saved['samples']
      if len(group_rows)!=requested or any(not Path(r['path']).is_file() or sha(r['path'])!=r['sha256'] for r in group_rows):raise ValueError(f'Group receipt file hash mismatch: {group_receipt}')
      for r in group_rows:
       if r['sample_id'] in ids or r['content_sha256'] in contents:raise ValueError('Duplicate against previous rows')
       ids.add(r['sample_id']);contents.add(r['content_sha256'])
      rows.extend(group_rows);print(f'{f.context}: reused {len(group_rows)} verified samples',flush=True);continue
     print(f'{f.context}: reading metadata and preparing {requested} samples',flush=True)
     meta=parquet.read_row_group(group,columns=['season','scene','patch']).to_pylist()
     selection=select_indices(meta,requested,scene,season,n)
     # Reads entire selected row-group columns, not only the requested sample rows.
     table=parquet.read_row_group(group,columns=['sar','cloudy','target','sar_shape','opt_shape','season','scene','patch']).take(np.array(selection,dtype=np.int64))
     group_rows=[]
     for r in table.to_pylist():
      sid=f"{season}_{n}_{r['patch']}"
      if sid in ids:raise ValueError(f'Duplicate sample ID {sid}')
      arrays={}
      for key,dtype,shape in [('sar',np.float32,r['sar_shape']),('cloudy',np.int16,r['opt_shape']),('target',np.int16,r['opt_shape'])]:
       x=np.frombuffer(r[key],dtype=dtype).reshape(shape).transpose(2,0,1).copy()
       if x.shape!=((2 if key=='sar' else 13),256,256) or not np.isfinite(x).all():raise ValueError(f'Invalid array {sid}/{key}')
       arrays[key]=x
      fingerprint=arrhash(arrays)
      if fingerprint in contents:raise ValueError(f'Duplicate sample content {sid}')
      dest=O/'samples'/f'{sid}.npz'
      if dest.exists():
       with np.load(dest,allow_pickle=False) as stored:
        if any(not np.array_equal(stored[k],v) for k,v in arrays.items()):raise ValueError(f'Existing file differs: {dest}')
      else:
       temp=dest.with_suffix('.npz.part')
       with temp.open('wb') as out:np.savez_compressed(out,**arrays)
       os.replace(temp,dest)
      ids.add(sid);contents.add(fingerprint)
      group_rows.append({'sample_id':sid,'scene_group':scene,'season':season,'split':item['split'],'path':str(dest.resolve()),'sha256':sha(dest),'content_sha256':fingerprint,'origin':f'pinned_mirror:{item["parquet_path"]}:row_group_{group}','status':'candidate_complete_unverified','source_revision':REV})
     rows.extend(group_rows)
     temp=group_receipt.with_suffix('.json.part');temp.write_text(json.dumps({'plan_sha256':plan_hash,'scene_group':scene,'group':group,'samples':group_rows},indent=2));os.replace(temp,group_receipt)
     print(f'{f.context}: saved {len(group_rows)} samples and a verified group receipt',flush=True)
   if len(rows)!=need:raise ValueError(f'{scene}: wrong sample count')
   temp=receipt.with_suffix('.json.part');temp.write_text(json.dumps({'plan_sha256':plan_hash,'source_url':url,'parquet_bytes':item['parquet_bytes'],'upstream_lfs_sha256':item['parquet_lfs_sha256'],'source_hash_note':'LFS hash records entire source object; not independently verified by partial range reads.','samples':rows},indent=2));os.replace(temp,receipt)
  if reused:
   for r in rows:
    if r['sample_id'] in ids or r['content_sha256'] in contents:raise ValueError('Duplicate against prior receipt')
    ids.add(r['sample_id']);contents.add(r['content_sha256'])
  all_new.extend(rows)
  print(f'Prepared {len(rows)} samples from {scene}',flush=True)
 allrows=existing+all_new
 for row in allrows:row['status']='candidate_complete_unverified'
 for split in ('train','val','test'):
  sub=[r for r in allrows if r['split']==split]
  if len(sub)!=plan['target'][split]:raise ValueError(f'{split}: incomplete {len(sub)}/{plan["target"][split]}')
  path=O/(split+'_manifest.csv')
  stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=FIELDS);w.writeheader();w.writerows(sub);body=stream.getvalue()
  if path.exists():
   if path.read_text()!=body.replace('\r\n','\n'):raise FileExistsError(f'Existing prepared manifest differs: {path}')
   print(f'Reusing identical prepared manifest {path}',flush=True);continue
  tmp=path.with_suffix('.csv.part');tmp.write_text(body)
  os.replace(tmp,path)
 print('Candidate manifests complete; still not officially/geographically verified and not a finalized benchmark split.')
if __name__=='__main__':main()
