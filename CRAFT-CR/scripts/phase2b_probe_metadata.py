import concurrent.futures,json
from pathlib import Path
import fsspec,pyarrow.parquet as pq
p=json.load(open('data/phase2b_draft/split_plan.json'));rev=p['revision']
def check(item):
 url=f'https://huggingface.co/datasets/Hermanni/sen12mscr/resolve/{rev}/{item["parquet_path"]}'
 try:
  with fsspec.open(url,'rb',block_size=262144,cache_type='readahead') as f:
   pf=pq.ParquetFile(f);meta=pf.metadata;need=item['requested_samples'];eligible=[i for i in range(meta.num_row_groups) if meta.row_group(i).num_rows>=(need+1)//2];groups=[eligible[0],eligible[-1]] if len(eligible)>=2 else []
   result={'scene_group':item['scene_group'],'total_rows':meta.num_rows,'row_groups':meta.num_row_groups,'eligible_groups':groups,'selected_group_rows':[meta.row_group(i).num_rows for i in groups],'compressed_selected_groups_bytes':sum(meta.row_group(i).column(c).total_compressed_size for i in groups for c in range(meta.num_columns)),'requested_samples':need}
 except Exception as e:result={'scene_group':item['scene_group'],'error':f'{type(e).__name__}: {e}'}
 print(result,flush=True);return result
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:out=list(pool.map(check,p['planned_additions']))
Path('data/phase2b_draft/selected_scene_footer_metadata.json').write_text(json.dumps(out,indent=2))
