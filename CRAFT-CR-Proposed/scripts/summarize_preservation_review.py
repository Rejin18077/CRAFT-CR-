#!/usr/bin/env python3
"""Summarize existing preservation CSV without running model inference."""
import csv,statistics
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'outputs/preservation_comparison/per_sample.csv'
with source.open(newline='') as f:rows=list(csv.DictReader(f))
held=[r for r in rows if r['cohort']=='new_scene_holdout' and r['seed']=='seed42']
if not held:raise SystemExit('Existing exploratory comparison results not found')
bad=sorted([r for r in held if float(r['off_mae'])>float(r['input_mae'])],key=lambda r:float(r['off_mae'])-float(r['input_mae']),reverse=True)
groups=defaultdict(list)
for r in held:groups[r['roi']].append(r)
lines=['# Preservation review: observations from saved results','','This report summarizes existing 64×64 exploratory crops; it does not run the model. The images were already inspected to choose the hypothesis, so these are not a fresh test set. Overall image errors do not identify cloudy versus clear pixels. No independently reviewed masks or original CRS/nodata metadata are currently available.','', '| Scene | Crops | Input MAE | Off MAE | On MAE |','|---|---:|---:|---:|---:|']
for roi,items in sorted(groups.items()):
    avg=lambda k:statistics.fmean(float(x[k]) for x in items)
    lines.append(f"| {roi} | {len(items)} | {avg('input_mae'):.4f} | {avg('off_mae'):.4f} | {avg('on_mae'):.4f} |")
lines+=['',f'Among the {len(held)} seed-42 crops, {len(bad)} had higher MAE with preservation off than the unchanged input. These are selected failure examples, not a representative sample.','', '| Previously worse sample | Input MAE | Off MAE | On MAE |','|---|---:|---:|---:|']
for r in bad:lines.append(f"| {r['sample_id']} | {float(r['input_mae']):.4f} | {float(r['off_mae']):.4f} | {float(r['on_mae']):.4f} |")
lines+=['','The same checkpoint was used for off/on. Preservation on scales the correction by the uncalibrated learned score M; it is not a model trained with preservation enabled. Results cannot establish whether M identifies cloud or whether clear regions were preserved. Four of the six selected worse crops share one scene and are not independent scenes.','', 'Next, use model-blind optical images for independent mask review and inspect matching original GeoTIFF metadata. `docs/preservation_experiment.md` describes both steps.']
(ROOT/'reports/preservation_observations.md').write_text('\n'.join(lines)+'\n')
with (ROOT/'reports/priority_mask_review.csv').open('w',newline='') as f:
    fields=['sample_id','mask_path','mask_provenance','reviewer','verified'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for r in bad:w.writerow({'sample_id':r['sample_id']})
print(f'Saved preservation observations and an unfilled {len(bad)}-sample priority mask template.')
