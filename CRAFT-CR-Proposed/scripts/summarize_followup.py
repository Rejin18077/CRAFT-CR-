"""Summarize C3-only runs without asserting benchmark or cloud-mask accuracy."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'outputs/c3_followup';REPORT=ROOT/'reports/c3_followup.md'
names=[('saved_pilot','Saved C3 pilot (seed 42)'),('seed_123_eval','C3 repeat (seed 123)'),('seed_2024_eval','C3 repeat (seed 2024)')]
results=[]
for name,label in names:
    f=OUT/name/'summary.json'
    if f.exists():results.append((label,json.loads(f.read_text())))
lines=['# C3 follow-up: preliminary analysis','','The saved pilot checkpoint was selected on 16 validation crops. The new-scene holdout contains 32 crops from four additional author-training scene IDs and was not used for checkpoint selection. Original test and validation splits remain untouched. Both cohorts use 64×64 center crops. Geographic independence, CRS, registration, sensor format, and nodata were not independently verified; scene membership and finite array values were checked. This is not an official benchmark.','', '| C3 model | Cohort | Samples / scenes | Input MAE ↓ | C3 MAE ↓ | Improved crops | PSNR (dB) ↑ | SAM (degrees) ↓ |', '|---|---|---:|---:|---:|---:|---:|---:|']
if len(results)<len(names):
    lines[1:1]=['',f'**Status: in progress — {len(results)} of {len(names)} C3 evaluations are available.**']
for label,data in results:
    for cohort,stats in data['groups'].items():
        input_mae=f"{stats['input_mae']:.4f}" if 'input_mae' in stats else 'pending refresh'
        improved=str(stats['improved_vs_input_count']) if 'improved_vs_input_count' in stats else 'pending refresh'
        lines.append(f"| {label} | {cohort} | {stats['n']} / {stats['scenes']} | {input_mae} | {stats['mae']:.4f} | {improved} | {stats['psnr']:.2f} | {stats['sam_degrees']:.2f} |")
if len(results)==3 and all('new_scene_holdout' in r[1]['groups'] for r in results):
    maes=[r[1]['groups']['new_scene_holdout']['mae'] for r in results]
    lines+=['',f'Across these three initializations, the mean of the three holdout MAEs is {statistics.fmean(maes):.4f}; sample standard deviation across seeds is {statistics.stdev(maes):.4f}. All three use the same small training scenes and holdout crops; this is not a confidence interval or evidence of broad generalization.']
if results:
    saved=results[0][1]['groups'].get('new_scene_holdout',{})
    ranked=sorted(saved.get('band_mae',{}).items(),key=lambda pair:pair[1],reverse=True)[:3]
    if ranked:
        lines+=['','Largest average C3 band errors on the new-scene crops (normalized 0–1 range): '+', '.join(f'{band}: {value:.4f}' for band,value in ranked)+'. These are descriptive, not evidence about underlying physical causes.']
    score=saved.get('score_pearson_vs_unverified_detector')
    if score is not None:
        lines+=['',f'Across the new-scene crops, the mean per-crop pixel correlation between M and the independent detector score was {score:.3f}. Both scores are unverified, values within scenes are correlated, and this is not cloud-detection accuracy or calibration.']
lines+=['','Each repeat is trained from scratch on the same 64 training crops with 16 checkpoint-selection crops, ten epochs, AdamW learning rate 1e-4 and weight decay 1e-4; seeds are 123 and 2024. The seed-42 pilot checkpoint is preserved and was not retrained. Input MAE compares the unchanged cloudy input with the same clear reference; “improved crops” counts where C3 MAE is lower. Scores are averaged per crop; crops within a scene are correlated, so they must not be treated as 32 independent scenes. There is no model-selection decision or official-test claim.','','## Cloud score inspection','','The learned map M has no verified cloud-mask supervision and does not have a guaranteed interpretation as a cloud probability. If independent detector maps are available, their correlations with M are stored in the per-sample CSV. These are unverified proxy comparisons, not accuracy, recall, calibration, or proof of cloud detection. No cloud-region or clear-region metrics are reported. The optional preservation head remains off.','','For each model, `per_sample.csv`, `summary.json`, and example PNGs are in `outputs/c3_followup/<model>/`. The imagery uses an RGB display stretch; numerical metrics use normalized 13-band values. SAR and optical data are read only as inputs; clear references are used solely for evaluation and figures.','','The original dataset record describes CC BY 4.0: https://mediatum.ub.tum.de/1554803. The mirror is https://huggingface.co/datasets/Hermanni/sen12mscr, pinned to revision 67cc2d43724a15167c050dd3060ede0e52d71e55. Where used, the independent cloud detector is s2cloudless, CC BY-SA 4.0: https://github.com/sentinel-hub/sentinel2-cloud-detector.','','The prior comparison project and external baselines are not copied into this folder. No claim is made about improvement against another architecture.']
REPORT.parent.mkdir(parents=True,exist_ok=True);REPORT.write_text('\n'.join(lines)+'\n');print('Report:',REPORT,flush=True)
