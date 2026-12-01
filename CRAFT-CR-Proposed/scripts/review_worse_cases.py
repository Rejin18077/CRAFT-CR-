#!/usr/bin/env python3
"""Foreground-only review of crops where saved C3 MAE exceeds input MAE."""
import argparse,csv
from pathlib import Path
from evaluate_c3 import evaluate

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu',help='cpu or cuda; requests no GPU itself')
    args=parser.parse_args();output=ROOT/'outputs/worse_case_review';output.mkdir(parents=True,exist_ok=True)
    metrics=ROOT/'outputs/c3_followup/saved_pilot/per_sample.csv'
    source=ROOT/'data/expanded_validation/manifest.csv'
    with metrics.open(newline='') as f:
        bad=[r for r in csv.DictReader(f) if r['cohort']=='new_scene_holdout' and float(r['mae'])>float(r['input_mae'])]
    bad.sort(key=lambda r:float(r['mae'])-float(r['input_mae']),reverse=True)
    if not bad:raise ValueError('No worse cases in the existing evaluation')
    with source.open(newline='') as f:rows=list(csv.DictReader(f))
    lookup={r['id']:r for r in rows}
    if any(r['sample_id'] not in lookup for r in bad):raise ValueError('Evaluation and source manifest do not match')
    manifest=output/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(lookup[r['sample_id']] for r in bad)
    print(f'Found {len(bad)} worse cases. Reconstructing only these cases; no training.',flush=True)
    evaluate(ROOT/'checkpoints/c3_pilot_best.pt',manifest,output,args.device,save_gallery=True,gallery_all=True)
    report=ROOT/'reports/worse_case_review.md';lines=['# C3: worse-case review','','These held-out scene-ID crops had greater 13-band MAE after C3 than the unchanged cloudy input. The errors alone do not reveal whether a specific pixel is cloudy, clear, misregistered, or affected by temporal change. Original geospatial and nodata metadata are unavailable. Cloud detector output is unverified.','', '| Sample | Input MAE | C3 MAE | Image |','|---|---:|---:|---|']
    for r in bad:
        lines.append(f"| {r['sample_id']} | {float(r['input_mae']):.4f} | {float(r['mae']):.4f} | [View](../outputs/worse_case_review/case_{r['sample_id']}.png) |")
    lines+=['','Each image shows the cloudy input, SAR VV, clear reference, C3 reconstruction, 13-band mean absolute error, learned map M and independent detector score. RGB panels use a display stretch. Neither M nor detector scores are verified cloud masks. No training occurs in this review.']
    report.write_text('\n'.join(lines)+'\n')
    print(f'Finished. Images: {output}; report: {report}',flush=True)
if __name__=='__main__':main()
