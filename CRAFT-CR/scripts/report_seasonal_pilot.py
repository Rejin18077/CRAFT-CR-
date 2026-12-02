#!/usr/bin/env python3
"""Write pilot-only tables and a validation loss plot from completed runs."""
import csv,json,statistics
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path('outputs/seasonal_pilot');summary=list(csv.DictReader((out/'summary.csv').open())); bench={x['model']:x for x in json.loads((out/'benchmark.json').read_text())};by_season=[]
fig,ax=plt.subplots(figsize=(8,4.5))
for item in summary:
    name=item['model']; history=list(csv.DictReader((out/name/'history.csv').open()));ax.plot([int(x['epoch'])+1 for x in history],[float(x['val_l1']) for x in history],label=name)
    grouped=defaultdict(list)
    with (out/name/'val_metrics.csv').open() as f:
        for row in csv.DictReader(f):grouped[row['roi'].split(':')[0]].append(float(row['mae']))
    by_season.extend({'model':name,'season':k,'count':len(v),'mae':statistics.fmean(v)} for k,v in sorted(grouped.items()))
ax.set(xlabel='Epoch',ylabel='Validation L1',title='Held-out pilot scenes; 64×64 center crops');ax.legend(ncol=3);fig.tight_layout();fig.savefig(out/'validation_curves.png',dpi=150)
with (out/'by_season.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['model','season','count','mae']);w.writeheader();w.writerows(by_season)
lines=['# Seasonal pilot — preliminary validation only','','64 training and 16 validation center crops from selected scenes, 4 seasons, 10 epochs, seed 42. No official test data were used. Original georeferencing and independent cloud masks are absent. Values are a subset-only engineering comparison and do not establish a general improvement.','','| Model | Parameters | Val MAE | PSNR (dB) | SAM (degrees) | SSIM | Median GPU inference (ms) |','|---|---:|---:|---:|---:|---:|---:|']
for r in summary:
    b=bench[r['model']];lines.append(f"| {r['model']} | {int(r['parameters']):,} | {float(r['mae']):.4f} | {float(r['psnr']):.2f} | {float(r['sam_degrees']):.2f} | {float(r['ssim']):.3f} | {b['median_latency_ms']:.1f} |")
author_path=out/'author_val_summary.csv'
if author_path.exists():
    lines+=['','## Dataset-author evaluator','','The following directly uses the evaluator linked on the dataset page, on the same 16 validation crops. It does not establish benchmark comparability.','','| Model | MAE | PSNR (dB) | SAM (degrees) | SSIM |','|---|---:|---:|---:|---:|']
    for r in csv.DictReader(author_path.open()): lines.append(f"| {r['model']} | {float(r['MAE']):.4f} | {float(r['PSNR']):.2f} | {float(r['SAM']):.2f} | {float(r['SSIM']):.3f} |")
lines+=['','MAE/PSNR/SAM/SSIM are per-image means over 16 validation crops. SSIM uses valid windows; official evaluator parity remains unverified. Median latency is batch-1 FP32, 64×64, on a 24 GB NVIDIA RTX PRO 6000 MIG slice after warmup. MACs/FLOPs and cloud-only metrics were not measured. All models, including A1, are trained from scratch with AdamW (learning rate 1e-4) and the same training budget; each checkpoint is selected by held-out validation L1. Model capacity differs. The loss ablation C7_SAM adds a SAM term; other models use L1.','',f"Training curves: {out/'validation_curves.png'}",f"Per-season MAE: {out/'by_season.csv'}",'', 'Data mirror: https://huggingface.co/datasets/Hermanni/sen12mscr at revision 67cc2d43724a15167c050dd3060ede0e52d71e55. Scene membership was checked against the author loader; four validation scenes were reserved from its training list. See data/seasonal_pilot/provenance.json and outputs/seasonal_pilot/data_audit.json for the selection, sample hashes and limitations.', 'Author evaluator: https://github.com/PatrickTUM/UnCRtainTS/blob/5e1f1b58e993645e765b64e10b6e9c7ff828b36f/model/src/learning/metrics.py. Optical clipping and [0,1] scaling match its default loader; SAR uses the ATT-CR loader convention, which differs from UnCRtainTS defaults. The official held-out validation and test splits remain untouched.']
if (out/'diagnostics_C3.png').exists():
    lines+=['',f"C3 visual diagnostics: {out/'diagnostics_C3.png'}",f"Uncalibrated map means: {out/'diagnostic_scores.csv'}", 'Visibility, reliability and fusion-gate values are learned proxies; they do not demonstrate reconstruction quality.']
Path('reports/seasonal_pilot.md').write_text('\n'.join(lines)+'\n')
