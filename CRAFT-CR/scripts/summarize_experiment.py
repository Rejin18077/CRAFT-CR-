#!/usr/bin/env python3
"""Summarize evaluated CSVs with ROI-level bootstrap; no inference or training."""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def mean(values):return float(np.mean(values)) if values else float('nan')
def summarize(rows,seed=42,repetitions=2000):
    groups=defaultdict(list)
    for r in rows:
        if not r.get('model') or not r.get('roi') or not r.get('seed'):raise ValueError('Each row needs model, seed, roi')
        groups[(r['model'],r['seed'])].append(r)
    summaries=[];bins=[]
    for (model,run_seed),items in sorted(groups.items()):
        record={'model':model,'seed':run_seed,'samples':len(items),'rois':len({r['roi'] for r in items})}
        for metric in ('mae','rmse','psnr','ssim','sam_degrees','cloud_mae','clear_mae','ndvi_mae','ndvi_rmse'):
            values=[float(r[metric]) for r in items if r.get(metric) not in ('',None) and math.isfinite(float(r[metric]))]
            record[metric]=mean(values)
        roi_means=[]
        for roi in sorted({r['roi'] for r in items}):
            values=[float(r['mae']) for r in items if r['roi']==roi and r.get('mae') not in ('',None) and math.isfinite(float(r['mae']))]
            if values:roi_means.append(mean(values))
        if len(roi_means)>1:
            rng=np.random.default_rng(seed);v=np.array(roi_means);means=v[rng.integers(0,len(v),(repetitions,len(v)))].mean(1)
            record['roi_bootstrap_mae_low'],record['roi_bootstrap_mae_high']=[float(x) for x in np.quantile(means,[.025,.975])]
        else:record['roi_bootstrap_mae_low']=record['roi_bootstrap_mae_high']=float('nan')
        summaries.append(record)
        for label,lo,hi in [('0-20%',0,.2),('20-50%',.2,.5),('50-80%',.5,.8),('80-100%',.8,1.00001)]:
            subset=[r for r in items if r.get('evaluation_cloud_coverage') not in ('',None) and math.isfinite(float(r['evaluation_cloud_coverage'])) and lo<=float(r['evaluation_cloud_coverage'])<hi]
            vals=[float(r['mae']) for r in subset if math.isfinite(float(r['mae']))]
            bins.append({'model':model,'seed':run_seed,'coverage':label,'samples':len(subset),'rois':len({r['roi'] for r in subset}),'mae':mean(vals)})
    return summaries,bins

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',nargs='+',required=True,help='CSV files with measured rows, model, seed, roi and metrics');p.add_argument('--output',required=True);p.add_argument('--split',choices=['val','test'],required=True);a=p.parse_args()
    rows=[]
    for path in a.inputs:
        with open(path,newline='') as f:rows.extend(csv.DictReader(f))
    if not rows:raise ValueError('No measured rows')
    summary,bins=summarize(rows);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for name,data in [('summary.csv',summary),('coverage_bins.csv',bins)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (out/'method.json').write_text(json.dumps({'split':a.split,'inputs':a.inputs,'bootstrap':'2000 resamples of equally weighted ROI means; percentile 95%; seed 42; NA for fewer than 2 ROIs','coverage':'Coverage bins are reported only for supplied evaluation masks; mask validity is not independently confirmed. Coverage is not optical thickness.','warning':'Validation selects checkpoints and is not a final test. Geographic independence and preprocessing must be verified separately. Published references are not included.'},indent=2))
    fig,ax=plt.subplots(figsize=(max(6,len(summary)),4));ax.bar(range(len(summary)),[r['mae'] for r in summary]);ax.set_xticks(range(len(summary)),[r['model']+' / '+r['seed'] for r in summary],rotation=45,ha='right');ax.set_ylabel('Per-image mean MAE');ax.set_title(f'{a.split}: measured results, lower is better');fig.tight_layout();fig.savefig(out/'mae_comparison.png',dpi=140);plt.close(fig)
    print(f'Wrote summaries and plot to {out}; {a.split} only, published references excluded.')
if __name__=='__main__':main()
