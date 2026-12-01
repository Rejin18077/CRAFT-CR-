#!/usr/bin/env python3
"""Package existing model-blind images and an unfilled review tool."""
import csv,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
with (ROOT/'reports/priority_mask_review.csv').open(newline='') as f: rows=list(csv.DictReader(f))
dest=ROOT/'reports/cloud_review_packet.zip'
if dest.exists():raise SystemExit(f'{dest} already exists; choose a new name or move it before rebuilding')
readme='''C3 cloud review packet — NO verified labels are included.

1. Extract this ZIP to a local computer and open cloud_annotation.html in a browser.
2. Open one of the 64x64 PNGs under optical_inputs/. The images contain cloudy optical data only; no clear target, C3 output, or model score is included.
3. An independent, suitably qualified reviewer marks only pixels they can justify: cloud, clear, or unknown. All pixels start unknown. Use no model-derived or target-difference labels.
4. Download the resulting *_manual_mask.png. Repeat after saving each image: opening another image resets the previous annotation.
5. Copy the mask PNGs into the HPC project folder. The instructions in docs/preservation_experiment.md explain conversion and recording the reviewer and provenance.

The six samples were selected after examining poor model performance, so they are a debugging set, not a representative or fresh test set. A reviewer marking a mask does not automatically guarantee ground-truth quality. Original CRS, nodata and registration are not independently verified. Sample label meanings: exported PNG grayscale 0=clear, 255=cloud, 127=unknown.
'''
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT/'tools/cloud_annotation.html','cloud_annotation.html')
    z.write(ROOT/'reports/priority_mask_review.csv','priority_mask_review.csv')
    z.writestr('START_HERE.txt',readme)
    for row in rows:
        for suffix in ('rgb','swir_nir_red'):
            name=f"{row['sample_id']}_{suffix}.png";source=ROOT/'outputs/cloud_annotation_inputs'/name
            if not source.is_file():raise FileNotFoundError(source)
            z.write(source,'optical_inputs/'+name)
print(f'Created {dest}: {len(rows)} sample IDs, no masks, no predictions, no reference targets.')
