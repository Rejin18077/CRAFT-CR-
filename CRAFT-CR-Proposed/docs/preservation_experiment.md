# C3 preservation and cloud-mask review

This workflow prepares the next experiment without launching background jobs. You choose when to run each command. It uses only the proposed C3 model and saved checkpoints in this folder.

## 1. Generate model-blind optical views

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
../CRAFT-CR/.venv/bin/python scripts/prepare_annotation_inputs.py
```

The script reads only cloudy Sentinel-2 data. It writes one RGB and one SWIR/NIR/red composite per new-scene crop to `outputs/cloud_annotation_inputs/`, plus `index.csv`. It does not display the reference target, C3 prediction, M map, or automatic detector. Display images are stretched and the exact 64×64 crop is rows 96–159 and columns 96–159 of the original patch. Mirror band order, original CRS, nodata, and registration remain unverified.

## 2. Compare preservation off and on

```bash
srun --partition=rtx --account=general --qos=general \
  --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=8G \
  --time=00:10:00 ./scripts/preservation_foreground.sh
```

This is **foreground inference only**. It does not launch `sbatch`, run in the background, train, alter weights, or use the clear target as a model input. It evaluates the same three saved C3 checkpoints with the optional preservation operation applied after the same forward pass, so the model weights and inputs are identical for off/on. It prints progress in your terminal.

Results go to `outputs/preservation_comparison/`:

- `report.md`: exploratory per-seed and per-cohort 13-band metrics.
- `per_sample.csv`: input, preservation-off and preservation-on results for each crop.
- `images/`: side-by-side examples for previously identified worse cases.
- `method.json`: assumptions and limitations.

The 16 checkpoint-selection crops selected the checkpoint; the 32 new-scene crops were already inspected when choosing this hypothesis. Both are exploratory and should not be treated as a fresh test set. M is an uncalibrated learned signal. A lower error from this post-hoc operation does not prove M is a cloud mask or predict how a model trained with preservation will perform. The independent cloud detector is not used as a verified label. Cloud/clear metrics are blank unless reviewed masks are supplied.

## 3. Document independently reviewed masks

A local, offline review aid is available at `tools/cloud_annotation.html`. It opens a 64×64 model-blind optical PNG, starts every pixel as **unknown**, and lets a reviewer paint cloud or clear pixels before downloading a grayscale mask PNG. It does not load the C3 output or score map and does not automatically mark anything verified. You can use the six-case `reports/priority_mask_review.csv` template for debugging, but those samples were selected because the model performed poorly and are not a representative evaluation set. For broader review, use `reports/verified_cloud_mask_manifest_template.csv`.

For a remote VS Code session, you may need to download the HTML file and selected `outputs/cloud_annotation_inputs/*_rgb.png` files to the computer running the browser, open the HTML locally, then copy the downloaded mask PNGs back to the HPC. Changing the displayed source image resets the current annotation. The tool is a convenience, not a substitute for independent expert review.

There are currently **no verified masks**. `reports/verified_cloud_mask_manifest_template.csv` is blank and is not a source of labels. A qualified reviewer can use the model-blind optical views and relevant independent metadata to annotate clouds. Document the exact procedure and any ambiguous pixels; s2cloudless is an unverified starting aid, not ground truth. Reviewers should not use C3's score map or a cloudy-minus-clear difference as the label source.

For a 64×64 grayscale PNG use `0=clear`, `255=cloud`, `127=unknown` and turn off antialiasing or resizing. Convert it to the internal NPY encoding (`0=clear`, `1=cloud`, `255=unknown`):

```bash
../CRAFT-CR/.venv/bin/python scripts/convert_review_mask.py /path/to/manual_mask.png /path/to/manual_mask.npy
```

Fill a **copy** of the template with the sample ID, absolute NPY path, mask provenance, reviewer, and `verified=yes`. Here `verified=yes` records the user's assertion of review, not an independent guarantee by the script. Unknown pixels are excluded; no cloud/clear calculation is made for a region with no labeled pixels.

Once masks are ready, rerun the same foreground command with:

```bash
srun --partition=rtx --account=general --qos=general \
  --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=8G \
  --time=00:10:00 ./scripts/preservation_foreground.sh \
  --verified-masks /path/to/completed_mask_manifest.csv
```

Mask-specific per-sample metrics appear in `per_sample.csv`; they inherit uncertainty in annotation quality, geospatial alignment and temporal differences. For independent model-selection evidence, obtain new scene-disjoint data and reserve the official test split.

## 4. Check original GeoTIFFs

No original GeoTIFF triplets are present in this folder. Once downloaded and extracted separately, check the existing six worse cases with:

```bash
../CRAFT-CR/.venv/bin/python scripts/audit_original_geotiffs.py --original-root /path/to/extracted/SEN12MS-CR
```

It checks names, dimensions, CRS, transforms, nodata flags, and equality with mirror arrays. Matching metadata does not prove subpixel registration or geographic independence. Dataset source: https://mediatum.ub.tum.de/1554803.

### Ready-made review packet and importing reviewed masks

`reports/cloud_review_packet.zip` packages six **model-blind optical inputs**, the offline annotation page and an empty template. The six cases were selected after poor model results, so this packet is for debugging and cannot establish representative performance. Give the packet to an independent reviewer who can document the evidence and leave uncertain pixels unknown. It contains no C3 outputs, model score maps, clear references, or verified masks.

After the reviewer saves mask PNGs and copies them into a directory on the HPC, `scripts/import_reviewed_masks.py` can validate and convert the PNGs. It requires a reviewer and a description of the annotation method. By default it marks the resulting rows `verified=no`. The optional `--mark-reviewed` switch records an explicit human attestation; the software cannot verify the reviewer's expertise or annotation quality. It refuses to overwrite an existing import folder.

For example, after independent review only:

```bash
../CRAFT-CR/.venv/bin/python scripts/import_reviewed_masks.py \
  --png-dir /path/to/reviewed_pngs \
  --reviewer 'reviewer name' \
  --provenance 'document the independent source and review method' \
  --mark-reviewed
```

Then use the foreground preservation command above, passing `--verified-masks data/manual_mask_import/mask_manifest.csv --output outputs/preservation_reviewed`. Do not run the mask-specific evaluation against an empty template or treat automatic detector predictions as reviewed masks. The separate [source findings](../reports/cloud_mask_source_findings.md) explain why the discovered tile-level percentages and other-dataset masks do not establish pixel labels for these crops.
