# C3 follow-up review: user-run instructions

This review uses an existing C3 checkpoint. It does not train or submit background jobs. Execute the command directly in the HPC terminal; it runs interactively on a GPU allocation and prints progress for each sample.

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=8G --time=00:10:00 ./scripts/review_foreground.sh
```

After completion, `reports/worse_case_review.md` lists six 64×64 held-out scene-ID crops for which C3's 13-band MAE exceeded the unchanged input, and `outputs/worse_case_review/` contains one image per case. Each image shows the cloudy input, SAR, clear reference, model output, error, M, and an independent cloud-detector score. M and detector scores are not verified masks. Higher error does not establish the cause: clouds, temporal change, registration and nodata all need consideration.

## Original GeoTIFFs

The current mirror has no original CRS, transform or nodata metadata. After obtaining and extracting the corresponding official GeoTIFFs, run:

```bash
../CRAFT-CR/.venv/bin/python scripts/audit_original_geotiffs.py --original-root /path/to/extracted/SEN12MS-CR
```

This checks expected triplet names, grid metadata, nodata flags and whether raw mirror arrays agree with matching originals; equality of grids does not prove perfect registration or geographic independence. Missing files are reported; this script never downloads data. The official record is https://mediatum.ub.tum.de/1554803.

## Independently reviewed cloud masks

The `reports/verified_cloud_mask_manifest_template.csv` file contains **no labels**. For each independently reviewed sample, provide a 64×64 binary NPY mask aligned to the model's center crop (rows/columns 96:160 of the 256×256 patch), with 1 for cloud and 0 for clear. Fill `mask_path`, `mask_provenance`, `reviewer` and `verified=yes`. The mask should be independently created/reviewed using the cloudy observation or independent metadata, not a cloud-free-target difference, and the annotation process must be documented.

Only after reviewed masks are available, run the following **foreground inference** within a GPU allocation, or change `--device` to `cpu`:

```bash
../CRAFT-CR/.venv/bin/python scripts/evaluate_verified_masks.py --masks /path/to/completed_review_manifest.csv --device cuda
```

The script refuses to treat the existing automatic detector output as verified by default. It reports per-sample cloud/clear MAE and score means; quality and provenance of user-supplied annotations still require judgment. Original nodata/registration issues remain unresolved until independently checked.
