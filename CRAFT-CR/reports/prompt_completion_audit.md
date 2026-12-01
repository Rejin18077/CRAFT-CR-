# Original CRAFT-CR prompt: implementation and experiment audit

Updated 2026-11-14. This is a status report, not a claim of benchmark success. The original prompt asks for both runnable research software and real, verified comparisons; those are different deliverables. The proposed-only project remains in `../CRAFT-CR-Proposed`; baseline and comparison work stays here.

| Requirement | Status and evidence | Remaining limitation |
|---|---|---|
| Proposed canonical C3 architecture | Implemented in `../CRAFT-CR-Proposed/src/craft_cr/models.py`; source-inspired attention/blocks are shared with this comparison project. Real pilot checkpoint `../CRAFT-CR-Proposed/outputs/larger_pilot/best.pt` exists. | Full scientific validation, real-band/geospatial verification, and full-dataset training remain incomplete. |
| A0/A1, B and C ablations | Implemented via `src/craft_cr/official_attcr.py`, `models.py`, and `experiment.py`; configured in `configs/full_ablations.yaml`. The earlier A1/B/C1/C2/C3/C7_SAM pilot ran on a fixed 64-crop training subset. | A0/C4/C5/C6 and full planned ablations not trained on a verified full dataset. Equal parameter counts are not guaranteed. |
| Official ATT-CR source and checkpoint | Official repo and checkpoint present; checkpoint loads strictly, CPU forward and chunked scan reference tests pass. | CUDA extension output/gradient parity and pretrained checkpoint split equivalence not verified. Official source training recipe differs from common experiment config; see `references_and_deviations.md`. |
| Data engineering and official split | GeoTIFF identity indexer, CRS/grid/nodata reader, configurable verified geographic ROI mapping, split preflight and metadata-only geospatial audit implemented. Pinned small mirror pilots available. | Matching original SEN12MS-CR GeoTIFFs and a verified geographic ROI mapping are not available locally. Mirror files do not restore CRS/nodata and do not prove geographic independence or band order. Full official train/test split has not been evaluated. |
| Cloud masks | Optional separate training and evaluation mask inputs; target-difference pseudo labels explicitly training-only. User-painted masks and s2cloudless predictions exist in proposed folder. | No independent reviewed evaluation masks for the experiments; s2cloudless is an unverified proxy. Cloud/clear metrics require defensible labels. |
| Training protocol | AdamW, gradient clipping, deterministic seeds, optional CUDA AMP, accumulation, MultiStepLR, optional early stopping, component CSV, atomic checkpoints with optimizer/scheduler/scaler/RNG, and configuration/manifest resume guards. Full recipe in `configs/full_experiment.yaml`. | 256×256 full-model GPU memory, AMP stability, scheduler parity with original upstream, and end-to-end full-run throughput are not measured. AMP can affect numerical behavior and requires GPU validation. No DDP or torch.compile integration. |
| Evaluation and analysis | MAE/RMSE/PSNR/SSIM/SAM/NDVI, optional mask metrics, per-band MAE, input comparison, evaluation CSVs, per-ROI bootstrap summaries, coverage bins for supplied masks, and comparison plot are implemented. | Full-dataset metrics, independent-test metrics, ROI confidence intervals and coverage analyses have not been produced from verified data. Package SSIM and zero-norm SAM conventions are not identical to every author evaluator. |
| Source-based metric parity | ATT-CR PSNR/SSIM and all five metrics from the dataset-site-linked UnCRtainTS evaluator are compared numerically on unmasked synthetic arrays. | Invalid-data behavior, full pipeline and split parity remain unverified; default package metrics use different SSIM conventions. |
| Compute measurements | Parameters, synchronized inference latency and peak GPU memory script; synthetic training-step benchmark tool. | 256×256 training/inference runtime and memory for this experiment not yet measured; FLOPs/MACs of custom attention not measured. |
| Notebook and tests | `notebooks/CRAFT_CR_Experiments.ipynb` has synthetic walkthrough and opt-in real-workflow instructions; fresh-kernel CPU execution performed. Tests include shape, gradients, checkpoint, metrics, resume, splits and synthetic GeoTIFF checks. | Notebook does not automatically perform the full experiments or display nonexistent results; additional GPU/CUDA parity tests remain. |
| Full experiment | Configured as user-run foreground commands; no GPU jobs started by the assistant. | Official original data and verified ROI split are missing. Full training, untouched test evaluation, required multi-seed runs, image galleries and benchmark conclusions have not been performed. |
| Optional uncertainty D | Uncalibrated variance utilities exist. | Full uncertainty ensemble and calibration are optional and not evaluated. |

## Practical next steps, in order

1. Obtain the original GeoTIFF dataset and split supplements from the [SEN12MS-CR site](https://patricktum.github.io/cloud_removal/sen12mscr/), which describes its 122,218 triplets. The documented public FTP endpoint responded on 2026-11-14; the spring SAR archive alone reports 13,229,071,106 bytes. Check quota and allow additional space for extraction; total transfer time and exact storage use have not been measured. The HTTPS endpoint returned 401 during our check. Do not silently substitute the mirror for original geospatial metadata.
2. Establish official split membership and a **verified geographic** ROI grouping, including any cross-season location equivalences. Provide a CSV with `season,scene_id,roi,split` (train/test); `roi` must be based on verified geography, not guessed from a scene number. Use `scripts/prepare_data.py`, `scripts/validate_experiment.py` and `scripts/audit_geospatial_manifest.py`. The geospatial tool checks metadata and conservative bounding boxes; it cannot establish subpixel registration or pixel validity.
3. Run the user-controlled synthetic GPU training-step benchmark on a 256×256 patch to estimate time/memory for each architecture, validate AMP and set realistic Slurm limits. Its throughput excludes dataset I/O and validation, so extrapolations are only planning estimates.
4. On the verified common data, run A1, B, C1, C2, C3, and the L1/SAM C7 controls using the same schedule and seeds. Keep validation for selection; only then freeze choices and run the reserved official test. Add the remaining ablations, independently reviewed masks, seeds and source parity checks as resources permit. Do not claim pretrained A1 fairness until its split is confirmed.

## Commands

The following are **not run automatically**; paths are placeholders until the real data and verified split exist:

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
# Explicit opt-in required by the original prompt; runs in your terminal.
DOWNLOAD_DATA=True ./scripts/download_original_foreground.sh /path/to/archive-directory
# Extract the archives to /path/to/original/extracted, then provide verified_rois.csv.
.venv/bin/python scripts/prepare_data.py --root /path/to/original/extracted --roi-splits /path/to/verified_rois.csv --output manifests/sen12ms.csv
.venv/bin/python scripts/validate_experiment.py --manifest manifests/sen12ms.csv
.venv/bin/python scripts/audit_geospatial_manifest.py --manifest manifests/sen12ms.csv --output outputs/geospatial_audit
```

For a user-initiated interactive GPU allocation (adjust wall time and resources after the synthetic benchmark):

```bash
.venv/bin/python -u scripts/benchmark_training.py --config configs/full_experiment.yaml --size 256 --output outputs/benchmark/c3_train_256.json
.venv/bin/python -u scripts/run_ablations.py --config configs/full_core.yaml
```

The benchmark uses random tensors, makes temporary in-memory optimizer updates, and saves no trained weights. The ablation command actually trains six models from scratch; it can be expensive and is not a background job by itself. The common recipe is **not** an exact upstream ATT-CR training reproduction. For real full-test evaluation, use a frozen model checkpoint with `scripts/evaluate.py --checkpoint /path/to/best.pt --split test`; repeat for selected models only after validation decisions are frozen. Store measured and published numbers separately.
