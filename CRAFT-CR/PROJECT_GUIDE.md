# CRAFT-CR: experimental research project

> Historical research notes: commands and status statements describe earlier experiments. See the [repository README](../README.md) for the current entry point and availability of data and weights.

CRAFT-CR tests the hypothesis that cloud-aware, reliability-gated SAR–optical fusion can improve 13-band cloud removal. **No such improvement has been established.** Synthetic checks and a tiny real-data GPU pilot have run; they are software checks, not benchmark results. Start with [the notebook](notebooks/CRAFT_CR_Experiments.ipynb).

## Run the lightweight workflow

The workspace `.venv` contains CUDA-enabled PyTorch; it also runs on CPU when no GPU is allocated. In a new environment, install `requirements.txt` and select a suitable PyTorch build for your machine.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
.venv/bin/python scripts/train.py --config configs/debug.yaml
.venv/bin/python scripts/evaluate.py --checkpoint outputs/debug/best.pt --split test
.venv/bin/python scripts/run_ablations.py --config configs/ablations_debug.yaml
.venv/bin/python scripts/benchmark_compute.py --config configs/debug.yaml --size 16
```

The debug ablations are deliberately tiny and untrained; A1 uses reduced widths and random weights in that smoke run. Results must not be compared as model evidence. Outputs and environments are excluded from version control.

## Official ATT-CR model

The original repository has been cloned locally to `external/ATT-CR`, including its SEN12MS checkpoint. If absent, obtain it with `git clone https://github.com/wuyang2691/ATT-CR.git external/ATT-CR`. The adapter imports the original source and loads the checkpoint strictly. It converts `[0,1]` optical data to upstream `[0,5]` and concatenates SAR first, as required by the original residual path. The upstream CUDA-only causal operator and masks are replaced at runtime by an inclusive chunked PyTorch scan; source files are not edited. This scan is tested against a dense reference, but **parity with the original CUDA extension and published metrics is unverified**. Pretrained checkpoint split equivalence is also unknown. See [the source audit](references_and_deviations.md).

## Data setup and real experiments

Get SEN12MS-CR and its official splits from [the dataset site](https://patricktum.github.io/cloud_removal/sen12mscr/). The dataset is not included or downloaded automatically. The [mediaTUM dataset record](https://mediatum.ub.tum.de/1554803) lists CC BY 4.0 and describes a 272 GB download; retain attribution and review applicable Copernicus terms.

Prepare a CSV with `season,scene_id,roi,split`, using **verified geographic ROI identifiers** and official `train`/`test` membership. Different scenes or seasons for the same location must share an `roi`. The indexer creates a seed-recorded validation partition from training ROIs and rejects missing/duplicate triplets or cross-split ROI IDs:

```bash
.venv/bin/python scripts/prepare_data.py --root /path/to/extracted --roi-splits /path/to/verified_rois.csv --output manifests/sen12ms.csv
```

The optional `--max-per-train-roi` limits training samples reproducibly; coverage balance cannot be verified without independent coverage metadata. The filename parser supports the upstream `ROIs..._s1`, `s2`, and `s2_cloudy` naming convention. Inspect the JSON report, verify the ROI mapping and split source against the chosen dataset release, and audit registration and data-use conditions. The tool cannot establish geographic identity or official split correctness from filenames alone. The reader checks band counts, CRS, transform, dimensions and nodata. It expects S1 dB in VV/VH order, clipping to [-25,0] and [-35,0] respectively and mapping to [0,2]; optical values are clipped to [0,10000] and divided by 10000. The bands were acquired at different native resolutions even though downloaded patches share a grid.

Set `manifest`, `device`, and `output_dir` in `configs/attcr_baseline.yaml` or `configs/craft_cr.yaml`. `mode` can be `pilot` or `full`; pilot subset selection is the user's explicit manifest responsibility. Run training with `scripts/train.py --config ...`; resume with `--resume path/to/last.pt`. The training script selects the best epoch using validation only. Evaluate a frozen checkpoint separately using `scripts/evaluate.py --checkpoint path/to/best.pt --split test`. `scripts/run_ablations.py` runs the configured models on the same manifest and reports validation; do not use test results for model selection.

Optional manifest columns `training_mask` and `evaluation_mask` point to aligned single-band TIFFs and each requires the corresponding `training_mask_provenance` or `evaluation_mask_provenance`. Provide the same optional fields for every row in a batch. An independently derived evaluation mask is required for cloud/clear metrics. The target-difference teacher in `cloud_masks.py` is training-only, biased by scene change, and never fed to inference.

## Interpretation and open validation

The A0/A1 wrapper uses the original architecture; B and C variants use a separately implemented ATT-CR-inspired block and the proposed three-scale gates. B/C are not checkpoint-compatible with A1 and compute/parameter matching must be checked before claiming fairness. `C1`, `C2`, `C3`, `C4`, `C5`, `C6` and configurable C7 losses provide experimental controls; optional ensemble variance is not calibrated. Multi-scale attention is linear in sequence length but chunked autograd retains intermediates; full-resolution training memory, MACs/FLOPs and GPU latency are not yet measured.

Metrics include MAE, RMSE, per-image PSNR, SAM, channelwise local SSIM, NDVI errors and optional masked metrics. The `--attcr-metrics` evaluation option also reproduces the upstream ATT-CR PSNR and SSIM functions for fully valid inputs and is tested against their source. They are **not yet verified for parity with the official evaluation scripts**; SSIM counts only fully valid windows. No full real-data experiment, official test result, independent cloud-mask evaluation, or CUDA parity test has been performed. Actual source data, official ROI mapping and adequate compute remain prerequisites.

## Real-data engineering pilot

A tiny public-mirror pilot has now been fetched and run on a GPU. The dataset, split and results caveats, exact sample identifiers, and reproduction command are in [reports/real_data_pilot.md](reports/real_data_pilot.md). The `.venv` now contains CUDA-enabled PyTorch 2.8.0+cu128. The subset is all spring, does not include verified geospatial metadata, and is far too small for research conclusions.

## Larger seasonal pilot

`scripts/fetch_seasonal_pilot.py` downloads a revision-pinned subset of the public mirror and checks scene membership against the authors' loader in `external/UnCRtainTS`; clone that repository first if it is absent. It reserves four scenes from the authors' training partition for validation. The selected subset contains 64 training and 16 validation patches, evenly distributed by season; original author validation and test scenes are not used. `scripts/audit_seasonal_pilot.py` checks array shapes, finite values, hashes, and scene IDs. This does not restore original raster metadata or verify cloud coverage.

The seeded pilot uses 64×64 center crops and runs A1, B, C1, C2, C3 and a spectral-angle loss variant for ten epochs. `scripts/seasonal_pilot_job.sh` contains the cluster-specific GPU job; consult `outputs/seasonal_pilot/slurm-<job-id>.log`. On success, `reports/seasonal_pilot.md` contains the subset-only evaluation, GPU timing, and training-curve locations. These runs are exploratory, use a single seed, and do not support a full benchmark conclusion.

## Shared proposed-model components

The proposed C3 architecture and its shared attention, blocks, losses, preprocessing, and diagram now live in the sibling `../CRAFT-CR-Proposed` folder. This comparison project imports shared components from that folder, so keep the two folders adjacent. Model variants and experiment records unique to this project remain here.

## Full-experiment status and foreground workflow

See [the prompt completion audit](reports/prompt_completion_audit.md) and `configs/full_core.yaml` for the remaining real-data prerequisites, source discrepancies, and user-run steps. The common training workflow now supports optional CUDA AMP, microbatch accumulation, scheduling and resume checks. `scripts/validate_experiment.py` checks the manifest before training; `scripts/audit_geospatial_manifest.py` reads original raster metadata and flags possible split overlap. These checks cannot independently establish source accuracy or subpixel alignment. No full training or official test has been run.

## Phase 2A options and comparison policy

In comparison configs, `single_scale_projection: source_v2` opts into source-faithful single-scale projection handling; omission retains `legacy_v1`. `input_mask_policy: attention_v1` opts B/C models into input validity propagation, using `input_valid_mask` from optical and SAR only. The default `none` preserves historical behavior. Train, validation, and `scripts/evaluate.py` use the same saved policy. The official A0/A1 adapter is intentionally unchanged and rejects `attention_v1`; the ablation runner rejects a mixed plan containing A0/A1 and that policy before training begins. For A1/B/C fair comparisons, use `none` for all until an independently verified source-compatible A1 policy is available. Validity masks, target-validity masks, and cloud masks have different roles. See `reports/phase2a_correctness_report.md` for checkpoint, numerical and convolution limitations.
