# Phase 3: GPU verification and fair-training readiness

Status: **NO GO for Phase 4.** CPU preparation is complete; real full-resolution GPU verification, GPU resume, native CUDA parity and measured training budget are pending. No GPU job was submitted, no main training was run, and the test images were not read or evaluated during this phase.

## Dataset and integrity

The existing freeze was checked against the actual manifest bytes and the prior-use inventory. Counts are 512 train, 128 validation and 128 candidate test; the prior integrity report records 16, 8 and 4 scene IDs respectively. SHA-256 values are train `8bb0c2af8e1dc6f810ae1a614d976ba9428e13019572cebfd47b685569155c7a`, validation `c4f1728acb4c28e172ea801a50a557d48ed626424bc3aaa4e175ce4be4032c27`, candidate test `e182014e76a0baa1e90309ccadc97b4e65a641ec7b15df9b67cd5c1f71c87fa5`. The previously completed 768-file audit is in `phase2b_dataset_report.md` and `phase2b_verified_data.json`; it is not repeated on test pixels here. Scene IDs, prior-use exclusions and recorded content checks do not prove geographic independence.

The first deterministic real training batch `fall_1_p100` loaded on CPU and was finite: optical `(1,13,256,256)`, SAR `(1,2,256,256)`, target `(1,13,256,256)`. No real sample was passed through a model. Candidate test manifests were read for hashes and metadata only.

## Environment

This session had no GPU allocation: PyTorch `2.8.0+cu128`, CUDA build 12.8, `torch.cuda.is_available()` false and device count zero. CUDA driver/runtime, actual GPU model, VRAM, BF16 and FP16 numerical behavior cannot be determined without an allocation. Read-only Slurm partition information showed `rtx` with `gpu:1g.24gb` and `gpu:2g.48gb` resources and `h200` with H200 resources; availability and queue time are not guaranteed. The compiled upstream causal-product CPU and CUDA `.so` files exist; actual CUDA import and execution remain unverified. The foreground wrapper records `nvidia-smi` and PyTorch device details in its own new output directory.

## Checks performed

- All five models completed two FP32 optimizer updates and finite forward/backward checks on the **same tiny synthetic CPU batch**, not on full-resolution real data. These checks validate the smoke script, not full architecture GPU feasibility. The temporary synthetic C3 checkpoint continuation exactly matched the uninterrupted second step (maximum weight and loss difference 0; tolerance 1e-6). This repeated-batch probe does not verify the complete trainer's augmentation, epoch boundary or resume behavior.
- Comparison project test suite: **51 passed, 0 failed, 0 skipped**, including the previously excluded synthetic optimizer tests; 27 dependency warnings.
- Proposed project test suite: **25 passed, 0 failed, 0 skipped**; 15 dependency warnings.
- Native CUDA parity script reports `not_run`, because there is no CUDA device. Previous CPU attention parity is documented in Phase 2A; it does not establish CUDA parity.

| Model | Tiny synthetic CPU FP32 | Real 256 GPU forward/backward | GPU active/total parameters | VRAM, runtime, AMP |
|---|---|---|---|---|
| A1 | passed | pending | pending | pending |
| B | passed | pending | pending | pending |
| C1 | passed | pending | pending | pending |
| C2 | passed | pending | pending | pending |
| C3 | passed | pending | pending | pending |

FP32/BF16/FP16 GPU stability, gradients, inference latency, throughput, peak allocated/reserved VRAM, and CUDA checkpoint resume are unmeasured. The user-run script tests two short updates per model and precision on one identical training sample, records unused and active parameter counts and synchronized timings, and performs a temporary C3 resume test. AMP differences against FP32 are descriptive, not a universal stability criterion. BF16 is skipped if the device reports it unsupported; FP16 is separately tested. Failures and OOMs are recorded, not treated as passes. A1 uses the shared loader plus its documented internal optical scaling and channel arrangement.

The checkpoint probe records model and optimizer, scheduler, scaler, progress, RNG state, manifest hashes, config, preprocessing and source hashes. It checks a continuation of one repeated batch and deletes its temporary checkpoint. It does not prove a full epoch-level trainer resume. The existing trainer checks configuration and source hashes when provenance exists; the absence of a provenance file is not currently rejected, so strict missing-provenance rejection and full trainer resume behavior require review before enabling Phase 4.

## Shared protocol and disabled configurations

Fifteen versioned files in `configs/phase3_pending/` prepare A1/B/C1/C2/C3 for seeds 42, 123 and 2024. All are `experiment_ready: false`, use the same frozen manifests, 256 crop, `input_mask_policy: none`, `preserve: false`, `single_scale_projection: legacy_v1`, fresh initialization, common augmentation and separate output directories. Training entry point rejects these files until they are finalized. Seed 42 is the initial comparison; 123 and 2024 are later repeats. No candidate test predictions are permitted during recipe selection.

Proposed common recipe to finalize after measurements: shared loader/normalization, masked L1 as primary loss, common AdamW and scheduler, same effective batch and augmentation, equal optimizer updates, validation intervals, validation L1 checkpoint selection and evaluation rules. Optical values are clipped to 0–10000 and divided by 10000; SAR clipping/normalization follows the common loader. A1 applies its source-specific internal rescaling. Total and gradient-active parameters must both be reported, without changing architectures to equalize them. LR, scheduler milestones, precision, accumulation, effective batch, workers, checkpoint interval and update budget are **undetermined** until actual measurements and learning-curve planning. Two smoke updates are not a training budget. With 512 samples, epochs and optimizer updates must be calculated from the eventual batch and accumulation; do not select a budget by one model's favorable results. The current trainer's scheduler/AMP support must be checked against the final protocol, and missing provenance on resume addressed before enabling.

## Foreground commands

No job is launched by preparing this report. The following requests a 24 GB GPU slice and runs short smoke checks in the user's terminal; `04:00:00` is a maximum allocation request, not a measured duration. Queue delay, runtime and memory needs are unknown. A full model or a precision can OOM; inspect output before retrying with a suitable larger allocation. These checks perform short training-sample optimizer updates but are not the main experiment.

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
srun --partition=rtx --account=general --qos=general \
  --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G \
  --time=04:00:00 ./scripts/phase3_foreground.sh
```

The printed `outputs/phase3_smoke/...` directory contains `gpu_environment.txt`, `smoke/smoke_results.json` and `native_cuda_parity.json`. Native parity may report unavailable; this is a limitation, not a pass. After execution, review failures, per-model timings and memory, numerical results and resume checks before choosing a common recipe. Individual progress is printed for every update.

The following are prepared **future foreground main-training commands**, shown for review only. They currently refuse to run because all configs are disabled; no Phase 4 training is authorized or started by this report. The resource request and time limit must be revised based on measurements:

```bash
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=04:00:00 .venv/bin/python -u scripts/train.py --config configs/phase3_pending/A1_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=04:00:00 .venv/bin/python -u scripts/train.py --config configs/phase3_pending/B_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=04:00:00 .venv/bin/python -u scripts/train.py --config configs/phase3_pending/C1_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=04:00:00 .venv/bin/python -u scripts/train.py --config configs/phase3_pending/C2_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=04:00:00 .venv/bin/python -u scripts/train.py --config configs/phase3_pending/C3_seed42.yaml
```

## Remaining limitations

The candidate test is a mirror-derived reservation, not the official benchmark. Original geographic coordinates, independent registration, physical band identities, SAR units, nodata metadata and equivalence to the official test split remain unverified. Passing tiny CPU tests, a single GPU training sample, or small native attention parity would not establish generalization or solve those limitations. Full trainer resume must be validated; actual GPU precision, performance and safe common training settings must be reviewed before enabling configs. The dataset freeze is a hash check, not physical immutability.

## Files added

`scripts/phase3_gpu_smoke.py`, `scripts/phase3_cuda_parity.py`, `scripts/phase3_foreground.sh`, 15 `configs/phase3_pending/*.yaml` files, and this report. No architecture definitions, frozen manifests, upstream sources or historical checkpoints were changed.

## GPU run addendum: Slurm 13648

The user ran the foreground checks after the initial report was prepared. The earlier no-GPU statements above describe the preparation session, not this later allocated run. Evidence is in `outputs/phase3_smoke/20261114T193730Z_13648/`. The allocated device was an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb slice (24,192 MiB in `nvidia-smi`); driver 610.43.02, driver-reported CUDA 13.3, PyTorch 2.8.0+cu128. BF16 support was reported by PyTorch.

All five full architectures produced finite 13-band outputs and gradients and completed two optimizer updates at 256×256, on the same single real training sample, in FP32 and BF16. All five FP16 cases failed the script's nonfinite output/loss or shape check before a successful update. The common underlying operation and exact failure have not yet been localized; FP16 is unsuitable for use based on this run. The first-step BF16 output mean absolute difference relative to FP32 was approximately 0.14–0.49%, and the one tracked gradient difference 0.35–1.20%; these are descriptive single-batch values, not proof of training convergence.

| Model | FP32 allocated / reserved GiB | BF16 allocated / reserved GiB | Registered trainable / active gradient parameters |
|---|---:|---:|---:|
| A1 | 10.62 / 11.94 | 5.95 / 7.32 | 6,943,884 / 6,943,884 |
| B | 8.29 / 8.48 | 5.33 / 5.98 | 6,599,954 / 6,594,241 |
| C1 | 8.43 / 8.71 | 5.41 / 6.05 | 8,400,917 / 7,520,593 |
| C2 | 8.45 / 8.71 | 5.42 / 6.05 | 8,400,917 / 7,526,306 |
| C3 | 8.54 / 8.80 | 5.48 / 6.11 | 8,400,917 / 8,400,917 |

These are peaks measured by PyTorch during each small smoke case; they do not guarantee headroom for a full training loop, validation or larger batches. FP32 and BF16 updates took approximately 5–15 seconds each in the printed run; they omit data loading and epoch-level validation and cannot establish complete training time. The FP32 C3 temporary checkpoint resume passed on one repeated real batch with weight and loss differences of zero, tolerance 1e-6. This does not validate full trainer resume across epochs or augmented data.

Native ATT-CR CUDA parity remains **unavailable**, not failed parity: importing the compiled CPU extension produced `undefined symbol: _ZN3c106detail14torchCheckFailEPKcS2_jRKSs`, indicating an extension/library binary compatibility issue that needs diagnosis. No upstream source was modified. The foreground script returned nonzero because all FP16 cases failed. FP32 is the conservative provisional precision; BF16 warrants a longer stability check before selection. The current trainer's AMP and resume/provenance semantics must be checked before adopting BF16 as a common recipe. Configs remain disabled; Phase 4 remains NO-GO until the remaining protocol and resume work is resolved and the GPU results reviewed.
