# Phase 3B — final training pipeline readiness

**Decision: NO-GO pending the user's foreground GPU checks.** The preparatory work and CPU checks are complete. The multi-sample full-resolution GPU stability and actual trainer GPU epoch-resume checks have not yet run. No Phase 4 run was started, and no candidate test images were loaded or evaluated.

## Prior GPU evidence, reviewed

The actual JSON at `outputs/phase3_smoke/20261114T193730Z_13648/smoke/smoke_results.json` records two successful updates per model for FP32 and BF16, including finite prediction/loss and all present gradients, finite gradient norm and a changed tracked parameter. Every FP16 case stopped before its first successful update with the combined `Nonfinite loss or output / invalid output shape` check; that message alone does not identify which condition failed. No FP16 successful update or finite-gradient result exists. All BF16 cases ran; none was marked unsupported. The native CUDA extension did not import. Checkpoint probe passed in FP32 on the same repeated batch, and did not exercise the actual trainer or epoch transition.

| Model | FP32 peak allocated / reserved GiB | BF16 peak allocated / reserved GiB | FP32 average update s | BF16 average update s |
|---|---:|---:|---:|---:|
| A1 | 10.62 / 11.94 | 5.95 / 7.32 | 6.29 | 6.74 |
| B | 8.29 / 8.48 | 5.33 / 5.98 | 7.87 | 10.80 |
| C1 | 8.43 / 8.71 | 5.41 / 6.05 | 6.45 | 7.07 |
| C2 | 8.45 / 8.71 | 5.42 / 6.05 | 6.35 | 7.03 |
| C3 | 8.54 / 8.80 | 5.48 / 6.11 | 6.38 | 6.90 |

Measurements are two updates on one resident sample, include cold start, and exclude loader and full validation. BF16 was not faster in this tiny run. The registered/active gradient parameter counts and first-forward precision comparisons are in the saved JSON and Phase 3 report. Missing gradients in B/C1/C2 are recorded, not assumed to represent faulty connections; phase 2 architecture audit identifies mode-dependent inactive branches.

## FP16 diagnosis

The first nonfinite operation is **not yet identified**. The scan computes cumulative attention and normalizes by a denominator; softmax/sigmoid, normalization and reconstruction are also potential inspection points, but no root cause is inferred from the smoke error. `scripts/phase3b_fp16_diagnostic.py` instruments floating-point operations and stops at the first nonfinite tensor in synthetic A1 and C3 forward passes. Tiny 8×8 CPU synthetic FP16 traces completed without a nonfinite tensor; this neither reproduces the GPU failure nor rules out a resolution-specific problem. A full-resolution synthetic GPU trace remains pending; its operator-level synchronizations can make it slow. No model architecture or numerical behavior was changed to force FP16 to pass. FP16 is excluded from the provisional recipe.

## Full trainer and resume

`scripts/train.py` now supports explicit `amp_dtype: bfloat16` (the previous `amp: true` default was FP16), records optimizer update count and the per-epoch training sample-order hash, and stores config/source/manifest hashes and epoch-boundary sampler state in new checkpoints. Strict resume refuses missing provenance, mismatched config/source/manifest hashes, missing required checkpoint fields and unsupported sampler state. Historical checkpoints without the newly required fields are intentionally not silently resumed. Existing behavior when `amp` is false or FP16 is selected is otherwise retained.

A two-epoch actual-trainer **tiny synthetic CPU** uninterrupted vs interrupted/resumed run passed with four batches per epoch, gradient accumulation 2 and tolerance 1e-6. It compared model and optimizer state, scheduler, scaler, progress, RNGs, sample-order hashes, source/config/manifest identities and training history. It does not prove full-resolution GPU behavior or mid-epoch replay. New tests verify that missing or changed provenance and incomplete checkpoint state are rejected. Checkpoints are made at epoch boundaries; mid-epoch interruption restarts from the last complete epoch.

The provided foreground Phase 3B command runs four distinct real full-resolution training samples per model in FP32 and BF16, then compares the actual C3 trainer in temporary directories for two epochs, uninterrupted versus resumed after epoch one. It uses the frozen train/validation manifests and all validation batches; it does not use candidate test image content. It records finite losses and gradients, changed optimizer parameters, per-update times and peaks. The trainer part compares state, progress, hashes, RNGs and sample-order hashes. It can take materially longer than the first smoke because it evaluates the 128 validation samples repeatedly. It leaves only aggregate reports and automatically removes temporary checkpoints.

## Native ATT-CR operator

The installed PyTorch is 2.8.0+cu128 and reports `torch.compiled_with_cxx11_abi() == True`; the existing `causal_product_cpu` extension requests the old ABI `std::basic_string` symbol, while `libc10.so` exports the `std::__cxx11::basic_string` variant. This explains the observed undefined `torchCheckFail` symbol. `nvcc` was not found on the current session PATH; extension compilation and CUDA execution have not been verified. A possible next step is to copy the upstream sources into a separate build tree and build both CPU and CUDA extensions with a compiler/toolkit matching the installed PyTorch ABI and GPU architecture, without touching upstream or the working environment. Availability of a compatible toolkit and successful compilation are unverified, and no download or rebuild was performed.

Until a compatible operator is available, native CUDA forward/backward parity remains unverified; the CPU-reference-validated PyTorch scan remains in use. A controlled **source-derived** A1 baseline comparison can be scientifically useful if that deviation and the data limitations are disclosed; it must not be described as verified native-CUDA or official-benchmark reproduction. The extension problem alone need not indefinitely prevent such a comparison.

## Provisional common protocol — not enabled

Use 512 train and 128 validation samples; 256×256, same loader and augmentation, primary L1, `input_mask_policy: none`, `preserve: false`, `single_scale_projection: legacy_v1`, fresh initialization, and common seed 42 (123 and 2024 later). No selection on candidate test. Provisional conservative choice: FP32, microbatch 1, accumulation 4 for effective batch 4, workers 0, AdamW `lr=1e-4`, weight decay `1e-4`, 20 complete epochs = 2,560 optimizer updates/model, MultiStepLR at epochs 10 and 16 with gamma 0.5, validation and checkpoint once per epoch, select minimum validation L1. This is a **pre-comparison proposed budget**, not demonstrated sufficient for convergence; inspect all models' validation curves together under a separately predefined extension rule rather than tailoring duration to a favorable outcome. The longer GPU test uses accumulation 2 to exercise that path; accumulation 4 and this exact recipe still require validation before enablement. BF16 is an alternative only after its multi-sample checks pass and comparison is reviewed.

The previously measured 5–15 seconds per single-sample update, multiplied by 10,240 train samples over 20 epochs, gives a very rough **14–43 GPU-hours per model**, before validation, data loading, checkpointing, accumulation overhead, queue delays and allocation restarts. The range is exploratory and not a runtime guarantee; use actual multi-sample and full-loader timings to revise it. The measured peak for microbatch 1 fits the 24 GB slice in the short smoke; training headroom is not established. A full five-model seed-42 comparison could consequently require tens to hundreds of GPU-hours. Use sufficiently long allocations and verified epoch-boundary resumes rather than assuming it fits a four-hour job.

The fifteen `configs/phase3_pending/` configurations remain disabled. No versioned Phase 4 configs are marked ready or created because the critical GPU checks have not passed. Foreground Phase 4 commands will be finalized only after those checks and a locked recipe; draft command patterns remain in `phase3_gpu_readiness.md` and currently fail their readiness guard.

## User-run foreground GPU commands

Four different training batches per model and precision plus the full trainer resume probe:

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
srun --partition=rtx --account=general --qos=general \
  --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G \
  --time=02:00:00 ./scripts/phase3b_foreground.sh
```

The two-hour request is a ceiling, not a measurement. The wrapper prints its unique `outputs/phase3b/` directory; inspect `stability.json` and `trainer_resume.json`. Four samples cannot prove convergence or long-term stability. The full trainer compares 512 validation passes across the uninterrupted and interrupted/resumed sequences, so the duration may be substantially longer than the first smoke.

Optional full-resolution synthetic FP16 tracing, separately allocated; choose a new output directory if rerunning:

```bash
srun --partition=rtx --account=general --qos=general \
  --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=01:00:00 \
  .venv/bin/python -u scripts/phase3b_fp16_diagnostic.py \
  --size 256 --output outputs/phase3b_fp16_trace
```

Tracing checks forward operators and may be slow; it does not cover loss/backward if no forward failure is reproduced, and its first nonfinite tensor still requires interpretation. It uses synthetic data. Stop and report an OOM or timeout rather than claiming a root cause.

## Critical blockers and research limitations

Critical for safe Phase 4: actual GPU multi-sample stability and real-trainer resume results, review of precision/accumulation/scheduler and fixed recipe, creation/review of versioned configs, and safe resume behavior under the final hardware and data settings. Optional: resolving FP16 and building native extension, provided FP32 and the source-derived A1 caveats are accepted. Research limitations: mirror-derived held-out split is not the official benchmark; original geography, physical band order, SAR units, registration, nodata and independent scene geography remain unverified. Single-sample or four-sample checks cannot establish convergence or generalization.

## Tests and files

Comparison-project suite: 52 passed, 0 failed, 0 skipped (27 dependency warnings). Targeted actual-trainer synthetic CPU resume and tiny synthetic FP16 forward tracing passed. Proposed-project suite is unchanged from Phase 3: 25 passed. GPU Phase 3B checks pending.

Modified: `scripts/train.py` (AMP choice, strict resume provenance and progress/order evidence). Added: `scripts/phase3b_foreground.py`, `scripts/phase3b_foreground.sh`, `scripts/phase3b_fp16_diagnostic.py`, `tests/test_phase3b_resume.py`, this report. No architectures, frozen manifests, historical checkpoints, upstream files or working environment were overwritten.

## Results from user-run Slurm job 13652

The previously pending GPU command was run by the user. Its saved results are `outputs/phase3b/20261114T194951Z_13652/stability.json` and `trainer_resume.json`; earlier references above to those specific checks being pending describe the state before this run.

All five models passed four full-resolution optimizer updates in both FP32 and BF16, with finite losses and gradients and a changed tracked parameter in every update. The four sample IDs were distinct but all belong to `fall:1`, so these checks cover a single scene and season and do not demonstrate geographic coverage or long-term stability. Average update times include first-step overhead and exclude validation and data loading.

| Model | FP32 allocated / reserved GiB | BF16 allocated / reserved GiB | FP32 / BF16 average seconds per update |
|---|---:|---:|---:|
| A1 | 10.65 / 11.96 | 5.98 / 7.28 | 6.03 / 5.29 |
| B | 8.37 / 8.56 | 5.38 / 6.06 | 6.17 / 6.79 |
| C1 | 8.53 / 8.76 | 5.46 / 5.62 | 6.36 / 6.78 |
| C2 | 8.51 / 8.78 | 5.47 / 5.61 | 6.34 / 7.09 |
| C3 | 8.60 / 8.82 | 5.52 / 5.64 | 7.75 / 8.65 |

The actual C3 trainer passed the real-data FP32 epoch-boundary resume comparison: two epochs, four batches per epoch, gradient accumulation 2, four completed optimizer updates; model, optimizer, scheduler, scaler, RNG, order hashes and provenance compared within the documented 1e-6 tolerance. This does not validate a BF16 trainer resume, accumulation 4, mid-epoch resume or longer training. The FP16 diagnosis and native CUDA parity remain unresolved.

**Current decision: NO-GO for starting Phase 4** until the common training settings and separate versioned Phase 4 configs are finalized and reviewed, including the choice of accumulation and precision. FP32 and accumulation 2 have direct actual-trainer resume evidence; BF16 has short multi-sample optimizer evidence only. Any later controlled baseline must disclose the unverified native parity and dataset provenance limitations above.
