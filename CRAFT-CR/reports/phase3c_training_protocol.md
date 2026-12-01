# Phase 3C — common Phase 4 training protocol

**Decision: GO for the controlled seed-42, source-derived comparison**, subject to the limitations and measured-resource uncertainty below. The five seed-42 configs are enabled after the checks described here; the ten later-repeat configs remain disabled. No Phase 4 training was started. This is not a claim of official benchmark reproduction, native CUDA parity, convergence, or geographic independence.

## Common protocol, fixed before model comparison

| Setting | Value |
|---|---|
| Architectures | A1, B, C1, C2, C3, separately; all from fresh initialization, no pretrained weights |
| Train / validation | Same frozen 512 / 128 images; common manifest loader and normalization |
| Candidate test | 128 reserved images; no model predictions, training or budget selection |
| Spatial input | 256×256; optical 13 bands and SAR 2 bands |
| Precision and batch | FP32, AMP disabled, microbatch 1, accumulate 2, effective batch 2 |
| Epochs / updates | 20 complete epochs, 512 batches and 256 optimizer updates per epoch; **5,120 updates per model** |
| Optimizer | AdamW, learning rate 0.0001, weight decay 0.0001, default PyTorch betas and epsilon, gradient norm clipping 5 |
| Scheduler | MultiStepLR, milestones 10 and 16 completed epochs, gamma 0.5; LR 1e-4, 5e-5, then 2.5e-5 |
| Loss / selection | Common valid-pixel L1; validation mean L1 each epoch; select minimum-validation-L1 checkpoint |
| Data and reproducibility | Identical deterministic seeded train shuffle and synchronized flips/90-degree rotations, no validation augmentation; workers 0; 2 CPU threads; seed 42 |
| Architecture switches | `input_mask_policy: none`, `preserve: false`, `single_scale_projection: legacy_v1`; no auxiliary loss or early stopping |
| Checkpoint and validation | One validation pass per epoch; `last.pt` each epoch and `best.pt` on validation improvement; strict resume only at committed epoch boundary |

The 20-epoch budget is a pragmatic common starting budget, selected before comparing outcomes and not evidence that any model has converged. An extension would require a separately documented common rule applied to all models; do not tune duration using candidate test results. The initial 42 runs are the primary comparison. Seeds 123 and 2024 are prepared as later repeats and remain disabled. `fixed_budget: true` includes epochs in the strict resume config hash, preventing silent changes to the update budget. Model architectures are not altered to equalize parameter counts.

The same loader supplies the same normalized tensors to all models. A1 has its documented internal SAR-first input arrangement and optical ×5 / output ÷5 adaptation to its source architecture; this is not proof of official benchmark preprocessing equivalence. The candidate-test manifest and file metadata are checked as part of the freeze and split guards; candidate-test image contents are not read during training or validation.

## Measurement and resource estimate

From user-run GPU job 13652 on an RTX PRO 6000 Blackwell MIG 1g.24gb, all 10 model/precision combinations passed four different training patches; those patches are from one scene. FP32 peak allocated/reserved GiB: A1 10.65/11.96; B 8.37/8.56; C1 8.53/8.76; C2 8.51/8.78; C3 8.60/8.82. This provides headroom in a short microbatch-1 smoke, not a guarantee for an entire run. All FP16 cases failed the earlier check; FP16 is disabled. BF16 passed short checks but FP32 was chosen because the actual real-data trainer resume was tested in FP32 and no consistent BF16 speed advantage was established.

The observed four-sample FP32 mean seconds per microbatch were A1 6.03, B 6.17, C1 6.36, C2 6.34, C3 7.75. Multiplying by 10,240 training microbatches gives rough lower-fidelity estimates of 17.2, 17.5, 18.1, 18.0 and 22.0 GPU-hours respectively, approximately **93 GPU-hours total** for five models, before actual loader, validation, checkpoint, scheduling and queue overhead. The smoke did not use accumulation, covered one scene and included cold-start effects; these numbers are not full-run benchmarks or guarantees. The `general` QoS has a verified maximum wall time of 12 hours per job. Each model is expected to need multiple allocations; resume the last committed epoch with the provided command.

## Validation and resume evidence

- The saved 3B GPU `stability.json` records four finite updates for all five models in FP32 and BF16. Its C3 `trainer_resume.json` passed full-resolution FP32 actual-trainer epoch-boundary continuation using accumulation 2, comparison tolerance 1e-6, with frozen real train/validation data. It tested two epochs with four batches per epoch and a milestone at 1, not the full 20-epoch recipe.
- `scripts/validate_phase3c.py` verifies all 15 configs, settings, five model identities and three seeds, separate output paths (and `--require-empty` checks they do not yet exist), frozen manifest hashes, scene/identity split guards, 512 unique training sampler indices, identical per-seed order for all models, and 128 validation rows. It never reads test image pixels. It establishes the same budget: 20×ceil(512/2)=5,120 optimizer updates. `steps_per_epoch` and early stopping are absent.
- The actual trainer was changed to include the epoch count in config identity for `fixed_budget: true`. The new synthetic CPU tests verify interruption after a committed epoch, continuation against uninterrupted training, rejection of altered epoch count, missing/changed source provenance and missing checkpoint state. A 20-epoch tiny synthetic test exercises the selected scheduler milestones and resume. This covers the new budget-lock logic; a full 20-epoch real GPU run has not been executed. The earlier 3B GPU resume preceded this small budget-lock code change, so it is not represented as an exact GPU test of the final file.
- Full test-suite results are recorded below. Source/config/manifests/RNG/scheduler/optimizer checks are strict; an old checkpoint missing the required provenance will be rejected. Interruptions within an epoch restart from the last completed epoch. Resume expects `last.pt`, matching `history.csv` and `provenance.json` in the same output directory; do not delete or edit them. Outputs are distinct, and the trainer rejects accidental new-run overwrite when checkpoint/history exists.

## Exact foreground commands

Run only when you choose to start Phase 4, one model per foreground allocation. The commands require the existing `rtx` account/QoS and 1g.24gb resource configuration; scheduler availability and queue time can vary. Run `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/validate_phase3c.py --require-empty` first while no Phase 4 output directories exist; after runs start the validator intentionally rejects pre-existing output paths. These are commands for the user, not jobs submitted by Phase 3C.

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR

srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/A1_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/B_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/C1_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/C2_seed42.yaml
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/C3_seed42.yaml
```

If a model has an interrupted run with a committed checkpoint, use its corresponding command below instead of starting it again. A checkpoint is written only after the first validation and completed epoch, so there is no resume point if interruption precedes that.

```bash
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/A1_seed42.yaml --resume outputs/phase4_v1/A1_seed42/last.pt
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/B_seed42.yaml --resume outputs/phase4_v1/B_seed42/last.pt
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/C1_seed42.yaml --resume outputs/phase4_v1/C1_seed42/last.pt
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/C2_seed42.yaml --resume outputs/phase4_v1/C2_seed42/last.pt
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=12:00:00 .venv/bin/python -u scripts/train.py --config configs/phase4_v1/C3_seed42.yaml --resume outputs/phase4_v1/C3_seed42/last.pt
```

## Limitations and blockers

No blocker remains for this expressly qualified seed-42 controlled experiment based on the short checks; actual 20-epoch FP32 stability, memory and throughput remain unproven. All FP16 tests failed, root cause not isolated. Native ATT-CR CUDA extension has a C++ ABI incompatibility and parity remains unverified; A1 is a source-derived adapter using a CPU-reference-validated PyTorch scan, not an officially reproduced CUDA result. The mirror subset is not the official benchmark. Geographic independence, registration, actual physical band order, SAR units and nodata remain unverified. Do not use these results to claim official benchmark equivalence or generalization.

## Files and tests

Added `configs/phase4_v1/{A1,B,C1,C2,C3}_seed{42,123,2024}.yaml`, `scripts/validate_phase3c.py`, `tests/test_phase3c_protocol.py`, and this report. Modified `scripts/train.py` to lock the epoch budget into provenance for fixed-budget configs, and `tests/test_phase3b_resume.py` for resume and budget-lock tests. No model architecture, data manifest, historical checkpoint or upstream source was changed.

Test results: comparison project **55 passed, 0 failed, 0 skipped** (27 dependency warnings); proposed project **25 passed, 0 failed, 0 skipped** (15 dependency warnings).

The original 48-hour Slurm requests were rejected with `QOSMaxWallDurationPerJobLimit`. The general QoS was checked with `sacctmgr` and has `MaxWall=12:00:00`; the commands above have been corrected. Training was not started by the rejected request.
