# Phase 2A — correctness repairs and reproducibility

**Date:** 2026-11-14  
**Scope:** fixes and CPU/synthetic tests requested after `phase1_architecture_audit.md`. No large data download, GPU training, Slurm job, upstream-source edit or historical checkpoint overwrite was performed. Phase 2B has not started. The canonical proposed C3 implementation remains `CRAFT-CR-Proposed/src/craft_cr/models.py`; the comparison implementation remains a separate compatible model family in `CRAFT-CR/src/craft_cr/models.py`.

## 1. Phase 1 findings and before/after summary

| Finding | Before | Phase 2A result | Compatibility / remaining concern |
|---|---|---|---|
| Single-scale projection | Every proposed attention module applied a learned projection, even for one scale; official source skips it for one scale. | New `single_scale_projection='source_v2'` uses an identity for exactly one scale. Default `legacy_v1` preserves existing behavior. Two-scale behavior and keys are unchanged. | `source_v2` one-scale weights omit `attn.proj.weight` and `attn.proj.bias` per affected block; old single-scale checkpoints do not strict-load into that version without an explicit conversion/design choice. |
| Invalid-pixel masks | Data loss mask existed, but model attention was not passed input validity. | Optional `input_valid_mask` and `attention_v1` policy propagate input-only validity to optical encoder and decoder attention at each feature scale. Legacy no-mask calls are unchanged. | Masking attention does not remove all convolution/interpolation contamination. A1 remains source-compatible and does not support this policy. |
| Unused B/C1/C2 branches | Registered parameters included unused visibility/reliability branches, obscuring active capacity. | Full-width, synthetic backward participation counted and recorded in `phase2a_parameter_activity.json`; branch gradients tested. | Legacy classes/keys retained; no incompatible clean variant introduced or claimed equivalent. |
| A1 spatial errors | Invalid dimensions failed deep inside pixel-unshuffle. | A1 adapter validates aligned input channels and dimensions divisible by four, with an actionable error. | Supported dimensions are not resized or changed. |
| Cross-folder C3 consistency | Two independently maintained C3 files matched one small forward in Phase 1. | Permanent strict state-transfer tests check legacy two-scale and source-v2 single-scale outputs, internal shapes and parameter/input gradients with and without a mask. | Independent files can still diverge; tests must remain in the CI/test workflow. |

## 2. Attention version, fidelity and state dictionaries

`CRAFT-CR-Proposed/src/craft_cr/blocks.py` now supports:

- `legacy_v1` (default): always applies the existing projection, including single-scale configurations. Existing constructor calls, parameter keys, and normal no-mask checkpoint behavior stay the same.
- `source_v2` (opt-in): `nn.Identity` for the single-scale aggregation projection, matching the checked-out source's behavior; for two or more scales the existing projection is retained. This is a proposed-block version, not a change to the official adapter.

The option is exposed in both C3 constructors, `CRAFT-CR/src/craft_cr/experiment.py` via `single_scale_projection` in a config, and the proposed-only trainer via `--single-scale-projection`. The standalone trainer stores non-default model configuration in checkpoints. It does not silently switch an old checkpoint to a new architecture.

For a tiny C=8, one-block-per-stage example:

| Scales | Version | Registered parameters | State-dict entries |
|---|---|---:|---:|
| (3,) | legacy_v1 | 101,591 | 181 |
| (3,) | source_v2 | 99,847 | 171 |
| (3,5) | legacy_v1 | 110,583 | 191 |
| (3,5) | source_v2 | 110,583 | 191 |

The one-scale difference is five pairs of projection weight/bias entries in that five-block example; larger block configurations differ by two entries per attention block. `source_v2` cannot be strictly loaded from a **single-scale** legacy state without handling those extra keys. Dropping a learned projection is not generally function-preserving, so do not label such a migration numerically equivalent. Default two-scale C3 state dictionaries contain the same keys under both option values, and strict loading was tested.

### Official-source comparison

`tests/test_phase2a_correctness.py` transfers query, K/V branches, selector/FSGM, output and, where applicable, scale-projection weights from the checked-out official `MS_Linear_Attention` to the proposed block. It compares a double-precision 1×8×4×4 synthetic input under the CPU-adapted official scan, using `rtol=1e-8`, `atol=1e-9` for outputs, input gradients and selected query/KV/selector/output parameter gradients. An additional measured probe gave:

| Scales | Max output absolute difference | Max input-gradient absolute difference |
|---|---:|---:|
| (3,) source_v2 | 0 | 0 |
| (3,5) source_v2 | 5.55e-17 | 7.81e-18 |

The query/selected parameter-gradient tests also passed at the stated tolerance. Existing TAN reference tests cover both inclusive directions and backward propagation. CPU-adapted source parity **does not establish compiled native CUDA kernel parity** or full-resolution/GPU numerical stability. Official ATT-CR source files were not modified.

## 3. Input validity policy and separation of mask types

### Distinct masks

- `input_valid_mask`: availability/validity of the **observed SAR and cloudy optical inputs only**, shape `[B,1,H,W]`, binary 1 valid / 0 invalid. For current datasets it is the intersection of per-band finite/nodata validity for those two inputs.
- `valid_mask`: valid pixels for supervised loss/evaluation, the intersection of input validity and clear-reference validity. This can depend on target validity and is **never** supplied as the inference input mask.
- Cloud/training/evaluation masks: separate optional labels or estimates for cloud-related losses/metrics; a valid cloudy observation is not nodata. They are not used as input-validity masks.

The dataset loader now returns the two distinct validity masks and jointly augments them with aligned imagery. Mirror arrays can provide only finite-value checks; this does **not** recover missing original nodata metadata.

### `attention_v1` mechanics

The policy is opt-in: pass `input_valid_mask` to either proposed or comparison B/C model, or set `input_mask_policy: attention_v1` in the comparison configuration. In the proposed-only trainer use `--input-mask-policy attention_v1`. The default is `none` for historical configurations.

1. Require a finite binary mask matching the batch and spatial dimensions; reject invalid shape or non-binary values.
2. Replace masked input optical and SAR values by zeros with `torch.where` before stems and the M estimator. This makes arbitrary numerical values, including NaN, at those invalid input positions irrelevant to that direct input path. It conservatively treats the intersection as shared validity, so one invalid modality masks both there.
3. At each stride-2 encoder step, downsample validity conservatively: a coarse token is valid only when **all in-image locations** in its 3×3, stride-2 convolution footprint are valid. Out-of-image padding is not treated as an invalid source pixel. This can substantially shrink valid areas.
4. Pass the appropriate mask to optical attention at all three encoder levels and to both decoder levels at their respective skip resolutions. In each attention block, invalid feature values are zeroed before Q/K/V convolutions; invalid keys contribute no cumulative K or KV, and invalid query attention-branch outputs are zero, even after output-projection bias. The nontriangular ablation uses the same key/query rule.
5. Fully invalid sequences produce finite zero **attention-branch** output. The enclosing Transformer residual, feed-forward network, fusion, decoder and final reconstruction are not required to be zero there. Final image values at invalid queries are not valid predictions and must be excluded with the appropriate output/loss mask.

Convolutions before/after attention, their biases, receptive fields, SAR paths, fusion and bilinear decoder interpolation can still spread the effects of zero-fill or neighboring invalid regions. The coarse masks are based on encoder-downsample footprints, not a proof that every intermediate receptive field is clean. Masking attention is a partial, explicit policy, not a guarantee of physically uncontaminated reconstructions.

`CRAFT-CR`'s train, validation, main evaluation and relevant diagnostic paths use the model's stored configuration via `forward_model`. The proposed-only trainer records `input_mask_policy` in its run metadata and new checkpoints; its C3 evaluator reads the policy and only accepts finite input arrays, using an all-valid input mask if `attention_v1` is recorded. Existing preservation comparison scripts explicitly reject mask-policy checkpoints they cannot evaluate consistently. Historical checkpoints missing a policy use `none`.

**Comparison safeguard:** the official A0/A1 adapter remains unmasked to avoid silently changing upstream semantics. It rejects `attention_v1`, and the ablation runner rejects any A0/A1 plan with that option before training starts. For a fair A1/B/C comparison with current code, use the common `none` policy for all, or implement and independently verify a shared A1-compatible policy in a later phase. Comparing one masked model to an unmasked baseline is not a controlled mask ablation.

## 4. A1, B, C1, C2 and C3 active parameters

Measured by `scripts/audit_parameter_activity.py`, full C=48/[1,2,8,2,1] configuration and official A1 defaults, seed 42, one 8×8 synthetic batch, scalar output-squared mean loss, legacy projection, preservation off and no input mask. “Participating” counts trainable scalar parameters in tensors whose gradient is **not None**; this establishes graph connectivity for this representative pass, not model usefulness, gradient magnitude, or behavior under other losses. Detailed inactive parameter names are in `reports/phase2a_parameter_activity.json`.

| Model | Registered total | Registered trainable | Gradient present | No gradient | Inactive branches for this pass |
|---|---:|---:|---:|---:|---|
| A1 | 6,943,884 | 6,943,884 | 6,943,884 | 0 | None detected in this pass. |
| B | 6,599,954 | 6,599,954 | 6,594,241 | 5,713 | Cloud estimator is computed but not used by reconstruction. |
| C1 | 8,400,917 | 8,400,917 | 7,520,593 | 880,324 | Cloud estimator and the three reliability subnetworks; M and R gate inputs are zeros. |
| C2 | 8,400,917 | 8,400,917 | 7,526,306 | 874,611 | Three reliability subnetworks; gate uses M and zero R. |
| C3 | 8,400,917 | 8,400,917 | 8,400,917 | 0 | None detected for this reconstruction loss; optional preservation remains off. |

B uses separate modality encoders and 1×1 concatenation fusion. C1 adds learned feature gating without cloud/reliability; C2 uses M but no learned R; C3 uses M and learned R at all three gates. A1 uses the source early-fusion architecture. Tests check that the optical/SAR stems and intended mix/gate/cloud/reliability modules receive gradients and that inactive branches do not. The inactive branches were **not removed**: preserving historical state-dict keys and interpretation is more important here than presenting a newly pruned model as the old one. A versioned clean ablation may be designed later with output/gradient and initialization comparisons.

## 5. A1 input constraints and C3 consistency

`OfficialATTCR.forward` now requires NCHW optical 13-band and SAR 2-band tensors with matching batch/spatial dimensions; each height/width must be at least 4 and divisible by 4. It raises `ValueError` before upstream pixel-unshuffle and tells the caller to pad or crop explicitly. Synthetic 32×32 and 64×64 forward tests pass; a 9×9 input produces the intended message. No automatic padding, resizing or change to valid-input source outputs was introduced.

The permanent cross-project test instantiates matching proposed-only and comparison C3 configurations, strictly transfers weights, and compares outputs, M/F/R/G tensor values and shapes, input gradients and every present parameter gradient. It runs both the legacy two-scale and source-v2 single-scale configurations, with no mask and with an input mask. These are synthetic CPU tests and do not change the intentional C3 decoder into the official A1 decoder.

## 6. Checkpoint preservation and behavior impact

- Historical calls `model(optical, sar)` use no validity mask; the default attention projection remains `legacy_v1`. The default full two-scale C3 parameter keys and tensor shapes are unchanged. `source_v2` is a distinct behavior only for single-scale blocks, and optional `attention_v1` changes forward/gradients when enabled without adding model parameters.
- Tests strictly loaded the existing proposed seed-42 pilot checkpoint and the user's completed larger-pilot C3 checkpoint. The official A1 checkpoint strict-load test also passed. Cross-folder strict transfer and matching outputs/gradients passed on synthetic examples. This establishes key/layout compatibility, not proof of real-data numerical identity under every device/library version.
- SHA-256 values checked before and after the work:
  - C3 pilot: `cf220e8c747f644e9079ab7d4c3899ffb20c411d730e971e31af00b3a091115e`.
  - Larger C3 best: `ef8e736f255ba04e0aadac57c43b1be40854ff43ca13a949a372c5c98fdfcbb5`.
  - Official A1 checkpoint: `c7aa8f9402980e709410c5ffa36f8bd887564c799befe0846c16769708cfb8d6`.
- Existing comparison runs whose `provenance.json` records old source hashes can deliberately **refuse exact resume** after source changes under the existing safety guard. Their model weights remain loadable for evaluation/initialization; an exact historical optimizer resume would require restoring the original source environment, not bypassing the guard and claiming identical provenance.

### Change-impact table

| Change | Forward / gradients | Parameter count and checkpoint keys | Configuration / historical results |
|---|---|---|---|
| `legacy_v1` default | No intended change for prior no-mask calls | Same keys/count | Existing configs default here; no historical result recomputed. |
| `source_v2`, single scale | Removes learned projection; forward and gradients can change | Removes projection weight/bias per block | Explicit opt-in; new checkpoints must record version. |
| `source_v2`, two scales | Same projection computation | Same keys/count | Option has no two-scale architectural effect. |
| `attention_v1` | Opt-in zero-fill and masked attention change forward/gradients | No new learned parameters or state keys | Record input policy; train/validation/evaluation must match. |
| A1 input guard | Clear error for unsupported shapes; supported forward unchanged | No keys/count change | No implicit padding. |
| Branch accounting | No branch removal or computational graph change | Old registered parameter counts and keys retained | Counts in §4 are tied to the stated pass. |

## 7. Files modified or added in Phase 2A

### `CRAFT-CR-Proposed/`

- `src/craft_cr/attention.py`, `blocks.py`, `models.py` — optional mask handling and versioned projection.
- `src/craft_cr/validity.py` — **new** validation/downsample/stage helpers.
- `scripts/train.py`, `scripts/evaluate_c3.py`, `scripts/demo.py` — optional policy/configuration and checkpoint handling.
- `scripts/compare_preservation.py`, `scripts/auto_mask_analysis.py` — guard against silently using unsupported masked checkpoints.
- `tests/test_phase2a_blocks.py`, `tests/test_phase2a_models.py` — **new** coverage; `tests/test_train.py` — opt-in synthetic trainer/checkpoint round trip.
- `README.md` — policy and version documentation.

### `CRAFT-CR/`

- `src/craft_cr/models.py`, `experiment.py`, `data.py`, `train.py`, `evaluate.py`, `official_attcr.py` — matching model/loader/forward policy and A1 size validation.
- `scripts/train.py`, `evaluate.py`, `run_ablations.py`, `evaluate_seasonal_official.py`, `diagnose_seasonal_pilot.py`, `benchmark_compute.py`, `benchmark_training.py` — consistent option handling and source provenance.
- `scripts/audit_parameter_activity.py`, `reports/phase2a_parameter_activity.json` — **new** reproducible parameter accounting.
- `tests/test_phase2a_correctness.py` — **new** source parity, branch gradients, cross-folder equivalence, A1 validation and mask-separation tests.
- `README.md` and this report — documentation.

No third-party source or historical output/checkpoint files were modified. The four previously modified tracked upstream `.pyc` files noted in Phase 1 remain pre-existing; `PYTHONDONTWRITEBYTECODE=1` was used for this work's tests.

## 8. Test results

Executed with CPU and synthetic/temporary fixtures, no Slurm allocation:

```text
CRAFT-CR:          38 passed, 27 deprecation/pending-deprecation warnings
CRAFT-CR-Proposed: 25 passed, 15 deprecation warnings
```

Commands:

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/craft-audit-mpl PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/craft-audit-mpl ../CRAFT-CR/.venv/bin/python -m pytest -q -p no:cacheprovider
```

The new tests cover single/two-scale branches, official CPU-adapted output and input/parameter-gradient parity, existing TAN dense forward/backward references, MS-token/FSGM/GDFN gradients, encoder/decoder masks, fully invalid and NaN-filled input cases, cloud guidance and R/G/F shapes, branch activity for B/C1/C2/C3, A1 sizes and policy guard, data input-versus-target validity, legacy/new checkpoint keys, source-v2 policy round-trip and cross-folder output/gradient equality. Existing tests cover saved checkpoint loading and earlier data/metrics behavior. Synthetic training tests write only to temporary test directories.

## 9. Remaining limitations and Phase 2B recommendation

1. Native official CUDA `causal_product` versus PyTorch scan output and gradient parity, 256×256 memory/runtime, CUDA AMP behavior and performance remain unverified; CPU source parity is not a substitute.
2. There is no independently verified input nodata, original GeoTIFF registration/geography, SAR units/band order or independent cloud ground truth for the mirror. The new policy cannot manufacture that information.
3. Source-v2 single-scale models are a **new state layout and function**. Preserve legacy checkpoints and version any future migration. Model/output equivalence tests here use limited synthetic CPU inputs, not accuracy evidence.
4. B/C1/C2 still have deliberately retained unused modules. Published counts must distinguish registered and active parameters; no clean-ablation equivalence is claimed.
5. The current A1 adapter has no verified source-compatible input-mask propagation, so `attention_v1` cannot yet be used in a controlled A1/B/C comparison. A no-mask common policy remains available.
6. Existing exploratory pilot selection/holdout and original benchmark split limitations remain. No prior metric establishes official benchmark performance.

**Recommended Phase 2B:** prepare a reproducible, scene-separated *mirror subset* comparison plan with identical common input policy, documented initialization, data/metric limitations, and locked validation/evaluation roles. Separately design and verify any baseline-compatible mask policy and defer native CUDA parity to the requested later GPU phase. Do not run GPU jobs or start Phase 2B automatically.
