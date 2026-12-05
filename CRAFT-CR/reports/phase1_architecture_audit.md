# Phase 1 — project and architecture audit

**Audit date:** 2026-11-14  
**Scope:** `CRAFT-CR/` and `CRAFT-CR-Proposed/`, the master specification, project handover and existing project audit/result reports, and the checked-out official ATT-CR implementation. This is an architecture and software audit, not an official test-set or performance claim. No Phase 2 work, dataset downloads or GPU training were started. No architecture definitions or saved checkpoints were changed.

## Executive result

- **The canonical proposed C3 graph is present:** three separate optical/SAR encoder stages, a fusion gate at each scale, and a two-stage attention/GDFN decoder. F3 enters the first decoder directly, with F2/F1 as skips. There is **no extra independent post-fusion Transformer stack**.
- **A1 is a source-based adapter, not yet a fully verified native-CUDA reproduction.** It instantiates the actual official architecture and strictly loads the provided checkpoint. Its causal CUDA operator and masks are replaced at runtime with a PyTorch scan. CPU reference tests support the scan's mathematics; native CUDA output/gradient parity remains untested.
- **TAN, MS-Tokens, FSGM and GDFN are present in the proposed model.** Source-transferred tests show very close two-scale attention output/input-gradient agreement, and exact GDFN forward agreement for the tested setup. There is a confirmed single-scale extra-projection difference, and other decoder/configuration differences are intentional design departures rather than proof of an error.
- **40 project tests passed:** 28 comparison-project tests and 12 proposed-project tests. Additional synthetic forward, gradient-flow and source-comparison checks passed. These checks do not establish real-data registration, cloud-detector accuracy, GPU parity, full-resolution training stability or research effectiveness.
- Confirmed engineering issues include **inactive but registered branches in some ablations**, invalid-pixel masks not being forwarded into the model's attention, missing explicit A1 spatial-size guard, and the single-scale extra projection. Details and priorities are below.

## 1. Audit scope and directory organization

A filesystem inventory traversed both project trees (49,418 entries at audit time, including virtual environments, third-party repositories, caches, datasets and generated results). This is a structure inventory; it is **not** a claim that every installed dependency or binary data file was read line by line. Relevant source, configs, project tests, notebook references, source-audit and handover files, and all ten project report Markdown files under the two `reports/` directories and the two existing output reports were examined.

Principal locations:

```text
/scratch/rithwik.agarwal.ug24/
  CRAFT_CR_PROJECT_HANDOVER.md
  CRAFT-CR/
    external/ATT-CR/                  # checked-out upstream source and checkpoint
    external/UnCRtainTS/             # author-linked evaluation/reference code
    external/DeepSARFlood/           # separate flood-mapping reference
    src/craft_cr/                    # comparison models, baseline adapter, data/metrics
    configs/                         # synthetic, pilot and full experiment configs
    scripts/                         # training, evaluation, auditing and comparison
    notebooks/CRAFT_CR_Experiments.ipynb
    tests/                           # project-owned comparison tests
    reports/                         # this audit, earlier audits and experiment reports
    data/, outputs/                  # existing pilot manifests, checkpoints and results
  CRAFT-CR-Proposed/
    src/craft_cr/                    # primary proposed C3 and shared blocks/attention
    configs/, checkpoints/           # proposed configuration and seed-42 pilot weights
    tests/                           # project-owned C3 tests
    scripts/, data/, outputs/        # C3 pilots, masks, diagnostics and results
    docs/, figures/, reports/, tools/
```

`CRAFT-CR/src/craft_cr/__init__.py` appends the sibling proposed-model package to its package search path. The comparison project therefore depends on keeping both folders adjacent. The comparison-specific model class and proposed-only class are separate files, but use shared attention/blocks. Third-party `UnCRtainTS/model/test_reconstruct.py` is a data/weights reconstruction application, not a project-owned pytest suite, and was not run; it is outside this CPU-only audit's authorized data/GPU scope.

Read: `CRAFT_CR_PROJECT_HANDOVER.md`, `CRAFT-CR/references_and_deviations.md`, `CRAFT-CR/reports/{prompt_completion_audit,real_data_pilot,seasonal_pilot}.md`, all five existing Markdown reports under `CRAFT-CR-Proposed/reports/`, and the two existing automatic-mask/preservation output reports. Several older reports include historical statements; this audit uses current files and current tests where they differ.

## 2. Official ATT-CR and A1 verification

- Official repository: <https://github.com/wuyang2691/ATT-CR>. Checked-out commit: `677bac805e20d6f067826b4df030dfbda477dc06`. Inspected `external/ATT-CR/basicsr/models/archs/ATT_CR_Model.py`, `causal_linear_attention.py`, feature maps, and `option/sen12ms.yml`.
- The checkout's source files were not changed. Its Git status already reported four modified tracked `__pycache__/*.pyc` files before this audit; they were not reset or cleaned. The audit set `PYTHONDONTWRITEBYTECODE=1` for tests/probes.
- Official SEN12MS configuration: 15 input channels, 13 output channels; C=48, block counts `[1,2,8,2,1]`, heads `[2,2,8,2,2]`, stage scales `[[3,5],[3,5],[1,3],[3,5],[3,5]]`. In the official source the residual adds `inp_img[:,2:]`, so SAR must be first for the 15-channel path (`ATT_CR_Model.py:373-400`).
- `src/craft_cr/official_attcr.py:57-67` constructs the source class with these defaults, concatenates `[SAR, optical×5]`, returns the source output divided by five, and strictly loads `checkpoint['params']` where present. This matches the intended local normalized-optical/upstream scale conversion **assuming the documented preprocessing conventions hold for the data**.
- A1 replaces `CausalLinearAttention.forward` with `_scan` and replaces masks at runtime (`official_attcr.py:19-30,44-53`). The upstream model invokes `ELU+1` itself; its checked-out feature-map factory is identity, so the scan receives already positive-mapped q/k, with no second activation.
- The existing strict-load/CPU-forward test passed on the official checkpoint (6,943,884 parameters). The existing scan unit test passed against dense inclusive causal attention in forward and gradients.
- **Additional end-to-end CPU check:** on the loaded full official checkpoint with a synthetic 1×13×8×8 optical input and 1×2×8×8 SAR, replace the scan within the source model by an independently written dense lower-triangle reference. Maximum output absolute difference was `2.384185791015625e-07`. This tests the replacement mathematics inside the official graph at that small size; it is **not** a comparison to the official compiled CUDA `causal_product` kernel or its CUDA gradients.
- The upstream source uses hard-coded CUDA masks and a compiled causal operator. Native CUDA parity, actual GPU/AMP numerical behavior and pretrained checkpoint split/training equivalence are **unverified**. A1 is therefore source-derived and checkpoint-compatible, but a claim of complete official reproduction is premature.
- The official config's batch size 4 / 190530-iteration schedule differs from the prompt's suggested epoch-based batch-16 recipe. `configs/full_experiment.yaml` is a proposed common comparison recipe, not exact upstream training. See `references_and_deviations.md`.

## 3. A1, B, C1, C2 and C3 comparison

The table describes the actual `make_model()` selection in `src/craft_cr/experiment.py:10-18` and `src/craft_cr/models.py:7-53`; it does not imply these models have equal parameter counts or were all trained under the same history in every experiment.

| Model | Encoders and fusion | Visibility M used in reconstruction? | Reliability R used? | Decoder / important caveat |
|---|---|---|---|---|
| A1 | Official ATT-CR, 15-channel early fusion | No explicit proposed M | No proposed R | Official source decoder with runtime scan replacement. |
| B | Separate optical/SAR streams; concatenate aligned features and 1×1 mix at all three scales | No. A cloud module is constructed but its result is not used by the output. | No | Proposed two-stage decoder; it is not the same topology/parameter count as A1. |
| C1 | Separate streams; learned mixture gate from projected optical/SAR, with zero-valued M and R inputs | No; M computed but does not affect gate or output with preservation off | No; a reliability network is registered but not called | Tests distinguish a gate without M/R, but unused parameters still count. |
| C2 | Separate streams; learned gate takes M with zero-valued R | Yes, latent optical-only M | No; reliability network is registered but not called | Cloud conditioning exists, but M is not supervised/verified by default. |
| C3 | Separate streams; per-scale `R=sigmoid(f_rel(O,S,M))`, `G=sigmoid(f_gate(O,S,M,R))`, `F=(1-G)O+GS` after 1×1 projections | Yes | Yes | Proposed two-stage decoder; optional output preservation is off by default. |

The G gate has C_l channels, and R is a single channel per scale. Both are sigmoid-bounded proxies, not validated confidence or cloud probabilities. The comparisons are model-family ablations, but B/C1/C2 include computation/registered dead branches described below; report **effective trainable branches** separately from raw parameter counts.

## 4. C3 graph, dimensions and source differences

Primary source: `../CRAFT-CR-Proposed/src/craft_cr/models.py:7-59`. The checks found:

1. **Optical stem/encoder:** a 13→C 3×3 convolution; stages at C, 2C, 4C use `TransformerBlock` = norm → multiscale triangular attention/FSGM → residual → norm → GDFN → residual. Default blocks `[1,2,8]` in the encoder.
2. **SAR stem/encoder:** a 2→C 3×3 convolution, residual depthwise/pointwise CNN stages, independent stride-2 downsamples. It is a proposed lightweight CNN rather than a directly reproduced DeepSARFlood encoder. It does not include an explicit normalization layer in the SAR residual block; this is a design choice to review, not proof of a forward error.
3. **M estimator:** only cloudy optical input enters a 3×3 conv/GELU/1×1 conv/sigmoid. There is no clear-target model argument. M is bilinearly resized for each gate. The visibility network is latent when no labels are provided; no accuracy or calibration is established.
4. **R/G and fusion:** each level has its own 1×1 optical/SAR projections, 3×3 + 1×1 reliability network and 3×3 + 1×1 gate network, with final gate bias initialized to -1. Fusion is the required elementwise `(1-G)*O + G*S` after the learned projections.
5. **Decoder / graph:** F3 is bilinearly resized to F2, concatenated and reduced, then processed by decoder stage 4; that result is resized to F1, concatenated and reduced, then processed by decoder stage 5. A 3×3 output produces a 13-band residual. M can optionally scale this residual for preservation. Both decoder stages have their own Transformer blocks. No standalone attention stack occurs between F3 and decoder stage 4.

For the actual default C=48 model on synthetic 1×13×32×32 optical / 1×2×32×32 SAR, the output was finite and had shape `(1,13,32,32)`; fused tensors were `(1,48,32,32)`, `(1,96,16,16)`, `(1,192,8,8)`; R was `(1,1,32,32)`, `(1,1,16,16)`, `(1,1,8,8)`; G matched each fused tensor's channel count and spatial size. Default block counts are `[1,2,8,2,1]`. Reduced C=8 A1/B/C1/C2/C3 all produced finite correct outputs for B=1, 32×32 and B=2, 64×64. The checks did **not** run a new 256×256 full-model forward or backward during this phase; older reports record separate 256×256 GPU smoke work, not a new Phase 1 result.

The proposed and comparison-project C3 classes were instantiated with identical reduced configuration, strict-copied state, and passed the same synthetic input. Their outputs were bitwise equal for that test (max absolute difference 0). This supports consistency for the tested configuration; it does not guarantee future independent edits will remain synchronized.

### Intentional/source differences, not automatic bugs

- Official ATT-CR uses pixel unshuffle/shuffle and does **not** reduce channels after the final skip concatenation; its last decoder operates on 2C. C3 uses stride-2 convolutions, bilinear interpolation and 1×1 reduction at both decoder stages, with final decoder at C. The canonical project prompt explicitly requires 1×1 reducers and allows choosing compatible upsampling; C3 is therefore ATT-CR-**style**, not a verbatim decoder.
- Official stage-3 scales are `[1,3]`, whereas proposed C3 currently applies `(3,5)` at every stage. This is a documented, configurable-at-model-level adaptation, not identical stage-level source configuration; per-stage scale choice is not currently exposed in C3.
- Official uses a single early-fusion stem; C3 has modality-specific stems, SAR blocks and multiscale gates by design. Its residual network and fusion heads are proposed components, not official weights.
- The estimated M is often informally called a cloud mask, but the implemented and pilot-trained signal is latent and uncalibrated. Preserve that distinction in diagrams and result interpretation.

## 5. TAN, MS-Tokens, FSGM and GDFN

Evidence: `../CRAFT-CR-Proposed/src/craft_cr/attention.py:11-54`, `blocks.py:13-52`, and upstream `ATT_CR_Model.py:80-97,119-280`.

| Component | Audit result | Scope and limits |
|---|---|---|
| TAN / triangular linear attention | Inclusive prefix and reversed inclusive suffix scans, positive `ELU+1` q/k, per-query denominator with epsilon. Existing tests check lower and upper output and gradients against a slow reference, including a mask case. | Chunking avoids a full N×N attention matrix, but saved autograd intermediates and O(Nd²) work can be large. GPU, AMP stability and native upstream CUDA parity are unverified. |
| MS-Tokens | Q is 1×1; each K/V branch uses 1×1 plus depthwise spatial convolution; results are concatenated and projected. Half of the heads scan each direction. | With transferred weights and scales `(3,5)`, synthetic upstream-source vs proposed output max difference `5.55e-17` and input-gradient max difference `2.60e-18` in double precision. This was against the CPU-adapted source scan on a 4×4 map, not native CUDA or all configurations. |
| FSGM | 1×1 → LeakyReLU(0.2) → 3×3 → LeakyReLU(0.2) → 1×1 and elementwise multiplication; no forced sigmoid. It is distinct from SAR/optical G. | Same structure as checked-out source. Its output is unbounded and can be negative; do not label it a calibrated probability. |
| GDFN | 1×1 expansion → depthwise 3×3 → split → `GELU(a)*b` → 1×1 output; norm and residual are in the enclosing Transformer block. | Transferred official weights with the tested C=8, expansion 2.66, `bias=False` configuration produced bitwise-equal synthetic forward outputs. This is not an all-device numerical certification. |

**Confirmed single-scale deviation:** upstream applies the scale projection only when there is more than one scale (`ATT_CR_Model.py:147-149,247-249`); proposed `MultiScaleAttention` always constructs and applies `self.proj` (`blocks.py:21,38`). For `(3,)`, source/proposed parity in the probe required manually setting the proposed projection to identity. The default single-scale proposed model learns an extra projection. The default full C3 uses two scales, so this specific issue does **not** change the tested default two-scale result; it matters for debug/single-scale configurations and the C5 ablation. Do not silently alter it and invalidate existing checkpoints.

## 6. Confirmed issues, priorities and required corrections

The entries below distinguish a demonstrated implementation issue or behavior from an unverified research question. Phase 1 does **not** apply these changes.

| Priority | Finding and evidence | Why it matters / Phase 2 action |
|---|---|---|
| P1 | Single-scale proposed attention always adds a learned projection whereas official source skips it (`blocks.py:21,38`). Demonstrated above. | Decide whether single-scale mode should preserve source behavior or remain a labeled departure. Add a focused regression test and a versioned/checkpoint-compatible migration; do not rewrite old checkpoints. |
| P1 | Invalid input pixels are zero-filled and a `valid_mask` is returned by the data loader (`src/craft_cr/data.py:45-54,97-99`); model forwards accept only optical and SAR, and `MultiScaleAttention` calls `triangular_attention` without its supported `valid` argument (`blocks.py:22-31`). | A masked loss excludes invalid targets but invalid inputs can still affect attention context. Determine and test an end-to-end padding/nodata policy, including interpolation/downsampling of validity and both modalities. This is a demonstrated missing propagation path; the size of the resulting error on real data is unknown. |
| P1 | B and C1 compute a cloud estimator whose output does not affect reconstruction when preservation is off; C1/C2 construct reliability subnetworks that are not called. CPU gradient check confirmed no corresponding gradients in those modes. | Raw parameter totals include unused trainable tensors, making capacity/efficiency labels misleading and wasting compute for M in B/C1. Document effective parameter counts and decide whether to refactor ablations into explicitly versioned variants. Keep existing state-dict compatibility if old checkpoints are to load. |
| P1 | A1 has no clear validation of input sizes divisible by four. A synthetic 9×9 input failed inside upstream pixel unshuffle with a runtime error. | Add an explicit documented input-size guard or source-consistent padding/cropping wrapper, and tests; do not change baseline output conventions silently. Valid 32×32 and 64×64 tested successfully. |
| P1 | Both proposed/comparison C3 classes are maintained separately; only shared lower-level modules are imported from the proposed folder. Current strict state transfer and one test output matched. | Add a permanent cross-folder equivalence regression test and clarify the canonical source of truth. No architecture change is required if synchronization is enforced. |
| P2 | C3 uses common `(3,5)` scales for all stages, bilinear upsampling and a final reduction, while official A1 uses stage-specific scales, pixel shuffle and a 2C final decoder. | Preserve the canonical two-reducer C3 graph if desired, but label it an adaptation and document these differences in experiment comparisons. If stage-specific scales are required, implement them as a versioned configuration and assess checkpoint incompatibility. |
| P2 | Current phase tests do not systematically cover every requested B=1/2 × 32/64/256 × full C=48 model/device combination, and there is no permanent direct source-equivalence regression for the proposed attention block. | Add targeted automated shape, transfer/parity, gate-branch gradient and input-size tests. Run full-resolution/GPU tests only in a user-controlled allocation in a later authorized phase. |
| P2 | The optional preservation operation was off in the existing C3 training, while later on/off experiments switched it post hoc. | If investigated later, compare appropriately trained preservation-on and -off conditions and use reliable region labels; do not infer trained-on performance from post-hoc results. |

### Critical unresolved verification, not confirmed code defects

- **Native A1 CUDA parity:** compare official compiled `causal_product` outputs and gradients with `_scan` on identical small arrays, plus full-model outputs/checkpoint on a supported GPU. CPU dense parity is encouraging but not a replacement.
- **Data and geographic integrity:** source TIFF alignment, SAR units, band order, nodata, original split equivalence and scene independence are not verified in the mirror. Phase 1 did not download original data. No cloud mask has been independently validated.
- **Training/benchmark validity:** full 256×256 throughput, AMP/memory stability, fair identical split/budget comparisons and untouched official test evaluation remain undone. The `M` and R values are not established cloud/reliability probabilities. Historical pilot results are exploratory.
- **Official fidelity versus canonical C3:** the source uses a different final decoder width and stage scales, but the master prompt deliberately specifies a separate two-encoder graph with two reducers. Do not “fix” the proposed graph into A1 without an explicit, versioned design decision.

## 7. Test execution and reproducibility

Project tests were run in their own directories using CPU, `PYTHONDONTWRITEBYTECODE=1`, and pytest cache disabled:

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/craft-audit-mpl PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider
# 28 passed; 24 deprecation/pending-deprecation warnings; 11.27 s

cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/craft-audit-mpl ../CRAFT-CR/.venv/bin/python -m pytest -q -p no:cacheprovider
# 12 passed; 15 deprecation warnings; 21.44 s
```

No project test was skipped in these runs. The tests include small **synthetic CPU optimizer steps** in temporary directories; these are not real-data or GPU training and do not overwrite existing checkpoints.

Reproducible extra probes and captured results (run from `CRAFT-CR/` with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python ...`):

- `reports/phase1_model_probe.py` and `reports/phase1_model_probe_results.txt`: A1/B/C1/C2/C3 reduced forward shapes, three gate shapes, cross-folder C3 equality, active/unused gradient branches, official-checkpoint scan/dense result, and odd-size A1 failure.
- `reports/phase1_attention_probe.py` and `reports/phase1_attention_probe_results.txt`: transferred-weight attention forward/input-gradient parity for two scales and single scale with the latter manually forced to identity, plus transferred-weight GDFN equality. The one warning when printing a requires-grad scalar does not alter results.
- A separate small default C=48 C3 CPU forward produced the exact three-level shapes listed in §4. Only this forward was performed; no default-model gradient/256×256 test is claimed in Phase 1.

## 8. Files added or changed in Phase 1

Added in the comparison project only:

1. `reports/phase1_architecture_audit.md` — this report.
2. `reports/phase1_model_probe.py` and `reports/phase1_model_probe_results.txt` — reproducible audit probe and recorded output.
3. `reports/phase1_attention_probe.py` and `reports/phase1_attention_probe_results.txt` — source-comparison probe and recorded output.

No architecture source definition, training configuration, existing checkpoint, raw dataset or prior report was deliberately modified. The two probes load models/weights in memory only; they do not save trained weights. Temporary filesystem inventory and Matplotlib cache were created under `/tmp`. Pre-existing tracked upstream bytecode modifications were observed but not reset.

## 9. Recommendation for Phase 2

First decide and document whether Phase 2 is **correctness repair and reproducibility** on the current mirror subset. Prioritize the single-scale attention discrepancy, valid-mask propagation policy, explicit A1 input-size handling and permanent source/cross-folder parity tests. Report active parameter counts for B/C1/C2. Preserve prior checkpoints by versioning any architecture change and retaining old loaders. After those repairs, design a same-data, same-budget comparison with honest initialization and separation of validation from fresh evaluation; original data and CUDA parity remain explicit prerequisites for official-benchmark claims.

**Phase 1 ends here. Phase 2 has not been started.**
