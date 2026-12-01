# CRAFT-CR: project history, architecture, mathematics and current status

**Snapshot:** 15 November 2026, during the first Phase 4 training job.  
**Scope:** Work recorded in the project up to this snapshot, with emphasis on Phase 1 through Phase 3C and the beginning of Phase 4. This report synthesizes project-owned reports, code, frozen dataset records and GPU results. References to prior phases are historical; later corrections supersede older planning statements. It does not claim that every experiment in the original master prompt has been completed.

## 1. Executive summary

CRAFT-CR is a proposed cloud-removal model that uses a cloudy 13-band Sentinel-2 image together with a two-channel Sentinel-1 SAR observation to predict a reconstructed 13-band optical image. The proposed model is called **C3** in the experiments. It has separate optical and SAR encoders, three scale-specific fusion modules, and a two-stage decoder. A learned one-channel score and reliability-conditioned gates influence the fusion. The score is learned from the reconstruction objective; it is **not a validated cloud detector, a calibrated cloud probability, or an MLE fit to a declared cloud distribution**.

The project also includes a source-derived ATT-CR comparison model, A1, and ablations B, C1 and C2. The code and earlier studies have been audited and corrected, a 768-sample local mirror subset has been assembled and frozen, full-resolution GPU smoke checks have been run, and a shared experiment recipe has been prepared. On the 64×64 exploratory validation crops, A1 had lower MAE than C3; those earlier numbers do not settle the result of the new full-resolution comparison. **No final Phase 4 comparison or independent candidate-test result exists at this snapshot.**

A user-started A1 training job, Slurm **13660**, was running at the last check on node `cn03`; the job had been running for about five minutes and no completed epoch was recorded. The live terminal is authoritative for current progress. A1 is the baseline architecture, not C3; it is being trained from scratch under the common recipe.

## 2. Research problem and proposed contribution

Optical satellite observations are useful for spectral and land-cover analysis, but clouds can obscure the ground. SAR can observe through cloud, but measures radar backscatter rather than optical reflectance; it has different physics, noise and sensitivity to geometry. The project's question is whether combining the two streams through **learned, multiscale, cloud/reliability-conditioned feature gates** improves 13-band optical reconstruction under a controlled comparison.

The key hypothesis is not established by implementation: it must be tested against A1 and against progressively simpler fusion models. Alignment errors, different acquisition times, speckle, terrain effects, unverified sensor units, and errors in the clear-reference image can all affect the answer. A learned gate may exploit useful signals without providing a physically correct explanation for its values.

## 3. Definitions and inputs

For batch size \(B\), image height \(H\), width \(W\), and base width \(C\):

- \(O\in\mathbb R^{B\times13\times H\times W}\): cloudy optical input.
- \(S\in\mathbb R^{B\times2\times H\times W}\): SAR input, intended as VV/VH under the source-loader convention.
- \(T\in\mathbb R^{B\times13\times H\times W}\): paired reference optical target, used for supervised training and evaluation, never as a model input.
- \(\hat T\): reconstructed optical image with 13 bands.
- \(M\): learned one-channel input-conditioned score, sometimes called cloud/visibility score. Its polarity and cloud calibration have not been independently established.
- \(O_l,S_l,F_l,R_l,G_l\): optical features, SAR features, fused features, reliability score and gate at scale \(l\).

For the current full-resolution configuration, \(H=W=256\), \(C=48\), and the optical/SAR encoder feature shapes are:

| Level | Optical and SAR feature shapes | Fusion output |
|---|---|---|
| 1 | \([B,48,256,256]\) | \(F_1\), same shape |
| 2 | \([B,96,128,128]\) | \(F_2\), same shape |
| 3 | \([B,192,64,64]\) | \(F_3\), same shape |

These are intended tensor shapes, checked for the implementations and real GPU smoke inputs. The full outputs from the Phase 4 experiment have not yet been evaluated.

## 4. Architecture overview

```mermaid
flowchart LR
  O[Cloudy optical: 13 bands] --> OS[Optical 3x3 stem]
  O --> ME[Learned score M]
  S[SAR: 2 bands] --> SS[SAR 3x3 stem]
  OS --> O1[Optical stage 1] --> O2[Optical stage 2] --> O3[Optical stage 3]
  SS --> S1[SAR stage 1] --> S2[SAR stage 2] --> S3[SAR stage 3]
  O1 --> F1[Fusion 1]; S1 --> F1; ME --> F1
  O2 --> F2[Fusion 2]; S2 --> F2; ME --> F2
  O3 --> F3[Fusion 3]; S3 --> F3; ME --> F3
  F3 --> D2[Upsample, concatenate F2, reduce, attention + GDFN]
  F2 --> D2
  D2 --> D1[Upsample, concatenate F1, reduce, attention + GDFN]
  F1 --> D1
  D1 --> OUT[3x3 output: 13 bands]
  OUT --> ADD[Add cloudy optical input]
  O --> ADD
  ADD --> P[Reconstruction]
```

There are exactly three multiscale fusion stages in C3. \(F_3\) goes directly to the decoder; there is no extra independent post-fusion Transformer stack before the decoder. The optical encoder and the two decoder stages do contain their own attention and GDFN blocks. SAR encoder blocks use residual depthwise/pointwise convolutions. The two-stage decoder is ATT-CR-style; the proposed decoder is not claimed to be identical to the original A1 source.

## 5. Component-by-component equations

### 5.1 Preprocessing and optical stem

The implementation clips optical values and normalizes both cloudy input and reference target by the same rule:

\[
O' = \frac{\operatorname{clip}(O,0,10000)}{10000},\qquad
T' = \frac{\operatorname{clip}(T,0,10000)}{10000}.
\]

A learned 3×3 convolution maps 13 input bands to \(C\) feature channels:

\[
O_0 = \operatorname{Conv}_{3\times3}^{13\rightarrow C}(O').
\]

The stem learns local combinations of neighboring pixels and spectral bands. It does not itself label clouds, perform a physically defined correction, or output a reconstructed image.

### 5.2 SAR normalization and stem

Under the source-loader convention, let lower bounds \(a_1=-25\), \(a_2=-35\). For SAR channel \(j\), the code uses

\[
S'_j = 2\,\frac{\operatorname{clip}(S_j,a_j,0)-a_j}{-a_j}, \quad j\in\{1,2\}.
\]

The numeric output lies in \([0,2]\). This rule assumes the intended backscatter scale; the mirror's physical units and channel identities have not been independently verified. A learned 3×3 convolution maps \(2\rightarrow C\):

\[
S_0=\operatorname{Conv}_{3\times3}^{2\rightarrow C}(S').
\]

A SAR residual block has the structure depthwise 3×3 → GELU → 1×1 → GELU → depthwise 3×3, followed by addition of its input. In shorthand, \(S_l=X+f_{\rm SAR}(X)\). The two stride-2 downsampling convolutions increase channels and halve height and width. SAR is not converted into optical reflectance by a fixed physical formula; the network learns useful features from paired examples.

### 5.3 Optical Transformer stages

The optical stages consist of attention and gated depthwise feed-forward blocks with residual connections. For feature map \(X\), schematically:

\[
U=X+\operatorname{MSAttn}(\operatorname{LN}(X)),\qquad
Y=U+\operatorname{GDFN}(\operatorname{LN}(U)).
\]

Layer normalization operates across channels at each spatial position. The full proposed configuration uses block counts \([1,2,8,2,1]\) and head counts \([2,2,8,2,2]\) across three optical encoder levels and two decoder levels. The proposed implementation uses scales \((3,5)\). These names and correspondences follow the code; full architectural identity with every original ATT-CR stage is not asserted.

### 5.4 TAN: triangular attention

Each feature image is flattened into a token sequence. For query \(q_i\), key \(k_j\) and value \(v_j\), let \(\phi(x)=\operatorname{ELU}(x)+1\). For a lower inclusive triangular direction, the implemented linear-attention form can be written as

\[
a_i=\frac{\phi(q_i)^\top\left(\sum_{j\le i}\phi(k_j)v_j^\top\right)}
{\phi(q_i)^\top\left(\sum_{j\le i}\phi(k_j)\right)+\epsilon}.
\]

The opposite set of heads uses the reverse inclusive direction \(j\ge i\). Prefix sums, processed in chunks, avoid constructing the full \(N\times N\) attention matrix. Half-precision inputs are accumulated in float32 inside this scan. Triangular order is a computational ordering of flattened image tokens; it should not be confused with a temporal cause-and-effect relation. Optional validity-mask support exists but is disabled in the common comparison because A1 does not have an equally verified version.

### 5.5 MS-Tokens and FSGM

A pointwise convolution forms queries. Separate key/value branches use pointwise projection followed by depthwise convolutions at spatial scales 3 and 5. Each branch computes triangular attention; the branch outputs are concatenated and projected. This provides features with more than one spatial receptive field. The selector/FSGM is a learned convolutional network that multiplies the projected attention output before the final pointwise output convolution. Its output is **not explicitly sigmoid-bounded** in the current code; it must not be described as a calibrated probability.

The version option `single_scale_projection: legacy_v1` preserves the project's historical projection behavior for single-scale blocks; `source_v2` removes that projection for the single-scale source-matching case. The current primary configuration uses two scales and explicitly records `legacy_v1`. Phase 2A compared tiny source-adapted attention examples and gradients on CPU. Native official CUDA parity remains unverified.

### 5.6 GDFN

The gated depthwise feed-forward network first expands channels with a 1×1 convolution, then applies a 3×3 depthwise convolution and divides the result into \(A,B\). Its output is

\[
\operatorname{GDFN}(X)=W_{\rm out}\bigl(\operatorname{GELU}(A)\odot B\bigr),
\quad (A,B)=\operatorname{split}\left(\operatorname{DWConv}_{3\times3}(W_{\rm in}X)\right).
\]

Here \(\odot\) is elementwise multiplication. The expansion factor is approximately 2.66. GDFN provides local and nonlinear channel mixing after attention.

### 5.7 Learned cloud/visibility estimator

The C3 code computes

\[
M=\sigma\left(\operatorname{Conv}_{1\times1}^{C\rightarrow1}
\left[\operatorname{GELU}\left(\operatorname{Conv}_{3\times3}^{13\rightarrow C}(O')\right)\right]\right).
\]

It only sees cloudy optical input, not \(T'\). It is a small **learned convolutional neural network**, not a predefined statistical threshold detector. Sigmoid puts its numbers between zero and one, but that does not make them calibrated probabilities. In the primary comparison there are no verified pixel-cloud labels in its loss; gradients reach it indirectly through the reconstruction and fusion gates.

Maximum likelihood estimation (MLE) is a general method for selecting parameters that maximize the probability of observed data under a specified statistical model. With a stated independent Laplace error model and fixed scale, minimizing L1 can correspond to maximizing the likelihood of target pixels. The project does not fit a separate cloud distribution by MLE, and this interpretation does not validate \(M\) as cloud probability. Earlier `s2cloudless` maps are separate model-generated proxy predictions, not the estimator inside C3 and not verified ground truth for these crops.

### 5.8 Three reliability-conditioned fusion gates

At level \(l\), the optical and SAR features are separately transformed by learned 1×1 convolutions:

\[
\widetilde O_l=P_l^O(O_l),\quad \widetilde S_l=P_l^S(S_l),\quad
M_l=\operatorname{resize}(M;H_l,W_l).
\]

The C3 reliability network produces a one-channel score, and the gate network produces channelwise spatial weights:

\[
R_l=\sigma\bigl(\rho_l([\widetilde O_l,\widetilde S_l,M_l])\bigr),\quad
G_l=\sigma\bigl(\gamma_l([\widetilde O_l,\widetilde S_l,M_l,R_l])\bigr),
\]
\[
F_l=(1-G_l)\odot\widetilde O_l+G_l\odot\widetilde S_l.
\]

Here brackets denote concatenation. Both \(\rho_l\) and \(\gamma_l\) use convolution → GELU → convolution. \(R_l\) has one channel; \(G_l\) has \(C_l\) channels and is between 0 and 1. Each scale has independent parameters. An initial gate bias of −1 biases sigmoid gates toward the optical branch initially, but does not prove the branch is more reliable. Both score types are learned latent features, not independently calibrated reliability measurements. The equation describes a convex interpolation **between projected feature tensors**, not a pixelwise mixture of original satellite images.

### 5.9 Decoder, residual reconstruction and optional preservation

With bilinear upsampling and channel concatenation:

\[
D_2=\operatorname{Dec}_2\left(P_2\left([\operatorname{up}(F_3),F_2]\right)\right),
\]
\[
D_1=\operatorname{Dec}_1\left(P_1\left([\operatorname{up}(D_2),F_1]\right)\right),
\quad \Delta=\operatorname{Conv}_{3\times3}^{C\rightarrow13}(D_1),
\quad \hat T_{\rm raw}=O'+\Delta.
\]

At \(C=48\), the first concatenation is \(192+96=288\) channels reduced to 96; the second is \(96+48=144\) reduced to 48. Decoder stages use their own attention/GDFN blocks. The final residual addition starts the prediction from the observed cloudy optical image and lets the network learn a correction. The code does not enforce a final \([0,1]\) clamp.

An optional preservation switch computes

\[
\hat T_{\rm preserve}=O'+M\odot(\hat T_{\rm raw}-O').
\]

If \(M\) were small in clear regions and large in cloudy regions, this could reduce changes in clear areas. That interpretation requires validation; the score is uncalibrated. The common Phase 4 comparison has `preserve: false`, while the learned estimator and gates remain active in C3. Preservation was also off in the historical training run discussed below; an inference-time comparison did not train a new preservation-enabled model.

## 6. Compared model variants and parameter accounting

| Model | Fusion definition | Cloud M used by reconstruction? | Learned R used? | Registered / gradient-active scalar parameters in reported pass |
|---|---|---|---|---:|
| A1 | Official-source ATT-CR early fusion, adapted for input convention | No proposed M | No | 6,943,884 / 6,943,884 |
| B | Two encoders; concatenation then 1×1 projection | No | No | 6,599,954 / 6,594,241 |
| C1 | Learned projected-feature gate; M and R gate inputs set to zero | No | No | 8,400,917 / 7,520,593 |
| C2 | Learned gate conditioned on M; R input zero | Yes | No | 8,400,917 / 7,526,306 |
| C3 | Learned gate conditioned on M and learned R at all three levels | Yes | Yes | 8,400,917 / 8,400,917 |

Counts are for the stated full model and a representative reconstruction-loss pass. Some branches remain registered but inactive in B/C1/C2 to retain historical checkpoint layouts; reporting total alone would conceal that fact. Gradient presence is not proof that every component is useful. The models are not parameter-matched; the project reports their sizes rather than silently changing their architectures.

A1 instantiates the checked-out ATT-CR source (commit `677bac805e20d6f067826b4df030dfbda477dc06`) via an adapter. The adapter sends SAR first and optical multiplied by five, and divides the 13-channel source output by five. It uses a PyTorch causal scan in place of the source's compiled CUDA operator. Strict loading of the supplied source checkpoint was tested historically, but Phase 4 initializes A1 from scratch. Historical pretrained checkpoint provenance/overlap is not independently established.

## 7. Loss, optimization and evaluation mathematics

With binary loss-validity mask \(V\) and 13 bands, primary masked L1 is

\[
\mathcal L_{L1} = \frac{\sum_{b,c,y,x} V_{b,y,x}|\hat T_{b,c,y,x}-T'_{b,c,y,x}|}
{\sum_{b,c,y,x} V_{b,y,x}+\epsilon},
\]

where the one-channel mask is expanded over bands. The mask describes finite-derived input and target validity, not verified cloud status. The common recipe uses no SAM, cloud, clear or mask auxiliary loss. Optional SAM and mask-loss functions exist elsewhere in the code but are not part of the primary Phase 4 recipe.

For interpretation, MAE is mean absolute error. With normalized data range \(L\) and mean squared error MSE, \(\operatorname{PSNR}=10\log_{10}(L^2/\mathrm{MSE})\); larger is better under the chosen convention. Spectral angle at a valid pixel is \(\arccos((\hat t\cdot t)/(\|\hat t\|\|t\|))\), with numerical safeguards, commonly reported in degrees; smaller is better. SSIM assesses local structural agreement and depends on window, band and aggregation conventions. Comparisons must use the same implementation and masks, and report per-image/per-scene aggregation; none of these metrics alone establishes cloud-only or clear-only behavior.

The common optimizer is AdamW with learning rate \(10^{-4}\), weight decay \(10^{-4}\), gradient clipping at norm 5 and a MultiStepLR schedule with milestones after epochs 10 and 16 and factor 0.5. A microbatch contains one patch. Two successive microbatch losses are averaged for each optimizer step, producing effective batch size 2, subject to the trainer's defined final partial group handling. For 512 training images: 512 microbatches and 256 optimizer updates per epoch; 20 epochs yield **5,120 optimizer updates** and 10,240 training-patch presentations per model. Each epoch uses validation L1 for selection and writes `last.pt`; `best.pt` is replaced when validation improves. Epoch count is part of fixed-budget resume provenance.

## 8. Work before Phase 1: pilots and earlier investigations

### 8.1 Tiny real-data engineering pilot

Four real mirror triplets were retrieved for a small engineering test: three training and one validation sample, all spring. An initial short multi-model test used 32×32 crops, while additional tests verified individual 256×256 forward/backward paths. The variants had different model capacities and too few updates to support a performance comparison. The dataset-viewer retrieval was not revision-pinned even though the mirror repository revision was recorded. It did not verify original geospatial alignment or official-test equivalence. Details: `reports/real_data_pilot.md`.

### 8.2 Seasonal pilot and follow-up

A later exploratory pilot used 64 training and 16 validation center crops, four seasons, 64×64 crops, 10 epochs and seed 42. Reported validation MAE values were A1 0.0499, B 0.0644, C1 0.0599, C2 0.0588 and C3 0.0573. The source-derived A1 was best by this small-sample MAE; C3 improved on B/C1/C2 in that pilot. A1 and other variants were trained from scratch under that pilot protocol. These are selection-set results, not an official held-out benchmark, a full-resolution study, or proof of generalization. Other metrics and evaluator-convention caveats are in `reports/seasonal_pilot.md`.

Subsequent C3 analysis examined 32 additional 64×64 crops from four scenes, plus three seeds. Reported C3 holdout MAE values were 0.0416, 0.0425 and 0.0417 for seeds 42, 123 and 2024 respectively, versus unchanged input MAE 0.0835. The repeated seeds used the same small scenes and crops, so their spread is not an independent geographic confidence interval. These inspected scenes and the selection scenes were excluded from the later candidate test inventory. See `CRAFT-CR-Proposed/reports/c3_followup.md`.

### 8.3 Optional preservation and cloud-mask investigation

Same-checkpoint inference comparisons on the exploratory new-scene crops found, for seed 42, mean MAE 0.0416 with preservation off versus 0.0536 with it on; for seed 123, 0.0425 versus 0.0499; for seed 2024, 0.0417 versus 0.0564. The crops were already inspected, and the weights were not retrained for the on condition. Thus this finding does not establish whether a model trained with preservation helps or hurts, nor whether \(M\) identifies clouds. Some selected crops were worse than unchanged input, motivating visual review.

An annotation HTML tool, example imagery, review CSV and manual-mask import pathway were prepared. A separate automatic cloud detector was also examined. Detector predictions and incomplete manual annotations are **not** independently verified ground-truth masks. No reliable cloud-only/clear-only claim is made from them. Matching original GeoTIFFs with original CRS, transform, nodata and corresponding masks was not established. See `CRAFT-CR-Proposed/reports/preservation_observations.md`, `cloud_mask_source_findings.md` and `outputs/preservation_comparison/report.md`.

## 9. Phase 1: project and architecture audit

The Phase 1 audit inventoried the two project trees, source, configurations, handover, reports and checked-out ATT-CR source. It verified the three-stage two-stream C3 graph and two-stage decoder, with no extra independent post-fusion stack. TAN, multi-scale token branches, selector/FSGM and GDFN were examined. The source-derived A1 adapter strictly loaded the supplied source checkpoint and matched CPU dense attention reference checks on small synthetic inputs.

Main findings were: native compiled CUDA attention parity unverified; one-scale projection behavior differed from upstream; input-validity masks were not forwarded into attention; some ablation parameters were registered but inactive; A1 required better dimension checks; and the two copies of the C3 implementation required ongoing consistency checks. Phase 1 reported 28 comparison-project and 12 proposed-project tests passing. It did not establish performance, cloud-mask accuracy, original sensor registration, official benchmark equivalence or native CUDA parity. Full evidence: `reports/phase1_architecture_audit.md`.

## 10. Phase 2A: correctness and reproducibility work

- Added optional `source_v2` single-scale attention projection while preserving `legacy_v1` and historical checkpoint keys by default. Two-scale behavior remains unchanged by the version choice.
- Implemented an optional `attention_v1` input-only validity policy for proposed models, separate from the target-derived loss mask. The primary fair A1/B/C comparison uses `none` for all because A1 has no verified equivalent attention-mask path. Masked attention does not by itself eliminate contamination through every convolution or interpolation.
- Added clear A1 NCHW/channel/spatial checks, including dimensions divisible by four.
- Measured active and inactive branches without silently pruning them, and added cross-folder C3 state/output/gradient checks.
- Verified small CPU source-adapted attention output and input/selected parameter gradients and historical checkpoint loading. Single-scale `source_v2` and two-scale comparisons were reported with strict numerical tolerances; this is not GPU native parity.
- Reported 38 comparison-project and 25 proposed-project tests passing in the Phase 2A run. Historical checkpoints and upstream source were preserved.

The 15 configurations in the later Phase 4 family explicitly select the common no-input-mask policy, preservation off and `legacy_v1`. See `reports/phase2a_correctness_report.md` and `phase2a_parameter_activity.json`.

## 11. Phase 2B: data, selective download and frozen manifests

The project inventoried existing patches, source revisions, prior use, sample IDs and scene groups. An initial large archive approach was impractical given transfer speed and size. A selective Parquet row-group downloader was prepared and run by the user. Its estimate was about 4.54 billion compressed row-group bytes, while actual network transfer could be larger because of access patterns, caching and retries. Timeouts led to smaller reads, retries, then checksummed row-group receipts for resumption. The progress rate displayed reader-delivered bytes and can include repeated/cached bytes; it was not a precise network-speed meter.

The completed expansion comprised **576 new** samples plus 192 existing train/validation rows, for 768 total. The final audit checked the saved files, file and decoded-content hashes, shapes, dtypes, finite handling, duplicate sample/content IDs, and scene-ID separation. The candidate test images were read at that stage for data integrity, not for model predictions or selection. This distinction matters: “untouched” below means reserved from model evaluation/selection after freezing, not never opened for integrity checks.

| Split | Samples | Scene IDs | Season distribution |
|---|---:|---:|---|
| Training | 512 | 16 | 128 each spring/summer/fall/winter |
| Validation | 128 | 8 | 32 each season |
| Candidate test | 128 | 4 | 32 each season |

Frozen manifest SHA-256:

```text
train  8bb0c2af8e1dc6f810ae1a614d976ba9428e13019572cebfd47b685569155c7a
val    c4f1728acb4c28e172ea801a50a557d48ed626424bc3aaa4e175ce4be4032c27
test   e182014e76a0baa1e90309ccadc97b4e65a641ec7b15df9b67cd5c1f71c87fa5
```

The mirror is `Hermanni/sen12mscr`, pinned in the plan to revision `67cc2d43724a15167c050dd3060ede0e52d71e55`. Local hashes verify saved-file consistency with recorded hashes; partial-range access did not independently verify full upstream LFS object hashes. The candidate test is a reservation from author-loader **training scenes**, not the official test split. Scene-ID disjointness cannot prove geographic independence. Original per-sample CRS, geotransform, nodata flags, physical band identities, SAR units and exact sensor registration remain unverified. Finite-only masks cannot detect an unknown finite nodata sentinel. Full record: `reports/phase2b_dataset_report.md`, `reports/phase2b_verified_data.json`, `data/phase2b_prepared/manifest_freeze.json`.

## 12. Phase 3: full-resolution GPU checks

The user ran job 13648 on an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb slice. The environment reported PyTorch `2.8.0+cu128`; driver `610.43.02`, and `nvidia-smi` reported CUDA driver capability 13.3. All five models completed two 256×256 real-training-sample optimizer updates in FP32 and BF16, with finite outputs and available gradients; the same sample was used in all cases. All FP16 attempts failed a combined nonfinite-output/loss or shape check. The precise FP16 failure location was not established.

The CUDA extension import failed on a `c10::detail::torchCheckFail` symbol. Inspection showed the old C++ string ABI expected by the compiled extension did not match the installed PyTorch library's newer ABI symbol. Native CUDA forward/backward parity is therefore **unavailable/unverified**, not a demonstrated numerical mismatch. The current source-derived A1 scan remains in use with CPU-reference evidence. A separate compatible extension build would require matching toolchain and GPU architecture; no source rewrite or successful rebuild was established.

A short FP32 C3 checkpoint test resumed on one repeated batch with zero observed difference under the test tolerance. It did not exercise full trainer epoch boundaries. See `reports/phase3_gpu_readiness.md` and `outputs/phase3_smoke/20261114T193730Z_13648/`.

## 13. Phase 3B: multiple batches and actual trainer resume

User-run job 13652 tested four distinct training patches for each model in FP32 and BF16; all ten cases passed finite output/loss and gradient checks and confirmed a tracked parameter changed. The patches were distinct but came from **one scene**. FP32 peak allocated/reserved memory in GiB: A1 10.65/11.96; B 8.37/8.56; C1 8.53/8.76; C2 8.51/8.78; C3 8.60/8.82. Approximate mean FP32 seconds per update were 6.03, 6.17, 6.36, 6.34 and 7.75 respectively. This is a very short, cold-start-influenced test without full loader/validation timing.

The actual C3 trainer was tested on real train and validation data for two epochs with four training batches each, FP32 and accumulation 2. An uninterrupted sequence and a run resumed at an epoch boundary agreed under tolerance 1e-6 for model, optimizer, scheduler, scaler, RNG, progress, sampler-order evidence and provenance state. This does not verify mid-epoch continuation or a complete 20-epoch run. The trainer was updated to require provenance and reject missing/mismatched fields; BF16 selection became explicit because the previous generic AMP flag defaulted to FP16. CPU synthetic tests covered missing provenance. `reports/phase3b_final_readiness.md` and `outputs/phase3b/20261114T194951Z_13652/` contain details.

## 14. Phase 3C: fair protocol and fixed-budget guard

The five seed-42 configurations use the same frozen data, preprocessing, L1 loss, augmentation, FP32 precision, 20 epochs, batch and update budget, optimizer, schedule, validation interval and checkpoint policy; only model identity and output directory differ. A seed-specific sampler-order check verifies all models see the same training index order for a given seed. Seeds 123 and 2024 have separate prepared configurations but are disabled. Pretrained A1 and historical C3 weights are not used in the primary comparison.

The `fixed_budget` change makes epochs part of strict configuration identity at resume, so a run cannot silently extend its budget. A synthetic 20-epoch trainer test exercised the scheduler and epoch-boundary resume under this budget-lock logic. The earlier GPU resume predates this small trainer change, so exact 20-epoch GPU behavior remains untested. The Phase 3C project suites reported 55 and 25 passing tests, respectively. Phase 4 readiness is a qualified go for the source-derived comparison, not a claim of convergence or official replication. See `reports/phase3c_training_protocol.md`, `configs/phase4_v1/`, `scripts/validate_phase3c.py` and `tests/test_phase3b_resume.py`.

## 15. Phase 4 status and operating commands

At the snapshot, the user had started **A1 seed 42**, not C3, as foreground Slurm job 13660. Its 20-epoch training was in progress; no epoch had yet appeared in `outputs/phase4_v1/A1_seed42/history.csv` at the last check. No B, C1, C2 or C3 Phase 4 outcome is asserted here. The training terminal prints batch progress every 32 of 512 batches, then validates and records an epoch.

The cluster's `general` QoS allows a maximum **12 hours per job**. A previous 48-hour request was rejected before allocation. The measured short-run estimate is around 17–22 GPU-hours per model for training microbatches, with additional validation/loading/checkpoint overhead; this is a rough extrapolation, not a guaranteed runtime. Across the five initial models, approximately 93 GPU-hours of training-microbatch time was estimated, before overhead and queueing. Since the per-job limit is 12 hours, resume from `last.pt` after a completed epoch if the allocation ends. A partially completed epoch is replayed; before the first epoch completes there is no epoch checkpoint. Use the exact current commands and safe-resume guidance in `reports/phase3c_training_protocol.md`.

## 16. What is established, what remains uncertain

**Established within the checks performed:** the named C3 graph and the five comparison modes exist; small CPU attention/source-adapted reference checks passed; the selected local manifests were hashed and audited; all five models ran short 256×256 FP32/BF16 GPU updates; the C3 actual trainer passed a short FP32 epoch-boundary GPU resume test; the fixed-budget logic passed synthetic CPU resume tests; the initial Phase 4 configurations encode a common recipe.

**Not established:** full 20-epoch stability or convergence; superiority of C3 over A1 or simpler gates on an independent test; cloud-mask accuracy/calibration; cloud/clear-region preservation; native ATT-CR compiled CUDA output/gradient parity; physical registration or exact band/nodata semantics of the mirror; geographic independence beyond scene IDs; official benchmark equivalence; statistical significance across independent geographic regions. FP16 remains unsuitable based on the failed smoke, with exact cause not isolated. Four-patch stability from one scene is not a long-term or multisite study.

## 17. Remaining work after the present training

1. Complete A1 and run B, C1, C2 and C3 under the same locked seed-42 recipe, tracking completed optimizer steps, source/config/frozen-manifest provenance, timings and failures. Do not reuse historical checkpoints as primary initializations.
2. Review training and validation curves and resource usage for all models using the same rules. Any continuation or budget extension must be declared in advance and applied fairly; do not tune on candidate test.
3. If warranted, repeat all architectures under the prepared common seeds 123 and 2024, after enabling them deliberately with the same protocol. Seeds measure initialization/training variation on these scenes, not independently sampled geographies.
4. Only after model/recipe decisions are frozen, run the predefined final evaluation on the reserved candidate test and report per-scene/per-season metrics, uncertainty and model size/compute. Keep official benchmark claims separate unless official data/splits and source behavior are actually verified.
5. Obtain original matched geospatial metadata and trustworthy cloud labels if cloud-specific or physical claims are required. Review exact registration, channel identity, SAR units and nodata. Independently validate any cloud detector or preservation hypothesis.
6. If native parity becomes feasible, compile the original extension in an isolated, compatible environment and compare forward and gradient results without overwriting the working environment. Native parity is a qualification for source-reproduction claims; a clearly labeled source-derived study can still be informative.
7. Consider broader data and geographic replication, a predefined statistical analysis, visualizations and any optional uncertainty/extra ablations requested by the master specification. They are not delivered merely by the current architecture or smoke tests.

## 18. Project files and source trail

- Main comparison project: `CRAFT-CR/`; proposed-model package: `CRAFT-CR-Proposed/`. The comparison package imports shared proposed attention, blocks, preprocessing and losses from the sibling directory.
- Proposed and comparison model: `CRAFT-CR-Proposed/src/craft_cr/models.py`, `CRAFT-CR/src/craft_cr/models.py`.
- Attention/blocks: `CRAFT-CR-Proposed/src/craft_cr/attention.py`, `blocks.py`; A1 adapter: `CRAFT-CR/src/craft_cr/official_attcr.py`.
- Frozen loader: `CRAFT-CR/src/craft_cr/phase2b_data.py`; trainer: `CRAFT-CR/scripts/train.py`; current recipe: `CRAFT-CR/configs/phase4_v1/`.
- Audit trail: `reports/phase1_architecture_audit.md`, `phase2a_correctness_report.md`, `phase2b_dataset_report.md`, `phase3_gpu_readiness.md`, `phase3b_final_readiness.md`, `phase3c_training_protocol.md`; earlier work: `real_data_pilot.md`, `seasonal_pilot.md` and proposed-folder follow-up reports.
- Dataset source: <https://huggingface.co/datasets/Hermanni/sen12mscr>; original SEN12MS-CR record: <https://mediatum.ub.tum.de/1554803>. These identify data sources and do not certify mirror-to-original pixel correspondence.
- ATT-CR source used for comparison: <https://github.com/wuyang2691/ATT-CR>; locally checked-out revision recorded in Phase 1. A1's scan replacement and lack of native CUDA parity must accompany reproduction claims.

This document is a snapshot, not a live job monitor. Later training or audit outcomes should be added with their dates and evidence rather than retroactively presenting pending results as completed.
