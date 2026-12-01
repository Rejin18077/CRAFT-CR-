# CRAFT-CR — project handover, results and outstanding problems

**Status recorded:** 14 November 2026. This document summarizes the work, experiments, practical problems and limitations discussed so far. Detailed evidence and code are linked below. CRAFT-CR is a research hypothesis; no official benchmark improvement has been established.

## 1. What the project is trying to do

CRAFT-CR means **Cloud-Aware Reliability-Gated SAR–Optical Fusion with Adaptive Triangular Attention for Cloud Removal**. It takes a cloudy 13-band Sentinel-2 image and a two-band Sentinel-1 radar observation, and predicts a 13-band image intended to be closer to a cloud-free optical reference.

The original prompt asked for a reproducible PyTorch project and notebook, faithful ATT-CR comparison, a separate proposed architecture, appropriate cloud masks, fair ablations, tests, data/split verification, quantitative and qualitative results, and eventual evaluation on the official test set. It explicitly forbids invented data, results, or claims. The prompt is at `/home/rithwik.agarwal.ug24/.codex/attachments/d840db52-c7f7-487e-9568-dbc09f4db70d/Pasted text.txt`.

**Current status:** the central architecture, comparison software, synthetic checks and small real-data experiments exist. The original GeoTIFF data and geographically verified official split are not available locally; the complete full-data experiment, official test evaluation and full benchmark comparison have not been performed.

## 2. Folder organization and important files

The user requested that the proposed architecture have its own folder, without ATT-CR/DeepSARFlood papers or baseline work in it. This separation was applied:

- `CRAFT-CR-Proposed/` — standalone proposed C3 model, its checkpoints, data subsets, masks, outputs and analyses.
- `CRAFT-CR/` — comparison project, ATT-CR adapter, baseline and ablation code, notebook, experiment configurations, original source checkouts and related reports.
- This handover is in the shared scratch root rather than either project folder, because it describes both the proposed architecture and the comparison work.

Keep these folders adjacent: the comparison project imports several shared architecture components from the proposed folder.

Important entry points:

- Proposed C3 model: `CRAFT-CR-Proposed/src/craft_cr/models.py`.
- Proposed architecture image: `CRAFT-CR-Proposed/figures/craft_cr_architecture.png` and `.svg`.
- Comparison notebook: `CRAFT-CR/notebooks/CRAFT_CR_Experiments.ipynb`.
- Prompt-by-prompt status: `CRAFT-CR/reports/prompt_completion_audit.md`.
- Source fidelity and discrepancies: `CRAFT-CR/references_and_deviations.md`.
- Original seasonal pilot results: `CRAFT-CR/reports/seasonal_pilot.md`.
- C3 repeat analysis: `CRAFT-CR-Proposed/reports/c3_followup.md`.
- Latest larger C3 pilot weights: `CRAFT-CR-Proposed/outputs/larger_pilot/best.pt`.
- Larger pilot data audit: `CRAFT-CR-Proposed/reports/larger_pilot_audit.json`.
- Preservation results: `CRAFT-CR-Proposed/outputs/preservation_comparison/report.md`.
- Automatic-mask analysis: `CRAFT-CR-Proposed/outputs/automatic_mask_analysis/`.

## 3. Proposed architecture and what was trained

The full proposed C3 model is implemented as a three-level, two-stream network:

1. **Optical stem:** a learned convolution turns the 13 optical input bands into feature channels. The following optical stages use attention and gated feed-forward processing to represent spatial/spectral information at multiple scales.
2. **SAR stem and encoder:** a separate learned convolution and residual CNN stages process the two radar channels. The SAR observation supplies information less affected by clouds, but it does not directly contain optical color.
3. **Visibility estimator M:** a small optical-only convolutional network (3×3 convolution, GELU, 1×1 convolution, sigmoid) outputs a learned score. It was trained indirectly through the reconstruction objective; it is **not a validated or calibrated physical cloud probability**, not a maximum-likelihood cloud estimator, and did not use the clear target at inference. In this project no independent cloud-mask supervision was used in these pilot C3 runs.
4. **Reliability and fusion gates:** at each of three scales, learned components use optical features, SAR features and M to form reliability and fusion signals. Their outputs combine the two streams. Their names express intended roles, not proven physical reliability.
5. **Decoder:** two upsampling stages combine features from the three scales and produce a 13-band correction.
6. **Residual reconstruction:** the correction is added to the cloudy optical input.
7. **Optional preservation operation:** when enabled, the learned score scales the correction as `input + M * (raw_prediction - input)`. It was **off during the real pilot training runs**. It was later toggled on after inference using the same saved weights for analysis; that was not equivalent to training with it enabled.

The earlier and latest C3 training runs trained the **whole proposed C3 network end to end**, including the visibility estimator, encoders, fusion and decoder. The preservation option was off. The project was trained from scratch in some earlier comparisons to put variants under a common initialization policy; a pretrained official ATT-CR checkpoint is not automatically compatible with the separate C3 architecture. Later, the larger C3 pilot was **initialized from the existing C3 pilot checkpoint**, with a new optimizer; it was fine-tuning, not exact optimizer-state resume.

Architecture drawing and output images are explanatory or experimental; they are not evidence of official benchmark performance.

## 4. Sources, implementation and fidelity

Primary sources inspected include:

- SEN12MS-CR dataset and benchmark: https://patricktum.github.io/cloud_removal/sen12mscr/
- Original dataset record: https://mediatum.ub.tum.de/1554803
- ATT-CR source: https://github.com/wuyang2691/ATT-CR
- Dataset-author-linked evaluator/source: https://github.com/PatrickTUM/UnCRtainTS
- DSen2-CR reference: https://github.com/ameraner/dsen2-cr
- DeepSARFlood source: https://github.com/hydrosenselab/DeepSARFlood
- Public Parquet mirror used for the small experiments: https://huggingface.co/datasets/Hermanni/sen12mscr, pinned revision `67cc2d43724a15167c050dd3060ede0e52d71e55`.
- Independent automatic cloud detector: https://github.com/sentinel-hub/sentinel2-cloud-detector

The original SEN12MS-CR dataset is described as CC BY 4.0; retain the source attribution and check applicable data-use conditions. DeepSARFlood is a flood-mapping project, not an optical cloud-removal baseline; its segmentation performance is not a cloud-removal result.

ATT-CR's original model already uses early fusion of the SAR and optical input channels. The official implementation was inspected, and its SEN12MS checkpoint was loaded strictly and run on CPU. Its upstream residual path expects SAR-first ordering; the adapter handles the upstream convention. The PyTorch causal scan was checked against a reference implementation, but output/gradient parity with the original CUDA extension has **not** been established. The pretrained checkpoint's split equivalence also remains unknown.

A source discrepancy was documented: the inspected ATT-CR `option/sen12ms.yml` specifies batch size 4, 190530 iterations, AdamW learning rate 6e-4 and iteration-based milestones. The newer common full-experiment configuration uses the prompt's proposed epoch-oriented schedule and effective batch size; it is a controlled **proposed common recipe**, not an exact reproduction of upstream ATT-CR training. Parameter counts and compute also differ between architectures.

## 5. Data obtained and what is not verified

### Initial seasonal pilot

- 64 training and 16 checkpoint-selection validation samples, sampled across four seasons from the pinned public mirror.
- Experiments used the **central 64×64 crop** of each 256×256 source patch, not full 256×256 training.
- Scene membership was checked against author-training scene lists; validation scenes were held out from the chosen training scenes. Author-held validation/test partitions were not used in this pilot.
- Original GeoTIFF CRS, nodata, band order, SAR units, true subpixel registration, and geographic independence across distinct scene IDs were not independently verified from the mirror.

### C3 follow-up

- 32 additional 64×64 central crops from four scene IDs not used for checkpoint selection were obtained from the author-training partition.
- These crops were subsequently inspected and used to develop preservation hypotheses. They are **exploratory** and no longer a fresh untouched test set.
- Crops from the same scene are correlated; 32 crops should not be interpreted as 32 independent geographic areas.

### Larger C3 pilot

- 128 training patches from 12 scene IDs and 64 validation patches from four different scene IDs; each split includes all four seasons.
- The original 64 training samples were reused, and 128 additional samples were downloaded (64 new training plus 64 new validation).
- Source NPZs are 256×256, but this run also used **64×64 central crops**.
- All 192 files passed the local SHA-256, shape and finite-value audit; train/validation scene IDs did not overlap. These checks do not prove physical data validity or geographic independence.
- Detailed selection and warnings: `CRAFT-CR-Proposed/data/larger_pilot/provenance.json` and `CRAFT-CR-Proposed/reports/larger_pilot_audit.json`.

The original full dataset and authoritative geographic grouping are needed for a properly verified benchmark. Distinct scene names alone do not prove that two scenes or seasons are geographically independent. Original metadata would also be needed to check nodata and actual raster grids. Matching raster grids alone would not prove subpixel registration.

## 6. Earlier comparison results: A1, B and C variants

These results are from the **same small seasonal pilot**, not from the official benchmark. Each model was trained from scratch with the same 64 training crops, 16 validation crops, 10 epochs and seed 42. Validation was used to select each best checkpoint. Metrics below are per-image means over normalized 13-band output. Lower MAE is better.

| Variant | Meaning | Validation MAE | Parameters |
|---|---|---:|---:|
| A1 | Official ATT-CR architecture adapter, trained from scratch for this pilot | 0.0499 | 6,943,884 |
| B | Separate encoders, simple feature fusion | 0.0644 | 6,599,954 |
| C1 | Learned cross-modal gate without cloud map | 0.0599 | 8,400,917 |
| C2 | Cloud-conditioned gate without explicit SAR reliability | 0.0588 | 8,400,917 |
| C3 | Proposed cloud/reliability-conditioned fusion | 0.0573 | 8,400,917 |
| C7_SAM | C3-style model with a spectral-angle loss term | 0.0584 | 8,400,917 |

On this small selection set A1 had the lowest mean MAE; C3 did not beat it. Do not generalize that observation to the full dataset: it is one seed on a small, selected set. Model size differs; original ATT-CR CUDA kernel parity was not verified. These A1 weights were trained from scratch for the pilot; they are **not** results from the separately available pretrained official checkpoint.

The report also records batch-1 FP32 median inference times on a 24 GB NVIDIA RTX PRO 6000 MIG slice at **64×64**: about 25.6 ms for A1 and 53.3 ms for C3. They are not full-resolution training times or FLOP measurements. Cloud-only metrics and custom-attention FLOPs/MACs were not established.

## 7. C3 seed repeats and exploratory new-scene results

C3 was trained with seeds 42, 123 and 2024 using the same small training recipe. For 32 exploratory crops from four additional scene IDs:

| Seed | Unchanged input MAE | C3 output MAE | Crops where C3 improved over input |
|---|---:|---:|---:|
| 42 | 0.0835 | 0.0416 | 26/32 |
| 123 | 0.0835 | 0.0425 | 26/32 |
| 2024 | 0.0835 | 0.0417 | 28/32 |

Mean C3 MAE across seeds was approximately 0.0419, with sample standard deviation 0.0005 across the three seeds. The runs share the same small scenes and crops; this is not an independent geographic confidence interval. These images have already been examined, so they should not be treated as a fresh test set. These results only compare C3 with unchanged input, not with a baseline on the same examples.

## 8. Preservation operation: off versus on

Using each saved C3 checkpoint, the preservation operation was applied **after the same forward pass** to compare off/on with identical weights; there was no retraining. On the 32 exploratory new-scene crops:

| Seed | Off MAE | On MAE | Crops where on was better than off |
|---|---:|---:|---:|
| 42 | 0.0416 | 0.0536 | 10/32 |
| 123 | 0.0425 | 0.0499 | 13/32 |
| 2024 | 0.0417 | 0.0564 | 8/32 |

Overall, switching preservation on after training increased mean error for all three checkpoints on these crops. Six selected examples had higher error with C3 preservation off than the unchanged input; preservation on improved relative to off on those examples, but several still remained worse than input. The six were chosen because of failures and are not representative; four came from one scene. M is uncalibrated, so these comparisons do not validate it as a cloud detector or predict what a model trained with preservation enabled would do.

The practical choice for the latest pilot was to leave preservation **off**. This is a pilot decision, not proof that the idea cannot work after redesign or training with it.

## 9. Manual masks, s2cloudless and what went wrong

An offline `cloud_annotation.html` tool and a six-image review packet were prepared. The user annotated confident clouds in five images, leaving other pixels unknown. For `winter_42_p94`, an all-clear mask was created based on the user's statement that the image had no clouds. These are **user annotations**, not independently blinded expert ground truth. The user's already-uploaded masks are stored under `CRAFT-CR-Proposed/data/user_mask_pngs/` and converted arrays/manifest under `data/user_mask_import/`.

An earlier command failed with `ValueError: No reviewed masks marked verified=yes`. The CSV was an empty review template; the error prevented it from treating missing or automatic labels as independently reviewed cloud masks. It was not a model-training failure. The user annotations were not falsely promoted to independently verified labels.

The s2cloudless detector was run on 48 cloudy optical images. Its saved scores are under `CRAFT-CR-Proposed/outputs/c3_followup/cloud_proxy/`. It is an independent algorithm but its output has not been verified as ground truth on these scenes. The learned C3 score M had a mean per-crop correlation of about 0.357 with the automatic detector on the explored new scenes; that is **not** cloud-detection accuracy or calibration.

Automatic-mask analysis used score thresholds of 0.1/0.9, 0.2/0.8 and 0.3/0.7 for estimated clear/cloud regions; values between thresholds were treated as unknown. The medium threshold comparison on the 32 new-scene crops was:

| Seed | Estimated clear: off → on MAE | Estimated cloud: off → on MAE | Whole image: off → on MAE |
|---|---:|---:|---:|
| 42 | 0.0332 → 0.0301 | 0.0542 → 0.0788 | 0.0416 → 0.0536 |
| 123 | 0.0372 → 0.0312 | 0.0486 → 0.0688 | 0.0425 → 0.0499 |
| 2024 | 0.0311 → 0.0291 | 0.0553 → 0.0838 | 0.0417 → 0.0564 |

Estimated clear regions appeared to benefit, while estimated cloud regions and overall error became worse; the same direction appeared across the explored thresholds. These regions are unverified detector estimates. On one example, `fall_6_p170`, the user marked 289 pixels as cloud, while the medium automatic mask classified 247 of them as clear and 42 unknown. Neither interpretation was independently established as correct. The comparison is therefore a debugging clue, not a validated cloud-region result.

The saved proxy scores came from 256×256 patches and were cropped at rows/columns 96:160 to match the model crops. IDs, shape and sample-file hashes were checked, but the original score-generation provenance lacks source checksums, so source alignment cannot be independently proven from that record.

## 10. Latest completed larger C3 run

The user personally started the foreground Slurm command. It used the full C3 architecture, preservation off, the existing seed-42 C3 pilot weights as initialization, a new AdamW optimizer, 128 training and 64 validation crops, crop size 64, and 10 epochs. It completed. The best checkpoint according to validation L1 was from **epoch 7**.

| Checkpoint | MAE on the 64 selection crops | Crops better than unchanged input |
|---|---:|---:|
| Original C3 pilot checkpoint | 0.0492 | 42/64 |
| New larger-pilot checkpoint | 0.0387 | 44/64 |
| Unchanged input | 0.0903 | Not applicable |

The newer checkpoint improved average MAE on these validation examples, but those examples selected the best epoch, so this is **not an independent test estimate**. The result also cannot fairly be compared directly with A1's 0.0499 from the earlier pilot because training and validation splits and initialization differ.

Files:

- `CRAFT-CR-Proposed/outputs/larger_pilot/best.pt` — selected checkpoint, model plus optimizer state from this run.
- `CRAFT-CR-Proposed/outputs/larger_pilot/last.pt` — last epoch.
- `CRAFT-CR-Proposed/outputs/larger_pilot/history.csv` and `run_config.json`.
- `CRAFT-CR-Proposed/outputs/larger_pilot/validation/summary.json` and `per_sample.csv`.
- Example outputs: `validation/example_checkpoint_selection_{spring,summer,fall,winter}.png`.
- Original checkpoint's same-selection evaluation: `outputs/larger_pilot/initial_validation/`.

The selected checkpoint is useful for future testing; it is not an official full-data model.

## 11. Software completed after the pilots

In the comparison project, the experiment workflow was extended with:

- A fresh-kernel runnable synthetic notebook and explicit real-data instructions.
- GeoTIFF indexing by matching triplet identity; train/validation/test manifest preflight; ROI separation checks; an optional metadata/geospatial bounding-box audit. These require actual original GeoTIFFs and authoritative geographic grouping to produce meaningful full-data conclusions.
- Common full-experiment configurations for A0, A1, B, C1–C6 and C7/SAM controls. The minimum core plan is in `configs/full_core.yaml`; `configs/full_ablations.yaml` includes more variants and three seeds. No full ablation job has been launched.
- Training support for AdamW, optional CUDA mixed precision, gradient accumulation, gradient clipping, MultiStepLR, optional early stopping, CSV component losses, atomic checkpoints, optimizer/scheduler/scaler/RNG state and source/manifest/configuration checks on resume. CUDA AMP stability and full 256×256 memory use are still unverified.
- MAE, RMSE, PSNR, SSIM, spectral angle, NDVI, optional mask-region metrics, per-band error, ROI-level bootstrap summaries and coverage bins when appropriate masks exist.
- A separate reference-metric option checked numerically against the author-linked UnCRtainTS evaluator on unmasked synthetic data. Invalid-data treatment, full pipeline and split parity remain unverified.
- A synthetic training-step benchmark script. It has only been smoke-tested on CPU with small synthetic inputs, not timed at 256×256 on the user's GPU.

Verification actually observed after these changes: **28 tests passed** in `CRAFT-CR`, **12 tests passed** in `CRAFT-CR-Proposed`, and the comparison notebook executed in a fresh local CPU kernel. A tiny synthetic B/C3 train-and-evaluate run also succeeded. Synthetic results are software checks, not scientific results. The user prefers to start GPU commands personally in the foreground; no new GPU training was started by the assistant during the final software work.

## 12. Original full-data download problem

The official source provides 12 seasonal/modality archives. A documented public FTP endpoint responded to a metadata check; the spring SAR archive alone reported 13,229,071,106 bytes (about 12.3 GiB). The official HTTPS endpoint returned 401 during the check.

An explicitly opt-in foreground downloader was prepared at `CRAFT-CR/scripts/download_original_foreground.sh`, respecting the original prompt's `DOWNLOAD_DATA=True` requirement. The user started it, but the first archive downloaded at roughly 148–229 KB/s and displayed an estimated many-hour remaining time for that archive. At that speed, downloading the full collection could take many days, so the user decided it was not practical and asked to stop.

The download process was stopped. A **partial approximately 562 MB** file remains at:

`CRAFT-CR/data/original_archives/ROIs1158_spring_s1.tar.gz.part`

It is incomplete and must not be treated as a valid original GeoTIFF dataset. The script is designed to resume a partial archive if the user later chooses, but no download is currently being requested in this handover. A shared HPC copy was not established from the limited locations checked.

## 13. Other important problems and limitations

1. **The full prompt is not done.** Full official-data training, all ablations, a verified untouched test evaluation and a benchmark claim are still outstanding.
2. **Original spatial metadata is missing for the mirror subset.** Scene ID differences, matching shapes and finite values do not prove spatial independence, correct co-registration, valid pixels, band order or SAR format.
3. **Cloud masks are not ground truth.** s2cloudless maps are predictions; the user masks are selected and unverified. Clear/cloud region conclusions are provisional.
4. **Selection leakage in reporting:** checkpoint-selection validation cannot also be presented as an untouched final test; the 32 exploratory crops have been inspected and should not be reused as a fresh final test.
5. **Unequal comparison conditions:** do not compare the newly fine-tuned C3 0.0387 directly with the earlier A1 0.0499 as a fair baseline win; the splits and training history differ.
6. **Pretrained weights:** an official ATT-CR checkpoint exists and was strictly loaded/forward-checked, but it is not the A1 training result in the pilot and its test split compatibility is unknown. It is not a drop-in checkpoint for the different C3 network.
7. **CUDA parity, runtime and hardware:** custom ATT-CR causal scan parity with upstream CUDA remains unverified; full-resolution memory/runtime, AMP behavior, MACs/FLOPs and full-run duration are not measured.
8. **Metrics:** results depend on normalization, per-image aggregation, valid masks, SSIM convention and band order. Author-metric parity was checked only for unmasked synthetic arrays, not the complete official benchmark pipeline.
9. **Preservation:** the earlier picture included the optional head, but it was off in training. Post-hoc on/off tests do not measure a model trained with the head enabled.
10. **GPU process control:** the user prefers to run commands personally in the terminal, not have the assistant launch background GPU jobs. Training was stopped when requested earlier; the latest user-run pilot subsequently completed. No later GPU training was launched as part of preparing this handover.

## 14. Practical next step given the download constraint

Use the already available real-data mirror subset, or obtain a larger **selected** subset from the same revision-pinned mirror, to compare A1, B, C1, C2 and C3. To make this comparison meaningful, use the **same training scenes, validation scenes, crop sizes, losses, seed policy and training budget** for all models, clearly identify any different initialization, report model sizes and resource use, and preserve separate data for final evaluation where possible.

This produces an exploratory **subset comparison**, not a verified official benchmark. Published benchmark numbers may be shown as separately labeled context, but a superiority claim requires equivalent splits, preprocessing and metrics. A full original-data experiment remains possible later if a faster source or verified shared copy becomes available.

Before launching any new jobs, check the desired data size, hardware/time limit and experiment plan. The user's current preference is that the assistant prepare commands and the user run them in the foreground. Full-experiment configurations and source caveats are documented in `CRAFT-CR/reports/prompt_completion_audit.md`.
