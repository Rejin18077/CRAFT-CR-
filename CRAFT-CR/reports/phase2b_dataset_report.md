# Phase 2B — data inventory, integrity and draft comparison manifests

**Date:** 2026-11-14  
**Current status (2026-11-15):** the user-run selective download is complete. The 512/128/128 mirror subset has passed local integrity checks and its candidate manifests have recorded hashes. It remains geographically and source-unverified and is **not an official benchmark**; training configs are still disabled. The sections below retain the pre-download planning history; see the final verification section for current results. No model training or Phase 3 was started during finalization.

## 1. Existing local data and prior use

The inventory script inspected the local project data folders and the NPZ triplets in their `samples/` directories. It wrote:

- `data/phase2b_draft/sample_inventory.csv` — 245 local NPZ files, file path, source type/revision, local file SHA-256, decoded-array content SHA-256, shape/dtype/range checks, scene/season and known manifest roles.
- `data/phase2b_draft/scene_inventory.csv` — 25 scene IDs with author-loader membership and known prior uses.
- `data/phase2b_draft/duplicate_ids.csv` and `duplicate_content.csv`.
- `data/phase2b_draft/inventory_summary.json`.

There are **245 files, 244 distinct sample IDs**, and one duplicated ID/content group: `spring_1_p100` exists in the viewer and seasonal subsets with identical decoded arrays. The viewer API sample was not itself retrieved through the revision-pinned URL; the seasonal copy has pinned-source provenance. No same-ID different-array pair was found. These are byte/content and identity checks, not proof that two geographically overlapping but non-identical patches are independent.

All 245 NPZ files had expected array shapes `sar=(2,256,256)`, `cloudy=(13,256,256)`, `target=(13,256,256)` and contained finite stored values. Stored SAR dtype was float32; both optical arrays were int16. Existing raw ranges across these files were approximately SAR −38.471 to 2.042 and optical 1 to 21517 (cloudy) / 1 to 12512 (reference); numbers alone do not prove units or band identities. The raw files do not contain CRS, transform, nodata metadata or coordinates. The previously stopped `data/original_archives/*.part` is an incomplete archive and was not read as data. Small GeoTIFFs under `outputs/geotiff_smoke` are synthetic test fixtures, not original real-data verification.

Prior-use categories, fully enumerated per sample in the inventory:

| Existing data | Known use | Treatment in draft |
|---|---|---|
| Tiny mirror-viewer pilot | 3 training and 1 validation sample, including author-loader `spring:17` validation; viewer fetch was not revision-pinned. | Not used from that viewer copy; its scene IDs are in the prior-use exclusion list. |
| Initial seasonal pilot | 64 training and 16 checkpoint-selection validation crops. | The 64 original training samples are reused as part of the 128 existing training rows; the older 16 selection samples are not treated as test. |
| C3 exploratory follow-up | 32 additional crops from four scenes; model outputs were inspected. | Never designated as candidate test. |
| Larger C3 pilot | 128 training and 64 validation patches. The 64 validation patches selected a checkpoint. | Existing 128 are draft training; 64 are draft validation. They are **not** a fresh final test. |

The pinned dataset-author `UnCRtainTS` loader at commit `5e1f1b58e993645e765b64e10b6e9c7ff828b36f` contains 155 train, 10 val and 10 test scene identifiers. Of the 25 locally used scene groups, 24 match its train list and `spring:17` matches its val list. The meaning and equivalence of this loader's split to every official benchmark release, and geographic relationships among these scene IDs, are not independently established.

## 2. Mirror metadata and selective access

Source: [Hermanni/sen12mscr](https://huggingface.co/datasets/Hermanni/sen12mscr), pinned revision `67cc2d43724a15167c050dd3060ede0e52d71e55`. The compact pinned file-list API returned **175 scene Parquet files**: spring 41, summer 49, fall 58, winter 27; their stated total is approximately 389.07 GB. The captured listing and LFS whole-object SHA-256 metadata are in `data/phase2b_draft/mirror_tree_67cc2d43724a.json`.

A small Parquet-footer and non-image-column check of already-used `spring/scene_1.parquet` found 784 rows in 13 groups; first-row metadata included season `spring`, scene `1`, patch `p100`, SAR shape `[256,256,2]`, optical shape `[256,256,13]`. The mirror card says decode SAR bytes as float32 and optical bytes as int16; the `dtype` column is a legacy SAR field and must not be used to infer optical dtype. The mirror card's descriptive SAR-shape example is not sufficient to assume every physical channel order; the actual stored shape field is checked per row. No Sentinel acquisition timestamps, raster transform, CRS, nodata flags or physical band-name metadata were present in the inspected schema.

Parquet range access can read selected **row groups**, but `take()` happens after the group columns are loaded: it is not a one-patch-only remote fetch. For 12 proposed new scenes, metadata-only footer requests found at least two eligible groups each; their selected group's compressed-column sizes total **4,537,045,753 bytes (~4.54 GB)**. The source files together are about **25.50 GB**. Actual transferred bytes can be higher than 4.54 GB due to range/read-ahead behavior, HTTP server behavior and retries; even 25.50 GB is a whole-file reference, not a guaranteed upper bound across retries. Metadata results are in `data/phase2b_draft/selected_scene_footer_metadata.json`. No test-image bytes were retrieved during these metadata checks.

All 10 scene paths in the author loader's `test` list have corresponding Parquet filenames in the pinned mirror. Thus **individual author-loader test scenes appear selectively retrievable** by scene/row group. However, path/scene-name matching alone does not independently verify the original official test release, patch membership, sensor band identity, geographic alignment or pretrained ATT-CR checkpoint training split. No official-test imagery was downloaded or evaluated here. Do not describe a mirror-derived subset as a verified official test set or evaluate pretrained ATT-CR as independent unless its training split is independently established.

## 3. Original draft split design (before the download)

`data/phase2b_draft/split_plan.json` freezes the scene-selection algorithm and hashes of its prior-use inventory, source list, mirror listing and three **draft** manifests. Selection uses the smallest unused numeric author-**training-list** scene IDs per season, assigned in order to train/validation/test. It does not use existing model results to choose test scenes. Every new scene is excluded if it occurs in any local prior-use inventory, and scene IDs are disjoint by split. This protects against known exact scene reuse but cannot establish geographic independence.

| Split | Existing local rows | Proposed new rows | Proposed total | Planned distinct scene IDs |
|---|---:|---:|---:|---:|
| Train | 128 | 384 | 512 | 16 (12 existing + 4 new) |
| Validation | 64 | 64 | 128 | 8 (4 existing + 4 new) |
| Candidate test | 0 | 128 | 128 | 4 new |

The draft would have 128 train / 32 validation / 32 candidate-test samples per season, subject to successful extraction. Existing validation rows were previously used in checkpoint selection and remain validation only. All scene groups are from the author-loader **train** list, including our reserved candidate test; that candidate test is not the author's official test split. The 12 candidate scene files and their metadata were found, but exact new sample IDs are not fixed until the metadata selection step of an explicitly approved transfer. Within each new scene, the plan selects the earliest and latest row groups with enough rows and uses a fixed SHA-256 hash ranking of patch IDs in each group. This is reproducible and model-blind, but it is not an unbiased full-scene or cloud-coverage-balanced sample.

| Season | New train scene / rows | New validation scene / rows | New candidate-test scene / rows |
|---|---|---|---|
| spring | 26 / 96 | 39 / 16 | 40 / 32 |
| summer | 31 / 96 | 36 / 16 | 40 / 32 |
| fall | 19 / 96 | 22 / 16 | 26 / 32 |
| winter | 55 / 96 | 59 / 16 | 61 / 32 |

Draft files are `data/phase2b_draft/train_manifest.csv` (128 rows), `val_manifest.csv` (64 rows) and `test_manifest.csv` (header only). Their status is `draft_not_final`; a loader readiness check rejects them for a 512/128/128 experiment. The `data/phase2b_prepared/` manifests are not present until a successful, explicitly approved expansion. Neither draft nor later mechanically completed candidate manifests are an official benchmark certification. Do not open/model-evaluate candidate test images for iterative model selection.

## 4. Sensor order, scaling and registration

- The checked-out ATT-CR dataset loader defines Sentinel-1 band order **VV, VH** and Sentinel-2 order **B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12**; local `preprocessing.py` uses that same ordering and RGB indices `[3,2,1]`. This verifies the **source-loader convention**, not that the mirror exporter preserved physical channel order. Matching original triplets or authoritative exporter metadata are still needed to verify the actual mirror channel identities.
- The local common normalization clips optical to `[0,10000]` and divides by 10000. The A1 adapter multiplies that normalized optical by 5, places SAR before optical, and divides its output by 5 to match upstream's optical `/2000` convention. This is documented behavior, not proof of exact published benchmark normalization.
- Local SAR normalization assumes input backscatter in dB, clips the first channel to `[-25,0]` and the second to `[-35,0]`, then maps each to `[0,2]`, matching the checked-out ATT-CR loader's clipping convention. The actual mirror backscatter units and VV/VH identity are **not independently verified**. UnCRtainTS defaults use different SAR clipping; do not silently equate protocols.
- Local finite masks are derived separately from input arrays and target arrays. Optical int16 cannot encode NaN; an unknown numeric nodata sentinel could still look finite and valid. Finite-value checks are not a replacement for original nodata metadata.
- Same array shapes and paired IDs do not establish physical registration. Original source describes its dataset as patch-wise co-registered, but the local mirror-to-original per-sample correspondence, CRS/transform, subpixel registration and cross-scene geographic separation have not been verified here.

## 5. Common loader, controls and checks

New `src/craft_cr/phase2b_data.py` and `experiment.make_loader(mode='phase2b_mirror')` provide the same per-sample tensors for A1, B, C1, C2 and C3:

- full 256×256 CHW arrays converted to float32; identical optical and target normalization; identical SAR preprocessing and valid-pixel loss/evaluation mask;
- binary finite input/target validity separated as in Phase 2A; primary experiment configuration uses `input_mask_policy: none` for every model, because A1 lacks the optional attention mask;
- sample ID ↔ season/scene ↔ filename checks, pinned revision field, SHA-256 format/file verification, decoded-content checksum verification, duplicate ID/file/content rejection, scene-group disjointness and optional frozen prior-use exclusion for test scenes;
- synchronized flips/rotations for training only, derived deterministically from `(seed, sample_id)`; training sampler is seeded by the same epoch seed across models; validation/test loading rejects shuffle and applies no augmentation;
- relative sample paths resolve relative to their manifest; absolute paths are also supported.

`configs/phase2b_draft/{A1,B,C1,C2,C3}.yaml` contain identical data policy and differ only in model name. They point to the **future** prepared manifests, set `experiment_ready: false`, and deliberately do **not** specify final training duration, batch size or learning-rate schedule. The training entry point refuses the draft config. A1's source-specific SAR-first / optical×5 conversion is internal to its adapter, with output scaled back; the data tensors and loss/metrics inputs otherwise come from the same loader. A1 is set to train from scratch in these drafts, not to use a potentially contaminated pretrained checkpoint.

A small **real-data loading check** read the already-local `fall_1_p100` using temporary, loader-only fixture manifests: SAR `(2,256,256)`, optical and target `(13,256,256)`, all output torch.float32, both finite-derived masks 65536/65536. No model was run. Temporary fixture split labels were solely for a loader check and are not the project candidate test split.

## 6. Expansion workflow and storage (planning history)

`scripts/phase2b_expand_foreground.py` is a foreground, opt-in workflow. It:

1. Verifies frozen draft inputs and source revision; refuses execution without `--approve-bulk-download`.
2. Uses metadata-only ID columns to choose fixed-seed patch IDs within eligible first/last row groups, without model outputs.
3. Reads the required row groups, validates scene identity, shapes, decoding and finite values, rejects duplicate IDs/content, and saves one NPZ per sample with local file/content SHA-256 and source row-group provenance.
4. Writes per-scene atomic receipts; a resumed run validates and reuses completed receipt files, verifies pre-existing partial-scene files against decoded source arrays, and rejects conflicts. An interrupted row group may need to be transferred again; it does not guarantee zero repeated network bytes.
5. Writes separate prepared train/val/test manifests only after all three target counts are reached. Their status remains `candidate_complete_unverified`, **not** official/geographically verified. Prepared-manifest finalization is idempotent only when existing content matches.

Upstream LFS hashes in the file listing/receipts refer to entire Parquet objects. Because the workflow reads ranges, it does **not** independently verify an entire source-object hash. Local output hashes detect later file changes, not malicious or incorrect source conversion. Official original-to-mirror comparison remains a blocker.

The 245 existing NPZs average approximately 2.03 MB each; 576 similar new compressed files would occupy roughly **1.17 GB** plus current files, receipts, filesystem overhead and temporary resources. Raw decoded arrays for 576 patches total about **2.26 GB**; actual archive compressibility and PyArrow memory/cache behavior vary. Plan storage headroom beyond these figures. The compressed selected row groups are ~4.54 GB on the wire in nominal metadata, but actual transfer may be larger. At an illustrative sustained 229 KB/s, 4.54 GB alone would take roughly 5.5 hours; this is not a measured mirror throughput guarantee and does not include retries or decoding.

Exact commands, **only after explicit user authorization** for the potentially multi-GB transfer:

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
# Offline estimate; no data transfer.
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/phase2b_expand_foreground.py --estimate
# Explicitly authorized foreground transfer; no GPU, training or Slurm submission.
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u scripts/phase2b_expand_foreground.py --approve-bulk-download
```

Stop with Ctrl+C; rerun the same command to resume checked completed scenes. Do not rerun/overwrite the prior-use inventory or split plan after creating candidate data: those records are frozen so the original test-exclusion decisions stay auditable. Once complete, independently audit the prepared data and decide whether its remaining metadata limitations are acceptable for a **subset** comparison before changing the draft config's readiness flag. Do not start training from this phase.

## 7. Tests and execution constraints

New tests: `tests/test_phase2b_data.py` covers shapes, channel counts, output dtype, finite/nodata behavior, path/ID consistency, duplicate sample and decoded-content detection, disjoint scene groups, frozen prior-use exclusion, relative paths, checksum errors, incomplete draft guards, common configs and no-training guard, deterministic loading and aligned transformations, and deterministic metadata-only selection. It includes a small local fake-Parquet test of successful preparation, receipt reuse without a second read, and corrupt-receipt rejection. It also runs the already-local real-data loading check above. No external image data is fetched by the tests.

Results after the Phase 2B changes:

- `CRAFT-CR`: **47 passed, 2 deselected**.
- `CRAFT-CR-Proposed`: **23 passed, 2 deselected**.

Four existing tests were deliberately deselected because they actually perform synthetic optimizer/training steps, while the Phase 2B instruction says **do not train any model**: `test_step`, `test_accumulation_scheduler_and_resume`, `test_training_and_resume_with_synthetic_data`, and `test_opt_in_mask_and_source_projection_round_trip`. They had passed in full in Phase 2A (38/25 at that time); they were not claimed to have run in Phase 2B. All other existing tests and all new Phase 2B tests ran. No real or synthetic model training was launched in this phase.

## 8. Files created or modified

**Created** under `CRAFT-CR/`:

- `data/phase2b_draft/`: sample and scene inventories, duplicate reports, inventory summary, compact mirror file listing, selected-scene footer metadata, draft split plan and train/val/test CSVs.
- `src/craft_cr/phase2b_data.py`; `scripts/phase2b_inventory.py`, `phase2b_scene_audit.py`, `phase2b_make_draft.py`, `phase2b_probe_metadata.py`, `phase2b_expand_foreground.py`.
- `configs/phase2b_draft/A1.yaml`, `B.yaml`, `C1.yaml`, `C2.yaml`, `C3.yaml`.
- `tests/test_phase2b_data.py` and this report.

**Modified:** `src/craft_cr/experiment.py` to register the shared loader and deterministic validation policy; `scripts/train.py` to reject explicitly unready draft configurations and hash all split manifests/prior inventory for eventual provenance. No architecture definition, checkpoint, historical result or upstream source file was modified.

## 9. Initial pre-download readiness assessment (historical)

**Ready for review and, if the user authorizes it, selective data acquisition. Not ready for a fair completed-data comparison or an official benchmark.**

Blocking or unresolved items:

1. Requested 512/128/128 counts are not yet present; the candidate test has no downloaded rows. A bulk transfer needs explicit approval.
2. Geographic independence and mirror-to-original physical alignment/band order/SAR units/nodata are not established. Scene-ID disjointness is a weaker guarantee.
3. Candidate test is an author-training-list reservation, **not official test**. Prior model-selection data remains in validation, and candidate scenes cannot prove independence from geographically overlapping prior scenes without metadata.
4. Pretrained A1's training split is unknown; do not use its published weights to claim independent test accuracy. The five drafts use no pretrained A1 weights.
5. Native A1 CUDA parity, 256×256 GPU feasibility/throughput, batch size, learning rate and training duration remain for Phase 3 or later. No schedule should be selected using assumed throughput.
6. No independent cloud masks are available; cloud-region accuracy cannot be established from these manifests.

Phase 3 was not started.

## Download timeout and reader update

The user-started transfer timed out on the first scene (`spring:26`) while reading a Parquet row group; no sample files or scene receipts had been saved at that point. The foreground downloader now limits individual reads to 4 MiB, disables the HTTP client's overall request deadline while retaining a 120-second stalled-socket timeout, and retries transient read timeouts/connection failures up to eight times by default. It prints bytes delivered to the reader and recent delivery rate; these can include cached or repeated reads and are **not exact network throughput**. Fully completed scenes remain receipt-checked on restart; an incomplete row group can require downloading again.

The fake-Parquet preparation/resume test and a synthetic transient-timeout test pass. A subsequent small real metadata-only check for `spring:26` returned its 12 row groups and 64 first-group identities without reading imagery. A complete multi-GB transfer under the new reader has not yet been verified. The same user-run command with `--approve-bulk-download` may be rerun; no download is launched automatically.

## Second timeout and row-group recovery

A later user-started transfer again exhausted read retries. At inspection, two full scene receipts (`spring:26`, `spring:39`) and 128 NPZ files were present, including 16 files from the unfinished `spring:40` scene. No completed `spring:40` receipt existed; its 16 files must be checked against the pinned source during resume and have not been promoted into a complete scene. The downloader now creates atomic checksummed **row-group receipts**, so groups completed after this change can be reused independently even if a later group times out. It checks file hashes before reuse. The default transient retries increased from three to eight; a sustained outage can still require rerunning the foreground command. A local fake-Parquet test simulated interruption after one group and verified reuse, and a corrupted-file check failed safely. No new imagery transfer was launched by the assistant.

## Correction: number of new files

The planned download contains **576 new samples** (384 train + 64 validation + 128 candidate test), not 512 new samples. The final training split has 512 total samples, including 128 existing ones; the final dataset has 768 total samples including the 192 existing train/validation samples. Some earlier chat progress estimates and the earlier storage calculation incorrectly used 512 as the new-file total. The manifests and extraction plan already used the correct individual counts; the storage estimate above has been corrected.

## Final verification after the completed download — 2026-11-15

The user completed the foreground download. `scripts/phase2b_finalize_audit.py` then checked all **768 NPZ files** without running a model or training. Its machine-readable results are in `reports/phase2b_verified_data.json`; the current manifest hashes are recorded in `data/phase2b_prepared/manifest_freeze.json`.

| Split | Samples | Scene IDs | Per-season count |
|---|---:|---:|---:|
| Train | 512 | 16 | 128 each |
| Validation | 128 | 8 | 32 each |
| Candidate test | 128 | 4 | 32 each |

All 12 new-scene receipts matched the frozen plan and their 576 new sample entries; the other 192 manifest entries matched the existing draft samples. Every file passed its recorded file SHA-256, decoded-array content SHA-256, expected 2/13/13 channel and 256×256 shape checks, stored-dtype checks, and normalized float32 finite-value checks. No duplicate sample IDs, file hashes or decoded-content hashes were found among the 768; no scene ID crosses train/validation/test. None of the candidate-test sample IDs or scene IDs appears in the frozen inventory of previously used data, including prior checkpoint-selection and exploratory scenes. The candidate test was read only for integrity/shape/range checks; it has not been passed through a model or visually inspected for model selection in this finalization.

Every finite-derived input and loss mask contained 65536 valid pixels per sample. **That does not verify nodata:** the mirror lacks original nodata metadata, and a finite sentinel would not be detected by this check. These checks also cannot prove that different scene IDs are geographically independent or that original SAR/optical/reference images are correctly registered.

A1/B/C1/C2/C3's five draft configs were checked to have identical data settings and shared loader policy, including 256×256, `input_mask_policy: none`, seed and augmentation policy. A direct, model-free check confirmed that the first deterministic train and validation batches are identical across all five configurations. A1 will still perform its documented internal SAR-first and optical-scale conversion. The configs remain `experiment_ready: false`; no training duration, batch size or learning-rate schedule was chosen here.

The hash freeze is an integrity record, not filesystem immutability or benchmark certification. The shared loader now checks `manifest_freeze.json` when the configs specify it; training provenance includes its hash. Frozen manifest SHA-256 values:

```text
train  8bb0c2af8e1dc6f810ae1a614d976ba9428e13019572cebfd47b685569155c7a
val    c4f1728acb4c28e172ea801a50a557d48ed626424bc3aaa4e175ce4be4032c27
test   e182014e76a0baa1e90309ccadc97b4e65a641ec7b15df9b67cd5c1f71c87fa5
```

The test split is a candidate reserved from **author-loader training scenes**, not the official test split. The pretrained A1 checkpoint's training overlap is unknown and it must not be represented as independently evaluated on this candidate test. Actual mirror band identities, SAR units, original TIFF correspondence, cloud masks, geographic overlap and subpixel registration remain unverified. The source Parquet LFS hashes cover whole objects and were not independently verified by the partial-range downloads; locally recorded SHA-256 values verify the saved files against the recorded values.

The applicable non-training suites were rerun after the download: `CRAFT-CR` **49 passed, 2 deselected**; `CRAFT-CR-Proposed` **23 passed, 2 deselected**. The four deselected tests execute synthetic optimizer steps and were omitted under the user's no-training instruction; they previously passed during Phase 2A. Phase 3 and GPU training have not been started.

Files added or changed for finalization: `scripts/phase2b_finalize_audit.py`, `reports/phase2b_verified_data.json`, `data/phase2b_prepared/manifest_freeze.json`, this report, `src/craft_cr/phase2b_data.py`, `src/craft_cr/experiment.py`, `scripts/train.py`, `tests/test_phase2b_data.py`, and the five `configs/phase2b_draft/*.yaml` files. No model architecture definitions or historical checkpoints were changed.
