# CRAFT-CR — proposed architecture

> Historical research notes: commands and status statements describe earlier experiments. See the [repository README](../README.md) for the current entry point and availability of data and weights.

This folder contains only the proposed **C3 cloud-aware SAR–optical fusion model** and code directly related to running it. It does not contain the separate comparison models, external repositories, datasets, or paper files. The existing research project remains separate and unchanged.

## Contents

- `src/craft_cr/`: proposed model, attention and SAR blocks, normalization, and losses.
- `configs/craft_cr.yaml`: the full C=48 model configuration.
- `figures/craft_cr_architecture.png` and `.svg`: architecture diagram.
- `checkpoints/c3_pilot_best.pt`: model weights from the small C3 pilot.
- `scripts/demo.py`: synthetic forward pass.
- `scripts/train.py`: optional C3-only training with an explicit data manifest.
- `tests/`: attention, model, checkpoint, and training checks.

The model receives cloudy optical `[B,13,H,W]` and SAR `[B,2,H,W]`, returning a reconstructed 13-band image and diagnostic maps `M`, `R`, and `G`. The visibility and reliability maps are learned, uncalibrated scores. The optional preservation head is off by default.

## Setup and a synthetic forward pass

Create a Python environment and install `requirements.txt`, selecting a CUDA-compatible PyTorch build if using a GPU. From this folder:

```bash
python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/demo.py --checkpoint checkpoints/c3_pilot_best.pt --size 16
python -m pytest -q
```

The first command uses a small randomly initialized model. The second loads the full C3 pilot weights. Both use synthetic input and do not train the model.

The copied checkpoint is the best validation checkpoint from a small pilot on 64 training and 16 validation crops. It is **experimental, not a validated cloud-removal model**. Cloud masks, original georeferencing, and geographic independence were not independently verified. The checkpoint contains model weights only; the original optimizer and training state were not copied, so it is for inference or initialization, not exact training resumption.

## Optional training

No training is started automatically. `scripts/train.py` expects a CSV with columns `path`, `roi`, and `split`; each `path` points to an NPZ file containing CHW arrays `sar` (2 bands), `cloudy` (13 bands), and `target` (13 bands). The script checks that a supplied ROI identifier does not cross the training and validation splits. The user must verify that identifiers represent geographically independent scenes and that triplets are aligned.

```bash
python scripts/train.py --manifest /path/to/manifest.csv --device cuda --epochs 10 --crop-size 64
```

The script uses fixed documented SAR dB and optical normalization, L1 reconstruction loss, and validation for selecting its best checkpoint. It does not claim to validate cloud masks, nodata metadata, official benchmark splits, or registration. Resume one of **this script's** own training runs using `--resume outputs/c3/last.pt` with the same output and model settings.

The proposed architecture includes research-inspired attention and feed-forward components; the relevant provenance notes are retained in the source. No performance improvement is claimed.

## C3 follow-up analysis

The follow-up uses the saved C3 pilot checkpoint plus two new C3 runs from scratch (seeds 123 and 2024). Its data manifest separates 16 crops previously used to select the checkpoint from 32 new-scene held-out crops. Selected scene IDs were checked against the dataset authors' training list; original test scenes are not used. The Parquet mirror does not preserve the original CRS, registration, or nodata metadata, and geographic independence between scenes remains unverified.

The follow-up reuses the existing seasonal training files read-only from the sibling project; new holdout samples, scripts, outputs and checkpoints are in this folder. `requirements-cloud.txt` specifies an optional independent s2cloudless detector (CC BY-SA 4.0). Its scores are unverified proxies, not ground-truth cloud masks, and do not support calibrated cloud-only metrics. See `data/expanded_validation/provenance.json` and `outputs/c3_followup/cloud_proxy/provenance.json` for sources and limitations.

When the queued jobs have finished, `reports/c3_followup.md` and the `outputs/c3_followup/` subfolders contain C3-only per-sample metrics and example images. Monitor the job with:

```bash
tail -f /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed/outputs/c3_followup/progress.log
```

For independent cloud-mask review, `reports/manual_cloud_mask_manifest_template.csv` is an **unfilled template**, not a set of labels. A reliable cloud-region evaluation still requires independently checked, pixel-aligned masks and documented provenance. Do not derive an inference input from the clear reference.

## Review a completed model without starting background jobs

See `reports/review_instructions.md` for an interactive `srun` command to generate six worse-case images, plus optional commands for auditing original GeoTIFFs and evaluating independently reviewed cloud masks. The command does inference only; it does not resume training. The provided mask-review CSV is an unfilled template, not verified annotations.

## Preservation comparison and independent mask review

See `docs/preservation_experiment.md`. It gives user-run foreground commands to prepare model-blind optical views and compare the **same C3 weights** with optional preservation off versus on. No training or background job is started by these commands. The existing scenes were already inspected and the preservation comparison is exploratory. Verified cloud masks and original GeoTIFFs are not currently available.

The offline helper `tools/cloud_annotation.html` can assist a human reviewer with model-blind optical annotations. It does not create or verify labels automatically. Existing 64×64 failure cases and six-sample priority template are summarized in `reports/preservation_observations.md`; those selected cases are not representative.

The optional model-blind `reports/cloud_review_packet.zip` contains six selected optical crops and an offline annotation aid. It has no verified labels or model predictions. See `reports/preservation_observations.md` for a summary of the existing off/on results, and `reports/cloud_mask_source_findings.md` for source limitations.

## Larger, scene-separated C3 pilot

A larger exploratory mirror subset and a user-run foreground fine-tuning workflow are described in [docs/larger_pilot.md](docs/larger_pilot.md). The input audit is in `reports/larger_pilot_audit.json`. The existing C3 checkpoint initializes the full model with a fresh optimizer; the data's original metadata and geographic independence are not verified, and the validation set is used for checkpoint selection.

## Phase 2A: versioned attention and input validity

The default remains `single_scale_projection='legacy_v1'` with no input-validity attention masking, so historical checkpoints keep the old computation and parameter keys. New experiments may choose `source_v2`, which skips the scale projection only for a single scale; two-scale modules retain their old parameter layout. A single-scale `source_v2` model has no `attn.proj.weight`/`bias` keys and is not strictly state-dict compatible with legacy single-scale checkpoints. See `../CRAFT-CR/reports/phase2a_correctness_report.md`.

Direct model calls may optionally provide `input_valid_mask` as binary `[B,1,H,W]` describing observation validity from optical AND SAR inputs, never derived from the clear target or a cloud score. Invalid inputs are replaced by zero before convolution. At each stride-2 encoder stage, a token is valid only if all in-image pixels in the 3×3 convolution footprint were valid. The corresponding resolution mask is reused in the decoder. Invalid attention keys/values are excluded; the attention branch output is zero at invalid query positions, including all-invalid sequences. This does **not** make convolution, interpolation, residual branches, or final predictions immune to invalid-neighborhood effects. Exclude invalid targets from loss and evaluation separately.

The standalone trainer exposes `--input-mask-policy attention_v1` and `--single-scale-projection source_v2`, both opt-in; checkpoint metadata records these choices. The default is `none` and `legacy_v1`. Finite-value-only mirror masks do not establish original nodata. The C3-only evaluation script applies the checkpoint's recorded policy for its finite-only inputs; historical checkpoints without policy metadata use `none`.
