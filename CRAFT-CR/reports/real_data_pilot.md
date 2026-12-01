# Real SEN12MS-CR mirror engineering pilot

This is an engineering smoke test on a tiny, season-biased sample, not a cloud-removal performance result or official benchmark. No test samples were fetched or used.

Data: four real 256×256 Sentinel-1/Sentinel-2 triplets retrieved via the Hugging Face dataset viewer for [Hermanni/sen12mscr](https://huggingface.co/datasets/Hermanni/sen12mscr), a Parquet reorganization of [SEN12MS-CR](https://patricktum.github.io/cloud_removal/sen12mscr/). The mirror card and the original mediaTUM dataset record both state CC BY 4.0; cite the original dataset and mirror if used. The mirror repository revision observed at fetch was `67cc2d43724a15167c050dd3060ede0e52d71e55`, but the viewer API is not revision-pinned. `data/mirror_pilot/provenance.json` records this limitation and offsets.

The three mirror-training samples are `spring_1_p100`, `spring_1_p682`, `spring_6_p557`; the mirror-validation sample is `spring_17_p100`. Scene IDs differ between train and validation, but geographic separation, official split equivalence, CRS, alignment and nodata annotations cannot be established from this mirror alone. Optical arrays are int16 HWC; SAR is float32 HWC. Observed SAR ranges are consistent with dB but units and VV/VH ordering still require independent verification. All data are spring, and cloud coverage was not independently assessed. Dataset samples were reshaped into CHW and normalized with the project's clipping rules. No cloud-region metric is reported without independent masks.

GPU: NVIDIA RTX PRO 6000 Blackwell MIG 1g.24gb; PyTorch 2.8.0+cu128, CUDA 12.8. Job 13402 ran one epoch on three 32×32 center crops, with one 32×32 validation crop, for A1, B, C1, C2 and C3. A1 used the official architecture initialized from scratch; the other variants used C=8 and one block per stage. Models have very different capacity, and three optimizer steps do not support a comparison. Metrics and weights live in `outputs/mirror_pilot/` and should be treated only as execution evidence. A separate single 256×256 training step and validation forward pass with C=8 succeeded (job 13403), with outputs under `outputs/mirror_full_patch_smoke/`; this does not establish full C=48 training feasibility.

Reproduce the small pilot:

```bash
.venv/bin/python scripts/fetch_mirror_pilot.py
srun --partition=rtx --account=general --qos=general --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=16G --time=00:20:00 .venv/bin/python scripts/run_ablations.py --config configs/ablations_mirror_pilot.yaml
```

Before any scientific claim, obtain and verify the original dataset and authoritative geographic split, check alignment, nodata and modality conventions, use multiple scenes/seasons and independent cloud masks, confirm evaluator and original CUDA parity, report compute/parameter counts, and perform controlled training and evaluation with untouched test data.

Full 256×256 forward-only checks on the same validation sample succeeded on GPU (job 13405) for the official pretrained A1 (6,943,884 parameters) and the proposed C=48 model with [1,2,8,2,1] blocks (8,400,917 parameters). Outputs were finite with the expected 13-band shape; this is not a CUDA-kernel parity check or model-quality comparison. Details are in `outputs/mirror_pilot/full_patch_forward.json`.

The full C=48, [1,2,8,2,1] CRAFT configuration also completed one 256×256 real-data training step and one validation forward pass on the 24 GB MIG slice (job 13406; `configs/mirror_full_model_smoke.yaml`). This verifies a minimal full-configuration backward pass in that allocation, not sustained training stability or research effectiveness.
