# CRAFT-CR

Cloud removal for 13-band Sentinel-2 images, using Sentinel-1 radar through gated fusion.

## Layout

| Folder | Contents |
|---|---|
| `CRAFT-CR/` | Training, data pipeline, baselines (ATT-CR, CR-Former-L), configs, tests |
| `CRAFT-CR-Proposed/` | Shared attention, blocks, losses and preprocessing, plus earlier C3 studies |
| `results/` | Training history, provenance and metrics for every reported run |
| `analysis/` | Final-test and image-rendering scripts |
| `results/RUNS.md`, `results/runs/` | List and records of every run, including pilots and logs |
| `presentation/`, `video/` | Source of the slides and of the animated video |
| `docs/` | Project handover and video script |

Keep the two project folders side by side: `CRAFT-CR` imports modules from `CRAFT-CR-Proposed`.

## Setup

```bash
bash setup_external.sh            # third-party code at the commits we used
cd CRAFT-CR
python -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m pytest -q
```

Images, model weights and third-party code are not stored here. Three tests need them and fail without them:
`test_common_frozen_protocol` (the 768 samples), and `test_saved_pilot_weights_load_strictly` and
`test_old_and_source_model_checkpoint_keys` (the C3 pilot weights).

## Results (seed 42, 512 training triplets, 20 epochs)

| Model | Inputs | Val MAE | Test MAE | PSNR | SAM | SSIM |
|---|---|---|---|---|---|---|
| CR-Former-L, 13 bands | optical | 0.0538 | 0.0540 | 23.75 | 14.48 | 0.565 |
| ATT-CR (A1) | optical + radar | 0.0522 | 0.0433 | 25.36 | 9.74 | 0.786 |
| B: two encoders, concatenated | optical + radar | 0.0376 | 0.0498 | 25.09 | 10.17 | 0.766 |
| C1: gate | optical + radar | 0.0419 | 0.0434 | 25.34 | 10.71 | 0.771 |
| **C2: gate + cloud score** | optical + radar | **0.0372** | **0.0389** | 26.16 | **8.80** | **0.787** |
| C3: gate + cloud score + reliability | optical + radar | 0.0472 | **0.0389** | **26.29** | 8.99 | 0.774 |

PSNR, SAM and SSIM are on the test set. Results are from one seed and four test scenes. The models were
trained from scratch on a small subset, so these numbers are not comparable with published SEN12MS-CR results.

## What the gate learned

We ran the trained C2 on all 128 test images (`analysis/gate_check.py`, results in `results/gate_check/`). The gate does not favour
radar under cloud, and replacing radar with its flat average changes test MAE only from 0.0389 to 0.0393. The gain of C2 therefore
cannot be attributed to the gate choosing radar.

## Third-party code

ATT-CR, CR-former and UnCRtainTS are fetched by `setup_external.sh` and are not redistributed here.
