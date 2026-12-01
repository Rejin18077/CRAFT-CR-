# Seasonal pilot — preliminary validation only

64 training and 16 validation center crops from selected scenes, 4 seasons, 10 epochs, seed 42. No official test data were used. Original georeferencing and independent cloud masks are absent. Values are a subset-only engineering comparison and do not establish a general improvement.

| Model | Parameters | Val MAE | PSNR (dB) | SAM (degrees) | SSIM | Median GPU inference (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 6,943,884 | 0.0499 | 26.12 | 15.22 | 0.731 | 25.6 |
| B | 6,599,954 | 0.0644 | 24.32 | 18.54 | 0.693 | 52.7 |
| C1 | 8,400,917 | 0.0599 | 24.81 | 17.39 | 0.725 | 53.3 |
| C2 | 8,400,917 | 0.0588 | 24.76 | 17.91 | 0.716 | 53.4 |
| C3 | 8,400,917 | 0.0573 | 25.08 | 17.64 | 0.718 | 53.3 |
| C7_SAM | 8,400,917 | 0.0584 | 24.98 | 17.04 | 0.704 | 53.7 |

## Dataset-author evaluator

The following directly uses the evaluator linked on the dataset page, on the same 16 validation crops. It does not establish benchmark comparability.

| Model | MAE | PSNR (dB) | SAM (degrees) | SSIM |
|---|---:|---:|---:|---:|
| A1 | 0.0499 | 26.12 | 15.40 | 0.727 |
| B | 0.0644 | 24.32 | 18.68 | 0.689 |
| C1 | 0.0599 | 24.81 | 17.42 | 0.719 |
| C2 | 0.0588 | 24.76 | 18.00 | 0.710 |
| C3 | 0.0573 | 25.08 | 17.74 | 0.713 |
| C7_SAM | 0.0584 | 24.98 | 17.41 | 0.699 |

MAE/PSNR/SAM/SSIM are per-image means over 16 validation crops. SSIM uses valid windows; official evaluator parity remains unverified. Median latency is batch-1 FP32, 64×64, on a 24 GB NVIDIA RTX PRO 6000 MIG slice after warmup. MACs/FLOPs and cloud-only metrics were not measured. All models, including A1, are trained from scratch with AdamW (learning rate 1e-4) and the same training budget; each checkpoint is selected by held-out validation L1. Model capacity differs. The loss ablation C7_SAM adds a SAM term; other models use L1.

Training curves: outputs/seasonal_pilot/validation_curves.png
Per-season MAE: outputs/seasonal_pilot/by_season.csv

Data mirror: https://huggingface.co/datasets/Hermanni/sen12mscr at revision 67cc2d43724a15167c050dd3060ede0e52d71e55. Scene membership was checked against the author loader; four validation scenes were reserved from its training list. See data/seasonal_pilot/provenance.json and outputs/seasonal_pilot/data_audit.json for the selection, sample hashes and limitations.
Author evaluator: https://github.com/PatrickTUM/UnCRtainTS/blob/5e1f1b58e993645e765b64e10b6e9c7ff828b36f/model/src/learning/metrics.py. Optical clipping and [0,1] scaling match its default loader; SAR uses the ATT-CR loader convention, which differs from UnCRtainTS defaults. The official held-out validation and test splits remain untouched.

C3 visual diagnostics: outputs/seasonal_pilot/diagnostics_C3.png
Uncalibrated map means: outputs/seasonal_pilot/diagnostic_scores.csv
Visibility, reliability and fusion-gate values are learned proxies; they do not demonstrate reconstruction quality.
