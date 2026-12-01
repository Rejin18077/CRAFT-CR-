# C3 preservation: exploratory inference-only comparison

Same saved weights for off/on; no retraining. The already-inspected crops are exploratory, not a fresh test set. Metrics are per-image means over normalized 13 bands. Neither cloud-mask accuracy nor clear-region preservation can be established without independently reviewed masks and original metadata.

| Seed | Cohort | Crops/scenes | Input MAE | Off MAE | On MAE | On lower than off |
|---|---|---:|---:|---:|---:|---:|
| seed123 | checkpoint_selection | 16/4 | 0.1239 | 0.0622 | 0.0697 | 5/16 |
| seed123 | new_scene_holdout | 32/4 | 0.0835 | 0.0425 | 0.0499 | 13/32 |
| seed2024 | checkpoint_selection | 16/4 | 0.1239 | 0.0586 | 0.0774 | 5/16 |
| seed2024 | new_scene_holdout | 32/4 | 0.0835 | 0.0417 | 0.0564 | 8/32 |
| seed42 | checkpoint_selection | 16/4 | 0.1239 | 0.0573 | 0.0712 | 4/16 |
| seed42 | new_scene_holdout | 32/4 | 0.0835 | 0.0416 | 0.0536 | 10/32 |

On/off uses the learned M score from the same checkpoint, which is not a calibrated cloud mask. Results do not validate M or show that a model trained with preservation would behave the same way. Cloud/clear-region metrics are NA unless independently reviewed masks are supplied. See `per_sample.csv` and `method.json` for full details.

Visual comparisons for the originally identified worse cases are saved under `images/`.
