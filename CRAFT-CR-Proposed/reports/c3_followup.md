# C3 follow-up: preliminary analysis

The saved pilot checkpoint was selected on 16 validation crops. The new-scene holdout contains 32 crops from four additional author-training scene IDs and was not used for checkpoint selection. Original test and validation splits remain untouched. Both cohorts use 64×64 center crops. Geographic independence, CRS, registration, sensor format, and nodata were not independently verified; scene membership and finite array values were checked. This is not an official benchmark.

| C3 model | Cohort | Samples / scenes | Input MAE ↓ | C3 MAE ↓ | Improved crops | PSNR (dB) ↑ | SAM (degrees) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Saved C3 pilot (seed 42) | checkpoint_selection | 16 / 4 | 0.1239 | 0.0573 | 14 | 25.08 | 17.74 |
| Saved C3 pilot (seed 42) | new_scene_holdout | 32 / 4 | 0.0835 | 0.0416 | 26 | 25.93 | 12.34 |
| C3 repeat (seed 123) | checkpoint_selection | 16 / 4 | 0.1239 | 0.0622 | 13 | 23.96 | 18.45 |
| C3 repeat (seed 123) | new_scene_holdout | 32 / 4 | 0.0835 | 0.0425 | 26 | 25.83 | 13.81 |
| C3 repeat (seed 2024) | checkpoint_selection | 16 / 4 | 0.1239 | 0.0586 | 14 | 24.80 | 17.62 |
| C3 repeat (seed 2024) | new_scene_holdout | 32 / 4 | 0.0835 | 0.0417 | 28 | 26.29 | 11.76 |

Across these three initializations, the mean of the three holdout MAEs is 0.0419; sample standard deviation across seeds is 0.0005. All three use the same small training scenes and holdout crops; this is not a confidence interval or evidence of broad generalization.

Largest average C3 band errors on the new-scene crops (normalized 0–1 range): B8A: 0.0716, B08: 0.0594, B07: 0.0552. These are descriptive, not evidence about underlying physical causes.

Across the new-scene crops, the mean per-crop pixel correlation between M and the independent detector score was 0.357. Both scores are unverified, values within scenes are correlated, and this is not cloud-detection accuracy or calibration.

Each repeat is trained from scratch on the same 64 training crops with 16 checkpoint-selection crops, ten epochs, AdamW learning rate 1e-4 and weight decay 1e-4; seeds are 123 and 2024. The seed-42 pilot checkpoint is preserved and was not retrained. Input MAE compares the unchanged cloudy input with the same clear reference; “improved crops” counts where C3 MAE is lower. Scores are averaged per crop; crops within a scene are correlated, so they must not be treated as 32 independent scenes. There is no model-selection decision or official-test claim.

## Cloud score inspection

The learned map M has no verified cloud-mask supervision and does not have a guaranteed interpretation as a cloud probability. If independent detector maps are available, their correlations with M are stored in the per-sample CSV. These are unverified proxy comparisons, not accuracy, recall, calibration, or proof of cloud detection. No cloud-region or clear-region metrics are reported. The optional preservation head remains off.

For each model, `per_sample.csv`, `summary.json`, and example PNGs are in `outputs/c3_followup/<model>/`. The imagery uses an RGB display stretch; numerical metrics use normalized 13-band values. SAR and optical data are read only as inputs; clear references are used solely for evaluation and figures.

The original dataset record describes CC BY 4.0: https://mediatum.ub.tum.de/1554803. The mirror is https://huggingface.co/datasets/Hermanni/sen12mscr, pinned to revision 67cc2d43724a15167c050dd3060ede0e52d71e55. Where used, the independent cloud detector is s2cloudless, CC BY-SA 4.0: https://github.com/sentinel-hub/sentinel2-cloud-detector.

The prior comparison project and external baselines are not copied into this folder. No claim is made about improvement against another architecture.
