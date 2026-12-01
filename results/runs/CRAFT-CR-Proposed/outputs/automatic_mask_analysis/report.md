# Exploratory automatic-mask comparison

Saved C3 weights; no training. s2cloudless scores are unverified estimates, not cloud ground truth. User masks are unverified and selected for debugging. Thresholds are sensitivity choices, not validated probabilities. The score crop uses [96:160,96:160]; original CRS and registration remain unverified. Cohorts have been inspected and are not a fresh test set; crops within scenes are dependent.

See `region_summary.csv` for equally weighted mean per-crop MAE (only crops with at least one pixel in the region); `per_sample_region.csv` for pixels and per-crop results; `coverage.csv`, `manual_agreement.csv`, `overlays/` and `examples/` for diagnostics. Regions and crop populations change with thresholds, so comparisons across thresholds can reflect selection changes. MAE uses normalized 13-band data and references only for evaluation. The same checkpoints are used for preservation off/on; this is not training with preservation.
