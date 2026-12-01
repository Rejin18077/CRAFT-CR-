# Actual SEN12MS-CR mirror samples

![Eight training examples showing cloudy optical, two SAR channels and the reference optical image](figures/sen12mscr_actual_samples.png)

The contact sheet shows **actual local Phase 2B training samples**, not model predictions. It uses two patches from different scene IDs per season. Selection was deterministic: the first patch in each of the lexicographically first and last training scene groups for each season. This illustrates seasonal and scene variety but is not a random or statistically representative sample. All eight displayed patches were loaded from the frozen **training** manifest through the shared Phase 2B loader with augmentation disabled. The loader checks the frozen train/validation/test manifest metadata and hashes, but **no candidate-test image contents were loaded or visualized**. No model, checkpoint or training was used.

| Season | Training scene / patch IDs displayed |
|---|---|
| Spring | `spring:1` / `spring_1_p100`; `spring:9` / `spring_9_p100` |
| Summer | `summer:25` / `summer_25_p100`; `summer:7` / `summer_7_p100` |
| Fall | `fall:1` / `fall_1_p100`; `fall:3` / `fall_3_p100` |
| Winter | `winter:21` / `winter_21_p100`; `winter:8` / `winter_8_p100` |

The local Phase 2B training split has 512 patches from 16 scene IDs, 128 per season. Validation has 128 patches from 8 scene IDs, 32 per season. A **scene ID** groups patches by the mirror's season/scene identifier; a **patch** is one 256×256 sample within that group. Different scene IDs do not independently prove geographic separation, and a season label alone does not establish location or acquisition conditions.

## Array format and display

For each displayed NPZ file, the raw arrays are channel-first: SAR `(2, 256, 256)` as `float32`; cloudy optical `(13, 256, 256)` as `int16`; reference optical `(13, 256, 256)` as `int16`. The loader verifies each selected file's stored file and decoded-array checksums and expected shapes/dtypes before returning float32 tensors. Only these eight training image files were read for this figure.

The shared optical preprocessing clips raw values to `[0, 10000]` and divides by `10000`. Both cloudy and reference RGB panels use channels `[3, 2, 1]` in the project's zero-based source-loader convention and the **same linear display stretch**: normalized values `[0, 0.30]` map to black–full intensity, and values above 0.30 are clipped for display. No per-image auto-stretch is used. White regions may be saturated by this display choice and should not be interpreted as a quantitative cloud mask. This visualization stretch does not change data used for training.

The shared SAR preprocessing assumes the two raw channels correspond to VV and VH backscatter in dB, clips channel 1 to `[-25, 0]` and channel 2 to `[-35, 0]`, and maps each to `[0, 2]`. Both SAR columns display that normalized `[0, 2]` range as black–white without per-image auto-stretch. The VV/VH names in the figure are marked `*` because physical channel order and units in this mirror have not been independently confirmed. SAR brightness is not optical brightness.

## Observations and limitations

- `summer_25_p100` and `winter_21_p100` have large bright areas in their cloudy RGB panels. Many RGB channel values exceed the display ceiling: approximately 70% and 53% respectively, counting individual RGB channel values. This is display clipping, not a measurement of cloud coverage.
- `fall_1_p100` appears nearly clear in the displayed RGB input compared with several other patches. Visual appearance alone does not certify the absence of thin cloud or haze.
- `winter_8_p100` has a noticeably brighter, orange-toned reference than its cloudy input under the identical stretch; about 32.6% of reference RGB channel values reach the display ceiling, versus 0% in its cloudy input. This is worth further investigation using original acquisition metadata. It does not by itself establish corruption, a wrong pairing, cloud presence or a physical cause.
- `summer_25_p100` has dark curving SAR structures that visually resemble structures in the reference optical panel. That resemblance does **not** verify geometric registration or subpixel alignment.

The reference is the dataset's target image; its label does not independently certify every pixel as cloud-free. The data lack verified original CRS/transform, nodata flags, physical band-order evidence, SAR units and acquisition matching. Visual inspection cannot resolve those limitations. The images are from a mirror subset, not a claim of official benchmark equivalence.
