# Data and prerequisites

The repository stores manifests, dataset receipts and audit reports; it does **not** include the full source imagery, trained model checkpoints or upstream baseline repositories. Historical paths in configurations and reports may refer to the original computing environment and need to be adjusted.

## Source data

The experiments use Sentinel-1 SAR and Sentinel-2 optical data from SEN12MS-CR and pilot subsets. See the [dataset project](https://patricktum.github.io/cloud_removal/sen12mscr/), the [dataset report](../CRAFT-CR/reports/phase2b_dataset_report.md) and the [real-data pilot report](../CRAFT-CR/reports/real_data_pilot.md). Check the source terms and verify scene identities, split membership, registration and geographic independence before making benchmark claims.

## Preparing a manifest

From `CRAFT-CR/`, the data preparation script accepts the dataset root and a verified ROI split file:

```bash
python scripts/prepare_data.py --root /path/to/extracted --roi-splits /path/to/verified_rois.csv --output manifests/sen12ms.csv
```

The comparison [project guide](../CRAFT-CR/PROJECT_GUIDE.md) describes the expected columns, normalization and limitations. The proposed [project guide](../CRAFT-CR-Proposed/PROJECT_GUIDE.md) describes its separate NPZ manifest. Providing files alone does not validate split provenance or image alignment.

## External code and checkpoints

`bash setup_external.sh` from the repository root fetches pinned versions of ATT-CR, CR-former and UnCRtainTS into `CRAFT-CR/external/`. It requires network access; inspect upstream terms before use. Model weights and datasets must be obtained separately. Certain tests and analyses depend on those artifacts.
