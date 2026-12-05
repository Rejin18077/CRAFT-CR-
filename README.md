# CRAFT-CR

CRAFT-CR is a research project exploring cloud removal from 13-band Sentinel-2 optical imagery with Sentinel-1 radar and gated fusion. It includes model implementations, dataset preparation, comparison baselines, experiments, and research records.

**Research status:** the reported experiments use a small subset and limited test scenes. They do not establish performance on the full SEN12MS-CR benchmark or prove that the learned gate selects radar under clouds.

## Explore the repository

| Path | What is inside |
| --- | --- |
| [`CRAFT-CR/`](CRAFT-CR/) | Comparison models, data pipeline, training, evaluation, configs and tests. |
| [`CRAFT-CR-Proposed/`](CRAFT-CR-Proposed/) | Proposed C3 model, shared components, experiments and tests. |
| [`results/`](results/) | Metrics, run histories, provenance and gate analysis. Start with the [run index](results/RUNS.md). |
| [`analysis/`](analysis/) | Analysis and visualization scripts. |
| [`docs/`](docs/) | Project handover, navigation and research notes. |
| [`presentation/`](presentation/) and [`video/`](video/) | Slide and video source files. |

Keep `CRAFT-CR` and `CRAFT-CR-Proposed` side by side: the comparison project imports shared components from the proposed project. See the [repository map](docs/repository-map.md).

## Set up

From the repository root, create an environment and install the comparison project dependencies. Select the appropriate PyTorch build for your CPU or GPU if the default installation is unsuitable.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r CRAFT-CR/requirements.txt
```

The proposed project also has its own [requirements](CRAFT-CR-Proposed/requirements.txt). To fetch the pinned third-party baseline repositories, run `bash setup_external.sh` from the repository root; it needs network access. External code is not included here.

## Run checks and prepare data

Run the proposed model's synthetic forward pass without a checkpoint or dataset:

```bash
cd CRAFT-CR-Proposed
python scripts/demo.py
python -m pytest -q
```

For the comparison project, run `cd CRAFT-CR && PYTHONPATH=src python -m pytest -q` from the repository root. Some tests require external code, original data or saved checkpoints and cannot pass without those artifacts. The dataset, model weights and upstream repositories are not included in this repository. See [data and prerequisites](docs/data-and-prerequisites.md) before training or evaluating.

## Selected results

The following results are from the seed-42 run with 512 training triplets, 20 epochs and four test scenes. MAE is lower-is-better; PSNR and SSIM are higher-is-better, and SAM is lower-is-better. These figures are not directly comparable with published full-dataset results.

| Model | Inputs | Validation MAE | Test MAE | Test PSNR | Test SAM | Test SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CR-Former-L, 13 bands | Optical | 0.0538 | 0.0540 | 23.75 | 14.48 | 0.565 |
| ATT-CR (A1) | Optical + radar | 0.0522 | 0.0433 | 25.36 | 9.74 | 0.786 |
| B | Optical + radar | 0.0376 | 0.0498 | 25.09 | 10.17 | 0.766 |
| C1 | Optical + radar | 0.0419 | 0.0434 | 25.34 | 10.71 | 0.771 |
| C2 | Optical + radar | 0.0372 | 0.0389 | 26.16 | 8.80 | 0.787 |
| C3 | Optical + radar | 0.0472 | 0.0389 | 26.29 | 8.99 | 0.774 |

The [run index](results/RUNS.md) records the source runs and additional caveats; see [experiments and interpretation](docs/experiments.md) for how to navigate the evidence.

## Gate analysis

The C2 gate was checked on 128 test images. Replacing radar with its per-image flat average changed test MAE from 0.0389 to 0.0393; the gate did not show the intended preference for radar under clouds. The [analysis script](analysis/gate_check.py) and [saved summaries](results/gate_check/) are provided, but reproducing this check requires the original checkpoints and data.

## Further reading

- [Comparison project guide](CRAFT-CR/PROJECT_GUIDE.md) and [proposed model guide](CRAFT-CR-Proposed/PROJECT_GUIDE.md): detailed historical workflows and research limitations.
- [Project handover](docs/CRAFT_CR_PROJECT_HANDOVER.md) and [complete project report](CRAFT-CR/reports/CRAFT_CR_complete_project_report.md).
- [Presentation and video notes](docs/presentation-and-video.md), including known missing slide assets.
- [Dataset and preparation details](docs/data-and-prerequisites.md) and [experiment records](docs/experiments.md).

The historical project guides describe earlier snapshots; consult the run index and reports for the status of each experiment.
