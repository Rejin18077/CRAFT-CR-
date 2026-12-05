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
