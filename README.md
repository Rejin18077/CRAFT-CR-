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
