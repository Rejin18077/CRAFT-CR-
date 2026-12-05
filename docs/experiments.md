# Experiments and interpretation

The [run index](../results/RUNS.md) is the starting point for model names, metrics, job records and unfinished runs. It distinguishes the full-resolution seed-42 study from earlier pilots and follow-up studies.

## Follow the evidence

- [Full project report](../CRAFT-CR/reports/CRAFT_CR_complete_project_report.md): methodology, findings and limitations.
- [Final test records](../results/final_test/) and [phase 4 records](../results/phase4_v1/): saved evaluation outputs.
- [Run histories and logs](../results/runs/): configs and provenance for pilots and other experiments.
- [Gate analysis](../results/gate_check/summary.txt): observed behavior of the trained C2 gate.
- [Dataset report](../CRAFT-CR/reports/phase2b_dataset_report.md): dataset selection and audit context.

The seed-42 results use 512 training triplets and four test scenes. They are a limited research study rather than an official full-dataset benchmark. Historical pilots use different data or crop sizes, so their metrics should not be compared directly with that study. Upstream parity, geographic independence and independent cloud-mask evaluation have documented limits; consult the underlying reports before drawing conclusions.

Reproducing training or evaluation requires the data and, where applicable, checkpoints and upstream code. See [data and prerequisites](data-and-prerequisites.md).
