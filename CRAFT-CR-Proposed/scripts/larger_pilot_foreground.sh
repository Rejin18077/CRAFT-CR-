#!/bin/bash
# Launched interactively with srun. No sbatch or background processes.
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
PY=../CRAFT-CR/.venv/bin/python
export MPLCONFIGDIR=/tmp/craft-cr-mpl
export OMP_NUM_THREADS=2
printf 'Auditing local dataset before training.\n'
"$PY" -u scripts/audit_larger_pilot.py
printf 'Fine-tuning full C3 from the saved pilot weights with a new optimizer; preservation is off.\n'
"$PY" -u scripts/train.py --manifest data/larger_pilot/manifest.csv --output outputs/larger_pilot --device cuda --epochs 10 --crop-size 64 --seed 42 --init-weights checkpoints/c3_pilot_best.pt
printf 'Evaluating the selected checkpoint on the same validation scenes used for checkpoint selection.\n'
"$PY" -u scripts/evaluate_c3.py --checkpoint outputs/larger_pilot/best.pt --manifest data/larger_pilot/validation_manifest.csv --out outputs/larger_pilot/validation --device cuda --gallery
printf 'Evaluating the original pilot checkpoint on the same selection scenes for context.\n'
"$PY" -u scripts/evaluate_c3.py --checkpoint checkpoints/c3_pilot_best.pt --manifest data/larger_pilot/validation_manifest.csv --out outputs/larger_pilot/initial_validation --device cuda --gallery
printf 'Finished. Validation selected the checkpoint; it is not an untouched test.\n'
