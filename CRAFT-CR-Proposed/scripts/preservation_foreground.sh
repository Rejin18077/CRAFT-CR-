#!/bin/bash
# User starts this interactively in an existing allocation or via srun.
# Inference only: no training, sbatch, or background process.
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
printf 'Comparing preservation OFF vs ON using the same saved checkpoints. No training.\n'
../CRAFT-CR/.venv/bin/python -u scripts/compare_preservation.py --device cuda "$@"
