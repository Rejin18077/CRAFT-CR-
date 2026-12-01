#!/bin/bash
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
printf 'Exploratory automatic-mask evaluation: three saved C3 checkpoints, inference only. No training.\n'
../CRAFT-CR/.venv/bin/python -u scripts/auto_mask_analysis.py evaluate --device cuda
