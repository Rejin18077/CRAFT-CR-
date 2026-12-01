#!/bin/bash
# Run directly inside an existing allocation or with the documented srun command.
# This script does not submit jobs and does not train a model.
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
printf 'Starting C3 worse-case review (inference only, no training).\n'
../CRAFT-CR/.venv/bin/python -u scripts/review_worse_cases.py --device cuda
printf 'Review complete: reports/worse_case_review.md\n'
