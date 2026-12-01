#!/bin/bash
#SBATCH --job-name=c3-final-diagnostics
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --open-mode=append
#SBATCH --output=outputs/c3_followup/progress.log
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
PYTHON=/scratch/rithwik.agarwal.ug24/CRAFT-CR/.venv/bin/python
export OMP_NUM_THREADS=2
printf '\n=== Final C3 diagnostics, including unchanged-input comparison ===\n'
"$PYTHON" -u scripts/evaluate_c3.py --checkpoint checkpoints/c3_pilot_best.pt --out outputs/c3_followup/saved_pilot --gallery
for seed in 123 2024; do
  "$PYTHON" -u scripts/evaluate_c3.py --checkpoint "outputs/c3_followup/seed_${seed}/best.pt" --out "outputs/c3_followup/seed_${seed}_eval" --gallery
done
"$PYTHON" -u scripts/summarize_followup.py
printf '\n=== Final C3 report and diagnostics complete ===\n'
