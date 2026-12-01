#!/bin/bash
#SBATCH --job-name=craft-c3-followup
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
#SBATCH --output=outputs/c3_followup/progress.log
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
PYTHON=/scratch/rithwik.agarwal.ug24/CRAFT-CR/.venv/bin/python
export OMP_NUM_THREADS=2
printf '\n=== Evaluating the saved C3 pilot checkpoint ===\n'
"$PYTHON" -u scripts/evaluate_c3.py --checkpoint checkpoints/c3_pilot_best.pt --out outputs/c3_followup/saved_pilot --gallery
for seed in 123 2024; do
  printf '\n=== C3 from scratch: seed %s, 10 epochs ===\n' "$seed"
  "$PYTHON" -u scripts/train.py --manifest data/training_manifest.csv --output "outputs/c3_followup/seed_${seed}" --device cuda --epochs 10 --crop-size 64 --seed "$seed"
  printf '\n=== Evaluating seed %s ===\n' "$seed"
  "$PYTHON" -u scripts/evaluate_c3.py --checkpoint "outputs/c3_followup/seed_${seed}/best.pt" --out "outputs/c3_followup/seed_${seed}_eval" --gallery
done
"$PYTHON" -u scripts/summarize_followup.py
printf '\n=== C3 analysis and repeat training complete ===\n'
