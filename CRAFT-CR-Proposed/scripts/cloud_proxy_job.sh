#!/bin/bash
#SBATCH --job-name=c3-cloud-proxy
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --open-mode=append
#SBATCH --output=outputs/c3_followup/progress.log
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
export OMP_NUM_THREADS=2
printf '\n=== Independent cloud detector: provisional scores only ===\n'
.venv-cloud/bin/python -u scripts/cloud_proxy.py
printf '=== Provisional cloud detector scores complete; no masks treated as ground truth ===\n'
