#!/bin/bash
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/home/%u/CRAFT-CR-results/slurm/%x_%j.out
# One 4-hour chunk. Starts or resumes the run named by the config passed as argument 1.
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -u handoff/run_phase4.py --config "$1"
