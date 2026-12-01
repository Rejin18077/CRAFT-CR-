#!/bin/bash
#SBATCH --job-name=craft-seasonal-pilot
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/seasonal_pilot/slurm-%j.log
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
.venv/bin/python scripts/run_seasonal_pilot.py
.venv/bin/python scripts/benchmark_seasonal_pilot.py
.venv/bin/python scripts/evaluate_seasonal_official.py
.venv/bin/python scripts/report_seasonal_pilot.py
