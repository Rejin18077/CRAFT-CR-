#!/bin/bash
#SBATCH --job-name=craft-pilot-diag
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=outputs/seasonal_pilot/diagnostics-%j.log
set -euo pipefail
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR
.venv/bin/python scripts/diagnose_seasonal_pilot.py
.venv/bin/python scripts/report_seasonal_pilot.py
