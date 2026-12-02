#!/bin/bash
#SBATCH --job-name=p4_CRFL_cpu
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --cpus-per-task=32
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/home/%u/CRAFT-CR-results/slurm/crformer_cpu_%j.out
# CPU-only. Resumes from last.pt after a timeout or preemption, then evaluates validation and test.
set -euo pipefail
cd "/scratch/$USER/CRAFT-CR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -u scripts/crformer_run.py --config configs/phase4_v1/CRFL_cpu_seed42.yaml
# Keep a copy outside temporary storage.
mkdir -p "$HOME/CRAFT-CR-results/phase4_v1/outputs/CRFL_cpu_seed42" "$HOME/CRAFT-CR-results/phase4_v1/crformer_code"
rsync -a outputs/phase4_v1/CRFL_cpu_seed42/ "$HOME/CRAFT-CR-results/phase4_v1/outputs/CRFL_cpu_seed42/"
cp scripts/crformer_run.py scripts/crformer_train_cpu.sbatch configs/phase4_v1/CRFL_cpu_seed42.yaml \
   external/CR-former/basicsr/models/archs/CR_Former_Net.py "$HOME/CRAFT-CR-results/phase4_v1/crformer_code/"
echo "CRFORMER_BACKUP_DONE"
