#!/bin/bash
#SBATCH --job-name=p4_CRFL
#SBATCH --partition=rtx
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/home/%u/CRAFT-CR-results/slurm/crformer_%j.out
# Resumes from last.pt if a previous job stopped, then evaluates validation and test.
set -euo pipefail
cd "/scratch/$USER/CRAFT-CR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
.venv/bin/python -u scripts/crformer_run.py --config configs/phase4_v1/CRFL_seed42.yaml
# Keep a copy outside temporary storage.
mkdir -p "$HOME/CRAFT-CR-results/phase4_v1/outputs/CRFL_seed42"
rsync -a outputs/phase4_v1/CRFL_seed42/ "$HOME/CRAFT-CR-results/phase4_v1/outputs/CRFL_seed42/"
mkdir -p "$HOME/CRAFT-CR-results/phase4_v1/crformer_code"
cp scripts/crformer_run.py scripts/crformer_train.sbatch configs/phase4_v1/CRFL_seed42.yaml \
   external/CR-former/basicsr/models/archs/CR_Former_Net.py "$HOME/CRAFT-CR-results/phase4_v1/crformer_code/"
echo "CRFORMER_BACKUP_DONE"
