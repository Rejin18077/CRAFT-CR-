#!/bin/bash
# Usage: submit_run.sh MODEL SEED CHUNKS     e.g.  submit_run.sh C2 123 4
# Submits CHUNKS chained 4-hour jobs; each resumes where the previous one stopped.
set -euo pipefail
if [ $# -ne 3 ]; then echo "usage: $0 MODEL SEED CHUNKS"; exit 1; fi
MODEL=$1; SEED=$2; CHUNKS=$3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONFIG=configs/phase4_v1/${MODEL}_seed${SEED}.yaml
if [ ! -f "$ROOT/$CONFIG" ]; then echo "STOP: no config $CONFIG"; exit 1; fi
if squeue -u "$USER" -h -o %j | grep -qx "p4_${MODEL}_s${SEED}"; then
  echo "STOP: jobs for $MODEL seed $SEED are already queued"; exit 1
fi
mkdir -p "$HOME/CRAFT-CR-results/slurm"
previous=""
for i in $(seq 1 "$CHUNKS"); do
  job=$(sbatch --parsable ${previous:+--dependency=afterany:$previous} \
        --job-name="p4_${MODEL}_s${SEED}" --chdir="$ROOT" "$ROOT/handoff/phase4_courses.sbatch" "$CONFIG")
  echo "$MODEL seed $SEED chunk $i: job $job"
  previous=$job
done
