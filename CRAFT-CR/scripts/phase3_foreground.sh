#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
run_id="$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID:-manual}"
out="outputs/phase3_smoke/$run_id"
mkdir -p outputs/phase3_smoke
mkdir "$out" || exit 1
printf 'Phase 3 short GPU checks; output: %s\n' "$out"
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi > "$out/gpu_environment.txt" 2>&1; else printf 'nvidia-smi unavailable\n' > "$out/gpu_environment.txt"; fi
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u scripts/phase3_gpu_smoke.py --output "$out/smoke" --device cuda --updates 2
smoke_status=$?
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u scripts/phase3_cuda_parity.py --output "$out/native_cuda_parity.json"
parity_status=$?
printf 'Results: %s\n' "$out"
if [ "$smoke_status" -ne 0 ] || [ "$parity_status" -ne 0 ]; then exit 1; fi
