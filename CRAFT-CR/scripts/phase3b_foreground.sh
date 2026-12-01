#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
id="$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID:-manual}"
printf 'Phase 3B results: outputs/phase3b/%s\n' "$id"
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u scripts/phase3b_foreground.py --output "outputs/phase3b/$id" --steps 4
