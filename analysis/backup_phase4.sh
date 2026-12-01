#!/bin/bash
# Copy completed Phase 4 runs from /scratch to /home and verify them by checksum.
# Never modifies or deletes anything in /scratch.
set -euo pipefail

S="/scratch/$USER/CRAFT-CR"
D="$HOME/CRAFT-CR-results/phase4_v1"
FILES=(best.pt last.pt history.csv config.json provenance.json)

mkdir -p "$D/outputs" "$D/logs" "$D/configs"
say() { echo "$(date -Is) $*" | tee -a "$D/backup.log"; }

rsync -a "$S/configs/phase4_v1/" "$D/configs/"
rsync -a "$S"/logs/*_seed42_*.log "$D/logs/"

for m in A1 B C1 C2 C3; do
  src="$S/outputs/phase4_v1/${m}_seed42"
  dst="$D/outputs/${m}_seed42"
  tmp="$D/outputs/.${m}_seed42.tmp"

  if [ ! -f "$src/history.csv" ]; then say "$m: no results yet, skipped"; continue; fi
  n=$(( $(wc -l < "$src/history.csv") - 1 ))
  if [ "$n" -ne 20 ]; then say "$m: $n of 20 epochs, skipped"; continue; fi
  if squeue -h -u "$USER" -t RUNNING -o %j | grep -Eqx "p4_${m}(_resume|_backup)?"; then
    say "$m: job still running, skipped"; continue
  fi
  for f in "${FILES[@]}"; do test -f "$src/$f"; done

  rsync -a "$src/" "$tmp/"
  (cd "$src" && sha256sum "${FILES[@]}") > "$tmp/SHA256SUMS"
  (cd "$tmp" && sha256sum -c --quiet SHA256SUMS)

  if [ -d "$dst" ]; then
    if cmp -s "$tmp/SHA256SUMS" "$dst/SHA256SUMS"; then
      rm -rf "$tmp"; say "$m: already backed up, unchanged"; continue
    fi
    mv "$dst" "$dst.previous.$(date +%Y%m%dT%H%M%S)"
  fi
  mv "$tmp" "$dst"
  say "$m: backed up and verified"
done
