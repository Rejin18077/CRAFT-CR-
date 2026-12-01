#!/bin/bash
# Copy what training needs into your own scratch, keep the code in your home, then verify.
set -euo pipefail
SRC=/scratch/rithwik.agarwal.ug24
DEST=${DEST:-/scratch/$USER}
for folder in CRAFT-CR CRAFT-CR-Proposed; do
  if [ -e "$DEST/$folder" ]; then echo "STOP: $DEST/$folder already exists; nothing copied"; exit 1; fi
done
mkdir -p "$DEST"
echo "Copying about 9 GB (this takes several minutes)..."
cd "$SRC"
tar --exclude=__pycache__ -cf - \
  CRAFT-CR/.venv CRAFT-CR/src CRAFT-CR/scripts CRAFT-CR/configs CRAFT-CR/external CRAFT-CR/handoff \
  CRAFT-CR/data/phase2b_prepared CRAFT-CR/data/phase2b_draft CRAFT-CR/data/seasonal_pilot \
  CRAFT-CR-Proposed/src CRAFT-CR-Proposed/data/larger_pilot | tar -xf - -C "$DEST"
CODE="$HOME/CRAFT-CR-results/code"
mkdir -p "$CODE/CRAFT-CR" "$CODE/CRAFT-CR-Proposed"
cp -r "$DEST"/CRAFT-CR/{src,scripts,configs,handoff} "$CODE/CRAFT-CR/"
cp -r "$DEST"/CRAFT-CR-Proposed/src "$CODE/CRAFT-CR-Proposed/"
cd "$DEST/CRAFT-CR"
.venv/bin/python handoff/check_copy.py
