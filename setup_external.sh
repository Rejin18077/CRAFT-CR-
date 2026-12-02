#!/bin/bash
# Fetch the third-party code this project uses, at the exact commits we ran.
# It is not committed here: none of these repositories ships a licence file.
set -euo pipefail
cd "$(dirname "$0")/CRAFT-CR"
mkdir -p external && cd external
fetch() {
  [ -d "$1" ] && { echo "$1 already present"; return; }
  git init -q "$1"
  git -C "$1" remote add origin "$2"
  git -C "$1" fetch -q --depth 1 origin "$3"
  git -C "$1" checkout -q FETCH_HEAD
  echo "$1 at $(git -C "$1" rev-parse --short HEAD)"
}
fetch ATT-CR https://github.com/wuyang2691/ATT-CR.git 677bac805e20d6f067826b4df030dfbda477dc06
fetch CR-former https://github.com/wuyang2691/CR-former.git 99a145b3f954601369a367a745f132c98f802a0c
fetch UnCRtainTS https://github.com/PatrickTUM/UnCRtainTS.git 5e1f1b58e993645e765b64e10b6e9c7ff828b36f
