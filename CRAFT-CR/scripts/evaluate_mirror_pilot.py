#!/usr/bin/env python3
"""Evaluate already-trained miniature pilot variants on its one validation sample."""
from pathlib import Path
from evaluate import run

for name in ('A1','B','C1','C2','C3'):
    checkpoint=Path('outputs/mirror_pilot')/f'{name}_seed42'/'best.pt'
    print(f'Validation only: {name}',flush=True)
    run(checkpoint,split='val')
