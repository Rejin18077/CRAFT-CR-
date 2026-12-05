"""Comparison experiments; shared proposed-model components live next door."""
from pathlib import Path

_shared = Path(__file__).resolve().parents[3] / 'CRAFT-CR-Proposed' / 'src' / 'craft_cr'
if not _shared.is_dir():
    raise ImportError(f'Shared CRAFT-CR components are missing: {_shared}')
__path__.append(str(_shared))
