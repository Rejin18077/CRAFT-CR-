import importlib.util
from pathlib import Path

def test_common_frozen_protocol():
 root=Path(__file__).resolve().parents[1]
 spec=importlib.util.spec_from_file_location('phase3c',root/'scripts/validate_phase3c.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 mod.validate()
