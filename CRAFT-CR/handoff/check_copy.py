#!/usr/bin/env python3
"""Confirm that a copied project is complete and reads only its own files."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_phase4  # noqa: E402  (redirects sample paths to this copy)
import os  # noqa: E402

import yaml  # noqa: E402
from craft_cr import phase2b_data  # noqa: E402
from craft_cr.experiment import make_model  # noqa: E402

ROOT = run_phase4.ROOT
os.chdir(ROOT)
with open("configs/phase4_v1/C2_seed123.yaml") as handle:
    config = yaml.safe_load(handle)
paths = {split: config[split + "_manifest"] for split in ("train", "val", "test")}
inventory = config.get("prior_use_inventory")
phase2b_data.verify_manifest_freeze(paths, config["manifest_freeze"], inventory)
parts = phase2b_data.validate_manifests(paths, config["expected_counts"], prior_use_inventory=inventory)
checked = 0
for rows in parts.values():
    for row in rows:
        path = Path(row["path"])
        if ROOT.parent not in path.parents:
            raise SystemExit("STOP: sample still points outside this copy: {}".format(path))
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit("STOP: checksum mismatch: {}".format(path))
        checked += 1
for name in ("A1", "B", "C1", "C2", "C3"):
    with open("configs/phase4_v1/{}_seed123.yaml".format(name)) as handle:
        model = make_model(yaml.safe_load(handle))
    print("{}: model builds, {:.2f}M parameters".format(name, sum(p.numel() for p in model.parameters()) / 1e6))
print("COPY_OK: {} samples verified inside {}".format(checked, ROOT.parent))
