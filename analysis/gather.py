"""Read-only: collect saved Phase 4 results as JSON for the check-in deck."""
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path("/scratch") / os.environ["USER"] / "CRAFT-CR"
RESULTS = Path.home() / "CRAFT-CR-results/phase4_v1"
MODELS = ("A1", "B", "C1", "C2", "C3")
METRICS = ("mae", "rmse", "psnr", "sam_degrees", "ssim", "input_mae")


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def mean(rows, key):
    return math.fsum(float(r[key]) for r in rows) / len(rows)


out = {"models": {}, "constant": {}}
for model in MODELS:
    entry = {}
    for split, folder in (("val", "val_preflight"), ("test", "test")):
        rows = read(RESULTS / "final_test" / folder / f"{model}.csv")
        groups = defaultdict(list)
        for row in rows:
            groups[row["roi"]].append(row)
        entry[split] = {"n": len(rows), "all": {k: mean(rows, k) for k in METRICS},
                        "scenes": {s: {k: mean(g, k) for k in METRICS} for s, g in sorted(groups.items())}}
    history = read(RESULTS / "outputs" / f"{model}_seed42" / "history.csv")
    entry["history"] = {"train": [float(r["train_l1"]) for r in history], "val": [float(r["val_l1"]) for r in history]}
    out["models"][model] = entry


def targets(split):
    base = PROJECT / "data/phase2b_prepared"
    for row in read(base / f"{split}_manifest.csv"):
        path = Path(row["path"])
        with np.load(path if path.is_absolute() else base / path, allow_pickle=False) as data:
            yield np.clip(np.nan_to_num(data["target"].astype(np.float32)), 0, 10000) / 10000


constant = np.median(np.concatenate([t[:, ::4, ::4].reshape(13, -1) for t in targets("train")], axis=1), axis=1)[:, None, None]
for split in ("val", "test"):
    fixed, flat = [], []
    for target in targets(split):
        fixed.append(np.abs(constant - target).mean())
        flat.append(np.abs(np.median(target.reshape(13, -1), axis=1)[:, None, None] - target).mean())
    out["constant"][split] = {"fixed_image": float(np.mean(fixed)), "flat_true_colour": float(np.mean(flat))}
print(json.dumps(out))
