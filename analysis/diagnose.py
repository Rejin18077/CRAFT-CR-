"""Read-only check: how do the saved test errors compare with trivial baselines?"""
import csv
import os
from pathlib import Path

import numpy as np

PROJECT = Path("/scratch") / os.environ["USER"] / "CRAFT-CR"
SAVED = Path.home() / "CRAFT-CR-results/phase4_v1/final_test/test"
MODELS = ("A1", "B", "C1", "C2", "C3")


def rows(split):
    base = PROJECT / "data/phase2b_prepared"
    for row in csv.DictReader(open(base / f"{split}_manifest.csv", newline="")):
        path = Path(row["path"])
        yield row["sample_id"], path if path.is_absolute() else base / path


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return [np.clip(np.nan_to_num(data[k].astype(np.float32)), 0, 10000) / 10000 for k in ("cloudy", "target")]


# Thick cloud heuristic: visible bands bright AND far above the clear image.
def thick(cloudy, target):
    c, t = cloudy[1:4].mean(0), target[1:4].mean(0)
    return (c > 0.3) & (c - t > 0.15)


# Constant image built from training ground truth only (4x subsampled pixels).
train_pixels, train_thick = [], []
for _, path in rows("train"):
    cloudy, target = load(path)
    train_pixels.append(target[:, ::4, ::4].reshape(13, -1))
    train_thick.append(thick(cloudy, target).mean())
constant = np.median(np.concatenate(train_pixels, axis=1), axis=1)[:, None, None]

saved = {m: {r["sample_id"]: float(r["mae"]) for r in csv.DictReader(open(SAVED / f"{m}.csv", newline=""))} for m in MODELS}
table = []
for sample, path in rows("test"):
    cloudy, target = load(path)
    mask = thick(cloudy, target)
    flat = np.median(target.reshape(13, -1), axis=1)[:, None, None]
    entry = {
        "thick": float(mask.mean()),
        "input": float(np.abs(cloudy - target).mean()),
        "train_constant": float(np.abs(constant - target).mean()),
        "flat_true_colour": float(np.abs(flat - target).mean()),
        "truth_mean": float(target.mean()),
    }
    for size in (8, 32):
        c, h, w = target.shape
        small = target.reshape(c, h // size, size, w // size, size).mean((2, 4))
        blurred = np.repeat(np.repeat(small, size, 1), size, 2)
        entry[f"truth_blur{size}"] = float(np.abs(blurred - target).mean())
    entry.update({m: saved[m][sample] for m in MODELS})
    table.append(entry)

keys = ["input", "train_constant", "flat_true_colour", "truth_blur32", "truth_blur8", *MODELS]
print("test images", len(table), "| mean ground-truth reflectance", round(np.mean([e["truth_mean"] for e in table]), 4))
print("thick-cloud pixel share: train %.3f test %.3f" % (np.mean(train_thick), np.mean([e["thick"] for e in table])))
print("\nMEAN MAE over all test images")
for key in keys:
    print(f"  {key:18s} {np.mean([e[key] for e in table]):.4f}")
print("\nimages (of 128) where the model beats the training constant")
for m in MODELS:
    print(f"  {m}: {sum(e[m] < e['train_constant'] for e in table)}   beats cloudy input: {sum(e[m] < e['input'] for e in table)}")
print("\nby thick-cloud share")
for low, high in ((0, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01)):
    group = [e for e in table if low <= e["thick"] < high]
    if group:
        print(f"  {low:.1f}-{min(high,1):.1f} n={len(group):3d} " + " ".join(f"{k}={np.mean([e[k] for e in group]):.4f}" for k in ("input", "train_constant", *MODELS)))
