#!/usr/bin/env python3
"""Train (or resume) one Phase 4 run from a copied project, then evaluate val and test.

Project files are not edited. Two things change at run time: sample paths in the
frozen manifests are redirected to this copy, and every saved checkpoint is also
copied to $HOME.
"""
import argparse
import csv
import importlib.util
import math
import os
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PREFIX = "/scratch/rithwik.agarwal.ug24/"
sys.path.insert(0, str(ROOT / "src"))
import craft_cr.phase2b_data as phase2b_data  # noqa: E402

_read_manifest = phase2b_data.read_manifest


def read_manifest(path, split):
    rows = _read_manifest(path, split)
    for row in rows:
        if row["path"].startswith(SOURCE_PREFIX):
            row["path"] = str(ROOT.parent / row["path"][len(SOURCE_PREFIX):])
    return rows


phase2b_data.read_manifest = read_manifest


def load_script(name):
    spec = importlib.util.spec_from_file_location("phase4_" + name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mirror(out, names=None):
    target = Path.home() / "CRAFT-CR-results/phase4_v1/outputs" / out.name
    target.mkdir(parents=True, exist_ok=True)
    for source in out.iterdir():
        if source.is_file() and source.suffix != ".tmp" and (names is None or source.name in names):
            shutil.copy2(source, target / source.name)


def after_save(path):
    mirror(path.parent, {path.name, "history.csv", "config.json", "provenance.json"})


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    # The extra-seed configs were saved as drafts; running them is a deliberate choice.
    config["experiment_ready"] = True
    train = load_script("train")
    evaluate = load_script("evaluate")
    save = train.save_checkpoint

    def save_and_copy(path, *positional, **named):
        save(path, *positional, **named)
        after_save(Path(path))

    train.save_checkpoint = save_and_copy

    out = Path(config["output_dir"])
    last = out / "last.pt"
    finished = last.exists() and \
        torch.load(last, map_location="cpu", weights_only=False)["epoch"] + 1 >= config["epochs"]
    if not finished:
        train.run(config, str(last) if last.exists() else None)

    recorded = min(float(row["val_l1"]) for row in read(out / "history.csv"))
    for split in ("val", "test"):
        target = out / (split + "_metrics.csv")
        if not target.exists():
            evaluate.run(str(out / "best.pt"), split)
        rows = read(target)
        if len(rows) != config["expected_counts"][split]:
            raise SystemExit("STOP: {} has {} rows".format(split, len(rows)))
        means = {key: math.fsum(float(row[key]) for row in rows) / len(rows)
                 for key in ("mae", "rmse", "psnr", "sam_degrees", "ssim", "input_mae")}
        print(split.upper(), " ".join("{}={:.4f}".format(k, v) for k, v in means.items()), flush=True)
        if split == "val" and abs(means["mae"] - recorded) > 1e-4:
            raise SystemExit("STOP: validation does not reproduce training; test set not opened")
    mirror(out)
    print("PHASE4_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
