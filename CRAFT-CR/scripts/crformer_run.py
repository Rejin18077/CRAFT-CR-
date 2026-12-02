#!/usr/bin/env python3
"""Train and evaluate a CR-former-L baseline with the Phase 4 pipeline.

Existing project files are not edited: the model factory is extended at run time.
The published network is used unchanged, with 13 input and output channels.
It is optical only, so SAR is ignored.
"""
import argparse
import csv
import hashlib
import importlib.util
import math
import sys
import types
from pathlib import Path

import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import craft_cr.experiment as experiment  # noqa: E402

ARCH = ROOT / "external/CR-former/basicsr/models/archs/CR_Former_Net.py"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_arch(expected_sha256):
    """Run exactly the bytes that were checksummed, never the repository's shipped .pyc files."""
    source = ARCH.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"CR-former architecture file does not match the pinned checksum: {digest}")
    module = types.ModuleType("crformer_arch")
    module.__file__ = str(ARCH)
    exec(compile(source, str(ARCH), "exec"), module.__dict__)
    return module


class CRFormerBaseline(nn.Module):
    def __init__(self, config):
        super().__init__()
        network = load_arch(config["crformer_arch_sha256"])
        self.model = network.CR_former(**config["network_g"])

    def forward(self, optical, sar):
        return self.model(optical), {}


original_make_model = experiment.make_model


def make_model(config):
    if config["model"] == "CRFL":
        return CRFormerBaseline(config)
    return original_make_model(config)


experiment.make_model = make_model  # must happen before the project scripts are loaded


def read(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    train = load_module("phase4_train", ROOT / "scripts/train.py")
    evaluate = load_module("phase4_evaluate", ROOT / "scripts/evaluate.py")

    out = Path(config["output_dir"])
    history = out / "history.csv"
    if not history.exists() or len(read(history)) < config["epochs"]:
        last = out / "last.pt"
        parameters = sum(p.numel() for p in make_model(config).parameters())
        print(f"CR-former-L parameters: {parameters / 1e6:.4f}M", flush=True)
        train.run(config, str(last) if last.exists() else None)

    recorded = min(float(row["val_l1"]) for row in read(history))
    checkpoint = str(out / "best.pt")
    for split in ("val", "test"):
        target = out / f"{split}_metrics.csv"
        if not target.exists():
            evaluate.run(checkpoint, split)
        rows = read(target)
        if len(rows) != config["expected_counts"][split]:
            raise SystemExit(f"STOP: {split} has {len(rows)} rows")
        means = {k: math.fsum(float(r[k]) for r in rows) / len(rows)
                 for k in ("mae", "rmse", "psnr", "sam_degrees", "ssim", "input_mae")}
        print(split.upper(), " ".join(f"{k}={v:.4f}" for k, v in means.items()), flush=True)
        if split == "val" and abs(means["mae"] - recorded) > 1e-4:
            raise SystemExit("STOP: validation does not reproduce training; test set not opened")
    print("CRFORMER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
