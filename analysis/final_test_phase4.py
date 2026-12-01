#!/usr/bin/env python3
"""One-time held-out test evaluation for the five Phase 4 seed-42 models.

Order of operations:
  1. Guards: no Phase 4 job active, all models have 20 contiguous epochs, and
     each best.pt matches its verified /home backup.
  2. Preflight: re-score each best.pt on validation and require it to match the
     validation L1 recorded during training. Any failure stops before test.
  3. Test: evaluate each best.pt once on the 128 reserved images.
  4. Summary: overall and per-scene metrics, saved to /home.

A preempted job continues from the models it has not finished.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

MODELS = ("A1", "B", "C1", "C2", "C3")
METRICS = ("mae", "rmse", "psnr", "sam_degrees", "ssim", "input_mae")
EXPECTED = {"val": 128, "test": 128}
TOLERANCE = 1e-4

USER = os.environ.get("USER", "")
PROJECT = Path("/scratch") / USER / "CRAFT-CR"
HOME_RESULTS = Path.home() / "CRAFT-CR-results" / "phase4_v1"
FINAL = HOME_RESULTS / "final_test"


def stop(message):
    print(f"STOP: {message}", flush=True)
    raise SystemExit(1)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def history(model):
    path = PROJECT / "outputs/phase4_v1" / f"{model}_seed42" / "history.csv"
    if not path.is_file():
        stop(f"{model} has no training history")
    rows = read_csv(path)
    if len(rows) != 20:
        stop(f"{model} has {len(rows)} of 20 epochs")
    for index, row in enumerate(rows):
        if int(row["epoch"]) != index or int(row["global_step"]) != 256 * (index + 1):
            stop(f"{model} history is not contiguous at row {index}")
    return rows


def backup_hash(model):
    folder = HOME_RESULTS / "outputs" / f"{model}_seed42"
    sums = folder / "SHA256SUMS"
    if not sums.is_file():
        stop(f"{model} has no verified /home backup")
    recorded = {}
    for line in sums.read_text().splitlines():
        value, name = line.split(maxsplit=1)
        recorded[name.lstrip("*")] = value
    if "best.pt" not in recorded:
        stop(f"{model} backup does not record best.pt")
    if sha256(folder / "best.pt") != recorded["best.pt"]:
        stop(f"{model} /home best.pt failed its checksum")
    return recorded["best.pt"]


def guard():
    import torch

    output = subprocess.run(
        ["squeue", "-h", "-u", USER, "-o", "%j"], check=True, capture_output=True, text=True
    ).stdout.split()
    active = [name for name in output if name.startswith(("p4_", "home_save_"))]
    if active:
        stop(f"Phase 4 jobs are still active: {', '.join(sorted(active))}")

    info = {}
    for model in MODELS:
        rows = history(model)
        best_index = min(range(20), key=lambda i: float(rows[i]["val_l1"]))
        best_path = PROJECT / "outputs/phase4_v1" / f"{model}_seed42" / "best.pt"
        if not best_path.is_file():
            stop(f"{model} has no best.pt")
        digest = sha256(best_path)
        if digest != backup_hash(model):
            stop(f"{model} scratch best.pt differs from its /home backup")
        saved_epoch = int(torch.load(best_path, map_location="cpu", weights_only=False)["epoch"])
        if saved_epoch not in (best_index, best_index + 1):
            stop(f"{model} best.pt is from epoch {saved_epoch}, expected index {best_index}")
        info[model] = {
            "best_epoch": best_index + 1,
            "recorded_val_l1": float(rows[best_index]["val_l1"]),
            "best_pt_sha256": digest,
            "checkpoint": str(best_path),
        }
    return info


def manifest_ids(split):
    rows = read_csv(PROJECT / "data/phase2b_prepared" / f"{split}_manifest.csv")
    return {row["sample_id"] for row in rows}


def check_rows(rows, model, split):
    ids = [row["sample_id"] for row in rows]
    if len(ids) != EXPECTED[split] or len(set(ids)) != len(ids):
        stop(f"{model} {split}: expected {EXPECTED[split]} unique samples, found {len(set(ids))}")
    if set(ids) != manifest_ids(split):
        stop(f"{model} {split}: sample IDs differ from the frozen manifest")
    if any(row["model"] != model for row in rows):
        stop(f"{model} {split}: results name a different model")
    if not all(math.isfinite(float(row["mae"])) for row in rows):
        stop(f"{model} {split}: non-finite MAE")


def evaluate(model, split, checkpoint, target):
    if target.is_file():
        rows = read_csv(target)
        check_rows(rows, model, split)
        print(f"{model} {split}: already evaluated", flush=True)
        return rows
    subprocess.run(
        [sys.executable, "-u", "scripts/evaluate.py", "--checkpoint", checkpoint, "--split", split],
        cwd=PROJECT, check=True, stdin=subprocess.DEVNULL,
    )
    source = PROJECT / "outputs/phase4_v1" / f"{model}_seed42" / f"{split}_metrics.csv"
    rows = read_csv(source)
    check_rows(rows, model, split)
    temp = target.with_suffix(".tmp")
    shutil.copy2(source, temp)
    temp.replace(target)
    return rows


def mean(rows, key):
    values = [float(row[key]) for row in rows]
    return math.fsum(values) / len(values)


def summarize(final, info):
    results = []
    for model in MODELS:
        rows = read_csv(final / "test" / f"{model}.csv")
        groups = defaultdict(list)
        for row in rows:
            groups[row["roi"]].append(row)
        for scope, members in [("all", rows)] + sorted(groups.items()):
            entry = {"model": model, "scope": scope, "samples": len(members)}
            entry.update({key: mean(members, key) for key in METRICS})
            entry["best_epoch"] = info[model]["best_epoch"]
            entry["recorded_val_l1"] = info[model]["recorded_val_l1"]
            results.append(entry)
    fields = ["model", "scope", "samples", *METRICS, "best_epoch", "recorded_val_l1"]
    with open(final / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    (final / "summary.json").write_text(json.dumps(results, indent=2))
    overall = sorted((r for r in results if r["scope"] == "all"), key=lambda r: r["mae"])
    print("\nHELD-OUT TEST, 128 images, mean per image (lower MAE is better)")
    for row in overall:
        print(
            f"{row['model']:>3} MAE={row['mae']:.4f} RMSE={row['rmse']:.4f} PSNR={row['psnr']:.2f} "
            f"SAM={row['sam_degrees']:.2f} SSIM={row['ssim']:.4f} input_MAE={row['input_mae']:.4f}",
            flush=True,
        )
    return results


def self_test():
    with tempfile.TemporaryDirectory() as folder:
        final = Path(folder)
        (final / "test").mkdir()
        info = {}
        for offset, model in enumerate(MODELS):
            info[model] = {"best_epoch": 1, "recorded_val_l1": 0.05}
            fields = ["sample_id", "roi", "model", *METRICS]
            with open(final / "test" / f"{model}.csv", "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for i in range(8):
                    row = {key: 0.1 + offset / 100 + i / 1000 for key in METRICS}
                    row.update(sample_id=f"s{i}", roi="spring:1" if i < 4 else "fall:2", model=model)
                    writer.writerow(row)
        results = summarize(final, info)
        check = next(r for r in results if r["model"] == "A1" and r["scope"] == "spring:1")
        if abs(check["mae"] - 0.1015) > 1e-9 or len(results) != 15:
            stop("summary self-test failed")
    print("SELF_TEST_OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-guard", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.check_guard:
        guard()
        print("GUARD_PASSED")
        return None

    if (FINAL / "COMPLETE").exists():
        print("Final test already complete; nothing to do.")
        return None
    info = guard()
    (FINAL / "val_preflight").mkdir(parents=True, exist_ok=True)
    (FINAL / "test").mkdir(parents=True, exist_ok=True)

    started = FINAL / "TEST_STARTED.json"
    if started.exists() and json.loads(started.read_text())["checkpoints"] != info:
        stop("checkpoints changed after the test set was opened")

    preflight = {}
    for model in MODELS:
        rows = evaluate(model, "val", info[model]["checkpoint"], FINAL / "val_preflight" / f"{model}.csv")
        measured = mean(rows, "mae")
        recorded = info[model]["recorded_val_l1"]
        preflight[model] = {"measured_val_mae": measured, "recorded_val_l1": recorded}
        print(f"{model} preflight: measured={measured:.6f} recorded={recorded:.6f}", flush=True)
        if abs(measured - recorded) > TOLERANCE:
            stop(f"{model} validation does not reproduce training; test set not opened")
    (FINAL / "val_preflight.json").write_text(json.dumps(preflight, indent=2))

    if not started.exists():
        started.write_text(json.dumps({
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "checkpoints": info,
        }, indent=2))
    for model in MODELS:
        evaluate(model, "test", info[model]["checkpoint"], FINAL / "test" / f"{model}.csv")
    summarize(FINAL, info)
    (FINAL / "COMPLETE").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    print("FINAL_TEST_COMPLETE", flush=True)
    return None


if __name__ == "__main__":
    main()
