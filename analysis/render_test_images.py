#!/usr/bin/env python3
"""Render held-out test inputs, ground truth and the five Phase 4 model outputs.

Reads the verified /home checkpoints and the frozen test manifest. Writes only to
~/CRAFT-CR-results/test_images. Each model's per-image MAE must match the saved
final test results before its images are used.
"""
import csv
import os
import shutil
import sys
from pathlib import Path

PROJECT = Path("/scratch") / os.environ["USER"] / "CRAFT-CR"
sys.path.insert(0, str(PROJECT / "src"))
os.chdir(PROJECT)

import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from craft_cr.experiment import forward_model, make_loader, make_model, to_device
from craft_cr.train import load_checkpoint

RESULTS = Path.home() / "CRAFT-CR-results"
OUT = RESULTS / "test_images"
MODELS = ("A1", "B", "C1", "C2", "C3")
RGB = [3, 2, 1]  # B04, B03, B02 under the project's band order (unverified)
SIZE, GAP, LABEL, HEADER = 256, 6, 30, 40


def main():
    if (OUT / "COMPLETE").exists():
        print("Images already rendered.")
        return
    inputs, preds, scores = {}, {}, {}
    for model_name in MODELS:
        checkpoint = RESULTS / "phase4_v1/outputs" / f"{model_name}_seed42" / "best.pt"
        config = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
        device = torch.device(config["device"])
        model = make_model(config).to(device)
        load_checkpoint(checkpoint, model)
        model.eval()
        with open(RESULTS / "phase4_v1/final_test/test" / f"{model_name}.csv", newline="") as handle:
            saved = {row["sample_id"]: float(row["mae"]) for row in csv.DictReader(handle)}
        preds[model_name], scores[model_name] = {}, {}
        worst = 0.0
        with torch.no_grad():
            for batch in make_loader(config, "test"):
                moved = to_device(batch, device)
                pred, _ = forward_model(model, moved)
                for i, sample in enumerate(batch["sample_id"]):
                    valid = moved["valid_mask"][i, 0].bool()
                    mae = (pred[i] - moved["s2_clear"][i]).abs()[:, valid].mean().item()
                    worst = max(worst, abs(mae - saved[sample]))
                    scores[model_name][sample] = mae
                    preds[model_name][sample] = pred[i, RGB].float().cpu().numpy()
                    if sample not in inputs:
                        inputs[sample] = {
                            "scene": batch["roi"][i],
                            "sar": batch["s1_sar"][i, 0].numpy().copy(),
                            "cloudy": batch["s2_cloudy"][i, RGB].numpy().copy(),
                            "truth": batch["s2_clear"][i, RGB].numpy().copy(),
                        }
        count = len(scores[model_name])
        print(f"{model_name}: {count} images, largest MAE difference from saved test {worst:.2e}", flush=True)
        if count != 128 or worst > 1e-4:
            raise SystemExit(f"STOP: {model_name} does not reproduce the saved test results")
        del model
        torch.cuda.empty_cache()

    font_path = font_manager.findfont("DejaVu Sans")
    font = ImageFont.truetype(font_path, 18)
    head_font = ImageFont.truetype(font_path, 24)
    columns = ["SAR (VV)", "Cloudy input", "Ground truth", *MODELS]
    names = ["1_sar_vv", "2_cloudy_input", "3_ground_truth"] + [f"{4 + i}_{m}" for i, m in enumerate(MODELS)]
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)

    scenes = sorted({item["scene"] for item in inputs.values()})
    for scene in scenes:
        samples = sorted(s for s, item in inputs.items() if item["scene"] == scene)
        width = len(columns) * SIZE + (len(columns) - 1) * GAP
        sheet = Image.new("RGB", (width, HEADER + len(samples) * (LABEL + SIZE)), "white")
        draw = ImageDraw.Draw(sheet)
        for col, title in enumerate(columns):
            draw.text((col * (SIZE + GAP) + 8, 6), title, fill="black", font=head_font)
        scene_dir = scene.replace(":", "_")
        for row, sample in enumerate(samples):
            item = inputs[sample]
            scale = max(0.2, float(np.percentile(item["truth"], 99)))

            def colour(array, scale=scale):
                pixels = np.clip(array / scale, 0, 1).transpose(1, 2, 0)
                return Image.fromarray((pixels * 255).round().astype(np.uint8))

            sar = Image.fromarray((np.clip(item["sar"] / 2, 0, 1) * 255).round().astype(np.uint8)).convert("RGB")
            tiles = [sar, colour(item["cloudy"]), colour(item["truth"])]
            tiles += [colour(preds[m][sample]) for m in MODELS]
            folder = OUT / "individual" / scene_dir / sample.replace(":", "_")
            folder.mkdir(parents=True, exist_ok=True)
            y = HEADER + row * (LABEL + SIZE)
            errors = "   ".join(f"{m} {scores[m][sample]:.4f}" for m in MODELS)
            draw.text((8, y + 4), f"{sample}     MAE:   {errors}", fill="black", font=font)
            for col, (tile, name) in enumerate(zip(tiles, names)):
                tile.save(folder / f"{name}.png")
                sheet.paste(tile, (col * (SIZE + GAP), y + LABEL))
        sheet.save(OUT / "sheets" / f"test_{scene_dir}.jpg", quality=92)
        print(f"sheet written for {scene}: {len(samples)} images", flush=True)

    (OUT / "README.txt").write_text(
        "Held-out test images, Phase 4, seed 42, best validation checkpoint per model.\n"
        "Colour panels use bands B04, B03, B02 (band order unverified).\n"
        "Within one image row all colour panels share one brightness scale, set from the ground truth\n"
        "(99th percentile, at least 0.2 reflectance). Brighter pixels, often cloud, show as white.\n"
        "SAR panel: first radar channel (VV by loader convention), normalised grey scale.\n"
        "MAE values use all 13 bands, not only the three shown.\n"
    )
    shutil.copy2(OUT / "README.txt", OUT / "individual" / "README.txt")
    shutil.make_archive(str(OUT / "individual_png"), "zip", OUT / "individual")
    (OUT / "COMPLETE").write_text("ok\n")
    print("RENDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
