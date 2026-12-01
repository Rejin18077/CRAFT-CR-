# Larger C3 pilot — data and training

This is an exploratory subset experiment, not the full benchmark. It adds up to 16 sampled 256×256 patches each from four author-training scenes for training and four new author-training scenes for validation, with four seasons represented in each. It also reuses the earlier 64 training patches. Training and evaluation use the center 64×64 pixels, batch size 1, 10 epochs, seed 42 and L1 loss. The 4 validation scenes select checkpoints, so those results are not an untouched test. The official validation and test scenes are not downloaded for this pilot. Scene IDs differ between splits, but geographic independence is not verified.

The full C3 architecture is initialized with `checkpoints/c3_pilot_best.pt`. This is fine-tuning with a new AdamW optimizer, not an exact resume of the original training state. Optional preservation remains off. The configuration, starting checkpoint hash and manifest hash are recorded. This procedure does not show whether training from scratch or a different model would perform better.

The pinned mirror lacks original CRS, alignment, nodata masks, verified optical band order and SAR units. Shape, finite-value and checksum checks do not establish those properties. `scripts/audit_original_geotiffs.py` can compare six prior example patches with matching original TIFFs after download, but no matching original TIFFs are currently available. More complete original-data verification and geographically independent testing remain needed before scientific claims. The [original dataset page](https://patricktum.github.io/cloud_removal/sen12mscr/) describes downloads; the mirror is https://huggingface.co/datasets/Hermanni/sen12mscr.

## Prepare and audit data

The dataset download is safe to rerun; completed scene receipts and hashes are checked. Individual NPZ files are decoded into `data/larger_pilot`, and the existing pilot files are used read-only from the sibling project. A per-scene Parquet row group may be substantially larger than the saved samples. Network access is needed for preparation only.

```bash
cd /scratch/rithwik.agarwal.ug24/CRAFT-CR-Proposed
../CRAFT-CR/.venv/bin/python -u scripts/prepare_larger_pilot.py
../CRAFT-CR/.venv/bin/python -u scripts/audit_larger_pilot.py
```

## User-run foreground training

```bash
srun --partition=rtx --account=general --qos=general \
  --gres=gpu:1g.24gb:1 --cpus-per-task=2 --mem=12G \
  --time=02:00:00 ./scripts/larger_pilot_foreground.sh
```

This command audits, trains, and evaluates in the current terminal; it does not submit a background job. It prints progress every 32 training crops, each epoch, and each eight evaluation crops. The script refuses to start a new run in a nonempty output folder. Evaluation of the initial and selected checkpoints is on the same selection scenes and saves images and per-band statistics. Budget roughly 20–60 minutes of GPU time as an unmeasured planning estimate, plus queue time; the 2-hour limit is a precaution, not a measured runtime.

For interruption only, resume the same run with a foreground `srun` allocation and the same manifest, seed, crop size, and output, using `scripts/train.py --resume outputs/larger_pilot/last.pt`. The `--epochs` argument is the total target epoch count. Do not use `--init-weights` when resuming. After a resume, run evaluation separately; the wrapper is for a new run and deliberately refuses to overwrite.
