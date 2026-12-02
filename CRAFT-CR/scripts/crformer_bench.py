"""Time a few full-size CR-former-L training samples on CPU. Writes no checkpoints."""
import os, resource, sys, time
sys.path.insert(0, "scripts")
import torch, yaml
import crformer_run as run
from craft_cr.experiment import make_loader, forward_model
from craft_cr.train import compute_loss, seed_all

cfg = yaml.safe_load(open("configs/phase4_v1/CRFL_seed42.yaml"))
cfg["device"] = "cpu"
seed_all(42)
model = run.experiment.make_model(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
iterator = iter(make_loader(cfg, "train", shuffle=True))
batches = [next(iterator) for _ in range(4)]
allocated = int(os.environ["SLURM_CPUS_PER_TASK"])
for threads in (allocated, allocated // 2):
    torch.set_num_threads(threads)
    model.train()
    for i, batch in enumerate(batches):
        start = time.time()
        loss, _ = compute_loss(model, batch, {})
        (loss / 2).backward()
        if i % 2:
            opt.step(); opt.zero_grad(set_to_none=True)
        print(f"threads={threads} train sample {i}: {time.time() - start:.2f}s l1={loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        start = time.time(); forward_model(model, batches[0])
        print(f"threads={threads} validation sample: {time.time() - start:.2f}s", flush=True)
    print(f"peak memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.1f} GiB", flush=True)
print("BENCH_DONE")
