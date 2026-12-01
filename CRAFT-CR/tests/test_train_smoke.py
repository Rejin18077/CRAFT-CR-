import math
import torch
from torch.utils.data import DataLoader
from craft_cr.data import SyntheticDataset
from craft_cr.models import CraftCR
from craft_cr.train import step

def test_step():
    torch.set_num_threads(1); model=CraftCR(channels=8); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    assert math.isfinite(step(model,next(iter(DataLoader(SyntheticDataset(size=8),batch_size=1))),optimizer))
