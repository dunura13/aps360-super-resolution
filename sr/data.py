import io
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def tensor(array):
    return torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).float() / 255


class PatchDataset(Dataset):
    def __init__(self, path, augment=False):
        with np.load(path, allow_pickle=False) as data:
            self.lr, self.hr, self.ids = data["lr"], data["hr"], data["ids"]
        self.augment = augment

    def __len__(self):
        return len(self.lr)

    def __getitem__(self, index):
        lr, hr = tensor(self.lr[index]), tensor(self.hr[index])
        if self.augment:
            k = random.randrange(4)
            lr, hr = torch.rot90(lr, k, (1, 2)), torch.rot90(hr, k, (1, 2))
            if random.random() < 0.5:
                lr, hr = lr.flip(2), hr.flip(2)
        return lr, hr, str(self.ids[index])


def degrade(lr, condition, seed, sigma=5/255, quality=60):
    """CPU CHW RGB tensor -> CPU tensor; same image/seed for every model."""
    if condition == "clean":
        return lr.clone()
    if condition == "noise":
        generator = torch.Generator().manual_seed(seed)
        return (lr + sigma * torch.randn(lr.shape, generator=generator)).clamp(0, 1)
    if condition == "jpeg":
        pixels = (lr.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=quality, subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return tensor(decoded.convert("RGB"))
    raise ValueError(condition)
