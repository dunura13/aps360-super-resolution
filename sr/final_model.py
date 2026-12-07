"""Matched residual models and a signed map of supplied degradation severity."""
import random

import torch
from torch import nn
from torch.utils.data import Dataset

from .data import degrade
from .final_protocol import CONDITIONS, encode_level
from .models import ResidualSR, bicubic


class LevelResidualSR(ResidualSR):
    def __init__(self):
        super().__init__(blocks=4)
        self.head = nn.Conv2d(4, 32, 3, padding=1)

    def forward(self, rgb, levels):
        plane = levels.reshape(-1, 1, 1, 1).expand(-1, 1, *rgb.shape[-2:])
        features = self.head(torch.cat((rgb, plane), dim=1))
        return bicubic(rgb) + self.up(self.body(features))


class TrainingPatches(Dataset):
    def __init__(self, patches, cfg, mixed):
        self.patches = patches
        self.cfg = cfg
        self.mixed = mixed
        self.epoch = 0

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        lr, hr, _ = self.patches[index]
        if not self.mixed:
            return lr, hr, 0.0

        seed = self.cfg["seed"] + self.epoch * len(self) + index
        rng = random.Random(seed)
        condition = rng.choice(CONDITIONS)
        sigma = rng.uniform(*self.cfg["training_noise_std_255"]) / 255
        quality = rng.randint(*self.cfg["training_jpeg_quality"])
        return degrade(lr, condition, seed, sigma, quality), hr, encode_level(condition, sigma, quality)


def inputs(dataset, condition, cfg):
    sigma, quality = cfg["noise_sigma"], cfg["jpeg_quality"]
    level = encode_level(condition, sigma, quality)
    for index, (lr, hr, image_id) in enumerate(dataset):
        seed = cfg["seed"] + (int(image_id) if image_id.isdecimal() else 10_000 + index)
        yield image_id, degrade(lr, condition, seed, sigma, quality), hr, level


def model_inputs(method, lr, level, device):
    x = lr.unsqueeze(0).to(device)
    return x, x.new_tensor([level if method == "conditioned" else 0.0])
