"""Dependency-free experiment contract, shared by preparation and tests."""
import json
from pathlib import Path

SPLITS = {
    "train": [f"{i:04d}" for i in range(1, 201)],
    "validation": [f"{i:04d}" for i in range(801, 826)],
    "test": [f"{i:04d}" for i in range(826, 851)],
}


def load_config(path="configs/progress.json"):
    cfg = json.loads(Path(path).read_text())
    if cfg["scale"] != 2:
        raise ValueError("This implementation supports 2x only.")
    for key in ("train_patch", "eval_patch", "patches_per_image", "batch_size", "epochs"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["border"] < 0 or cfg["eval_patch"] * 2 - 2 * cfg["border"] < 11:
        raise ValueError("Evaluation crop is too small for 11x11 SSIM")
    if cfg["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")
    if not cfg["models"] or set(cfg["models"]) - {"srcnn", "residual2", "residual4"}:
        raise ValueError("Unknown or empty model list")
    return cfg


def aligned_box(x, y, size, scale=2):
    return (scale*x, scale*y, scale*(x+size), scale*(y+size))


def pair_paths(root, split, image_id):
    partition = "train" if split == "train" else "valid"
    root = Path(root)
    return (root / f"DIV2K_{partition}_LR_bicubic" / "X2" / f"{image_id}x2.png",
            root / f"DIV2K_{partition}_HR" / f"{image_id}.png")
