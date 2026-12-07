"""Prespecified final comparison and data partition."""
import hashlib
import json
from pathlib import Path

from .protocol import SPLITS

FINAL_SPLITS = {
    "train": [f"{index:04d}" for index in range(1, 801)],
    "validation": SPLITS["validation"],
    "test": SPLITS["test"],
}
CONDITIONS = ("clean", "noise", "jpeg")
MODELS = ("clean", "mixed", "conditioned")
METHODS = ("bicubic", *MODELS)


def read_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg["train_patch"] < 8 or 2 * cfg["eval_patch"] - 2 * cfg["border"] < 11:
        raise ValueError("Crops are too small for degradation or scoring")
    if min(cfg[key] for key in ("patches_per_image", "batch_size", "epochs", "learning_rate")) <= 0:
        raise ValueError("Training settings must be positive")
    noise_low, noise_high = cfg["training_noise_std_255"]
    jpeg_low, jpeg_high = cfg["training_jpeg_quality"]
    if not 0 < noise_low <= 255 * cfg["noise_sigma"] <= noise_high:
        raise ValueError("Expected positive training noise range containing the evaluation level")
    if not 1 <= jpeg_low <= cfg["jpeg_quality"] <= jpeg_high < 100:
        raise ValueError("Expected JPEG quality range containing the evaluation level and excluding 100")
    return cfg


def encode_level(condition, sigma, quality):
    """One scalar per LR pixel: 0 clean, positive noise, negative JPEG."""
    if condition == "noise":
        return 10 * sigma
    if condition == "jpeg":
        return -(100 - quality) / 100
    if condition == "clean":
        return 0.0
    raise ValueError(condition)


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
