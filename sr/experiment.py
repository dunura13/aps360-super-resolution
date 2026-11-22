"""Train on fixed training images; select and compare checkpoints on validation only."""
import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PatchDataset, degrade
from .metrics import score
from .models import bicubic, build_model
from .protocol import load_config


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def get_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def evaluate(model, dataset, device, cfg, condition="clean", timing=False):
    if model is not None:
        model.eval()
    predict = bicubic if model is None else model
    if timing:
        sample = dataset[0][0].unsqueeze(0).to(device)
        for _ in range(5):
            predict(sample)
        sync(device)
    rows = []
    for index in range(len(dataset)):
        lr, hr, image_id = dataset[index]
        lr = degrade(lr, condition, cfg["seed"]+int(image_id), cfg["noise_sigma"], cfg["jpeg_quality"])
        x = lr.unsqueeze(0).to(device)
        sync(device)
        start = time.perf_counter()
        prediction = predict(x)[0]
        sync(device)
        elapsed = (time.perf_counter()-start)*1000
        row = {"id": image_id, "condition": condition, **score(prediction, hr, cfg["border"])}
        if timing:
            row["milliseconds"] = elapsed
        rows.append(row)
    return rows


def average(rows, key):
    return float(np.mean([r[key] for r in rows]))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(name, training, validation, device, cfg, root, resume):
    seed_all(cfg["seed"])
    folder = root / name
    folder.mkdir(exist_ok=True)
    model = build_model(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loader = DataLoader(training, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    start_epoch, best, history = 0, -float("inf"), []
    if resume and (folder / "last.pt").exists():
        checkpoint = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if checkpoint["config"] != cfg:
            raise ValueError("Resume requires the original configuration; use a new run for changed settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        # Optimizer state tensors must follow model parameters onto the accelerator.
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and key != "step":
                    state[key] = value.to(device)
        start_epoch, best, history = checkpoint["epoch"], checkpoint["best_psnr"], checkpoint["history"]
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    for epoch in range(start_epoch, cfg["epochs"]):
        begin = time.perf_counter()
        model.train()
        loss_sum, count = 0.0, 0
        for lr, hr, _ in loader:
            lr, hr = lr.to(device), hr.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(lr), hr)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {name} epoch {epoch+1}")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(lr)
            count += len(lr)
        rows = evaluate(model, validation, device, cfg)
        psnr = average(rows, "psnr")
        improved = psnr > best
        best = max(best, psnr)
        history.append({"epoch": epoch+1, "train_mse": loss_sum/count, "validation_psnr": psnr,
                        "validation_ssim": average(rows, "ssim"), "seconds": time.perf_counter()-begin})
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "name": name,
                 "config": cfg, "epoch": epoch+1, "best_psnr": best, "history": history,
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
        save_checkpoint(folder / "last.pt", state)
        if improved:
            save_checkpoint(folder / "best.pt", state)
        write_csv(folder / "history.csv", history)
        print(name, history[-1], flush=True)
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint["epoch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/progress.json")
    parser.add_argument("--data", default="data/prepared")
    parser.add_argument("--out", default="runs/progress")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "config.json").exists() and not args.resume:
        raise FileExistsError("Run already exists. Use --resume or a new --out directory.")
    if args.resume and (root / "config.json").exists():
        if json.loads((root / "config.json").read_text()) != cfg:
            raise ValueError("Configuration differs from existing run")
    prepared = Path(args.data)
    manifest = json.loads((prepared / "manifest.json").read_text())
    for key in ("seed", "train_patch", "eval_patch", "patches_per_image", "scale"):
        if manifest["config"][key] != cfg[key]:
            raise ValueError(f"Prepared data/config mismatch: {key}")
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    (root / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    device = get_device(args.device)
    torch.set_num_threads(4)
    environment = {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
                   "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   "determinism": "Seeds fixed; accelerator/library differences can change numerical results"}
    (root / "environment.json").write_text(json.dumps(environment, indent=2))
    (root / "requirements-lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    sources = list(Path("sr").glob("*.py")) + list(Path("scripts").glob("*.py"))
    (root / "source_hashes.json").write_text(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2))
    training = PatchDataset(prepared / "train.npz", augment=True)
    validation = PatchDataset(prepared / "validation.npz")
    summary = []
    for name in ["bicubic"] + cfg["models"]:
        model, best_epoch = (None, None) if name == "bicubic" else train(name, training, validation, device, cfg, root, args.resume)
        for condition in ("clean", "noise", "jpeg"):
            rows = evaluate(model, validation, device, cfg, condition, timing=True)
            write_csv(root / f"{name}_{condition}.csv", rows)
            summary.append({"model": name, "condition": condition, "split": "validation", "n": len(rows),
                            "psnr": average(rows, "psnr"), "ssim": average(rows, "ssim"),
                            "mean_ms": average(rows, "milliseconds"),
                            "parameters": 0 if model is None else sum(p.numel() for p in model.parameters()),
                            "best_epoch": best_epoch})
            write_csv(root / "summary.csv", summary)
        print(summary[-3:], flush=True)
    (root / "COMPLETE.json").write_text(json.dumps({"status": "validation experiments complete", "final_test_evaluated": False}))


if __name__ == "__main__":
    main()
