"""Plot validation reconstructions and training curves from saved checkpoints."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sr.data import PatchDataset, degrade
from sr.models import bicubic, build_model


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def show(ax, x, title):
    ax.imshow(x.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/progress")
    parser.add_argument("--data", default="data/prepared")
    args = parser.parse_args()
    root = Path(args.run)
    if not (root / "COMPLETE.json").exists():
        raise RuntimeError("Missing COMPLETE.json in the run directory")
    cfg = json.loads((root / "config.json").read_text())
    assets = root / "figures"
    assets.mkdir(exist_ok=True)
    data = PatchDataset(Path(args.data) / "validation.npz")
    training = PatchDataset(Path(args.data) / "train.npz")
    lr, hr, image_id = training[0]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.7))
    show(axes[0], lr, f"Training {image_id}: LR 48×48")
    show(axes[1], bicubic(lr[None])[0], "Bicubic 96×96")
    show(axes[2], hr, "Aligned target 96×96")
    save(fig, assets, "training_pair")
    models = {}
    for name in cfg["models"]:
        models[name] = build_model(name).eval()
        ckpt = torch.load(root / name / "best.pt", map_location="cpu", weights_only=False)
        models[name].load_state_dict(ckpt["model"])
    summary = read_csv(root / "summary.csv")
    clean = [r for r in summary if r["condition"] == "clean"]
    best_name = max((r for r in clean if r["model"] != "bicubic"), key=lambda r: float(r["psnr"]))["model"]
    base = {r["id"]: r for r in read_csv(root / "bicubic_clean.csv")}
    results = read_csv(root / f"{best_name}_clean.csv")
    deltas = sorted(((float(r["psnr"])-float(base[r["id"]]["psnr"]), r["id"]) for r in results))
    # Prespecified selection rule: smallest, median, and largest improvement.
    selected = [deltas[0], deltas[len(deltas)//2], deltas[-1]]
    fig, axes = plt.subplots(3, len(models)+2, figsize=(12, 7))
    for row, (delta, image_id) in enumerate(selected):
        index = list(data.ids).index(image_id)
        lr, hr, _ = data[index]
        show(axes[row, 0], hr, f"{image_id}: HR target")
        show(axes[row, 1], bicubic(lr[None])[0], "Bicubic")
        for column, (name, model) in enumerate(models.items(), start=2):
            show(axes[row, column], model(lr[None])[0], name)
        axes[row, 0].set_ylabel(f"ΔPSNR {delta:+.3f} dB")
    fig.suptitle(f"Validation examples selected by {best_name} improvement: lowest / median / highest", fontsize=11)
    save(fig, assets, "validation_comparison")
    image_id = selected[0][1]
    lr, hr, _ = data[list(data.ids).index(image_id)]
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for row, condition in enumerate(("clean", "noise", "jpeg")):
        damaged = degrade(lr, condition, cfg["seed"]+int(image_id), cfg["noise_sigma"], cfg["jpeg_quality"])
        show(axes[row, 0], damaged, f"{condition}: LR")
        show(axes[row, 1], bicubic(damaged[None])[0], "Bicubic")
        show(axes[row, 2], models[best_name](damaged[None])[0], best_name)
        show(axes[row, 3], hr, "HR target")
    fig.suptitle(f"Robustness illustration: validation {image_id}")
    save(fig, assets, "robustness_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for name in models:
        history = read_csv(root / name / "history.csv")
        epochs = [int(r["epoch"]) for r in history]
        axes[0].plot(epochs, [float(r["train_mse"]) for r in history], label=name)
        axes[1].plot(epochs, [float(r["validation_psnr"]) for r in history], label=name)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Training RGB MSE (log scale)")
    axes[1].set_ylabel("Validation RGB PSNR (dB)")
    axes[1].axhline(float(next(r for r in clean if r["model"] == "bicubic")["psnr"]), color="black", linestyle="--", label="bicubic")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    save(fig, assets, "learning_curves")
    print(f"Saved plots to {assets}")


if __name__ == "__main__":
    main()
