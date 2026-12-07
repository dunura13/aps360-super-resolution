"""Figures for the frozen evaluation, with matched zooms and paired uncertainty."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .final_figures import save
from .final_model import inputs, model_inputs
from .final_protocol import write_json
from .models import bicubic

COLORS = {"bicubic": "#575b63", "clean": "#b76115", "mixed": "#267b62",
          "conditioned": "#345aac"}
LABELS = {"bicubic": "Bicubic", "clean": "Clean-trained", "mixed": "Mixed",
          "conditioned": "Conditioned"}
DATASETS = {"div2k_test": "Reserved DIV2K", "set14": "Set14"}
CONDITION_LABELS = {"noise": "Gaussian noise SD (out of 255)", "jpeg": "JPEG quality"}


def records(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def line_data(rows, split, condition, method):
    values = [row for row in rows if row["split"] == split and row["condition"] == condition
              and row["method"] == method and row["severity"].isdigit()]
    return sorted(values, key=lambda row: int(row["severity"]))


def severity_figures(out):
    metrics = records(out / "severity_summary.csv")
    contrasts = [row for row in records(out / "severity_paired.csv") if row["reference"] == "mixed"]
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 4.7), layout="constrained")
    deltas, panels = plt.subplots(1, 2, figsize=(7.6, 2.25), layout="constrained")
    for index, split in enumerate(DATASETS):
        for col, (condition, xlabel) in enumerate(CONDITION_LABELS.items()):
            ax = axes[index, col]
            for method, label in LABELS.items():
                rows = line_data(metrics, split, condition, method)
                ax.plot([int(row["severity"]) for row in rows], [float(row["psnr"]) for row in rows],
                        color=COLORS[method], marker="o", markersize=3, label=label)
            ax.set(title=DATASETS[split], xlabel=xlabel, ylabel="RGB PSNR (dB)")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8)

    for index, (condition, xlabel) in enumerate(CONDITION_LABELS.items()):
        ax = panels[index]
        for split, color in zip(DATASETS, ("#345aac", "#b76115")):
            values = line_data(contrasts, split, condition, "conditioned")
            x = [int(row["severity"]) for row in values]
            mean = [float(row["mean_psnr_delta"]) for row in values]
            lower = [float(row["psnr_ci_low"]) for row in values]
            upper = [float(row["psnr_ci_high"]) for row in values]
            ax.plot(x, mean, color=color, marker="o", markersize=3, label=DATASETS[split])
            ax.fill_between(x, lower, upper, color=color, alpha=.13)
        ax.axhline(0, color="0.45", lw=.75)
        ax.set(xlabel=xlabel, xticks=x)
    panels[0].set_ylabel("Conditioned − mixed PSNR (dB)")
    panels[1].legend(frameon=False, fontsize=8)
    save(figure, out, "severity_curves")
    save(deltas, out, "severity_deltas")


def detail_window(hr, size=80):
    rgb = hr.detach().cpu().numpy()
    gray = rgb.mean(axis=0)
    edge = np.zeros_like(gray)
    edge[:, 1:] += np.abs(np.diff(gray, axis=1))
    edge[1:, :] += np.abs(np.diff(gray, axis=0))
    h, w = gray.shape
    size = min(size, (min(h, w) - 16) // 2 * 2)
    if size < 2:
        raise ValueError("The reference is too small for a matched detail window")
    choices = [(edge[y:y + size, x:x + size].mean(), -y, -x)
               for y in range(8, h - size - 7, 8) for x in range(8, w - size - 7, 8)]
    _, y, x = max(choices)
    return -x, -y, size


def show(ax, image, x, y, size, label, low_resolution=False):
    scale = 2 if low_resolution else 1
    x, y, size = x // scale, y // scale, size // scale
    patch = image[:, y:y+size, x:x+size].detach().cpu().clamp(0, 1).permute(1, 2, 0)
    ax.imshow(patch, interpolation="nearest")
    ax.set_title(label, fontsize=10)
    ax.axis("off")


@torch.inference_mode()
def qualitative(out, dataset, models, cfg, device, rows):
    split = "div2k_test"
    scores = {(r["condition"], r["severity"], r["id"], r["method"]): r["psnr"]
              for r in rows if r["split"] == split}
    examples = []
    figure, axes = plt.subplots(3, 4, figsize=(7, 4.50), layout="constrained")
    rules = (("clean", 0, "bicubic", "median", "Clean"),
             ("noise", 5, "clean", "median", "Noise 5/255"),
             ("jpeg", 60, "mixed", "minimum", "JPEG Q60"))
    for row, (kind, severity, reference, rule, label) in enumerate(rules):
        config = {**cfg, "noise_sigma": severity / 255 if kind == "noise" else cfg["noise_sigma"],
                  "jpeg_quality": severity if kind == "jpeg" else cfg["jpeg_quality"]}
        data = {image_id: (lr, hr, level) for image_id, lr, hr, level in inputs(dataset, kind, config)}
        ranking = sorted((scores[kind, severity, key, "conditioned"] - scores[kind, severity, key, reference], key)
                         for key in data)
        delta, image_id = ranking[len(ranking) // 2 if rule == "median" else 0]
        lr, hr, level = data[image_id]
        left, top, size = detail_window(hr)
        inputs_for_models = model_inputs("conditioned", lr, level, device)
        x, levels = inputs_for_models
        other = bicubic(x) if reference == "bicubic" else models[reference](x, x.new_zeros(1))
        reconstructed = models["conditioned"](x, levels)
        comparison_score = scores[kind, severity, image_id, reference]
        conditioned_score = scores[kind, severity, image_id, "conditioned"]
        show(axes[row, 0], lr, left, top, size, f"{image_id} · {label} LR", low_resolution=True)
        show(axes[row, 1], other[0], left, top, size, f"{LABELS[reference]} · {comparison_score:.2f} dB")
        show(axes[row, 2], reconstructed[0], left, top, size, f"Conditioned · {conditioned_score:.2f} dB")
        show(axes[row, 3], hr, left, top, size, "HR reference")
        examples.append({"split": split, "condition": kind, "severity": severity, "id": image_id,
                         "reference": reference, "selection": rule, "comparison_psnr": comparison_score,
                         "conditioned_psnr": conditioned_score, "delta_psnr": delta,
                         "hr_roi_xy_size": [left, top, size]})
    save(figure, out, "qualitative_zooms")
    write_json(out / "qualitative_examples.json", examples)


def make_figures(out, datasets, models, cfg, device, rows):
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    severity_figures(out)
    qualitative(out, datasets["div2k_test"], models, cfg, device, rows)
    for name in ("severity_curves", "severity_deltas", "qualitative_zooms"):
        for extension in ("pdf", "png"):
            path = out / f"{name}.{extension}"
            path.replace(figures / path.name)
