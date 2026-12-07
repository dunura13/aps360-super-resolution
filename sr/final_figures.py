"""Build report figures from fixed selections on the frozen evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .final_model import inputs, model_inputs
from .final_protocol import METHODS, write_json
from .models import bicubic

LABELS = {"bicubic": "Bicubic", "clean": "Clean-trained", "mixed": "Mixed",
          "conditioned": "Conditioned"}


def show(ax, image, title):
    ax.imshow(image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, output, name):
    for extension in ("pdf", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def predictions(methods, models, lr, level, device):
    for method in methods:
        x, levels = model_inputs(method, lr, level, device)
        yield (bicubic(x) if method == "bicubic" else models[method](x, levels))[0]


def make_figures(destination, sets, models, rows, device, cfg):
    output = destination / "figures"
    output.mkdir(exist_ok=True)
    scores = {(r["split"], r["condition"], r["id"], r["model"]): r["psnr"] for r in rows}
    examples = []
    figure, axes = plt.subplots(3, 6, figsize=(11, 6.4), layout="constrained")
    for index, (condition, reference, select) in enumerate(
            (("clean", "bicubic", "median"), ("jpeg", "mixed", "lowest"), ("jpeg", "mixed", "highest"))):
        split = "div2k_test"
        data = {image_id: (lr, hr, level) for image_id, lr, hr, level in inputs(sets[split], condition, cfg)}
        ranking = sorted(
            (scores[split, condition, image_id, "conditioned"] - scores[split, condition, image_id, reference], image_id)
            for image_id in data
        )
        position = {"median": len(ranking) // 2, "lowest": 0, "highest": -1}[select]
        delta, image_id = ranking[position]
        lr, hr, level = data[image_id]
        outputs = list(predictions(METHODS, models, lr, level, device))
        show(axes[index, 0], lr, f"{image_id} · {condition} LR")
        for axis, method, reconstruction in zip(axes[index, 1:5], METHODS, outputs):
            show(axis, reconstruction, f"{LABELS[method]}\n{scores[split, condition, image_id, method]:.2f} dB")
        show(axes[index, 5], hr, "HR reference")
        examples.append({"split": split, "condition": condition, "reference": reference,
                         "selection": select, "id": image_id, "delta_psnr": delta})

        if select == "median":
            overview, panels = plt.subplots(1, 3, figsize=(6.3, 2.2), layout="constrained")
            show(panels[0], lr, f"LR input · {lr.shape[-1]}×{lr.shape[-2]}")
            show(panels[1], outputs[-1], f"Conditioned 2× output · {hr.shape[-1]}×{hr.shape[-2]}")
            show(panels[2], hr, "HR reference")
            save(overview, output, "overview")
    save(figure, output, "test_examples")
    write_json(destination / "examples.json", examples)

    spread, plots = plt.subplots(1, 2, figsize=(7.8, 2.5), sharey=True, layout="constrained")
    for split, axis in zip(sets, plots):
        deltas = [
            [scores[split, condition, image_id, "conditioned"] - scores[split, condition, image_id, "mixed"]
             for _, _, image_id in sets[split]]
            for condition in ("clean", "noise", "jpeg")
        ]
        axis.boxplot(deltas, tick_labels=("Clean", "Noise", "JPEG"), widths=0.4)
        for position, points in enumerate(deltas, start=1):
            offsets = [position + 0.12 * ((index % 5) - 2) / 2 for index in range(len(points))]
            axis.scatter(offsets, points, s=8, alpha=0.55)
        axis.axhline(0, color="0.4", linewidth=0.8)
        axis.set_title("Reserved DIV2K" if split == "div2k_test" else "Set14")
    plots[0].set_ylabel("Conditioned − mixed PSNR (dB)")
    save(spread, output, "paired_spread")
