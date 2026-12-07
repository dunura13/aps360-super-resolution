"""Train on DIV2K and score frozen checkpoints on the reserved and external sets."""
import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PatchDataset, tensor
from .experiment import get_device, save_checkpoint, seed_all, sync
from .final_data import div2k_bank, prepare_development, set14_crops
from .final_model import LevelResidualSR, TrainingPatches, inputs, model_inputs
from .final_protocol import CONDITIONS, FINAL_SPLITS, METHODS, MODELS, read_config, sha256, write_json
from .metrics import score
from .models import bicubic

SOURCE_FILES = (
    "sr/data.py", "sr/experiment.py", "sr/metrics.py", "sr/models.py", "sr/protocol.py",
    "sr/final_protocol.py", "sr/final_data.py", "sr/final_model.py",
    "sr/final_experiment.py", "sr/final_figures.py",
)


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_or_check(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"{path} differs from the saved run. Use a new output directory.")
    else:
        write_json(path, value)


@torch.inference_mode()
def evaluate(method, model, dataset, device, cfg, split, timing=False):
    rows = []
    if model is not None:
        model.eval()
    for condition in CONDITIONS:
        for index, (image_id, lr, hr, level) in enumerate(inputs(dataset, condition, cfg)):
            x, levels = model_inputs(method, lr, level, device)
            predict = (lambda: bicubic(x)) if model is None else (lambda: model(x, levels))
            prediction = predict()[0]
            row = {"split": split, "condition": condition, "model": method, "id": image_id,
                   **score(prediction, hr, cfg["border"])}
            if timing:
                # Warm up each shape before five synchronized, single-image forwards.
                if index == 0 or split == "set14":
                    for _ in range(5):
                        predict()
                sync(device)
                elapsed = []
                for _ in range(5):
                    start = time.perf_counter()
                    predict()
                    sync(device)
                    elapsed.append(1000 * (time.perf_counter() - start))
                row["milliseconds"] = statistics.median(elapsed)
            rows.append(row)
    return rows


def train(method, patches, validation, cfg, device, run):
    folder = run / method
    folder.mkdir(exist_ok=True)
    seed_all(cfg["seed"])
    model = LevelResidualSR().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    training = TrainingPatches(patches, cfg, mixed=method != "clean")
    loader = DataLoader(training, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    last_path = folder / "last.pt"
    history, best_epoch, best_score, best_weights = [], 0, -float("inf"), None
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_epoch, best_score, best_weights = state["best_epoch"], state["best_score"], state["best_weights"]

    for epoch in range(len(history), cfg["epochs"]):
        seed_all(cfg["seed"] + epoch)
        training.epoch = epoch
        model.train()
        loss_sum = 0.0
        for lr, hr, levels in loader:
            lr, hr = lr.to(device), hr.to(device)
            levels = levels.to(device=device, dtype=lr.dtype) if method == "conditioned" else lr.new_zeros(len(lr))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(lr, levels), hr)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite {method} loss at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(lr)

        rows = evaluate(method, model, validation, device, cfg, "validation")
        means = {condition: statistics.mean(row["psnr"] for row in rows if row["condition"] == condition)
                 for condition in CONDITIONS}
        selected_score = means["clean"] if method == "clean" else statistics.mean(means.values())
        record = {"epoch": epoch + 1, "train_mse": loss_sum / len(training),
                  **{f"validation_{key}_psnr": value for key, value in means.items()},
                  "selection_score": selected_score}
        history.append(record)
        if selected_score > best_score:
            best_epoch, best_score = epoch + 1, selected_score
            best_weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        save_checkpoint(last_path, {
            "weights": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
            "best_epoch": best_epoch, "best_score": best_score, "best_weights": best_weights,
        })
        print(method, record, flush=True)
    write_csv(folder / "history.csv", history)
    save_checkpoint(folder / "best.pt", {"weights": best_weights, "epoch": best_epoch})
    model.load_state_dict(best_weights)
    return model


def summaries(rows):
    groups = {}
    for row in rows:
        key = (row["split"], row["condition"], row["model"])
        groups.setdefault(key, {})[row["id"]] = row
    metrics, paired = [], []
    for (split, condition, method), samples in groups.items():
        row = {"split": split, "condition": condition, "model": method, "n": len(samples)}
        for key in ("psnr", "ssim"):
            row[key] = statistics.mean(sample[key] for sample in samples.values())
        if "milliseconds" in next(iter(samples.values())):
            row["mean_ms"] = statistics.mean(sample["milliseconds"] for sample in samples.values())
        metrics.append(row)

        references = [] if method == "bicubic" else ["bicubic"]
        if method == "conditioned":
            references.extend(("clean", "mixed"))
        for reference in references:
            other = groups[(split, condition, reference)]
            if samples.keys() != other.keys():
                raise ValueError("Paired comparisons require the same image IDs")
            psnr = np.array([sample["psnr"] - other[key]["psnr"] for key, sample in samples.items()])
            ssim = [sample["ssim"] - other[key]["ssim"] for key, sample in samples.items()]
            q1, median, q3 = np.percentile(psnr, [25, 50, 75])
            paired.append({"split": split, "condition": condition, "model": method,
                           "reference": reference, "n": len(samples), "mean_psnr_delta": psnr.mean(),
                           "sd_psnr_delta": psnr.std(ddof=1) if len(psnr) > 1 else 0.0,
                           "q1_psnr_delta": q1, "median_psnr_delta": median, "q3_psnr_delta": q3,
                           "psnr_wins": int((psnr > 0).sum()), "mean_ssim_delta": statistics.mean(ssim)})
    return metrics, paired


def save_metrics(destination, rows):
    destination.mkdir(exist_ok=True)
    metrics, paired = summaries(rows)
    write_csv(destination / "per_image.csv", rows)
    write_csv(destination / "summary.csv", metrics)
    write_csv(destination / "paired.csv", paired)
    return paired


def source_hashes():
    root = Path(__file__).resolve().parent.parent
    return {path: sha256(root / path) for path in SOURCE_FILES}


def environment(device):
    return {
        "device": str(device), "torch": str(torch.__version__),
        "python": platform.python_version(), "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def fit(args, cfg, device):
    if (args.out / "FROZEN.json").exists():
        raise ValueError("This run is already frozen. Use the test command to evaluate it.")
    manifest = prepare_development(args.raw, args.data, cfg)
    run_info = {"config": cfg, "sources": source_hashes(),
                "data_manifest_sha256": sha256(args.data / "manifest.json")}
    save_or_check(args.out / "training.json", run_info)
    save_or_check(args.out / "data_manifest.json", manifest)
    env_path = args.out / "training_environments.json"
    environments = json.loads(env_path.read_text()) if env_path.exists() else []
    current = environment(device)
    if not environments or environments[-1] != current:
        write_json(env_path, [*environments, current])
    training = PatchDataset(args.data / "train.npz", augment=True)
    validation = PatchDataset(args.data / "validation.npz")
    for split, actual in (("train", training), ("validation", validation)):
        if sorted(set(actual.ids)) != FINAL_SPLITS[split]:
            raise ValueError(f"Unexpected {split} split")
    rows = evaluate("bicubic", None, validation, device, cfg, "validation")
    for method in MODELS:
        model = train(method, training, validation, cfg, device, args.out)
        rows.extend(evaluate(method, model, validation, device, cfg, "validation"))
    save_metrics(args.out / "validation", rows)
    write_json(args.out / "FROZEN.json", {
        "config": cfg, "sources": run_info["sources"],
        "data_manifest_sha256": sha256(args.out / "data_manifest.json"),
        "checkpoints": {method: sha256(args.out / method / "best.pt") for method in MODELS},
        "selection": {"clean": "clean PSNR", "mixed": "mean PSNR across clean/noise/JPEG",
                      "conditioned": "mean PSNR across clean/noise/JPEG"},
        "expectations": {"clean_tolerance_db": 0.10, "clean_tolerance_ssim": 0.002,
                         "noise_and_jpeg": "positive mean PSNR and SSIM deltas versus clean-trained"},
    })
    print("Checkpoints frozen. Reserved data may now be evaluated.", flush=True)


def evaluate_test(args, device):
    frozen_path = args.out / "FROZEN.json"
    if not frozen_path.exists():
        raise ValueError("Run fit before evaluating on reserved data.")
    freeze = json.loads(frozen_path.read_text())
    cfg = freeze["config"]
    if freeze["sources"] != source_hashes():
        raise ValueError("Source differs from frozen run")
    manifest_path = args.out / "data_manifest.json"
    if freeze["data_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Training data manifest differs from the frozen run")
    manifest = json.loads(manifest_path.read_text())
    models = {"bicubic": None}
    for method in MODELS:
        path = args.out / method / "best.pt"
        if freeze["checkpoints"][method] != sha256(path):
            raise ValueError(f"{method} checkpoint differs from the frozen run")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = LevelResidualSR()
        model.load_state_dict(state["weights"])
        models[method] = model.to(device).eval()

    for archive, digest in manifest["archives"].items():
        path = args.raw / archive
        if path.exists() and sha256(path) != digest:
            raise ValueError(f"DIV2K archive differs from the training manifest: {archive}")
    seen = {image["hr_rgb_sha256"]: image["id"]
            for split in manifest["splits"].values() for image in split["images"]}
    low, high, ids, div2k_records = div2k_bank(args.raw, "test", cfg, seen)
    set14_pairs, set14_records, archives = set14_crops(args.raw, cfg, seen)
    for archive in ("DIV2K_valid_LR_bicubic_X2.zip", "DIV2K_valid_HR.zip"):
        if sha256(args.raw / archive) != manifest["archives"][archive]:
            raise ValueError(f"Reserved pairs came from a different archive: {archive}")
    sets = {
        "div2k_test": [(tensor(lr), tensor(hr), str(image_id)) for lr, hr, image_id in zip(low, high, ids)],
        "set14": [(tensor(lr), tensor(hr), image_id) for lr, hr, image_id in set14_pairs],
    }
    test = args.out / "test"
    test.mkdir(exist_ok=True)
    save_or_check(test / "manifest.json", {
        "div2k_test": div2k_records, "set14": set14_records, "set14_archives": archives,
        "freeze_sha256": sha256(frozen_path),
    })
    write_json(test / "environment.json", environment(device))
    rows = [row for split, dataset in sets.items() for method in METHODS
            for row in evaluate(method, models[method], dataset, device, cfg, split, timing=True)]
    paired = save_metrics(test, rows)
    expectations = {}
    for row in paired:
        if row["model"] != "conditioned" or row["reference"] != "clean":
            continue
        clean = row["condition"] == "clean"
        psnr_threshold = -freeze["expectations"]["clean_tolerance_db"] if clean else 0
        ssim_threshold = -freeze["expectations"]["clean_tolerance_ssim"] if clean else 0
        psnr, ssim = row["mean_psnr_delta"], row["mean_ssim_delta"]
        meets = (psnr >= psnr_threshold and ssim >= ssim_threshold) if clean else (psnr > 0 and ssim > 0)
        expectations.setdefault(row["split"], {})[row["condition"]] = {
            "meets": bool(meets), "psnr_delta": psnr, "ssim_delta": ssim,
        }
    write_json(test / "expectations.json", expectations)

    from .final_figures import make_figures
    make_figures(test, sets, models, rows, device, cfg)
    write_json(test / "COMPLETE.json", {"div2k_images": len(div2k_records), "set14_images": len(set14_records),
                                       "freeze_sha256": sha256(frozen_path)})
    print(f"Final evaluation complete: {test}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--config", type=Path, default=Path("configs/final.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--data", type=Path, default=Path("data/final"))
    parser.add_argument("--out", type=Path, default=Path("runs/final"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    device = get_device(args.device)
    torch.set_num_threads(4)
    if args.stage == "fit":
        args.out.mkdir(parents=True, exist_ok=True)
        fit(args, read_config(args.config), device)
    else:
        evaluate_test(args, device)


if __name__ == "__main__":
    main()
