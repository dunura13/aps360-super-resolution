"""Evaluate the original frozen checkpoints across degradation and supplied levels."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from .data import tensor
from .experiment import get_device
from .final_data import DIV2K, SET14, archive_at, div2k_bank, set14_crops
from .final_experiment import environment, source_hashes, write_csv
from .final_model import LevelResidualSR, inputs, model_inputs
from .final_protocol import METHODS, MODELS, encode_level, sha256, write_json
from .metrics import score
from .models import bicubic

LEVELS = {"clean": (0,), "noise": (2, 5, 10, 15), "jpeg": (90, 75, 60, 45, 35)}
METRICS = ("psnr", "ssim")
CONTRASTS = {"conditioned": ("bicubic", "clean", "mixed"),
             "correct": ("zero", "wrong")}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 360
ANCHOR_TOLERANCE = {"psnr": 0.005, "ssim": 0.0002}


def settings(condition, severity, cfg):
    sigma = severity / 255 if condition == "noise" else cfg["noise_sigma"]
    quality = severity if condition == "jpeg" else cfg["jpeg_quality"]
    return {**cfg, "noise_sigma": sigma, "jpeg_quality": quality}


def wrong_level(condition, severity):
    endpoints = (min(LEVELS[condition]), max(LEVELS[condition]))
    return max(endpoints, key=lambda endpoint: abs(endpoint - severity))


def read_json(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_frozen(run, device):
    freeze_path = run / "FROZEN.json"
    freeze = read_json(freeze_path)
    if freeze["sources"] != source_hashes():
        raise ValueError("Original training and scoring sources differ from the checkpoint freeze")
    manifest_path = run / "data_manifest.json"
    if freeze["data_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Development manifest changed after the checkpoint freeze")
    expected_test = read_json(run / "test" / "manifest.json")
    freeze_hash = sha256(freeze_path)
    for manifest in (expected_test, read_json(run / "test" / "COMPLETE.json")):
        if manifest["freeze_sha256"] != freeze_hash:
            raise ValueError("Original held-out evidence does not match the checkpoint freeze")

    models = {"bicubic": None}
    for method in MODELS:
        path = run / method / "best.pt"
        if sha256(path) != freeze["checkpoints"][method]:
            raise ValueError(f"Checkpoint hash mismatch: {method}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = LevelResidualSR()
        model.load_state_dict(checkpoint["weights"])
        models[method] = model.to(device).eval()
    return freeze, freeze_hash, read_json(manifest_path), expected_test, models


def load_heldout(raw, cfg, development, expected):
    for name in ("DIV2K_valid_LR_bicubic_X2.zip", "DIV2K_valid_HR.zip"):
        if sha256(archive_at(raw, DIV2K, name)) != development["archives"][name]:
            raise ValueError(f"Reserved DIV2K archive differs from the original: {name}")
    for name, digest in expected["set14_archives"].items():
        if sha256(archive_at(raw, SET14, name)) != digest:
            raise ValueError(f"Set14 archive differs from the original: {name}")
    seen = {image["hr_rgb_sha256"]: image["id"]
            for split in development["splits"].values() for image in split["images"]}
    low, high, ids, div2k_records = div2k_bank(raw, "test", cfg, seen)
    set14, set14_records, _ = set14_crops(raw, cfg, seen)
    for split, records in (("div2k_test", div2k_records), ("set14", set14_records)):
        if json.loads(json.dumps(records)) != expected[split]:
            raise ValueError(f"{split} image IDs, hashes or crop coordinates differ from the original")
    return {
        "div2k_test": [(tensor(lr), tensor(hr), str(image_id)) for lr, hr, image_id in zip(low, high, ids)],
        "set14": [(tensor(lr), tensor(hr), image_id) for lr, hr, image_id in set14],
    }


@torch.inference_mode()
def evaluate(datasets, models, cfg, device):
    sweep, ablation = [], []
    for split, dataset in datasets.items():
        for condition, severities in LEVELS.items():
            for severity in severities:
                config = settings(condition, severity, cfg)
                for image_id, lr, hr, level in inputs(dataset, condition, config):
                    row = {"split": split, "condition": condition, "severity": severity, "id": image_id}
                    x, _ = model_inputs("mixed", lr, level, device)
                    for method in METHODS:
                        supplied = level if method == "conditioned" else 0.0
                        prediction = bicubic(x) if method == "bicubic" else models[method](x, x.new_tensor([supplied]))
                        result = score(prediction[0], hr, cfg["border"])
                        sweep.append({**row, "method": method, **result})
                    if condition == "clean":
                        continue
                    wrong = wrong_level(condition, severity)
                    wrong_cfg = settings(condition, wrong, cfg)
                    incorrect = encode_level(condition, wrong_cfg["noise_sigma"], wrong_cfg["jpeg_quality"])
                    ablation.append({**row, "method": "correct", "supplied_level": level, **result})
                    for method, supplied in (("zero", 0.0), ("wrong", incorrect)):
                        prediction = models["conditioned"](x, x.new_tensor([supplied]))
                        ablation.append({**row, "method": method, "supplied_level": supplied,
                                         **score(prediction[0], hr, cfg["border"])})
                print(f"{split} {condition} {severity}: {len(dataset)} photographs", flush=True)
    return sweep, ablation


def row_key(row):
    return (row["split"], row["condition"], int(row["severity"]), row["id"], row["method"])


def verify_original(sweep, original, cfg):
    anchors = {"clean": 0, "noise": round(255 * cfg["noise_sigma"]), "jpeg": cfg["jpeg_quality"]}
    lookup = {row_key(row): row for row in sweep if row["severity"] == anchors[row["condition"]]}
    errors = {metric: [] for metric in METRICS}
    if len(lookup) != len(original):
        raise ValueError("Original and reproduced anchor row counts differ")
    for row in original:
        key = (row["split"], row["condition"], anchors[row["condition"]], row["id"], row["model"])
        candidate = lookup.pop(key)
        for metric in METRICS:
            error = abs(candidate[metric] - float(row[metric]))
            if not math.isfinite(error) or error > ANCHOR_TOLERANCE[metric]:
                raise ValueError(f"Original anchor differs at {key}: {metric} error {error:.6g}")
            errors[metric].append(error)
    return {metric: max(values) for metric, values in errors.items()}


def resampling(image_ids):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(0, len(image_ids), size=(BOOTSTRAP_RESAMPLES, len(image_ids)))


def summarize(rows, contrast):
    groups = {}
    for row in rows:
        key = (row["split"], row["condition"], row["severity"])
        samples = groups.setdefault(key, {}).setdefault(row["method"], {})
        if row["id"] in samples:
            raise ValueError(f"Duplicate photographic score in {key}")
        samples[row["id"]] = row

    summaries, differences, families = [], [], {}
    for (split, condition, severity), methods in groups.items():
        for method, samples in methods.items():
            summaries.append({"split": split, "condition": condition, "severity": severity,
                              "method": method, "n": len(samples),
                              **{metric: statistics.mean(v[metric] for v in samples.values())
                                 for metric in METRICS}})
        for method, references in contrast.items():
            ids = sorted(methods[method])
            for reference in references:
                if set(ids) != methods[reference].keys():
                    raise ValueError("Paired samples have different photographs")
                paired = np.array([[methods[method][i][m] - methods[reference][i][m] for m in METRICS]
                                   for i in ids])
                differences.append(paired_row(split, condition, severity, method, reference, ids, paired))
                families.setdefault((split, condition, method, reference), []).append((ids, paired))

    for (split, condition, method, reference), levels in families.items():
        if len(levels) == 1:
            continue
        ids = levels[0][0]
        if any(level_ids != ids for level_ids, _ in levels):
            raise ValueError("A severity family must use the same photographs")
        paired = np.mean([values for _, values in levels], axis=0)
        differences.append(paired_row(split, condition, "mean_of_levels", method, reference, ids, paired))
    return summaries, differences


def paired_row(split, condition, severity, method, reference, ids, paired):
    draws = resampling(ids)
    lower, upper = np.percentile(paired[draws].mean(axis=1), (2.5, 97.5), axis=0)
    result = {"split": split, "condition": condition, "severity": severity, "method": method,
              "reference": reference, "n": len(ids)}
    for col, metric in enumerate(METRICS):
        values = paired[:, col]
        result.update({f"mean_{metric}_delta": values.mean(), f"sd_{metric}_delta": values.std(ddof=1),
                       f"{metric}_ci_low": lower[col], f"{metric}_ci_high": upper[col],
                       f"{metric}_wins": int((values > 0).sum())})
    return result


def run_extension(run, raw, out, device):
    freeze, freeze_hash, development, expected, models = load_frozen(run, device)
    cfg = freeze["config"]
    datasets = load_heldout(raw, cfg, development, expected)
    sweep, ablation = evaluate(datasets, models, cfg, device)
    error = verify_original(sweep, csv_rows(run / "test" / "per_image.csv"), cfg)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows, label in (("severity", sweep, "conditioned"), ("ablation", ablation, "correct")):
        summaries, paired = summarize(rows, {label: CONTRASTS[label]})
        write_csv(out / f"{name}_per_image.csv", rows)
        write_csv(out / f"{name}_summary.csv", summaries)
        write_csv(out / f"{name}_paired.csv", paired)
    from .final_sweep_figures import make_figures
    make_figures(out, datasets, models, cfg, device, sweep)
    sources = {f"sr/{name}": sha256(Path(__file__).with_name(name))
               for name in ("final_sweep.py", "final_sweep_figures.py")}
    write_json(out / "COMPLETE.json", {
        "freeze_sha256": freeze_hash, "original_test_manifest_sha256": sha256(run / "test" / "manifest.json"),
        "checkpoint_sha256": freeze["checkpoints"], "sources": sources, "environment": environment(device),
        "severity_levels": LEVELS, "wrong_severity": "farther endpoint within the same degradation type",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "max_original_anchor_error": error, "anchor_tolerance": ANCHOR_TOLERANCE,
        "severity_rows": len(sweep), "ablation_rows": len(ablation),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/final"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("runs/final_extension"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run_extension(args.run, args.raw, args.out, get_device(args.device))


if __name__ == "__main__":
    main()
