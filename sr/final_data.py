"""Read paired datasets and prepare the final experiment's fixed crop banks."""
import hashlib
import io
import json
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import requests

from .final_protocol import FINAL_SPLITS, sha256, write_json
from .protocol import aligned_box, pair_paths

DIV2K = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
SET14 = (
    "https://huggingface.co/datasets/eugenesiow/Set14/resolve/"
    "5c964717e61b4931236a6dd5561750d11e5a7abb/data/"
)


def archive_at(folder, base, name):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / name
    url = base + name
    if archive.is_file():
        return archive
    temporary = archive.with_suffix(".part")
    for attempt in range(3):
        print(f"Downloading {url}", flush=True)
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in response.iter_content(4 * 1024**2):
                        output.write(chunk)
            temporary.replace(archive)
            return archive
        except requests.RequestException:
            if attempt == 2:
                temporary.unlink(missing_ok=True)
                raise
            time.sleep(2 ** attempt)


def image_from_bytes(encoded, strict_rgb):
    with Image.open(io.BytesIO(encoded)) as image:
        if strict_rgb and image.mode != "RGB":
            raise ValueError(f"Expected RGB, got {image.mode}")
        return image.convert("RGB")


def pair_record(image_id, lr_bytes, hr_bytes, seen, strict_rgb=True):
    lr = image_from_bytes(lr_bytes, strict_rgb)
    hr = image_from_bytes(hr_bytes, strict_rgb)
    w, h = lr.size
    offsets = (hr.width - 2 * w, hr.height - 2 * h)
    allowed = (0,) if strict_rgb else (0, 1)
    if any(offset not in allowed for offset in offsets):
        raise ValueError(f"Invalid 2× alignment for {image_id}: {lr.size}, {hr.size}")
    raw_hash = hashlib.sha256(hr_bytes).hexdigest()
    rgb_hash = hashlib.sha256(f"{hr.size}".encode() + hr.tobytes()).hexdigest()
    if rgb_hash in seen:
        raise ValueError(f"Duplicate HR pixels: {image_id} and {seen[rgb_hash]}")
    seen[rgb_hash] = image_id
    record = {
        "id": image_id, "lr_wh": lr.size, "hr_wh": hr.size,
        "lr_sha256": hashlib.sha256(lr_bytes).hexdigest(),
        "hr_sha256": raw_hash, "hr_rgb_sha256": rgb_hash,
    }
    return lr, hr, record


def crop_pair(lr, hr, x, y, size):
    return (
        np.asarray(lr.crop((x, y, x + size, y + size))),
        np.asarray(hr.crop(aligned_box(x, y, size))),
    )


def div2k_bank(folder, split, cfg, seen):
    partition = "train" if split == "train" else "valid"
    ids = FINAL_SPLITS[split]
    archives = [archive_at(folder, DIV2K, f"DIV2K_{partition}_{name}.zip")
                for name in ("LR_bicubic_X2", "HR")]
    size = cfg["train_patch"] if split == "train" else cfg["eval_patch"]
    repeats = cfg["patches_per_image"] if split == "train" else 1
    shape = (len(ids) * repeats, size, size, 3)
    low = np.empty(shape, dtype=np.uint8)
    high = np.empty((shape[0], 2 * size, 2 * size, 3), dtype=np.uint8)
    records = []
    rng = np.random.default_rng(cfg["seed"])

    with zipfile.ZipFile(archives[0]) as lr_zip, zipfile.ZipFile(archives[1]) as hr_zip:
        for index, image_id in enumerate(ids):
            lp, hp = pair_paths(Path(), split, image_id)
            lr, hr, record = pair_record(image_id, lr_zip.read(lp.as_posix()),
                                         hr_zip.read(hp.as_posix()), seen)
            w, h = lr.size
            if min(w, h) < size:
                raise ValueError(f"{image_id} is smaller than the requested crop")
            coords = []
            for repeat in range(repeats):
                x, y = ((int(rng.integers(w - size + 1)), int(rng.integers(h - size + 1)))
                        if split == "train" else ((w - size) // 2, (h - size) // 2))
                low[index * repeats + repeat], high[index * repeats + repeat] = crop_pair(lr, hr, x, y, size)
                coords.append([x, y])
            records.append({**record, "lr_crop_size": size, "lr_crop_xy": coords})
            if (index + 1) % 100 == 0 or index + 1 == len(ids):
                print(f"Prepared {split}: {index + 1}/{len(ids)} pairs", flush=True)
    return low, high, np.repeat(ids, repeats), records


def prepare_development(folder, output, cfg):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    keys = ("seed", "train_patch", "eval_patch", "patches_per_image")
    settings = {key: cfg[key] for key in keys}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["settings"] != settings:
            raise ValueError("Prepared crop settings differ. Choose a different data directory.")
        for split in ("train", "validation"):
            if sha256(output / f"{split}.npz") != manifest["splits"][split]["bank_sha256"]:
                raise ValueError(f"Prepared {split} bank differs from the manifest")
        return manifest

    seen = {}
    manifest = {"settings": settings, "splits": {}, "archives": {}}
    for split in ("train", "validation"):
        low, high, ids, records = div2k_bank(folder, split, cfg, seen)
        bank = output / f"{split}.npz"
        with bank.with_suffix(".tmp").open("wb") as temp:
            np.savez(temp, lr=low, hr=high, ids=ids)
        bank.with_suffix(".tmp").replace(bank)
        manifest["splits"][split] = {
            "images": records, "patch_count": len(ids), "bank_sha256": sha256(bank),
        }
        del low, high
    manifest["archives"] = {path.name: sha256(path) for path in sorted(folder.glob("DIV2K_*.zip"))}
    write_json(manifest_path, manifest)
    return manifest


def tar_images(path):
    images = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            filename = Path(member.name)
            if member.isfile() and filename.suffix.lower() in (".png", ".jpg", ".jpeg") and not filename.name.startswith("."):
                if filename.stem in images:
                    raise ValueError(f"Duplicate archive image {filename.stem}")
                images[filename.stem] = archive.extractfile(member).read()
    return images


def set14_crops(folder, cfg, seen):
    low_path = archive_at(folder, SET14, "Set14_LR_x2.tar.gz")
    high_path = archive_at(folder, SET14, "Set14_HR.tar.gz")
    low, high = tar_images(low_path), tar_images(high_path)
    if low.keys() != high.keys() or len(low) != 14:
        raise ValueError("Expected exactly 14 matched Set14 image names")
    pairs, records = [], []
    for image_id in sorted(low):
        lr, hr, record = pair_record(image_id, low[image_id], high[image_id], seen, strict_rgb=False)
        w, h = lr.size
        size = min(w, h, cfg["eval_patch"])
        if size * 2 - cfg["border"] * 2 < 11:
            raise ValueError(f"Set14 crop is too small to score: {image_id}")
        x, y = (w - size) // 2, (h - size) // 2
        pairs.append((*crop_pair(lr, hr, x, y, size), image_id))
        records.append({**record, "lr_crop_size": size, "lr_crop_xy": [[x, y]]})
    archives = {path.name: sha256(path) for path in (low_path, high_path)}
    return pairs, records, archives
