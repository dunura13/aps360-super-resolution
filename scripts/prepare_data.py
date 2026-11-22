"""Validate raw pairs and create reproducible aligned patch banks and audit metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sr.protocol import SPLITS, aligned_box, load_config, pair_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/prepared")
    parser.add_argument("--config", default="configs/progress.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    metadata = {"config": cfg, "splits": {}, "source": "Official DIV2K bicubic X2 image pairs"}
    hashes = {}
    for split, ids in SPLITS.items():
        low, high, patch_ids, coordinates, dimensions, files = [], [], [], [], [], []
        size = cfg["train_patch"] if split == "train" else cfg["eval_patch"]
        for image_id in ids:
            lp, hp = pair_paths(args.raw, split, image_id)
            if not lp.is_file() or not hp.is_file():
                raise FileNotFoundError(f"Missing pair {image_id}: {lp}, {hp}")
            lr_hash, hr_hash = (hashlib.sha256(p.read_bytes()).hexdigest() for p in (lp, hp))
            if hr_hash in hashes:
                raise ValueError(f"Duplicate HR content: {image_id} and {hashes[hr_hash]}")
            hashes[hr_hash] = image_id
            with Image.open(lp) as li, Image.open(hp) as hi:
                if li.mode != "RGB" or hi.mode != "RGB":
                    raise ValueError(f"Expected RGB PNGs for {image_id}, got {li.mode}/{hi.mode}")
                lr, hr = li.copy(), hi.copy()
            w, h = lr.size
            if hr.size != (2*w, 2*h) or min(w, h) < size:
                raise ValueError(f"Invalid dimensions for {image_id}: {lr.size}, {hr.size}")
            dimensions.append({"id": image_id, "lr_wh": [w, h], "hr_wh": list(hr.size)})
            files.append({"id": image_id, "lr_sha256": lr_hash, "hr_sha256": hr_hash})
            count = cfg["patches_per_image"] if split == "train" else 1
            for _ in range(count):
                if split == "train":
                    x, y = int(rng.integers(w-size+1)), int(rng.integers(h-size+1))
                else:
                    x, y = (w-size)//2, (h-size)//2
                low.append(np.asarray(lr.crop((x, y, x+size, y+size))))
                high.append(np.asarray(hr.crop(aligned_box(x, y, size))))
                patch_ids.append(image_id)
                coordinates.append({"id": image_id, "lr_xy": [x, y], "lr_size": size})
            print(f"Validated {split}/{image_id}", flush=True)
        np.savez_compressed(out / f"{split}.npz", lr=np.stack(low), hr=np.stack(high), ids=np.array(patch_ids))
        metadata["splits"][split] = {"image_count": len(ids), "patch_count": len(low),
                                     "dimensions": dimensions, "files": files, "crops": coordinates}
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))
    print("All 250 pairs validated; patch banks and provenance manifest saved.")


if __name__ == "__main__":
    main()
