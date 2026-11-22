"""Download official DIV2K archives and extract the 250 selected image pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sr.protocol import SPLITS

BASE = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/raw")
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for partition, ids in (("train", SPLITS["train"]),
                           ("valid", SPLITS["validation"] + SPLITS["test"])):
        for resolution in ("HR", "LR_bicubic_X2"):
            name = f"DIV2K_{partition}_{resolution}.zip"
            url = BASE + name
            archive = root / name
            if not archive.exists():
                part = archive.with_suffix(".zip.part")
                print(f"Downloading {url}", flush=True)
                with requests.get(url, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    total = 0
                    with part.open("wb") as output:
                        for chunk in response.iter_content(4 * 1024 * 1024):
                            output.write(chunk)
                            total += len(chunk)
                            if total // (100 * 1024**2) != (total-len(chunk)) // (100 * 1024**2):
                                print(f"  {total / 1024**2:.0f} MiB", flush=True)
                part.replace(archive)
            digest = hashlib.sha256()
            with archive.open("rb") as source:
                for chunk in iter(lambda: source.read(4 * 1024**2), b""):
                    digest.update(chunk)
            with zipfile.ZipFile(archive) as z:
                for image_id in ids:
                    member = (f"DIV2K_{partition}_HR/{image_id}.png" if resolution == "HR" else
                              f"DIV2K_{partition}_LR_bicubic/X2/{image_id}x2.png")
                    dest = root / member
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    # Exact allowlisted paths only; ZipFile verifies each extracted member's CRC.
                    with z.open(member) as src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out)
            records.append({"url": url, "sha256": digest.hexdigest(), "bytes": archive.stat().st_size,
                            "selected_pairs": len(ids), "checksum_source": "locally computed, not publisher verified"})
            print(f"Extracted {len(ids)} {resolution} images", flush=True)
    (root / "download_manifest.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
