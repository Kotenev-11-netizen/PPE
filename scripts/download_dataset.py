"""Download Construction-PPE dataset for training."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    yaml_path = ROOT / "dataset" / "construction-ppe.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(yaml_path)

    from ultralytics.utils.downloads import download

    url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
    dest_dir = ROOT / "dataset"
    print(f"Downloading Construction-PPE dataset to {dest_dir} ...")
    archive = download(url, dir=dest_dir, unzip=True, delete=True)
    print(f"Done: {archive}")
    data_root = dest_dir / "construction-ppe"
    if data_root.exists():
        n_train = len(list((data_root / "images" / "train").glob("*")))
        n_val = len(list((data_root / "images" / "val").glob("*")))
        print(f"Dataset ready: train={n_train}, val={n_val}")
    else:
        print("Extracted folder not found — check download logs.")


if __name__ == "__main__":
    main()
