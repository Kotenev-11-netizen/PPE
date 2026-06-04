"""Install deps, download dataset, train YOLOv8, copy weights to models/best.pt."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    py = sys.executable
    run([py, "-m", "pip", "install", "-r", "requirements.txt"])
    run([py, "scripts/download_dataset.py"])
    run(
        [
            py,
            "train.py",
            "--data",
            "dataset/construction-ppe.yaml",
            "--epochs",
            "25",
            "--batch",
            "8",
            "--imgsz",
            "640",
        ]
    )
    print("Training complete. Weights: models/best.pt")


if __name__ == "__main__":
    main()
