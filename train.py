"""
Fine-tune YOLOv8 on a custom PPE dataset.

Dataset layout (YOLO format):
    dataset/
        data.yaml
        images/
            train/
            val/
        labels/
            train/
            val/

data.yaml example:
    path: ./dataset
    train: images/train
    val: images/val
    names:
      0: person
      1: helmet
      2: vest
      3: mask
      4: gloves
      5: safety_shoes

After training, copy runs/detect/train/weights/best.pt to models/best.pt
and set config.json -> "model_path": "models/best.pt".
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for PPE detection")
    parser.add_argument(
        "--data",
        type=str,
        default="dataset/construction-ppe.yaml",
        help="Path to data.yaml (default: Ultralytics Construction-PPE)",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download dataset, do not train",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base model (yolov8n.pt or yolov8s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="", help="cuda device or cpu")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = Path(__file__).resolve().parent / data_path
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}\n"
            "Run: python scripts/download_dataset.py"
        )

    if args.download_only:
        from ultralytics.utils.downloads import download

        url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
        download(url, dir=data_path.parent, unzip=True, delete=True)
        print("Dataset downloaded.")
        return

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        project="runs/ppe",
        name="train",
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    dest = Path("models/best.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        import shutil

        shutil.copy(best, dest)
        print(f"Copied weights to {dest}")
    else:
        print(f"Training finished. Weights: {best}")


if __name__ == "__main__":
    main()
