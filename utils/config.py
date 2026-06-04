"""Load and save application configuration (config.json)."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

CONFIG_PATH = Path("config.json")

DEFAULT_CONFIG: dict[str, Any] = {
    "camera_sources": ["webcam:0"],
    "webcam_width": 1280,
    "webcam_height": 720,
    "required_ppe": ["helmet", "vest"],
    "confidence_threshold": 0.5,
    "iou_threshold": 0.3,
    # Replace with your fine-tuned weights: models/best.pt
    "model_path": "models/best.pt",
    "fallback_model": "yolov8n.pt",
    "email_settings": {
        "smtp_server": "smtp.gmail.com",
        "smtp_port": 587,
        "username": "",
        "password": "",
        "receiver": "",
    },
    "screenshots_folder": "screenshots",
    "reconnect_interval_sec": 5,
    "min_frame_width": 320,
    "min_frame_height": 240,
}


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load config from disk or return defaults."""
    cfg_path = path or CONFIG_PATH
    if not cfg_path.exists():
        save_config(DEFAULT_CONFIG, cfg_path)
        return deepcopy(DEFAULT_CONFIG)

    with cfg_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    merged = deepcopy(DEFAULT_CONFIG)
    merged.update(data)
    if "email_settings" in data:
        merged["email_settings"].update(data["email_settings"])
    return merged


def save_config(config: dict[str, Any], path: Path | None = None) -> None:
    """Persist configuration to JSON."""
    cfg_path = path or CONFIG_PATH
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def reset_to_defaults() -> dict[str, Any]:
    """Reset config file to defaults."""
    save_config(DEFAULT_CONFIG)
    return deepcopy(DEFAULT_CONFIG)
