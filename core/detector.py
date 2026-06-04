"""YOLOv8-based PPE detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from utils.geometry import iou
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Class names for fine-tuned PPE model (order must match training dataset)
PPE_CLASSES = [
    "person",
    "helmet",
    "vest",
    "mask",
    "gloves",
    "safety_shoes",
]

PERSON_CLASS = "person"
PPE_ITEM_CLASSES = {"helmet", "vest", "mask", "gloves", "safety_shoes"}


@dataclass
class Detection:
    """Single detected object."""

    class_name: str
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float


@dataclass
class PersonWithPPE:
    """Person bounding box with assigned PPE items."""

    bbox: tuple[int, int, int, int]
    confidence: float
    ppe_found: list[str]


class PPEYOLODetector:
    """
    Loads YOLOv8 and runs inference.

    To use a fine-tuned model, place weights at models/best.pt and set
    model_path in config.json. See train.py for fine-tuning instructions.
    """

    def __init__(
        self,
        model_path: str = "models/best.pt",
        fallback_model: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        iou_assign_threshold: float = 0.3,
        device: str | None = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.iou_assign_threshold = iou_assign_threshold
        self.model_path = model_path
        self.fallback_model = fallback_model
        self._model: Any = None
        self._class_names: dict[int, str] = {}
        self._device = device
        self._load_model()

    def _resolve_model_path(self) -> str:
        path = Path(self.model_path)
        if path.exists():
            logger.info("Loading fine-tuned PPE model: %s", path)
            return str(path)
        logger.warning(
            "Fine-tuned model not found at %s. Using fallback %s. "
            "Train with train.py and place best.pt in models/.",
            path,
            self.fallback_model,
        )
        return self.fallback_model

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
            import torch

            weights = self._resolve_model_path()
            self._model = YOLO(weights)

            if self._device is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

            if self._device == "cuda":
                self._model.to("cuda")
                try:
                    self._model.model.half()
                except Exception:
                    pass

            names = self._model.names
            if isinstance(names, dict):
                self._class_names = {int(k): str(v) for k, v in names.items()}
            else:
                self._class_names = {i: str(n) for i, n in enumerate(names)}

            logger.info("YOLO model loaded on device: %s", self._device)
        except Exception as exc:
            logger.exception("Failed to load YOLO model: %s", exc)
            raise

    def set_confidence_threshold(self, threshold: float) -> None:
        self.confidence_threshold = threshold

    def _normalize_class(self, name: str) -> str:
        """Map COCO / Construction-PPE / custom names to app PPE schema."""
        n = name.lower().replace(" ", "_")
        aliases = {
            # COCO
            "hardhat": "helmet",
            "safety_vest": "vest",
            "face_mask": "mask",
            "shoe": "safety_shoes",
            # Ultralytics construction-ppe dataset
            "person": "person",
            "helmet": "helmet",
            "vest": "vest",
            "gloves": "gloves",
            "boots": "safety_shoes",
            "goggles": "mask",
            "goggle": "mask",
            # Negative classes — ignore in PPE assignment
            "none": "_ignore",
            "no_helmet": "_ignore",
            "no_goggle": "_ignore",
            "no_goggles": "_ignore",
            "no_gloves": "_ignore",
            "no_boots": "_ignore",
        }
        return aliases.get(n, n)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run detection on BGR frame.
        Returns list of Detection objects above confidence threshold.
        """
        if self._model is None:
            return []

        try:
            results = self._model.predict(
                frame,
                conf=self.confidence_threshold,
                verbose=False,
                device=self._device,
            )
        except Exception as exc:
            logger.warning("Model inference failed, skipping frame: %s", exc)
            return []

        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes
        for i in range(len(boxes)):
            conf = float(boxes.conf[i].item())
            if conf < self.confidence_threshold:
                continue
            cls_id = int(boxes.cls[i].item())
            raw_name = self._class_names.get(cls_id, str(cls_id))
            class_name = self._normalize_class(raw_name)
            if class_name == "_ignore":
                continue

            xyxy = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = map(int, xyxy)
            detections.append(
                Detection(class_name=class_name, bbox=(x1, y1, x2, y2), confidence=conf)
            )

        return detections

    def split_people_and_ppe(
        self, detections: list[Detection]
    ) -> tuple[list[Detection], list[Detection]]:
        people = [d for d in detections if d.class_name == PERSON_CLASS]
        ppe = [d for d in detections if d.class_name in PPE_ITEM_CLASSES]
        return people, ppe

    def assign_ppe_to_people(
        self,
        people_boxes: list[Detection],
        ppe_boxes: list[Detection],
        iou_threshold: float | None = None,
    ) -> list[PersonWithPPE]:
        """Assign PPE detections to persons by IoU > threshold (default 0.3)."""
        threshold = iou_threshold if iou_threshold is not None else self.iou_assign_threshold
        result: list[PersonWithPPE] = []

        for person in people_boxes:
            found: list[str] = []
            for ppe in ppe_boxes:
                if iou(person.bbox, ppe.bbox) > threshold:
                    if ppe.class_name not in found:
                        found.append(ppe.class_name)
            result.append(
                PersonWithPPE(
                    bbox=person.bbox,
                    confidence=person.confidence,
                    ppe_found=found,
                )
            )
        return result
