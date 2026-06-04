"""Video display widget with overlay annotations."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from core.decision_engine import Violation


class VideoWidget(QGraphicsView):
    """Displays video frames with person bounding boxes and violation labels."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #1e1e1e;")
        self._last_frame: np.ndarray | None = None

    def update_frame(
        self,
        frame: np.ndarray,
        people_compliant: list[tuple[tuple[int, int, int, int], list[str]]] | None = None,
        violations: list[Violation] | None = None,
    ) -> None:
        """
        Draw overlays on frame and display.
        people_compliant: list of (bbox, ppe_found) for green boxes
        violations: list of Violation for red boxes
        """
        display = frame.copy()
        people_compliant = people_compliant or []
        violations = violations or []

        violation_bboxes = {v.person_bbox for v in violations}

        for bbox, ppe_found in people_compliant:
            if bbox in violation_bboxes:
                continue
            self._draw_box(display, bbox, (0, 200, 0), f"OK: {', '.join(ppe_found) or '-'}")

        for v in violations:
            label = f"Missing: {', '.join(v.missing_ppe)}"
            self._draw_box(display, v.person_bbox, (0, 0, 255), label)

        self._last_frame = display
        self._show_image(display)

    def _draw_box(
        self,
        img: np.ndarray,
        bbox: tuple[int, int, int, int],
        color: tuple[int, int, int],
        label: str,
    ) -> None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            label[:60],
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    def _show_image(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg.copy())
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(0, 0, w, h)
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    def get_last_frame(self) -> np.ndarray | None:
        return self._last_frame

    def show_placeholder(self, text: str = "No video") -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            img,
            text,
            (80, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),
            2,
        )
        self._show_image(img)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._pixmap_item.pixmap() is not None and not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
