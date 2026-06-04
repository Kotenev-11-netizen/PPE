"""Detect available USB webcams on the system."""

from __future__ import annotations

import sys

from utils.logger import setup_logger
from utils.source_resolver import canonical_webcam_source

logger = setup_logger(__name__)


def _opencv_backend() -> int:
    """Prefer DirectShow on Windows for built-in webcams."""
    if sys.platform == "win32":
        import cv2

        return cv2.CAP_DSHOW
    import cv2

    return cv2.CAP_ANY


def probe_webcam(index: int, warmup_reads: int = 3) -> bool:
    """Return True if camera index opens and returns a valid frame."""
    import cv2

    backend = _opencv_backend()
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return False

    ok = False
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(warmup_reads):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                ok = True
                break
    finally:
        cap.release()
    return ok


def scan_webcams(max_index: int = 5) -> list[tuple[int, str]]:
    """
    Scan indices 0..max_index-1.
    Returns list of (index, canonical source string).
    """
    found: list[tuple[int, str]] = []
    for idx in range(max_index):
        try:
            if probe_webcam(idx):
                src = canonical_webcam_source(idx)
                found.append((idx, src))
                logger.info("Webcam found: index %d -> %s", idx, src)
        except Exception as exc:
            logger.debug("Webcam probe %d failed: %s", idx, exc)
    return found
