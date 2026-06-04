"""Video stream capture with automatic reconnection."""

from __future__ import annotations

import sys
import time
from typing import Callable

import cv2
import numpy as np

from utils.logger import setup_logger
from utils.source_resolver import ResolvedSource, SourceKind, resolve_source

logger = setup_logger(__name__)


class VideoCaptureManager:
    """Supports RTSP, local files, and USB webcams with auto-reconnect."""

    def __init__(
        self,
        source: str,
        reconnect_interval_sec: float = 5.0,
        on_connection_lost: Callable[[str], None] | None = None,
        webcam_width: int = 1280,
        webcam_height: int = 720,
        webcam_warmup_frames: int = 8,
    ) -> None:
        self.source = source
        self.reconnect_interval_sec = reconnect_interval_sec
        self.on_connection_lost = on_connection_lost
        self.webcam_width = webcam_width
        self.webcam_height = webcam_height
        self.webcam_warmup_frames = webcam_warmup_frames

        self._resolved: ResolvedSource = resolve_source(source)
        self._cap: cv2.VideoCapture | None = None
        self._last_reconnect_attempt = 0.0
        self._is_file = self._resolved.kind == SourceKind.FILE
        self._is_webcam = self._resolved.kind == SourceKind.WEBCAM
        self._connected = False

    @staticmethod
    def _opencv_backend() -> int:
        if sys.platform == "win32":
            return cv2.CAP_DSHOW
        return cv2.CAP_ANY

    def _create_capture(self) -> cv2.VideoCapture:
        arg = self._resolved.capture_arg
        if self._is_webcam:
            assert isinstance(arg, int)
            return cv2.VideoCapture(arg, self._opencv_backend())
        return cv2.VideoCapture(arg)

    def _configure_webcam(self) -> None:
        if self._cap is None or not self._is_webcam:
            return
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.webcam_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.webcam_height)
        # Warm-up: first frames from USB cameras are often black/empty
        for i in range(self.webcam_warmup_frames):
            ret, frame = self._cap.read()
            if ret and frame is not None:
                logger.debug("Webcam warm-up frame %d OK (%dx%d)", i + 1, frame.shape[1], frame.shape[0])

    def _open_capture(self) -> bool:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        try:
            self._cap = self._create_capture()
            if self._cap is not None and self._cap.isOpened():
                if self._is_webcam:
                    self._configure_webcam()
                self._connected = True
                logger.info(
                    "Connected to %s (%s)",
                    self._resolved.display_name,
                    self._resolved.kind.value,
                )
                return True
        except Exception as exc:
            logger.error("Failed to open source %s: %s", self.source, exc)

        self._connected = False
        return False

    def connect(self) -> bool:
        """Open the video source."""
        return self._open_capture()

    def disconnect(self) -> None:
        """Release capture resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        """
        Read one frame. For RTSP/webcam, attempts reconnect on failure.
        Returns (success, frame).
        """
        if self._cap is None or not self._cap.isOpened():
            if not self._try_reconnect():
                return False, None

        assert self._cap is not None
        ret, frame = self._cap.read()

        if ret and frame is not None and frame.size > 0:
            return True, frame

        if self._is_file:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
            if ret and frame is not None:
                return True, frame
            return False, None

        if self._is_webcam:
            # Single retry before reconnect (USB glitch)
            ret, frame = self._cap.read()
            if ret and frame is not None and frame.size > 0:
                return True, frame

        self._handle_connection_lost()
        return False, None

    def _handle_connection_lost(self) -> None:
        self._connected = False
        msg = f"Connection lost: {self._resolved.display_name}"
        logger.warning(msg)
        if self.on_connection_lost:
            self.on_connection_lost(msg)
        self._try_reconnect()

    def _try_reconnect(self) -> bool:
        if self._is_file:
            return self._open_capture()

        now = time.time()
        if now - self._last_reconnect_attempt < self.reconnect_interval_sec:
            return False

        self._last_reconnect_attempt = now
        logger.info("Reconnecting to %s ...", self._resolved.display_name)
        return self._open_capture()

    @property
    def is_connected(self) -> bool:
        return self._connected and self._cap is not None and self._cap.isOpened()

    @property
    def is_webcam(self) -> bool:
        return self._is_webcam
