"""Resolve video source strings (webcam, RTSP, file) to OpenCV capture parameters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class SourceKind(Enum):
    WEBCAM = "webcam"
    FILE = "file"
    RTSP = "rtsp"
    HTTP = "http"


@dataclass
class ResolvedSource:
    """Parsed video source."""

    raw: str
    kind: SourceKind
    capture_arg: int | str
    display_name: str
    index: int | None = None


_WEBCAM_ALIASES = frozenset(
    {"webcam", "camera", "usb", "default", "cam"}
)
_WEBCAM_PATTERN = re.compile(
    r"^(?:webcam|camera|usb|cam)[:\s#]?(\d+)?$",
    re.IGNORECASE,
)


def resolve_source(source: str) -> ResolvedSource:
    """
    Parse user-facing source string.

    Supported webcam forms:
      - webcam, camera, default  -> index 0
      - webcam:0, camera:1, usb:0
      - 0, 1, 2  (numeric index only)
    """
    raw = source.strip()
    if not raw:
        raise ValueError("Empty video source")

    lower = raw.lower()

    if lower in _WEBCAM_ALIASES:
        return ResolvedSource(
            raw=raw,
            kind=SourceKind.WEBCAM,
            capture_arg=0,
            display_name="Веб-камера (0)",
            index=0,
        )

    match = _WEBCAM_PATTERN.match(raw)
    if match:
        idx = int(match.group(1)) if match.group(1) is not None else 0
        return ResolvedSource(
            raw=raw,
            kind=SourceKind.WEBCAM,
            capture_arg=idx,
            display_name=f"Веб-камера ({idx})",
            index=idx,
        )

    if raw.isdigit():
        idx = int(raw)
        return ResolvedSource(
            raw=raw,
            kind=SourceKind.WEBCAM,
            capture_arg=idx,
            display_name=f"Веб-камера ({idx})",
            index=idx,
        )

    if lower.endswith((".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv")):
        return ResolvedSource(
            raw=raw,
            kind=SourceKind.FILE,
            capture_arg=raw,
            display_name=raw,
        )

    if lower.startswith("rtsp://"):
        return ResolvedSource(
            raw=raw,
            kind=SourceKind.RTSP,
            capture_arg=raw,
            display_name=raw,
        )

    if lower.startswith(("http://", "https://")):
        return ResolvedSource(
            raw=raw,
            kind=SourceKind.HTTP,
            capture_arg=raw,
            display_name=raw,
        )

    # Paths with backslashes or drive letters (Windows)
    if ":\\" in raw or raw.startswith(("/", "./", "../")):
        return ResolvedSource(
            raw=raw,
            kind=SourceKind.FILE,
            capture_arg=raw,
            display_name=raw,
        )

    # Fallback: treat as file/path string
    return ResolvedSource(
        raw=raw,
        kind=SourceKind.FILE,
        capture_arg=raw,
        display_name=raw,
    )


def canonical_webcam_source(index: int = 0) -> str:
    """Stable string stored in config.json for a webcam index."""
    return f"webcam:{index}"
