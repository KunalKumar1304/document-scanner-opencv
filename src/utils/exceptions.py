"""Custom exception hierarchy for the Document Scanner application.

All domain-specific exceptions inherit from :class:`ScannerError` so callers
(headless pipelines, CLI scripts, and the Streamlit UI) can handle scanner
failures uniformly or catch granular failure categories.
"""

from __future__ import annotations

from typing import Any


class ScannerError(Exception):
    """Base exception for all Document Scanner errors."""

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context) if context is not None else {}


class ConfigurationError(ScannerError, ValueError):
    """Raised when configuration loading or schema validation fails."""


class ImageLoadError(ScannerError):
    """Raised when an input image cannot be read or decoded."""


class InvalidImageError(ScannerError):
    """Raised when an image fails dimension, channel, or content validation."""


class DetectionFailedError(ScannerError):
    """Raised when automatic document boundary detection yields no valid quad."""


class GeometryError(ScannerError):
    """Raised on invalid corner coordinates, degeneracy, or homography failure."""


class ExportError(ScannerError):
    """Raised when exporting scanned pages to PNG, JPEG, or PDF fails."""


__all__ = [
    "ScannerError",
    "ConfigurationError",
    "ImageLoadError",
    "InvalidImageError",
    "DetectionFailedError",
    "GeometryError",
    "ExportError",
]
