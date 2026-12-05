"""Typed inter-module data contracts for the Document Scanner pipeline.

Defines immutable-friendly dataclasses passed between ingestion, preprocessing,
edge detection, contour/line detection, scoring, perspective transformation,
enhancement, export, and the Streamlit presentation layer.

This module intentionally avoids any dependency on Streamlit so the computer
vision core remains completely headless and independently testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.exceptions import GeometryError


@dataclass(slots=True)
class ImageMetadata:
    """Metadata captured when loading and EXIF-normalizing an input image."""

    source_name: str = ""
    source_path: Path | None = None
    original_format: str | None = None
    raw_width: int = 0
    raw_height: int = 0
    width: int = 0
    height: int = 0
    channels: int = 3
    exif_orientation: int = 1
    exif_transposed: bool = False
    color_mode: str = "BGR"
    file_size_bytes: int | None = None

    @property
    def aspect_ratio(self) -> float:
        """Return width / height aspect ratio of the EXIF-corrected image."""
        if self.height <= 0:
            return 0.0
        return float(self.width) / float(self.height)

    @property
    def is_portrait(self) -> bool:
        """Return True when EXIF-corrected height exceeds width."""
        return self.height > self.width


@dataclass(slots=True)
class PreprocessedFrame:
    """Full-resolution retention plus working/padded frames for detection."""

    full_res_bgr: np.ndarray
    working_bgr: np.ndarray
    padded_bgr: np.ndarray
    gray: np.ndarray
    metadata: ImageMetadata
    blurred: np.ndarray | None = None
    scale_x: float = 1.0
    scale_y: float = 1.0
    padding_px: int = 0

    @property
    def full_res_shape(self) -> tuple[int, int]:
        """Return (height, width) of the full-resolution EXIF-corrected image."""
        return int(self.full_res_bgr.shape[0]), int(self.full_res_bgr.shape[1])

    @property
    def working_shape(self) -> tuple[int, int]:
        """Return (height, width) of the unpadded resized working image."""
        return int(self.working_bgr.shape[0]), int(self.working_bgr.shape[1])

    @property
    def padded_shape(self) -> tuple[int, int]:
        """Return (height, width) of the border-padded working image."""
        return int(self.padded_bgr.shape[0]), int(self.padded_bgr.shape[1])

    @staticmethod
    def _validate_points(points: Any) -> np.ndarray:
        """Convert and validate an (N, 2) finite coordinate array (allowing empty (0, 2))."""
        try:
            pts = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GeometryError(f"Invalid coordinate array: {exc}") from exc

        if pts.ndim != 2 or pts.shape[1] != 2:
            raise GeometryError(f"Expected (N, 2) coordinate array, got shape {pts.shape}.")

        if pts.shape[0] > 0 and not np.all(np.isfinite(pts)):
            raise GeometryError("Coordinate array contains non-finite values (NaN or Inf).")

        return pts

    def _validate_scale_factors(self) -> tuple[float, float]:
        """Validate that scale_x and scale_y are finite positive numbers."""
        validated: list[float] = []
        for name, value in (("scale_x", self.scale_x), ("scale_y", self.scale_y)):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise GeometryError(
                    f"Invalid scale factor {name}={value!r}: expected finite positive number."
                )
            try:
                fval = float(value)
            except OverflowError as exc:
                raise GeometryError(
                    f"Invalid scale factor {name}={value!r}: numeric overflow."
                ) from exc
            if not math.isfinite(fval) or fval <= 0.0:
                raise GeometryError(
                    f"Invalid scale factors ({self.scale_x}, {self.scale_y}) for coordinate mapping."
                )
            validated.append(fval)
        return validated[0], validated[1]

    def _validate_padding(self) -> float:
        """Validate that padding_px is a finite non-negative number."""
        value = self.padding_px
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise GeometryError(
                f"Invalid padding_px={value!r}: expected finite non-negative number."
            )
        try:
            fval = float(value)
        except OverflowError as exc:
            raise GeometryError(f"Invalid padding_px={value!r}: numeric overflow.") from exc
        if not math.isfinite(fval) or fval < 0.0:
            raise GeometryError(f"Invalid padding_px={value!r}: must be finite and >= 0.")
        return fval

    def map_padded_to_working(self, points: np.ndarray) -> np.ndarray:
        """Convert (N, 2) (x, y) coordinates from padded space to working space."""
        pad = self._validate_padding()
        pts = self._validate_points(points)
        if pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        return pts - pad

    def map_working_to_full_res(
        self, points: np.ndarray, *, clip: bool = True
    ) -> np.ndarray:
        """Convert (N, 2) (x, y) coordinates from working space to full-res space."""
        sx, sy = self._validate_scale_factors()
        pts = self._validate_points(points)

        if clip:
            if not isinstance(self.full_res_bgr, np.ndarray) or self.full_res_bgr.ndim < 2:
                raise GeometryError("Invalid full_res_bgr array for coordinate clipping.")
            h_full, w_full = self.full_res_shape
            if h_full <= 0 or w_full <= 0:
                raise GeometryError(
                    f"Invalid full_res_bgr dimensions ({h_full}, {w_full}) for coordinate clipping."
                )

        if pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)

        mapped = np.empty_like(pts, dtype=np.float64)
        mapped[:, 0] = pts[:, 0] / sx
        mapped[:, 1] = pts[:, 1] / sy

        if clip:
            mapped[:, 0] = np.clip(mapped[:, 0], 0.0, float(w_full - 1))
            mapped[:, 1] = np.clip(mapped[:, 1], 0.0, float(h_full - 1))
        return mapped

    def map_padded_to_full_res(
        self, points: np.ndarray, *, clip: bool = True
    ) -> np.ndarray:
        """Convert (N, 2) (x, y) coordinates from padded space to full-res space."""
        working_pts = self.map_padded_to_working(points)
        return self.map_working_to_full_res(working_pts, clip=clip)


@dataclass(slots=True)
class QuadCandidate:
    """Single quadrilateral boundary candidate and its scoring features."""

    corners: np.ndarray
    source: str
    area: float = 0.0
    area_ratio: float = 0.0
    rectangularity: float = 0.0
    edge_support: float = 0.0
    contrast_score: float = 0.0
    angle_score: float = 0.0
    area_prior_score: float = 0.0
    total_score: float = 0.0
    touches_boundary: bool = False
    touching_edges: tuple[str, ...] = ()
    is_clipped: bool = False
    feature_breakdown: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DetectionResult:
    """Result of document boundary detection, ranking, and confidence estimation."""

    success: bool
    corners_working: np.ndarray | None = None
    corners_full_res: np.ndarray | None = None
    confidence: float = 0.0
    is_confident: bool = False
    needs_manual_review: bool = True
    touches_boundary: bool = False
    is_clipped: bool = False
    selected_candidate: QuadCandidate | None = None
    candidates: list[QuadCandidate] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    fallback_used: bool = False
    timing_ms: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class EnhancementResult:
    """Output of a classical document enhancement operation."""

    image: np.ndarray
    mode: str
    parameters: dict[str, Any] = field(default_factory=dict)
    shadow_corrected: bool = False
    is_binary: bool = False
    timing_ms: float = 0.0


@dataclass(slots=True)
class PipelineArtifacts:
    """Intermediate images and timings retained for visualization and diagnostics."""

    preprocessed: PreprocessedFrame | None = None
    sobel_gx: np.ndarray | None = None
    sobel_gy: np.ndarray | None = None
    sobel_magnitude: np.ndarray | None = None
    sobel_orientation: np.ndarray | None = None
    canny_edges: np.ndarray | None = None
    morphology_edges: np.ndarray | None = None
    contour_overlay: np.ndarray | None = None
    corner_overlay: np.ndarray | None = None
    warped_raw: np.ndarray | None = None
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class ScanResult:
    """Complete end-to-end result produced by the scanner pipeline."""

    metadata: ImageMetadata
    detection: DetectionResult
    warped_image: np.ndarray | None = None
    enhancement: EnhancementResult | None = None
    rotation_degrees: int = 0
    output_size: tuple[int, int] | None = None
    manual_override: bool = False
    artifacts: PipelineArtifacts | None = None
    total_timing_ms: float = 0.0

    @property
    def final_image(self) -> np.ndarray | None:
        """Return enhanced image when available, otherwise the warped image."""
        if self.enhancement is not None:
            return self.enhancement.image
        return self.warped_image


__all__ = [
    "ImageMetadata",
    "PreprocessedFrame",
    "QuadCandidate",
    "DetectionResult",
    "EnhancementResult",
    "PipelineArtifacts",
    "ScanResult",
]
