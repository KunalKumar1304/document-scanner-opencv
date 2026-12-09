"""Classical Sobel gradient analysis for the Document Scanner.

Computes independent horizontal (Gx) and vertical (Gy) Sobel derivatives,
gradient magnitude (Euclidean L2 or weighted L1), and gradient orientation maps
from 2D grayscale images, 3-channel BGR images, or Phase 2 PreprocessedFrames.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import cv2
import numpy as np

from src.preprocessing.transform import to_grayscale
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import PipelineArtifacts, PreprocessedFrame

_VALID_SOBEL_KSIZES = {1, 3, 5, 7}
_VALID_COMBINE_MODES = {"magnitude", "weighted"}


@dataclass(slots=True)
class SobelResult:
    """Outputs of independent Sobel derivative and gradient computations."""

    gx: np.ndarray
    gy: np.ndarray
    magnitude: np.ndarray
    magnitude_raw: np.ndarray
    orientation: np.ndarray
    combine_mode: str


def _is_int(value: Any) -> bool:
    """Return True if value is an integer (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller config dictionary or load the validated default config."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _extract_gray_uint8(
    image: np.ndarray | PreprocessedFrame,
    *,
    prefer_blurred: bool = True,
) -> np.ndarray:
    """Validate an image or PreprocessedFrame and return a contiguous 2D uint8 array."""
    if isinstance(image, PreprocessedFrame):
        candidate = (
            image.blurred
            if (prefer_blurred and image.blurred is not None)
            else image.gray
        )
        if not isinstance(candidate, np.ndarray):
            raise InvalidImageError(
                "PreprocessedFrame grayscale/blurred buffer must be a numpy.ndarray."
            )
        if candidate.size == 0 or candidate.dtype != np.uint8 or candidate.ndim != 2:
            raise InvalidImageError(
                "PreprocessedFrame grayscale/blurred buffer must be a non-empty 2D uint8 array, "
                f"got shape={getattr(candidate, 'shape', None)}, dtype={getattr(candidate, 'dtype', None)}."
            )
        return np.ascontiguousarray(candidate, dtype=np.uint8)

    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Expected numpy.ndarray or PreprocessedFrame, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError("Image array is empty.")
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 image array, got dtype={image.dtype}."
        )
    if image.ndim == 2:
        return np.ascontiguousarray(image, dtype=np.uint8)
    if image.ndim == 3 and image.shape[2] == 3:
        return to_grayscale(np.ascontiguousarray(image, dtype=np.uint8))

    raise InvalidImageError(
        f"Expected 2D grayscale or 3-channel (H, W, 3) BGR image, got shape {image.shape}."
    )


def _validate_gradient_pair(
    gx: np.ndarray,
    gy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate matching 2D finite numeric gradient arrays and return float64 views."""
    for name, arr in (("gx", gx), ("gy", gy)):
        if not isinstance(arr, np.ndarray):
            raise InvalidImageError(
                f"Expected {name} to be a numpy.ndarray, got {type(arr).__name__}."
            )
        if arr.size == 0:
            raise InvalidImageError(f"Gradient array '{name}' is empty.")
        if arr.ndim != 2:
            raise InvalidImageError(
                f"Expected 2D gradient array '{name}', got shape {arr.shape}."
            )
        if arr.dtype == np.bool_ or not (
            np.issubdtype(arr.dtype, np.floating)
            or np.issubdtype(arr.dtype, np.integer)
        ):
            raise InvalidImageError(
                f"Gradient array '{name}' must have numeric dtype, got {arr.dtype}."
            )

    if gx.shape != gy.shape:
        raise InvalidImageError(
            f"Gradient shapes do not match: gx={gx.shape}, gy={gy.shape}."
        )

    gx_f64 = np.ascontiguousarray(gx, dtype=np.float64)
    gy_f64 = np.ascontiguousarray(gy, dtype=np.float64)

    if not np.all(np.isfinite(gx_f64)) or not np.all(np.isfinite(gy_f64)):
        raise InvalidImageError("Gradient arrays contain non-finite values (NaN or Inf).")

    return gx_f64, gy_f64


def _resolve_sobel_params(
    config: dict[str, Any] | None,
    *,
    ksize: int | None,
    dx_order: int | None,
    dy_order: int | None,
    scale: float | None,
    delta: float | None,
    combine_mode: str | None = None,
) -> tuple[int, int, int, float, float, str]:
    """Resolve and validate Sobel derivative and combination parameters."""
    cfg = _resolve_config_dict(config)

    eff_ksize = (
        ksize
        if ksize is not None
        else get_config_value(cfg, "edge_detection.sobel.ksize", 3)
    )
    if not _is_int(eff_ksize) or eff_ksize not in _VALID_SOBEL_KSIZES:
        raise ConfigurationError(
            f"edge_detection.sobel.ksize must be one of {sorted(_VALID_SOBEL_KSIZES)}, "
            f"got {eff_ksize!r}."
        )

    eff_dx = (
        dx_order
        if dx_order is not None
        else get_config_value(cfg, "edge_detection.sobel.dx_order", 1)
    )
    eff_dy = (
        dy_order
        if dy_order is not None
        else get_config_value(cfg, "edge_detection.sobel.dy_order", 1)
    )
    if not _is_int(eff_dx) or eff_dx < 1 or not _is_int(eff_dy) or eff_dy < 1:
        raise ConfigurationError(
            "edge_detection.sobel.dx_order and dy_order must be integers >= 1 "
            f"for independent Gx/Gy computation, got dx_order={eff_dx!r}, dy_order={eff_dy!r}."
        )

    # OpenCV cv::getSobelKernels requires order <= 2 for ksize=1 and order < ksize for ksize >= 3
    max_order = 2 if eff_ksize == 1 else eff_ksize - 1
    if eff_dx > max_order or eff_dy > max_order:
        raise ConfigurationError(
            f"Sobel derivative orders (dx_order={eff_dx}, dy_order={eff_dy}) exceed "
            f"maximum supported order {max_order} for ksize={eff_ksize}."
        )

    eff_scale = (
        scale
        if scale is not None
        else get_config_value(cfg, "edge_detection.sobel.scale", 1.0)
    )
    if not _is_real_number(eff_scale) or float(eff_scale) <= 0.0:
        raise ConfigurationError(
            f"edge_detection.sobel.scale must be a finite number > 0, got {eff_scale!r}."
        )

    eff_delta = (
        delta
        if delta is not None
        else get_config_value(cfg, "edge_detection.sobel.delta", 0.0)
    )
    if not _is_real_number(eff_delta):
        raise ConfigurationError(
            f"edge_detection.sobel.delta must be a finite number, got {eff_delta!r}."
        )

    eff_mode = (
        combine_mode
        if combine_mode is not None
        else get_config_value(cfg, "edge_detection.sobel.combine_mode", "magnitude")
    )
    if not isinstance(eff_mode, str) or eff_mode not in _VALID_COMBINE_MODES:
        raise ConfigurationError(
            f"edge_detection.sobel.combine_mode must be one of {sorted(_VALID_COMBINE_MODES)}, "
            f"got {eff_mode!r}."
        )

    return (
        int(eff_ksize),
        int(eff_dx),
        int(eff_dy),
        float(eff_scale),
        float(eff_delta),
        eff_mode,
    )


def compute_sobel_gradients(
    image: np.ndarray | PreprocessedFrame,
    *,
    config: dict[str, Any] | None = None,
    ksize: int | None = None,
    dx_order: int | None = None,
    dy_order: int | None = None,
    scale: float | None = None,
    delta: float | None = None,
    prefer_blurred: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute independent horizontal (Gx) and vertical (Gy) Sobel derivatives.

    Uses ``cv2.CV_64F`` depth so negative and positive gradient responses are
    preserved accurately without uint8 clipping.
    """
    if not isinstance(prefer_blurred, bool):
        raise ConfigurationError(
            f"prefer_blurred must be a boolean, got {prefer_blurred!r}."
        )

    gray = _extract_gray_uint8(image, prefer_blurred=prefer_blurred)
    eff_ksize, eff_dx, eff_dy, eff_scale, eff_delta, _ = _resolve_sobel_params(
        config,
        ksize=ksize,
        dx_order=dx_order,
        dy_order=dy_order,
        scale=scale,
        delta=delta,
    )

    try:
        gx = cv2.Sobel(
            gray,
            cv2.CV_64F,
            eff_dx,
            0,
            ksize=eff_ksize,
            scale=eff_scale,
            delta=eff_delta,
        )
        gy = cv2.Sobel(
            gray,
            cv2.CV_64F,
            0,
            eff_dy,
            ksize=eff_ksize,
            scale=eff_scale,
            delta=eff_delta,
        )
    except cv2.error as exc:
        raise ConfigurationError(
            f"OpenCV Sobel failed for ksize={eff_ksize}, dx_order={eff_dx}, "
            f"dy_order={eff_dy}: {exc}"
        ) from exc

    return (
        np.ascontiguousarray(gx, dtype=np.float64),
        np.ascontiguousarray(gy, dtype=np.float64),
    )


def _compute_raw_gradient_magnitude(
    gx_f64: np.ndarray,
    gy_f64: np.ndarray,
    *,
    combine_mode: str,
    weight_x: float,
    weight_y: float,
) -> np.ndarray:
    """Compute unnormalized float64 gradient magnitude from validated arrays."""
    if not isinstance(combine_mode, str) or combine_mode not in _VALID_COMBINE_MODES:
        raise ConfigurationError(
            f"combine_mode must be one of {sorted(_VALID_COMBINE_MODES)}, got {combine_mode!r}."
        )

    if combine_mode == "magnitude":
        raw = np.hypot(gx_f64, gy_f64)
    else:
        if (
            not _is_real_number(weight_x)
            or float(weight_x) < 0.0
            or not _is_real_number(weight_y)
            or float(weight_y) < 0.0
        ):
            raise ConfigurationError(
                f"weight_x and weight_y must be finite numbers >= 0, got ({weight_x!r}, {weight_y!r})."
            )
        wx = float(weight_x)
        wy = float(weight_y)
        if wx + wy <= 0.0:
            raise ConfigurationError(
                "weight_x + weight_y must be > 0 when combine_mode='weighted'."
            )
        raw = wx * np.abs(gx_f64) + wy * np.abs(gy_f64)

    return np.ascontiguousarray(raw, dtype=np.float64)


def _magnitude_to_uint8(raw_magnitude: np.ndarray, *, normalize: bool) -> np.ndarray:
    """Convert raw float64 gradient magnitude into a contiguous uint8 [0, 255] image."""
    if not isinstance(normalize, bool):
        raise ConfigurationError(f"normalize must be a boolean, got {normalize!r}.")

    if normalize:
        max_val = float(raw_magnitude.max())
        if max_val <= 0.0:
            return np.zeros(raw_magnitude.shape, dtype=np.uint8)
        scaled = np.rint((raw_magnitude / max_val) * 255.0)
        return np.ascontiguousarray(np.clip(scaled, 0.0, 255.0), dtype=np.uint8)

    return np.ascontiguousarray(
        np.clip(np.rint(raw_magnitude), 0.0, 255.0),
        dtype=np.uint8,
    )


def compute_gradient_magnitude(
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    combine_mode: str = "magnitude",
    normalize: bool = True,
    weight_x: float = 0.5,
    weight_y: float = 0.5,
) -> np.ndarray:
    """Combine horizontal and vertical gradients into a uint8 magnitude map."""
    gx_f64, gy_f64 = _validate_gradient_pair(gx, gy)
    raw = _compute_raw_gradient_magnitude(
        gx_f64,
        gy_f64,
        combine_mode=combine_mode,
        weight_x=weight_x,
        weight_y=weight_y,
    )
    return _magnitude_to_uint8(raw, normalize=normalize)


def compute_gradient_orientation(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Compute gradient orientation angle map in radians [-pi, pi] as float32."""
    gx_f64, gy_f64 = _validate_gradient_pair(gx, gy)
    orientation = np.arctan2(gy_f64, gx_f64).astype(np.float32)
    orientation[(gx_f64 == 0.0) & (gy_f64 == 0.0)] = 0.0
    return np.ascontiguousarray(orientation, dtype=np.float32)


def detect_sobel_edges(
    image: np.ndarray | PreprocessedFrame,
    *,
    config: dict[str, Any] | None = None,
    ksize: int | None = None,
    dx_order: int | None = None,
    dy_order: int | None = None,
    scale: float | None = None,
    delta: float | None = None,
    combine_mode: str | None = None,
    normalize: bool = True,
    weight_x: float = 0.5,
    weight_y: float = 0.5,
    prefer_blurred: bool = True,
    artifacts: PipelineArtifacts | None = None,
) -> SobelResult:
    """Run independent Sobel Gx/Gy gradient analysis and optional artifact recording."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )
    if not isinstance(normalize, bool):
        raise ConfigurationError(f"normalize must be a boolean, got {normalize!r}.")

    t0 = time.perf_counter()

    _, _, _, _, _, eff_mode = _resolve_sobel_params(
        config,
        ksize=ksize,
        dx_order=dx_order,
        dy_order=dy_order,
        scale=scale,
        delta=delta,
        combine_mode=combine_mode,
    )

    gx, gy = compute_sobel_gradients(
        image,
        config=config,
        ksize=ksize,
        dx_order=dx_order,
        dy_order=dy_order,
        scale=scale,
        delta=delta,
        prefer_blurred=prefer_blurred,
    )
    raw_mag = _compute_raw_gradient_magnitude(
        gx,
        gy,
        combine_mode=eff_mode,
        weight_x=weight_x,
        weight_y=weight_y,
    )
    magnitude = _magnitude_to_uint8(raw_mag, normalize=normalize)
    orientation = compute_gradient_orientation(gx, gy)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if artifacts is not None:
        artifacts.sobel_gx = gx
        artifacts.sobel_gy = gy
        artifacts.sobel_magnitude = magnitude
        artifacts.sobel_orientation = orientation
        artifacts.stage_timings_ms["sobel"] = elapsed_ms

    return SobelResult(
        gx=gx,
        gy=gy,
        magnitude=magnitude,
        magnitude_raw=raw_mag,
        orientation=orientation,
        combine_mode=eff_mode,
    )


__all__ = [
    "SobelResult",
    "compute_sobel_gradients",
    "compute_gradient_magnitude",
    "compute_gradient_orientation",
    "detect_sobel_edges",
]
