"""Classical Canny edge detection (fixed, adaptive, and multi-channel fusion).

Supports fixed thresholds, adaptive median Canny, adaptive Otsu Canny, and
multi-channel fusion across Grayscale, LAB (L, a, b), and HSV (S) channels
for isoluminant document-background scenes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import cv2
import numpy as np

from src.preprocessing.transform import (
    apply_bilateral_filter,
    apply_gaussian_blur,
    convert_color_spaces,
    to_grayscale,
)
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.logger import get_logger
from src.utils.types import PipelineArtifacts, PreprocessedFrame

logger = get_logger(__name__)

_VALID_BASE_MODES = {"fixed", "adaptive_median", "adaptive_otsu"}
_VALID_CANNY_MODES = _VALID_BASE_MODES | {"multi_channel"}
_VALID_APERTURE_SIZES = {3, 5, 7}


@dataclass(slots=True)
class CannyResult:
    """Outputs and threshold diagnostics of Canny edge detection."""

    edges: np.ndarray
    mode: str
    base_mode: str
    fusion_enabled: bool
    low_threshold: float
    high_threshold: float
    channels_used: tuple[str, ...]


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


def _validate_2d_uint8(image: np.ndarray, *, name: str = "image") -> np.ndarray:
    """Validate a non-empty 2D uint8 array and return a contiguous view or copy."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Expected {name} to be numpy.ndarray, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError(f"Array '{name}' is empty.")
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 array for '{name}', got dtype={image.dtype}."
        )
    if image.ndim != 2:
        raise InvalidImageError(
            f"Expected 2D array for '{name}', got shape {image.shape}."
        )
    return np.ascontiguousarray(image, dtype=np.uint8)


def _validate_image_or_frame(
    image: np.ndarray | PreprocessedFrame,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Extract contiguous (gray_2d, bgr_3d_or_none, gray_already_smoothed)."""
    if isinstance(image, PreprocessedFrame):
        if image.blurred is not None:
            gray_u8 = _validate_2d_uint8(image.blurred, name="PreprocessedFrame.blurred")
            gray_smoothed = True
        else:
            gray_u8 = _validate_2d_uint8(image.gray, name="PreprocessedFrame.gray")
            gray_smoothed = False

        bgr = image.padded_bgr
        if (
            not isinstance(bgr, np.ndarray)
            or bgr.size == 0
            or bgr.dtype != np.uint8
            or bgr.ndim != 3
            or bgr.shape[2] != 3
        ):
            raise InvalidImageError(
                "PreprocessedFrame.padded_bgr must be a non-empty (H, W, 3) uint8 array."
            )
        if bgr.shape[:2] != gray_u8.shape:
            raise InvalidImageError(
                f"PreprocessedFrame shape mismatch: padded_bgr={bgr.shape[:2]}, "
                f"gray={gray_u8.shape}."
            )
        return gray_u8, np.ascontiguousarray(bgr, dtype=np.uint8), gray_smoothed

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
        return np.ascontiguousarray(image, dtype=np.uint8), None, False
    if image.ndim == 3 and image.shape[2] == 3:
        bgr_u8 = np.ascontiguousarray(image, dtype=np.uint8)
        return to_grayscale(bgr_u8), bgr_u8, False

    raise InvalidImageError(
        f"Expected 2D grayscale or 3-channel (H, W, 3) BGR image, got shape {image.shape}."
    )


def _finalize_threshold_pair(low: float, high: float) -> tuple[float, float]:
    """Clamp thresholds to [0, 255] and guarantee 0 <= low < high <= 255."""
    lo = float(int(max(0, min(255, round(low)))))
    hi = float(int(max(0, min(255, round(high)))))
    if hi <= lo:
        if lo >= 255.0:
            lo = 254.0
            hi = 255.0
        else:
            hi = lo + 1.0
    return lo, hi


def _validate_canny_common(
    aperture_size: int,
    l2_gradient: bool,
) -> tuple[int, bool]:
    """Validate Canny aperture size and L2 gradient flag."""
    if not _is_int(aperture_size) or aperture_size not in _VALID_APERTURE_SIZES:
        raise ConfigurationError(
            f"edge_detection.canny.aperture_size must be 3, 5, or 7, got {aperture_size!r}."
        )
    if not isinstance(l2_gradient, bool):
        raise ConfigurationError(
            f"edge_detection.canny.l2_gradient must be a boolean, got {l2_gradient!r}."
        )
    return int(aperture_size), l2_gradient


def _validate_fixed_thresholds(
    low_threshold: float | int,
    high_threshold: float | int,
) -> tuple[float, float]:
    """Validate fixed Canny thresholds satisfying 0 <= low < high."""
    if (
        not _is_real_number(low_threshold)
        or not _is_real_number(high_threshold)
        or float(low_threshold) < 0.0
        or float(high_threshold) <= float(low_threshold)
    ):
        raise ConfigurationError(
            "edge_detection.canny thresholds must satisfy 0 <= low_threshold < high_threshold, "
            f"got low={low_threshold!r}, high={high_threshold!r}."
        )
    return float(low_threshold), float(high_threshold)


def _validate_sigma(sigma: float) -> float:
    """Validate adaptive median Canny sigma in (0, 1)."""
    if not _is_real_number(sigma) or not (0.0 < float(sigma) < 1.0):
        raise ConfigurationError(
            f"edge_detection.canny.sigma must be a finite number in (0, 1), got {sigma!r}."
        )
    return float(sigma)


def _run_cv_canny(
    gray_2d: np.ndarray,
    *,
    low_threshold: float,
    high_threshold: float,
    aperture_size: int,
    l2_gradient: bool,
) -> np.ndarray:
    """Execute cv2.Canny with constant-image short-circuit and uint8 guarantee."""
    if int(gray_2d.min()) == int(gray_2d.max()):
        return np.zeros(gray_2d.shape, dtype=np.uint8)

    edges = cv2.Canny(
        gray_2d,
        float(low_threshold),
        float(high_threshold),
        apertureSize=int(aperture_size),
        L2gradient=bool(l2_gradient),
    )
    return np.ascontiguousarray(edges, dtype=np.uint8)


def compute_adaptive_median_thresholds(
    gray: np.ndarray,
    *,
    sigma: float = 0.33,
) -> tuple[float, float]:
    """Compute bounded, strictly separated median-based Canny thresholds."""
    gray_2d = _validate_2d_uint8(gray, name="gray")
    eff_sigma = _validate_sigma(sigma)
    median_val = float(np.median(gray_2d))
    low = (1.0 - eff_sigma) * median_val
    high = (1.0 + eff_sigma) * median_val
    return _finalize_threshold_pair(low, high)


def compute_adaptive_otsu_thresholds(gray: np.ndarray) -> tuple[float, float]:
    """Compute bounded, strictly separated Otsu-based Canny thresholds."""
    gray_2d = _validate_2d_uint8(gray, name="gray")
    otsu_val, _ = cv2.threshold(
        gray_2d,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    high = float(otsu_val)
    low = 0.5 * high
    return _finalize_threshold_pair(low, high)


def detect_canny_fixed(
    image: np.ndarray | PreprocessedFrame,
    *,
    low_threshold: float | int = 50,
    high_threshold: float | int = 150,
    aperture_size: int = 3,
    l2_gradient: bool = False,
) -> np.ndarray:
    """Run fixed-threshold Canny edge detection on an image or PreprocessedFrame."""
    gray_2d, _, _ = _validate_image_or_frame(image)
    lo, hi = _validate_fixed_thresholds(low_threshold, high_threshold)
    eff_ap, eff_l2 = _validate_canny_common(aperture_size, l2_gradient)
    return _run_cv_canny(
        gray_2d,
        low_threshold=lo,
        high_threshold=hi,
        aperture_size=eff_ap,
        l2_gradient=eff_l2,
    )


def detect_canny_adaptive_median(
    image: np.ndarray | PreprocessedFrame,
    *,
    sigma: float = 0.33,
    aperture_size: int = 3,
    l2_gradient: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Run median-adaptive Canny edge detection, returning (edges, low, high)."""
    gray_2d, _, _ = _validate_image_or_frame(image)
    eff_ap, eff_l2 = _validate_canny_common(aperture_size, l2_gradient)
    lo, hi = compute_adaptive_median_thresholds(gray_2d, sigma=sigma)
    edges = _run_cv_canny(
        gray_2d,
        low_threshold=lo,
        high_threshold=hi,
        aperture_size=eff_ap,
        l2_gradient=eff_l2,
    )
    return edges, lo, hi


def detect_canny_adaptive_otsu(
    image: np.ndarray | PreprocessedFrame,
    *,
    aperture_size: int = 3,
    l2_gradient: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Run Otsu-adaptive Canny edge detection, returning (edges, low, high)."""
    gray_2d, _, _ = _validate_image_or_frame(image)
    eff_ap, eff_l2 = _validate_canny_common(aperture_size, l2_gradient)
    lo, hi = compute_adaptive_otsu_thresholds(gray_2d)
    edges = _run_cv_canny(
        gray_2d,
        low_threshold=lo,
        high_threshold=hi,
        aperture_size=eff_ap,
        l2_gradient=eff_l2,
    )
    return edges, lo, hi


def _smooth_channel(channel_2d: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Apply Phase 2 configured smoothing (bilateral or Gaussian) to a 2D channel."""
    bilateral_enabled = get_config_value(cfg, "preprocessing.bilateral_filter.enabled", False)
    if not isinstance(bilateral_enabled, bool):
        raise ConfigurationError(
            f"preprocessing.bilateral_filter.enabled must be a boolean, got {bilateral_enabled!r}."
        )
    if bilateral_enabled:
        b_d = get_config_value(cfg, "preprocessing.bilateral_filter.d", 9)
        b_sc = get_config_value(cfg, "preprocessing.bilateral_filter.sigma_color", 75.0)
        b_ss = get_config_value(cfg, "preprocessing.bilateral_filter.sigma_space", 75.0)
        return apply_bilateral_filter(channel_2d, d=b_d, sigma_color=b_sc, sigma_space=b_ss)

    g_ksize = get_config_value(cfg, "preprocessing.gaussian_blur.ksize", [5, 5])
    g_sx = get_config_value(cfg, "preprocessing.gaussian_blur.sigma_x", 0.0)
    g_sy = get_config_value(cfg, "preprocessing.gaussian_blur.sigma_y", 0.0)
    return apply_gaussian_blur(channel_2d, ksize=g_ksize, sigma_x=g_sx, sigma_y=g_sy)


def _run_base_mode_on_2d(
    gray_2d: np.ndarray,
    *,
    base_mode: str,
    low_threshold: float,
    high_threshold: float,
    sigma: float,
    aperture_size: int,
    l2_gradient: bool,
) -> tuple[np.ndarray, float, float]:
    """Dispatch single-channel Canny thresholding using a validated base mode."""
    if base_mode == "fixed":
        edges = _run_cv_canny(
            gray_2d,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
            aperture_size=aperture_size,
            l2_gradient=l2_gradient,
        )
        return edges, low_threshold, high_threshold

    if base_mode == "adaptive_median":
        lo, hi = compute_adaptive_median_thresholds(gray_2d, sigma=sigma)
        edges = _run_cv_canny(
            gray_2d,
            low_threshold=lo,
            high_threshold=hi,
            aperture_size=aperture_size,
            l2_gradient=l2_gradient,
        )
        return edges, lo, hi

    if base_mode == "adaptive_otsu":
        lo, hi = compute_adaptive_otsu_thresholds(gray_2d)
        edges = _run_cv_canny(
            gray_2d,
            low_threshold=lo,
            high_threshold=hi,
            aperture_size=aperture_size,
            l2_gradient=l2_gradient,
        )
        return edges, lo, hi

    raise ConfigurationError(
        f"base_mode must be one of {sorted(_VALID_BASE_MODES)}, got {base_mode!r}."
    )


def _resolve_canny_params(
    cfg: dict[str, Any],
    *,
    mode: str | None,
    base_mode: str | None,
    multi_channel_fusion: bool | None,
    low_threshold: float | int | None,
    high_threshold: float | int | None,
    aperture_size: int | None,
    l2_gradient: bool | None,
    sigma: float | None,
) -> tuple[str, str, bool, float, float, int, bool, float]:
    """Resolve effective Canny settings according to the Phase 3 decision table."""
    eff_mode = (
        mode
        if mode is not None
        else get_config_value(cfg, "edge_detection.canny.mode", "adaptive_median")
    )
    if not isinstance(eff_mode, str) or eff_mode not in _VALID_CANNY_MODES:
        raise ConfigurationError(
            f"edge_detection.canny.mode must be one of {sorted(_VALID_CANNY_MODES)}, "
            f"got {eff_mode!r}."
        )

    if base_mode is not None:
        if not isinstance(base_mode, str) or base_mode not in _VALID_BASE_MODES:
            raise ConfigurationError(
                f"base_mode must be one of {sorted(_VALID_BASE_MODES)}, got {base_mode!r}."
            )
        if eff_mode != "multi_channel" and base_mode != eff_mode:
            raise ConfigurationError(
                f"base_mode={base_mode!r} conflicts with mode={eff_mode!r}; "
                "specify base_mode only with mode='multi_channel' or matching mode."
            )
        eff_base_mode = base_mode
    else:
        eff_base_mode = "adaptive_median" if eff_mode == "multi_channel" else eff_mode

    cfg_fusion = get_config_value(cfg, "edge_detection.canny.multi_channel_fusion", True)
    if not isinstance(cfg_fusion, bool):
        raise ConfigurationError(
            "edge_detection.canny.multi_channel_fusion must be a boolean, "
            f"got {cfg_fusion!r}."
        )

    if multi_channel_fusion is not None:
        if not isinstance(multi_channel_fusion, bool):
            raise ConfigurationError(
                f"multi_channel_fusion must be a boolean, got {multi_channel_fusion!r}."
            )
        eff_fusion = multi_channel_fusion
    elif eff_mode == "multi_channel":
        if not cfg_fusion:
            logger.warning(
                "edge_detection.canny.mode='multi_channel' overrides "
                "multi_channel_fusion=False in config."
            )
        eff_fusion = True
    else:
        eff_fusion = cfg_fusion

    raw_low = (
        low_threshold
        if low_threshold is not None
        else get_config_value(cfg, "edge_detection.canny.low_threshold", 50)
    )
    raw_high = (
        high_threshold
        if high_threshold is not None
        else get_config_value(cfg, "edge_detection.canny.high_threshold", 150)
    )
    eff_low, eff_high = _validate_fixed_thresholds(raw_low, raw_high)

    raw_ap = (
        aperture_size
        if aperture_size is not None
        else get_config_value(cfg, "edge_detection.canny.aperture_size", 3)
    )
    raw_l2 = (
        l2_gradient
        if l2_gradient is not None
        else get_config_value(cfg, "edge_detection.canny.l2_gradient", False)
    )
    eff_ap, eff_l2 = _validate_canny_common(raw_ap, raw_l2)

    raw_sigma = (
        sigma
        if sigma is not None
        else get_config_value(cfg, "edge_detection.canny.sigma", 0.33)
    )
    eff_sigma = _validate_sigma(raw_sigma)

    return (
        eff_mode,
        eff_base_mode,
        eff_fusion,
        eff_low,
        eff_high,
        eff_ap,
        eff_l2,
        eff_sigma,
    )


def detect_canny_multi_channel(
    image: np.ndarray | PreprocessedFrame,
    *,
    config: dict[str, Any] | None = None,
    base_mode: str = "adaptive_median",
    low_threshold: float | int | None = None,
    high_threshold: float | int | None = None,
    aperture_size: int | None = None,
    l2_gradient: bool | None = None,
    sigma: float | None = None,
) -> CannyResult:
    """Fuse Canny edges across Gray, LAB (L, a, b), and HSV (S) channels.

    Falls back cleanly to single-channel grayscale Canny with a warning if the
    caller passes a 2D grayscale array without color channels.
    """
    cfg = _resolve_config_dict(config)
    (
        _,
        eff_base_mode,
        _,
        eff_low,
        eff_high,
        eff_ap,
        eff_l2,
        eff_sigma,
    ) = _resolve_canny_params(
        cfg,
        mode="multi_channel",
        base_mode=base_mode,
        multi_channel_fusion=True,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        aperture_size=aperture_size,
        l2_gradient=l2_gradient,
        sigma=sigma,
    )

    gray_2d, bgr_3d, gray_smoothed = _validate_image_or_frame(image)

    if bgr_3d is None:
        logger.warning(
            "Multi-channel Canny requested on 2D grayscale input; falling back to single-channel '%s'.",
            eff_base_mode,
        )
        edges, lo, hi = _run_base_mode_on_2d(
            gray_2d,
            base_mode=eff_base_mode,
            low_threshold=eff_low,
            high_threshold=eff_high,
            sigma=eff_sigma,
            aperture_size=eff_ap,
            l2_gradient=eff_l2,
        )
        return CannyResult(
            edges=edges,
            mode="multi_channel",
            base_mode=eff_base_mode,
            fusion_enabled=False,
            low_threshold=lo,
            high_threshold=hi,
            channels_used=("gray",),
        )

    gray_channel = gray_2d if gray_smoothed else _smooth_channel(gray_2d, cfg)
    spaces = convert_color_spaces(bgr_3d, spaces=("lab", "hsv"))
    lab_l, lab_a, lab_b = cv2.split(spaces["lab"])
    _, hsv_s, _ = cv2.split(spaces["hsv"])

    channels: tuple[tuple[str, np.ndarray], ...] = (
        ("gray", gray_channel),
        ("lab_l", _smooth_channel(np.ascontiguousarray(lab_l, dtype=np.uint8), cfg)),
        ("lab_a", _smooth_channel(np.ascontiguousarray(lab_a, dtype=np.uint8), cfg)),
        ("lab_b", _smooth_channel(np.ascontiguousarray(lab_b, dtype=np.uint8), cfg)),
        ("hsv_s", _smooth_channel(np.ascontiguousarray(hsv_s, dtype=np.uint8), cfg)),
    )

    fused = np.zeros(gray_channel.shape, dtype=np.uint8)
    gray_lo, gray_hi = eff_low, eff_high
    for ch_name, ch_img in channels:
        ch_edges, ch_lo, ch_hi = _run_base_mode_on_2d(
            ch_img,
            base_mode=eff_base_mode,
            low_threshold=eff_low,
            high_threshold=eff_high,
            sigma=eff_sigma,
            aperture_size=eff_ap,
            l2_gradient=eff_l2,
        )
        if ch_name == "gray":
            gray_lo, gray_hi = ch_lo, ch_hi
        cv2.bitwise_or(fused, ch_edges, dst=fused)

    return CannyResult(
        edges=np.ascontiguousarray(fused, dtype=np.uint8),
        mode="multi_channel",
        base_mode=eff_base_mode,
        fusion_enabled=True,
        low_threshold=gray_lo,
        high_threshold=gray_hi,
        channels_used=tuple(name for name, _ in channels),
    )


def detect_canny_edges(
    image: np.ndarray | PreprocessedFrame,
    *,
    config: dict[str, Any] | None = None,
    mode: str | None = None,
    base_mode: str | None = None,
    multi_channel_fusion: bool | None = None,
    low_threshold: float | int | None = None,
    high_threshold: float | int | None = None,
    aperture_size: int | None = None,
    l2_gradient: bool | None = None,
    sigma: float | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> CannyResult:
    """Execute Canny edge detection following the Phase 3 config decision table."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )

    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    (
        eff_mode,
        eff_base_mode,
        eff_fusion,
        eff_low,
        eff_high,
        eff_ap,
        eff_l2,
        eff_sigma,
    ) = _resolve_canny_params(
        cfg,
        mode=mode,
        base_mode=base_mode,
        multi_channel_fusion=multi_channel_fusion,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        aperture_size=aperture_size,
        l2_gradient=l2_gradient,
        sigma=sigma,
    )

    if eff_fusion:
        mc_res = detect_canny_multi_channel(
            image,
            config=cfg,
            base_mode=eff_base_mode,
            low_threshold=eff_low,
            high_threshold=eff_high,
            aperture_size=eff_ap,
            l2_gradient=eff_l2,
            sigma=eff_sigma,
        )
        result = CannyResult(
            edges=mc_res.edges,
            mode=eff_mode,
            base_mode=eff_base_mode,
            fusion_enabled=mc_res.fusion_enabled,
            low_threshold=mc_res.low_threshold,
            high_threshold=mc_res.high_threshold,
            channels_used=mc_res.channels_used,
        )
    else:
        gray_2d, _, _ = _validate_image_or_frame(image)
        edges, lo, hi = _run_base_mode_on_2d(
            gray_2d,
            base_mode=eff_base_mode,
            low_threshold=eff_low,
            high_threshold=eff_high,
            sigma=eff_sigma,
            aperture_size=eff_ap,
            l2_gradient=eff_l2,
        )
        result = CannyResult(
            edges=edges,
            mode=eff_mode,
            base_mode=eff_base_mode,
            fusion_enabled=False,
            low_threshold=lo,
            high_threshold=hi,
            channels_used=("gray",),
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if artifacts is not None:
        artifacts.canny_edges = result.edges
        artifacts.stage_timings_ms["canny"] = elapsed_ms

    return result


__all__ = [
    "CannyResult",
    "compute_adaptive_median_thresholds",
    "compute_adaptive_otsu_thresholds",
    "detect_canny_fixed",
    "detect_canny_adaptive_median",
    "detect_canny_adaptive_otsu",
    "detect_canny_multi_channel",
    "detect_canny_edges",
]
