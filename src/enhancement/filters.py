"""Classical tonal, contrast, and thresholding filters for document enhancement (Phase 7).

Implements strictly classical OpenCV + NumPy image enhancement filters:
``original``, ``grayscale``, ``clahe``, ``adaptive_gaussian`` (with dynamic
resolution-scaled odd block sizing), ``otsu``, and ``brightness_contrast``.
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.logger import get_logger
from src.utils.types import EnhancementResult, PipelineArtifacts

logger = get_logger(__name__)

VALID_ENHANCEMENT_MODES: tuple[str, ...] = (
    "original",
    "grayscale",
    "clahe",
    "adaptive_gaussian",
    "otsu",
    "brightness_contrast",
    "shadow_corrected",
)

_VALID_BLOCK_SIZE_MODES: frozenset[str] = frozenset({"dynamic", "fixed"})

_ADAPTIVE_METHOD_MAP: dict[str, int] = {
    "ADAPTIVE_THRESH_GAUSSIAN_C": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    "ADAPTIVE_THRESH_MEAN_C": cv2.ADAPTIVE_THRESH_MEAN_C,
}

_THRESHOLD_TYPE_MAP: dict[str, int] = {
    "THRESH_BINARY": cv2.THRESH_BINARY,
    "THRESH_BINARY_INV": cv2.THRESH_BINARY_INV,
}


def _is_int(value: Any) -> bool:
    """Return True if value is an int (excluding bool)."""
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


def _validate_enhancement_image(image: Any, *, name: str = "image") -> np.ndarray:
    """Validate a non-empty uint8 2D grayscale or (H, W, 3) BGR image without mutating it."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Expected {name} to be numpy.ndarray, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError(f"Array '{name}' is empty.")
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 {name} array, got dtype={image.dtype}."
        )
    if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise InvalidImageError(
            f"Expected 2D grayscale or (H, W, 3) BGR {name}, got shape {image.shape}."
        )
    if int(image.shape[0]) < 1 or int(image.shape[1]) < 1:
        raise InvalidImageError(f"{name} has invalid dimensions {image.shape}.")
    return image


def _validate_artifacts(artifacts: PipelineArtifacts | None) -> None:
    """Validate optional PipelineArtifacts container before processing."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )


def _record_enhancement_timing(
    artifacts: PipelineArtifacts | None, elapsed_ms: float
) -> None:
    """Atomically record enhancement timing in PipelineArtifacts upon success."""
    if artifacts is not None:
        artifacts.stage_timings_ms["enhancement"] = float(elapsed_ms)


def _to_grayscale_u8(image: np.ndarray) -> np.ndarray:
    """Return an owned contiguous 2D uint8 grayscale image."""
    if image.ndim == 2:
        return np.array(image, dtype=np.uint8, copy=True, order="C")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(gray, dtype=np.uint8)


def _resolve_odd_int_ge(
    value: Any,
    *,
    field_name: str,
    minimum: int,
) -> int:
    """Validate a positive odd integer >= minimum (excluding bool)."""
    if not _is_int(value) or value < minimum or value % 2 == 0:
        raise ConfigurationError(
            f"{field_name} must be an odd integer >= {minimum}, got {value!r}."
        )
    return int(value)


def _resolve_int_range(
    value: Any,
    *,
    field_name: str,
    minimum: int,
    maximum: int,
) -> int:
    """Validate an integer in [minimum, maximum] (excluding bool)."""
    if not _is_int(value) or not (minimum <= value <= maximum):
        raise ConfigurationError(
            f"{field_name} must be an integer in [{minimum}, {maximum}], got {value!r}."
        )
    return int(value)


def _resolve_float_bounds(
    value: Any,
    *,
    field_name: str,
    minimum: float,
    maximum: float,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    """Validate a finite numeric parameter within specified bounds."""
    if not _is_real_number(value):
        raise ConfigurationError(
            f"{field_name} must be a finite number, got {value!r}."
        )
    fval = float(value)
    low_ok = fval >= minimum if min_inclusive else fval > minimum
    high_ok = fval <= maximum if max_inclusive else fval < maximum
    if not (low_ok and high_ok):
        low_br = "[" if min_inclusive else "("
        high_br = "]" if max_inclusive else ")"
        raise ConfigurationError(
            f"{field_name} must be in {low_br}{minimum}, {maximum}{high_br}, got {value!r}."
        )
    return fval


def compute_adaptive_block_size(
    image_shape: tuple[int, ...] | np.ndarray,
    *,
    block_size_mode: str | None = None,
    block_size: int | None = None,
    block_size_ratio: float | None = None,
    min_block_size: int | None = None,
    max_block_size: int | None = None,
    config: dict[str, Any] | None = None,
) -> int:
    """Compute a validated odd adaptive-threshold block size for an image shape.

    In ``'dynamic'`` mode, computes ``round(min(H, W) * block_size_ratio)``,
    clamps to ``[min_block_size, max_block_size]``, and forces an odd integer.
    In ``'fixed'`` mode, validates and returns ``block_size`` directly.
    """
    if isinstance(image_shape, np.ndarray):
        _validate_enhancement_image(image_shape, name="image_shape")
        h, w = int(image_shape.shape[0]), int(image_shape.shape[1])
    elif isinstance(image_shape, (tuple, list)) and len(image_shape) >= 2:
        raw_h, raw_w = image_shape[0], image_shape[1]
        if not _is_int(raw_h) or raw_h < 1 or not _is_int(raw_w) or raw_w < 1:
            raise InvalidImageError(
                f"image_shape dimensions must be positive integers, got {image_shape!r}."
            )
        h, w = int(raw_h), int(raw_w)
    else:
        raise InvalidImageError(
            f"Expected (H, W) shape tuple or numpy.ndarray, got {image_shape!r}."
        )

    cfg = _resolve_config_dict(config)
    eff_mode = (
        block_size_mode
        if block_size_mode is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.block_size_mode", "dynamic")
    )
    if not isinstance(eff_mode, str) or eff_mode not in _VALID_BLOCK_SIZE_MODES:
        raise ConfigurationError(
            f"enhancement.adaptive_threshold.block_size_mode must be one of "
            f"{sorted(_VALID_BLOCK_SIZE_MODES)}, got {eff_mode!r}."
        )

    eff_fixed = _resolve_odd_int_ge(
        block_size
        if block_size is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.block_size", 11),
        field_name="enhancement.adaptive_threshold.block_size",
        minimum=3,
    )
    eff_min = _resolve_odd_int_ge(
        min_block_size
        if min_block_size is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.min_block_size", 11),
        field_name="enhancement.adaptive_threshold.min_block_size",
        minimum=3,
    )
    eff_max = _resolve_odd_int_ge(
        max_block_size
        if max_block_size is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.max_block_size", 101),
        field_name="enhancement.adaptive_threshold.max_block_size",
        minimum=3,
    )
    if eff_min > eff_max:
        raise ConfigurationError(
            f"enhancement.adaptive_threshold.min_block_size ({eff_min}) must be <= "
            f"max_block_size ({eff_max})."
        )
    eff_ratio = _resolve_float_bounds(
        block_size_ratio
        if block_size_ratio is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.block_size_ratio", 0.025),
        field_name="enhancement.adaptive_threshold.block_size_ratio",
        minimum=0.0,
        maximum=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )

    if eff_mode == "fixed":
        return eff_fixed

    raw = int(round(float(min(h, w)) * eff_ratio))
    clamped = max(eff_min, min(eff_max, raw))
    if clamped % 2 == 0:
        clamped = clamped + 1 if clamped + 1 <= eff_max else clamped - 1
    return int(clamped)


def apply_original(
    image: np.ndarray,
    *,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Return an owned contiguous copy of the input image without modification."""
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    img = _validate_enhancement_image(image)
    out = np.array(img, dtype=np.uint8, copy=True, order="C")
    channels = 1 if out.ndim == 2 else int(out.shape[2])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=out,
        mode="original",
        parameters={"input_channels": channels, "output_channels": channels},
        shadow_corrected=False,
        is_binary=False,
        timing_ms=float(elapsed_ms),
    )


def apply_grayscale(
    image: np.ndarray,
    *,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Convert a BGR or grayscale uint8 image to a 2D uint8 grayscale image."""
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    img = _validate_enhancement_image(image)
    in_channels = 1 if img.ndim == 2 else int(img.shape[2])
    out = _to_grayscale_u8(img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=out,
        mode="grayscale",
        parameters={"input_channels": in_channels, "output_channels": 1},
        shadow_corrected=False,
        is_binary=False,
        timing_ms=float(elapsed_ms),
    )


def apply_clahe(
    image: np.ndarray,
    *,
    clip_limit: float | None = None,
    tile_grid_size: tuple[int, int] | list[int] | None = None,
    preserve_color: bool = True,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Expects ``tile_grid_size`` as ``[columns, rows]`` (``(tilesX, tilesY)`` in
    OpenCV). For 3-channel BGR inputs with ``preserve_color=True``, applies
    CLAHE solely to the CIE LAB ``L`` luminance channel to enhance local contrast
    while preserving natural ink and stamp colors.
    """
    _validate_artifacts(artifacts)
    if not isinstance(preserve_color, bool):
        raise ConfigurationError(
            f"preserve_color must be a boolean, got {preserve_color!r}."
        )
    t0 = time.perf_counter()
    img = _validate_enhancement_image(image)
    cfg = _resolve_config_dict(config)

    eff_clip = _resolve_float_bounds(
        clip_limit
        if clip_limit is not None
        else get_config_value(cfg, "enhancement.clahe.clip_limit", 2.0),
        field_name="enhancement.clahe.clip_limit",
        minimum=0.0,
        maximum=100.0,
        min_inclusive=False,
        max_inclusive=True,
    )
    raw_grid = (
        tile_grid_size
        if tile_grid_size is not None
        else get_config_value(cfg, "enhancement.clahe.tile_grid_size", [8, 8])
    )
    if not isinstance(raw_grid, (tuple, list)) or len(raw_grid) != 2:
        raise ConfigurationError(
            f"enhancement.clahe.tile_grid_size must be a 2-element [columns, rows] sequence, got {raw_grid!r}."
        )
    gx, gy = raw_grid[0], raw_grid[1]
    if not _is_int(gx) or gx < 1 or not _is_int(gy) or gy < 1:
        raise ConfigurationError(
            f"enhancement.clahe.tile_grid_size entries must be integers >= 1, got {raw_grid!r}."
        )

    h, w = int(img.shape[0]), int(img.shape[1])
    req_tx, req_ty = int(gx), int(gy)
    eff_tx = max(1, min(req_tx, w))
    eff_ty = max(1, min(req_ty, h))
    clamped = (eff_tx != req_tx) or (eff_ty != req_ty)

    clahe = cv2.createCLAHE(clipLimit=eff_clip, tileGridSize=(eff_tx, eff_ty))
    if img.ndim == 2 or not preserve_color:
        gray = _to_grayscale_u8(img)
        out = np.ascontiguousarray(clahe.apply(gray), dtype=np.uint8)
        color_space = "GRAY"
    else:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        out = np.ascontiguousarray(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), dtype=np.uint8)
        color_space = "LAB_L"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=out,
        mode="clahe",
        parameters={
            "clip_limit": float(eff_clip),
            "requested_tile_grid_size": [req_tx, req_ty],
            "effective_tile_grid_size": [eff_tx, eff_ty],
            "tile_grid_clamped": bool(clamped),
            "preserve_color": bool(preserve_color),
            "color_space": color_space,
        },
        shadow_corrected=False,
        is_binary=False,
        timing_ms=float(elapsed_ms),
    )


def apply_adaptive_gaussian(
    image: np.ndarray,
    *,
    block_size: int | None = None,
    c_constant: float | None = None,
    block_size_mode: str | None = None,
    block_size_ratio: float | None = None,
    min_block_size: int | None = None,
    max_block_size: int | None = None,
    max_value: int | None = None,
    adaptive_method: str | None = None,
    threshold_type: str | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Apply adaptive Gaussian (or mean) thresholding with resolution-scaled odd block sizing."""
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    img = _validate_enhancement_image(image)
    cfg = _resolve_config_dict(config)

    # An explicit block_size without explicit block_size_mode implies fixed mode.
    if block_size_mode is not None:
        eff_mode = block_size_mode
    elif block_size is not None:
        eff_mode = "fixed"
    else:
        eff_mode = get_config_value(
            cfg, "enhancement.adaptive_threshold.block_size_mode", "dynamic"
        )
    if not isinstance(eff_mode, str) or eff_mode not in _VALID_BLOCK_SIZE_MODES:
        raise ConfigurationError(
            f"enhancement.adaptive_threshold.block_size_mode must be one of "
            f"{sorted(_VALID_BLOCK_SIZE_MODES)}, got {eff_mode!r}."
        )

    eff_min = _resolve_odd_int_ge(
        min_block_size
        if min_block_size is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.min_block_size", 11),
        field_name="enhancement.adaptive_threshold.min_block_size",
        minimum=3,
    )
    eff_max = _resolve_odd_int_ge(
        max_block_size
        if max_block_size is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.max_block_size", 101),
        field_name="enhancement.adaptive_threshold.max_block_size",
        minimum=3,
    )
    eff_ratio = _resolve_float_bounds(
        block_size_ratio
        if block_size_ratio is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.block_size_ratio", 0.025),
        field_name="enhancement.adaptive_threshold.block_size_ratio",
        minimum=0.0,
        maximum=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    eff_block_size = compute_adaptive_block_size(
        img.shape[:2],
        block_size_mode=eff_mode,
        block_size=block_size,
        block_size_ratio=eff_ratio,
        min_block_size=eff_min,
        max_block_size=eff_max,
        config=cfg,
    )

    eff_c = _resolve_float_bounds(
        c_constant
        if c_constant is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.c_constant", 10),
        field_name="enhancement.adaptive_threshold.c_constant",
        minimum=-255.0,
        maximum=255.0,
    )
    eff_max_val = _resolve_int_range(
        max_value
        if max_value is not None
        else get_config_value(cfg, "enhancement.adaptive_threshold.max_value", 255),
        field_name="enhancement.adaptive_threshold.max_value",
        minimum=1,
        maximum=255,
    )

    eff_method_name = (
        adaptive_method
        if adaptive_method is not None
        else get_config_value(
            cfg, "enhancement.adaptive_threshold.adaptive_method", "ADAPTIVE_THRESH_GAUSSIAN_C"
        )
    )
    if not isinstance(eff_method_name, str) or eff_method_name not in _ADAPTIVE_METHOD_MAP:
        raise ConfigurationError(
            f"enhancement.adaptive_threshold.adaptive_method must be one of "
            f"{sorted(_ADAPTIVE_METHOD_MAP)}, got {eff_method_name!r}."
        )

    eff_thresh_name = (
        threshold_type
        if threshold_type is not None
        else get_config_value(
            cfg, "enhancement.adaptive_threshold.threshold_type", "THRESH_BINARY"
        )
    )
    if not isinstance(eff_thresh_name, str) or eff_thresh_name not in _THRESHOLD_TYPE_MAP:
        raise ConfigurationError(
            f"enhancement.adaptive_threshold.threshold_type must be one of "
            f"{sorted(_THRESHOLD_TYPE_MAP)}, got {eff_thresh_name!r}."
        )

    gray = _to_grayscale_u8(img)
    h, w = int(gray.shape[0]), int(gray.shape[1])
    block_exceeds = eff_block_size > min(h, w)
    if block_exceeds:
        logger.warning(
            "Adaptive threshold block_size=%d exceeds min image dimension (%dx%d); "
            "neighborhood relies on replicated border padding.",
            eff_block_size,
            w,
            h,
        )

    cv_method = _ADAPTIVE_METHOD_MAP[eff_method_name]
    cv_thresh = _THRESHOLD_TYPE_MAP[eff_thresh_name]
    border_padded = False
    try:
        out = cv2.adaptiveThreshold(
            gray, eff_max_val, cv_method, cv_thresh, eff_block_size, eff_c
        )
    except cv2.error:
        pad_y = max(0, (eff_block_size - h + 1) // 2)
        pad_x = max(0, (eff_block_size - w + 1) // 2)
        padded = cv2.copyMakeBorder(
            gray, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE
        )
        padded_out = cv2.adaptiveThreshold(
            padded, eff_max_val, cv_method, cv_thresh, eff_block_size, eff_c
        )
        out = padded_out[pad_y : pad_y + h, pad_x : pad_x + w]
        border_padded = True

    out = np.ascontiguousarray(out, dtype=np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=out,
        mode="adaptive_gaussian",
        parameters={
            "block_size": int(eff_block_size),
            "block_size_mode": eff_mode,
            "block_size_ratio": float(eff_ratio),
            "min_block_size": int(eff_min),
            "max_block_size": int(eff_max),
            "c_constant": float(eff_c),
            "max_value": int(eff_max_val),
            "adaptive_method": eff_method_name,
            "threshold_type": eff_thresh_name,
            "block_size_exceeds_image": bool(block_exceeds),
            "border_padded_for_small_image": bool(border_padded),
        },
        shadow_corrected=False,
        is_binary=(eff_max_val == 255),
        timing_ms=float(elapsed_ms),
    )


def apply_otsu_threshold(
    image: np.ndarray,
    *,
    thresh_type: str | None = None,
    max_value: int | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Apply global Otsu binarization on grayscale-converted input."""
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    img = _validate_enhancement_image(image)
    cfg = _resolve_config_dict(config)

    eff_thresh_name = (
        thresh_type
        if thresh_type is not None
        else get_config_value(cfg, "enhancement.otsu_threshold.thresh_type", "THRESH_BINARY")
    )
    if not isinstance(eff_thresh_name, str) or eff_thresh_name not in _THRESHOLD_TYPE_MAP:
        raise ConfigurationError(
            f"enhancement.otsu_threshold.thresh_type must be one of "
            f"{sorted(_THRESHOLD_TYPE_MAP)}, got {eff_thresh_name!r}."
        )

    eff_max_val = _resolve_int_range(
        max_value
        if max_value is not None
        else get_config_value(cfg, "enhancement.otsu_threshold.max_value", 255),
        field_name="enhancement.otsu_threshold.max_value",
        minimum=1,
        maximum=255,
    )

    gray = _to_grayscale_u8(img)
    computed_thresh, out = cv2.threshold(
        gray, 0, eff_max_val, _THRESHOLD_TYPE_MAP[eff_thresh_name] | cv2.THRESH_OTSU
    )
    out = np.ascontiguousarray(out, dtype=np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=out,
        mode="otsu",
        parameters={
            "thresh_type": eff_thresh_name,
            "max_value": int(eff_max_val),
            "computed_threshold": float(computed_thresh),
        },
        shadow_corrected=False,
        is_binary=(eff_max_val == 255),
        timing_ms=float(elapsed_ms),
    )


def apply_brightness_contrast(
    image: np.ndarray,
    *,
    alpha: float | None = None,
    beta: float | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Apply saturated linear brightness/contrast transform via 256-entry uint8 LUT."""
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    img = _validate_enhancement_image(image)
    cfg = _resolve_config_dict(config)

    eff_alpha = _resolve_float_bounds(
        alpha
        if alpha is not None
        else get_config_value(cfg, "enhancement.brightness_contrast.alpha", 1.0),
        field_name="enhancement.brightness_contrast.alpha",
        minimum=0.0,
        maximum=10.0,
        min_inclusive=False,
        max_inclusive=True,
    )
    eff_beta = _resolve_float_bounds(
        beta
        if beta is not None
        else get_config_value(cfg, "enhancement.brightness_contrast.beta", 0),
        field_name="enhancement.brightness_contrast.beta",
        minimum=-255.0,
        maximum=255.0,
    )

    lut = np.clip(
        np.round(eff_alpha * np.arange(256, dtype=np.float64) + eff_beta),
        0.0,
        255.0,
    ).astype(np.uint8)
    out = np.ascontiguousarray(cv2.LUT(img, lut), dtype=np.uint8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=out,
        mode="brightness_contrast",
        parameters={
            "alpha": float(eff_alpha),
            "beta": float(eff_beta),
        },
        shadow_corrected=False,
        is_binary=False,
        timing_ms=float(elapsed_ms),
    )


__all__ = [
    "VALID_ENHANCEMENT_MODES",
    "compute_adaptive_block_size",
    "apply_original",
    "apply_grayscale",
    "apply_clahe",
    "apply_adaptive_gaussian",
    "apply_otsu_threshold",
    "apply_brightness_contrast",
]
