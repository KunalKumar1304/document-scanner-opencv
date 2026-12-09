"""Classical shadow correction, binary despeckling, and enhancement orchestration (Phase 7).

Implements classical illumination estimation and division (``shadow_correction``),
polarity-aware connected-component binary despeckling (``despeckle_binary``),
and the unified ``enhance_document`` orchestrator supporting both raw arrays
and Phase 6 ``TransformationResult`` inputs.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from src.enhancement.filters import (
    VALID_ENHANCEMENT_MODES,
    _is_int,
    _record_enhancement_timing,
    _resolve_config_dict,
    _resolve_odd_int_ge,
    _validate_artifacts,
    _validate_enhancement_image,
    apply_adaptive_gaussian,
    apply_brightness_contrast,
    apply_clahe,
    apply_grayscale,
    apply_original,
    apply_otsu_threshold,
)
from src.transformation.perspective import TransformationResult
from src.utils.config import get_config_value
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import EnhancementResult, PipelineArtifacts

_THRESHOLD_POLARITY_MAP: dict[str, int] = {
    "THRESH_BINARY": 0,
    "THRESH_BINARY_INV": 255,
}


def _normalize_shadow_plane(
    plane: np.ndarray,
    kernel: np.ndarray,
    median_ksize: int,
) -> np.ndarray:
    """Estimate smooth background illumination on one uint8 plane and divide."""
    dilated = cv2.dilate(plane, kernel)
    background = cv2.medianBlur(dilated, median_ksize)
    denom = np.maximum(background.astype(np.float32), 1.0)
    normalized = (plane.astype(np.float32) / denom) * 255.0
    return np.clip(np.round(normalized), 0.0, 255.0).astype(np.uint8)


def apply_shadow_correction(
    image: np.ndarray,
    *,
    dilation_kernel_size: int | None = None,
    median_blur_ksize: int | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Suppress uneven illumination and colored shadows via classical background division.

    Uses morphological dilation to suppress foreground text followed by a median
    filter on ``uint8`` planes to estimate smooth ambient illumination, then
    divides observed intensities by the estimated background field.
    """
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    img = _validate_enhancement_image(image)
    cfg = _resolve_config_dict(config)

    eff_dil = _resolve_odd_int_ge(
        dilation_kernel_size
        if dilation_kernel_size is not None
        else get_config_value(cfg, "enhancement.shadow_correction.dilation_kernel_size", 7),
        field_name="enhancement.shadow_correction.dilation_kernel_size",
        minimum=1,
    )
    eff_med = _resolve_odd_int_ge(
        median_blur_ksize
        if median_blur_ksize is not None
        else get_config_value(cfg, "enhancement.shadow_correction.median_blur_ksize", 21),
        field_name="enhancement.shadow_correction.median_blur_ksize",
        minimum=3,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eff_dil, eff_dil))
    if img.ndim == 2:
        out = np.ascontiguousarray(
            _normalize_shadow_plane(img, kernel, eff_med), dtype=np.uint8
        )
        channels = 1
        color_space = "GRAY"
    else:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        v_norm = _normalize_shadow_plane(v_ch, kernel, eff_med)
        merged = cv2.merge((h_ch, s_ch, v_norm))
        out = np.ascontiguousarray(cv2.cvtColor(merged, cv2.COLOR_HSV2BGR), dtype=np.uint8)
        channels = int(img.shape[2])
        color_space = "HSV_V"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=out,
        mode="shadow_corrected",
        parameters={
            "dilation_kernel_size": int(eff_dil),
            "median_blur_ksize": int(eff_med),
            "channels_processed": int(channels),
            "color_space": color_space,
        },
        shadow_corrected=True,
        is_binary=False,
        timing_ms=float(elapsed_ms),
    )


def _despeckle_binary_impl(
    image: np.ndarray,
    *,
    min_speckle_area: int = 4,
    foreground_value: int | None = None,
    threshold_type: str | None = None,
) -> tuple[np.ndarray, int, int, str]:
    """Internal polarity-aware connected-component despeckling returning (image, fg_val, removed, thresh_type)."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Expected image to be numpy.ndarray, got {type(image).__name__}."
        )
    if image.size == 0 or image.dtype != np.uint8 or image.ndim != 2:
        raise InvalidImageError(
            f"despeckle_binary requires a non-empty 2D uint8 binary image, "
            f"got shape={getattr(image, 'shape', None)} dtype={getattr(image, 'dtype', None)}."
        )
    if not bool(np.all((image == 0) | (image == 255))):
        raise InvalidImageError(
            "despeckle_binary requires a strict {0, 255} binary image."
        )

    if not _is_int(min_speckle_area) or min_speckle_area < 1:
        raise ConfigurationError(
            f"min_speckle_area must be an integer >= 1, got {min_speckle_area!r}."
        )

    expected_fg: int | None = None
    if threshold_type is not None:
        if not isinstance(threshold_type, str) or threshold_type not in _THRESHOLD_POLARITY_MAP:
            raise ConfigurationError(
                f"threshold_type must be one of {sorted(_THRESHOLD_POLARITY_MAP)}, got {threshold_type!r}."
            )
        expected_fg = _THRESHOLD_POLARITY_MAP[threshold_type]

    if foreground_value is not None:
        if not _is_int(foreground_value) or foreground_value not in {0, 255}:
            raise ConfigurationError(
                f"foreground_value must be 0 or 255, got {foreground_value!r}."
            )
        if expected_fg is not None and foreground_value != expected_fg:
            raise ConfigurationError(
                f"Conflicting foreground_value={foreground_value} and threshold_type={threshold_type!r}."
            )
        eff_fg = int(foreground_value)
    elif expected_fg is not None:
        eff_fg = expected_fg
    else:
        eff_fg = 0

    eff_thresh_type = "THRESH_BINARY" if eff_fg == 0 else "THRESH_BINARY_INV"
    bg_val = 255 - eff_fg

    out = np.array(image, dtype=np.uint8, copy=True, order="C")
    if min_speckle_area <= 1:
        return out, eff_fg, 0, eff_thresh_type

    fg_mask = (out == eff_fg).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    removed = 0
    if num_labels > 1:
        # Label 0 is strictly background_value pixels and is never modified.
        remove_lut = np.zeros(num_labels, dtype=bool)
        remove_lut[1:] = stats[1:, cv2.CC_STAT_AREA] < min_speckle_area
        removed = int(np.count_nonzero(remove_lut[1:]))
        if removed > 0:
            out[remove_lut[labels]] = bg_val

    return np.ascontiguousarray(out, dtype=np.uint8), eff_fg, removed, eff_thresh_type


def despeckle_binary(
    image: np.ndarray,
    *,
    min_speckle_area: int = 4,
    foreground_value: int | None = None,
    threshold_type: str | None = None,
) -> np.ndarray:
    """Remove isolated foreground noise blobs smaller than ``min_speckle_area`` pixels.

    Supports both ``THRESH_BINARY`` (foreground ``0`` on white ``255`` paper)
    and ``THRESH_BINARY_INV`` (foreground ``255`` on black ``0`` background),
    ensuring background pixels are never treated as foreground.
    """
    out, _, _, _ = _despeckle_binary_impl(
        image,
        min_speckle_area=min_speckle_area,
        foreground_value=foreground_value,
        threshold_type=threshold_type,
    )
    return out


def enhance_document(
    image: np.ndarray | TransformationResult,
    *,
    mode: str | None = None,
    config: dict[str, Any] | None = None,
    shadow_correction: bool | None = None,
    brightness_alpha: float | None = None,
    brightness_beta: float | None = None,
    clahe_clip_limit: float | None = None,
    clahe_tile_grid_size: tuple[int, int] | list[int] | None = None,
    adaptive_block_size: int | None = None,
    adaptive_c_constant: float | None = None,
    adaptive_block_size_mode: str | None = None,
    adaptive_block_size_ratio: float | None = None,
    adaptive_min_block_size: int | None = None,
    adaptive_max_block_size: int | None = None,
    adaptive_max_value: int | None = None,
    adaptive_method: str | None = None,
    adaptive_threshold_type: str | None = None,
    otsu_thresh_type: str | None = None,
    otsu_max_value: int | None = None,
    dilation_kernel_size: int | None = None,
    median_blur_ksize: int | None = None,
    despeckle: bool = False,
    min_speckle_area: int = 4,
    preserve_color_clahe: bool = True,
    artifacts: PipelineArtifacts | None = None,
) -> EnhancementResult:
    """Execute the configured classical enhancement pipeline on a warped or raw document.

    Accepts either a ``numpy.ndarray`` or a Phase 6 ``TransformationResult``.
    Optionally composes classical shadow correction ahead of tonal/binarization
    modes and polarity-aware despeckling after binary modes, recording all
    effective parameters and updating ``artifacts.stage_timings_ms['enhancement']``
    atomically on success.
    """
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()

    if isinstance(image, TransformationResult):
        src_img = _validate_enhancement_image(
            image.image, name="TransformationResult.image"
        )
    else:
        src_img = _validate_enhancement_image(image)

    cfg = _resolve_config_dict(config)

    if shadow_correction is not None and not isinstance(shadow_correction, bool):
        raise ConfigurationError(
            f"shadow_correction must be a boolean or None, got {shadow_correction!r}."
        )
    if not isinstance(despeckle, bool):
        raise ConfigurationError(
            f"despeckle must be a boolean, got {despeckle!r}."
        )
    if not _is_int(min_speckle_area) or min_speckle_area < 1:
        raise ConfigurationError(
            f"min_speckle_area must be an integer >= 1, got {min_speckle_area!r}."
        )

    eff_mode = (
        mode
        if mode is not None
        else get_config_value(cfg, "enhancement.default_mode", "adaptive_gaussian")
    )
    if not isinstance(eff_mode, str) or eff_mode not in VALID_ENHANCEMENT_MODES:
        raise ConfigurationError(
            f"Enhancement mode must be one of {VALID_ENHANCEMENT_MODES}, got {eff_mode!r}."
        )

    if eff_mode == "original" and shadow_correction is True:
        raise ConfigurationError(
            "Contradictory options: mode='original' cannot be combined with shadow_correction=True."
        )
    if eff_mode == "shadow_corrected" and shadow_correction is False:
        raise ConfigurationError(
            "Contradictory options: mode='shadow_corrected' cannot be combined with shadow_correction=False."
        )

    if eff_mode == "shadow_corrected":
        if despeckle:
            raise ConfigurationError(
                "despeckle=True is only valid for binary enhancement modes ('adaptive_gaussian', 'otsu')."
            )
        shadow_res = apply_shadow_correction(
            src_img,
            dilation_kernel_size=dilation_kernel_size,
            median_blur_ksize=median_blur_ksize,
            config=cfg,
            artifacts=None,
        )
        params = dict(shadow_res.parameters)
        params["despeckle"] = {"enabled": False}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _record_enhancement_timing(artifacts, elapsed_ms)
        return EnhancementResult(
            image=shadow_res.image,
            mode="shadow_corrected",
            parameters=params,
            shadow_corrected=True,
            is_binary=False,
            timing_ms=float(elapsed_ms),
        )

    if eff_mode == "original":
        use_shadow = False
    elif shadow_correction is not None:
        use_shadow = shadow_correction
    else:
        cfg_shadow = get_config_value(
            cfg, "enhancement.shadow_correction.enabled_by_default", False
        )
        if not isinstance(cfg_shadow, bool):
            raise ConfigurationError(
                f"enhancement.shadow_correction.enabled_by_default must be a boolean, got {cfg_shadow!r}."
            )
        use_shadow = cfg_shadow

    working_img = src_img
    shadow_params: dict[str, Any] = {"enabled": False}
    if use_shadow:
        shadow_res = apply_shadow_correction(
            src_img,
            dilation_kernel_size=dilation_kernel_size,
            median_blur_ksize=median_blur_ksize,
            config=cfg,
            artifacts=None,
        )
        working_img = shadow_res.image
        shadow_params = {"enabled": True, **shadow_res.parameters}

    if eff_mode == "original":
        stage_res = apply_original(working_img, artifacts=None)
    elif eff_mode == "grayscale":
        stage_res = apply_grayscale(working_img, artifacts=None)
    elif eff_mode == "clahe":
        stage_res = apply_clahe(
            working_img,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid_size,
            preserve_color=preserve_color_clahe,
            config=cfg,
            artifacts=None,
        )
    elif eff_mode == "adaptive_gaussian":
        stage_res = apply_adaptive_gaussian(
            working_img,
            block_size=adaptive_block_size,
            c_constant=adaptive_c_constant,
            block_size_mode=adaptive_block_size_mode,
            block_size_ratio=adaptive_block_size_ratio,
            min_block_size=adaptive_min_block_size,
            max_block_size=adaptive_max_block_size,
            max_value=adaptive_max_value,
            adaptive_method=adaptive_method,
            threshold_type=adaptive_threshold_type,
            config=cfg,
            artifacts=None,
        )
    elif eff_mode == "otsu":
        stage_res = apply_otsu_threshold(
            working_img,
            thresh_type=otsu_thresh_type,
            max_value=otsu_max_value,
            config=cfg,
            artifacts=None,
        )
    else:  # eff_mode == "brightness_contrast"
        stage_res = apply_brightness_contrast(
            working_img,
            alpha=brightness_alpha,
            beta=brightness_beta,
            config=cfg,
            artifacts=None,
        )

    final_img = stage_res.image
    despeckle_params: dict[str, Any] = {"enabled": False}
    if despeckle:
        if not stage_res.is_binary:
            raise ConfigurationError(
                f"despeckle=True requires a binary {{0, 255}} enhancement output, "
                f"got mode={eff_mode!r} is_binary={stage_res.is_binary}."
            )
        active_thresh_type = (
            stage_res.parameters.get("threshold_type")
            or stage_res.parameters.get("thresh_type")
            or "THRESH_BINARY"
        )
        final_img, fg_val, removed, eff_thresh_type = _despeckle_binary_impl(
            stage_res.image,
            min_speckle_area=min_speckle_area,
            threshold_type=active_thresh_type,
        )
        despeckle_params = {
            "enabled": True,
            "min_speckle_area": int(min_speckle_area),
            "foreground_value": int(fg_val),
            "threshold_type": eff_thresh_type,
            "removed_components": int(removed),
        }

    merged_params = dict(stage_res.parameters)
    merged_params["shadow_correction"] = shadow_params
    merged_params["despeckle"] = despeckle_params

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_enhancement_timing(artifacts, elapsed_ms)
    return EnhancementResult(
        image=final_img,
        mode=stage_res.mode,
        parameters=merged_params,
        shadow_corrected=bool(use_shadow),
        is_binary=stage_res.is_binary,
        timing_ms=float(elapsed_ms),
    )


__all__ = [
    "apply_shadow_correction",
    "despeckle_binary",
    "enhance_document",
]
