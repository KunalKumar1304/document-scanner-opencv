"""Aspect-preserving preprocessing and frame assembly for the Document Scanner.

Performs longest-edge working-frame resizing, reversible border padding,
grayscale conversion, Gaussian or bilateral smoothing, and on-demand LAB/HSV
color conversions while preserving an independently owned, read-only
full-resolution BGR frame inside PreprocessedFrame.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import cv2
import numpy as np

from src.preprocessing.loader import ImageSource, load_image, validate_image_array
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import ImageMetadata, PreprocessedFrame

_VALID_PADDING_MODES = {"constant", "replicate"}
_VALID_COLOR_SPACES = {"gray", "lab", "hsv"}


def _is_int(value: Any) -> bool:
    """Return True if value is an integer (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    """Return True if value is a finite int/float (excluding bool)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _validate_uint8_image(image: np.ndarray, *, require_color: bool = False) -> np.ndarray:
    """Validate an image array for uint8 dtype, dimensionality, and non-emptiness."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Expected numpy.ndarray image, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError("Image array is empty.")
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 image array, got dtype={image.dtype}."
        )
    if require_color:
        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidImageError(
                f"Expected 3-channel (H, W, 3) BGR image, got shape {image.shape}."
            )
    else:
        if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
            raise InvalidImageError(
                f"Expected 2D grayscale or 3-channel (H, W, 3) image, got shape {image.shape}."
            )
    return image


def resize_to_longest_edge(
    image: np.ndarray,
    max_dimension: int = 1080,
    *,
    upscale: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Resize an image so its longest edge matches max_dimension while preserving aspect ratio.

    By default, images whose longest edge is already <= max_dimension are not
    upscaled and return an owned copy with scale factors (1.0, 1.0).

    Returns:
        Tuple ``(working_image, scale_x, scale_y)`` with exact realized ratios
        ``new_width / orig_width`` and ``new_height / orig_height``.
    """
    _validate_uint8_image(image, require_color=False)
    if not _is_int(max_dimension) or max_dimension < 1:
        raise ConfigurationError(
            f"max_dimension must be a positive integer, got {max_dimension!r}."
        )
    if not isinstance(upscale, bool):
        raise ConfigurationError(f"upscale must be a boolean, got {upscale!r}.")

    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    longest = max(orig_h, orig_w)

    if longest == max_dimension or (longest < max_dimension and not upscale):
        return np.array(image, dtype=np.uint8, copy=True, order="C"), 1.0, 1.0

    ratio = float(max_dimension) / float(longest)
    new_w = max(1, int(round(orig_w * ratio)))
    new_h = max(1, int(round(orig_h * ratio)))

    interp = cv2.INTER_AREA if max(new_w, new_h) < longest else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    scale_x = float(new_w) / float(orig_w)
    scale_y = float(new_h) / float(orig_h)
    return np.ascontiguousarray(resized, dtype=np.uint8), scale_x, scale_y


def apply_border_padding(
    image: np.ndarray,
    padding_px: int = 16,
    *,
    mode: str = "constant",
    value: int | tuple[int, int, int] = 0,
) -> np.ndarray:
    """Apply symmetric border padding around an image to help close edge-touching contours."""
    _validate_uint8_image(image, require_color=False)
    if not _is_int(padding_px) or padding_px < 0:
        raise ConfigurationError(
            f"border_padding_px must be a non-negative integer, got {padding_px!r}."
        )
    if not isinstance(mode, str) or mode not in _VALID_PADDING_MODES:
        raise ConfigurationError(
            f"border_padding_mode must be one of {sorted(_VALID_PADDING_MODES)}, got {mode!r}."
        )

    if padding_px == 0:
        return np.array(image, dtype=np.uint8, copy=True, order="C")

    if mode == "replicate":
        padded = cv2.copyMakeBorder(
            image,
            padding_px,
            padding_px,
            padding_px,
            padding_px,
            borderType=cv2.BORDER_REPLICATE,
        )
        return np.ascontiguousarray(padded, dtype=np.uint8)

    if isinstance(value, (tuple, list)):
        if image.ndim != 3 or len(value) != 3 or any(
            not _is_int(v) or not (0 <= v <= 255) for v in value
        ):
            raise ConfigurationError(
                f"Invalid constant border value {value!r} for image shape {image.shape}."
            )
        border_value: tuple[int, ...] = tuple(int(v) for v in value)
    elif _is_int(value) and 0 <= value <= 255:
        v = int(value)
        border_value = (v, v, v) if image.ndim == 3 else (v,)
    else:
        raise ConfigurationError(
            f"Constant border value must be an int in [0, 255] or 3-tuple, got {value!r}."
        )

    padded = cv2.copyMakeBorder(
        image,
        padding_px,
        padding_px,
        padding_px,
        padding_px,
        borderType=cv2.BORDER_CONSTANT,
        value=border_value,
    )
    return np.ascontiguousarray(padded, dtype=np.uint8)


def to_grayscale(
    image: np.ndarray,
    *,
    color_conversion: str = "BGR2GRAY",
) -> np.ndarray:
    """Convert a uint8 BGR (or already 2D grayscale) image into a 2D uint8 grayscale array."""
    if not isinstance(color_conversion, str) or color_conversion != "BGR2GRAY":
        raise ConfigurationError(
            f"Unsupported preprocessing.color_conversion={color_conversion!r}; expected 'BGR2GRAY'."
        )
    _validate_uint8_image(image, require_color=False)
    if image.ndim == 2:
        return np.array(image, dtype=np.uint8, copy=True, order="C")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(gray, dtype=np.uint8)


def apply_gaussian_blur(
    image: np.ndarray,
    ksize: tuple[int, int] | list[int] = (5, 5),
    sigma_x: float = 0.0,
    sigma_y: float = 0.0,
) -> np.ndarray:
    """Apply Gaussian smoothing with validated positive odd kernel dimensions."""
    _validate_uint8_image(image, require_color=False)
    if not isinstance(ksize, (tuple, list)) or len(ksize) != 2:
        raise ConfigurationError(
            f"gaussian_blur.ksize must be a 2-element sequence, got {ksize!r}."
        )
    kx, ky = ksize[0], ksize[1]
    if (
        not _is_int(kx)
        or not _is_int(ky)
        or kx < 1
        or ky < 1
        or kx % 2 == 0
        or ky % 2 == 0
    ):
        raise ConfigurationError(
            f"gaussian_blur.ksize entries must be positive odd integers, got {ksize!r}."
        )
    if not _is_real_number(sigma_x) or float(sigma_x) < 0.0:
        raise ConfigurationError(
            f"gaussian_blur.sigma_x must be a finite number >= 0, got {sigma_x!r}."
        )
    if not _is_real_number(sigma_y) or float(sigma_y) < 0.0:
        raise ConfigurationError(
            f"gaussian_blur.sigma_y must be a finite number >= 0, got {sigma_y!r}."
        )

    blurred = cv2.GaussianBlur(
        image,
        (int(kx), int(ky)),
        sigmaX=float(sigma_x),
        sigmaY=float(sigma_y),
    )
    return np.ascontiguousarray(blurred, dtype=np.uint8)


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral smoothing without mutating the source image."""
    _validate_uint8_image(image, require_color=False)
    if not _is_int(d) or d <= 0:
        raise ConfigurationError(
            f"bilateral_filter.d must be a positive integer, got {d!r}."
        )
    if not _is_real_number(sigma_color) or float(sigma_color) <= 0.0:
        raise ConfigurationError(
            f"bilateral_filter.sigma_color must be > 0, got {sigma_color!r}."
        )
    if not _is_real_number(sigma_space) or float(sigma_space) <= 0.0:
        raise ConfigurationError(
            f"bilateral_filter.sigma_space must be > 0, got {sigma_space!r}."
        )

    filtered = cv2.bilateralFilter(image, int(d), float(sigma_color), float(sigma_space))
    return np.ascontiguousarray(filtered, dtype=np.uint8)


def convert_color_spaces(
    image_bgr: np.ndarray,
    *,
    spaces: Iterable[str] = ("gray", "lab", "hsv"),
) -> dict[str, np.ndarray]:
    """Convert a uint8 BGR image on demand to requested color spaces ('gray', 'lab', 'hsv')."""
    _validate_uint8_image(image_bgr, require_color=True)
    if isinstance(spaces, (str, bytes)) or not isinstance(spaces, Iterable):
        raise ConfigurationError("spaces must be an iterable of color space names.")

    requested: list[str] = []
    for item in spaces:
        if not isinstance(item, str):
            raise ConfigurationError(f"Invalid color space name: {item!r}.")
        normalized = item.strip().lower()
        if normalized not in _VALID_COLOR_SPACES:
            raise ConfigurationError(
                f"Unsupported color space {item!r}; expected subset of {sorted(_VALID_COLOR_SPACES)}."
            )
        if normalized not in requested:
            requested.append(normalized)

    outputs: dict[str, np.ndarray] = {}
    for space in requested:
        if space == "gray":
            outputs["gray"] = np.ascontiguousarray(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), dtype=np.uint8
            )
        elif space == "lab":
            outputs["lab"] = np.ascontiguousarray(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB), dtype=np.uint8
            )
        elif space == "hsv":
            outputs["hsv"] = np.ascontiguousarray(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV), dtype=np.uint8
            )
    return outputs


def preprocess_frame(
    full_res_bgr: np.ndarray,
    metadata: ImageMetadata,
    *,
    config: dict[str, Any] | None = None,
    max_dimension: int | None = None,
    border_padding_px: int | None = None,
    border_padding_mode: str | None = None,
    upscale: bool = False,
) -> PreprocessedFrame:
    """Build a PreprocessedFrame with isolated read-only full-res retention.

    Validates ``full_res_bgr`` and ``metadata`` consistency, retains an
    independently owned read-only ``uint8`` BGR buffer, resizes along the
    longest edge (rejecting ``preserve_aspect_ratio=False``), applies border
    padding, and generates grayscale plus smoothed representations.
    """
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        cfg = config
    else:
        cfg = load_config(validate=True)

    resize_mode = get_config_value(cfg, "preprocessing.resize_mode", "longest_edge")
    if resize_mode != "longest_edge":
        raise ConfigurationError(
            f"Unsupported preprocessing.resize_mode={resize_mode!r}; expected 'longest_edge'."
        )

    preserve_aspect_ratio = get_config_value(cfg, "preprocessing.preserve_aspect_ratio", True)
    if not isinstance(preserve_aspect_ratio, bool):
        raise ConfigurationError(
            f"preprocessing.preserve_aspect_ratio must be a boolean, got {preserve_aspect_ratio!r}."
        )
    if not preserve_aspect_ratio:
        raise ConfigurationError(
            "preprocessing.preserve_aspect_ratio=False is not supported: Phase 2 requires "
            "aspect-preserving longest-edge resizing."
        )

    min_dim = get_config_value(cfg, "preprocessing.min_image_dimension", 64)
    if not _is_int(min_dim) or min_dim < 16:
        raise ConfigurationError(
            f"preprocessing.min_image_dimension must be an integer >= 16, got {min_dim!r}."
        )

    eff_max_dim = (
        max_dimension
        if max_dimension is not None
        else get_config_value(cfg, "preprocessing.max_dimension", 1080)
    )
    if not _is_int(eff_max_dim) or eff_max_dim < min_dim:
        raise ConfigurationError(
            f"preprocessing.max_dimension ({eff_max_dim!r}) must be an integer >= "
            f"min_image_dimension ({min_dim})."
        )

    eff_pad_px = (
        border_padding_px
        if border_padding_px is not None
        else get_config_value(cfg, "preprocessing.border_padding_px", 16)
    )
    if not _is_int(eff_pad_px) or eff_pad_px < 0:
        raise ConfigurationError(
            f"preprocessing.border_padding_px must be a non-negative integer, got {eff_pad_px!r}."
        )

    eff_pad_mode = (
        border_padding_mode
        if border_padding_mode is not None
        else get_config_value(cfg, "preprocessing.border_padding_mode", "constant")
    )
    if not isinstance(eff_pad_mode, str) or eff_pad_mode not in _VALID_PADDING_MODES:
        raise ConfigurationError(
            f"preprocessing.border_padding_mode must be one of {sorted(_VALID_PADDING_MODES)}, "
            f"got {eff_pad_mode!r}."
        )

    color_conversion = get_config_value(cfg, "preprocessing.color_conversion", "BGR2GRAY")
    if color_conversion != "BGR2GRAY":
        raise ConfigurationError(
            f"Unsupported preprocessing.color_conversion={color_conversion!r}; expected 'BGR2GRAY'."
        )

    if not isinstance(upscale, bool):
        raise ConfigurationError(f"upscale must be a boolean, got {upscale!r}.")

    # Validate full_res_bgr and metadata consistency
    validate_image_array(full_res_bgr, min_image_dimension=min_dim, require_color=True)
    h_full, w_full = int(full_res_bgr.shape[0]), int(full_res_bgr.shape[1])

    if not isinstance(metadata, ImageMetadata):
        raise InvalidImageError(
            f"Expected ImageMetadata instance, got {type(metadata).__name__}."
        )
    if metadata.width != w_full or metadata.height != h_full:
        raise InvalidImageError(
            f"Metadata dimensions ({metadata.width}x{metadata.height}) do not match "
            f"image dimensions ({w_full}x{h_full}).",
            context={
                "metadata_width": metadata.width,
                "metadata_height": metadata.height,
                "image_width": w_full,
                "image_height": h_full,
            },
        )
    if metadata.channels != 3 or metadata.color_mode != "BGR":
        raise InvalidImageError(
            f"Metadata color contract mismatch (channels={metadata.channels}, "
            f"color_mode={metadata.color_mode!r}); expected channels=3, color_mode='BGR'."
        )

    # Independently owned, C-contiguous, read-only buffer isolated from caller mutations
    retained_full_res = np.array(full_res_bgr, dtype=np.uint8, copy=True, order="C")
    retained_full_res.setflags(write=False)

    longest = max(h_full, w_full)
    if longest == eff_max_dim or (longest < eff_max_dim and not upscale):
        working_bgr = retained_full_res.view()
        scale_x = 1.0
        scale_y = 1.0
    else:
        working_bgr, scale_x, scale_y = resize_to_longest_edge(
            retained_full_res,
            eff_max_dim,
            upscale=upscale,
        )
        working_bgr.setflags(write=False)

    if eff_pad_px == 0:
        padded_bgr = working_bgr.view()
    else:
        padded_bgr = apply_border_padding(
            working_bgr,
            eff_pad_px,
            mode=eff_pad_mode,
            value=0,
        )
        padded_bgr.setflags(write=False)

    gray = to_grayscale(padded_bgr, color_conversion=color_conversion)

    bilateral_enabled = get_config_value(cfg, "preprocessing.bilateral_filter.enabled", False)
    if not isinstance(bilateral_enabled, bool):
        raise ConfigurationError(
            f"preprocessing.bilateral_filter.enabled must be a boolean, got {bilateral_enabled!r}."
        )

    if bilateral_enabled:
        b_d = get_config_value(cfg, "preprocessing.bilateral_filter.d", 9)
        b_sc = get_config_value(cfg, "preprocessing.bilateral_filter.sigma_color", 75.0)
        b_ss = get_config_value(cfg, "preprocessing.bilateral_filter.sigma_space", 75.0)
        blurred = apply_bilateral_filter(gray, d=b_d, sigma_color=b_sc, sigma_space=b_ss)
    else:
        g_ksize = get_config_value(cfg, "preprocessing.gaussian_blur.ksize", [5, 5])
        g_sx = get_config_value(cfg, "preprocessing.gaussian_blur.sigma_x", 0.0)
        g_sy = get_config_value(cfg, "preprocessing.gaussian_blur.sigma_y", 0.0)
        blurred = apply_gaussian_blur(gray, ksize=g_ksize, sigma_x=g_sx, sigma_y=g_sy)

    return PreprocessedFrame(
        full_res_bgr=retained_full_res,
        working_bgr=working_bgr,
        padded_bgr=padded_bgr,
        gray=gray,
        metadata=metadata,
        blurred=blurred,
        scale_x=scale_x,
        scale_y=scale_y,
        padding_px=eff_pad_px,
    )


def load_and_preprocess(
    source: ImageSource,
    *,
    config: dict[str, Any] | None = None,
) -> PreprocessedFrame:
    """Convenience wrapper executing load_image followed by preprocess_frame."""
    full_res_bgr, metadata = load_image(source, config=config)
    return preprocess_frame(full_res_bgr, metadata, config=config)


__all__ = [
    "resize_to_longest_edge",
    "apply_border_padding",
    "to_grayscale",
    "apply_gaussian_blur",
    "apply_bilateral_filter",
    "convert_color_spaces",
    "preprocess_frame",
    "load_and_preprocess",
]
