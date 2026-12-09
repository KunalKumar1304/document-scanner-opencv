"""Classical morphological operations for edge connectivity in the Document Scanner.

Provides structuring-element construction (RECT, CROSS, ELLIPSE), atomic
dilation/erosion/opening/closing operations on 2D uint8 grayscale or binary
images, arbitrary morphological sequences, and strict binary gap bridging.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Iterable

import cv2
import numpy as np

from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import PipelineArtifacts

_KERNEL_SHAPE_MAP: dict[str, int] = {
    "RECT": cv2.MORPH_RECT,
    "CROSS": cv2.MORPH_CROSS,
    "ELLIPSE": cv2.MORPH_ELLIPSE,
}

_DEFAULT_ITERATIONS: dict[str, int] = {
    "dilation": 1,
    "erosion": 1,
    "opening": 1,
    "closing": 2,
}

_OP_NAME_TO_CONFIG_KEY: dict[str, str] = {
    "dilate": "dilation",
    "erode": "erosion",
    "open": "opening",
    "close": "closing",
}


@dataclass(slots=True)
class MorphologyResult:
    """Outputs and metadata from morphological edge processing."""

    image: np.ndarray
    kernel_shape: str
    kernel_size: tuple[int, int]
    operations_applied: list[str]


def _is_int(value: Any) -> bool:
    """Return True if value is an integer (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller config dictionary or load the validated default config."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _validate_kernel_spec(
    kernel_shape: Any,
    kernel_size: Any,
) -> tuple[str, tuple[int, int], int]:
    """Validate structuring-element shape and odd [height, width] dimensions."""
    if not isinstance(kernel_shape, str) or kernel_shape not in _KERNEL_SHAPE_MAP:
        raise ConfigurationError(
            f"morphology.kernel_shape must be one of {sorted(_KERNEL_SHAPE_MAP)}, "
            f"got {kernel_shape!r}."
        )

    if not isinstance(kernel_size, (tuple, list)) or len(kernel_size) != 2:
        raise ConfigurationError(
            f"morphology.kernel_size must be a 2-element [height, width] sequence, got {kernel_size!r}."
        )

    kh, kw = kernel_size[0], kernel_size[1]
    if (
        not _is_int(kh)
        or not _is_int(kw)
        or kh < 1
        or kw < 1
        or kh % 2 == 0
        or kw % 2 == 0
    ):
        raise ConfigurationError(
            f"morphology.kernel_size entries must be positive odd integers, got {kernel_size!r}."
        )

    return kernel_shape, (int(kh), int(kw)), _KERNEL_SHAPE_MAP[kernel_shape]


def create_kernel(
    kernel_shape: str = "RECT",
    kernel_size: tuple[int, int] | list[int] = (5, 5),
) -> np.ndarray:
    """Construct a morphological structuring element of shape (height, width)."""
    _, (kh, kw), cv_shape = _validate_kernel_spec(kernel_shape, kernel_size)
    # OpenCV takes (width, height) while config specifies [height, width]
    kernel = cv2.getStructuringElement(cv_shape, (kw, kh))
    return np.ascontiguousarray(kernel, dtype=np.uint8)


def _validate_morphology_input(
    image: np.ndarray,
    *,
    require_binary: bool = False,
) -> np.ndarray:
    """Validate a 2D uint8 array (optionally restricted strictly to {0, 255})."""
    if not isinstance(require_binary, bool):
        raise ConfigurationError(
            f"require_binary must be a boolean, got {require_binary!r}."
        )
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
    if image.ndim != 2:
        raise InvalidImageError(
            f"Expected 2D (H, W) uint8 image array for morphology, got shape {image.shape}."
        )

    arr = np.ascontiguousarray(image, dtype=np.uint8)
    if require_binary and bool(np.any((arr != 0) & (arr != 255))):
        raise InvalidImageError(
            "Expected strictly binary {0, 255} uint8 edge map, but found intermediate "
            "grayscale pixel values."
        )
    return arr


def _resolve_iterations(
    config_key: str,
    explicit_iterations: int | None,
    config: dict[str, Any] | None,
) -> int:
    """Resolve iteration count: explicit arg > config (dict or scalar) > built-in default."""
    if explicit_iterations is not None:
        if not _is_int(explicit_iterations) or explicit_iterations < 0:
            raise ConfigurationError(
                f"iterations for '{config_key}' must be a non-negative integer, "
                f"got {explicit_iterations!r}."
            )
        return int(explicit_iterations)

    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        cfg_iters = get_config_value(config, "morphology.iterations", None)
        if cfg_iters is not None:
            if isinstance(cfg_iters, dict):
                if config_key in cfg_iters:
                    val = cfg_iters[config_key]
                    if not _is_int(val) or val < 0:
                        raise ConfigurationError(
                            f"morphology.iterations.{config_key} must be a non-negative integer, "
                            f"got {val!r}."
                        )
                    return int(val)
            elif _is_int(cfg_iters) and cfg_iters >= 0:
                return int(cfg_iters)
            else:
                raise ConfigurationError(
                    "morphology.iterations must be a non-negative integer or mapping "
                    f"of non-negative integers, got {cfg_iters!r}."
                )

    return _DEFAULT_ITERATIONS[config_key]


def _resolve_kernel_from_args_or_config(
    kernel_shape: str | None,
    kernel_size: tuple[int, int] | list[int] | None,
    config: dict[str, Any] | None,
) -> tuple[str, tuple[int, int], np.ndarray]:
    """Resolve structuring element: explicit arg > config > built-in default."""
    if config is not None and not isinstance(config, dict):
        raise ConfigurationError(
            f"config must be a dictionary, got {type(config).__name__}."
        )

    eff_shape = (
        kernel_shape
        if kernel_shape is not None
        else (
            get_config_value(config, "morphology.kernel_shape", "RECT")
            if config is not None
            else "RECT"
        )
    )
    eff_size = (
        kernel_size
        if kernel_size is not None
        else (
            get_config_value(config, "morphology.kernel_size", (5, 5))
            if config is not None
            else (5, 5)
        )
    )
    norm_shape, norm_size, _ = _validate_kernel_spec(eff_shape, eff_size)
    kernel = create_kernel(norm_shape, norm_size)
    return norm_shape, norm_size, kernel


def _apply_morph_op(
    image: np.ndarray,
    *,
    op_name: str,
    kernel_shape: str | None,
    kernel_size: tuple[int, int] | list[int] | None,
    iterations: int | None,
    config: dict[str, Any] | None,
    require_binary: bool,
) -> np.ndarray:
    """Validate inputs, resolve precedence, and apply a single OpenCV morphological op."""
    arr = _validate_morphology_input(image, require_binary=require_binary)
    config_key = _OP_NAME_TO_CONFIG_KEY[op_name]
    _, _, kernel = _resolve_kernel_from_args_or_config(kernel_shape, kernel_size, config)
    eff_iters = _resolve_iterations(config_key, iterations, config)

    if eff_iters == 0:
        return np.array(arr, dtype=np.uint8, copy=True, order="C")

    if op_name == "dilate":
        out = cv2.dilate(arr, kernel, iterations=eff_iters)
    elif op_name == "erode":
        out = cv2.erode(arr, kernel, iterations=eff_iters)
    elif op_name == "open":
        out = cv2.morphologyEx(arr, cv2.MORPH_OPEN, kernel, iterations=eff_iters)
    elif op_name == "close":
        out = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel, iterations=eff_iters)
    else:  # pragma: no cover - safeguarded by callers
        raise ConfigurationError(f"Unsupported morphological operation: {op_name!r}.")

    return np.ascontiguousarray(out, dtype=np.uint8)


def apply_dilation(
    image: np.ndarray,
    *,
    kernel_shape: str | None = None,
    kernel_size: tuple[int, int] | list[int] | None = None,
    iterations: int | None = None,
    config: dict[str, Any] | None = None,
    require_binary: bool = False,
) -> np.ndarray:
    """Apply morphological dilation to a 2D uint8 grayscale or binary image."""
    return _apply_morph_op(
        image,
        op_name="dilate",
        kernel_shape=kernel_shape,
        kernel_size=kernel_size,
        iterations=iterations,
        config=config,
        require_binary=require_binary,
    )


def apply_erosion(
    image: np.ndarray,
    *,
    kernel_shape: str | None = None,
    kernel_size: tuple[int, int] | list[int] | None = None,
    iterations: int | None = None,
    config: dict[str, Any] | None = None,
    require_binary: bool = False,
) -> np.ndarray:
    """Apply morphological erosion to a 2D uint8 grayscale or binary image."""
    return _apply_morph_op(
        image,
        op_name="erode",
        kernel_shape=kernel_shape,
        kernel_size=kernel_size,
        iterations=iterations,
        config=config,
        require_binary=require_binary,
    )


def apply_opening(
    image: np.ndarray,
    *,
    kernel_shape: str | None = None,
    kernel_size: tuple[int, int] | list[int] | None = None,
    iterations: int | None = None,
    config: dict[str, Any] | None = None,
    require_binary: bool = False,
) -> np.ndarray:
    """Apply morphological opening (erosion followed by dilation)."""
    return _apply_morph_op(
        image,
        op_name="open",
        kernel_shape=kernel_shape,
        kernel_size=kernel_size,
        iterations=iterations,
        config=config,
        require_binary=require_binary,
    )


def apply_closing(
    image: np.ndarray,
    *,
    kernel_shape: str | None = None,
    kernel_size: tuple[int, int] | list[int] | None = None,
    iterations: int | None = None,
    config: dict[str, Any] | None = None,
    require_binary: bool = False,
) -> np.ndarray:
    """Apply morphological closing (dilation followed by erosion) to bridge small gaps."""
    return _apply_morph_op(
        image,
        op_name="close",
        kernel_shape=kernel_shape,
        kernel_size=kernel_size,
        iterations=iterations,
        config=config,
        require_binary=require_binary,
    )


def apply_morphology_sequence(
    image: np.ndarray,
    operations: Iterable[str] = ("close",),
    *,
    config: dict[str, Any] | None = None,
    kernel_shape: str | None = None,
    kernel_size: tuple[int, int] | list[int] | None = None,
    iterations: dict[str, int] | int | None = None,
    require_binary: bool = False,
    artifacts: PipelineArtifacts | None = None,
) -> MorphologyResult:
    """Execute an ordered sequence of morphological operations using config defaults."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )
    if isinstance(operations, (str, bytes)) or not isinstance(operations, Iterable):
        raise ConfigurationError(
            "operations must be an iterable of operation names ('dilate', 'erode', 'open', 'close')."
        )

    op_list = list(operations)
    if not op_list:
        raise ConfigurationError("operations sequence must not be empty.")
    for op in op_list:
        if not isinstance(op, str) or op not in _OP_NAME_TO_CONFIG_KEY:
            raise ConfigurationError(
                f"Unsupported morphological operation {op!r}; expected one of "
                f"{sorted(_OP_NAME_TO_CONFIG_KEY)}."
            )

    if iterations is not None and not isinstance(iterations, dict):
        if not _is_int(iterations) or iterations < 0:
            raise ConfigurationError(
                f"iterations must be a non-negative int or dict, got {iterations!r}."
            )

    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    current = _validate_morphology_input(image, require_binary=require_binary)
    norm_shape, norm_size, _ = _resolve_kernel_from_args_or_config(
        kernel_shape,
        kernel_size,
        cfg,
    )

    applied: list[str] = []
    for op in op_list:
        cfg_key = _OP_NAME_TO_CONFIG_KEY[op]
        explicit_iter: int | None = None
        if isinstance(iterations, dict):
            if op in iterations:
                explicit_iter = iterations[op]
            elif cfg_key in iterations:
                explicit_iter = iterations[cfg_key]
        elif iterations is not None:
            explicit_iter = iterations

        eff_iters = _resolve_iterations(cfg_key, explicit_iter, cfg)
        current = _apply_morph_op(
            current,
            op_name=op,
            kernel_shape=norm_shape,
            kernel_size=norm_size,
            iterations=eff_iters,
            config=cfg,
            require_binary=False,
        )
        if eff_iters > 0:
            applied.append(f"{op}({eff_iters})")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if artifacts is not None:
        artifacts.morphology_edges = current
        artifacts.stage_timings_ms["morphology"] = elapsed_ms

    return MorphologyResult(
        image=current,
        kernel_shape=norm_shape,
        kernel_size=norm_size,
        operations_applied=applied,
    )


def bridge_edge_gaps(
    edge_map: np.ndarray,
    *,
    config: dict[str, Any] | None = None,
    kernel_shape: str | None = None,
    kernel_size: tuple[int, int] | list[int] | None = None,
    close_iterations: int | None = None,
    dilate_iterations: int | None = None,
    open_iterations: int | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> MorphologyResult:
    """Bridge small breaks in a strictly binary {0, 255} edge map.

    Defaults to a closing-first strategy using ``morphology.iterations.closing``
    (built-in default ``2``) with dilation and opening disabled (``0``) unless
    explicitly requested, avoiding over-dilation merging background clutter.
    """
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )

    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    current = _validate_morphology_input(edge_map, require_binary=True)
    norm_shape, norm_size, _ = _resolve_kernel_from_args_or_config(
        kernel_shape,
        kernel_size,
        cfg,
    )

    eff_close = _resolve_iterations("closing", close_iterations, cfg)

    if dilate_iterations is None:
        eff_dilate = 0
    elif not _is_int(dilate_iterations) or dilate_iterations < 0:
        raise ConfigurationError(
            f"dilate_iterations must be a non-negative integer, got {dilate_iterations!r}."
        )
    else:
        eff_dilate = int(dilate_iterations)

    if open_iterations is None:
        eff_open = 0
    elif not _is_int(open_iterations) or open_iterations < 0:
        raise ConfigurationError(
            f"open_iterations must be a non-negative integer, got {open_iterations!r}."
        )
    else:
        eff_open = int(open_iterations)

    applied: list[str] = []
    if eff_close > 0:
        current = _apply_morph_op(
            current,
            op_name="close",
            kernel_shape=norm_shape,
            kernel_size=norm_size,
            iterations=eff_close,
            config=cfg,
            require_binary=False,
        )
        applied.append(f"close({eff_close})")

    if eff_dilate > 0:
        current = _apply_morph_op(
            current,
            op_name="dilate",
            kernel_shape=norm_shape,
            kernel_size=norm_size,
            iterations=eff_dilate,
            config=cfg,
            require_binary=False,
        )
        applied.append(f"dilate({eff_dilate})")

    if eff_open > 0:
        current = _apply_morph_op(
            current,
            op_name="open",
            kernel_shape=norm_shape,
            kernel_size=norm_size,
            iterations=eff_open,
            config=cfg,
            require_binary=False,
        )
        applied.append(f"open({eff_open})")

    if not applied:
        current = np.array(current, dtype=np.uint8, copy=True, order="C")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if artifacts is not None:
        artifacts.morphology_edges = current
        artifacts.stage_timings_ms["morphology"] = elapsed_ms

    return MorphologyResult(
        image=current,
        kernel_shape=norm_shape,
        kernel_size=norm_size,
        operations_applied=applied,
    )


__all__ = [
    "MorphologyResult",
    "create_kernel",
    "apply_dilation",
    "apply_erosion",
    "apply_opening",
    "apply_closing",
    "apply_morphology_sequence",
    "bridge_edge_gaps",
]
