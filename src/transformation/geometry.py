"""Output dimension calculation and aspect-ratio geometry (Phase 6).

Computes representative document dimensions from ordered ``[TL, TR, BR, BL]``
quadrilateral corners using the arithmetic mean of opposing edge lengths,
evaluates per-pair opposing-edge perspective taper independently of aspect ratio,
adapts ``auto``, ``A4``, and ``letter`` sizing to portrait/landscape orientation,
and applies proportional min/max dimension clamping and rotation-aware output sizing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.detection.corners import _coerce_quad_array
from src.detection.geometry import (
    convex_hull_indices_2d,
    has_consistent_non_zero_winding,
    is_int,
    is_real_number,
)
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, GeometryError

DEFAULT_MIN_OUTPUT_DIMENSION: int = 32
DEFAULT_MAX_OUTPUT_DIMENSION: int = 8192

_VALID_ASPECT_RATIOS: frozenset[str] = frozenset({"auto", "A4", "letter"})
_VALID_ORIENTATION_POLICIES: frozenset[str] = frozenset({"auto", "portrait", "landscape"})
_VALID_ROTATION_DEGREES: frozenset[int] = frozenset({0, 90, 180, 270})
_DEFAULT_STANDARD_DIMENSIONS: dict[str, tuple[int, int]] = {
    "A4": (2480, 3508),
    "letter": (2550, 3300),
}


@dataclass(slots=True)
class OutputDimensionsResult:
    """Computed destination dimensions and geometric sizing diagnostics."""

    width: int
    height: int
    pre_rotation_size: tuple[int, int]
    output_orientation: str
    is_landscape: bool
    aspect_ratio_mode: str
    orientation_policy: str
    edge_lengths: tuple[float, float, float, float]
    long_side: float
    short_side: float
    geometric_aspect_ratio: float
    taper_ratio: float
    is_nearly_square: bool
    was_clamped: bool
    notes: tuple[str, ...] = ()


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller config dict or load the validated default config."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _validate_ordered_convex_quad(ordered_corners: Any) -> np.ndarray:
    """Validate an ordered (4, 2) finite simple convex quad without re-rolling."""
    pts = _coerce_quad_array(ordered_corners, name="ordered_corners")
    if len(convex_hull_indices_2d(pts)) != 4:
        raise GeometryError("ordered_corners must define 4 distinct convex-hull vertices.")
    consistent, _ = has_consistent_non_zero_winding(pts)
    if not consistent:
        raise GeometryError("ordered_corners must form a consistent simple convex polygon.")
    return pts


def compute_edge_lengths(ordered_corners: Any) -> tuple[float, float, float, float]:
    """Return ``(top, right, bottom, left)`` Euclidean lengths for ordered ``[TL, TR, BR, BL]``."""
    pts = _coerce_quad_array(ordered_corners, name="ordered_corners")
    top = float(np.linalg.norm(pts[1] - pts[0]))
    right = float(np.linalg.norm(pts[2] - pts[1]))
    bottom = float(np.linalg.norm(pts[3] - pts[2]))
    left = float(np.linalg.norm(pts[0] - pts[3]))
    return (top, right, bottom, left)


def compute_opposing_edge_taper_ratio(ordered_corners: Any) -> float:
    """Compute minimum per-pair opposing-edge ratio ``min(min/max_horiz, min/max_vert)`` in ``(0, 1]``.

    Evaluates each opposing edge pair independently so elongated rectangular
    documents yield ``1.0`` rather than being misclassified as tapered.
    """
    top, right, bottom, left = compute_edge_lengths(ordered_corners)
    h_max = max(top, bottom)
    v_max = max(left, right)
    if h_max <= 1e-9 or v_max <= 1e-9:
        raise GeometryError("Quadrilateral contains a collapsed opposing edge pair.")
    r_horiz = min(top, bottom) / h_max
    r_vert = min(left, right) / v_max
    return float(min(r_horiz, r_vert))


def _resolve_standard_preset_dims(
    cfg: dict[str, Any],
    preset: str,
) -> tuple[int, int]:
    """Resolve and validate standard paper dimensions for 'A4' or 'letter'."""
    default_w, default_h = _DEFAULT_STANDARD_DIMENSIONS[preset]
    raw_w = get_config_value(cfg, f"transformation.standard_dimensions.{preset}.width", default_w)
    raw_h = get_config_value(cfg, f"transformation.standard_dimensions.{preset}.height", default_h)
    if not is_int(raw_w) or raw_w <= 0 or not is_int(raw_h) or raw_h <= 0:
        raise ConfigurationError(
            f"transformation.standard_dimensions.{preset} width/height must be positive integers, "
            f"got ({raw_w!r}, {raw_h!r})."
        )
    return int(raw_w), int(raw_h)


def analyze_output_dimensions(
    ordered_corners: Any,
    *,
    config: dict[str, Any] | None = None,
    output_aspect_ratio: str | None = None,
    orientation_policy: str = "auto",
    rotation_degrees: int = 0,
    min_output_dimension: int | None = None,
    max_output_dimension: int | None = None,
    max_aspect_ratio: float = 12.0,
    min_opposing_edge_ratio: float = 0.08,
    square_aspect_ratio_threshold: float = 1.05,
) -> OutputDimensionsResult:
    """Calculate pre-rotation and post-rotation output dimensions from ordered corners.

    Uses the arithmetic mean of opposing edges as a deterministic representative-size
    heuristic for both intrinsic aspect classification and ``'auto'`` sizing.
    """
    cfg = _resolve_config_dict(config)

    eff_aspect = (
        output_aspect_ratio
        if output_aspect_ratio is not None
        else get_config_value(cfg, "transformation.output_aspect_ratio", "auto")
    )
    if not isinstance(eff_aspect, str) or eff_aspect not in _VALID_ASPECT_RATIOS:
        raise ConfigurationError(
            f"transformation.output_aspect_ratio must be one of {sorted(_VALID_ASPECT_RATIOS)}, "
            f"got {eff_aspect!r}."
        )
    if not isinstance(orientation_policy, str) or orientation_policy not in _VALID_ORIENTATION_POLICIES:
        raise ConfigurationError(
            f"orientation_policy must be one of {sorted(_VALID_ORIENTATION_POLICIES)}, "
            f"got {orientation_policy!r}."
        )
    if not is_int(rotation_degrees) or rotation_degrees not in _VALID_ROTATION_DEGREES:
        raise ConfigurationError(
            f"rotation_degrees must be one of {sorted(_VALID_ROTATION_DEGREES)}, "
            f"got {rotation_degrees!r}."
        )

    eff_min = (
        min_output_dimension
        if min_output_dimension is not None
        else get_config_value(cfg, "transformation.min_output_dimension", DEFAULT_MIN_OUTPUT_DIMENSION)
    )
    eff_max = (
        max_output_dimension
        if max_output_dimension is not None
        else get_config_value(cfg, "transformation.max_output_dimension", DEFAULT_MAX_OUTPUT_DIMENSION)
    )
    if not is_int(eff_min) or eff_min < 1:
        raise ConfigurationError(
            f"min_output_dimension must be a positive integer, got {eff_min!r}."
        )
    if not is_int(eff_max) or eff_max < eff_min:
        raise ConfigurationError(
            f"max_output_dimension ({eff_max!r}) must be an integer >= min_output_dimension ({eff_min})."
        )
    if not is_real_number(max_aspect_ratio) or float(max_aspect_ratio) < 1.0:
        raise ConfigurationError(f"max_aspect_ratio must be >= 1.0, got {max_aspect_ratio!r}.")
    if not is_real_number(min_opposing_edge_ratio) or not (0.0 < float(min_opposing_edge_ratio) <= 1.0):
        raise ConfigurationError(
            f"min_opposing_edge_ratio must be in (0, 1], got {min_opposing_edge_ratio!r}."
        )
    if (
        not is_real_number(square_aspect_ratio_threshold)
        or float(square_aspect_ratio_threshold) < 1.0
    ):
        raise ConfigurationError(
            f"square_aspect_ratio_threshold must be >= 1.0, got {square_aspect_ratio_threshold!r}."
        )

    pts = _validate_ordered_convex_quad(ordered_corners)
    edge_lengths = compute_edge_lengths(pts)
    top, right, bottom, left = edge_lengths

    w_rep = 0.5 * (top + bottom)
    h_rep = 0.5 * (left + right)
    long_side = max(w_rep, h_rep)
    short_side = min(w_rep, h_rep)
    if short_side < 2.0:
        raise GeometryError(
            f"Quadrilateral representative short dimension too small ({short_side:.3f} < 2.0 px)."
        )

    geom_aspect = long_side / short_side
    if geom_aspect > float(max_aspect_ratio):
        raise GeometryError(
            f"Quadrilateral aspect ratio ({geom_aspect:.3f}) exceeds max_aspect_ratio ({float(max_aspect_ratio):.3f})."
        )

    taper_ratio = compute_opposing_edge_taper_ratio(pts)
    if taper_ratio < float(min_opposing_edge_ratio):
        raise GeometryError(
            f"Extreme perspective taper detected (taper_ratio={taper_ratio:.4f} < {float(min_opposing_edge_ratio):.4f})."
        )

    is_nearly_square = geom_aspect <= float(square_aspect_ratio_threshold)
    notes: list[str] = []

    if orientation_policy == "portrait":
        pre_orientation = "portrait"
    elif orientation_policy == "landscape":
        pre_orientation = "landscape"
    else:
        if is_nearly_square and eff_aspect in {"A4", "letter"}:
            pre_orientation = "portrait"
            notes.append(
                f"nearly square quad (ratio={geom_aspect:.4f}): defaulted {eff_aspect} orientation to portrait"
            )
        else:
            pre_orientation = "landscape" if w_rep > h_rep else "portrait"

    if eff_aspect == "auto":
        w_target, h_target = w_rep, h_rep
    else:
        std_w, std_h = _resolve_standard_preset_dims(cfg, eff_aspect)
        short_std = float(min(std_w, std_h))
        long_std = float(max(std_w, std_h))
        if pre_orientation == "landscape":
            w_target, h_target = long_std, short_std
        else:
            w_target, h_target = short_std, long_std

    was_clamped = False
    target_min = min(w_target, h_target)
    if target_min < float(eff_min):
        scale_up = float(eff_min) / target_min
        w_target *= scale_up
        h_target *= scale_up
        was_clamped = True
        notes.append(f"proportionally scaled output up to satisfy min_output_dimension={eff_min}")

    target_max = max(w_target, h_target)
    if target_max > float(eff_max):
        scale_down = float(eff_max) / target_max
        w_target *= scale_down
        h_target *= scale_down
        was_clamped = True
        notes.append(f"proportionally scaled output down to satisfy max_output_dimension={eff_max}")

    out_w_pre = min(int(eff_max), max(int(eff_min), int(round(w_target))))
    out_h_pre = min(int(eff_max), max(int(eff_min), int(round(h_target))))
    pre_rotation_size = (out_w_pre, out_h_pre)

    if rotation_degrees in {90, 270}:
        final_w, final_h = out_h_pre, out_w_pre
        final_orientation = "portrait" if pre_orientation == "landscape" else "landscape"
    else:
        final_w, final_h = out_w_pre, out_h_pre
        final_orientation = pre_orientation

    return OutputDimensionsResult(
        width=int(final_w),
        height=int(final_h),
        pre_rotation_size=pre_rotation_size,
        output_orientation=final_orientation,
        is_landscape=(final_orientation == "landscape"),
        aspect_ratio_mode=eff_aspect,
        orientation_policy=orientation_policy,
        edge_lengths=edge_lengths,
        long_side=float(long_side),
        short_side=float(short_side),
        geometric_aspect_ratio=float(geom_aspect),
        taper_ratio=float(taper_ratio),
        is_nearly_square=bool(is_nearly_square),
        was_clamped=bool(was_clamped),
        notes=tuple(notes),
    )


def compute_output_dimensions(
    ordered_corners: Any,
    *,
    config: dict[str, Any] | None = None,
    output_aspect_ratio: str | None = None,
    orientation_policy: str = "auto",
    rotation_degrees: int = 0,
    min_output_dimension: int | None = None,
    max_output_dimension: int | None = None,
    max_aspect_ratio: float = 12.0,
    min_opposing_edge_ratio: float = 0.08,
    square_aspect_ratio_threshold: float = 1.05,
) -> tuple[int, int]:
    """Return final ``(width, height)`` output dimensions for ordered ``[TL, TR, BR, BL]`` corners."""
    res = analyze_output_dimensions(
        ordered_corners,
        config=config,
        output_aspect_ratio=output_aspect_ratio,
        orientation_policy=orientation_policy,
        rotation_degrees=rotation_degrees,
        min_output_dimension=min_output_dimension,
        max_output_dimension=max_output_dimension,
        max_aspect_ratio=max_aspect_ratio,
        min_opposing_edge_ratio=min_opposing_edge_ratio,
        square_aspect_ratio_threshold=square_aspect_ratio_threshold,
    )
    return (res.width, res.height)


__all__ = [
    "DEFAULT_MIN_OUTPUT_DIMENSION",
    "DEFAULT_MAX_OUTPUT_DIMENSION",
    "OutputDimensionsResult",
    "compute_edge_lengths",
    "compute_opposing_edge_taper_ratio",
    "analyze_output_dimensions",
    "compute_output_dimensions",
]
