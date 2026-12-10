"""Headless document scanner pipeline and manual 4-corner adjustment (Phase 8).

Coordinates Phases 2-7 in a Streamlit-free engine (:class:`DocumentScannerPipeline`),
providing resolution-scaled manual four-corner validation (:func:`validate_manual_corners`),
reset to auto-detected or inset fallback corners (:func:`compute_reset_corners`),
cached full-resolution perspective recalculation, lossless 90-degree-step rotation,
and atomic ``PipelineArtifacts`` updates.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import time
from typing import Any

import cv2
import numpy as np

from src.detection.corners import (
    assign_document_orientation,
    map_working_corners_to_full_res,
    order_corners_cyclic,
)
from src.detection.geometry import (
    compute_interior_angles_deg,
    convex_hull_indices_2d,
    has_consistent_non_zero_winding,
    is_int,
    is_real_number,
    polygon_signed_area,
    segments_intersect,
)
from src.detection.scoring import (
    build_manual_inset_quad,
    detect_document as run_document_detection,
)
from src.edge_detection.canny import CannyResult, detect_canny_edges
from src.edge_detection.sobel import SobelResult, detect_sobel_edges
from src.enhancement.postprocess import enhance_document
from src.morphology.operations import MorphologyResult, bridge_edge_gaps
from src.preprocessing.loader import ImageSource
from src.preprocessing.transform import load_and_preprocess, preprocess_frame
from src.scanner.visualizer import render_corner_overlay
from src.transformation.geometry import (
    analyze_output_dimensions,
    compute_edge_lengths,
    compute_opposing_edge_taper_ratio,
)
from src.transformation.perspective import (
    TransformationResult,
    compute_perspective_matrix,
    rotate_warped_image,
    warp_from_detection,
    warp_perspective,
)
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
    InvalidImageError,
)
from src.utils.logger import get_logger
from src.utils.types import (
    DetectionResult,
    EnhancementResult,
    ImageMetadata,
    PipelineArtifacts,
    PreprocessedFrame,
    ScanResult,
)

logger = get_logger(__name__)

_VALID_COORDINATE_SPACES: frozenset[str] = frozenset({"working", "full_res"})
_VALID_COORDINATE_MODES: frozenset[str] = frozenset({"origin", "pixel_center"})
_VALID_MANUAL_POLICIES: frozenset[str] = frozenset({"preserve", "auto", "portrait", "landscape"})
_VALID_AUTO_POLICIES: frozenset[str] = frozenset({"auto", "portrait", "landscape"})
_VALID_ROTATION_DEGREES: frozenset[int] = frozenset({0, 90, 180, 270})

_INTERPOLATION_MAP: dict[str, int] = {
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_NEAREST": cv2.INTER_NEAREST,
}

_BORDER_MODE_MAP: dict[str, int] = {
    "BORDER_REPLICATE": cv2.BORDER_REPLICATE,
    "BORDER_CONSTANT": cv2.BORDER_CONSTANT,
    "BORDER_REFLECT": cv2.BORDER_REFLECT,
    "BORDER_REFLECT_101": cv2.BORDER_REFLECT_101,
}

_BOUNDARY_EDGE_ORDER: tuple[str, ...] = ("top", "right", "bottom", "left")

# Phase 6 full-resolution homography safety floors (matching compute_perspective_matrix)
_PHASE6_MIN_CORNER_DIST_PX: float = 1.0
_PHASE6_MIN_EDGE_LENGTH_PX: float = 4.0
_PHASE6_MIN_AREA_PX2: float = 16.0
_HARD_MIN_ANGLE_DEG: float = 5.0
_HARD_MAX_ANGLE_DEG: float = 175.0


@dataclass(slots=True)
class ManualValidationResult:
    """Structured validation outcome and synchronized coordinates for manual 4-corner input."""

    is_valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    coordinate_space: str
    coordinate_mode: str
    ordered_corners_working: np.ndarray | None
    ordered_corners_full_res: np.ndarray | None
    was_reordered: bool = False
    area_px2: float = 0.0
    area_ratio: float = 0.0
    interior_angles_deg: tuple[float, float, float, float] | None = None
    edge_lengths_px: tuple[float, float, float, float] | None = None
    taper_ratio: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return a validated copy of caller config or load the default configuration."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return copy.deepcopy(config)
    return load_config(validate=True)


def _validate_artifacts_arg(artifacts: PipelineArtifacts | None) -> None:
    """Validate optional PipelineArtifacts container before any pipeline stage runs."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )


def _validate_rotation_degrees(rotation_degrees: Any) -> int:
    """Validate orthogonal clockwise rotation angle in {0, 90, 180, 270}."""
    if not is_int(rotation_degrees) or rotation_degrees not in _VALID_ROTATION_DEGREES:
        raise ConfigurationError(
            f"rotation_degrees must be one of [0, 90, 180, 270], got {rotation_degrees!r}."
        )
    return int(rotation_degrees)


def _validate_positive_float_override(value: Any, *, name: str) -> float | None:
    """Validate an optional positive finite float override."""
    if value is None:
        return None
    if not is_real_number(value) or float(value) <= 0.0:
        raise ConfigurationError(f"{name} must be a finite number > 0, got {value!r}.")
    return float(value)


def _min_pairwise_distance(pts: np.ndarray) -> float:
    """Return minimum Euclidean distance across all distinct pairs of 4 vertices."""
    min_dist = float("inf")
    for i in range(4):
        for j in range(i + 1, 4):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            if d < min_dist:
                min_dist = d
    return min_dist


def _has_self_intersection(pts: np.ndarray) -> bool:
    """Return True if opposite edges of a 4-vertex polygon sequence intersect."""
    return segments_intersect(pts[0], pts[1], pts[2], pts[3]) or segments_intersect(
        pts[1], pts[2], pts[3], pts[0]
    )


def _match_vertex_permutation(src_pts: np.ndarray, ordered_pts: np.ndarray) -> list[int]:
    """Map each vertex in ordered_pts back to its unique index in src_pts."""
    remaining = set(range(4))
    perm: list[int] = []
    for row in ordered_pts:
        best_idx = min(remaining, key=lambda idx: float(np.linalg.norm(src_pts[idx] - row)))
        perm.append(best_idx)
        remaining.remove(best_idx)
    return perm


def _detect_working_boundary_contacts(
    corners_working: np.ndarray,
    *,
    working_shape: tuple[int, int],
    tolerance_px: float,
) -> tuple[str, ...]:
    """Detect which working-frame edges ('top','right','bottom','left') a quad touches."""
    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    flags = {
        "top": float(np.min(corners_working[:, 1])) <= tolerance_px,
        "right": float(np.max(corners_working[:, 0])) >= float(w_work - 1) - tolerance_px,
        "bottom": float(np.max(corners_working[:, 1])) >= float(h_work - 1) - tolerance_px,
        "left": float(np.min(corners_working[:, 0])) <= tolerance_px,
    }
    return tuple(edge for edge in _BOUNDARY_EDGE_ORDER if flags[edge])


def _resolve_scale_context(
    *,
    frame: PreprocessedFrame | None,
    image_shape: tuple[int, int] | None,
    coordinate_space: str,
    cfg: dict[str, Any],
) -> tuple[tuple[int, int], tuple[int, int], float, float, float]:
    """Resolve (working_shape, full_res_shape, scale_x, scale_y, l_ref) safely."""
    raw_l_ref = get_config_value(cfg, "preprocessing.max_dimension", 1080)
    if not is_int(raw_l_ref) or raw_l_ref < 16:
        raise ConfigurationError(
            f"preprocessing.max_dimension must be an integer >= 16, got {raw_l_ref!r}."
        )
    l_ref = float(raw_l_ref)

    if frame is not None:
        if not isinstance(frame, PreprocessedFrame):
            raise GeometryError(
                f"Expected PreprocessedFrame instance or None, got {type(frame).__name__}."
            )
        if not isinstance(frame.full_res_bgr, np.ndarray) or frame.full_res_bgr.ndim < 2:
            raise GeometryError("PreprocessedFrame.full_res_bgr is invalid.")
        if not isinstance(frame.working_bgr, np.ndarray) or frame.working_bgr.ndim < 2:
            raise GeometryError("PreprocessedFrame.working_bgr is invalid.")
        h_full, w_full = frame.full_res_shape
        h_work, w_work = frame.working_shape
        if h_full <= 0 or w_full <= 0 or h_work <= 0 or w_work <= 0:
            raise GeometryError(
                f"PreprocessedFrame has invalid dimensions full={frame.full_res_shape}, "
                f"working={frame.working_shape}."
            )
        sx, sy = frame._validate_scale_factors()

        if image_shape is not None:
            if (
                not isinstance(image_shape, (tuple, list))
                or len(image_shape) != 2
                or not is_int(image_shape[0])
                or not is_int(image_shape[1])
            ):
                raise GeometryError(
                    f"image_shape must be a (height, width) positive int tuple, got {image_shape!r}."
                )
            expected_shape = (h_work, w_work) if coordinate_space == "working" else (h_full, w_full)
            if (int(image_shape[0]), int(image_shape[1])) != expected_shape:
                raise GeometryError(
                    f"image_shape {tuple(image_shape)} does not match frame {coordinate_space} "
                    f"shape {expected_shape}."
                )
        return (h_work, w_work), (h_full, w_full), sx, sy, l_ref

    if image_shape is None:
        raise GeometryError("Either frame or image_shape must be supplied for corner validation.")
    if (
        not isinstance(image_shape, (tuple, list))
        or len(image_shape) != 2
        or not is_int(image_shape[0])
        or not is_int(image_shape[1])
        or int(image_shape[0]) < 1
        or int(image_shape[1]) < 1
    ):
        raise GeometryError(
            f"image_shape must be a (height, width) positive int tuple, got {image_shape!r}."
        )

    h_in, w_in = int(image_shape[0]), int(image_shape[1])
    if coordinate_space == "working":
        return (h_in, w_in), (h_in, w_in), 1.0, 1.0, l_ref

    scale = min(1.0, l_ref / float(max(h_in, w_in)))
    h_work = max(1, int(round(float(h_in) * scale)))
    w_work = max(1, int(round(float(w_in) * scale)))
    return (h_work, w_work), (h_in, w_in), scale, scale, l_ref


def _map_full_res_to_working(
    pts_full: np.ndarray,
    *,
    working_shape: tuple[int, int],
    scale_x: float,
    scale_y: float,
    coordinate_mode: str,
) -> np.ndarray:
    """Analytical inverse of map_working_corners_to_full_res clipped to working bounds."""
    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    mapped = np.empty_like(pts_full, dtype=np.float64)
    if coordinate_mode == "origin":
        mapped[:, 0] = pts_full[:, 0] * scale_x
        mapped[:, 1] = pts_full[:, 1] * scale_y
    else:
        mapped[:, 0] = (pts_full[:, 0] + 0.5) * scale_x - 0.5
        mapped[:, 1] = (pts_full[:, 1] + 0.5) * scale_y - 0.5
    mapped[:, 0] = np.clip(mapped[:, 0], 0.0, float(w_work - 1))
    mapped[:, 1] = np.clip(mapped[:, 1], 0.0, float(h_work - 1))
    return np.ascontiguousarray(mapped, dtype=np.float64)


def _map_working_to_full_res_generic(
    pts_work: np.ndarray,
    *,
    frame: PreprocessedFrame | None,
    full_shape: tuple[int, int],
    scale_x: float,
    scale_y: float,
    coordinate_mode: str,
) -> np.ndarray:
    """Convert working coordinates to full resolution via frame helper or uniform scale."""
    if frame is not None:
        return map_working_corners_to_full_res(
            pts_work, frame, coordinate_mode=coordinate_mode, clip=True
        )
    h_full, w_full = int(full_shape[0]), int(full_shape[1])
    mapped = np.empty_like(pts_work, dtype=np.float64)
    if coordinate_mode == "origin":
        mapped[:, 0] = pts_work[:, 0] / scale_x
        mapped[:, 1] = pts_work[:, 1] / scale_y
    else:
        mapped[:, 0] = (pts_work[:, 0] + 0.5) / scale_x - 0.5
        mapped[:, 1] = (pts_work[:, 1] + 0.5) / scale_y - 0.5
    mapped[:, 0] = np.clip(mapped[:, 0], 0.0, float(w_full - 1))
    mapped[:, 1] = np.clip(mapped[:, 1], 0.0, float(h_full - 1))
    return np.ascontiguousarray(mapped, dtype=np.float64)


def validate_manual_corners(
    corners: Any,
    *,
    frame: PreprocessedFrame | None = None,
    image_shape: tuple[int, int] | None = None,
    coordinate_space: str = "working",
    coordinate_mode: str = "origin",
    auto_reorder: bool = False,
    orientation_policy: str | None = None,
    config: dict[str, Any] | None = None,
    min_corner_distance_px: float | None = None,
    min_edge_length_px: float | None = None,
    min_area_px2: float | None = None,
    min_angle_deg: float | None = None,
    max_angle_deg: float | None = None,
    max_aspect_ratio: float = 12.0,
    min_opposing_edge_ratio: float = 0.08,
    raise_on_invalid: bool = False,
) -> ManualValidationResult:
    """Validate manual four-corner coordinates using canonical working-space geometry.

    Validates shape, finiteness, and bounds strictly in the caller's
    ``coordinate_space`` before mapping to maintain synchronized ``pts_work``
    and ``pts_full`` representations. All primary geometric threshold checks run
    on ``pts_work`` in canonical working-coordinate space, paired with Phase 6
    homography safety-floor checks on ``pts_full`` so equivalent physical
    quadrilaterals receive identical outcomes under uniform and non-uniform scaling.
    """
    if not isinstance(coordinate_space, str) or coordinate_space not in _VALID_COORDINATE_SPACES:
        raise ConfigurationError(
            f"coordinate_space must be one of {sorted(_VALID_COORDINATE_SPACES)}, "
            f"got {coordinate_space!r}."
        )
    if not isinstance(coordinate_mode, str) or coordinate_mode not in _VALID_COORDINATE_MODES:
        raise ConfigurationError(
            f"coordinate_mode must be one of {sorted(_VALID_COORDINATE_MODES)}, "
            f"got {coordinate_mode!r}."
        )
    if not isinstance(auto_reorder, bool):
        raise ConfigurationError(f"auto_reorder must be a boolean, got {auto_reorder!r}.")
    if not isinstance(raise_on_invalid, bool):
        raise ConfigurationError(
            f"raise_on_invalid must be a boolean, got {raise_on_invalid!r}."
        )
    if orientation_policy is not None:
        if (
            not isinstance(orientation_policy, str)
            or orientation_policy not in _VALID_MANUAL_POLICIES
        ):
            raise ConfigurationError(
                f"orientation_policy must be one of {sorted(_VALID_MANUAL_POLICIES)}, "
                f"got {orientation_policy!r}."
            )
    if auto_reorder and orientation_policy == "preserve":
        raise ConfigurationError(
            "orientation_policy='preserve' cannot be combined with auto_reorder=True."
        )

    eff_policy = (
        orientation_policy
        if orientation_policy is not None
        else ("auto" if auto_reorder else "preserve")
    )

    cfg = _resolve_config_dict(config)
    working_shape, full_shape, sx, sy, l_ref = _resolve_scale_context(
        frame=frame,
        image_shape=image_shape,
        coordinate_space=coordinate_space,
        cfg=cfg,
    )

    eff_min_dist_ovr = _validate_positive_float_override(
        min_corner_distance_px, name="min_corner_distance_px"
    )
    eff_min_edge_ovr = _validate_positive_float_override(
        min_edge_length_px, name="min_edge_length_px"
    )
    eff_min_area_ovr = _validate_positive_float_override(
        min_area_px2, name="min_area_px2"
    )

    eff_min_angle = _HARD_MIN_ANGLE_DEG if min_angle_deg is None else float(min_angle_deg)
    eff_max_angle = _HARD_MAX_ANGLE_DEG if max_angle_deg is None else float(max_angle_deg)
    if (
        not is_real_number(eff_min_angle)
        or not is_real_number(eff_max_angle)
        or not (0.0 < eff_min_angle < eff_max_angle < 180.0)
    ):
        raise ConfigurationError(
            "Angle bounds must satisfy 0 < min_angle_deg < max_angle_deg < 180."
        )
    if not is_real_number(max_aspect_ratio) or float(max_aspect_ratio) < 1.0:
        raise ConfigurationError(f"max_aspect_ratio must be >= 1.0, got {max_aspect_ratio!r}.")
    if (
        not is_real_number(min_opposing_edge_ratio)
        or not (0.0 < float(min_opposing_edge_ratio) <= 1.0)
    ):
        raise ConfigurationError(
            f"min_opposing_edge_ratio must be in (0, 1], got {min_opposing_edge_ratio!r}."
        )

    s_lin = min(sx, sy)
    s_area = sx * sy
    h_work, w_work = working_shape
    h_full, w_full = full_shape
    r_small = min(1.0, float(max(h_work, w_work)) / l_ref)
    cfg_edge = float(get_config_value(cfg, "detection.min_edge_length_px", 20.0))

    t_edge_work = max(_PHASE6_MIN_EDGE_LENGTH_PX, cfg_edge * r_small)
    t_dist_work = max(_PHASE6_MIN_CORNER_DIST_PX, 2.0 * r_small)
    t_area_work = max(_PHASE6_MIN_AREA_PX2, 0.5 * (t_edge_work ** 2))

    if eff_min_edge_ovr is not None:
        t_edge_work = eff_min_edge_ovr if coordinate_space == "working" else eff_min_edge_ovr * s_lin
    if eff_min_dist_ovr is not None:
        t_dist_work = eff_min_dist_ovr if coordinate_space == "working" else eff_min_dist_ovr * s_lin
    if eff_min_area_ovr is not None:
        t_area_work = eff_min_area_ovr if coordinate_space == "working" else eff_min_area_ovr * s_area

    t_edge_full_bound = max(_PHASE6_MIN_EDGE_LENGTH_PX, t_edge_work / s_lin)
    t_dist_full_bound = max(_PHASE6_MIN_CORNER_DIST_PX, t_dist_work / s_lin)
    t_area_full = max(_PHASE6_MIN_AREA_PX2, t_area_work / s_area)

    diagnostics: dict[str, Any] = {
        "scale_x": float(sx),
        "scale_y": float(sy),
        "s_lin": float(s_lin),
        "s_area": float(s_area),
        "r_small": float(r_small),
        "T_edge_work": float(t_edge_work),
        "T_dist_work": float(t_dist_work),
        "T_area_work": float(t_area_work),
        "T_edge_full_bound": float(t_edge_full_bound),
        "T_dist_full_bound": float(t_dist_full_bound),
        "T_area_full": float(t_area_full),
        "orientation_policy": eff_policy,
    }

    def _finish_invalid(
        errs: list[str],
        warns: list[str] | None = None,
    ) -> ManualValidationResult:
        res = ManualValidationResult(
            is_valid=False,
            errors=tuple(errs),
            warnings=tuple(warns or ()),
            coordinate_space=coordinate_space,
            coordinate_mode=coordinate_mode,
            ordered_corners_working=None,
            ordered_corners_full_res=None,
            was_reordered=False,
            diagnostics=diagnostics,
        )
        if raise_on_invalid:
            raise GeometryError(
                "; ".join(res.errors),
                context={"errors": res.errors, "coordinate_space": coordinate_space},
            )
        return res

    # Step 1: Shape, numeric type, finiteness, and pre-conversion bounds validation
    try:
        pts = np.array(corners, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        return _finish_invalid([f"Invalid corner coordinate array: {exc}"])

    if pts.shape != (4, 2):
        return _finish_invalid([f"Expected (4, 2) corner array, got shape {pts.shape}."])
    if not np.all(np.isfinite(pts)):
        return _finish_invalid(["Corner coordinates contain non-finite values (NaN or Inf)."])

    bound_h, bound_w = working_shape if coordinate_space == "working" else full_shape
    oob_errors: list[str] = []
    for idx in range(4):
        px, py = float(pts[idx, 0]), float(pts[idx, 1])
        if px < 0.0 or px > float(bound_w - 1) or py < 0.0 or py > float(bound_h - 1):
            oob_errors.append(
                f"Corner P{idx} ({px:.2f}, {py:.2f}) is out of {coordinate_space} bounds "
                f"[0, {bound_w - 1}] x [0, {bound_h - 1}]."
            )
    if oob_errors:
        return _finish_invalid(oob_errors)

    # Steps 2-4: Maintain synchronized pts_work and pts_full
    if coordinate_space == "working":
        pts_work = np.ascontiguousarray(pts, dtype=np.float64)
        pts_full = _map_working_to_full_res_generic(
            pts_work,
            frame=frame,
            full_shape=full_shape,
            scale_x=sx,
            scale_y=sy,
            coordinate_mode=coordinate_mode,
        )
    else:
        pts_full = np.ascontiguousarray(pts, dtype=np.float64)
        pts_work = _map_full_res_to_working(
            pts_full,
            working_shape=working_shape,
            scale_x=sx,
            scale_y=sy,
            coordinate_mode=coordinate_mode,
        )

    # Step 5: Canonical working-space geometric checks and ordering
    errors: list[str] = []
    warnings: list[str] = []

    min_dist_work = _min_pairwise_distance(pts_work)
    if min_dist_work <= 1e-3 or min_dist_work < t_dist_work:
        errors.append(
            f"Working-space corner separation too small "
            f"({min_dist_work:.2f} < {t_dist_work:.2f} px)."
        )

    if len(convex_hull_indices_2d(pts_work)) != 4:
        errors.append(
            "Corners do not form 4 distinct convex-hull vertices (concave or collinear points)."
        )

    if errors:
        return _finish_invalid(errors, warnings)

    was_reordered = False
    if not auto_reorder:
        consistent, sign = has_consistent_non_zero_winding(pts_work)
        if not consistent or _has_self_intersection(pts_work):
            errors.append(
                "Corner sequence is self-intersecting (crossed/bowtie) or non-convex; "
                "uncross corners or pass auto_reorder=True."
            )
            return _finish_invalid(errors, warnings)

        if eff_policy == "preserve":
            if sign == 1:
                perm = [0, 1, 2, 3]
            else:
                perm = [0, 3, 2, 1]
                was_reordered = True
                warnings.append(
                    "Counterclockwise corner sequence canonicalized to clockwise "
                    "[TL, TR, BR, BL] preserving P0 as TL."
                )
        else:
            cyclic_work = order_corners_cyclic(
                pts_work,
                validate_input_order=True,
                min_corner_distance_px=1e-3,
                min_edge_length_px=1e-3,
                min_angle_deg=0.1,
                max_angle_deg=179.9,
                min_area_px2=1e-3,
            )
            oriented = assign_document_orientation(
                cyclic_work, orientation_policy=eff_policy
            ).corners
            perm = _match_vertex_permutation(pts_work, oriented)
            was_reordered = perm != [0, 1, 2, 3]
    else:
        cyclic_work = order_corners_cyclic(
            pts_work,
            validate_input_order=False,
            min_corner_distance_px=1e-3,
            min_edge_length_px=1e-3,
            min_angle_deg=0.1,
            max_angle_deg=179.9,
            min_area_px2=1e-3,
        )
        oriented = assign_document_orientation(
            cyclic_work, orientation_policy=eff_policy
        ).corners
        perm = _match_vertex_permutation(pts_work, oriented)
        was_reordered = perm != [0, 1, 2, 3]
        if was_reordered:
            warnings.append(
                f"Corners canonically reordered under orientation_policy={eff_policy!r} "
                "(auto_reorder=True)."
            )

    ordered_work = np.ascontiguousarray(pts_work[perm], dtype=np.float64)
    ordered_full = np.ascontiguousarray(pts_full[perm], dtype=np.float64)

    edges_work = compute_edge_lengths(ordered_work)
    if min(edges_work) < t_edge_work:
        errors.append(
            f"Working-space edge length too short "
            f"({min(edges_work):.2f} < {t_edge_work:.2f} px)."
        )

    area_work = abs(polygon_signed_area(ordered_work))
    if area_work < t_area_work:
        errors.append(
            f"Working-space polygon area too small "
            f"({area_work:.2f} < {t_area_work:.2f} px^2)."
        )

    angles_work = compute_interior_angles_deg(ordered_work)
    if any(ang < eff_min_angle or ang > eff_max_angle for ang in angles_work):
        errors.append(
            f"Interior angle(s) {[round(a, 2) for a in angles_work]} outside "
            f"[{eff_min_angle:.1f}, {eff_max_angle:.1f}] deg."
        )

    top_w, right_w, bottom_w, left_w = edges_work
    w_rep = 0.5 * (top_w + bottom_w)
    h_rep = 0.5 * (left_w + right_w)
    if min(w_rep, h_rep) <= 1e-6:
        errors.append("Quadrilateral representative dimension is collapsed.")
    else:
        aspect = max(w_rep, h_rep) / min(w_rep, h_rep)
        if aspect > float(max_aspect_ratio):
            errors.append(
                f"Quadrilateral aspect ratio ({aspect:.2f}) exceeds max_aspect_ratio "
                f"({float(max_aspect_ratio):.2f})."
            )

    taper_work = compute_opposing_edge_taper_ratio(ordered_work)
    if taper_work < float(min_opposing_edge_ratio):
        errors.append(
            f"Extreme perspective taper (taper_ratio={taper_work:.4f} < "
            f"{float(min_opposing_edge_ratio):.4f})."
        )

    # Step 6: Phase 6 full-resolution homography safety-floor checks on pts_full
    min_dist_full = _min_pairwise_distance(ordered_full)
    if min_dist_full < _PHASE6_MIN_CORNER_DIST_PX:
        errors.append(
            f"Full-resolution corner separation ({min_dist_full:.2f} px) below Phase 6 "
            f"safety floor ({_PHASE6_MIN_CORNER_DIST_PX:.1f} px)."
        )
    edges_full = compute_edge_lengths(ordered_full)
    if min(edges_full) < _PHASE6_MIN_EDGE_LENGTH_PX:
        errors.append(
            f"Full-resolution edge length ({min(edges_full):.2f} px) below Phase 6 "
            f"safety floor ({_PHASE6_MIN_EDGE_LENGTH_PX:.1f} px)."
        )
    area_full = abs(polygon_signed_area(ordered_full))
    if area_full < _PHASE6_MIN_AREA_PX2:
        errors.append(
            f"Full-resolution polygon area ({area_full:.2f} px^2) below Phase 6 "
            f"safety floor ({_PHASE6_MIN_AREA_PX2:.1f} px^2)."
        )
    if len(convex_hull_indices_2d(ordered_full)) != 4:
        errors.append("Full-resolution projected quadrilateral lost 4-vertex convexity.")
    full_consistent, full_sign = has_consistent_non_zero_winding(ordered_full)
    if not full_consistent or full_sign != 1:
        errors.append("Full-resolution projected quadrilateral failed positive clockwise winding.")

    if errors:
        return _finish_invalid(errors, warnings)

    # Soft diagnostic warnings in canonical working space
    soft_min_ang = float(get_config_value(cfg, "detection.min_interior_angle_deg", 25.0))
    soft_max_ang = float(get_config_value(cfg, "detection.max_interior_angle_deg", 155.0))
    if any(ang < soft_min_ang or ang > soft_max_ang for ang in angles_work):
        warnings.append(
            f"Interior angle(s) {[round(a, 1) for a in angles_work]} outside typical "
            f"[{soft_min_ang:.1f}, {soft_max_ang:.1f}] deg range; verify perspective."
        )

    area_ratio = area_work / float(w_work * h_work)
    soft_min_ratio = float(get_config_value(cfg, "detection.min_contour_area_ratio", 0.03))
    if area_ratio < soft_min_ratio:
        warnings.append(
            f"Selected quad area_ratio ({area_ratio:.4f}) is below {soft_min_ratio:.2f}."
        )

    # Step 7: Report metrics in caller's requested coordinate_space
    if coordinate_space == "working":
        reported_area = area_work
        reported_edges = edges_work
        reported_angles = angles_work
        reported_taper = taper_work
    else:
        reported_area = area_full
        reported_edges = edges_full
        reported_angles = compute_interior_angles_deg(ordered_full)
        reported_taper = compute_opposing_edge_taper_ratio(ordered_full)

    return ManualValidationResult(
        is_valid=True,
        errors=(),
        warnings=tuple(warnings),
        coordinate_space=coordinate_space,
        coordinate_mode=coordinate_mode,
        ordered_corners_working=ordered_work,
        ordered_corners_full_res=ordered_full,
        was_reordered=was_reordered,
        area_px2=float(reported_area),
        area_ratio=float(area_ratio),
        interior_angles_deg=reported_angles,
        edge_lengths_px=reported_edges,
        taper_ratio=float(reported_taper),
        diagnostics=diagnostics,
    )


def compute_reset_corners(
    frame: PreprocessedFrame,
    *,
    initial_detection: DetectionResult | None = None,
    to_inset: bool = False,
    inset_ratio: float | None = None,
    coordinate_mode: str = "origin",
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute reset corners from initial auto-detection or 10% inset fallback."""
    if not isinstance(frame, PreprocessedFrame):
        raise GeometryError(
            f"Expected PreprocessedFrame instance, got {type(frame).__name__}."
        )
    if not isinstance(to_inset, bool):
        raise ConfigurationError(f"to_inset must be a boolean, got {to_inset!r}.")
    if not isinstance(coordinate_mode, str) or coordinate_mode not in _VALID_COORDINATE_MODES:
        raise ConfigurationError(
            f"coordinate_mode must be one of {sorted(_VALID_COORDINATE_MODES)}, "
            f"got {coordinate_mode!r}."
        )

    cfg = _resolve_config_dict(config)
    if (
        not to_inset
        and initial_detection is not None
        and isinstance(initial_detection, DetectionResult)
        and initial_detection.success
        and not initial_detection.fallback_used
        and initial_detection.corners_working is not None
    ):
        work_copy = np.array(initial_detection.corners_working, dtype=np.float64, copy=True)
        if initial_detection.corners_full_res is not None and coordinate_mode == "origin":
            full_copy = np.array(initial_detection.corners_full_res, dtype=np.float64, copy=True)
        else:
            full_copy = map_working_corners_to_full_res(
                work_copy, frame, coordinate_mode=coordinate_mode, clip=True
            )
        return work_copy, full_copy, "auto_detected"

    eff_inset = (
        float(inset_ratio)
        if inset_ratio is not None
        else float(get_config_value(cfg, "detection.manual_default_inset_ratio", 0.10))
    )
    inset_work = build_manual_inset_quad(frame.working_shape, inset_ratio=eff_inset)
    inset_full = map_working_corners_to_full_res(
        inset_work, frame, coordinate_mode=coordinate_mode, clip=True
    )
    return inset_work, inset_full, "inset_fallback"


def _apply_rotation_to_transform(
    base_transform: TransformationResult,
    rotation_degrees: int,
) -> TransformationResult:
    """Build a rotated TransformationResult from an unrotated base transformation."""
    eff_rot = _validate_rotation_degrees(rotation_degrees)
    rotated_img = rotate_warped_image(base_transform.image, rotation_degrees=eff_rot)
    out_w = int(rotated_img.shape[1])
    out_h = int(rotated_img.shape[0])
    base_orient = base_transform.output_orientation
    if eff_rot in {90, 270}:
        final_orient = "portrait" if base_orient == "landscape" else "landscape"
    else:
        final_orient = base_orient

    return TransformationResult(
        image=rotated_img,
        homography=np.array(base_transform.homography, dtype=np.float64, copy=True),
        src_corners=np.array(base_transform.src_corners, dtype=np.float64, copy=True),
        dst_corners=np.array(base_transform.dst_corners, dtype=np.float64, copy=True),
        pre_rotation_size=base_transform.pre_rotation_size,
        output_size=(out_w, out_h),
        rotation_degrees=eff_rot,
        is_landscape=(final_orient == "landscape"),
        output_orientation=final_orient,
        orientation_policy=base_transform.orientation_policy,
        coordinate_mode=base_transform.coordinate_mode,
        detection_succeeded=base_transform.detection_succeeded,
        used_fallback_quad=base_transform.used_fallback_quad,
        reprojection_error_px=base_transform.reprojection_error_px,
        normalized_condition_number=base_transform.normalized_condition_number,
        min_denominator_ratio=base_transform.min_denominator_ratio,
        timing_ms=base_transform.timing_ms,
        notes=base_transform.notes,
    )


def _warp_preserved_full_res(
    frame: PreprocessedFrame,
    ordered_full_res: np.ndarray,
    *,
    cfg: dict[str, Any],
    output_aspect_ratio: str | None,
    interpolation: str | None,
    border_mode: str | None,
    coordinate_mode: str,
    extra_notes: tuple[str, ...] = (),
) -> TransformationResult:
    """Execute Phase 6 primitives while preserving user-supplied P0 -> dst[0] order."""
    t0 = time.perf_counter()
    eff_interp = (
        interpolation
        if interpolation is not None
        else get_config_value(cfg, "transformation.interpolation", "INTER_LINEAR")
    )
    if not isinstance(eff_interp, str) or eff_interp not in _INTERPOLATION_MAP:
        raise ConfigurationError(
            f"transformation.interpolation must be one of {sorted(_INTERPOLATION_MAP)}, "
            f"got {eff_interp!r}."
        )
    eff_border = (
        border_mode
        if border_mode is not None
        else get_config_value(cfg, "transformation.border_mode", "BORDER_REPLICATE")
    )
    if not isinstance(eff_border, str) or eff_border not in _BORDER_MODE_MAP:
        raise ConfigurationError(
            f"transformation.border_mode must be one of {sorted(_BORDER_MODE_MAP)}, "
            f"got {eff_border!r}."
        )

    top, right, bottom, left = compute_edge_lengths(ordered_full_res)
    w_rep = 0.5 * (top + bottom)
    h_rep = 0.5 * (left + right)
    intrinsic_policy = "landscape" if w_rep > h_rep else "portrait"

    dim_res = analyze_output_dimensions(
        ordered_full_res,
        config=cfg,
        output_aspect_ratio=output_aspect_ratio,
        orientation_policy=intrinsic_policy,
        rotation_degrees=0,
    )
    pre_size = dim_res.pre_rotation_size
    homography, dst_corners, reproj_err, cond_norm, w_ratio = compute_perspective_matrix(
        ordered_full_res,
        pre_size,
    )

    warped_pre = cv2.warpPerspective(
        frame.full_res_bgr,
        homography,
        pre_size,
        flags=_INTERPOLATION_MAP[eff_interp],
        borderMode=_BORDER_MODE_MAP[eff_border],
    )
    warped_u8 = np.ascontiguousarray(warped_pre, dtype=np.uint8)
    expected_shape = (pre_size[1], pre_size[0])
    if warped_u8.dtype != np.uint8 or warped_u8.shape[:2] != expected_shape:
        raise GeometryError(
            f"Warped output shape/dtype mismatch: expected {expected_shape} uint8, "
            f"got {warped_u8.shape} {warped_u8.dtype}."
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    notes = (*dim_res.notes, *extra_notes)
    return TransformationResult(
        image=warped_u8,
        homography=homography,
        src_corners=np.array(ordered_full_res, dtype=np.float64, copy=True),
        dst_corners=dst_corners,
        pre_rotation_size=pre_size,
        output_size=pre_size,
        rotation_degrees=0,
        is_landscape=(dim_res.output_orientation == "landscape"),
        output_orientation=dim_res.output_orientation,
        orientation_policy="preserve",
        coordinate_mode=coordinate_mode,
        detection_succeeded=True,
        used_fallback_quad=False,
        reprojection_error_px=float(reproj_err),
        normalized_condition_number=float(cond_norm),
        min_denominator_ratio=float(w_ratio),
        timing_ms=float(elapsed_ms),
        notes=notes,
    )


def _clone_detection_result(det: DetectionResult) -> DetectionResult:
    """Create an isolated shallow-structure copy of a DetectionResult with owned arrays."""
    return DetectionResult(
        success=bool(det.success),
        corners_working=(
            np.array(det.corners_working, dtype=np.float64, copy=True)
            if det.corners_working is not None
            else None
        ),
        corners_full_res=(
            np.array(det.corners_full_res, dtype=np.float64, copy=True)
            if det.corners_full_res is not None
            else None
        ),
        confidence=float(det.confidence),
        is_confident=bool(det.is_confident),
        needs_manual_review=bool(det.needs_manual_review),
        touches_boundary=bool(det.touches_boundary),
        is_clipped=bool(det.is_clipped),
        selected_candidate=det.selected_candidate,
        candidates=list(det.candidates),
        reasons=list(det.reasons),
        fallback_used=bool(det.fallback_used),
        timing_ms=dict(det.timing_ms),
    )


def _commit_artifacts(
    target: PipelineArtifacts | None,
    *,
    preprocessed: PreprocessedFrame | None = None,
    sobel: SobelResult | None = None,
    clear_sobel: bool = False,
    canny: CannyResult | None = None,
    morphology: MorphologyResult | None = None,
    contour_overlay: np.ndarray | None = None,
    corner_overlay: np.ndarray | None = None,
    warped_raw: np.ndarray | None = None,
    clear_warped_raw: bool = False,
    reset_downstream: bool = False,
    timings: dict[str, float] | None = None,
) -> None:
    """Atomically commit validated outputs to caller-provided PipelineArtifacts."""
    if target is None:
        return
    if reset_downstream:
        target.sobel_gx = None
        target.sobel_gy = None
        target.sobel_magnitude = None
        target.sobel_orientation = None
        target.canny_edges = None
        target.morphology_edges = None
        target.contour_overlay = None
        target.corner_overlay = None
        target.warped_raw = None
        target.stage_timings_ms.clear()
    if preprocessed is not None:
        target.preprocessed = preprocessed
    if clear_sobel and sobel is None:
        target.sobel_gx = None
        target.sobel_gy = None
        target.sobel_magnitude = None
        target.sobel_orientation = None
        target.stage_timings_ms.pop("sobel", None)
    elif sobel is not None:
        target.sobel_gx = sobel.gx
        target.sobel_gy = sobel.gy
        target.sobel_magnitude = sobel.magnitude
        target.sobel_orientation = sobel.orientation
    if canny is not None:
        target.canny_edges = canny.edges
    if morphology is not None:
        target.morphology_edges = morphology.image
    if contour_overlay is not None:
        target.contour_overlay = contour_overlay
    if corner_overlay is not None:
        target.corner_overlay = corner_overlay
    if clear_warped_raw:
        target.warped_raw = None
    elif warped_raw is not None:
        target.warped_raw = np.array(warped_raw, dtype=np.uint8, copy=True, order="C")
    if timings:
        target.stage_timings_ms.update(timings)


class DocumentScannerPipeline:
    """Stateful-capable headless CV pipeline with cached manual adjustment."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._config: dict[str, Any] = _resolve_config_dict(config)
        self._frame: PreprocessedFrame | None = None
        self._initial_detection: DetectionResult | None = None
        self._current_detection: DetectionResult | None = None
        self._base_transformation: TransformationResult | None = None
        self._last_transformation: TransformationResult | None = None
        self._last_enhancement: EnhancementResult | None = None
        self._last_enhancement_options: dict[str, Any] = {}
        self._last_artifacts: PipelineArtifacts | None = None
        self._last_scan_result: ScanResult | None = None
        self._last_validation_warnings: tuple[str, ...] = ()
        self._rotation_degrees: int = 0
        self._manual_override: bool = False

    @property
    def frame(self) -> PreprocessedFrame | None:
        return self._frame

    @property
    def initial_detection(self) -> DetectionResult | None:
        return (
            _clone_detection_result(self._initial_detection)
            if self._initial_detection is not None
            else None
        )

    @property
    def current_detection(self) -> DetectionResult | None:
        return (
            _clone_detection_result(self._current_detection)
            if self._current_detection is not None
            else None
        )

    @property
    def last_transformation(self) -> TransformationResult | None:
        return self._last_transformation

    @property
    def last_enhancement(self) -> EnhancementResult | None:
        return self._last_enhancement

    @property
    def last_artifacts(self) -> PipelineArtifacts | None:
        return self._last_artifacts

    @property
    def last_scan_result(self) -> ScanResult | None:
        return self._last_scan_result

    @property
    def last_validation_warnings(self) -> tuple[str, ...]:
        return self._last_validation_warnings

    @property
    def rotation_degrees(self) -> int:
        return self._rotation_degrees

    @property
    def manual_override(self) -> bool:
        return self._manual_override

    def _prepare_frame_detached(
        self,
        source: ImageSource | np.ndarray | PreprocessedFrame,
        *,
        metadata: ImageMetadata | None = None,
        max_dimension: int | None = None,
        border_padding_px: int | None = None,
    ) -> PreprocessedFrame:
        """Load/preprocess source into a PreprocessedFrame without mutating self."""
        if isinstance(source, PreprocessedFrame):
            return source
        if isinstance(source, np.ndarray):
            if metadata is None:
                h, w = int(source.shape[0]), int(source.shape[1]) if source.ndim >= 2 else 0
                eff_meta = ImageMetadata(
                    source_name="array_input",
                    raw_width=w,
                    raw_height=h,
                    width=w,
                    height=h,
                )
            else:
                eff_meta = metadata
            return preprocess_frame(
                source,
                eff_meta,
                config=self._config,
                max_dimension=max_dimension,
                border_padding_px=border_padding_px,
            )

        if max_dimension is None and border_padding_px is None:
            return load_and_preprocess(source, config=self._config)
        # Allow dimension/padding overrides via preprocess_frame
        from src.preprocessing.loader import load_image

        full_bgr, loaded_meta = load_image(source, config=self._config)
        return preprocess_frame(
            full_bgr,
            loaded_meta,
            config=self._config,
            max_dimension=max_dimension,
            border_padding_px=border_padding_px,
        )

    def prepare(
        self,
        source: ImageSource | np.ndarray | PreprocessedFrame,
        *,
        metadata: ImageMetadata | None = None,
        max_dimension: int | None = None,
        border_padding_px: int | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> PreprocessedFrame:
        """Ingest and preprocess an image, caching the frame and resetting downstream caches."""
        _validate_artifacts_arg(artifacts)
        t0 = time.perf_counter()
        prepared = self._prepare_frame_detached(
            source,
            metadata=metadata,
            max_dimension=max_dimension,
            border_padding_px=border_padding_px,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._frame = prepared
        self._initial_detection = None
        self._current_detection = None
        self._base_transformation = None
        self._last_transformation = None
        self._last_enhancement = None
        self._last_enhancement_options = {}
        self._last_scan_result = None
        self._last_validation_warnings = ()
        self._rotation_degrees = 0
        self._manual_override = False

        local_art = artifacts if artifacts is not None else PipelineArtifacts()
        _commit_artifacts(
            local_art,
            preprocessed=prepared,
            reset_downstream=True,
            timings={"preprocessing": elapsed_ms},
        )
        self._last_artifacts = local_art
        return prepared

    def _run_detection_detached(
        self,
        target_frame: PreprocessedFrame,
        *,
        include_sobel: bool,
        fallback_to_manual: bool | None,
        coordinate_mode: str,
    ) -> tuple[DetectionResult, SobelResult | None, CannyResult, MorphologyResult, PipelineArtifacts, np.ndarray | None, float]:
        """Run Phase 3-5 detection into isolated local objects."""
        if not isinstance(include_sobel, bool):
            raise ConfigurationError(
                f"include_sobel must be a boolean, got {include_sobel!r}."
            )
        if not isinstance(coordinate_mode, str) or coordinate_mode not in _VALID_COORDINATE_MODES:
            raise ConfigurationError(
                f"coordinate_mode must be one of {sorted(_VALID_COORDINATE_MODES)}, "
                f"got {coordinate_mode!r}."
            )

        t0 = time.perf_counter()
        scratch_art = PipelineArtifacts(preprocessed=target_frame)
        sobel_res = (
            detect_sobel_edges(
                target_frame,
                config=self._config,
                artifacts=scratch_art,
            )
            if include_sobel
            else None
        )
        canny_res = detect_canny_edges(target_frame, config=self._config, artifacts=scratch_art)
        morph_res = bridge_edge_gaps(canny_res.edges, config=self._config, artifacts=scratch_art)
        det_res = run_document_detection(
            morph_res.image,
            frame=target_frame,
            config=self._config,
            artifacts=scratch_art,
            fallback_to_manual=fallback_to_manual,
            raise_on_empty=False,
        )
        if det_res.corners_working is not None and coordinate_mode == "pixel_center":
            det_res.corners_full_res = map_working_corners_to_full_res(
                det_res.corners_working,
                target_frame,
                coordinate_mode=coordinate_mode,
                clip=True,
            )

        corner_overlay = (
            render_corner_overlay(target_frame.working_bgr, det_res.corners_working)
            if det_res.corners_working is not None
            else None
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return det_res, sobel_res, canny_res, morph_res, scratch_art, corner_overlay, elapsed_ms

    def detect_document(
        self,
        source: ImageSource | np.ndarray | PreprocessedFrame | None = None,
        *,
        metadata: ImageMetadata | None = None,
        include_sobel: bool = False,
        fallback_to_manual: bool | None = None,
        coordinate_mode: str = "origin",
        artifacts: PipelineArtifacts | None = None,
    ) -> DetectionResult:
        """Detect document boundary on a new source or the cached PreprocessedFrame."""
        _validate_artifacts_arg(artifacts)
        if source is not None:
            target_frame = self._prepare_frame_detached(source, metadata=metadata)
        elif self._frame is not None:
            target_frame = self._frame
        else:
            raise GeometryError(
                "No image frame cached; pass source to detect_document() or call prepare() first."
            )

        det_res, sobel_res, canny_res, morph_res, scratch_art, corner_overlay, _ = (
            self._run_detection_detached(
                target_frame,
                include_sobel=include_sobel,
                fallback_to_manual=fallback_to_manual,
                coordinate_mode=coordinate_mode,
            )
        )

        # Atomic commit
        self._frame = target_frame
        self._initial_detection = _clone_detection_result(det_res)
        self._current_detection = _clone_detection_result(det_res)
        self._base_transformation = None
        self._last_transformation = None
        self._last_enhancement = None
        self._last_scan_result = None
        self._last_validation_warnings = ()
        self._rotation_degrees = 0
        self._manual_override = False

        out_art = artifacts if artifacts is not None else PipelineArtifacts()
        _commit_artifacts(
            out_art,
            preprocessed=target_frame,
            sobel=sobel_res,
            clear_sobel=(not include_sobel),
            canny=canny_res,
            morphology=morph_res,
            contour_overlay=scratch_art.contour_overlay,
            corner_overlay=corner_overlay,
            clear_warped_raw=True,
            timings=scratch_art.stage_timings_ms,
        )
        self._last_artifacts = out_art
        return det_res

    def _resolve_enhancement_opts(
        self,
        *,
        enhancement_mode: str | None,
        enhancement_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Resolve effective enhancement parameters without mutating cached options."""
        if enhancement_kwargs is not None and not isinstance(enhancement_kwargs, dict):
            raise ConfigurationError(
                f"enhancement_kwargs must be a dict or None, got {type(enhancement_kwargs).__name__}."
            )
        if enhancement_mode is not None or enhancement_kwargs is not None:
            opts: dict[str, Any] = dict(enhancement_kwargs or {})
            if enhancement_mode is not None:
                opts["mode"] = enhancement_mode
            return opts
        return dict(self._last_enhancement_options)

    def _compute_warp_pair(
        self,
        target_frame: PreprocessedFrame,
        ordered_full: np.ndarray,
        *,
        eff_policy: str,
        eff_rot: int,
        coordinate_mode: str,
        output_aspect_ratio: str | None,
        interpolation: str | None,
        border_mode: str | None,
        validate_input_order: bool,
        extra_notes: tuple[str, ...],
    ) -> tuple[TransformationResult, TransformationResult]:
        """Compute (base_unrotated_transform, rotated_transform) without mutating state."""
        if eff_policy == "preserve":
            base_t = _warp_preserved_full_res(
                target_frame,
                ordered_full,
                cfg=self._config,
                output_aspect_ratio=output_aspect_ratio,
                interpolation=interpolation,
                border_mode=border_mode,
                coordinate_mode=coordinate_mode,
                extra_notes=extra_notes,
            )
        else:
            raw_t = warp_perspective(
                target_frame.full_res_bgr,
                ordered_full,
                config=self._config,
                output_aspect_ratio=output_aspect_ratio,
                orientation_policy=eff_policy,
                interpolation=interpolation,
                border_mode=border_mode,
                rotation_degrees=0,
                validate_input_order=validate_input_order,
                artifacts=None,
            )
            base_t = TransformationResult(
                image=raw_t.image,
                homography=raw_t.homography,
                src_corners=raw_t.src_corners,
                dst_corners=raw_t.dst_corners,
                pre_rotation_size=raw_t.pre_rotation_size,
                output_size=raw_t.output_size,
                rotation_degrees=0,
                is_landscape=raw_t.is_landscape,
                output_orientation=raw_t.output_orientation,
                orientation_policy=raw_t.orientation_policy,
                coordinate_mode=coordinate_mode,
                detection_succeeded=raw_t.detection_succeeded,
                used_fallback_quad=raw_t.used_fallback_quad,
                reprojection_error_px=raw_t.reprojection_error_px,
                normalized_condition_number=raw_t.normalized_condition_number,
                min_denominator_ratio=raw_t.min_denominator_ratio,
                timing_ms=raw_t.timing_ms,
                notes=(*raw_t.notes, *extra_notes),
            )

        rot_t = _apply_rotation_to_transform(base_t, eff_rot)
        return base_t, rot_t

    def _build_manual_detection_snapshot(
        self,
        *,
        target_frame: PreprocessedFrame,
        ordered_work: np.ndarray,
        ordered_full: np.ndarray,
        warnings: tuple[str, ...],
        keep_initial: bool,
    ) -> DetectionResult:
        """Build updated DetectionResult preserving automatic detection confidence fields."""
        tol_px = float(get_config_value(self._config, "detection.boundary_touch_tolerance_px", 4.0))
        touching_edges = _detect_working_boundary_contacts(
            ordered_work,
            working_shape=target_frame.working_shape,
            tolerance_px=tol_px,
        )

        if keep_initial and self._initial_detection is not None:
            det = _clone_detection_result(self._initial_detection)
        else:
            det = DetectionResult(
                success=True,
                confidence=0.0,
                is_confident=False,
                needs_manual_review=True,
            )

        det.success = True
        det.fallback_used = False
        det.corners_working = np.array(ordered_work, dtype=np.float64, copy=True)
        det.corners_full_res = np.array(ordered_full, dtype=np.float64, copy=True)
        det.touches_boundary = len(touching_edges) > 0
        det.is_clipped = False
        det.reasons.append("manual_override: corners supplied and validated by user")
        for warn in warnings:
            det.reasons.append(f"manual_warning: {warn}")
        return det

    def recalculate_from_corners(
        self,
        corners: Any,
        *,
        frame: PreprocessedFrame | None = None,
        coordinate_space: str = "working",
        coordinate_mode: str = "origin",
        auto_reorder: bool = False,
        orientation_policy: str | None = None,
        rotation_degrees: int | None = None,
        output_aspect_ratio: str | None = None,
        interpolation: str | None = None,
        border_mode: str | None = None,
        enhance: bool = True,
        enhancement_mode: str | None = None,
        enhancement_kwargs: dict[str, Any] | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> ScanResult:
        """Validate manual corners and re-warp cached full-res pixels without re-detecting."""
        _validate_artifacts_arg(artifacts)
        if not isinstance(enhance, bool):
            raise ConfigurationError(f"enhance must be a boolean, got {enhance!r}.")

        if frame is not None:
            if not isinstance(frame, PreprocessedFrame):
                raise GeometryError(
                    f"Expected PreprocessedFrame instance or None, got {type(frame).__name__}."
                )
            target_frame = frame
        elif self._frame is not None:
            target_frame = self._frame
        else:
            raise GeometryError(
                "No cached PreprocessedFrame available; call prepare(), detect_document(), "
                "or pass frame= to recalculate_from_corners()."
            )

        eff_rot = (
            _validate_rotation_degrees(rotation_degrees)
            if rotation_degrees is not None
            else self._rotation_degrees
        )
        eff_enh_opts = self._resolve_enhancement_opts(
            enhancement_mode=enhancement_mode,
            enhancement_kwargs=enhancement_kwargs,
        )

        t0 = time.perf_counter()
        validation = validate_manual_corners(
            corners,
            frame=target_frame,
            coordinate_space=coordinate_space,
            coordinate_mode=coordinate_mode,
            auto_reorder=auto_reorder,
            orientation_policy=orientation_policy,
            config=self._config,
            raise_on_invalid=True,
        )
        assert validation.ordered_corners_working is not None
        assert validation.ordered_corners_full_res is not None
        ordered_work = validation.ordered_corners_working
        ordered_full = validation.ordered_corners_full_res
        eff_policy = str(validation.diagnostics["orientation_policy"])

        base_t, rot_t = self._compute_warp_pair(
            target_frame,
            ordered_full,
            eff_policy=eff_policy,
            eff_rot=eff_rot,
            coordinate_mode=coordinate_mode,
            output_aspect_ratio=output_aspect_ratio,
            interpolation=interpolation,
            border_mode=border_mode,
            validate_input_order=not auto_reorder,
            extra_notes=validation.warnings,
        )

        enh_res = (
            enhance_document(rot_t, config=self._config, artifacts=None, **eff_enh_opts)
            if enhance
            else None
        )
        corner_overlay = render_corner_overlay(target_frame.working_bgr, ordered_work)

        keep_initial = target_frame is self._frame
        updated_det = self._build_manual_detection_snapshot(
            target_frame=target_frame,
            ordered_work=ordered_work,
            ordered_full=ordered_full,
            warnings=validation.warnings,
            keep_initial=keep_initial,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        # Atomic commit of cached state and artifacts
        if not keep_initial:
            self._frame = target_frame
            self._initial_detection = None
        self._current_detection = _clone_detection_result(updated_det)
        self._base_transformation = base_t
        self._last_transformation = rot_t
        self._last_enhancement = enh_res
        self._last_enhancement_options = eff_enh_opts
        self._rotation_degrees = eff_rot
        self._manual_override = True
        self._last_validation_warnings = validation.warnings

        out_art = artifacts if artifacts is not None else PipelineArtifacts()
        timings: dict[str, float] = {
            "transformation": rot_t.timing_ms,
            "scanner_total": total_ms,
        }
        if enh_res is not None:
            timings["enhancement"] = enh_res.timing_ms
        _commit_artifacts(
            out_art,
            preprocessed=target_frame if (out_art.preprocessed is None or not keep_initial) else None,
            corner_overlay=corner_overlay,
            warped_raw=rot_t.image,
            timings=timings,
        )
        self._last_artifacts = out_art

        scan_res = ScanResult(
            metadata=target_frame.metadata,
            detection=updated_det,
            warped_image=rot_t.image,
            enhancement=enh_res,
            rotation_degrees=eff_rot,
            output_size=rot_t.output_size,
            manual_override=True,
            artifacts=out_art,
            total_timing_ms=total_ms,
        )
        self._last_scan_result = scan_res
        return scan_res

    def rotate(
        self,
        rotation_degrees: int,
        *,
        relative: bool = False,
        enhance: bool = True,
        enhancement_mode: str | None = None,
        enhancement_kwargs: dict[str, Any] | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> ScanResult:
        """Apply lossless 0/90/180/270 rotation to the cached warp without re-detecting."""
        _validate_artifacts_arg(artifacts)
        if not isinstance(relative, bool):
            raise ConfigurationError(f"relative must be a boolean, got {relative!r}.")
        if not isinstance(enhance, bool):
            raise ConfigurationError(f"enhance must be a boolean, got {enhance!r}.")
        if self._frame is None or self._base_transformation is None or self._current_detection is None:
            raise GeometryError(
                "No warped scan is cached to rotate; run scan(), recalculate_from_corners(), "
                "or reset_corners(recalculate=True) first."
            )

        if relative:
            if not is_int(rotation_degrees) or (rotation_degrees % 90) != 0:
                raise ConfigurationError(
                    f"Relative rotation_degrees must be a multiple of 90, got {rotation_degrees!r}."
                )
            eff_rot = (self._rotation_degrees + int(rotation_degrees)) % 360
        else:
            eff_rot = _validate_rotation_degrees(rotation_degrees)

        eff_enh_opts = self._resolve_enhancement_opts(
            enhancement_mode=enhancement_mode,
            enhancement_kwargs=enhancement_kwargs,
        )

        t0 = time.perf_counter()
        rot_t = _apply_rotation_to_transform(self._base_transformation, eff_rot)
        enh_res = (
            enhance_document(rot_t, config=self._config, artifacts=None, **eff_enh_opts)
            if enhance
            else None
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        # Atomic commit
        self._last_transformation = rot_t
        self._last_enhancement = enh_res
        self._last_enhancement_options = eff_enh_opts
        self._rotation_degrees = eff_rot

        out_art = artifacts if artifacts is not None else PipelineArtifacts()
        timings: dict[str, float] = {
            "transformation": rot_t.timing_ms,
            "scanner_total": total_ms,
        }
        if enh_res is not None:
            timings["enhancement"] = enh_res.timing_ms
        _commit_artifacts(
            out_art,
            preprocessed=self._frame if out_art.preprocessed is None else None,
            warped_raw=rot_t.image,
            timings=timings,
        )
        self._last_artifacts = out_art

        scan_res = ScanResult(
            metadata=self._frame.metadata,
            detection=_clone_detection_result(self._current_detection),
            warped_image=rot_t.image,
            enhancement=enh_res,
            rotation_degrees=eff_rot,
            output_size=rot_t.output_size,
            manual_override=self._manual_override,
            artifacts=out_art,
            total_timing_ms=total_ms,
        )
        self._last_scan_result = scan_res
        return scan_res

    def re_enhance(
        self,
        *,
        mode: str | None = None,
        artifacts: PipelineArtifacts | None = None,
        **enhancement_kwargs: Any,
    ) -> ScanResult:
        """Re-run classical enhancement on the cached (rotated) warped image."""
        _validate_artifacts_arg(artifacts)
        if self._frame is None or self._last_transformation is None or self._current_detection is None:
            raise GeometryError(
                "No warped scan is cached to enhance; run scan(), recalculate_from_corners(), "
                "or reset_corners(recalculate=True) first."
            )

        t0 = time.perf_counter()
        eff_opts = dict(self._last_enhancement_options)
        eff_opts.update(enhancement_kwargs)
        if mode is not None:
            eff_opts["mode"] = mode

        enh_res = enhance_document(
            self._last_transformation,
            config=self._config,
            artifacts=None,
            **eff_opts,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        # Atomic commit (never touches _base_transformation, _last_transformation, or _rotation_degrees)
        self._last_enhancement = enh_res
        self._last_enhancement_options = eff_opts

        out_art = artifacts if artifacts is not None else PipelineArtifacts()
        _commit_artifacts(
            out_art,
            preprocessed=self._frame if out_art.preprocessed is None else None,
            warped_raw=self._last_transformation.image,
            timings={"enhancement": enh_res.timing_ms, "scanner_total": total_ms},
        )
        self._last_artifacts = out_art

        scan_res = ScanResult(
            metadata=self._frame.metadata,
            detection=_clone_detection_result(self._current_detection),
            warped_image=self._last_transformation.image,
            enhancement=enh_res,
            rotation_degrees=self._rotation_degrees,
            output_size=self._last_transformation.output_size,
            manual_override=self._manual_override,
            artifacts=out_art,
            total_timing_ms=total_ms,
        )
        self._last_scan_result = scan_res
        return scan_res

    def reset_corners(
        self,
        *,
        to_inset: bool = False,
        recalculate: bool = True,
        rotation_degrees: int = 0,
        coordinate_mode: str = "origin",
        output_aspect_ratio: str | None = None,
        orientation_policy: str = "auto",
        interpolation: str | None = None,
        border_mode: str | None = None,
        enhance: bool = True,
        enhancement_mode: str | None = None,
        enhancement_kwargs: dict[str, Any] | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> ScanResult:
        """Reset corners to initial auto-detected boundary or 10% inset fallback."""
        _validate_artifacts_arg(artifacts)
        if not isinstance(recalculate, bool):
            raise ConfigurationError(f"recalculate must be a boolean, got {recalculate!r}.")
        if not isinstance(enhance, bool):
            raise ConfigurationError(f"enhance must be a boolean, got {enhance!r}.")
        eff_rot = _validate_rotation_degrees(rotation_degrees)
        if not isinstance(orientation_policy, str) or orientation_policy not in _VALID_AUTO_POLICIES:
            raise ConfigurationError(
                f"orientation_policy for reset_corners must be one of {sorted(_VALID_AUTO_POLICIES)}, "
                f"got {orientation_policy!r}."
            )
        if self._frame is None:
            raise GeometryError(
                "No cached PreprocessedFrame available to reset; call prepare(), "
                "detect_document(), or scan() first."
            )

        t0 = time.perf_counter()
        corners_work, corners_full, reset_source = compute_reset_corners(
            self._frame,
            initial_detection=self._initial_detection,
            to_inset=to_inset,
            coordinate_mode=coordinate_mode,
            config=self._config,
        )

        if reset_source == "auto_detected" and self._initial_detection is not None:
            reset_det = _clone_detection_result(self._initial_detection)
            reset_det.corners_working = np.array(corners_work, dtype=np.float64, copy=True)
            reset_det.corners_full_res = np.array(corners_full, dtype=np.float64, copy=True)
            reset_det.reasons.append("corners_reset: restored to automatic detection")
        else:
            if self._initial_detection is not None:
                reset_det = _clone_detection_result(self._initial_detection)
            else:
                reset_det = DetectionResult(success=False)
            reset_det.success = False
            reset_det.fallback_used = True
            reset_det.selected_candidate = None
            reset_det.needs_manual_review = True
            reset_det.corners_working = np.array(corners_work, dtype=np.float64, copy=True)
            reset_det.corners_full_res = np.array(corners_full, dtype=np.float64, copy=True)
            reset_det.touches_boundary = False
            reset_det.is_clipped = False
            reset_det.reasons.append("corners_reset: restored to 10% inset fallback quad")

        corner_overlay = render_corner_overlay(self._frame.working_bgr, corners_work)
        eff_enh_opts = self._resolve_enhancement_opts(
            enhancement_mode=enhancement_mode,
            enhancement_kwargs=enhancement_kwargs,
        )

        base_t: TransformationResult | None = None
        rot_t: TransformationResult | None = None
        enh_res: EnhancementResult | None = None

        if recalculate:
            base_t = warp_from_detection(
                self._frame,
                reset_det,
                config=self._config,
                output_aspect_ratio=output_aspect_ratio,
                orientation_policy=orientation_policy,
                interpolation=interpolation,
                border_mode=border_mode,
                rotation_degrees=0,
                coordinate_mode=coordinate_mode,
                allow_fallback_quad=(reset_source == "inset_fallback"),
                artifacts=None,
            )
            rot_t = _apply_rotation_to_transform(base_t, eff_rot)
            if enhance:
                enh_res = enhance_document(
                    rot_t, config=self._config, artifacts=None, **eff_enh_opts
                )

        total_ms = (time.perf_counter() - t0) * 1000.0

        # Atomic commit
        self._current_detection = _clone_detection_result(reset_det)
        self._base_transformation = base_t
        self._last_transformation = rot_t
        self._last_enhancement = enh_res
        self._last_enhancement_options = eff_enh_opts
        self._rotation_degrees = eff_rot
        self._manual_override = False
        self._last_validation_warnings = ()

        out_art = artifacts if artifacts is not None else PipelineArtifacts()
        timings: dict[str, float] = {"scanner_total": total_ms}
        if rot_t is not None:
            timings["transformation"] = rot_t.timing_ms
        if enh_res is not None:
            timings["enhancement"] = enh_res.timing_ms
        _commit_artifacts(
            out_art,
            preprocessed=self._frame if out_art.preprocessed is None else None,
            corner_overlay=corner_overlay,
            warped_raw=rot_t.image if rot_t is not None else None,
            clear_warped_raw=(rot_t is None),
            timings=timings,
        )
        self._last_artifacts = out_art

        scan_res = ScanResult(
            metadata=self._frame.metadata,
            detection=reset_det,
            warped_image=rot_t.image if rot_t is not None else None,
            enhancement=enh_res,
            rotation_degrees=eff_rot,
            output_size=rot_t.output_size if rot_t is not None else None,
            manual_override=False,
            artifacts=out_art,
            total_timing_ms=total_ms,
        )
        self._last_scan_result = scan_res
        return scan_res

    def scan(
        self,
        source: ImageSource | np.ndarray | PreprocessedFrame | None = None,
        *,
        metadata: ImageMetadata | None = None,
        corners: Any | None = None,
        coordinate_space: str = "working",
        coordinate_mode: str = "origin",
        auto_reorder: bool = False,
        orientation_policy: str | None = None,
        rotation_degrees: int = 0,
        output_aspect_ratio: str | None = None,
        interpolation: str | None = None,
        border_mode: str | None = None,
        allow_fallback_quad: bool = False,
        raise_on_failure: bool = False,
        enhance: bool = True,
        enhancement_mode: str | None = None,
        enhancement_kwargs: dict[str, Any] | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> ScanResult:
        """Execute end-to-end automatic or manual document scanning."""
        _validate_artifacts_arg(artifacts)
        eff_rot = _validate_rotation_degrees(rotation_degrees)
        if not isinstance(allow_fallback_quad, bool):
            raise ConfigurationError(
                f"allow_fallback_quad must be a boolean, got {allow_fallback_quad!r}."
            )
        if not isinstance(raise_on_failure, bool):
            raise ConfigurationError(
                f"raise_on_failure must be a boolean, got {raise_on_failure!r}."
            )
        if not isinstance(enhance, bool):
            raise ConfigurationError(f"enhance must be a boolean, got {enhance!r}.")
        if not isinstance(auto_reorder, bool):
            raise ConfigurationError(f"auto_reorder must be a boolean, got {auto_reorder!r}.")

        if corners is not None:
            # Manual scan path shares exact preservation defaults with recalculate_from_corners
            if source is not None:
                prepared = self._prepare_frame_detached(source, metadata=metadata)
                # Ensure a new source does not inherit prior image's initial detection
                temp_frame = prepared
                preserve_initial = False
            elif self._frame is not None:
                temp_frame = self._frame
                preserve_initial = True
            else:
                raise GeometryError(
                    "No image frame cached; pass source to scan() or call prepare() first."
                )

            if not preserve_initial:
                # Run validation & warp before touching self._frame so errors remain atomic
                res = self.recalculate_from_corners(
                    corners,
                    frame=temp_frame,
                    coordinate_space=coordinate_space,
                    coordinate_mode=coordinate_mode,
                    auto_reorder=auto_reorder,
                    orientation_policy=orientation_policy,
                    rotation_degrees=eff_rot,
                    output_aspect_ratio=output_aspect_ratio,
                    interpolation=interpolation,
                    border_mode=border_mode,
                    enhance=enhance,
                    enhancement_mode=enhancement_mode,
                    enhancement_kwargs=enhancement_kwargs,
                    artifacts=artifacts,
                )
                return res

            return self.recalculate_from_corners(
                corners,
                coordinate_space=coordinate_space,
                coordinate_mode=coordinate_mode,
                auto_reorder=auto_reorder,
                orientation_policy=orientation_policy,
                rotation_degrees=eff_rot,
                output_aspect_ratio=output_aspect_ratio,
                interpolation=interpolation,
                border_mode=border_mode,
                enhance=enhance,
                enhancement_mode=enhancement_mode,
                enhancement_kwargs=enhancement_kwargs,
                artifacts=artifacts,
            )

        # Automatic scan path
        if orientation_policy is not None:
            if (
                not isinstance(orientation_policy, str)
                or orientation_policy not in _VALID_AUTO_POLICIES
            ):
                raise ConfigurationError(
                    f"orientation_policy for automatic scan() must be one of "
                    f"{sorted(_VALID_AUTO_POLICIES)}, got {orientation_policy!r}."
                )
            eff_auto_policy = orientation_policy
        else:
            eff_auto_policy = "auto"

        if source is not None:
            target_frame = self._prepare_frame_detached(source, metadata=metadata)
        elif self._frame is not None:
            target_frame = self._frame
        else:
            raise GeometryError(
                "No image frame cached; pass source to scan() or call prepare() first."
            )

        t0 = time.perf_counter()
        det_res, sobel_res, canny_res, morph_res, scratch_art, corner_overlay, _ = (
            self._run_detection_detached(
                target_frame,
                include_sobel=False,
                fallback_to_manual=None,
                coordinate_mode=coordinate_mode,
            )
        )

        if not det_res.success and not allow_fallback_quad and raise_on_failure:
            raise DetectionFailedError(
                "Automatic document boundary detection failed.",
                context={
                    "fallback_used": det_res.fallback_used,
                    "reasons": list(det_res.reasons),
                },
            )

        eff_enh_opts = self._resolve_enhancement_opts(
            enhancement_mode=enhancement_mode,
            enhancement_kwargs=enhancement_kwargs,
        )

        base_t: TransformationResult | None = None
        rot_t: TransformationResult | None = None
        enh_res: EnhancementResult | None = None

        if det_res.success or (det_res.fallback_used and allow_fallback_quad):
            base_t = warp_from_detection(
                target_frame,
                det_res,
                config=self._config,
                output_aspect_ratio=output_aspect_ratio,
                orientation_policy=eff_auto_policy,
                interpolation=interpolation,
                border_mode=border_mode,
                rotation_degrees=0,
                coordinate_mode=coordinate_mode,
                allow_fallback_quad=allow_fallback_quad,
                artifacts=None,
            )
            rot_t = _apply_rotation_to_transform(base_t, eff_rot)
            if enhance:
                enh_res = enhance_document(
                    rot_t, config=self._config, artifacts=None, **eff_enh_opts
                )

        total_ms = (time.perf_counter() - t0) * 1000.0

        # Atomic commit
        self._frame = target_frame
        self._initial_detection = _clone_detection_result(det_res)
        self._current_detection = _clone_detection_result(det_res)
        self._base_transformation = base_t
        self._last_transformation = rot_t
        self._last_enhancement = enh_res
        self._last_enhancement_options = eff_enh_opts
        self._rotation_degrees = eff_rot
        self._manual_override = False
        self._last_validation_warnings = ()

        out_art = artifacts if artifacts is not None else PipelineArtifacts()
        timings = dict(scratch_art.stage_timings_ms)
        if rot_t is not None:
            timings["transformation"] = rot_t.timing_ms
        if enh_res is not None:
            timings["enhancement"] = enh_res.timing_ms
        timings["scanner_total"] = total_ms
        _commit_artifacts(
            out_art,
            preprocessed=target_frame,
            sobel=sobel_res,
            clear_sobel=True,
            canny=canny_res,
            morphology=morph_res,
            contour_overlay=scratch_art.contour_overlay,
            corner_overlay=corner_overlay,
            warped_raw=rot_t.image if rot_t is not None else None,
            clear_warped_raw=(rot_t is None),
            timings=timings,
        )
        self._last_artifacts = out_art

        scan_res = ScanResult(
            metadata=target_frame.metadata,
            detection=det_res,
            warped_image=rot_t.image if rot_t is not None else None,
            enhancement=enh_res,
            rotation_degrees=eff_rot,
            output_size=rot_t.output_size if rot_t is not None else None,
            manual_override=False,
            artifacts=out_art,
            total_timing_ms=total_ms,
        )
        self._last_scan_result = scan_res
        return scan_res


__all__ = [
    "ManualValidationResult",
    "validate_manual_corners",
    "compute_reset_corners",
    "DocumentScannerPipeline",
]
