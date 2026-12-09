"""Corner ordering, orientation assignment, and coordinate mapping (Phase 6).

Provides permutation-invariant geometric cyclic ordering (wrapping Phase 4's
``order_quad_cyclic``), explicit document orientation selection decoupled from
purely geometric ordering, and working-to-full-resolution coordinate mapping
supporting both ``'origin'`` and ``'pixel_center'`` conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.detection.geometry import (
    compute_interior_angles_deg,
    convex_hull_indices_2d,
    has_consistent_non_zero_winding,
    is_real_number,
    order_quad_cyclic,
    polygon_signed_area,
)
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
)
from src.utils.types import DetectionResult, PreprocessedFrame

CORNER_LABELS: tuple[str, str, str, str] = ("TL", "TR", "BR", "BL")
_VALID_ORIENTATION_POLICIES: frozenset[str] = frozenset({"auto", "portrait", "landscape"})
_VALID_COORDINATE_MODES: frozenset[str] = frozenset({"origin", "pixel_center"})


@dataclass(slots=True)
class OrientationAssignment:
    """Result of assigning document top-edge orientation to a cyclic quadrilateral."""

    corners: np.ndarray
    top_edge_index: int
    orientation_policy: str
    output_orientation: str
    edge_lengths: tuple[float, float, float, float]
    long_side: float
    short_side: float
    geometric_aspect_ratio: float
    is_nearly_square: bool
    notes: tuple[str, ...] = ()


def _coerce_quad_array(corners: Any, *, name: str = "corners") -> np.ndarray:
    """Validate and copy a (4, 2) finite float64 coordinate array without mutating input."""
    try:
        pts = np.array(corners, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"Invalid {name} coordinate array: {exc}") from exc

    if pts.shape != (4, 2):
        raise GeometryError(f"Expected (4, 2) {name} array, got shape {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise GeometryError(f"{name} contains non-finite values (NaN or Inf).")
    return np.ascontiguousarray(pts, dtype=np.float64)


def _min_pairwise_corner_distance(pts: np.ndarray) -> float:
    """Compute minimum Euclidean distance across all distinct vertex pairs."""
    min_dist = float("inf")
    for i in range(4):
        for j in range(i + 1, 4):
            dist = float(np.linalg.norm(pts[i] - pts[j]))
            if dist < min_dist:
                min_dist = dist
    return min_dist


def order_corners_cyclic(
    corners: Any,
    *,
    validate_input_order: bool = False,
    min_corner_distance_px: float = 1.0,
    min_edge_length_px: float = 4.0,
    min_angle_deg: float = 5.0,
    max_angle_deg: float = 175.0,
    min_area_px2: float = 16.0,
) -> np.ndarray:
    """Order 4 convex quadrilateral corners cyclically with a canonical (y, x) start.

    All coordinate validation thresholds operate strictly in the **caller-supplied
    coordinate space** (pixels or working-frame units matching ``corners``). This
    function establishes a twist-free, simple, positively wound cyclic sequence and
    a permutation-independent canonical starting vertex; it does **not** infer
    semantic document uprightness.

    Args:
        corners: ``(4, 2)`` finite coordinate array in caller-supplied pixel units.
        validate_input_order: When True, validates the caller's supplied point sequence
            for consistent winding and non-self-intersection before cyclic ordering
            (rejecting crossed/bowtie sequences with ``GeometryError``). When False,
            treats ``corners`` as an unordered 4-point set and guarantees bit-identical
            output across all 24 permutations of identical ``float64`` coordinates.
        min_corner_distance_px: Minimum pairwise corner separation in caller units (> 0).
        min_edge_length_px: Minimum quadrilateral side length in caller units (> 0).
        min_angle_deg: Minimum interior angle in degrees in ``(0, 90)``.
        max_angle_deg: Maximum interior angle in degrees in ``(90, 180)``.
        min_area_px2: Minimum polygon area in squared caller units (> 0).

    Returns:
        Contiguous ``(4, 2)`` ``np.float64`` array in visual-clockwise cyclic order
        (positive shoelace area in y-down image coordinates), anchored at the
        topmost-then-leftmost vertex by exact ``(y, x)`` comparison.
    """
    if not isinstance(validate_input_order, bool):
        raise GeometryError(
            f"validate_input_order must be a boolean, got {validate_input_order!r}."
        )
    if not is_real_number(min_corner_distance_px) or float(min_corner_distance_px) <= 0.0:
        raise ConfigurationError(
            f"min_corner_distance_px must be > 0, got {min_corner_distance_px!r}."
        )
    if not is_real_number(min_edge_length_px) or float(min_edge_length_px) <= 0.0:
        raise ConfigurationError(
            f"min_edge_length_px must be > 0, got {min_edge_length_px!r}."
        )
    if not is_real_number(min_area_px2) or float(min_area_px2) <= 0.0:
        raise ConfigurationError(f"min_area_px2 must be > 0, got {min_area_px2!r}.")
    if (
        not is_real_number(min_angle_deg)
        or not is_real_number(max_angle_deg)
        or not (0.0 < float(min_angle_deg) < float(max_angle_deg) < 180.0)
    ):
        raise ConfigurationError(
            "Angle bounds must satisfy 0 < min_angle_deg < max_angle_deg < 180."
        )

    pts = _coerce_quad_array(corners, name="corners")
    min_dist = _min_pairwise_corner_distance(pts)
    if min_dist <= 1e-3 or min_dist < float(min_corner_distance_px):
        raise GeometryError(
            f"Quadrilateral contains collapsed or near-identical corners "
            f"(min_distance={min_dist:.4f} < {float(min_corner_distance_px):.4f})."
        )

    if validate_input_order:
        # Preserve caller sequence strictly so crossed/concave input order fails cleanly.
        cyclic = order_quad_cyclic(pts, validate_input_order=True)
    else:
        # Pre-sort by exact (y, x) before calling order_quad_cyclic so centroid
        # summation order is invariant across all 24 input permutations.
        sort_idx = sorted(range(4), key=lambda i: (float(pts[i, 1]), float(pts[i, 0])))
        pts_presorted = np.ascontiguousarray(pts[sort_idx], dtype=np.float64)
        cyclic = order_quad_cyclic(pts_presorted, validate_input_order=False)

    if polygon_signed_area(cyclic) < 0.0:
        cyclic = np.ascontiguousarray(cyclic[::-1], dtype=np.float64)

    consistent, sign = has_consistent_non_zero_winding(cyclic)
    if not consistent or sign != 1 or polygon_signed_area(cyclic) <= 0.0:
        raise GeometryError("Ordered quadrilateral failed positive consistent winding check.")

    edge_lengths = [
        float(np.linalg.norm(cyclic[(i + 1) % 4] - cyclic[i])) for i in range(4)
    ]
    if min(edge_lengths) < float(min_edge_length_px):
        raise GeometryError(
            f"Quadrilateral edge too short ({min(edge_lengths):.4f} < {float(min_edge_length_px):.4f})."
        )

    area = abs(polygon_signed_area(cyclic))
    if area < float(min_area_px2):
        raise GeometryError(
            f"Quadrilateral area too small ({area:.4f} < {float(min_area_px2):.4f})."
        )

    angles = compute_interior_angles_deg(cyclic)
    if any(ang < float(min_angle_deg) or ang > float(max_angle_deg) for ang in angles):
        raise GeometryError(
            f"Quadrilateral interior angle(s) {angles} outside [{min_angle_deg}, {max_angle_deg}] deg."
        )

    # Exact (y, x) comparison without rounding avoids false ties and branch-cut shifts.
    anchor_idx = min(range(4), key=lambda i: (float(cyclic[i, 1]), float(cyclic[i, 0])))
    canonical = np.ascontiguousarray(np.roll(cyclic, -anchor_idx, axis=0), dtype=np.float64)
    return canonical


def assign_document_orientation(
    cyclic_corners: Any,
    *,
    orientation_policy: str = "auto",
    square_aspect_ratio_threshold: float = 1.05,
) -> OrientationAssignment:
    """Assign top-edge orientation ``[TL, TR, BR, BL]`` from a cyclic convex quad.

    Separates document orientation policy from geometrical cyclic ordering. Because
    four 2D corners alone cannot infer readable text uprightness (e.g., ``0°`` vs.
    ``180°`` or ``90°`` sideways sheets), ``'auto'`` aligns the most screen-horizontal
    opposing edge pair as top/bottom, while ``'portrait'`` and ``'landscape'`` lock
    orientation across arbitrary rotation angles using intrinsic opposing-edge means.

    Args:
        cyclic_corners: Valid ``(4, 2)`` convex quadrilateral in caller pixel units.
        orientation_policy: One of ``'auto'``, ``'portrait'``, or ``'landscape'``.
        square_aspect_ratio_threshold: Aspect ratio threshold ``>= 1.0`` below which
            a quad is flagged ``is_nearly_square=True`` (default ``1.05``).

    Returns:
        ``OrientationAssignment`` containing ordered ``[TL, TR, BR, BL]`` corners
        and geometric orientation metadata in the caller's coordinate units.
    """
    if not isinstance(orientation_policy, str) or orientation_policy not in _VALID_ORIENTATION_POLICIES:
        raise ConfigurationError(
            f"orientation_policy must be one of {sorted(_VALID_ORIENTATION_POLICIES)}, "
            f"got {orientation_policy!r}."
        )
    if (
        not is_real_number(square_aspect_ratio_threshold)
        or float(square_aspect_ratio_threshold) < 1.0
    ):
        raise ConfigurationError(
            f"square_aspect_ratio_threshold must be >= 1.0, got {square_aspect_ratio_threshold!r}."
        )

    pts = _coerce_quad_array(cyclic_corners, name="cyclic_corners")
    if _min_pairwise_corner_distance(pts) <= 1e-3:
        raise GeometryError("cyclic_corners contains duplicate or collapsed vertices.")
    if len(convex_hull_indices_2d(pts)) != 4:
        raise GeometryError("cyclic_corners must define 4 distinct convex-hull vertices.")

    consistent, sign = has_consistent_non_zero_winding(pts)
    if not consistent:
        raise GeometryError("cyclic_corners must form a simple convex cyclic sequence.")
    if sign < 0 or polygon_signed_area(pts) < 0.0:
        pts = np.ascontiguousarray(pts[::-1], dtype=np.float64)

    vecs = [pts[(k + 1) % 4] - pts[k] for k in range(4)]
    lens = [float(np.linalg.norm(v)) for v in vecs]
    if min(lens) <= 1e-6:
        raise GeometryError("cyclic_corners contains a zero-length edge.")

    s0 = 0.5 * (lens[0] + lens[2])
    s1 = 0.5 * (lens[1] + lens[3])
    long_side = max(s0, s1)
    short_side = min(s0, s1)
    geom_aspect = long_side / short_side if short_side > 1e-9 else float("inf")
    is_nearly_square = geom_aspect <= float(square_aspect_ratio_threshold)

    horiz_devs = [
        math.degrees(math.atan2(abs(float(v[1])), abs(float(v[0])))) for v in vecs
    ]
    alpha0 = 0.5 * (horiz_devs[0] + horiz_devs[2])
    alpha1 = 0.5 * (horiz_devs[1] + horiz_devs[3])

    notes: list[str] = []

    def _choose_auto_pair() -> int:
        if abs(alpha0 - alpha1) <= 1e-6:
            notes.append(
                "exact 45-degree horizontal alignment tie resolved deterministically "
                "toward shorter edge pair"
            )
            return 0 if s0 <= s1 else 1
        return 0 if alpha0 < alpha1 else 1

    if orientation_policy == "portrait":
        if not is_nearly_square:
            chosen_pair = 0 if s0 <= s1 else 1
        else:
            chosen_pair = _choose_auto_pair()
            notes.append("nearly square quad: edge pair chosen by screen alignment under portrait policy")
        output_orientation = "portrait"
    elif orientation_policy == "landscape":
        if not is_nearly_square:
            chosen_pair = 0 if s0 >= s1 else 1
        else:
            chosen_pair = _choose_auto_pair()
            notes.append("nearly square quad: edge pair chosen by screen alignment under landscape policy")
        output_orientation = "landscape"
    else:
        chosen_pair = _choose_auto_pair()
        chosen_span = s0 if chosen_pair == 0 else s1
        other_span = s1 if chosen_pair == 0 else s0
        if is_nearly_square:
            output_orientation = "landscape" if chosen_span > other_span else "portrait"
            notes.append(
                "nearly square quad under 'auto' policy: aspect close to 1:1 "
                f"(ratio={geom_aspect:.4f})"
            )
        else:
            output_orientation = "landscape" if chosen_span > other_span else "portrait"

    pair_indices = (0, 2) if chosen_pair == 0 else (1, 3)
    top_edge_index = min(
        pair_indices,
        key=lambda idx: (
            0.5 * float(pts[idx, 1] + pts[(idx + 1) % 4, 1]),
            0.5 * float(pts[idx, 0] + pts[(idx + 1) % 4, 0]),
        ),
    )

    ordered = np.ascontiguousarray(np.roll(pts, -top_edge_index, axis=0), dtype=np.float64)
    assigned_lengths = (
        float(np.linalg.norm(ordered[1] - ordered[0])),
        float(np.linalg.norm(ordered[2] - ordered[1])),
        float(np.linalg.norm(ordered[3] - ordered[2])),
        float(np.linalg.norm(ordered[0] - ordered[3])),
    )

    return OrientationAssignment(
        corners=ordered,
        top_edge_index=int(top_edge_index),
        orientation_policy=orientation_policy,
        output_orientation=output_orientation,
        edge_lengths=assigned_lengths,
        long_side=float(long_side),
        short_side=float(short_side),
        geometric_aspect_ratio=float(geom_aspect),
        is_nearly_square=bool(is_nearly_square),
        notes=tuple(notes),
    )


def order_corners(
    corners: Any,
    *,
    orientation_policy: str = "auto",
    validate_input_order: bool = False,
    square_aspect_ratio_threshold: float = 1.05,
    min_corner_distance_px: float = 1.0,
    min_edge_length_px: float = 4.0,
    min_angle_deg: float = 5.0,
    max_angle_deg: float = 175.0,
    min_area_px2: float = 16.0,
) -> np.ndarray:
    """Validate, cyclically order, and assign ``[TL, TR, BR, BL]`` document corners.

    Validates and orders coordinates strictly in the **caller-supplied coordinate
    space** (all pixel thresholds use those units).
    """
    cyclic = order_corners_cyclic(
        corners,
        validate_input_order=validate_input_order,
        min_corner_distance_px=min_corner_distance_px,
        min_edge_length_px=min_edge_length_px,
        min_angle_deg=min_angle_deg,
        max_angle_deg=max_angle_deg,
        min_area_px2=min_area_px2,
    )
    assignment = assign_document_orientation(
        cyclic,
        orientation_policy=orientation_policy,
        square_aspect_ratio_threshold=square_aspect_ratio_threshold,
    )
    return assignment.corners


def map_working_corners_to_full_res(
    corners_working: Any,
    frame: PreprocessedFrame,
    *,
    coordinate_mode: str = "origin",
    clip: bool = True,
) -> np.ndarray:
    """Map working-frame ``(N, 2)`` coordinates into full-resolution ``float64`` pixels.

    Args:
        corners_working: ``(N, 2)`` finite coordinates in working-frame pixel units.
        frame: ``PreprocessedFrame`` supplying ``scale_x``, ``scale_y``, and ``full_res_bgr``.
        coordinate_mode:
            - ``'origin'`` (default): ``x_full = x_work / scale_x`` via
              ``PreprocessedFrame.map_working_to_full_res``.
            - ``'pixel_center'``: ``x_full = (x_work + 0.5) / scale_x - 0.5`` compensating
              ``cv2.resize(..., INTER_AREA)`` pixel-center sampling.
        clip: When True, clamps mapped coordinates to ``[0, W_full - 1] x [0, H_full - 1]``.

    Returns:
        Contiguous ``(N, 2)`` ``np.float64`` array in full-resolution pixel coordinates.
    """
    if not isinstance(frame, PreprocessedFrame):
        raise GeometryError(
            f"Expected PreprocessedFrame instance, got {type(frame).__name__}."
        )
    if not isinstance(coordinate_mode, str) or coordinate_mode not in _VALID_COORDINATE_MODES:
        raise ConfigurationError(
            f"coordinate_mode must be one of {sorted(_VALID_COORDINATE_MODES)}, "
            f"got {coordinate_mode!r}."
        )
    if not isinstance(clip, bool):
        raise ConfigurationError(f"clip must be a boolean, got {clip!r}.")

    if coordinate_mode == "origin":
        return np.ascontiguousarray(
            frame.map_working_to_full_res(corners_working, clip=clip),
            dtype=np.float64,
        )

    origin_mapped = frame.map_working_to_full_res(corners_working, clip=False)
    if origin_mapped.shape[0] == 0:
        if clip:
            # Trigger standard full_res_bgr shape validation even for empty arrays.
            frame.map_working_to_full_res(origin_mapped, clip=True)
        return np.empty((0, 2), dtype=np.float64)

    sx = float(frame.scale_x)
    sy = float(frame.scale_y)
    offset = np.array(
        [0.5 * (1.0 / sx - 1.0), 0.5 * (1.0 / sy - 1.0)],
        dtype=np.float64,
    )
    mapped = origin_mapped + offset
    if clip:
        if not isinstance(frame.full_res_bgr, np.ndarray) or frame.full_res_bgr.ndim < 2:
            raise GeometryError("Invalid full_res_bgr array for coordinate clipping.")
        h_full, w_full = frame.full_res_shape
        if h_full <= 0 or w_full <= 0:
            raise GeometryError(
                f"Invalid full_res_bgr dimensions ({h_full}, {w_full}) for coordinate clipping."
            )
        mapped[:, 0] = np.clip(mapped[:, 0], 0.0, float(w_full - 1))
        mapped[:, 1] = np.clip(mapped[:, 1], 0.0, float(h_full - 1))
    return np.ascontiguousarray(mapped, dtype=np.float64)


def resolve_full_res_corners(
    detection_or_corners: DetectionResult | Any,
    *,
    frame: PreprocessedFrame | None = None,
    coordinate_mode: str = "origin",
    allow_fallback_quad: bool = False,
) -> tuple[np.ndarray, bool, bool]:
    """Resolve full-resolution ``(4, 2)`` ``float64`` corners and detection-state flags.

    Enforces strict Phase 5 ``DetectionResult`` state consistency: rejects
    contradictory states (``success=True`` with ``fallback_used=True``, or
    ``fallback_used=True`` with ``selected_candidate is not None``) and rejects
    failed detections unless ``fallback_used=True`` and ``allow_fallback_quad=True``.

    Returns:
        Tuple ``(corners_full_res, detection_succeeded, used_fallback_quad)``.
    """
    if not isinstance(coordinate_mode, str) or coordinate_mode not in _VALID_COORDINATE_MODES:
        raise ConfigurationError(
            f"coordinate_mode must be one of {sorted(_VALID_COORDINATE_MODES)}, "
            f"got {coordinate_mode!r}."
        )
    if not isinstance(allow_fallback_quad, bool):
        raise ConfigurationError(
            f"allow_fallback_quad must be a boolean, got {allow_fallback_quad!r}."
        )

    if isinstance(detection_or_corners, DetectionResult):
        det = detection_or_corners
        if det.success and det.fallback_used:
            raise DetectionFailedError(
                "Inconsistent DetectionResult: success=True cannot be combined with fallback_used=True."
            )
        if det.fallback_used and det.selected_candidate is not None:
            raise DetectionFailedError(
                "Inconsistent DetectionResult: fallback_used=True requires selected_candidate=None."
            )
        if not det.success and not det.fallback_used:
            raise DetectionFailedError(
                "Document detection failed without a fallback quadrilateral (success=False, fallback_used=False)."
            )
        if det.fallback_used and not allow_fallback_quad:
            raise DetectionFailedError(
                "Document detection failed and allow_fallback_quad=False forbids fallback warping."
            )

        if det.corners_working is not None:
            if frame is None:
                raise GeometryError(
                    "PreprocessedFrame is required to map DetectionResult.corners_working "
                    "to full-resolution coordinates."
                )
            pts_work = _coerce_quad_array(det.corners_working, name="DetectionResult.corners_working")
            mapped = map_working_corners_to_full_res(
                pts_work, frame, coordinate_mode=coordinate_mode, clip=True
            )
            return mapped, bool(det.success), bool(det.fallback_used)

        if det.corners_full_res is not None:
            if coordinate_mode != "origin":
                raise GeometryError(
                    "coordinate_mode='pixel_center' requires DetectionResult.corners_working "
                    "and a PreprocessedFrame, but corners_working is None."
                )
            pts_full = _coerce_quad_array(det.corners_full_res, name="DetectionResult.corners_full_res")
            return pts_full, bool(det.success), bool(det.fallback_used)

        raise DetectionFailedError("DetectionResult contains neither corners_working nor corners_full_res.")

    pts_direct = _coerce_quad_array(detection_or_corners, name="corners")
    return pts_direct, True, False


__all__ = [
    "CORNER_LABELS",
    "OrientationAssignment",
    "order_corners_cyclic",
    "assign_document_orientation",
    "order_corners",
    "map_working_corners_to_full_res",
    "resolve_full_res_corners",
]
