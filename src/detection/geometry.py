"""Shared geometric validation, coordinate handling, and deduplication for Phase 4.

Provides binary edge-map and PreprocessedFrame public-contract validation,
pre-canonicalization quadrilateral order checks, convex-hull verification,
boundary-touch and positive clipping classification, cyclic corner alignment,
exact convex polygon IoU deduplication, and deterministic structural sorting.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from src.utils.exceptions import GeometryError, InvalidImageError
from src.utils.types import PreprocessedFrame, QuadCandidate

_BOUNDARY_EDGE_ORDER: tuple[str, ...] = ("top", "right", "bottom", "left")
_SOURCE_PRIORITY: dict[str, int] = {
    "contour_raw": 0,
    "contour_hull": 1,
    "contour_simplified": 2,
    "hough_lines": 3,
}


@dataclass(slots=True)
class BoundaryAnalysisResult:
    """Validated quadrilateral geometry and boundary-contact diagnostics."""

    corners_working: np.ndarray
    area: float
    area_ratio: float
    rectangularity: float
    touches_boundary: bool
    touching_edges: tuple[str, ...]
    is_clipped: bool
    boundary_notes: tuple[str, ...]
    min_edge_length: float
    interior_angles_deg: tuple[float, float, float, float]


def is_int(value: Any) -> bool:
    """Return True if value is an integer (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_real_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _validate_finite_float_scalar(value: Any, name: str, *, min_val: float | None = None, strict_gt: bool = False) -> float:
    """Validate a scalar number against finiteness and lower bounds, raising GeometryError."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise GeometryError(f"Invalid {name}={value!r}: expected finite number.")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise GeometryError(f"Invalid {name}={value!r}: numeric overflow.") from exc
    if not math.isfinite(fval):
        raise GeometryError(f"Invalid {name}={value!r}: must be finite.")
    if min_val is not None:
        if strict_gt and fval <= min_val:
            raise GeometryError(f"Invalid {name}={value!r}: must be > {min_val}.")
        if not strict_gt and fval < min_val:
            raise GeometryError(f"Invalid {name}={value!r}: must be >= {min_val}.")
    return fval


def validate_binary_edge_map(
    edge_map: np.ndarray,
    *,
    frame: PreprocessedFrame | None = None,
) -> tuple[np.ndarray, tuple[int, int], int]:
    """Validate a 2D strictly binary {0, 255} uint8 edge map and optional PreprocessedFrame.

    Returns an owned C-contiguous uint8 copy of ``edge_map``, the working-frame
    ``(height, width)``, and the integer/float padding offset in pixels.
    """
    if not isinstance(edge_map, np.ndarray):
        raise InvalidImageError(
            f"Expected edge_map to be numpy.ndarray, got {type(edge_map).__name__}."
        )
    if edge_map.size == 0:
        raise InvalidImageError("Edge map array is empty.")
    if edge_map.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 edge map array, got dtype={edge_map.dtype}."
        )
    if edge_map.ndim != 2:
        raise InvalidImageError(
            f"Expected 2D edge map array, got shape {edge_map.shape}."
        )

    arr = np.array(edge_map, dtype=np.uint8, copy=True, order="C")
    if bool(np.any((arr != 0) & (arr != 255))):
        raise InvalidImageError(
            "Expected strictly binary {0, 255} edge map, but found intermediate pixel values."
        )

    if frame is None:
        return arr, (int(arr.shape[0]), int(arr.shape[1])), 0

    if not isinstance(frame, PreprocessedFrame):
        raise InvalidImageError(
            f"Expected PreprocessedFrame instance or None, got {type(frame).__name__}."
        )

    for attr_name in ("full_res_bgr", "working_bgr", "padded_bgr"):
        buf = getattr(frame, attr_name, None)
        if not isinstance(buf, np.ndarray) or buf.ndim < 2 or buf.size == 0:
            raise GeometryError(
                f"PreprocessedFrame.{attr_name} must be a valid non-empty image array."
            )
        if int(buf.shape[0]) <= 0 or int(buf.shape[1]) <= 0:
            raise GeometryError(
                f"PreprocessedFrame.{attr_name} has invalid dimensions {buf.shape}."
            )

    _validate_finite_float_scalar(frame.scale_x, "PreprocessedFrame.scale_x", min_val=0.0, strict_gt=True)
    _validate_finite_float_scalar(frame.scale_y, "PreprocessedFrame.scale_y", min_val=0.0, strict_gt=True)
    pad_val = _validate_finite_float_scalar(
        frame.padding_px, "PreprocessedFrame.padding_px", min_val=0.0, strict_gt=False
    )

    if arr.shape != frame.padded_shape:
        raise InvalidImageError(
            f"Edge map shape {arr.shape} does not match PreprocessedFrame.padded_shape "
            f"{frame.padded_shape}."
        )

    h_work, w_work = frame.working_shape
    if h_work <= 0 or w_work <= 0:
        raise GeometryError(
            f"PreprocessedFrame.working_shape has non-positive dimensions {(h_work, w_work)}."
        )

    return arr, (h_work, w_work), int(round(pad_val)) if float(pad_val).is_integer() else int(pad_val)


def polygon_signed_area(points: np.ndarray) -> float:
    """Compute signed shoelace area of a 2D polygon in image coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def segments_intersect(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    *,
    eps: float = 1e-7,
) -> bool:
    """Return True if closed line segments AB and CD intersect (proper or collinear overlap)."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    dx, dy = float(d[0]), float(d[1])

    if (
        max(ax, bx) < min(cx, dx) - eps
        or max(cx, dx) < min(ax, bx) - eps
        or max(ay, by) < min(cy, dy) - eps
        or max(cy, dy) < min(ay, by) - eps
    ):
        return False

    def _orient(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    def _on_segment(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> bool:
        return (
            min(px, rx) - eps <= qx <= max(px, rx) + eps
            and min(py, ry) - eps <= qy <= max(py, ry) + eps
        )

    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)

    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True

    if abs(o1) <= eps and _on_segment(ax, ay, cx, cy, bx, by):
        return True
    if abs(o2) <= eps and _on_segment(ax, ay, dx, dy, bx, by):
        return True
    if abs(o3) <= eps and _on_segment(cx, cy, ax, ay, dx, dy):
        return True
    if abs(o4) <= eps and _on_segment(cx, cy, bx, by, dx, dy):
        return True
    return False


def convex_hull_indices_2d(points: np.ndarray, *, collinear_eps: float = 1e-7) -> list[int]:
    """Return strict convex-hull vertex indices in CCW order using float64 Andrew's chain."""
    pts = np.asarray(points, dtype=np.float64)
    n = int(pts.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [0]

    order = sorted(range(n), key=lambda idx: (float(pts[idx, 0]), float(pts[idx, 1]), idx))

    def _cross(i: int, j: int, k: int) -> float:
        return float(
            (pts[j, 0] - pts[i, 0]) * (pts[k, 1] - pts[i, 1])
            - (pts[j, 1] - pts[i, 1]) * (pts[k, 0] - pts[i, 0])
        )

    lower: list[int] = []
    for idx in order:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], idx) <= collinear_eps:
            lower.pop()
        lower.append(idx)

    upper: list[int] = []
    for idx in reversed(order):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], idx) <= collinear_eps:
            upper.pop()
        upper.append(idx)

    return lower[:-1] + upper[:-1]


def has_consistent_non_zero_winding(points: np.ndarray, *, cross_eps: float = 1e-6) -> tuple[bool, int]:
    """Check whether consecutive polygon edges share identical strict non-zero cross-product sign.

    Returns ``(is_consistent, sign)`` where ``sign`` is ``+1`` (CCW in standard
    coordinates), ``-1`` (CW), or ``0`` when inconsistent or collinear.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = int(pts.shape[0])
    if n < 3:
        return False, 0

    sign = 0
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        p2 = pts[(i + 2) % n]
        v1 = p1 - p0
        v2 = p2 - p1
        cross = float(v1[0] * v2[1] - v1[1] * v2[0])
        if abs(cross) <= cross_eps:
            return False, 0
        cur_sign = 1 if cross > 0.0 else -1
        if sign == 0:
            sign = cur_sign
        elif cur_sign != sign:
            return False, 0
    return True, sign


def _min_pairwise_distance(points: np.ndarray) -> float:
    """Return minimum Euclidean distance across all distinct vertex pairs."""
    n = int(points.shape[0])
    min_dist = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(points[i] - points[j]))
            if d < min_dist:
                min_dist = d
    return min_dist


def _quad_has_self_intersection(points: np.ndarray) -> bool:
    """Return True if opposite edges of a 4-vertex polygon sequence intersect."""
    return segments_intersect(points[0], points[1], points[2], points[3]) or segments_intersect(
        points[1], points[2], points[3], points[0]
    )


def order_quad_cyclic(
    points: np.ndarray,
    *,
    validate_input_order: bool = True,
) -> np.ndarray:
    """Order 4 distinct convex-hull vertices counter-clockwise around their centroid.

    Args:
        points: ``(4, 2)`` finite coordinate array.
        validate_input_order: When True (default), treats ``points`` as an ordered
            4-vertex polygon sequence and validates strict non-self-intersection and
            consistent winding **before** canonical ordering, rejecting bowties and
            concave sequences with ``GeometryError``. When False, accepts an unordered
            4-point set (cannot validate contour order) while still enforcing
            finiteness, distinctness, and a 4-vertex convex hull.
    """
    if not isinstance(validate_input_order, bool):
        raise GeometryError(
            f"validate_input_order must be a boolean, got {validate_input_order!r}."
        )
    try:
        pts = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"Invalid quad coordinate array: {exc}") from exc

    if pts.shape != (4, 2):
        raise GeometryError(f"Expected (4, 2) quad array, got shape {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise GeometryError("Quad coordinates contain non-finite values (NaN or Inf).")
    if _min_pairwise_distance(pts) <= 1e-3:
        raise GeometryError("Quad contains duplicate or collapsed vertices.")

    hull_idx = convex_hull_indices_2d(pts)
    if len(hull_idx) != 4:
        raise GeometryError(
            f"Point set does not define 4 distinct convex-hull vertices (got {len(hull_idx)})."
        )

    if validate_input_order:
        consistent, _ = has_consistent_non_zero_winding(pts)
        if not consistent or _quad_has_self_intersection(pts):
            raise GeometryError(
                "Input quad sequence is concave or self-intersecting (e.g., bowtie)."
            )

    centroid = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    order = np.argsort(angles, kind="mergesort")
    return np.ascontiguousarray(pts[order], dtype=np.float64)


def compute_interior_angles_deg(points: np.ndarray) -> tuple[float, float, float, float]:
    """Compute interior angles in degrees [0, 180] for a 4-vertex simple polygon."""
    angles: list[float] = []
    for i in range(4):
        p_prev = points[(i - 1) % 4]
        p_curr = points[i]
        p_next = points[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 <= 1e-9 or n2 <= 1e-9:
            angles.append(0.0)
            continue
        cos_theta = float(np.dot(v1, v2) / (n1 * n2))
        cos_theta = max(-1.0, min(1.0, cos_theta))
        angles.append(math.degrees(math.acos(cos_theta)))
    return (angles[0], angles[1], angles[2], angles[3])


_compute_interior_angles_deg = compute_interior_angles_deg


def _detect_touching_edges(
    working_pts: np.ndarray,
    *,
    width: int,
    height: int,
    tolerance_px: float,
) -> tuple[str, ...]:
    """Identify which working-frame edges ('top', 'right', 'bottom', 'left') are touched."""
    x_min_touch = float(np.min(working_pts[:, 0])) <= tolerance_px
    x_max_touch = float(np.max(working_pts[:, 0])) >= float(width - 1) - tolerance_px
    y_min_touch = float(np.min(working_pts[:, 1])) <= tolerance_px
    y_max_touch = float(np.max(working_pts[:, 1])) >= float(height - 1) - tolerance_px

    flags = {
        "top": y_min_touch,
        "right": x_max_touch,
        "bottom": y_max_touch,
        "left": x_min_touch,
    }
    return tuple(edge for edge in _BOUNDARY_EDGE_ORDER if flags[edge])


def validate_quad_geometry(
    points_padded: np.ndarray,
    *,
    working_shape: tuple[int, int],
    padding_px: int = 0,
    frame: PreprocessedFrame | None = None,
    preserve_input_order: bool = True,
    min_area_ratio: float = 0.03,
    max_area_ratio: float = 0.98,
    min_edge_length_px: float = 20.0,
    min_angle_deg: float = 25.0,
    max_angle_deg: float = 155.0,
    boundary_touch_tolerance_px: float = 4.0,
    has_cropped_corner_signature: bool = False,
) -> tuple[BoundaryAnalysisResult | None, str | None]:
    """Validate candidate quadrilateral geometry in working-frame space.

    Performs finiteness, vertex distinctness, convex-hull cardinality, and
    pre-canonicalization order validation before calling ``order_quad_cyclic``.
    Returns ``(BoundaryAnalysisResult, None)`` when valid or ``(None, reason_key)``.
    """
    try:
        raw_pts = np.asarray(points_padded, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None, "non_finite_coordinates"

    if raw_pts.shape != (4, 2) or not np.all(np.isfinite(raw_pts)):
        return None, "non_finite_coordinates"

    if frame is not None:
        pts_work = frame.map_padded_to_working(raw_pts)
    else:
        pts_work = raw_pts - float(padding_px)

    if pts_work.shape != (4, 2) or not np.all(np.isfinite(pts_work)):
        return None, "non_finite_coordinates"

    min_vertex_sep = max(1e-3, 0.5 * float(min_edge_length_px))
    if _min_pairwise_distance(pts_work) < min_vertex_sep:
        return None, "duplicate_or_degenerate_vertices"

    hull_idx = convex_hull_indices_2d(pts_work)
    if len(hull_idx) != 4:
        return None, "non_convex_or_degenerate_hull"

    if preserve_input_order:
        consistent, _ = has_consistent_non_zero_winding(pts_work)
        if not consistent or _quad_has_self_intersection(pts_work):
            return None, "non_convex_or_self_intersecting"

    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    if h_work <= 0 or w_work <= 0:
        raise GeometryError(f"Invalid working_shape {working_shape}.")

    tol = float(boundary_touch_tolerance_px)
    if (
        float(np.min(pts_work[:, 0])) < -tol
        or float(np.max(pts_work[:, 0])) > float(w_work - 1) + tol
        or float(np.min(pts_work[:, 1])) < -tol
        or float(np.max(pts_work[:, 1])) > float(h_work - 1) + tol
    ):
        return None, "out_of_bounds"

    touching_edges = _detect_touching_edges(
        pts_work,
        width=w_work,
        height=h_work,
        tolerance_px=tol,
    )

    clamped = pts_work.copy()
    clamped[:, 0] = np.clip(clamped[:, 0], 0.0, float(w_work - 1))
    clamped[:, 1] = np.clip(clamped[:, 1], 0.0, float(h_work - 1))

    if _min_pairwise_distance(clamped) < min_vertex_sep:
        return None, "duplicate_or_degenerate_vertices"

    if len(convex_hull_indices_2d(clamped)) != 4:
        return None, "non_convex_or_degenerate_hull"

    if preserve_input_order:
        consistent_clamped, _ = has_consistent_non_zero_winding(clamped)
        if not consistent_clamped or _quad_has_self_intersection(clamped):
            return None, "non_convex_or_self_intersecting"

    try:
        canonical = order_quad_cyclic(clamped, validate_input_order=preserve_input_order)
    except GeometryError:
        return None, "non_convex_or_self_intersecting"

    edge_lengths = [
        float(np.linalg.norm(canonical[(i + 1) % 4] - canonical[i])) for i in range(4)
    ]
    min_edge_len = min(edge_lengths)
    if min_edge_len < float(min_edge_length_px):
        return None, "edge_too_short"

    angles = _compute_interior_angles_deg(canonical)
    if any(a < float(min_angle_deg) or a > float(max_angle_deg) for a in angles):
        return None, "angle_out_of_range"

    area = abs(polygon_signed_area(canonical))
    working_area = float(w_work * h_work)
    area_ratio = area / working_area if working_area > 0.0 else 0.0
    if area_ratio < float(min_area_ratio) or area_ratio > float(max_area_ratio):
        return None, "area_ratio_out_of_range"

    rect = cv2.minAreaRect(canonical.astype(np.float32))
    rect_area = float(rect[1][0]) * float(rect[1][1])
    rectangularity = min(1.0, area / rect_area) if rect_area > 1e-6 else 0.0

    touches_boundary = len(touching_edges) > 0
    is_clipped = bool(has_cropped_corner_signature)
    notes: list[str] = []

    if is_clipped:
        notes.append(
            "positive clipping evidence: boundary chord truncates corner outside frame "
            f"(touching_edges: {', '.join(touching_edges) if touching_edges else 'none'})"
        )
    elif touches_boundary:
        touch_set = set(touching_edges)
        opposing = ({"left", "right"}.issubset(touch_set)) or (
            {"top", "bottom"}.issubset(touch_set)
        )
        if opposing or len(touching_edges) >= 3:
            notes.append(
                "ambiguous boundary contact spanning opposing/multiple edges "
                f"({', '.join(touching_edges)}); no positive clipping evidence detected"
            )
        else:
            notes.append(
                f"touches frame boundary on {', '.join(touching_edges)}; "
                "no positive clipping evidence detected"
            )

    return (
        BoundaryAnalysisResult(
            corners_working=canonical,
            area=area,
            area_ratio=area_ratio,
            rectangularity=rectangularity,
            touches_boundary=touches_boundary,
            touching_edges=touching_edges,
            is_clipped=is_clipped,
            boundary_notes=tuple(notes),
            min_edge_length=min_edge_len,
            interior_angles_deg=angles,
        ),
        None,
    )


def compute_quad_cyclic_alignment_distance(
    corners_a: np.ndarray,
    corners_b: np.ndarray,
) -> float:
    """Compute minimum max-corner Euclidean distance across all cyclic shifts/reversals."""
    pts_a = np.asarray(corners_a, dtype=np.float64)
    pts_b = np.asarray(corners_b, dtype=np.float64)
    if pts_a.shape != (4, 2) or pts_b.shape != (4, 2):
        raise GeometryError(
            f"Expected (4, 2) quad arrays, got {pts_a.shape} and {pts_b.shape}."
        )

    best = float("inf")
    for seq_b in (pts_b, pts_b[::-1]):
        for shift in range(4):
            rolled = np.roll(seq_b, shift=shift, axis=0)
            dists = np.linalg.norm(pts_a - rolled, axis=1)
            max_d = float(np.max(dists))
            if max_d < best:
                best = max_d
    return best


def compute_convex_quad_iou(corners_a: np.ndarray, corners_b: np.ndarray) -> float:
    """Compute exact analytical IoU between two convex quadrilaterals."""
    pts_a = np.asarray(corners_a, dtype=np.float64)
    pts_b = np.asarray(corners_b, dtype=np.float64)
    if pts_a.shape != (4, 2) or pts_b.shape != (4, 2):
        raise GeometryError(
            f"Expected (4, 2) quad arrays, got {pts_a.shape} and {pts_b.shape}."
        )

    area_a = abs(polygon_signed_area(pts_a))
    area_b = abs(polygon_signed_area(pts_b))
    if area_a <= 1e-9 or area_b <= 1e-9:
        return 0.0

    inter_area, _ = cv2.intersectConvexConvex(
        pts_a.astype(np.float32),
        pts_b.astype(np.float32),
    )
    inter = max(0.0, float(inter_area))
    union = area_a + area_b - inter
    if union <= 1e-9:
        return 0.0
    return min(1.0, inter / union)


def _candidate_preference_key(candidate: QuadCandidate) -> tuple[int, float, float]:
    """Return representative priority key (lower is preferred)."""
    src_rank = _SOURCE_PRIORITY.get(candidate.source, 99)
    return (src_rank, -float(candidate.rectangularity), -float(candidate.area))


def clone_candidate(candidate: QuadCandidate) -> QuadCandidate:
    """Return a shallow-isolated copy of QuadCandidate with owned mutable containers."""
    return QuadCandidate(
        corners=np.array(candidate.corners, dtype=np.float64, copy=True),
        source=candidate.source,
        area=float(candidate.area),
        area_ratio=float(candidate.area_ratio),
        rectangularity=float(candidate.rectangularity),
        edge_support=float(candidate.edge_support),
        contrast_score=float(candidate.contrast_score),
        angle_score=float(candidate.angle_score),
        area_prior_score=float(candidate.area_prior_score),
        total_score=float(candidate.total_score),
        touches_boundary=bool(candidate.touches_boundary),
        touching_edges=tuple(candidate.touching_edges),
        is_clipped=bool(candidate.is_clipped),
        feature_breakdown=dict(candidate.feature_breakdown),
        reasons=list(candidate.reasons),
    )


_clone_candidate = clone_candidate


def _is_boundary_diagnostic_note(note: str) -> bool:
    """Return True if a QuadCandidate reason string describes boundary/clipping status."""
    lower = note.lower()
    return any(
        token in lower
        for token in ("boundary", "clipped", "clipping", "touching_edges", "cropped")
    )


def _consolidate_boundary_metadata(
    retained: QuadCandidate,
    duplicate: QuadCandidate,
) -> None:
    """Consolidate boundary/clipping metadata from an equivalent duplicate into retained."""
    merged_edge_set = set(retained.touching_edges) | set(duplicate.touching_edges)
    merged_edges = tuple(edge for edge in _BOUNDARY_EDGE_ORDER if edge in merged_edge_set)
    retained.touching_edges = merged_edges
    retained.touches_boundary = bool(
        retained.touches_boundary or duplicate.touches_boundary or len(merged_edges) > 0
    )
    retained.is_clipped = bool(retained.is_clipped or duplicate.is_clipped)

    updated_reasons: list[str] = []
    for reason in retained.reasons:
        if retained.is_clipped and "no positive clipping evidence detected" in reason.lower():
            continue
        if reason not in updated_reasons:
            updated_reasons.append(reason)

    for reason in duplicate.reasons:
        if not _is_boundary_diagnostic_note(reason):
            continue
        if retained.is_clipped and "no positive clipping evidence detected" in reason.lower():
            continue
        if reason not in updated_reasons:
            updated_reasons.append(reason)

    if retained.is_clipped and not any(
        "positive clipping evidence" in r.lower() or "clipped" in r.lower()
        for r in updated_reasons
    ):
        edges_str = ", ".join(merged_edges) if merged_edges else "none"
        updated_reasons.append(
            "positive clipping evidence: consolidated from equivalent candidate "
            f"(touching_edges: {edges_str})"
        )

    retained.reasons = updated_reasons


def deduplicate_candidates(
    candidates: list[QuadCandidate],
    *,
    corner_distance_tol_px: float = 6.0,
    iou_threshold: float = 0.92,
    max_relative_area_diff: float = 0.05,
) -> list[QuadCandidate]:
    """Merge near-duplicate candidates while preserving distinct nested documents.

    Two candidates merge **only** when corner alignment distance, polygon IoU,
    and relative area difference all fall within their duplicate bounds. When
    merged, boundary metadata (``is_clipped``, ``touches_boundary``,
    ``touching_edges``, and boundary diagnostic notes) is consolidated into the
    preferred representative.
    """
    if not candidates:
        return []

    ordered_for_merge = sorted(candidates, key=_candidate_preference_key)
    kept: list[QuadCandidate] = []

    for cand in ordered_for_merge:
        matched_existing: QuadCandidate | None = None
        for existing in kept:
            area_max = max(float(cand.area), float(existing.area))
            rel_area_diff = (
                abs(float(cand.area) - float(existing.area)) / area_max
                if area_max > 1e-9
                else 0.0
            )
            if rel_area_diff > float(max_relative_area_diff):
                continue

            corner_dist = compute_quad_cyclic_alignment_distance(
                cand.corners, existing.corners
            )
            if corner_dist > float(corner_distance_tol_px):
                continue

            iou = compute_convex_quad_iou(cand.corners, existing.corners)
            if iou >= float(iou_threshold):
                matched_existing = existing
                break

        if matched_existing is not None:
            _consolidate_boundary_metadata(matched_existing, cand)
        else:
            kept.append(_clone_candidate(cand))

    return kept


def sort_candidates_deterministically(candidates: list[QuadCandidate]) -> list[QuadCandidate]:
    """Sort candidates deterministically by structural/spatial key (not quality scoring)."""

    def _sort_key(cand: QuadCandidate) -> tuple[int, float, float, float]:
        pts = np.asarray(cand.corners, dtype=np.float64)
        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))
        src_rank = _SOURCE_PRIORITY.get(cand.source, 99)
        return (src_rank, round(cy, 3), round(cx, 3), -round(float(cand.area), 3))

    return sorted(candidates, key=_sort_key)


__all__ = [
    "BoundaryAnalysisResult",
    "is_int",
    "is_real_number",
    "validate_binary_edge_map",
    "polygon_signed_area",
    "segments_intersect",
    "convex_hull_indices_2d",
    "has_consistent_non_zero_winding",
    "compute_interior_angles_deg",
    "order_quad_cyclic",
    "validate_quad_geometry",
    "compute_quad_cyclic_alignment_distance",
    "compute_convex_quad_iou",
    "clone_candidate",
    "deduplicate_candidates",
    "sort_candidates_deterministically",
]
