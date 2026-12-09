"""Contour extraction, polygon simplification, and Phase 4 candidate detection.

Extracts boundary contours from Phase 3 binary edge maps across the entire frame,
generates quadrilateral candidates via multi-epsilon approxPolyDP (raw contours
and convex hulls) plus geometry-aware 5-8 vertex polygon simplification, applies
unified geometric validation, and invokes Hough-line fallback when needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from src.detection.geometry import (
    convex_hull_indices_2d,
    deduplicate_candidates,
    has_consistent_non_zero_winding,
    is_real_number,
    polygon_signed_area,
    segments_intersect,
    sort_candidates_deterministically,
    validate_binary_edge_map,
    validate_quad_geometry,
)
from src.detection.line_quad import detect_hough_quad_candidates
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, DetectionFailedError, InvalidImageError
from src.utils.logger import get_logger
from src.utils.types import PipelineArtifacts, PreprocessedFrame, QuadCandidate

logger = get_logger(__name__)

_RETRIEVAL_MODE_MAP: dict[str, int] = {
    "RETR_LIST": cv2.RETR_LIST,
    "RETR_EXTERNAL": cv2.RETR_EXTERNAL,
    "RETR_TREE": cv2.RETR_TREE,
    "RETR_CCOMP": cv2.RETR_CCOMP,
}

_APPROX_METHOD_MAP: dict[str, int] = {
    "CHAIN_APPROX_SIMPLE": cv2.CHAIN_APPROX_SIMPLE,
    "CHAIN_APPROX_NONE": cv2.CHAIN_APPROX_NONE,
    "CHAIN_APPROX_TC89_L1": cv2.CHAIN_APPROX_TC89_L1,
    "CHAIN_APPROX_TC89_KCOS": cv2.CHAIN_APPROX_TC89_KCOS,
}

_VALID_HOUGH_TRIGGERS = {"when_empty", "always", "never"}

STANDARD_REJECTION_KEYS: tuple[str, ...] = (
    "below_min_contour_area",
    "non_quad_approx",
    "ambiguous_polygon",
    "duplicate_or_degenerate_vertices",
    "non_convex_or_degenerate_hull",
    "non_convex_or_self_intersecting",
    "out_of_bounds",
    "edge_too_short",
    "angle_out_of_range",
    "area_ratio_out_of_range",
)


@dataclass(slots=True)
class CandidateDetectionResult:
    """Structured output of Phase 4 document boundary candidate detection."""

    success: bool
    candidates: list[QuadCandidate]
    contour_count: int
    hough_used: bool = False
    hough_line_count: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    timing_ms: dict[str, float] = field(default_factory=dict)


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller config dict or load the validated default config."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _init_rejection_counts() -> dict[str, int]:
    """Create zero-initialized standardized rejection counters."""
    return {key: 0 for key in STANDARD_REJECTION_KEYS}


def _bump_rejection(counts: dict[str, int] | None, key: str, delta: int = 1) -> None:
    """Increment a rejection counter safely."""
    if counts is not None:
        counts[key] = counts.get(key, 0) + delta


def _is_cyclic_rotation(seq: list[int], target: list[int]) -> bool:
    """Return True if ``target`` equals ``seq`` up to cyclic rotation."""
    n = len(seq)
    if len(target) != n:
        return False
    if n == 0:
        return True
    first = seq[0]
    for offset, val in enumerate(target):
        if val == first:
            if all(seq[i] == target[(offset + i) % n] for i in range(n)):
                return True
    return False


def _non_adjacent_edges_intersect(pts: np.ndarray) -> bool:
    """Return True if any pair of non-adjacent edges of polygon ``pts`` intersects."""
    n = int(pts.shape[0])
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c = pts[j]
            d = pts[(j + 1) % n]
            if segments_intersect(a, b, c, d):
                return True
    return False


def _intersect_directed_lines(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray | None:
    """Intersect infinite lines (a1->a2) and (b1->b2); return None if parallel."""
    da = a2 - a1
    db = b2 - b1
    denom = float(da[0] * db[1] - da[1] * db[0])
    if abs(denom) <= 1e-9:
        return None
    diff = b1 - a1
    t = float(diff[0] * db[1] - diff[1] * db[0]) / denom
    pt = a1 + t * da
    if not np.all(np.isfinite(pt)):
        return None
    return np.asarray(pt, dtype=np.float64)


def _point_to_line_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Return perpendicular distance from point p to infinite line passing through a and b."""
    ab = b - a
    denom = float(np.linalg.norm(ab))
    if denom <= 1e-9:
        return float(np.linalg.norm(p - a))
    return abs(float((p[0] - a[0]) * ab[1] - (p[1] - a[1]) * ab[0])) / denom


def _validate_simple_convex_perimeter(points: np.ndarray) -> np.ndarray | None:
    """Validate 5-8 vertex sequence is a simple convex perimeter in hull order (CCW/CW)."""
    try:
        pts = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None

    if pts.ndim != 2 or pts.shape[1] != 2:
        return None
    n = int(pts.shape[0])
    if not (5 <= n <= 8) or not np.all(np.isfinite(pts)):
        return None

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(pts[i] - pts[j])) < 1e-3:
                return None

    if abs(polygon_signed_area(pts)) <= 1.0:
        return None

    hull_idx = convex_hull_indices_2d(pts)
    if len(hull_idx) != n:
        return None

    fwd = list(range(n))
    rev = list(reversed(fwd))
    if _is_cyclic_rotation(fwd, hull_idx):
        normalized = pts.copy()
    elif _is_cyclic_rotation(rev, hull_idx):
        normalized = pts[::-1].copy()
    else:
        return None

    if _non_adjacent_edges_intersect(normalized):
        return None

    consistent, sign = has_consistent_non_zero_winding(normalized)
    if not consistent or sign != 1:
        return None

    return normalized


def simplify_polygon_to_quad(
    points: np.ndarray,
    *,
    collinear_angle_deg: float = 15.0,
    collinear_dist_ratio: float = 0.015,
    min_dominant_perimeter_ratio: float = 0.80,
    dominant_gap_ratio: float = 2.0,
    min_intersection_angle_deg: float = 25.0,
    max_intersection_angle_deg: float = 155.0,
    max_extrapolation_ratio: float = 0.25,
    max_area_expansion_ratio: float = 1.35,
    max_skipped_arc_ratio: float = 0.35,
) -> np.ndarray | None:
    """Deterministically simplify a valid 5-8 vertex simple convex polygon into a quad.

    Rejects self-intersecting, non-hull, star-shaped, ambiguous, or distorted
    polygons (returning None) rather than forcing a quadrilateral.
    """
    pts = _validate_simple_convex_perimeter(points)
    if pts is None:
        return None

    orig_area = abs(polygon_signed_area(pts))

    # Stage A: Merge nearly-collinear vertices
    while len(pts) > 4:
        m = len(pts)
        best_idx = -1
        best_turn = float("inf")
        best_dist = float("inf")
        best_chord = 0.0

        for i in range(m):
            p_prev = pts[(i - 1) % m]
            p_curr = pts[i]
            p_next = pts[(i + 1) % m]
            v_in = p_curr - p_prev
            v_out = p_next - p_curr
            n_in = float(np.linalg.norm(v_in))
            n_out = float(np.linalg.norm(v_out))
            if n_in <= 1e-9 or n_out <= 1e-9:
                return None
            cos_a = max(-1.0, min(1.0, float(np.dot(v_in, v_out) / (n_in * n_out))))
            turn_deg = math.degrees(math.acos(cos_a))
            dist = _point_to_line_distance(p_curr, p_prev, p_next)
            chord = float(np.linalg.norm(p_next - p_prev))
            if turn_deg < best_turn:
                best_turn = turn_deg
                best_idx = i
                best_dist = dist
                best_chord = chord

        dist_limit = max(4.0, float(collinear_dist_ratio) * best_chord)
        if best_idx >= 0 and best_turn <= float(collinear_angle_deg) and best_dist <= dist_limit:
            pts = np.delete(pts, best_idx, axis=0)
        else:
            break

    if len(pts) == 4:
        if len(convex_hull_indices_2d(pts)) != 4:
            return None
        consistent, sign = has_consistent_non_zero_winding(pts)
        if not consistent or sign != 1 or _non_adjacent_edges_intersect(pts):
            return None
        return np.ascontiguousarray(pts, dtype=np.float64)

    # Stage B: Verify 4 dominant sides spanning complete perimeter
    m = len(pts)
    edges = [pts[(i + 1) % m] - pts[i] for i in range(m)]
    lengths = [float(np.linalg.norm(e)) for e in edges]
    total_perim = sum(lengths)
    if total_perim <= 1e-6 or any(ln <= 1e-9 for ln in lengths):
        return None

    ranked_indices = sorted(range(m), key=lambda idx: (-lengths[idx], idx))
    lengths_sorted = [lengths[idx] for idx in ranked_indices]
    dom_sum = sum(lengths_sorted[:4])
    if dom_sum / total_perim < float(min_dominant_perimeter_ratio):
        return None
    if lengths_sorted[4] > 1e-9 and lengths_sorted[3] < float(dominant_gap_ratio) * lengths_sorted[4]:
        return None

    selected = sorted(ranked_indices[:4])
    dirs = [edges[idx] / lengths[idx] for idx in selected]

    turn_sum_deg = 0.0
    for k in range(4):
        d_a = dirs[k]
        d_b = dirs[(k + 1) % 4]
        cross = float(d_a[0] * d_b[1] - d_a[1] * d_b[0])
        if cross <= 1e-6:
            return None
        turn_deg = math.degrees(math.atan2(cross, float(np.dot(d_a, d_b))))
        interior_deg = 180.0 - turn_deg
        if (
            interior_deg < float(min_intersection_angle_deg)
            or interior_deg > float(max_intersection_angle_deg)
        ):
            return None
        turn_sum_deg += turn_deg

    if abs(turn_sum_deg - 360.0) > 1e-3:
        return None

    for k in range(4):
        idx_a = selected[k]
        idx_b = selected[(k + 1) % 4]
        skipped_len = 0.0
        cur = (idx_a + 1) % m
        while cur != idx_b:
            skipped_len += lengths[cur]
            cur = (cur + 1) % m
        if skipped_len > float(max_skipped_arc_ratio) * min(lengths[idx_a], lengths[idx_b]):
            return None

    # Stage C: Supporting-line intersections and post-intersection validation
    corners: list[np.ndarray] = []
    for k in range(4):
        idx_a = selected[k]
        idx_b = selected[(k + 1) % 4]
        a1, a2 = pts[idx_a], pts[(idx_a + 1) % m]
        b1, b2 = pts[idx_b], pts[(idx_b + 1) % m]
        if (idx_a + 1) % m == idx_b:
            corners.append(a2.copy())
        else:
            q = _intersect_directed_lines(a1, a2, b1, b2)
            if q is None:
                return None
            chord_mid = 0.5 * (a2 + b1)
            extrap_dist = float(np.linalg.norm(q - chord_mid))
            if extrap_dist > float(max_extrapolation_ratio) * min(lengths[idx_a], lengths[idx_b]):
                return None
            corners.append(q)

    quad = np.asarray(corners, dtype=np.float64)
    for i in range(4):
        for j in range(i + 1, 4):
            if float(np.linalg.norm(quad[i] - quad[j])) < 1e-3:
                return None

    if len(convex_hull_indices_2d(quad)) != 4:
        return None
    consistent_q, sign_q = has_consistent_non_zero_winding(quad)
    if not consistent_q or sign_q != 1 or _non_adjacent_edges_intersect(quad):
        return None

    for k in range(4):
        p_prev = quad[(k - 1) % 4]
        p_curr = quad[k]
        p_next = quad[(k + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 <= 1e-9 or n2 <= 1e-9:
            return None
        cos_th = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
        ang = math.degrees(math.acos(cos_th))
        if ang < float(min_intersection_angle_deg) or ang > float(max_intersection_angle_deg):
            return None

    new_area = abs(polygon_signed_area(quad))
    if orig_area <= 1e-6:
        return None
    expansion = new_area / orig_area
    if expansion < 1.0 - 1e-6 or expansion > float(max_area_expansion_ratio):
        return None

    return np.ascontiguousarray(quad, dtype=np.float64)


def _polygon_has_cropped_corner_signature(
    poly_padded: np.ndarray,
    *,
    working_shape: tuple[int, int],
    padding_px: int,
    frame: PreprocessedFrame | None,
    tolerance_px: float,
) -> bool:
    """Detect positive clipping evidence where a boundary chord slices a document corner."""
    n = int(poly_padded.shape[0])
    if n < 5:
        return False

    pts_work = (
        frame.map_padded_to_working(poly_padded)
        if frame is not None
        else np.asarray(poly_padded, dtype=np.float64) - float(padding_px)
    )
    h_work, w_work = int(working_shape[0]), int(working_shape[1])

    def _on_border(p1: np.ndarray, p2: np.ndarray) -> bool:
        if float(np.linalg.norm(p2 - p1)) < 2.0:
            return False
        return (
            (p1[0] <= tolerance_px and p2[0] <= tolerance_px)
            or (p1[0] >= float(w_work - 1) - tolerance_px and p2[0] >= float(w_work - 1) - tolerance_px)
            or (p1[1] <= tolerance_px and p2[1] <= tolerance_px)
            or (p1[1] >= float(h_work - 1) - tolerance_px and p2[1] >= float(h_work - 1) - tolerance_px)
        )

    def _is_outside_bounds(pt: np.ndarray) -> bool:
        return (
            float(pt[0]) < -tolerance_px
            or float(pt[0]) > float(w_work - 1) + tolerance_px
            or float(pt[1]) < -tolerance_px
            or float(pt[1]) > float(h_work - 1) + tolerance_px
        )

    border_flags = [_on_border(pts_work[i], pts_work[(i + 1) % n]) for i in range(n)]
    if not any(border_flags):
        return False

    # Check runs of 1 or 2 consecutive boundary-collinear segments between non-boundary edges
    for i in range(n):
        if border_flags[i] and not border_flags[(i - 1) % n]:
            run_end = i
            steps = 0
            while border_flags[run_end] and steps < 2:
                run_end = (run_end + 1) % n
                steps += 1
            if not border_flags[run_end]:
                in_a, in_b = pts_work[(i - 1) % n], pts_work[i]
                out_a, out_b = pts_work[run_end], pts_work[(run_end + 1) % n]
                q_ext = _intersect_directed_lines(in_a, in_b, out_a, out_b)
                if q_ext is not None and _is_outside_bounds(q_ext):
                    return True
    return False


def _resolve_contour_params(
    cfg: dict[str, Any],
    *,
    retrieval_mode: str | None,
    approximation_method: str | None,
    epsilon_factors: Sequence[float] | None,
    min_contour_area_ratio: float | None,
    max_contour_area_ratio: float | None,
    min_edge_length_px: float | None,
    min_interior_angle_deg: float | None,
    max_interior_angle_deg: float | None,
    boundary_touch_tolerance_px: float | None,
) -> dict[str, Any]:
    """Resolve and validate Phase 4 contour extraction and geometry parameters."""
    eff_ret = (
        retrieval_mode
        if retrieval_mode is not None
        else get_config_value(cfg, "detection.retrieval_mode", "RETR_LIST")
    )
    if not isinstance(eff_ret, str) or eff_ret not in _RETRIEVAL_MODE_MAP:
        raise ConfigurationError(
            f"detection.retrieval_mode must be one of {sorted(_RETRIEVAL_MODE_MAP)}, got {eff_ret!r}."
        )

    eff_approx = (
        approximation_method
        if approximation_method is not None
        else get_config_value(cfg, "detection.approximation_method", "CHAIN_APPROX_SIMPLE")
    )
    if not isinstance(eff_approx, str) or eff_approx not in _APPROX_METHOD_MAP:
        raise ConfigurationError(
            f"detection.approximation_method must be one of {sorted(_APPROX_METHOD_MAP)}, "
            f"got {eff_approx!r}."
        )

    if epsilon_factors is not None:
        raw_eps = epsilon_factors
    else:
        cfg_eps = get_config_value(cfg, "detection.epsilon_factors", None)
        if cfg_eps is not None:
            raw_eps = cfg_eps
        else:
            single_eps = get_config_value(cfg, "detection.polygon_epsilon_factor", 0.02)
            raw_eps = [single_eps]

    if isinstance(raw_eps, (str, bytes)) or not isinstance(raw_eps, Sequence) or len(raw_eps) == 0:
        raise ConfigurationError(
            f"detection.epsilon_factors must be a non-empty sequence of numbers in (0, 1), got {raw_eps!r}."
        )
    eff_eps: list[float] = []
    for factor in raw_eps:
        if not is_real_number(factor) or not (0.0 < float(factor) < 1.0):
            raise ConfigurationError(
                f"detection.epsilon_factors entries must be finite numbers in (0, 1), got {raw_eps!r}."
            )
        eff_eps.append(float(factor))

    eff_min_area = (
        min_contour_area_ratio
        if min_contour_area_ratio is not None
        else get_config_value(cfg, "detection.min_contour_area_ratio", 0.03)
    )
    eff_max_area = (
        max_contour_area_ratio
        if max_contour_area_ratio is not None
        else get_config_value(cfg, "detection.max_contour_area_ratio", 0.98)
    )
    if (
        not is_real_number(eff_min_area)
        or not is_real_number(eff_max_area)
        or not (0.0 < float(eff_min_area) < float(eff_max_area) <= 1.0)
    ):
        raise ConfigurationError(
            "detection contour area ratios must satisfy 0 < min_contour_area_ratio < max_contour_area_ratio <= 1."
        )

    eff_min_edge = (
        min_edge_length_px
        if min_edge_length_px is not None
        else get_config_value(cfg, "detection.min_edge_length_px", 20.0)
    )
    if not is_real_number(eff_min_edge) or float(eff_min_edge) <= 0.0:
        raise ConfigurationError(
            f"detection.min_edge_length_px must be > 0, got {eff_min_edge!r}."
        )

    eff_min_ang = (
        min_interior_angle_deg
        if min_interior_angle_deg is not None
        else get_config_value(cfg, "detection.min_interior_angle_deg", 25.0)
    )
    eff_max_ang = (
        max_interior_angle_deg
        if max_interior_angle_deg is not None
        else get_config_value(cfg, "detection.max_interior_angle_deg", 155.0)
    )
    if (
        not is_real_number(eff_min_ang)
        or not is_real_number(eff_max_ang)
        or not (0.0 < float(eff_min_ang) < float(eff_max_ang) < 180.0)
    ):
        raise ConfigurationError(
            "detection interior angle bounds must satisfy 0 < min_interior_angle_deg < max_interior_angle_deg < 180."
        )

    eff_touch_tol = (
        boundary_touch_tolerance_px
        if boundary_touch_tolerance_px is not None
        else get_config_value(cfg, "detection.boundary_touch_tolerance_px", 4.0)
    )
    if not is_real_number(eff_touch_tol) or float(eff_touch_tol) < 0.0:
        raise ConfigurationError(
            f"detection.boundary_touch_tolerance_px must be >= 0, got {eff_touch_tol!r}."
        )

    return {
        "retrieval_mode": eff_ret,
        "cv_retrieval": _RETRIEVAL_MODE_MAP[eff_ret],
        "approximation_method": eff_approx,
        "cv_approx": _APPROX_METHOD_MAP[eff_approx],
        "epsilon_factors": eff_eps,
        "min_area_ratio": float(eff_min_area),
        "max_area_ratio": float(eff_max_area),
        "min_edge_length_px": float(eff_min_edge),
        "min_angle_deg": float(eff_min_ang),
        "max_angle_deg": float(eff_max_ang),
        "boundary_touch_tolerance_px": float(eff_touch_tol),
    }


def extract_contour_candidates(
    edge_map: np.ndarray,
    *,
    frame: PreprocessedFrame | None = None,
    config: dict[str, Any] | None = None,
    retrieval_mode: str | None = None,
    approximation_method: str | None = None,
    epsilon_factors: Sequence[float] | None = None,
    min_contour_area_ratio: float | None = None,
    max_contour_area_ratio: float | None = None,
    min_edge_length_px: float | None = None,
    min_interior_angle_deg: float | None = None,
    max_interior_angle_deg: float | None = None,
    boundary_touch_tolerance_px: float | None = None,
    enable_hull_approx: bool = True,
    enable_polygon_simplification: bool = True,
    artifacts: PipelineArtifacts | None = None,
    rejection_counts_out: dict[str, int] | None = None,
    contour_count_out: list[int] | None = None,
) -> list[QuadCandidate]:
    """Extract and validate quadrilateral boundary candidates from contours."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )
    if not isinstance(enable_hull_approx, bool):
        raise ConfigurationError(
            f"enable_hull_approx must be a boolean, got {enable_hull_approx!r}."
        )
    if not isinstance(enable_polygon_simplification, bool):
        raise ConfigurationError(
            "enable_polygon_simplification must be a boolean, "
            f"got {enable_polygon_simplification!r}."
        )

    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    params = _resolve_contour_params(
        cfg,
        retrieval_mode=retrieval_mode,
        approximation_method=approximation_method,
        epsilon_factors=epsilon_factors,
        min_contour_area_ratio=min_contour_area_ratio,
        max_contour_area_ratio=max_contour_area_ratio,
        min_edge_length_px=min_edge_length_px,
        min_interior_angle_deg=min_interior_angle_deg,
        max_interior_angle_deg=max_interior_angle_deg,
        boundary_touch_tolerance_px=boundary_touch_tolerance_px,
    )

    edge_u8, working_shape, padding_px = validate_binary_edge_map(edge_map, frame=frame)
    h_work, w_work = working_shape
    working_area = float(h_work * w_work)

    contours, _ = cv2.findContours(edge_u8, params["cv_retrieval"], params["cv_approx"])
    if contour_count_out is not None:
        contour_count_out.clear()
        contour_count_out.append(len(contours))

    rej_counts = rejection_counts_out if rejection_counts_out is not None else {}
    min_hull_prefilter = 0.5 * params["min_area_ratio"] * working_area
    candidates: list[QuadCandidate] = []

    for cnt in contours:
        if len(cnt) < 4:
            _bump_rejection(rej_counts, "non_quad_approx")
            continue

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area < min_hull_prefilter:
            _bump_rejection(rej_counts, "below_min_contour_area")
            continue

        cnt_perim = float(cv2.arcLength(cnt, True))
        hull_perim = float(cv2.arcLength(hull, True))
        if cnt_perim <= 0.0 or hull_perim <= 0.0:
            _bump_rejection(rej_counts, "below_min_contour_area")
            continue

        # Track cropped-corner evidence strictly per originating approximation
        raw_and_hull: list[tuple[str, np.ndarray]] = []
        for eps_factor in params["epsilon_factors"]:
            approx_raw = cv2.approxPolyDP(cnt, eps_factor * cnt_perim, True)
            raw_and_hull.append(("contour_raw", approx_raw.reshape(-1, 2).astype(np.float64)))

            if enable_hull_approx:
                approx_hull = cv2.approxPolyDP(hull, eps_factor * hull_perim, True)
                raw_and_hull.append(("contour_hull", approx_hull.reshape(-1, 2).astype(np.float64)))

        # Process approximations into 4-vertex proposals with isolated clipping evidence
        proposals: list[tuple[str, np.ndarray, bool]] = []
        for src_name, pts_poly in raw_and_hull:
            if len(pts_poly) == 4:
                proposals.append((src_name, pts_poly, False))
            elif enable_polygon_simplification and 5 <= len(pts_poly) <= 8:
                poly_clipped = _polygon_has_cropped_corner_signature(
                    pts_poly,
                    working_shape=working_shape,
                    padding_px=padding_px,
                    frame=frame,
                    tolerance_px=params["boundary_touch_tolerance_px"],
                )
                simplified = simplify_polygon_to_quad(
                    pts_poly,
                    min_intersection_angle_deg=params["min_angle_deg"],
                    max_intersection_angle_deg=params["max_angle_deg"],
                )
                if simplified is not None:
                    proposals.append(("contour_simplified", simplified, poly_clipped))
                else:
                    _bump_rejection(rej_counts, "ambiguous_polygon")
            else:
                _bump_rejection(rej_counts, "non_quad_approx")

        for src_name, pts_quad, has_clipping_evidence in proposals:
            analysis, rej_reason = validate_quad_geometry(
                pts_quad,
                working_shape=working_shape,
                padding_px=padding_px,
                frame=frame,
                preserve_input_order=True,
                min_area_ratio=params["min_area_ratio"],
                max_area_ratio=params["max_area_ratio"],
                min_edge_length_px=params["min_edge_length_px"],
                min_angle_deg=params["min_angle_deg"],
                max_angle_deg=params["max_angle_deg"],
                boundary_touch_tolerance_px=params["boundary_touch_tolerance_px"],
                has_cropped_corner_signature=has_clipping_evidence,
            )
            if analysis is None:
                if rej_reason is not None:
                    _bump_rejection(rej_counts, rej_reason)
                continue

            if src_name == "contour_raw":
                prov_msg = "extracted via raw contour multi-epsilon approximation"
            elif src_name == "contour_hull":
                prov_msg = "extracted via convex hull approximation"
            else:
                prov_msg = "simplified from 5-8 vertex convex polygon"

            reasons = [
                prov_msg,
                (
                    f"area_ratio={analysis.area_ratio:.3f}, "
                    f"rectangularity={analysis.rectangularity:.3f}, "
                    f"min_angle={min(analysis.interior_angles_deg):.1f} deg"
                ),
                *analysis.boundary_notes,
            ]
            candidates.append(
                QuadCandidate(
                    corners=analysis.corners_working,
                    source=src_name,
                    area=analysis.area,
                    area_ratio=analysis.area_ratio,
                    rectangularity=analysis.rectangularity,
                    touches_boundary=analysis.touches_boundary,
                    touching_edges=analysis.touching_edges,
                    is_clipped=analysis.is_clipped,
                    reasons=reasons,
                )
            )

    deduped = sort_candidates_deterministically(deduplicate_candidates(candidates))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if artifacts is not None:
        artifacts.stage_timings_ms["contours"] = elapsed_ms
    return deduped


def _draw_candidate_overlay(
    working_bgr: np.ndarray,
    candidates: list[QuadCandidate],
) -> np.ndarray:
    """Render candidate polygons onto a fresh copy of working_bgr."""
    canvas = np.array(working_bgr, dtype=np.uint8, copy=True, order="C")
    for idx, cand in enumerate(candidates):
        pts = np.round(cand.corners).astype(np.int32).reshape(-1, 1, 2)
        color = (0, 220, 0) if idx == 0 else (255, 180, 0)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    return canvas


def detect_quad_candidates(
    edge_map: np.ndarray,
    *,
    frame: PreprocessedFrame | None = None,
    config: dict[str, Any] | None = None,
    hough_trigger: str | None = None,
    raise_on_empty: bool = False,
    retrieval_mode: str | None = None,
    approximation_method: str | None = None,
    epsilon_factors: Sequence[float] | None = None,
    min_contour_area_ratio: float | None = None,
    max_contour_area_ratio: float | None = None,
    min_edge_length_px: float | None = None,
    min_interior_angle_deg: float | None = None,
    max_interior_angle_deg: float | None = None,
    boundary_touch_tolerance_px: float | None = None,
    enable_hull_approx: bool = True,
    enable_polygon_simplification: bool = True,
    artifacts: PipelineArtifacts | None = None,
) -> CandidateDetectionResult:
    """Detect all geometrically valid quadrilateral boundary candidates in an edge map."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )
    if not isinstance(raise_on_empty, bool):
        raise ConfigurationError(
            f"raise_on_empty must be a boolean, got {raise_on_empty!r}."
        )

    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)

    hough_enabled = get_config_value(cfg, "detection.hough_fallback.enabled", True)
    if not isinstance(hough_enabled, bool):
        raise ConfigurationError(
            f"detection.hough_fallback.enabled must be a boolean, got {hough_enabled!r}."
        )

    if hough_trigger is None:
        eff_trigger = "when_empty" if hough_enabled else "never"
    else:
        if not isinstance(hough_trigger, str) or hough_trigger not in _VALID_HOUGH_TRIGGERS:
            raise ConfigurationError(
                f"hough_trigger must be one of {sorted(_VALID_HOUGH_TRIGGERS)}, got {hough_trigger!r}."
            )
        eff_trigger = hough_trigger

    rejection_counts = _init_rejection_counts()
    contour_count_holder: list[int] = [0]

    contour_cands = extract_contour_candidates(
        edge_map,
        frame=frame,
        config=cfg,
        retrieval_mode=retrieval_mode,
        approximation_method=approximation_method,
        epsilon_factors=epsilon_factors,
        min_contour_area_ratio=min_contour_area_ratio,
        max_contour_area_ratio=max_contour_area_ratio,
        min_edge_length_px=min_edge_length_px,
        min_interior_angle_deg=min_interior_angle_deg,
        max_interior_angle_deg=max_interior_angle_deg,
        boundary_touch_tolerance_px=boundary_touch_tolerance_px,
        enable_hull_approx=enable_hull_approx,
        enable_polygon_simplification=enable_polygon_simplification,
        artifacts=artifacts,
        rejection_counts_out=rejection_counts,
        contour_count_out=contour_count_holder,
    )
    contour_count = contour_count_holder[0]

    hough_used = False
    hough_line_count = 0
    hough_cands: list[QuadCandidate] = []
    should_run_hough = eff_trigger == "always" or (
        eff_trigger == "when_empty" and len(contour_cands) == 0
    )

    if should_run_hough:
        hough_used = True
        line_count_holder: list[int] = [0]
        hough_cands = detect_hough_quad_candidates(
            edge_map,
            frame=frame,
            config=cfg,
            min_contour_area_ratio=min_contour_area_ratio,
            max_contour_area_ratio=max_contour_area_ratio,
            min_edge_length_px=min_edge_length_px,
            min_interior_angle_deg=min_interior_angle_deg,
            max_interior_angle_deg=max_interior_angle_deg,
            boundary_touch_tolerance_px=boundary_touch_tolerance_px,
            artifacts=artifacts,
            rejection_counts_out=rejection_counts,
            line_count_out=line_count_holder,
        )
        hough_line_count = line_count_holder[0]

    combined = sort_candidates_deterministically(
        deduplicate_candidates(contour_cands + hough_cands)
    )
    total_ms = (time.perf_counter() - t0) * 1000.0

    timings: dict[str, float] = {"detection_candidates": total_ms}
    if artifacts is not None:
        if "contours" in artifacts.stage_timings_ms:
            timings["contours"] = artifacts.stage_timings_ms["contours"]
        if "hough" in artifacts.stage_timings_ms:
            timings["hough"] = artifacts.stage_timings_ms["hough"]
        artifacts.stage_timings_ms["detection_candidates"] = total_ms
        if frame is not None:
            artifacts.contour_overlay = _draw_candidate_overlay(frame.working_bgr, combined)

    non_zero_rej = ", ".join(
        f"{k}={v}" for k, v in rejection_counts.items() if v > 0
    )
    reasons = [
        f"inspected {contour_count} contours -> {len(contour_cands)} contour quad candidates"
        + (f" (rejections: {non_zero_rej})" if non_zero_rej else ""),
    ]
    if hough_used:
        reasons.append(
            f"hough_fallback executed ({eff_trigger}): {hough_line_count} segments -> {len(hough_cands)} quad candidates"
        )
    else:
        reasons.append(f"hough_fallback not triggered (policy={eff_trigger})")

    if not combined:
        reasons.append("no valid quadrilateral boundary detected from contours or Hough lines")
        logger.info("Boundary candidate detection found 0 valid quads (%s).", "; ".join(reasons))
        if raise_on_empty:
            raise DetectionFailedError(
                "No valid quadrilateral document boundary detected.",
                context={
                    "contour_count": contour_count,
                    "hough_used": hough_used,
                    "hough_line_count": hough_line_count,
                    "rejection_counts": dict(rejection_counts),
                },
            )

    return CandidateDetectionResult(
        success=len(combined) > 0,
        candidates=combined,
        contour_count=contour_count,
        hough_used=hough_used,
        hough_line_count=hough_line_count,
        rejection_counts=rejection_counts,
        reasons=reasons,
        timing_ms=timings,
    )


__all__ = [
    "STANDARD_REJECTION_KEYS",
    "CandidateDetectionResult",
    "simplify_polygon_to_quad",
    "extract_contour_candidates",
    "detect_quad_candidates",
]
