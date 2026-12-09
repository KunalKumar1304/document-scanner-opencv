"""Classical Hough-line fallback for quadrilateral boundary reconstruction.

Extracts line segments via cv2.HoughLinesP, normalizes undirected orientations
modulo 180 degrees, merges collinear fragments with double-angle vector
averaging, clusters lines into two dominant near-orthogonal orientation
families with deterministic tie-breaking, and intersects outer pairs into
validated QuadCandidate objects.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import cv2
import numpy as np

from src.detection.geometry import (
    deduplicate_candidates,
    is_int,
    is_real_number,
    sort_candidates_deterministically,
    validate_binary_edge_map,
    validate_quad_geometry,
)
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import PipelineArtifacts, PreprocessedFrame, QuadCandidate

_HIST_BIN_DEG = 2.0
_HIST_NUM_BINS = 90


@dataclass(slots=True)
class _ConsolidatedLine:
    """Infinite 2D line consolidated from one or more collinear Hough segments."""

    nx: float
    ny: float
    d: float
    theta_deg: float
    total_length: float


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller config dict or load the validated default config."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _circular_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """Return shortest undirected orientation difference in [0, 90] modulo 180 deg."""
    diff = abs((a_deg % 180.0) - (b_deg % 180.0))
    return min(diff, 180.0 - diff)


def _canonical_normal_from_theta(theta_rad: float) -> tuple[float, float, float]:
    """Compute canonical unit normal (nx, ny) and orientation in [0, 180) degrees."""
    theta_mod = theta_rad % math.pi
    nx = -math.sin(theta_mod)
    ny = math.cos(theta_mod)
    if ny < -1e-9 or (abs(ny) <= 1e-9 and nx < 0.0):
        nx = -nx
        ny = -ny
    return nx, ny, math.degrees(theta_mod)


def _intersect_normal_lines(
    line_a: _ConsolidatedLine,
    line_b: _ConsolidatedLine,
) -> np.ndarray | None:
    """Intersect two lines nx*x + ny*y = d; return None if near-parallel."""
    det = line_a.nx * line_b.ny - line_a.ny * line_b.nx
    if abs(det) <= 1e-6:
        return None
    x = (line_a.d * line_b.ny - line_a.ny * line_b.d) / det
    y = (line_a.nx * line_b.d - line_a.d * line_b.nx) / det
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return np.array([x, y], dtype=np.float64)


def detect_hough_segments(
    edge_map: np.ndarray,
    *,
    working_shape: tuple[int, int],
    rho: float = 1.0,
    theta_deg: float = 1.0,
    threshold: int = 60,
    min_line_length_ratio: float = 0.15,
    max_line_gap_px: float = 20.0,
    min_edge_length_px: float = 20.0,
) -> np.ndarray:
    """Run probabilistic Hough transform on a binary edge map, returning (M, 4) float64."""
    arr, _, _ = validate_binary_edge_map(edge_map)
    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    if h_work <= 0 or w_work <= 0:
        raise ConfigurationError(f"working_shape must be positive, got {working_shape}.")
    if not is_real_number(rho) or float(rho) <= 0.0:
        raise ConfigurationError(f"hough_fallback.rho must be > 0, got {rho!r}.")
    if not is_real_number(theta_deg) or not (0.0 < float(theta_deg) < 90.0):
        raise ConfigurationError(
            f"hough_fallback.theta_deg must be in (0, 90), got {theta_deg!r}."
        )
    if not is_real_number(threshold) or float(threshold) <= 0.0:
        raise ConfigurationError(f"hough_fallback.threshold must be > 0, got {threshold!r}.")
    if not is_real_number(min_line_length_ratio) or not (0.0 < float(min_line_length_ratio) <= 1.0):
        raise ConfigurationError(
            f"hough_fallback.min_line_length_ratio must be in (0, 1], got {min_line_length_ratio!r}."
        )
    if not is_real_number(max_line_gap_px) or float(max_line_gap_px) <= 0.0:
        raise ConfigurationError(
            f"hough_fallback.max_line_gap_px must be > 0, got {max_line_gap_px!r}."
        )
    if not is_real_number(min_edge_length_px) or float(min_edge_length_px) <= 0.0:
        raise ConfigurationError(
            f"min_edge_length_px must be > 0, got {min_edge_length_px!r}."
        )

    min_len = max(
        float(min_edge_length_px),
        float(min_line_length_ratio) * float(min(h_work, w_work)),
    )
    raw = cv2.HoughLinesP(
        arr,
        rho=float(rho),
        theta=math.radians(float(theta_deg)),
        threshold=max(1, int(round(float(threshold)))),
        minLineLength=float(min_len),
        maxLineGap=float(max_line_gap_px),
    )
    if raw is None or raw.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    return np.ascontiguousarray(raw.reshape(-1, 4), dtype=np.float64)


def _merge_collinear_segments(
    segments: np.ndarray,
    *,
    angle_merge_deg: float,
    offset_merge_px: float,
) -> list[_ConsolidatedLine]:
    """Merge collinear/nearby Hough segments using length-weighted double-angle averaging."""
    parsed: list[tuple[float, float, float, float, float, float, float]] = []
    for row in segments:
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length <= 1e-6:
            continue
        theta_rad = math.atan2(dy, dx) % math.pi
        nx, ny, theta_deg = _canonical_normal_from_theta(theta_rad)
        xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        d = nx * xm + ny * ym
        parsed.append((length, theta_rad, theta_deg, nx, ny, d, xm * length, ym * length))

    if not parsed:
        return []

    parsed.sort(key=lambda item: (-round(item[0], 6), round(item[2], 6), round(item[5], 6)))

    clusters: list[dict[str, float]] = []
    for length, theta_rad, theta_deg, nx, ny, d, xw, yw in parsed:
        xm = xw / length
        ym = yw / length
        matched = None
        for cl in clusters:
            if _circular_angle_diff_deg(theta_deg, cl["theta_deg"]) > angle_merge_deg:
                continue
            perp_dist = abs(cl["nx"] * xm + cl["ny"] * ym - cl["d"])
            if perp_dist <= offset_merge_px:
                matched = cl
                break

        if matched is None:
            clusters.append(
                {
                    "cos2": length * math.cos(2.0 * theta_rad),
                    "sin2": length * math.sin(2.0 * theta_rad),
                    "xw": xw,
                    "yw": yw,
                    "len": length,
                    "nx": nx,
                    "ny": ny,
                    "d": d,
                    "theta_deg": theta_deg,
                }
            )
        else:
            matched["cos2"] += length * math.cos(2.0 * theta_rad)
            matched["sin2"] += length * math.sin(2.0 * theta_rad)
            matched["xw"] += xw
            matched["yw"] += yw
            matched["len"] += length
            avg_theta = 0.5 * math.atan2(matched["sin2"], matched["cos2"])
            new_nx, new_ny, new_theta_deg = _canonical_normal_from_theta(avg_theta)
            cx = matched["xw"] / matched["len"]
            cy = matched["yw"] / matched["len"]
            matched["nx"] = new_nx
            matched["ny"] = new_ny
            matched["d"] = new_nx * cx + new_ny * cy
            matched["theta_deg"] = new_theta_deg

    return [
        _ConsolidatedLine(
            nx=cl["nx"],
            ny=cl["ny"],
            d=cl["d"],
            theta_deg=cl["theta_deg"],
            total_length=cl["len"],
        )
        for cl in clusters
    ]


def cluster_dominant_lines(
    segments: np.ndarray,
    *,
    working_shape: tuple[int, int],
    angle_merge_deg: float = 10.0,
    offset_merge_px: float | None = None,
    orthogonal_tolerance_deg: float = 25.0,
    family_spread_deg: float = 20.0,
    max_lines_per_family: int = 4,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Cluster Hough segments into two dominant near-orthogonal line families.

    Returns ``(family_a, family_b)`` where each item is ``(nx, ny, d)`` representing
    ``nx * x + ny * y = d``. Uses modulo-180 orientation normalization and
    deterministic tie-breaking on equal-support peaks.
    """
    pts = np.asarray(segments, dtype=np.float64)
    if pts.size == 0:
        return [], []
    if pts.ndim != 2 or pts.shape[1] != 4:
        raise InvalidImageError(f"Expected (M, 4) Hough segments array, got {pts.shape}.")

    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    if h_work <= 0 or w_work <= 0:
        raise ConfigurationError(f"working_shape must be positive, got {working_shape}.")
    if not is_real_number(orthogonal_tolerance_deg) or not (0.0 < float(orthogonal_tolerance_deg) < 45.0):
        raise ConfigurationError(
            f"orthogonal_tolerance_deg must be in (0, 45), got {orthogonal_tolerance_deg!r}."
        )
    if not is_real_number(family_spread_deg) or not (0.0 < float(family_spread_deg) < 45.0):
        raise ConfigurationError(
            f"family_spread_deg must be in (0, 45), got {family_spread_deg!r}."
        )
    if not is_int(max_lines_per_family) or max_lines_per_family < 2:
        raise ConfigurationError(
            f"max_lines_per_family must be an integer >= 2, got {max_lines_per_family!r}."
        )

    eff_offset = (
        float(offset_merge_px)
        if offset_merge_px is not None
        else max(12.0, 0.02 * float(min(h_work, w_work)))
    )
    consolidated = _merge_collinear_segments(
        pts,
        angle_merge_deg=float(angle_merge_deg),
        offset_merge_px=eff_offset,
    )
    if len(consolidated) < 4:
        return [], []

    hist = np.zeros(_HIST_NUM_BINS, dtype=np.float64)
    for line in consolidated:
        b = int(line.theta_deg // _HIST_BIN_DEG) % _HIST_NUM_BINS
        hist[b] += line.total_length

    smoothed = np.zeros(_HIST_NUM_BINS, dtype=np.float64)
    for b in range(_HIST_NUM_BINS):
        smoothed[b] = (
            0.25 * hist[(b - 1) % _HIST_NUM_BINS]
            + 0.50 * hist[b]
            + 0.25 * hist[(b + 1) % _HIST_NUM_BINS]
        )

    max_support_a = float(np.max(smoothed))
    if max_support_a <= 0.0:
        return [], []

    tie_tol_a = 1e-9 * max(1.0, max_support_a)
    peak_bin_a = next(
        b for b in range(_HIST_NUM_BINS) if abs(smoothed[b] - max_support_a) <= tie_tol_a
    )
    theta_a = (float(peak_bin_a) + 0.5) * _HIST_BIN_DEG

    ortho_candidates: list[tuple[int, float, float]] = []
    for b in range(_HIST_NUM_BINS):
        if smoothed[b] <= 0.0:
            continue
        theta_b = (float(b) + 0.5) * _HIST_BIN_DEG
        ortho_dev = abs(_circular_angle_diff_deg(theta_a, theta_b) - 90.0)
        if ortho_dev <= float(orthogonal_tolerance_deg):
            ortho_candidates.append((b, float(smoothed[b]), ortho_dev))

    if not ortho_candidates:
        return [], []

    max_support_b = max(item[1] for item in ortho_candidates)
    tie_tol_b = 1e-9 * max(1.0, max_support_b)
    top_support_b = [item for item in ortho_candidates if abs(item[1] - max_support_b) <= tie_tol_b]
    min_ortho_dev = min(item[2] for item in top_support_b)
    tie_tol_dev = 1e-9 * max(1.0, min_ortho_dev)
    best_dev_b = [item for item in top_support_b if abs(item[2] - min_ortho_dev) <= tie_tol_dev]
    peak_bin_b = min(item[0] for item in best_dev_b)
    theta_b = (float(peak_bin_b) + 0.5) * _HIST_BIN_DEG

    fam_a: list[_ConsolidatedLine] = []
    fam_b: list[_ConsolidatedLine] = []
    spread = float(family_spread_deg)

    for line in consolidated:
        da = _circular_angle_diff_deg(line.theta_deg, theta_a)
        db = _circular_angle_diff_deg(line.theta_deg, theta_b)
        in_a = da <= spread
        in_b = db <= spread
        if in_a and in_b:
            if da <= db:
                fam_a.append(line)
            else:
                fam_b.append(line)
        elif in_a:
            fam_a.append(line)
        elif in_b:
            fam_b.append(line)

    def _sort_lines(lines: list[_ConsolidatedLine]) -> list[tuple[float, float, float]]:
        ordered = sorted(
            lines,
            key=lambda ln: (
                -round(ln.total_length, 6),
                round(abs(ln.d), 6),
                round(ln.nx, 6),
                round(ln.ny, 6),
            ),
        )[:max_lines_per_family]
        return [(ln.nx, ln.ny, ln.d) for ln in ordered]

    return _sort_lines(fam_a), _sort_lines(fam_b)


def _resolve_hough_params(
    cfg: dict[str, Any],
    *,
    rho: float | None,
    theta_deg: float | None,
    threshold: int | None,
    min_line_length_ratio: float | None,
    max_line_gap_px: float | None,
    orthogonal_tolerance_deg: float | None,
    family_spread_deg: float | None,
    min_contour_area_ratio: float | None,
    max_contour_area_ratio: float | None,
    min_edge_length_px: float | None,
    min_interior_angle_deg: float | None,
    max_interior_angle_deg: float | None,
    boundary_touch_tolerance_px: float | None,
) -> dict[str, float]:
    """Resolve and validate Hough fallback and geometry gate parameters."""
    eff_rho = rho if rho is not None else get_config_value(cfg, "detection.hough_fallback.rho", 1.0)
    eff_theta = (
        theta_deg
        if theta_deg is not None
        else get_config_value(cfg, "detection.hough_fallback.theta_deg", 1.0)
    )
    eff_thresh = (
        threshold
        if threshold is not None
        else get_config_value(cfg, "detection.hough_fallback.threshold", 60)
    )
    eff_min_len_ratio = (
        min_line_length_ratio
        if min_line_length_ratio is not None
        else get_config_value(cfg, "detection.hough_fallback.min_line_length_ratio", 0.15)
    )
    eff_max_gap = (
        max_line_gap_px
        if max_line_gap_px is not None
        else get_config_value(cfg, "detection.hough_fallback.max_line_gap_px", 20.0)
    )
    eff_ortho_tol = (
        orthogonal_tolerance_deg
        if orthogonal_tolerance_deg is not None
        else get_config_value(cfg, "detection.hough_fallback.orthogonal_tolerance_deg", 25.0)
    )
    eff_spread = (
        family_spread_deg
        if family_spread_deg is not None
        else get_config_value(cfg, "detection.hough_fallback.family_spread_deg", 20.0)
    )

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
    eff_min_edge = (
        min_edge_length_px
        if min_edge_length_px is not None
        else get_config_value(cfg, "detection.min_edge_length_px", 20.0)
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
    eff_touch_tol = (
        boundary_touch_tolerance_px
        if boundary_touch_tolerance_px is not None
        else get_config_value(cfg, "detection.boundary_touch_tolerance_px", 4.0)
    )

    if (
        not is_real_number(eff_min_area)
        or not is_real_number(eff_max_area)
        or not (0.0 < float(eff_min_area) < float(eff_max_area) <= 1.0)
    ):
        raise ConfigurationError(
            "detection contour area ratios must satisfy 0 < min_contour_area_ratio < max_contour_area_ratio <= 1."
        )
    if not is_real_number(eff_min_edge) or float(eff_min_edge) <= 0.0:
        raise ConfigurationError(f"detection.min_edge_length_px must be > 0, got {eff_min_edge!r}.")
    if (
        not is_real_number(eff_min_ang)
        or not is_real_number(eff_max_ang)
        or not (0.0 < float(eff_min_ang) < float(eff_max_ang) < 180.0)
    ):
        raise ConfigurationError(
            "detection interior angle bounds must satisfy 0 < min_interior_angle_deg < max_interior_angle_deg < 180."
        )
    if not is_real_number(eff_touch_tol) or float(eff_touch_tol) < 0.0:
        raise ConfigurationError(
            f"detection.boundary_touch_tolerance_px must be >= 0, got {eff_touch_tol!r}."
        )

    return {
        "rho": float(eff_rho),
        "theta_deg": float(eff_theta),
        "threshold": float(eff_thresh),
        "min_line_length_ratio": float(eff_min_len_ratio),
        "max_line_gap_px": float(eff_max_gap),
        "orthogonal_tolerance_deg": float(eff_ortho_tol),
        "family_spread_deg": float(eff_spread),
        "min_area_ratio": float(eff_min_area),
        "max_area_ratio": float(eff_max_area),
        "min_edge_length_px": float(eff_min_edge),
        "min_angle_deg": float(eff_min_ang),
        "max_angle_deg": float(eff_max_ang),
        "boundary_touch_tolerance_px": float(eff_touch_tol),
    }


def detect_hough_quad_candidates(
    edge_map: np.ndarray,
    *,
    frame: PreprocessedFrame | None = None,
    config: dict[str, Any] | None = None,
    rho: float | None = None,
    theta_deg: float | None = None,
    threshold: int | None = None,
    min_line_length_ratio: float | None = None,
    max_line_gap_px: float | None = None,
    orthogonal_tolerance_deg: float | None = None,
    family_spread_deg: float | None = None,
    min_contour_area_ratio: float | None = None,
    max_contour_area_ratio: float | None = None,
    min_edge_length_px: float | None = None,
    min_interior_angle_deg: float | None = None,
    max_interior_angle_deg: float | None = None,
    boundary_touch_tolerance_px: float | None = None,
    artifacts: PipelineArtifacts | None = None,
    rejection_counts_out: dict[str, int] | None = None,
    line_count_out: list[int] | None = None,
) -> list[QuadCandidate]:
    """Reconstruct validated QuadCandidate boundaries from Hough line families."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )

    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    params = _resolve_hough_params(
        cfg,
        rho=rho,
        theta_deg=theta_deg,
        threshold=threshold,
        min_line_length_ratio=min_line_length_ratio,
        max_line_gap_px=max_line_gap_px,
        orthogonal_tolerance_deg=orthogonal_tolerance_deg,
        family_spread_deg=family_spread_deg,
        min_contour_area_ratio=min_contour_area_ratio,
        max_contour_area_ratio=max_contour_area_ratio,
        min_edge_length_px=min_edge_length_px,
        min_interior_angle_deg=min_interior_angle_deg,
        max_interior_angle_deg=max_interior_angle_deg,
        boundary_touch_tolerance_px=boundary_touch_tolerance_px,
    )

    edge_u8, working_shape, padding_px = validate_binary_edge_map(edge_map, frame=frame)
    segments = detect_hough_segments(
        edge_u8,
        working_shape=working_shape,
        rho=params["rho"],
        theta_deg=params["theta_deg"],
        threshold=int(round(params["threshold"])),
        min_line_length_ratio=params["min_line_length_ratio"],
        max_line_gap_px=params["max_line_gap_px"],
        min_edge_length_px=params["min_edge_length_px"],
    )
    if line_count_out is not None:
        line_count_out.clear()
        line_count_out.append(int(segments.shape[0]))

    fam_a, fam_b = cluster_dominant_lines(
        segments,
        working_shape=working_shape,
        orthogonal_tolerance_deg=params["orthogonal_tolerance_deg"],
        family_spread_deg=params["family_spread_deg"],
    )

    candidates: list[QuadCandidate] = []
    if len(fam_a) >= 2 and len(fam_b) >= 2:
        lines_a = [_ConsolidatedLine(nx, ny, d, 0.0, 0.0) for nx, ny, d in fam_a]
        lines_b = [_ConsolidatedLine(nx, ny, d, 0.0, 0.0) for nx, ny, d in fam_b]
        min_sep = params["min_edge_length_px"]

        for i in range(len(lines_a)):
            for j in range(i + 1, len(lines_a)):
                a1, a2 = lines_a[i], lines_a[j]
                if abs(a1.d - a2.d) < min_sep and abs(a1.nx * a2.ny - a1.ny * a2.nx) < 0.15:
                    continue
                for u in range(len(lines_b)):
                    for v in range(u + 1, len(lines_b)):
                        b1, b2 = lines_b[u], lines_b[v]
                        if abs(b1.d - b2.d) < min_sep and abs(b1.nx * b2.ny - b1.ny * b2.nx) < 0.15:
                            continue

                        p00 = _intersect_normal_lines(a1, b1)
                        p01 = _intersect_normal_lines(a1, b2)
                        p11 = _intersect_normal_lines(a2, b2)
                        p10 = _intersect_normal_lines(a2, b1)
                        if p00 is None or p01 is None or p11 is None or p10 is None:
                            continue

                        quad_padded = np.vstack([p00, p01, p11, p10])
                        analysis, rej_reason = validate_quad_geometry(
                            quad_padded,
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
                        )
                        if analysis is None:
                            if rejection_counts_out is not None and rej_reason is not None:
                                rejection_counts_out[rej_reason] = (
                                    rejection_counts_out.get(rej_reason, 0) + 1
                                )
                            continue

                        reasons = [
                            "reconstructed via Hough line intersections",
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
                                source="hough_lines",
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
        artifacts.stage_timings_ms["hough"] = elapsed_ms
    return deduped


__all__ = [
    "detect_hough_segments",
    "cluster_dominant_lines",
    "detect_hough_quad_candidates",
]
