"""Unit tests for Phase 4 document boundary candidate detection and geometry validation."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.detection import (
    CandidateDetectionResult,
    cluster_dominant_lines,
    compute_convex_quad_iou,
    compute_quad_cyclic_alignment_distance,
    deduplicate_candidates,
    detect_hough_quad_candidates,
    detect_quad_candidates,
    extract_contour_candidates,
    order_quad_cyclic,
    simplify_polygon_to_quad,
    validate_binary_edge_map,
    validate_quad_geometry,
)
from src.preprocessing import preprocess_frame
from src.utils.config import load_config
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
    InvalidImageError,
)
from src.utils.types import ImageMetadata, PipelineArtifacts, PreprocessedFrame, QuadCandidate


def _draw_quad_edges(shape: tuple[int, int], pts: np.ndarray, *, thickness: int = 2) -> np.ndarray:
    """Render a closed binary {0, 255} polygon outline onto a blank canvas."""
    canvas = np.zeros(shape, dtype=np.uint8)
    poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [poly], isClosed=True, color=255, thickness=thickness)
    return canvas


def _draw_dashed_quad_edges(
    shape: tuple[int, int],
    pts: np.ndarray,
    *,
    dash_len: int = 18,
    gap_len: int = 14,
    thickness: int = 2,
) -> np.ndarray:
    """Render a rectangle with wide gaps so contours stay broken while Hough lines connect."""
    canvas = np.zeros(shape, dtype=np.uint8)
    n = len(pts)
    for i in range(n):
        p1 = pts[i].astype(np.float64)
        p2 = pts[(i + 1) % n].astype(np.float64)
        vec = p2 - p1
        total = float(np.linalg.norm(vec))
        if total <= 1e-6:
            continue
        unit = vec / total
        pos = 0.0
        while pos < total:
            seg_end = min(total, pos + dash_len)
            a = tuple(np.round(p1 + pos * unit).astype(int))
            b = tuple(np.round(p1 + seg_end * unit).astype(int))
            cv2.line(canvas, a, b, 255, thickness=thickness)
            pos += dash_len + gap_len
    return canvas


@pytest.mark.unit
def test_valid_rectangular_and_perspective_quad_detection():
    """Verify sharp and perspective-tilted quads are recovered with high IoU."""
    rect_gt = np.array([[60, 40], [260, 40], [260, 200], [60, 200]], dtype=np.float64)
    tilt_gt = np.array([[75, 45], [270, 65], [245, 220], [50, 195]], dtype=np.float64)

    for gt in (rect_gt, tilt_gt):
        edge_map = _draw_quad_edges((260, 320), gt, thickness=2)
        res = detect_quad_candidates(edge_map)
        assert isinstance(res, CandidateDetectionResult)
        assert res.success is True
        assert len(res.candidates) >= 1
        best_iou = max(compute_convex_quad_iou(c.corners, gt) for c in res.candidates)
        assert best_iou > 0.95


@pytest.mark.unit
@pytest.mark.parametrize(
    "zone,box",
    [
        ("center", (150, 110, 250, 190)),
        ("left", (12, 100, 105, 200)),
        ("right", (295, 100, 388, 200)),
        ("top", (150, 12, 250, 105)),
        ("bottom", (150, 195, 250, 288)),
        ("top_left", (12, 12, 110, 102)),
        ("top_right", (290, 12, 388, 102)),
        ("bottom_left", (12, 198, 110, 288)),
        ("bottom_right", (290, 198, 388, 288)),
    ],
)
def test_position_invariance_across_nine_spatial_zones(zone: str, box: tuple[int, int, int, int]):
    """Verify documents in all 9 spatial regions are detected without center bias."""
    x1, y1, x2, y2 = box
    gt = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    edge_map = _draw_quad_edges((300, 400), gt, thickness=2)
    res = detect_quad_candidates(edge_map)
    assert res.success is True, f"Failed in zone {zone}"
    assert any(compute_convex_quad_iou(c.corners, gt) > 0.92 for c in res.candidates)


@pytest.mark.unit
@pytest.mark.parametrize("angle_deg", [0.0, 15.0, 35.0, 90.0, 180.0, 270.0])
def test_orientations_and_rotations_supported(angle_deg: float):
    """Verify portrait, landscape, 0/90/180/270, and rotated documents are detected."""
    base = np.zeros((320, 400), dtype=np.uint8)
    center = (200.0, 160.0)
    # Portrait-aspect box rotated by angle_deg
    rect = cv2.boxPoints((center, (110.0, 170.0), angle_deg)).astype(np.float64)
    edge_map = _draw_quad_edges(base.shape, rect, thickness=2)

    res = detect_quad_candidates(edge_map)
    assert res.success is True
    assert any(compute_convex_quad_iou(c.corners, rect) > 0.90 for c in res.candidates)


@pytest.mark.unit
def test_multiple_competing_and_nested_high_iou_candidates_preserved():
    """Verify outer distractors and nested high-IoU inner boundaries are both kept."""
    outer = np.array([[20, 20], [380, 20], [380, 280], [20, 280]], dtype=np.float64)
    inner = np.array([[180, 65], [345, 65], [345, 240], [180, 240]], dtype=np.float64)
    edge_map = _draw_quad_edges((300, 400), outer, thickness=2)
    cv2.polylines(edge_map, [inner.astype(np.int32).reshape(-1, 1, 2)], True, 255, 2)

    res = detect_quad_candidates(edge_map)
    assert res.success is True
    assert any(compute_convex_quad_iou(c.corners, outer) > 0.93 for c in res.candidates)
    assert any(compute_convex_quad_iou(c.corners, inner) > 0.93 for c in res.candidates)

    # Nested high-IoU (>= 0.96) candidates with small pixel separation (8 px inset on 1000x800)
    big_outer = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 800.0], [0.0, 800.0]])
    big_inner = np.array([[8.0, 8.0], [992.0, 8.0], [992.0, 792.0], [8.0, 792.0]])
    assert compute_convex_quad_iou(big_outer, big_inner) >= 0.96
    c_outer = QuadCandidate(corners=big_outer, source="contour_raw", area=800000.0, rectangularity=1.0)
    c_inner = QuadCandidate(corners=big_inner, source="contour_raw", area=771456.0, rectangularity=1.0)
    kept = deduplicate_candidates([c_outer, c_inner])
    assert len(kept) == 2

    # True near-identical multi-epsilon duplicate collapses to one candidate
    c_dup = QuadCandidate(
        corners=big_outer + np.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0], [1.0, 1.0]]),
        source="contour_hull",
        area=798200.0,
        rectangularity=0.999,
    )
    collapsed = deduplicate_candidates([c_outer, c_dup])
    assert len(collapsed) == 1
    assert collapsed[0].source == "contour_raw"


@pytest.mark.unit
def test_small_and_large_area_ratio_bounds():
    """Verify 4% and 85% documents pass while <2% speckles and >99% borders are filtered."""
    # ~4.2% area document in 400x300 (area = 5040 / 120000 = 0.042)
    small_doc = np.array([[25, 25], [97, 25], [97, 95], [25, 95]], dtype=np.float64)
    res_small = detect_quad_candidates(_draw_quad_edges((300, 400), small_doc))
    assert res_small.success is True

    # ~84% area document
    large_doc = np.array([[18, 12], [382, 12], [382, 288], [18, 288]], dtype=np.float64)
    res_large = detect_quad_candidates(_draw_quad_edges((300, 400), large_doc))
    assert res_large.success is True

    # < 1.5% speckle noise (40x40 = 1600 / 120000 = 0.0133)
    tiny = np.array([[50, 50], [90, 50], [90, 90], [50, 90]], dtype=np.float64)
    res_tiny = detect_quad_candidates(_draw_quad_edges((300, 400), tiny), hough_trigger="never")
    assert res_tiny.success is False
    assert res_tiny.rejection_counts["below_min_contour_area"] >= 1

    # > 98.2% full-frame artifact (1px outline avoids shrinking inner hole below 0.98)
    full_frame = np.array([[0, 0], [399, 0], [399, 299], [0, 299]], dtype=np.float64)
    res_full = detect_quad_candidates(
        _draw_quad_edges((300, 400), full_frame, thickness=1),
        hough_trigger="never",
    )
    assert res_full.success is False
    assert res_full.rejection_counts["area_ratio_out_of_range"] >= 1


@pytest.mark.unit
def test_simplify_polygon_to_quad_valid_and_rejected_cases():
    """Verify collinear/chamfered simplification works and invalid/ambiguous shapes fail."""
    # 6-gon with two nearly-collinear intermediate vertices on top & right edges
    collinear_6gon = np.array(
        [[20.0, 20.0], [110.0, 19.0], [220.0, 20.0], [221.0, 100.0], [220.0, 180.0], [20.0, 180.0]]
    )
    q_col = simplify_polygon_to_quad(collinear_6gon)
    assert q_col is not None and q_col.shape == (4, 2)
    expected_rect = np.array([[20.0, 20.0], [220.0, 20.0], [220.0, 180.0], [20.0, 180.0]])
    assert compute_convex_quad_iou(q_col, expected_rect) > 0.97

    # 5-gon with chamfered top-right corner recovers sharp corner (220, 20)
    chamfered_5gon = np.array(
        [[20.0, 20.0], [200.0, 20.0], [220.0, 40.0], [220.0, 180.0], [20.0, 180.0]]
    )
    q_chamf = simplify_polygon_to_quad(chamfered_5gon)
    assert q_chamf is not None and q_chamf.shape == (4, 2)
    assert compute_convex_quad_iou(q_chamf, expected_rect) > 0.98

    # Regular hexagon is ambiguous -> must reject (None)
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    hexagon = np.column_stack([150.0 + 80.0 * np.cos(angles), 150.0 + 80.0 * np.sin(angles)])
    assert simplify_polygon_to_quad(hexagon) is None

    # 5-pointed star (pentagram): all 5 points lie on convex hull & turning signs match, but self-intersects!
    star_idx = [0, 2, 4, 1, 3]
    pent_angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    pent = np.column_stack([150.0 + 80.0 * np.cos(pent_angles), 150.0 + 80.0 * np.sin(pent_angles)])
    pentagram = pent[star_idx]
    assert simplify_polygon_to_quad(pentagram) is None

    # Non-hull interior vertex (concave 5-gon) -> reject
    concave_5 = np.array([[20.0, 20.0], [220.0, 20.0], [140.0, 100.0], [220.0, 180.0], [20.0, 180.0]])
    assert simplify_polygon_to_quad(concave_5) is None

    # Duplicate vertices and degenerate area -> reject
    dup_5 = np.array([[20.0, 20.0], [20.0, 20.0], [220.0, 20.0], [220.0, 180.0], [20.0, 180.0]])
    assert simplify_polygon_to_quad(dup_5) is None

    # Distorted/runaway extrapolation (> 0.25 * min(L_a, L_b)) -> reject
    runaway_5 = np.array([[20.0, 20.0], [180.0, 20.0], [230.0, 75.0], [240.0, 180.0], [20.0, 180.0]])
    # Shallow 5-gon where top-right bevel creates large corner extrapolation / near-comparable 5th edge
    assert simplify_polygon_to_quad(runaway_5, max_extrapolation_ratio=0.05) is None

    # Foreshortened 5-gon where 4 longest edges skip a short side -> turning-sum/perimeter gate rejects
    foreshortened_5 = np.array(
        [[20.0, 20.0], [120.0, 10.0], [220.0, 20.0], [210.0, 200.0], [180.0, 200.0]]
    )
    assert simplify_polygon_to_quad(foreshortened_5) is None


@pytest.mark.unit
def test_pre_canonicalization_bowtie_and_geometry_rejection():
    """Verify bowties, darts, non-finite inputs, and short/acute quads are rejected safely."""
    bowtie = np.array([[40.0, 40.0], [200.0, 180.0], [200.0, 40.0], [40.0, 180.0]])

    # Standalone order_quad_cyclic rejects bowties by default
    with pytest.raises(GeometryError, match="bowtie|self-intersecting|concave"):
        order_quad_cyclic(bowtie)

    # Unordered explicit mode allows 4 hull corners, still rejects <4 hull corners and duplicates
    ordered_from_unordered = order_quad_cyclic(bowtie, validate_input_order=False)
    assert ordered_from_unordered.shape == (4, 2)

    dart = np.array([[40.0, 40.0], [200.0, 40.0], [110.0, 85.0], [40.0, 180.0]])
    with pytest.raises(GeometryError, match="convex-hull"):
        order_quad_cyclic(dart, validate_input_order=False)
    with pytest.raises(GeometryError, match="non-finite"):
        order_quad_cyclic(np.array([[np.nan, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]))
    with pytest.raises(GeometryError, match="duplicate"):
        order_quad_cyclic(np.array([[0.0, 0.0], [0.0, 0.0], [100.0, 100.0], [0.0, 100.0]]))

    # validate_quad_geometry with preserve_input_order=True rejects bowtie cleanly
    res, reason = validate_quad_geometry(bowtie, working_shape=(240, 300), preserve_input_order=True)
    assert res is None
    assert reason == "non_convex_or_self_intersecting"

    # Acute sliver (< 25 deg) rejected
    sliver = np.array([[40.0, 120.0], [220.0, 100.0], [260.0, 120.0], [220.0, 132.0]])
    res_sliver, reason_sliver = validate_quad_geometry(sliver, working_shape=(240, 300))
    assert res_sliver is None
    assert reason_sliver in {"angle_out_of_range", "area_ratio_out_of_range"}

    # Short edge (< 20 px) rejected
    short_edge = np.array([[40.0, 40.0], [180.0, 40.0], [180.0, 52.0], [40.0, 180.0]])
    res_short, reason_short = validate_quad_geometry(short_edge, working_shape=(240, 300))
    assert res_short is None
    assert reason_short == "edge_too_short"


@pytest.mark.unit
def test_boundary_touch_vs_positive_clipping_diagnostics():
    """Verify clean boundary touches, opposing-edge ambiguity, and positive clipping."""
    # Clean 1-edge touch on left border
    left_touch = np.array([[0.0, 40.0], [160.0, 40.0], [160.0, 200.0], [0.0, 200.0]])
    a1, _ = validate_quad_geometry(left_touch, working_shape=(260, 300))
    assert a1 is not None
    assert a1.touches_boundary is True
    assert a1.touching_edges == ("left",)
    assert a1.is_clipped is False

    # Tightly framed opposing-edge touch (left + right): NOT automatically clipped!
    opposing_touch = np.array([[0.0, 40.0], [299.0, 40.0], [299.0, 220.0], [0.0, 220.0]])
    a2, _ = validate_quad_geometry(opposing_touch, working_shape=(260, 300))
    assert a2 is not None
    assert a2.touches_boundary is True
    assert set(a2.touching_edges) == {"left", "right"}
    assert a2.is_clipped is False
    assert any("ambiguous boundary contact" in note for note in a2.boundary_notes)

    # Positive clipping evidence via boundary-chord contour on padded border
    bgr = np.full((220, 260, 3), 30, dtype=np.uint8)
    cropped_poly = np.array([[52, 0], [210, 0], [230, 180], [20, 180], [36, 14]], dtype=np.int32)
    cv2.fillConvexPoly(bgr, cropped_poly, (235, 235, 235))
    meta = ImageMetadata(source_name="cropped.png", width=260, height=220)
    frame = preprocess_frame(bgr, meta, border_padding_px=16)
    edges = cv2.Canny(frame.blurred, 50, 150)

    res = detect_quad_candidates(edges, frame=frame)
    assert res.success is True
    assert any(c.touches_boundary and c.is_clipped for c in res.candidates)


@pytest.mark.unit
def test_same_contour_approximations_do_not_share_clipping_evidence():
    """Regression: multiple candidates from one contour must not inherit clipping from another approximation."""
    shape = (220, 260)
    poly = np.array([[52, 0], [210, 0], [230, 180], [20, 180], [36, 14]], dtype=np.int32)
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(canvas, [poly.reshape(-1, 1, 2)], isClosed=True, color=255, thickness=1)

    res = detect_quad_candidates(
        canvas,
        epsilon_factors=[0.015, 0.06],
        retrieval_mode="RETR_EXTERNAL",
        enable_hull_approx=False,
        hough_trigger="never",
    )
    assert res.contour_count == 1
    assert res.success is True
    by_source = {c.source: c for c in res.candidates}
    assert "contour_simplified" in by_source
    assert "contour_raw" in by_source
    assert by_source["contour_simplified"].is_clipped is True
    assert by_source["contour_raw"].is_clipped is False
    assert by_source["contour_raw"].touches_boundary is True


@pytest.mark.unit
def test_deduplicate_candidates_consolidates_clipping_and_isolates_nested():
    """Regression: equivalent duplicate consolidation preserves clipping without leaking to nested quads."""
    raw_corners = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 800.0], [0.0, 800.0]])
    # Equivalent simplified quad within <= 4 px corner distance, IoU >= 0.99, rel area diff < 0.01
    simp_corners = np.array([[2.0, 0.0], [1000.0, 1.0], [999.0, 800.0], [0.0, 798.0]])
    # Distinct nested quad (10 px inset; IoU > 0.95, corner separation ~14.1 px > 6.0 px)
    nested_corners = np.array([[10.0, 10.0], [990.0, 10.0], [990.0, 790.0], [10.0, 790.0]])

    raw_area = 800000.0
    simp_area = float(abs(cv2.contourArea(simp_corners.astype(np.float32))))
    nested_area = 980.0 * 780.0

    # Confirm all 3 deduplication conditions hold between raw and simplified
    assert compute_quad_cyclic_alignment_distance(raw_corners, simp_corners) <= 6.0
    assert compute_convex_quad_iou(raw_corners, simp_corners) >= 0.92
    assert abs(raw_area - simp_area) / max(raw_area, simp_area) <= 0.05

    c_raw = QuadCandidate(
        corners=raw_corners,
        source="contour_raw",
        area=raw_area,
        area_ratio=0.80,
        rectangularity=1.0,
        touches_boundary=True,
        touching_edges=("top",),
        is_clipped=False,
        reasons=[
            "extracted via raw contour multi-epsilon approximation",
            "touches frame boundary on top; no positive clipping evidence detected",
        ],
    )
    c_simp = QuadCandidate(
        corners=simp_corners,
        source="contour_simplified",
        area=simp_area,
        area_ratio=simp_area / 1000000.0,
        rectangularity=0.998,
        touches_boundary=True,
        touching_edges=("top", "left"),
        is_clipped=True,
        reasons=[
            "simplified from 5-8 vertex convex polygon",
            "positive clipping evidence: boundary chord truncates corner outside frame (touching_edges: top, left)",
        ],
    )
    c_nested = QuadCandidate(
        corners=nested_corners,
        source="contour_raw",
        area=nested_area,
        area_ratio=nested_area / 1000000.0,
        rectangularity=1.0,
        touches_boundary=False,
        touching_edges=(),
        is_clipped=False,
        reasons=["extracted via raw contour multi-epsilon approximation"],
    )

    deduped = deduplicate_candidates([c_raw, c_simp, c_nested])
    assert len(deduped) == 2

    outer_kept = next(c for c in deduped if c.area == raw_area)
    nested_kept = next(c for c in deduped if c.area == nested_area)

    assert outer_kept.source == "contour_raw"
    assert outer_kept.is_clipped is True
    assert outer_kept.touches_boundary is True
    assert outer_kept.touching_edges == ("top", "left")
    assert any("positive clipping evidence" in r for r in outer_kept.reasons)
    assert all("no positive clipping evidence detected" not in r for r in outer_kept.reasons)

    assert nested_kept.is_clipped is False
    assert nested_kept.touches_boundary is False
    assert nested_kept.touching_edges == ()
    assert all("clipping" not in r.lower() for r in nested_kept.reasons)


@pytest.mark.unit
def test_no_document_failure_handling_and_rejection_counts():
    """Verify empty/noisy maps return structured failure or raise DetectionFailedError."""
    blank = np.zeros((240, 320), dtype=np.uint8)
    res_blank = detect_quad_candidates(blank)
    assert res_blank.success is False
    assert res_blank.candidates == []
    assert isinstance(res_blank.rejection_counts, dict)
    assert any("no valid quadrilateral" in r for r in res_blank.reasons)

    with pytest.raises(DetectionFailedError) as exc_info:
        detect_quad_candidates(blank, raise_on_empty=True)
    assert "rejection_counts" in exc_info.value.context

    # Parallel clutter stripes produce 0 quads
    stripes = np.zeros((240, 320), dtype=np.uint8)
    for y in range(20, 220, 12):
        cv2.line(stripes, (20, y), (300, y), 255, 1)
    res_stripes = detect_quad_candidates(stripes)
    assert res_stripes.success is False


@pytest.mark.unit
def test_hough_fallback_modulo180_tie_breaking_and_diagonal_rejection():
    """Verify Hough fallback recovers broken quads, breaks ties deterministically, and rejects 45-deg clutter."""
    gt = np.array([[60, 50], [280, 50], [280, 210], [60, 210]], dtype=np.float64)
    broken = _draw_dashed_quad_edges((260, 340), gt, dash_len=20, gap_len=16, thickness=2)

    # Verify contour extraction alone fails on wide gaps
    contour_only = extract_contour_candidates(broken)
    assert len(contour_only) == 0

    # Hough fallback recovers the document
    res = detect_quad_candidates(broken)
    assert res.success is True
    assert res.hough_used is True
    assert any(c.source == "hough_lines" and compute_convex_quad_iou(c.corners, gt) > 0.90 for c in res.candidates)

    # hough_trigger="never" and config enabled=False skip Hough
    res_never = detect_quad_candidates(broken, hough_trigger="never")
    assert res_never.hough_used is False
    assert res_never.success is False

    cfg_no_hough = deepcopy(load_config())
    cfg_no_hough["detection"]["hough_fallback"]["enabled"] = False
    res_disabled = detect_quad_candidates(broken, config=cfg_no_hough)
    assert res_disabled.hough_used is False
    assert res_disabled.success is False

    # hough_trigger="always" executes Hough even when contours already exist
    solid = _draw_quad_edges((260, 340), gt, thickness=2)
    res_always = detect_quad_candidates(solid, hough_trigger="always")
    assert res_always.hough_used is True
    assert res_always.success is True

    # Modulo-180 clustering merges segments at ~1 deg and ~179 deg seamlessly
    segs_wrap = np.array(
        [
            [20, 40, 220, 42],   # ~0.57 deg
            [20, 43, 220, 40],   # ~179.14 deg
            [20, 200, 220, 200],
            [30, 30, 30, 210],
            [210, 30, 210, 210],
        ],
        dtype=np.float64,
    )
    fam_a, fam_b = cluster_dominant_lines(segs_wrap, working_shape=(240, 240))
    assert len(fam_a) == 2 and len(fam_b) == 2

    # Deterministic tie-breaking on exact square regardless of segment order
    square_segs = np.array(
        [
            [40, 40, 180, 40],
            [40, 180, 180, 180],
            [40, 40, 40, 180],
            [180, 40, 180, 180],
        ],
        dtype=np.float64,
    )
    f1_a, f1_b = cluster_dominant_lines(square_segs, working_shape=(220, 220))
    f2_a, f2_b = cluster_dominant_lines(square_segs[::-1], working_shape=(220, 220))
    assert f1_a == f2_a and f1_b == f2_b

    # 45-degree diagonal clutter rejected when orthogonal_tolerance_deg=25.0
    diag_segs = np.array(
        [
            [20, 40, 220, 40],
            [20, 200, 220, 200],
            [40, 20, 180, 160],   # 45 deg
            [120, 20, 260, 160],  # 45 deg
        ],
        dtype=np.float64,
    )
    da, db = cluster_dominant_lines(
        diag_segs, working_shape=(240, 280), orthogonal_tolerance_deg=25.0
    )
    assert da == [] or db == []


@pytest.mark.unit
def test_input_immutability_readonly_non_contiguous_and_coordinate_mapping():
    """Verify read-only/non-contiguous edge maps, public PreprocessedFrame mapping, and errors."""
    full_bgr = np.full((600, 800, 3), 30, dtype=np.uint8)
    # Document at working coordinates (after 0.5x downscale to 400x300): [50:170, 80:260]
    full_bgr[100:340, 160:520] = (235, 235, 235)
    meta = ImageMetadata(source_name="doc.png", width=800, height=600)
    frame = preprocess_frame(full_bgr, meta, max_dimension=400, border_padding_px=16)

    padded_edges = cv2.Canny(frame.blurred, 50, 150)
    readonly_edges = padded_edges.copy()
    readonly_edges.setflags(write=False)
    snapshot = readonly_edges.copy()

    artifacts = PipelineArtifacts(preprocessed=frame)
    res = detect_quad_candidates(readonly_edges, frame=frame, artifacts=artifacts)
    assert res.success is True
    assert np.array_equal(readonly_edges, snapshot)
    assert artifacts.contour_overlay is not None
    assert artifacts.contour_overlay.shape == frame.working_bgr.shape
    assert "detection_candidates" in artifacts.stage_timings_ms

    # Map working-frame candidate corners back to full-res using public PreprocessedFrame mapper
    best_cand = max(res.candidates, key=lambda c: c.area)
    full_corners = frame.map_working_to_full_res(best_cand.corners, clip=True)
    gt_full = np.array([[160, 100], [520, 100], [520, 340], [160, 340]], dtype=np.float64)
    assert compute_convex_quad_iou(full_corners, gt_full) > 0.94

    # Non-contiguous strided binary edge map
    gt_strided = np.array([[30, 25], [140, 25], [140, 120], [30, 120]], dtype=np.float64)
    big = np.zeros((300, 360), dtype=np.uint8)
    big_edges = _draw_quad_edges((150, 180), gt_strided, thickness=2)
    big[::2, ::2] = big_edges
    strided_view = big[::2, ::2]
    assert not strided_view.flags["C_CONTIGUOUS"]
    strided_res = detect_quad_candidates(strided_view)
    assert strided_res.success is True

    # Invalid inputs and PreprocessedFrame public-contract errors
    with pytest.raises(InvalidImageError):
        validate_binary_edge_map(np.full((40, 40), 128, dtype=np.uint8))
    with pytest.raises(InvalidImageError):
        validate_binary_edge_map(np.zeros((40, 40), dtype=np.uint8), frame=frame)

    bad_scale_frame = PreprocessedFrame(
        full_res_bgr=frame.full_res_bgr,
        working_bgr=frame.working_bgr,
        padded_bgr=frame.padded_bgr,
        gray=frame.gray,
        metadata=meta,
        scale_x=0.0,
        scale_y=frame.scale_y,
        padding_px=frame.padding_px,
    )
    with pytest.raises(GeometryError):
        validate_binary_edge_map(padded_edges, frame=bad_scale_frame)

    bad_cfg = deepcopy(load_config())
    bad_cfg["detection"]["retrieval_mode"] = "INVALID_MODE"
    with pytest.raises(ConfigurationError):
        detect_quad_candidates(padded_edges, frame=frame, config=bad_cfg)
