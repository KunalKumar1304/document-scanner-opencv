"""Unit tests for Phase 5 candidate scoring, ranking, and confidence estimation."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.detection import (
    ConfidenceAssessment,
    EdgeSupportDetails,
    analyze_edge_support,
    build_manual_inset_quad,
    compute_angle_orthogonality_score,
    compute_area_prior_score,
    compute_contrast_score,
    compute_edge_support,
    compute_rectangularity_score,
    detect_document,
    estimate_confidence,
    rank_and_select_document,
    rank_candidates,
    score_candidate,
    validate_quad_geometry,
)
from src.detection.scoring import _resolve_working_image
from src.preprocessing import preprocess_frame
from src.utils.config import load_config
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
    InvalidImageError,
)
from src.utils.types import (
    DetectionResult,
    ImageMetadata,
    PipelineArtifacts,
    PreprocessedFrame,
    QuadCandidate,
)

_EXPECTED_BREAKDOWN_KEYS = {
    "edge_support",
    "rectangularity",
    "contrast",
    "angle_orthogonality",
    "area_prior",
}


def _draw_quad_edges(shape: tuple[int, int], pts: np.ndarray, *, thickness: int = 2) -> np.ndarray:
    """Render a closed binary {0, 255} quadrilateral outline onto a blank canvas."""
    canvas = np.zeros(shape, dtype=np.uint8)
    poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [poly], isClosed=True, color=255, thickness=thickness)
    return canvas


def _draw_open_edges(
    shape: tuple[int, int],
    pts: np.ndarray,
    *,
    omit_edge_indices: tuple[int, ...] = (),
    thickness: int = 2,
) -> np.ndarray:
    """Render only selected edges (0..3) of a quadrilateral onto a binary edge map."""
    canvas = np.zeros(shape, dtype=np.uint8)
    for idx in range(4):
        if idx in omit_edge_indices:
            continue
        p0 = tuple(np.round(pts[idx]).astype(int))
        p1 = tuple(np.round(pts[(idx + 1) % 4]).astype(int))
        cv2.line(canvas, p0, p1, 255, thickness=thickness)
    return canvas


def _make_filled_doc_bgr(
    shape: tuple[int, int],
    pts: np.ndarray,
    *,
    bg_color: tuple[int, int, int] = (35, 35, 35),
    doc_color: tuple[int, int, int] = (235, 235, 235),
) -> np.ndarray:
    """Create a synthetic working BGR image containing a filled quadrilateral document."""
    img = np.full((shape[0], shape[1], 3), bg_color, dtype=np.uint8)
    poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillConvexPoly(img, poly, doc_color)
    return img


def _make_candidate(
    pts: np.ndarray,
    working_shape: tuple[int, int],
    *,
    source: str = "contour_raw",
    is_clipped: bool = False,
) -> QuadCandidate:
    """Build a validated QuadCandidate in working-frame space."""
    analysis, rej = validate_quad_geometry(
        pts,
        working_shape=working_shape,
        padding_px=0,
        preserve_input_order=False,
        has_cropped_corner_signature=is_clipped,
    )
    assert analysis is not None, f"Test fixture quad invalid: {rej}"
    return QuadCandidate(
        corners=analysis.corners_working,
        source=source,
        area=analysis.area,
        area_ratio=analysis.area_ratio,
        rectangularity=analysis.rectangularity,
        touches_boundary=analysis.touches_boundary,
        touching_edges=analysis.touching_edges,
        is_clipped=analysis.is_clipped,
        reasons=["test_fixture"],
    )


@pytest.mark.unit
def test_individual_scoring_features_and_breakdown_mapping():
    """Verify all 5 features lie in [0, 1] and map linearly via config weights."""
    work_shape = (300, 400)
    pts = np.array([[80, 60], [320, 60], [320, 240], [80, 240]], dtype=np.float64)
    edge_map = _draw_quad_edges(work_shape, pts, thickness=2)
    bgr = _make_filled_doc_bgr(work_shape, pts)
    cand = _make_candidate(pts, work_shape)

    es = compute_edge_support(pts, edge_map, working_image=bgr)
    rect = compute_rectangularity_score(pts)
    con = compute_contrast_score(pts, bgr)
    ang = compute_angle_orthogonality_score(pts)
    area_p = compute_area_prior_score(cand.area_ratio)

    for val in (es, rect, con, ang, area_p):
        assert isinstance(val, float)
        assert 0.0 <= val <= 1.0
    assert es > 0.95
    assert rect > 0.98
    assert con > 0.95
    assert ang > 0.99
    assert area_p == pytest.approx(1.0)

    scored = score_candidate(cand, edge_map, bgr)
    assert set(scored.feature_breakdown.keys()) == _EXPECTED_BREAKDOWN_KEYS
    assert scored.feature_breakdown["edge_support"] == pytest.approx(scored.edge_support)
    assert scored.feature_breakdown["rectangularity"] == pytest.approx(scored.rectangularity)
    assert scored.feature_breakdown["contrast"] == pytest.approx(scored.contrast_score)
    assert scored.feature_breakdown["angle_orthogonality"] == pytest.approx(scored.angle_score)
    assert scored.feature_breakdown["area_prior"] == pytest.approx(scored.area_prior_score)

    weights = load_config(validate=True)["detection"]["scoring"]["weights"]
    expected_total = sum(weights[k] * scored.feature_breakdown[k] for k in weights)
    assert scored.total_score == pytest.approx(expected_total, abs=1e-9)
    assert scored.total_score > 0.95


@pytest.mark.unit
def test_contrast_score_isoluminant_and_zero_contrast():
    """Verify BGR normal-strip contrast handles isoluminant sheets and zero contrast."""
    work_shape = (240, 320)
    pts = np.array([[150, 25], [295, 25], [295, 130], [150, 130]], dtype=np.float64)
    iso_bgr = _make_filled_doc_bgr(
        work_shape, pts, bg_color=(128, 128, 128), doc_color=(255, 90, 154)
    )
    uniform_bgr = np.full((240, 320, 3), 128, dtype=np.uint8)

    assert compute_contrast_score(pts, iso_bgr) > 0.95
    assert compute_contrast_score(pts, uniform_bgr) == pytest.approx(0.0)


@pytest.mark.unit
def test_area_prior_eliminates_largest_contour_bias():
    """Verify ideal_area_ratio_range [0.08, 0.85] forms a flat 1.0 plateau."""
    assert compute_area_prior_score(0.08) == pytest.approx(1.0)
    assert compute_area_prior_score(0.12) == pytest.approx(1.0)
    assert compute_area_prior_score(0.50) == pytest.approx(1.0)
    assert compute_area_prior_score(0.85) == pytest.approx(1.0)
    assert compute_area_prior_score(0.03) == pytest.approx(0.35)
    assert compute_area_prior_score(0.05) < 1.0
    assert compute_area_prior_score(0.95) < 1.0


@pytest.mark.unit
def test_boundary_aware_edge_support_distinguishes_visible_vs_boundary_evidence():
    """Verify visible missing edges penalize score while unavailable boundary edges do not."""
    work_shape = (300, 400)

    # 1. Incomplete 3-sided U-shape completely inside frame -> visible_missing penalized
    pts_inside = np.array([[80, 60], [320, 60], [320, 240], [80, 240]], dtype=np.float64)
    u_edges = _draw_open_edges(work_shape, pts_inside, omit_edge_indices=(2,))
    u_details = analyze_edge_support(pts_inside, u_edges)
    assert isinstance(u_details, EdgeSupportDetails)
    assert u_details.edge_classifications[2] == "visible_missing"
    assert 2 in u_details.weak_or_missing_visible_edges
    assert u_details.score < 0.60

    # 2. Unpadded (padding_px=0) single-edge touching doc with no edge pixels on top border
    pts_top = np.array([[80, 0], [320, 0], [320, 180], [80, 180]], dtype=np.float64)
    top_unpadded_edges = _draw_open_edges(work_shape, pts_top, omit_edge_indices=(0,))
    top_details = analyze_edge_support(pts_top, top_unpadded_edges, padding_px=0)
    assert "top" in top_details.boundary_coincident_edges
    assert "top" in top_details.unavailable_boundary_edges
    assert top_details.edge_classifications[0] == "boundary_unavailable"
    assert top_details.score > 0.95

    # 3. 2-sided L-shape touching top border (top unavailable, bottom visible_missing) -> penalized!
    l_edges = _draw_open_edges(work_shape, pts_top, omit_edge_indices=(0, 2))
    l_details = analyze_edge_support(pts_top, l_edges, padding_px=0)
    assert "top" in l_details.unavailable_boundary_edges
    assert 2 in l_details.weak_or_missing_visible_edges
    assert l_details.score < 0.55

    # 4. Padded bright document with missing border edge is NOT blindly treated as unavailable
    bright_bgr = _make_filled_doc_bgr(work_shape, pts_top, bg_color=(40, 40, 40), doc_color=(230, 230, 230))
    meta = ImageMetadata(source_name="bright_top.png", width=400, height=300)
    frame = preprocess_frame(bright_bgr, meta, border_padding_px=16, border_padding_mode="constant")
    # Artificially erase top seam edge in padded edge map
    padded_edges = np.zeros(frame.padded_shape, dtype=np.uint8)
    shifted = pts_top + frame.padding_px
    for idx in (1, 2, 3):
        p0 = tuple(np.round(shifted[idx]).astype(int))
        p1 = tuple(np.round(shifted[(idx + 1) % 4]).astype(int))
        cv2.line(padded_edges, p0, p1, 255, thickness=2)
    padded_details = analyze_edge_support(
        pts_top, padded_edges, frame=frame, working_image=frame.working_bgr
    )
    assert "top" in padded_details.boundary_coincident_edges
    assert padded_details.edge_classifications[0] == "boundary_weak_or_missing"
    assert "top" not in padded_details.unavailable_boundary_edges
    assert padded_details.score < 0.60


@pytest.mark.unit
def test_small_corner_document_beats_large_background_distractor():
    """Verify ranking picks a crisp small corner document over a huge weak distractor."""
    work_shape = (300, 400)
    corner_pts = np.array([[18, 18], [148, 18], [148, 128], [18, 128]], dtype=np.float64)
    distractor_pts = np.array([[25, 25], [385, 25], [385, 280], [25, 280]], dtype=np.float64)

    bgr = _make_filled_doc_bgr(work_shape, corner_pts, bg_color=(70, 70, 70), doc_color=(240, 240, 240))
    # Give distractor a very subtle intensity step & broken edge so it shouldn't beat the corner doc
    edge_map = _draw_quad_edges(work_shape, corner_pts, thickness=2)
    # Add partial broken edges for distractor (only 2 edges drawn)
    cv2.line(edge_map, (25, 280), (385, 280), 255, thickness=2)
    cv2.line(edge_map, (385, 25), (385, 280), 255, thickness=2)

    corner_cand = _make_candidate(corner_pts, work_shape)
    distractor_cand = _make_candidate(distractor_pts, work_shape)
    assert distractor_cand.area > corner_cand.area * 5.0

    res = rank_and_select_document([distractor_cand, corner_cand], edge_map, bgr)
    assert res.success is True
    assert res.is_confident is True
    assert res.selected_candidate is not None
    assert np.allclose(res.selected_candidate.corners, corner_cand.corners)


@pytest.mark.unit
@pytest.mark.parametrize(
    "edge_name,pts",
    [
        ("top", np.array([[100, 0], [280, 0], [280, 160], [100, 160]], dtype=np.float64)),
        ("right", np.array([[240, 60], [399, 60], [399, 240], [240, 240]], dtype=np.float64)),
        ("bottom", np.array([[100, 140], [280, 140], [280, 299], [100, 299]], dtype=np.float64)),
        ("left", np.array([[0, 60], [160, 60], [160, 240], [0, 240]], dtype=np.float64)),
    ],
)
def test_single_edge_boundary_contact_each_border(edge_name: str, pts: np.ndarray):
    """Verify documents touching any single border cleanly incur zero penalty."""
    work_shape = (300, 400)
    bgr = _make_filled_doc_bgr(work_shape, pts, bg_color=(40, 40, 40), doc_color=(235, 235, 235))
    meta = ImageMetadata(source_name=f"single_{edge_name}.png", width=400, height=300)
    frame = preprocess_frame(bgr, meta, border_padding_px=16, border_padding_mode="constant")

    # Realistic edge map with full document perimeter on padded frame
    edge_map = np.zeros(frame.padded_shape, dtype=np.uint8)
    shifted = np.round(pts + frame.padding_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(edge_map, [shifted], isClosed=True, color=255, thickness=2)

    cand = _make_candidate(pts, work_shape)
    res = rank_and_select_document([cand], edge_map, frame=frame)
    assert res.success is True
    assert res.touches_boundary is True
    assert res.selected_candidate is not None
    assert res.selected_candidate.touching_edges == (edge_name,)
    assert res.is_clipped is False
    assert res.is_confident is True
    assert res.needs_manual_review is False
    assert any("no penalty applied" in r for r in res.reasons)


@pytest.mark.unit
@pytest.mark.parametrize(
    "expected_edges,pts",
    [
        (("top", "left"), np.array([[0, 0], [180, 0], [180, 160], [0, 160]], dtype=np.float64)),
        (("top", "right"), np.array([[220, 0], [399, 0], [399, 160], [220, 160]], dtype=np.float64)),
        (("right", "bottom"), np.array([[220, 140], [399, 140], [399, 299], [220, 299]], dtype=np.float64)),
        (("bottom", "left"), np.array([[0, 140], [180, 140], [180, 299], [0, 299]], dtype=np.float64)),
    ],
)
def test_adjacent_edge_boundary_contact_preserved(expected_edges: tuple[str, ...], pts: np.ndarray):
    """Verify documents touching two adjacent borders incur zero penalty and remain solvable."""
    work_shape = (300, 400)
    bgr = _make_filled_doc_bgr(work_shape, pts, bg_color=(40, 40, 40), doc_color=(235, 235, 235))
    meta = ImageMetadata(source_name="adjacent.png", width=400, height=300)
    frame = preprocess_frame(bgr, meta, border_padding_px=16, border_padding_mode="constant")

    edge_map = np.zeros(frame.padded_shape, dtype=np.uint8)
    shifted = np.round(pts + frame.padding_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(edge_map, [shifted], isClosed=True, color=255, thickness=2)

    cand = _make_candidate(pts, work_shape)
    res = rank_and_select_document([cand], edge_map, frame=frame)
    assert res.success is True
    assert res.touches_boundary is True
    assert res.selected_candidate is not None
    assert res.selected_candidate.touching_edges == expected_edges
    assert res.is_clipped is False
    assert res.is_confident is True
    assert res.needs_manual_review is False


@pytest.mark.unit
@pytest.mark.parametrize(
    "expected_edges,pts",
    [
        (("right", "left"), np.array([[0, 60], [399, 60], [399, 240], [0, 240]], dtype=np.float64)),
        (("top", "bottom"), np.array([[80, 0], [320, 0], [320, 299], [80, 299]], dtype=np.float64)),
        (("top", "right", "left"), np.array([[0, 0], [399, 0], [399, 210], [0, 210]], dtype=np.float64)),
        (("top", "right", "bottom", "left"), np.array([[3, 3], [396, 3], [396, 296], [3, 296]], dtype=np.float64)),
    ],
)
def test_opposing_three_and_four_edge_boundary_contact_forces_review(
    expected_edges: tuple[str, ...], pts: np.ndarray
):
    """Verify opposing, 3-edge, and 4-edge contacts apply penalty and require manual review."""
    work_shape = (300, 400)
    bgr = _make_filled_doc_bgr(work_shape, pts, bg_color=(40, 40, 40), doc_color=(235, 235, 235))
    edge_map = _draw_quad_edges(work_shape, pts, thickness=2)
    cand = _make_candidate(pts, work_shape)

    res = rank_and_select_document([cand], edge_map, bgr)
    assert res.success is True
    assert res.touches_boundary is True
    assert res.selected_candidate is not None
    assert res.selected_candidate.touching_edges == expected_edges
    assert res.is_clipped is False
    assert res.is_confident is False
    assert res.needs_manual_review is True
    assert any("ambiguous boundary contact" in r for r in res.reasons)


@pytest.mark.unit
def test_full_frame_border_artifact_cannot_be_confident_while_large_doc_is_preserved():
    """Verify near-full-frame border artifacts cannot get is_confident=True, without rejecting large docs."""
    work_shape = (300, 400)

    # 1. Near-full-frame border artifact (inset 2 px inside tolerance=4 px) with strong border edges
    artifact_pts = np.array([[2, 2], [397, 2], [397, 297], [2, 297]], dtype=np.float64)
    # Bright whole image with constant zero padding produces strong edges all around frame perimeter
    artifact_bgr = np.full((300, 400, 3), 230, dtype=np.uint8)
    meta = ImageMetadata(source_name="artifact.png", width=400, height=300)
    frame_art = preprocess_frame(artifact_bgr, meta, border_padding_px=16, border_padding_mode="constant")
    edge_art = np.zeros(frame_art.padded_shape, dtype=np.uint8)
    shifted_art = np.round(artifact_pts + frame_art.padding_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(edge_art, [shifted_art], isClosed=True, color=255, thickness=2)

    artifact_cand = _make_candidate(artifact_pts, work_shape)
    res_art = rank_and_select_document([artifact_cand], edge_art, frame=frame_art)
    assert res_art.selected_candidate is not None
    assert res_art.selected_candidate.edge_support > 0.90
    assert res_art.selected_candidate.touching_edges == ("top", "right", "bottom", "left")
    assert res_art.is_confident is False
    assert res_art.needs_manual_review is True

    # 2. Legitimate large document (~82% of frame area, clearly separated from borders) -> accepted!
    large_pts = np.array([[20, 15], [380, 15], [380, 285], [20, 285]], dtype=np.float64)
    large_bgr = _make_filled_doc_bgr(work_shape, large_pts, bg_color=(35, 35, 35), doc_color=(235, 235, 235))
    edge_large = _draw_quad_edges(work_shape, large_pts, thickness=2)
    large_cand = _make_candidate(large_pts, work_shape)
    assert 0.75 < large_cand.area_ratio <= 0.85

    res_large = rank_and_select_document([large_cand], edge_large, large_bgr)
    assert res_large.success is True
    assert res_large.is_confident is True
    assert res_large.needs_manual_review is False


@pytest.mark.unit
def test_confirmed_clipping_always_forces_manual_review():
    """Verify is_clipped=True caps confidence below confident_threshold and blocks acceptance."""
    work_shape = (300, 400)
    pts = np.array([[60, 0], [340, 0], [340, 220], [60, 220]], dtype=np.float64)
    bgr = _make_filled_doc_bgr(work_shape, pts)
    edge_map = _draw_quad_edges(work_shape, pts, thickness=2)
    clipped_cand = _make_candidate(pts, work_shape, is_clipped=True)

    res = rank_and_select_document([clipped_cand], edge_map, bgr)
    assert res.success is True
    assert res.is_clipped is True
    assert res.confidence <= 0.59
    assert res.is_confident is False
    assert res.needs_manual_review is True
    assert res.fallback_used is False


@pytest.mark.unit
def test_three_confidence_tiers_and_retaining_low_confidence_candidate():
    """Verify high/intermediate/low tiers and that low-confidence candidates are retained."""
    # Construct pre-scored candidates directly to verify exact confidence formula & tiers
    pts = np.array([[50, 50], [150, 50], [150, 150], [50, 150]], dtype=np.float64)
    high_c = QuadCandidate(corners=pts, source="contour_raw", total_score=0.78)
    inter_c = QuadCandidate(corners=pts, source="contour_raw", total_score=0.52)
    low_c = QuadCandidate(corners=pts, source="contour_raw", total_score=0.35)

    a_high = estimate_confidence([high_c])
    assert a_high.confidence == pytest.approx(0.78)
    assert a_high.confidence_level == "high"
    assert a_high.is_confident is True
    assert a_high.needs_manual_review is False

    a_inter = estimate_confidence([inter_c])
    assert a_inter.confidence == pytest.approx(0.52)
    assert a_inter.confidence_level == "intermediate"
    assert a_inter.is_confident is False
    assert a_inter.needs_manual_review is True

    a_low = estimate_confidence([low_c])
    assert a_low.confidence == pytest.approx(0.35)
    assert a_low.confidence_level == "low"
    assert a_low.is_confident is False
    assert a_low.needs_manual_review is True

    # End-to-end rank_and_select_document with genuine low-score candidate retains it (no inset swap)
    work_shape = (300, 400)
    skewed_pts = np.array([[80, 90], [220, 115], [160, 150], [95, 130]], dtype=np.float64)
    blank_edges = np.zeros(work_shape, dtype=np.uint8)
    low_bgr = np.full((300, 400, 3), 120, dtype=np.uint8)
    cand = QuadCandidate(
        corners=skewed_pts,
        source="contour_raw",
        area=3000.0,
        area_ratio=0.025,
        rectangularity=0.40,
    )
    res = rank_and_select_document([cand], blank_edges, low_bgr)
    assert res.success is True
    assert res.confidence < 0.45
    assert res.is_confident is False
    assert res.needs_manual_review is True
    assert res.fallback_used is False
    assert res.selected_candidate is not None
    assert np.allclose(res.corners_working, skewed_pts)


@pytest.mark.unit
def test_distinct_competitor_margin_vs_concentric_margin_and_exact_ties():
    """Verify margin penalty ignores high-IoU concentric boxes but penalizes distinct competitors/ties."""
    pts_outer = np.array([[50, 50], [250, 50], [250, 250], [50, 250]], dtype=np.float64)
    pts_inner = np.array([[60, 60], [240, 60], [240, 240], [60, 240]], dtype=np.float64)  # IoU ~ 0.81
    pts_disjoint = np.array([[270, 50], [390, 50], [390, 250], [270, 250]], dtype=np.float64)

    c_outer = QuadCandidate(corners=pts_outer, source="contour_raw", total_score=0.82)
    c_inner = QuadCandidate(corners=pts_inner, source="contour_raw", total_score=0.81)
    # Concentric runner-up within 0.01 should NOT trigger distinct-competitor ambiguity
    a_conc = estimate_confidence([c_outer, c_inner])
    assert a_conc.distinct_competitor_score is None
    assert a_conc.is_confident is True
    assert a_conc.needs_manual_review is False

    # Disjoint runner-up within 0.02 -> penalty = 0.15 * (1 - 0.02/0.05) = 0.09
    c_close = QuadCandidate(corners=pts_disjoint, source="contour_raw", total_score=0.65)
    c_win = QuadCandidate(corners=pts_outer, source="contour_raw", total_score=0.67)
    a_close = estimate_confidence([c_win, c_close])
    assert a_close.distinct_competitor_score == pytest.approx(0.65)
    assert a_close.confidence == pytest.approx(0.67 - 0.09)
    assert a_close.confidence_level == "intermediate"
    assert a_close.is_confident is False
    assert a_close.needs_manual_review is True

    # Identical score tie on distinct quads -> high numerical confidence, but mandatory review
    c_tie_a = QuadCandidate(corners=pts_outer, source="contour_raw", total_score=0.85)
    c_tie_b = QuadCandidate(corners=pts_disjoint, source="contour_raw", total_score=0.85)
    a_tie = estimate_confidence([c_tie_a, c_tie_b])
    assert a_tie.confidence == pytest.approx(0.70)
    assert "low_margin_over_distinct_competitor" in a_tie.uncertainty_flags
    assert a_tie.is_confident is False
    assert a_tie.needs_manual_review is True


@pytest.mark.unit
def test_identical_candidate_scores_deterministic_ranking_and_input_immutability():
    """Verify equal-score tie-breaking is deterministic and never mutates caller inputs."""
    work_shape = (300, 400)
    pts_a = np.array([[40, 40], [140, 40], [140, 140], [40, 140]], dtype=np.float64)
    pts_b = np.array([[220, 120], [320, 120], [320, 220], [220, 220]], dtype=np.float64)
    edge_map = _draw_quad_edges(work_shape, pts_a) | _draw_quad_edges(work_shape, pts_b)
    bgr = _make_filled_doc_bgr(work_shape, pts_a)
    cv2.fillConvexPoly(bgr, pts_b.astype(np.int32).reshape(-1, 1, 2), (235, 235, 235))

    cand_a = _make_candidate(pts_a, work_shape)
    cand_b = _make_candidate(pts_b, work_shape)
    snap_a = deepcopy(cand_a)
    snap_b = deepcopy(cand_b)

    ranked_1 = rank_candidates([cand_b, cand_a], edge_map, bgr)
    ranked_2 = rank_candidates([cand_a, cand_b], edge_map, bgr)

    assert len(ranked_1) == 2
    assert ranked_1[0].total_score == pytest.approx(ranked_1[1].total_score)
    # Identical scores break deterministically by spatial position (cand_a higher/left)
    assert np.allclose(ranked_1[0].corners, pts_a)
    assert np.allclose(ranked_2[0].corners, pts_a)

    # Original candidate instances must remain completely unmutated
    assert cand_a.total_score == snap_a.total_score == 0.0
    assert cand_a.feature_breakdown == snap_a.feature_breakdown == {}
    assert cand_a.reasons == snap_a.reasons
    assert np.array_equal(cand_a.corners, snap_a.corners)
    assert cand_b.total_score == snap_b.total_score == 0.0
    assert cand_b.feature_breakdown == snap_b.feature_breakdown == {}

    # Identical-score distinct quads flag ambiguity in rank_and_select_document
    res = rank_and_select_document([cand_a, cand_b], edge_map, bgr)
    assert res.success is True
    assert res.is_confident is False
    assert res.needs_manual_review is True


@pytest.mark.unit
def test_missing_image_and_frame_records_uncertainty_flag():
    """Verify image=None, frame=None sets contrast=0.0 and flags missing_contrast_evidence."""
    work_shape = (300, 400)
    pts = np.array([[80, 60], [320, 60], [320, 240], [80, 240]], dtype=np.float64)
    edge_map = _draw_quad_edges(work_shape, pts, thickness=2)
    cand = _make_candidate(pts, work_shape)

    res = rank_and_select_document([cand], edge_map, image=None, frame=None)
    assert res.success is True
    assert res.selected_candidate is not None
    assert res.selected_candidate.contrast_score == 0.0
    assert res.selected_candidate.feature_breakdown["contrast"] == 0.0
    assert res.confidence == pytest.approx(0.80, abs=0.02)
    assert res.is_confident is False
    assert res.needs_manual_review is True
    assert any("missing_contrast_evidence" in r for r in res.reasons)
    assert any("contrast evidence unavailable" in r for r in res.selected_candidate.reasons)

    # Contrast available with genuine uniform image should NOT emit missing_contrast_evidence
    uniform_bgr = np.full((300, 400, 3), 120, dtype=np.uint8)
    res_uniform = rank_and_select_document([cand], edge_map, image=uniform_bgr)
    assert not any("missing_contrast_evidence" in r for r in res_uniform.reasons)


@pytest.mark.unit
def test_image_precedence_grayscale_fallback_and_dimension_validation():
    """Verify image precedence, frame.gray unpadding fallback, and InvalidImageError on mismatch."""
    work_shape = (200, 300)
    pts = np.array([[60, 40], [240, 40], [240, 160], [60, 160]], dtype=np.float64)
    bgr = _make_filled_doc_bgr(work_shape, pts)
    meta = ImageMetadata(source_name="gray_fb.png", width=300, height=200)
    frame = preprocess_frame(bgr, meta, border_padding_px=16)

    edge_map = np.zeros(frame.padded_shape, dtype=np.uint8)
    shifted = np.round(pts + frame.padding_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(edge_map, [shifted], isClosed=True, color=255, thickness=2)
    cand = _make_candidate(pts, work_shape)

    # Incorrect explicit image dimensions must fail loudly (never silently resized)
    bad_img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(InvalidImageError, match="working_shape"):
        rank_and_select_document([cand], edge_map, image=bad_img, frame=frame)

    with pytest.raises(InvalidImageError, match="working_shape"):
        score_candidate(cand, _draw_quad_edges(work_shape, pts), image=bad_img)

    # Explicit uniform working image overrides frame.working_bgr
    uniform_override = np.full((200, 300, 3), 90, dtype=np.uint8)
    scored_override = score_candidate(cand, edge_map, image=uniform_override, frame=frame)
    assert scored_override.contrast_score == pytest.approx(0.0)

    # Grayscale fallback unpads frame.gray cleanly when working_bgr is absent
    frame_gray_only = PreprocessedFrame(
        full_res_bgr=frame.full_res_bgr,
        working_bgr=None,  # type: ignore[arg-type]
        padded_bgr=frame.padded_bgr,
        gray=frame.gray,
        metadata=frame.metadata,
        scale_x=frame.scale_x,
        scale_y=frame.scale_y,
        padding_px=frame.padding_px,
    )
    resolved_gray, src = _resolve_working_image(
        None, frame_gray_only, working_shape=work_shape, padding_px=frame.padding_px
    )
    assert src == "frame.gray"
    assert resolved_gray is not None
    assert resolved_gray.shape == work_shape
    assert compute_contrast_score(pts, resolved_gray) > 0.90


@pytest.mark.unit
def test_empty_candidates_with_and_without_manual_fallback():
    """Verify empty candidate sets set success=False and distinguish fallback coordinates."""
    work_shape = (300, 400)
    blank_edges = np.zeros(work_shape, dtype=np.uint8)
    blank_bgr = np.full((300, 400, 3), 120, dtype=np.uint8)

    # 1. With fallback enabled (default)
    res_fb = rank_and_select_document([], blank_edges, blank_bgr, fallback_to_manual=True)
    assert isinstance(res_fb, DetectionResult)
    assert res_fb.success is False
    assert res_fb.confidence == 0.0
    assert res_fb.is_confident is False
    assert res_fb.needs_manual_review is True
    assert res_fb.selected_candidate is None
    assert res_fb.candidates == []
    assert res_fb.fallback_used is True
    assert res_fb.corners_working is not None
    expected_inset = build_manual_inset_quad(work_shape, inset_ratio=0.10)
    assert np.allclose(res_fb.corners_working, expected_inset)

    # 2. With fallback disabled
    res_no_fb = rank_and_select_document([], blank_edges, blank_bgr, fallback_to_manual=False)
    assert res_no_fb.success is False
    assert res_no_fb.confidence == 0.0
    assert res_no_fb.is_confident is False
    assert res_no_fb.needs_manual_review is True
    assert res_no_fb.selected_candidate is None
    assert res_no_fb.candidates == []
    assert res_no_fb.fallback_used is False
    assert res_no_fb.corners_working is None
    assert res_no_fb.corners_full_res is None

    # 3. raise_on_empty=True raises DetectionFailedError
    with pytest.raises(DetectionFailedError):
        rank_and_select_document([], blank_edges, blank_bgr, raise_on_empty=True)


@pytest.mark.unit
def test_detect_document_orchestrator_and_validation_errors():
    """Verify detect_document runs Phase 4+5 and validates bad configs/shapes."""
    bgr = np.full((240, 320, 3), 30, dtype=np.uint8)
    pts = np.array([[60, 40], [260, 40], [260, 200], [60, 200]], dtype=np.float64)
    cv2.fillConvexPoly(bgr, pts.astype(np.int32).reshape(-1, 1, 2), (230, 230, 230))
    meta = ImageMetadata(source_name="doc.png", width=320, height=240)
    frame = preprocess_frame(bgr, meta, border_padding_px=16)

    edge_map = np.zeros(frame.padded_shape, dtype=np.uint8)
    shifted = np.round(pts + frame.padding_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(edge_map, [shifted], isClosed=True, color=255, thickness=2)

    artifacts = PipelineArtifacts(preprocessed=frame)
    res = detect_document(edge_map, frame=frame, artifacts=artifacts)
    assert res.success is True
    assert res.is_confident is True
    assert res.needs_manual_review is False
    assert res.fallback_used is False
    assert "detection" in res.timing_ms
    assert "scoring" in res.timing_ms
    assert artifacts.contour_overlay is not None

    # Config weights validation
    bad_cfg = deepcopy(load_config(validate=True))
    bad_cfg["detection"]["scoring"]["weights"]["edge_support"] = 0.99
    with pytest.raises(ConfigurationError, match="sum to 1.0"):
        detect_document(edge_map, frame=frame, config=bad_cfg)

    with pytest.raises(GeometryError):
        build_manual_inset_quad((0, 100))
