"""Unit tests for Phase 6 corner ordering, orientation assignment, and coordinate mapping."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from src.detection import (
    CORNER_LABELS,
    OrientationAssignment,
    assign_document_orientation,
    map_working_corners_to_full_res,
    order_corners,
    order_corners_cyclic,
    resolve_full_res_corners,
)
from src.detection.geometry import (
    compute_quad_cyclic_alignment_distance,
    has_consistent_non_zero_winding,
    polygon_signed_area,
)
from src.preprocessing import preprocess_frame
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
)
from src.utils.types import DetectionResult, ImageMetadata, QuadCandidate


def _rotate_points(pts: np.ndarray, angle_deg: float, center: tuple[float, float] = (500.0, 500.0)) -> np.ndarray:
    """Rotate (N, 2) float64 points clockwise in y-down image space by angle_deg."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    cx, cy = center
    shifted = pts - np.array([cx, cy], dtype=np.float64)
    rot = np.empty_like(shifted)
    rot[:, 0] = c * shifted[:, 0] - s * shifted[:, 1]
    rot[:, 1] = s * shifted[:, 0] + c * shifted[:, 1]
    return rot + np.array([cx, cy], dtype=np.float64)


@pytest.mark.unit
@pytest.mark.parametrize(
    "case_name,quad",
    [
        (
            "axis_aligned_rect",
            np.array([[100.0, 80.0], [420.0, 80.0], [420.0, 520.0], [100.0, 520.0]], dtype=np.float64),
        ),
        (
            "tilted_trapezoid",
            np.array([[140.0, 95.0], [490.0, 130.0], [540.0, 560.0], [70.0, 510.0]], dtype=np.float64),
        ),
        (
            "branch_cut_near_negative_x",
            # Leftmost vertex lies within 1e-14 of centroid y so atan2 flips across -pi/+pi
            np.array(
                [
                    [100.0, 200.0 - 1e-14],
                    [260.0, 120.0],
                    [420.0, 200.0 + 1e-14],
                    [260.0, 280.0],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "valid_near_degenerate_acute_quad",
            # Acute ~8.4 deg tip and ~166.9 deg obtuse corner, valid under unmodified [5, 175] deg bounds
            np.array(
                [
                    [100.0, 100.0],
                    [160.0, 108.0],
                    [520.0, 250.0],
                    [140.0, 220.0],
                ],
                dtype=np.float64,
            ),
        ),
    ],
)
def test_order_corners_cyclic_bit_identical_across_24_permutations(case_name: str, quad: np.ndarray):
    """All 24 permutations (validate_input_order=False) produce bit-identical canonical output."""
    baseline = order_corners_cyclic(quad, validate_input_order=False)
    assert baseline.shape == (4, 2)
    assert baseline.dtype == np.float64
    assert baseline.flags.c_contiguous
    assert polygon_signed_area(baseline) > 0.0
    assert has_consistent_non_zero_winding(baseline) == (True, 1)

    for perm in itertools.permutations(range(4)):
        permuted = quad[list(perm)]
        snapshot = permuted.copy()
        ordered = order_corners_cyclic(permuted, validate_input_order=False)
        assert np.array_equal(ordered, baseline), f"Permutation {perm} differed for {case_name}"
        assert np.array_equal(permuted, snapshot)


@pytest.mark.unit
def test_validate_input_order_true_rejects_crossed_sequences():
    """validate_input_order=True preserves strict caller-sequence winding/crossing checks."""
    rect = np.array([[50.0, 50.0], [250.0, 50.0], [250.0, 350.0], [50.0, 350.0]], dtype=np.float64)
    # Valid cyclic rotation passes
    rolled = np.roll(rect, -2, axis=0)
    ordered = order_corners_cyclic(rolled, validate_input_order=True)
    assert np.array_equal(ordered, rect)

    # Bowtie permutation must fail when validate_input_order=True
    bowtie = rect[[0, 2, 1, 3]]
    with pytest.raises(GeometryError, match="concave or self-intersecting"):
        order_corners_cyclic(bowtie, validate_input_order=True)

    # Near-degenerate valid quad also rejects crossed sequence when validate_input_order=True
    near_deg = np.array([[100.0, 100.0], [160.0, 108.0], [520.0, 250.0], [140.0, 220.0]], dtype=np.float64)
    with pytest.raises(GeometryError):
        order_corners_cyclic(near_deg[[0, 2, 1, 3]], validate_input_order=True)


@pytest.mark.unit
@pytest.mark.parametrize("angle_deg", [0.0, 45.0, 90.0, 135.0, 180.0, 270.0, 360.0])
def test_orientation_policies_across_rotations(angle_deg: float):
    """Verify cyclic ordering and portrait/landscape/auto policies across 0..360 deg rotations."""
    assert CORNER_LABELS == ("TL", "TR", "BR", "BL")
    # Portrait sheet (300 wide x 500 tall)
    base_portrait = np.array(
        [[350.0, 250.0], [650.0, 250.0], [650.0, 750.0], [350.0, 750.0]],
        dtype=np.float64,
    )
    rotated = _rotate_points(base_portrait, angle_deg)
    cyclic = order_corners_cyclic(rotated, validate_input_order=False)
    assert polygon_signed_area(cyclic) > 0.0
    assert has_consistent_non_zero_winding(cyclic) == (True, 1)

    if angle_deg == 360.0:
        ref_cyclic = order_corners_cyclic(base_portrait, validate_input_order=False)
        assert compute_quad_cyclic_alignment_distance(cyclic, ref_cyclic) < 1e-9

    # Portrait policy stays strictly portrait across 0..360 deg including 45 and 135 deg
    assign_p = assign_document_orientation(cyclic, orientation_policy="portrait")
    assert isinstance(assign_p, OrientationAssignment)
    assert assign_p.output_orientation == "portrait"
    assert assign_p.short_side == pytest.approx(300.0, abs=1e-6)
    assert assign_p.long_side == pytest.approx(500.0, abs=1e-6)
    assert assign_p.geometric_aspect_ratio == pytest.approx(500.0 / 300.0, rel=1e-6)
    assert assign_p.is_nearly_square is False
    # Top edge of portrait output must be a short (300 px) side
    assert assign_p.edge_lengths[0] == pytest.approx(300.0, abs=1e-6)

    # Landscape policy stays strictly landscape across 0..360 deg
    assign_l = assign_document_orientation(cyclic, orientation_policy="landscape")
    assert assign_l.output_orientation == "landscape"
    assert assign_l.edge_lengths[0] == pytest.approx(500.0, abs=1e-6)

    # Auto policy behavior
    assign_a = assign_document_orientation(cyclic, orientation_policy="auto")
    if angle_deg == 360.0:
        ref_oriented = order_corners(base_portrait, orientation_policy="auto")
        assert np.allclose(assign_a.corners, ref_oriented, atol=1e-9)
    if angle_deg in (0.0, 180.0, 360.0):
        assert assign_a.output_orientation == "portrait"
    elif angle_deg in (90.0, 270.0):
        assert assign_a.output_orientation == "landscape"
    elif angle_deg in (45.0, 135.0):
        # Exact 45/135 tie resolves deterministically toward shorter pair (portrait)
        assert assign_a.output_orientation == "portrait"
        assert any("45-degree" in n for n in assign_a.notes)


@pytest.mark.unit
def test_nearly_square_orientation_stability():
    """Verify nearly square quads flag is_nearly_square and behave deterministically."""
    # 202 x 200 (ratio = 1.01 <= 1.05)
    nearly_sq = np.array([[50.0, 50.0], [252.0, 50.0], [252.0, 250.0], [50.0, 250.0]], dtype=np.float64)
    cyclic = order_corners_cyclic(nearly_sq)
    assign_auto = assign_document_orientation(cyclic, orientation_policy="auto")
    assert assign_auto.is_nearly_square is True
    assert any("nearly square" in n for n in assign_auto.notes)

    assign_port = assign_document_orientation(cyclic, orientation_policy="portrait")
    assert assign_port.is_nearly_square is True
    assert assign_port.output_orientation == "portrait"


@pytest.mark.unit
def test_order_corners_caller_space_and_degeneracy_rejections():
    """Verify caller-space threshold semantics and rejection of invalid/degenerate quads."""
    # 12x12 working-space quad passes when order_corners_cyclic operates in caller space
    small_quad = np.array([[10.0, 10.0], [22.0, 10.0], [22.0, 22.0], [10.0, 22.0]], dtype=np.float64)
    ordered = order_corners(small_quad)
    assert np.allclose(ordered, small_quad)

    # Duplicate / collapsed corners (< 1.0 px)
    dup = np.array([[10.0, 10.0], [10.4, 10.2], [100.0, 100.0], [10.0, 100.0]], dtype=np.float64)
    with pytest.raises(GeometryError, match="collapsed"):
        order_corners_cyclic(dup)

    # 3 collinear points
    collinear3 = np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [50.0, 80.0]], dtype=np.float64)
    with pytest.raises(GeometryError):
        order_corners_cyclic(collinear3)

    # 4 collinear points
    collinear4 = np.array([[0.0, 0.0], [40.0, 0.0], [80.0, 0.0], [120.0, 0.0]], dtype=np.float64)
    with pytest.raises(GeometryError):
        order_corners_cyclic(collinear4)

    # Near-collinear (~178 deg angle > max_angle_deg=175)
    near_collinear = np.array([[0.0, 0.0], [100.0, 1.5], [200.0, 0.0], [100.0, 80.0]], dtype=np.float64)
    with pytest.raises(GeometryError):
        order_corners_cyclic(near_collinear)

    # Concave dart
    concave = np.array([[0.0, 0.0], [100.0, 0.0], [35.0, 35.0], [0.0, 100.0]], dtype=np.float64)
    with pytest.raises(GeometryError):
        order_corners_cyclic(concave)

    # Thin sliver (< min_edge_length_px=4.0)
    sliver = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 2.5], [0.0, 2.5]], dtype=np.float64)
    with pytest.raises(GeometryError, match="edge too short"):
        order_corners_cyclic(sliver)

    # Bad shapes & non-finite values
    with pytest.raises(GeometryError):
        order_corners_cyclic(np.zeros((3, 2), dtype=np.float64))
    with pytest.raises(GeometryError):
        order_corners_cyclic(np.array([[np.nan, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("full_w", "full_h", "max_dim"),
    [
        (1000, 800, 1080),    # 1.0x (no resize)
        (2160, 1440, 1080),   # 0.5x
        (4000, 3000, 1080),   # 0.27x (~1.3519 px/axis difference)
    ],
)
def test_coordinate_mapping_origin_vs_pixel_center_across_scales(full_w: int, full_h: int, max_dim: int):
    """Verify origin vs pixel_center mapping accuracy and exact difference across scales."""
    img = np.zeros((full_h, full_w, 3), dtype=np.uint8)
    meta = ImageMetadata(source_name="scale_test.png", width=full_w, height=full_h)
    frame = preprocess_frame(img, meta, max_dimension=max_dim, border_padding_px=0)

    pts_full = np.array(
        [[400.0, 300.0], [full_w - 400.0, 300.0], [full_w - 400.0, full_h - 300.0], [400.0, full_h - 300.0]],
        dtype=np.float64,
    )
    # Origin forward/inverse round-trip
    pts_work_origin = pts_full * np.array([frame.scale_x, frame.scale_y], dtype=np.float64)
    mapped_origin = map_working_corners_to_full_res(pts_work_origin, frame, coordinate_mode="origin", clip=False)
    assert mapped_origin.dtype == np.float64
    assert np.allclose(mapped_origin, frame.map_working_to_full_res(pts_work_origin, clip=False), atol=1e-12)
    assert np.max(np.linalg.norm(mapped_origin - pts_full, axis=1)) < 1e-9

    # Pixel-center forward/inverse round-trip
    pts_work_pc = (pts_full + 0.5) * np.array([frame.scale_x, frame.scale_y], dtype=np.float64) - 0.5
    mapped_pc = map_working_corners_to_full_res(pts_work_pc, frame, coordinate_mode="pixel_center", clip=False)
    assert mapped_pc.dtype == np.float64
    assert np.max(np.linalg.norm(mapped_pc - pts_full, axis=1)) < 1e-9

    # Difference on identical working coords equals 0.5 * (1/scale - 1)
    same_origin = map_working_corners_to_full_res(pts_work_origin, frame, coordinate_mode="origin", clip=False)
    same_pc = map_working_corners_to_full_res(pts_work_origin, frame, coordinate_mode="pixel_center", clip=False)
    expected_dx = 0.5 * (1.0 / frame.scale_x - 1.0)
    expected_dy = 0.5 * (1.0 / frame.scale_y - 1.0)
    assert np.allclose(same_pc[:, 0] - same_origin[:, 0], expected_dx, atol=1e-9)
    assert np.allclose(same_pc[:, 1] - same_origin[:, 1], expected_dy, atol=1e-9)

    # Boundary x=0 remains 0.0 under origin mode
    border_pt = np.array([[0.0, 0.0]], dtype=np.float64)
    assert np.allclose(
        map_working_corners_to_full_res(border_pt, frame, coordinate_mode="origin", clip=True),
        [[0.0, 0.0]],
    )


@pytest.mark.unit
def test_resolve_full_res_corners_state_consistency_and_errors():
    """Verify contradictory DetectionResult states and invalid options raise explicit errors."""
    img = np.zeros((1000, 1200, 3), dtype=np.uint8)
    meta = ImageMetadata(source_name="test.png", width=1200, height=1000)
    frame = preprocess_frame(img, meta, max_dimension=600)
    work_quad = np.array([[50.0, 50.0], [450.0, 50.0], [450.0, 400.0], [50.0, 400.0]], dtype=np.float64)

    # Contradictory: success=True AND fallback_used=True
    bad_both = DetectionResult(
        success=True,
        fallback_used=True,
        corners_working=work_quad,
    )
    with pytest.raises(DetectionFailedError, match="success=True cannot be combined"):
        resolve_full_res_corners(bad_both, frame=frame, allow_fallback_quad=True)

    # Contradictory: fallback_used=True AND selected_candidate is not None
    bad_cand = DetectionResult(
        success=False,
        fallback_used=True,
        selected_candidate=QuadCandidate(corners=work_quad, source="contour_raw"),
        corners_working=work_quad,
    )
    with pytest.raises(DetectionFailedError, match="selected_candidate=None"):
        resolve_full_res_corners(bad_cand, frame=frame, allow_fallback_quad=True)

    # Failed without fallback
    failed = DetectionResult(success=False, fallback_used=False, corners_working=work_quad)
    with pytest.raises(DetectionFailedError, match="without a fallback"):
        resolve_full_res_corners(failed, frame=frame, allow_fallback_quad=True)

    # Valid fallback with allow_fallback_quad=False -> rejected
    fb = DetectionResult(
        success=False,
        fallback_used=True,
        selected_candidate=None,
        corners_working=work_quad,
        corners_full_res=frame.map_working_to_full_res(work_quad),
    )
    with pytest.raises(DetectionFailedError, match="allow_fallback_quad=False"):
        resolve_full_res_corners(fb, frame=frame, allow_fallback_quad=False)

    # Valid fallback with allow_fallback_quad=True -> succeeds with detection_succeeded=False
    pts_full, det_ok, used_fb = resolve_full_res_corners(fb, frame=frame, allow_fallback_quad=True)
    assert det_ok is False
    assert used_fb is True
    assert np.allclose(pts_full, work_quad * 2.0)

    # pixel_center without corners_working raises GeometryError
    only_full = DetectionResult(
        success=True,
        fallback_used=False,
        corners_working=None,
        corners_full_res=work_quad * 2.0,
    )
    with pytest.raises(GeometryError, match="requires DetectionResult.corners_working"):
        resolve_full_res_corners(only_full, frame=frame, coordinate_mode="pixel_center")

    # Invalid coordinate_mode or orientation_policy
    with pytest.raises(ConfigurationError):
        map_working_corners_to_full_res(work_quad, frame, coordinate_mode="invalid")
    with pytest.raises(ConfigurationError):
        assign_document_orientation(work_quad, orientation_policy="diagonal")
