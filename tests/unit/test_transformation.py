"""Unit tests for Phase 6 output sizing, homography stability, and perspective warping."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src.detection import order_corners
from src.preprocessing import preprocess_frame
from src.transformation import (
    OutputDimensionsResult,
    TransformationResult,
    analyze_output_dimensions,
    build_destination_rectangle,
    compute_edge_lengths,
    compute_opposing_edge_taper_ratio,
    compute_output_dimensions,
    compute_perspective_matrix,
    rotate_warped_image,
    warp_from_detection,
    warp_perspective,
)
from src.transformation.perspective import _hartley_normalize_points
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
    InvalidImageError,
)
from src.utils.types import DetectionResult, ImageMetadata, PipelineArtifacts


def _make_quadrant_doc_canvas(
    width: int = 320,
    height: int = 440,
) -> np.ndarray:
    """Create a BGR document texture with distinct TL/TR/BR/BL quadrants and 1-px border markers."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    my, mx = height // 2, width // 2
    img[:my, :mx] = (40, 40, 220)    # TL: Red (BGR)
    img[:my, mx:] = (40, 200, 40)    # TR: Green
    img[my:, mx:] = (220, 60, 40)    # BR: Blue
    img[my:, :mx] = (40, 210, 220)   # BL: Yellow
    # 1-px white corner pixels at exact corners
    img[0, 0] = (255, 255, 255)
    img[0, width - 1] = (255, 255, 255)
    img[height - 1, width - 1] = (255, 255, 255)
    img[height - 1, 0] = (255, 255, 255)
    return img


@pytest.mark.unit
def test_hartley_normalization_exact_sqrt2_rms_radius():
    """Verify RMS-based Hartley normalization yields RMS radius sqrt(2) on 4-point sets."""
    for pts in (
        np.array([[100.0, 200.0], [500.0, 200.0], [500.0, 800.0], [100.0, 800.0]], dtype=np.float64),
        np.array([[412.5, 280.25], [3580.0, 340.0], [3720.0, 2790.5], [290.0, 2650.0]], dtype=np.float64),
    ):
        pts_norm, t_mat, t_inv = _hartley_normalize_points(pts)
        rms_radius = math.sqrt(float(np.mean(np.sum(pts_norm ** 2, axis=1))))
        assert rms_radius == pytest.approx(math.sqrt(2.0), rel=1e-12, abs=1e-12)
        assert np.allclose(np.mean(pts_norm, axis=0), [0.0, 0.0], atol=1e-12)
        assert np.allclose(t_inv @ t_mat, np.eye(3, dtype=np.float64), atol=1e-12)


@pytest.mark.unit
def test_output_dimensions_mean_trapezoids_elongated_and_clamping():
    """Verify mean opposing-edge sizing, per-pair taper, A4/letter ratios, and proportional clamping."""
    # 1. Perspective trapezoid that would flip to landscape under max() (top=260, bot=660, h=520)
    # mean width = 460 < height = 520 -> stays portrait!
    trap_portrait = np.array(
        [[220.0, 100.0], [480.0, 100.0], [680.0, 620.0], [20.0, 620.0]],
        dtype=np.float64,
    )
    ordered_trap = order_corners(trap_portrait)
    dim_trap = analyze_output_dimensions(ordered_trap, output_aspect_ratio="auto")
    assert isinstance(dim_trap, OutputDimensionsResult)
    assert dim_trap.output_orientation == "portrait"
    assert dim_trap.width < dim_trap.height
    assert dim_trap.width == 460
    assert dim_trap.taper_ratio == pytest.approx(260.0 / 660.0, rel=1e-6)

    # 2. Elongated valid rectangle (10:1, 2000 x 200): per-pair taper_ratio must be 1.0
    elongated = np.array(
        [[100.0, 100.0], [2100.0, 100.0], [2100.0, 300.0], [100.0, 300.0]],
        dtype=np.float64,
    )
    assert compute_opposing_edge_taper_ratio(elongated) == pytest.approx(1.0, abs=1e-12)
    w_el, h_el = compute_output_dimensions(elongated, output_aspect_ratio="auto")
    assert (w_el, h_el) == (2000, 200)

    # 3. Extreme perspective taper (< 0.08) rejected
    extreme_taper = np.array(
        [[480.0, 100.0], [520.0, 100.0], [900.0, 700.0], [100.0, 700.0]],
        dtype=np.float64,
    )
    assert compute_opposing_edge_taper_ratio(extreme_taper) == pytest.approx(40.0 / 800.0)
    with pytest.raises(GeometryError, match="taper"):
        analyze_output_dimensions(extreme_taper)

    # 4. A4 & Letter orientation adaptation
    land_rect = np.array([[50.0, 50.0], [650.0, 50.0], [650.0, 450.0], [50.0, 450.0]], dtype=np.float64)
    assert compute_output_dimensions(land_rect, output_aspect_ratio="A4") == (3508, 2480)
    assert compute_output_dimensions(land_rect, output_aspect_ratio="letter") == (3300, 2550)
    assert compute_output_dimensions(land_rect, output_aspect_ratio="A4", orientation_policy="portrait") == (2480, 3508)

    # 5. Proportional clamping preserves aspect ratio when exceeding max_output_dimension
    huge_rect = np.array([[0.0, 0.0], [6000.0, 0.0], [6000.0, 3000.0], [0.0, 3000.0]], dtype=np.float64)
    clamped_max = analyze_output_dimensions(huge_rect, output_aspect_ratio="auto", max_output_dimension=2000)
    assert clamped_max.was_clamped is True
    assert (clamped_max.width, clamped_max.height) == (2000, 1000)

    tiny_rect = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]], dtype=np.float64)
    clamped_min = analyze_output_dimensions(tiny_rect, output_aspect_ratio="auto", min_output_dimension=40)
    assert clamped_min.was_clamped is True
    assert (clamped_min.width, clamped_min.height) == (80, 40)


@pytest.mark.unit
def test_destination_rectangle_and_one_pixel_accuracy():
    """Verify build_destination_rectangle [0..W-1]x[0..H-1] avoids 1-px truncation."""
    dst = build_destination_rectangle(320, 440)
    assert dst.dtype == np.float64
    assert np.array_equal(dst, [[0.0, 0.0], [319.0, 0.0], [319.0, 439.0], [0.0, 439.0]])

    doc = _make_quadrant_doc_canvas(320, 440)
    canvas = np.zeros((600, 500, 3), dtype=np.uint8)
    canvas[80 : 80 + 440, 90 : 90 + 320] = doc
    corners = np.array([[90.0, 80.0], [409.0, 80.0], [409.0, 519.0], [90.0, 519.0]], dtype=np.float64)

    res = warp_perspective(canvas, corners, output_size=(320, 440))
    assert res.image.shape == (440, 320, 3)
    assert res.output_size == (320, 440)
    assert res.pre_rotation_size == (320, 440)
    assert np.array_equal(res.dst_corners, dst)
    # Exact 1-px corner white markers preserved at (0,0), (319,0), (319,439), (0,439)
    assert tuple(int(c) for c in res.image[0, 0]) == (255, 255, 255)
    assert tuple(int(c) for c in res.image[0, 319]) == (255, 255, 255)
    assert tuple(int(c) for c in res.image[439, 319]) == (255, 255, 255)
    assert tuple(int(c) for c in res.image[439, 0]) == (255, 255, 255)


@pytest.mark.unit
def test_homography_stability_four_regimes_and_no_warp_on_failure(monkeypatch):
    """Test ordinary, severe valid trapezoid, near-collinear/ill-conditioned, and horizon-crossing quads."""
    # 1. Ordinary high-res (4000x3000) quadrilateral: float64 DLT solves with sub-1e-6 error
    large_src = np.array([[420.0, 310.0], [3580.0, 340.0], [3620.0, 2720.0], [380.0, 2690.0]], dtype=np.float64)
    h_large, dst_large, err_large, cond_large, w_ratio_large = compute_perspective_matrix(
        large_src, (2480, 3508)
    )
    assert h_large.dtype == np.float64
    assert err_large < 1e-6
    assert cond_large < 10.0
    assert w_ratio_large > 0.5
    assert np.allclose(cv2.perspectiveTransform(large_src.reshape(1, 4, 2), h_large).reshape(4, 2), dst_large, atol=1e-6)

    # 2. Valid severe perspective trapezoid (3:1 taper) passes stability checks
    severe_valid = np.array([[300.0, 120.0], [500.0, 120.0], [700.0, 680.0], [100.0, 680.0]], dtype=np.float64)
    h_sev, _, err_sev, cond_sev, w_ratio_sev = compute_perspective_matrix(severe_valid, (400, 560))
    assert h_sev.dtype == np.float64
    assert err_sev < 1e-6
    assert cond_sev <= 1e3
    assert w_ratio_sev >= 0.05

    # Ensure cv2.warpPerspective is NEVER called when homography or geometry validation fails
    warp_calls: list[int] = []
    orig_warp = cv2.warpPerspective

    def _spy_warp(*args, **kwargs):
        warp_calls.append(1)
        return orig_warp(*args, **kwargs)

    monkeypatch.setattr(cv2, "warpPerspective", _spy_warp)
    dummy_img = np.zeros((800, 800, 3), dtype=np.uint8)

    # 3. Near-collinear / ill-conditioned quad rejected before warping
    near_collinear = np.array([[100.0, 100.0], [400.0, 102.0], [700.0, 100.0], [400.0, 500.0]], dtype=np.float64)
    with pytest.raises(GeometryError):
        warp_perspective(dummy_img, near_collinear)
    assert warp_calls == []

    # 4a. Horizon-crossing quad (mapping convex quad to bowtie dst reverses projective w sign)
    # Create via compute_perspective_matrix direct test or extreme denominator ratio
    valid_rect = np.array([[100.0, 100.0], [500.0, 100.0], [500.0, 500.0], [100.0, 500.0]], dtype=np.float64)
    with pytest.raises(GeometryError, match="condition number|safety margin|horizon|taper"):
        # Very strict condition threshold triggers normalized condition check cleanly
        compute_perspective_matrix(severe_valid, (400, 560), max_condition_number=1.1)
    with pytest.raises(GeometryError, match="safety margin"):
        compute_perspective_matrix(severe_valid, (400, 560), min_w_ratio=0.95)

    # 4b. Near-horizon trapezoid (taper=0.025, angles=[123, 123, 57, 57], w_ratio=0.025 < 0.05):
    # With relaxed taper guard (0.02), normalized min_w_ratio=0.05 still rejects it.
    near_horizon_trap = np.array(
        [[490.0, 100.0], [510.0, 100.0], [900.0, 700.0], [100.0, 700.0]],
        dtype=np.float64,
    )
    with pytest.raises(GeometryError, match="safety margin|condition number"):
        compute_perspective_matrix(
            near_horizon_trap, (400, 600), min_opposing_edge_ratio=0.02
        )
    assert warp_calls == []

    # 4c. Explicit horizon-crossing test (mixed-sign projective denominator w_i)
    orig_svd = np.linalg.svd

    def _horizon_svd(arr, *args, **kwargs):
        res = orig_svd(arr, *args, **kwargs)
        if arr.shape == (8, 9):
            u, s, vt = res
            vt_mod = vt.copy()
            # Construct an invertible, well-conditioned M_norm whose horizon crosses src_norm
            m_hor = np.array(
                [[1.0, 0.0, 0.2], [0.0, 1.0, 0.2], [0.5, 0.5, 0.0]],
                dtype=np.float64,
            )
            m_hor /= np.linalg.norm(m_hor, ord="fro")
            vt_mod[-1] = m_hor.reshape(9)
            return u, s, vt_mod
        return res

    monkeypatch.setattr(np.linalg, "svd", _horizon_svd)
    with pytest.raises(GeometryError, match="Projective horizon crosses"):
        warp_perspective(dummy_img, valid_rect)
    assert warp_calls == []
    assert compute_edge_lengths(valid_rect)[0] == 400.0


@pytest.mark.unit
@pytest.mark.parametrize("rot_deg", [0, 90, 180, 270])
def test_warp_rotations_and_homography_size_contract(rot_deg: int):
    """Verify 0/90/180/270 rotation behavior and pre-rotation homography consistency."""
    doc = _make_quadrant_doc_canvas(240, 360)
    bg = np.zeros((500, 500, 3), dtype=np.uint8)
    bg[70 : 70 + 360, 130 : 130 + 240] = doc
    corners = np.array([[130.0, 70.0], [370.0, 70.0], [370.0, 430.0], [130.0, 430.0]], dtype=np.float64)

    res = warp_perspective(bg, corners, rotation_degrees=rot_deg)
    assert isinstance(res, TransformationResult)
    assert res.rotation_degrees == rot_deg
    assert res.pre_rotation_size == (240, 360)
    assert res.output_size == (res.image.shape[1], res.image.shape[0])

    # Homography ALWAYS maps src_corners -> pre-rotation dst_corners consistently
    projected = cv2.perspectiveTransform(res.src_corners.reshape(1, 4, 2), res.homography).reshape(4, 2)
    assert np.allclose(projected, res.dst_corners, atol=1e-6)

    if rot_deg in (0, 180):
        assert res.output_size == (240, 360)
        assert res.output_orientation == "portrait"
    else:
        assert res.output_size == (360, 240)
        assert res.output_orientation == "landscape"

    # Verify quadrant colors rotated correctly
    if rot_deg == 0:
        assert res.image[30, 30, 2] > 180  # TL Red
    elif rot_deg == 90:
        # 90 CW puts original BL (Yellow: G+R) at new TL
        assert res.image[30, 30, 1] > 180 and res.image[30, 30, 2] > 180
    elif rot_deg == 180:
        # 180 puts original BR (Blue) at new TL
        assert res.image[30, 30, 0] > 180
    elif rot_deg == 270:
        # 270 CW puts original TR (Green) at new TL
        assert res.image[30, 30, 1] > 180 and res.image[30, 30, 2] < 80


@pytest.mark.unit
def test_fallback_atomic_artifacts_immutability_and_determinism():
    """Verify fallback contract, atomic PipelineArtifacts, immutability, and bit-identical determinism."""
    full_img = _make_quadrant_doc_canvas(400, 300)
    full_snapshot = full_img.copy()
    meta = ImageMetadata(source_name="fb.png", width=400, height=300)
    frame = preprocess_frame(full_img, meta, max_dimension=200)

    work_inset = np.array([[20.0, 15.0], [180.0, 15.0], [180.0, 135.0], [20.0, 135.0]], dtype=np.float64)
    det_fb = DetectionResult(
        success=False,
        fallback_used=True,
        selected_candidate=None,
        corners_working=work_inset,
        corners_full_res=frame.map_working_to_full_res(work_inset),
    )

    # Failure leaves artifacts.warped_raw untouched
    sentinel = np.full((10, 10, 3), 77, dtype=np.uint8)
    artifacts_fail = PipelineArtifacts(warped_raw=sentinel.copy())
    with pytest.raises(DetectionFailedError):
        warp_from_detection(frame, det_fb, allow_fallback_quad=False, artifacts=artifacts_fail)
    assert np.array_equal(artifacts_fail.warped_raw, sentinel)
    assert "transformation" not in artifacts_fail.stage_timings_ms

    # Contradictory DetectionResult also fails without touching artifacts
    det_contradict = DetectionResult(
        success=True,
        fallback_used=True,
        selected_candidate=None,
        corners_working=work_inset,
    )
    with pytest.raises(DetectionFailedError):
        warp_from_detection(frame, det_contradict, allow_fallback_quad=True, artifacts=artifacts_fail)
    assert np.array_equal(artifacts_fail.warped_raw, sentinel)

    # Allowed fallback succeeds cleanly without mutating DetectionResult
    artifacts_ok = PipelineArtifacts()
    res_fb = warp_from_detection(frame, det_fb, allow_fallback_quad=True, artifacts=artifacts_ok)
    assert res_fb.detection_succeeded is False
    assert res_fb.used_fallback_quad is True
    assert res_fb.coordinate_mode == "origin"
    assert any("fallback_quad_used" in n for n in res_fb.notes)
    assert det_fb.success is False
    assert artifacts_ok.warped_raw is not None
    assert np.array_equal(artifacts_ok.warped_raw, res_fb.image)
    assert np.array_equal(full_img, full_snapshot)

    # Determinism across repeated warps
    res_1 = warp_perspective(full_img, work_inset * 2.0)
    res_2 = warp_perspective(full_img, work_inset * 2.0)
    assert np.array_equal(res_1.image, res_2.image)
    assert np.array_equal(res_1.homography, res_2.homography)
    assert res_1.output_size == res_2.output_size


@pytest.mark.unit
def test_invalid_images_and_warp_config_errors():
    """Verify InvalidImageError and ConfigurationError guards."""
    valid_quad = np.array([[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]], dtype=np.float64)
    with pytest.raises(InvalidImageError):
        warp_perspective(np.zeros((100, 100, 3), dtype=np.float32), valid_quad)
    with pytest.raises(InvalidImageError):
        warp_perspective(np.zeros((0, 100, 3), dtype=np.uint8), valid_quad)
    with pytest.raises(InvalidImageError):
        warp_perspective(np.zeros((100, 100, 4), dtype=np.uint8), valid_quad)

    valid_img = np.zeros((120, 120, 3), dtype=np.uint8)
    with pytest.raises(ConfigurationError):
        warp_perspective(valid_img, valid_quad, interpolation="INTER_LANCZOS4")
    with pytest.raises(ConfigurationError):
        warp_perspective(valid_img, valid_quad, border_mode="BORDER_WRAP")
    with pytest.raises(ConfigurationError):
        rotate_warped_image(valid_img, rotation_degrees=45)
