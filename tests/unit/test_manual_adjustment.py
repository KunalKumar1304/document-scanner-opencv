"""Unit tests for Phase 8 manual adjustment, validation, caching, and visualizers."""

from __future__ import annotations

import copy
import itertools

import cv2
import numpy as np
import pytest

import src.scanner.pipeline as pipeline_mod
from src.edge_detection.sobel import SobelResult
from src.scanner import (
    DocumentScannerPipeline,
    ManualValidationResult,
    compute_reset_corners,
    render_candidate_overlay,
    render_corner_overlay,
    render_stage_previews,
    validate_manual_corners,
)
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
    ImageLoadError,
    InvalidImageError,
)
from src.utils.types import DetectionResult, ImageMetadata, PipelineArtifacts, PreprocessedFrame, QuadCandidate


def _make_frame_from_dims(
    *,
    full_shape: tuple[int, int],
    working_shape: tuple[int, int],
    scale_x: float,
    scale_y: float,
    padding_px: int = 16,
    image_bgr: np.ndarray | None = None,
) -> PreprocessedFrame:
    """Create a synthetic PreprocessedFrame with explicit full/working dimensions and scales."""
    h_full, w_full = full_shape
    h_work, w_work = working_shape
    if image_bgr is None:
        full_bgr = np.full((h_full, w_full, 3), 40, dtype=np.uint8)
    else:
        full_bgr = np.array(image_bgr, dtype=np.uint8, copy=True)
    full_bgr.setflags(write=False)

    working_bgr = np.zeros((h_work, w_work, 3), dtype=np.uint8)
    working_bgr.setflags(write=False)
    padded_bgr = np.zeros((h_work + 2 * padding_px, w_work + 2 * padding_px, 3), dtype=np.uint8)
    padded_bgr.setflags(write=False)
    gray = np.zeros((h_work + 2 * padding_px, w_work + 2 * padding_px), dtype=np.uint8)

    meta = ImageMetadata(
        source_name="synthetic.png",
        raw_width=w_full,
        raw_height=h_full,
        width=w_full,
        height=h_full,
    )
    return PreprocessedFrame(
        full_res_bgr=full_bgr,
        working_bgr=working_bgr,
        padded_bgr=padded_bgr,
        gray=gray,
        metadata=meta,
        blurred=gray.copy(),
        scale_x=scale_x,
        scale_y=scale_y,
        padding_px=padding_px,
    )


def _make_quad_coded_scene(
    *,
    width: int = 800,
    height: int = 600,
    doc_box: tuple[int, int, int, int] = (160, 120, 640, 480),
) -> np.ndarray:
    """Create a dark background scene containing a bright document with 4 colored quadrants."""
    img = np.full((height, width, 3), 25, dtype=np.uint8)
    x0, y0, x1, y1 = doc_box
    xm = (x0 + x1) // 2
    ym = (y0 + y1) // 2
    # Distinct BGR colors in each quadrant so orientation / P0 mapping is unambiguously testable:
    # TL=Blue(220,40,40), TR=Green(40,220,40), BR=Red(40,40,220), BL=Yellow(40,220,220)
    img[y0:ym, x0:xm] = (220, 40, 40)
    img[y0:ym, xm:x1] = (40, 220, 40)
    img[ym:y1, xm:x1] = (40, 40, 220)
    img[ym:y1, x0:xm] = (40, 220, 220)
    return img


def _work_to_full_rect(
    pts_work: np.ndarray,
    frame: PreprocessedFrame,
    coordinate_mode: str,
) -> np.ndarray:
    """Map working coordinates to full_res using frame mapping rules."""
    sx, sy = frame.scale_x, frame.scale_y
    out = np.empty_like(pts_work, dtype=np.float64)
    if coordinate_mode == "origin":
        out[:, 0] = pts_work[:, 0] / sx
        out[:, 1] = pts_work[:, 1] / sy
    else:
        out[:, 0] = (pts_work[:, 0] + 0.5) / sx - 0.5
        out[:, 1] = (pts_work[:, 1] + 0.5) / sy - 0.5
    return out


@pytest.mark.unit
@pytest.mark.parametrize("coordinate_mode", ["origin", "pixel_center"])
@pytest.mark.parametrize(
    "full_shape,work_shape,scale,pass_work,fail_work",
    [
        # 4000x3000 -> 1080x810 (scale=0.27, T_edge_work=20.0)
        (
            (3000, 4000),
            (810, 1080),
            0.27,
            np.array([[100.0, 100.0], [127.0, 100.0], [127.0, 127.0], [100.0, 127.0]]),
            np.array([[100.0, 100.0], [116.2, 100.0], [116.2, 116.2], [100.0, 116.2]]),
        ),
        # 320x240 -> 320x240 (scale=1.0, T_edge_work=5.926)
        (
            (240, 320),
            (240, 320),
            1.0,
            np.array([[20.0, 20.0], [32.0, 20.0], [32.0, 32.0], [20.0, 32.0]]),
            np.array([[20.0, 20.0], [25.0, 20.0], [25.0, 25.0], [20.0, 25.0]]),
        ),
        # 64x64 -> 64x64 (scale=1.0, T_edge_work=4.0, Phase 6 floor)
        (
            (64, 64),
            (64, 64),
            1.0,
            np.array([[10.0, 10.0], [16.0, 10.0], [16.0, 16.0], [10.0, 16.0]]),
            np.array([[10.0, 10.0], [13.0, 10.0], [13.0, 13.0], [10.0, 13.0]]),
        ),
    ],
)
def test_uniform_scaling_threshold_consistency(
    coordinate_mode: str,
    full_shape: tuple[int, int],
    work_shape: tuple[int, int],
    scale: float,
    pass_work: np.ndarray,
    fail_work: np.ndarray,
):
    """Verify uniform scaling (4000x3000, 320x240, 64x64) and working/full_res consistency."""
    frame = _make_frame_from_dims(
        full_shape=full_shape,
        working_shape=work_shape,
        scale_x=scale,
        scale_y=scale,
    )

    for pts_w, expected_valid in ((pass_work, True), (fail_work, False)):
        pts_f = _work_to_full_rect(pts_w, frame, coordinate_mode)
        res_w = validate_manual_corners(
            pts_w,
            frame=frame,
            coordinate_space="working",
            coordinate_mode=coordinate_mode,
        )
        res_f = validate_manual_corners(
            pts_f,
            frame=frame,
            coordinate_space="full_res",
            coordinate_mode=coordinate_mode,
        )
        assert res_w.is_valid is expected_valid
        assert res_f.is_valid is expected_valid
        assert res_w.diagnostics["s_lin"] == pytest.approx(scale)
        assert res_w.diagnostics["s_area"] == pytest.approx(scale * scale)
        if expected_valid:
            assert np.allclose(res_w.ordered_corners_working, res_f.ordered_corners_working, atol=1e-7)
            assert np.allclose(res_w.ordered_corners_full_res, res_f.ordered_corners_full_res, atol=1e-7)
            assert res_f.area_px2 == pytest.approx(res_w.area_px2 / (scale * scale), rel=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("coordinate_mode", ["origin", "pixel_center"])
@pytest.mark.parametrize(
    "quad_work,expected_valid",
    [
        # 1) Predominantly X-axis oriented quad (wide 40x8 in work -> area 320 >= 16, edge 8 >= 4)
        (np.array([[20.0, 20.0], [60.0, 20.0], [60.0, 28.0], [20.0, 28.0]]), True),
        # 2) Predominantly X-axis oriented quad failing Y-edge (40x3.5 -> edge 3.5 < 4.0)
        (np.array([[20.0, 20.0], [60.0, 20.0], [60.0, 23.5], [20.0, 23.5]]), False),
        # 3) Predominantly Y-axis oriented quad (tall 8x40 in work -> area 320 >= 16, edge 8 >= 4)
        (np.array([[20.0, 20.0], [28.0, 20.0], [28.0, 60.0], [20.0, 60.0]]), True),
        # 4) Predominantly Y-axis oriented quad failing X-edge (3.5x40 -> edge 3.5 < 4.0)
        (np.array([[20.0, 20.0], [23.5, 20.0], [23.5, 60.0], [20.0, 60.0]]), False),
        # 5) Diagonal rotated diamond/parallelogram under non-uniform scaling
        (np.array([[50.0, 30.0], [70.0, 50.0], [50.0, 70.0], [30.0, 50.0]]), True),
        # 6) Area check using s_area (6x5 rectangle: edges >= 4.0, but area=30; wait: 4.5x4.5=20.25 >= 16;
        # use 4.1x4.1? T_edge_work=4.0, T_area_work=16.0 -> any >=4x4 rect has area>=16;
        # tilt parallelogram with edges 4.5 and acute angle ~35 deg -> area = 4.5*4.5*sin(35)=11.6 < 16!)
        (np.array([[40.0, 40.0], [45.0, 40.0], [48.7, 42.6], [43.7, 42.6]]), False),
    ],
)
def test_non_uniform_scaling_consistency_and_s_area(
    coordinate_mode: str,
    quad_work: np.ndarray,
    expected_valid: bool,
):
    """Verify non-uniform scaling (scale_x != scale_y) keeps working and full_res outcomes identical."""
    # full: (400, 800), work: (200, 200) -> scale_x=0.25, scale_y=0.50 (s_lin=0.25, s_area=0.125)
    frame = _make_frame_from_dims(
        full_shape=(400, 800),
        working_shape=(200, 200),
        scale_x=0.25,
        scale_y=0.50,
    )
    quad_full = _work_to_full_rect(quad_work, frame, coordinate_mode)

    res_w = validate_manual_corners(
        quad_work,
        frame=frame,
        coordinate_space="working",
        coordinate_mode=coordinate_mode,
    )
    res_f = validate_manual_corners(
        quad_full,
        frame=frame,
        coordinate_space="full_res",
        coordinate_mode=coordinate_mode,
    )

    assert res_w.is_valid is expected_valid
    assert res_f.is_valid is expected_valid
    assert res_w.diagnostics["s_lin"] == pytest.approx(0.25)
    assert res_w.diagnostics["s_area"] == pytest.approx(0.125)
    assert res_w.diagnostics["T_area_full"] == pytest.approx(
        res_w.diagnostics["T_area_work"] / 0.125
    )

    if expected_valid:
        assert res_f.area_px2 == pytest.approx(res_w.area_px2 / 0.125, rel=1e-6)
        assert np.allclose(res_w.ordered_corners_working, res_f.ordered_corners_working, atol=1e-7)
        assert np.allclose(res_w.ordered_corners_full_res, res_f.ordered_corners_full_res, atol=1e-7)


@pytest.mark.unit
def test_phase6_full_res_homography_safety_floors_retained():
    """Verify full-res Phase 6 floors (1 px dist, 4 px edge, 16 px^2 area) reject tiny full-res quads."""
    # Synthetic upscaled frame: scale=4.0 (working 80x80, full_res 20x20)
    frame = _make_frame_from_dims(
        full_shape=(20, 20),
        working_shape=(80, 80),
        scale_x=4.0,
        scale_y=4.0,
    )
    # In working space: 12x12 square (edges 12 >= 4.0, area 144 >= 16.0),
    # but in full_res space: 3x3 square (edges 3.0 < 4.0 Phase 6 floor, area 9.0 < 16.0)
    tiny_full_equiv_work = np.array(
        [[16.0, 16.0], [28.0, 16.0], [28.0, 28.0], [16.0, 28.0]],
        dtype=np.float64,
    )
    res = validate_manual_corners(
        tiny_full_equiv_work,
        frame=frame,
        coordinate_space="working",
        min_edge_length_px=4.0,
        min_area_px2=16.0,
    )
    assert res.is_valid is False
    assert any("Phase 6 safety floor" in err for err in res.errors)


@pytest.mark.unit
def test_p0_identity_preservation_and_cw_ccw_handling():
    """Verify P0 maps to dst[0] even when P0 is not geometrically top-left, for CW & CCW."""
    scene = _make_quad_coded_scene(width=400, height=300, doc_box=(80, 60, 320, 240))
    pipeline = DocumentScannerPipeline()
    pipeline.prepare(scene)

    # Place P0 at bottom-right (Red quadrant), moving clockwise: BR -> BL -> TL -> TR
    cw_p0_br = np.array(
        [[319.0, 239.0], [80.0, 239.0], [80.0, 60.0], [319.0, 60.0]],
        dtype=np.float64,
    )
    scan_cw = pipeline.recalculate_from_corners(cw_p0_br, enhance=False)
    assert scan_cw.manual_override is True
    assert scan_cw.warped_image is not None
    # Since P0 is BR (Red=[40,40,220]), output TL pixel must be Red!
    tl_bgr = scan_cw.warped_image[10, 10]
    assert int(tl_bgr[2]) > 180 and int(tl_bgr[0]) < 80

    # Same P0 at BR, entered counterclockwise: BR -> TR -> TL -> BL
    ccw_p0_br = np.array(
        [[319.0, 239.0], [319.0, 60.0], [80.0, 60.0], [80.0, 239.0]],
        dtype=np.float64,
    )
    val_ccw = validate_manual_corners(ccw_p0_br, frame=pipeline.frame)
    assert val_ccw.is_valid is True
    assert val_ccw.was_reordered is True
    assert any("Counterclockwise" in w for w in val_ccw.warnings)
    assert np.allclose(val_ccw.ordered_corners_working[0], [319.0, 239.0])

    # scan(..., corners=...) must share identical P0-preserving behavior
    pipeline_direct = DocumentScannerPipeline()
    scan_direct = pipeline_direct.scan(scene, corners=ccw_p0_br, enhance=False)
    assert scan_direct.manual_override is True
    assert np.allclose(scan_direct.detection.corners_working[0], [319.0, 239.0])
    tl_direct = scan_direct.warped_image[10, 10]
    assert int(tl_direct[2]) > 180 and int(tl_direct[0]) < 80


@pytest.mark.unit
def test_crossed_corners_auto_reorder_and_invalid_geometries():
    """Verify crossed/bowtie, invalid geometries, auto_reorder=True, and policy conflicts."""
    frame = _make_frame_from_dims(
        full_shape=(600, 800),
        working_shape=(600, 800),
        scale_x=1.0,
        scale_y=1.0,
    )

    # Z-order crossed quad
    z_order = np.array([[100.0, 100.0], [500.0, 100.0], [100.0, 400.0], [500.0, 400.0]])
    strict_res = validate_manual_corners(z_order, frame=frame, auto_reorder=False)
    assert strict_res.is_valid is False
    assert any("self-intersecting" in e for e in strict_res.errors)

    with pytest.raises(GeometryError):
        validate_manual_corners(z_order, frame=frame, auto_reorder=False, raise_on_invalid=True)

    reordered_res = validate_manual_corners(z_order, frame=frame, auto_reorder=True)
    assert reordered_res.is_valid is True
    assert reordered_res.was_reordered is True
    assert np.allclose(
        reordered_res.ordered_corners_working,
        [[100.0, 100.0], [500.0, 100.0], [500.0, 400.0], [100.0, 400.0]],
    )

    with pytest.raises(ConfigurationError):
        validate_manual_corners(
            z_order, frame=frame, auto_reorder=True, orientation_policy="preserve"
        )

    # Out of bounds, non-finite, wrong shape, collinear, concave, extreme taper
    bad_cases = [
        np.array([[-5.0, 10.0], [200.0, 10.0], [200.0, 200.0], [10.0, 200.0]]),
        np.array([[10.0, 10.0], [np.nan, 10.0], [200.0, 200.0], [10.0, 200.0]]),
        np.array([[10.0, 10.0], [200.0, 10.0], [200.0, 200.0]]),
        np.array([[10.0, 10.0], [100.0, 10.0], [200.0, 10.0], [300.0, 10.0]]),
        np.array([[50.0, 50.0], [350.0, 50.0], [150.0, 120.0], [50.0, 350.0]]),  # concave
        np.array([[100.0, 100.0], [104.0, 100.0], [400.0, 400.0], [50.0, 400.0]]),  # taper < 0.08
    ]
    for bad in bad_cases:
        res = validate_manual_corners(bad, frame=frame)
        assert res.is_valid is False
        assert len(res.errors) >= 1

    # Soft warning for small area_ratio (< 0.03) that still passes hard geometric minimums
    small_ok = np.array([[50.0, 50.0], [100.0, 50.0], [100.0, 100.0], [50.0, 100.0]])
    soft_res = validate_manual_corners(small_ok, frame=frame)
    assert soft_res.is_valid is True
    assert any("area_ratio" in w for w in soft_res.warnings)


@pytest.mark.unit
def test_zero_redetection_during_manual_recalc_rotate_and_reenhance(monkeypatch):
    """Verify recalculate_from_corners, rotate, and re_enhance never re-run detection."""
    scene = _make_quad_coded_scene(width=640, height=480, doc_box=(100, 80, 540, 400))
    pipeline = DocumentScannerPipeline()
    initial_scan = pipeline.scan(scene, enhancement_mode="original")
    assert initial_scan.detection.success is True
    initial_conf = initial_scan.detection.confidence

    def _forbid(*args, **kwargs):
        raise AssertionError("Detection/edge/morphology stage must not re-run during manual ops.")

    monkeypatch.setattr(pipeline_mod, "detect_canny_edges", _forbid)
    monkeypatch.setattr(pipeline_mod, "bridge_edge_gaps", _forbid)
    monkeypatch.setattr(pipeline_mod, "run_document_detection", _forbid)

    manual_quad = np.array([[110.0, 90.0], [530.0, 90.0], [530.0, 390.0], [110.0, 390.0]])
    art = PipelineArtifacts()
    res1 = pipeline.recalculate_from_corners(manual_quad, enhance=True, artifacts=art)
    assert res1.manual_override is True
    # Automatic confidence is preserved, NOT set to 1.0
    assert res1.detection.confidence == pytest.approx(initial_conf)
    assert res1.detection.is_confident == initial_scan.detection.is_confident
    assert res1.detection.needs_manual_review == initial_scan.detection.needs_manual_review
    assert res1.detection.selected_candidate is initial_scan.detection.selected_candidate
    assert art.corner_overlay is not None
    assert art.warped_raw is not None

    # Rotate 90 CW then re-enhance repeatedly -> rotation must stay 90
    pre_rot_size = res1.output_size
    res_rot = pipeline.rotate(90, enhance=True, artifacts=art)
    assert res_rot.rotation_degrees == 90
    assert res_rot.output_size == (pre_rot_size[1], pre_rot_size[0])
    assert res_rot.warped_image.shape[:2] == (pre_rot_size[0], pre_rot_size[1])
    assert art.warped_raw.shape == res_rot.warped_image.shape

    res_clahe = pipeline.re_enhance(mode="clahe", artifacts=art)
    assert res_clahe.rotation_degrees == 90
    assert res_clahe.output_size == res_rot.output_size
    assert res_clahe.enhancement is not None and res_clahe.enhancement.mode == "clahe"
    assert res_clahe.enhancement.image.shape[:2] == res_rot.warped_image.shape[:2]

    res_otsu = pipeline.re_enhance(mode="otsu", artifacts=art)
    assert res_otsu.rotation_degrees == 90
    assert res_otsu.enhancement is not None and res_otsu.enhancement.is_binary is True
    assert res_otsu.enhancement.image.shape[:2] == res_rot.warped_image.shape[:2]
    assert np.array_equal(art.warped_raw, res_otsu.warped_image)

    # Relative rotation cycles 90 + 90 -> 180 -> 270 -> 0
    res_180 = pipeline.rotate(90, relative=True)
    assert res_180.rotation_degrees == 180
    assert res_180.output_size == pre_rot_size


@pytest.mark.unit
def test_compute_reset_corners_and_pipeline_reset_contracts():
    """Verify compute_reset_corners and reset_corners(recalculate=True/False) contracts."""
    scene = _make_quad_coded_scene(width=640, height=480, doc_box=(100, 80, 540, 400))
    pipeline = DocumentScannerPipeline()
    pipeline.scan(scene)

    work_r, full_r, src_kind = compute_reset_corners(
        pipeline.frame, initial_detection=pipeline.initial_detection
    )
    assert src_kind == "auto_detected"
    assert np.allclose(work_r, pipeline.initial_detection.corners_working)

    work_ins, _, ins_kind = compute_reset_corners(
        pipeline.frame, initial_detection=pipeline.initial_detection, to_inset=True
    )
    assert ins_kind == "inset_fallback"
    assert np.allclose(work_ins[0], [0.10 * 639.0, 0.10 * 479.0])

    # Manual edit + rotate, then reset_corners(recalculate=False) must clear stale warp
    pipeline.recalculate_from_corners(
        np.array([[120.0, 100.0], [500.0, 100.0], [500.0, 380.0], [120.0, 380.0]]),
        rotation_degrees=90,
    )
    art = PipelineArtifacts()
    reset_no_recalc = pipeline.reset_corners(recalculate=False, artifacts=art)
    assert isinstance(reset_no_recalc.detection, DetectionResult)
    assert reset_no_recalc.manual_override is False
    assert reset_no_recalc.warped_image is None
    assert reset_no_recalc.enhancement is None
    assert reset_no_recalc.output_size is None
    assert reset_no_recalc.rotation_degrees == 0
    assert art.corner_overlay is not None
    assert art.warped_raw is None
    assert pipeline.last_transformation is None

    # Now reset_corners(recalculate=True) restores full scan
    reset_recalc = pipeline.reset_corners(recalculate=True, artifacts=art)
    assert reset_recalc.manual_override is False
    assert reset_recalc.warped_image is not None
    assert reset_recalc.enhancement is not None
    assert art.warped_raw is not None


@pytest.mark.unit
def test_atomic_failure_preserves_state_and_caller_artifacts():
    """Verify failed manual ops, rotate, re_enhance, and scan leave caches & artifacts untouched."""
    scene = _make_quad_coded_scene(width=640, height=480, doc_box=(100, 80, 540, 400))
    pipeline = DocumentScannerPipeline()
    art = PipelineArtifacts()
    good_scan = pipeline.scan(scene, enhancement_mode="grayscale", artifacts=art)
    warped_snapshot = art.warped_raw.copy()
    corner_snapshot = art.corner_overlay.copy()
    timings_snapshot = copy.deepcopy(art.stage_timings_ms)

    # 1) Crossed corners fail recalculate_from_corners atomically
    crossed = np.array([[100.0, 80.0], [540.0, 80.0], [100.0, 400.0], [540.0, 400.0]])
    with pytest.raises(GeometryError):
        pipeline.recalculate_from_corners(crossed, artifacts=art)

    assert pipeline.manual_override is False
    assert np.array_equal(art.warped_raw, warped_snapshot)
    assert np.array_equal(art.corner_overlay, corner_snapshot)
    assert art.stage_timings_ms == timings_snapshot

    # 2) Invalid enhancement mode inside recalculate_from_corners must not commit corner_overlay or warped_raw
    manual_ok = np.array([[110.0, 90.0], [530.0, 90.0], [530.0, 390.0], [110.0, 390.0]])
    with pytest.raises(ConfigurationError):
        pipeline.recalculate_from_corners(
            manual_ok, enhance=True, enhancement_mode="nonexistent_mode", artifacts=art
        )

    assert pipeline.manual_override is False
    assert pipeline.last_scan_result is good_scan
    assert np.array_equal(art.warped_raw, warped_snapshot)
    assert np.array_equal(art.corner_overlay, corner_snapshot)

    # 3) Invalid rotate and re_enhance keep caches intact
    with pytest.raises(ConfigurationError):
        pipeline.rotate(45, artifacts=art)
    with pytest.raises(ConfigurationError):
        pipeline.re_enhance(mode="bad_mode", artifacts=art)
    assert pipeline.rotation_degrees == 0
    assert np.array_equal(art.warped_raw, warped_snapshot)

    # 4) Failed scan on blank image with raise_on_failure=True preserves caller artifacts
    blank = np.full((320, 400, 3), 128, dtype=np.uint8)
    blank_art = PipelineArtifacts()
    with pytest.raises(DetectionFailedError):
        pipeline.scan(blank, allow_fallback_quad=False, raise_on_failure=True, artifacts=blank_art)
    assert blank_art.preprocessed is None
    assert blank_art.warped_raw is None
    assert blank_art.corner_overlay is None


@pytest.mark.unit
def test_visualizer_overlays_and_stage_previews():
    """Verify render_corner_overlay, render_candidate_overlay, and render_stage_previews."""
    gray_img = np.full((240, 320), 180, dtype=np.uint8)
    gray_snap = gray_img.copy()
    corners = np.array([[0.0, 0.0], [319.0, 0.0], [319.0, 239.0], [0.0, 239.0]])
    corners_snap = corners.copy()

    overlay = render_corner_overlay(gray_img, corners)
    assert overlay.shape == (240, 320, 3)
    assert overlay.dtype == np.uint8
    assert np.array_equal(gray_img, gray_snap)
    assert np.array_equal(corners, corners_snap)
    assert not np.array_equal(overlay[0, 0], [180, 180, 180])

    cand = QuadCandidate(corners=corners, source="contour_raw", total_score=0.75)
    det = DetectionResult(
        success=True,
        corners_working=corners,
        confidence=0.75,
        is_confident=True,
        needs_manual_review=False,
        selected_candidate=cand,
        candidates=[cand],
    )
    cand_overlay = render_candidate_overlay(gray_img, det)
    assert cand_overlay.shape == (240, 320, 3)

    artifacts = PipelineArtifacts(
        sobel_magnitude=np.linspace(0.0, 255.0, 240 * 320, dtype=np.float32).reshape(240, 320),
        canny_edges=np.full((240, 320), 255, dtype=np.uint8),
        corner_overlay=overlay,
    )
    previews = render_stage_previews(artifacts, max_edge=160, to_rgb=True)
    assert set(previews.keys()) == {"sobel_magnitude", "canny_edges", "corner_overlay"}
    for preview in previews.values():
        assert preview.dtype == np.uint8
        assert preview.shape == (120, 160, 3)

    with pytest.raises(InvalidImageError):
        render_corner_overlay(np.zeros((10, 10), dtype=np.float32), corners)


@pytest.mark.unit
def test_validate_with_image_shape_only_and_angle_soft_warning():
    """Verify validation works with image_shape alone and emits soft angle warnings."""
    # frame=None with 4000x3000 full_res image_shape uses L_ref / 4000 = 0.27 uniform scale
    quad_full = np.array(
        [[400.0, 400.0], [1200.0, 400.0], [1200.0, 1200.0], [400.0, 1200.0]],
        dtype=np.float64,
    )
    res = validate_manual_corners(
        quad_full,
        image_shape=(3000, 4000),
        coordinate_space="full_res",
    )
    assert res.is_valid is True
    assert res.diagnostics["scale_x"] == pytest.approx(0.27)
    assert res.diagnostics["T_edge_full_bound"] == pytest.approx(20.0 / 0.27)

    # Parallelogram with ~18 deg acute angle (> 5 deg hard limit, < 25 deg soft warning)
    skewed = np.array(
        [[100.0, 200.0], [400.0, 200.0], [650.0, 285.0], [350.0, 285.0]],
        dtype=np.float64,
    )
    res_skew = validate_manual_corners(skewed, image_shape=(600, 800), coordinate_space="working")
    assert res_skew.is_valid is True
    assert any("outside typical" in w for w in res_skew.warnings)


_ALL_24_PERMUTATIONS = list(itertools.permutations(range(4)))


@pytest.mark.unit
@pytest.mark.parametrize("perm", _ALL_24_PERMUTATIONS, ids=[f"perm_{''.join(map(str, p))}" for p in _ALL_24_PERMUTATIONS])
def test_exhaustive_24_permutations_auto_reorder_canonical_consistency(perm: tuple[int, ...]):
    """Verify all 4! = 24 permutations of a valid convex quad validate and canonicalize identically."""
    frame = _make_frame_from_dims(
        full_shape=(1500, 2000),
        working_shape=(810, 1080),
        scale_x=0.54,
        scale_y=0.54,
    )
    # Asymmetric tilted landscape trapezoid so canonical TL/TR/BR/BL orientation is unique
    canonical_work = np.array(
        [[110.0, 75.0], [490.0, 95.0], [520.0, 425.0], [95.0, 390.0]],
        dtype=np.float64,
    )
    permuted = canonical_work[list(perm)]

    res = validate_manual_corners(permuted, frame=frame, auto_reorder=True)

    assert isinstance(res, ManualValidationResult)
    assert res.is_valid is True
    assert res.errors == ()
    assert res.ordered_corners_working is not None
    assert res.ordered_corners_full_res is not None
    assert res.was_reordered is (perm != (0, 1, 2, 3))

    # Every permutation yields exact canonical [TL, TR, BR, BL] order without losing/duplicating vertices
    assert np.allclose(res.ordered_corners_working, canonical_work, atol=1e-12)
    assert np.allclose(res.ordered_corners_full_res, canonical_work / 0.54, atol=1e-9)

    expected_sorted = np.array(
        sorted((float(x), float(y)) for x, y in canonical_work), dtype=np.float64
    )
    actual_sorted = np.array(
        sorted((float(x), float(y)) for x, y in res.ordered_corners_working), dtype=np.float64
    )
    assert np.allclose(actual_sorted, expected_sorted, atol=1e-12)
    assert res.area_px2 == pytest.approx(129600.0, rel=1e-9)
    assert res.edge_lengths_px is not None and len(res.edge_lengths_px) == 4
    assert res.interior_angles_deg is not None and len(res.interior_angles_deg) == 4
    assert res.taper_ratio is not None and res.taper_ratio > 0.80


@pytest.mark.unit
def test_detect_document_include_sobel_populates_and_clears_artifacts():
    """Verify detect_document(include_sobel=...) uses detect_sobel_edges and prevents stale artifacts."""
    scene_a = _make_quad_coded_scene(width=800, height=600)
    scene_b = _make_quad_coded_scene(width=640, height=480, doc_box=(100, 80, 540, 400))
    pipe = DocumentScannerPipeline()
    shared_art = PipelineArtifacts()

    # 1) Default include_sobel=False leaves Sobel artifacts unset
    det_no_sobel = pipe.detect_document(scene_a, include_sobel=False, artifacts=shared_art)
    assert det_no_sobel.success is True
    assert shared_art.sobel_gx is None
    assert shared_art.sobel_gy is None
    assert shared_art.sobel_magnitude is None
    assert shared_art.sobel_orientation is None
    assert "sobel" not in shared_art.stage_timings_ms

    # 2) Detached helper returns SobelResult when include_sobel=True
    assert pipe.frame is not None
    _, detached_sobel, _, _, _, _, _ = pipe._run_detection_detached(
        pipe.frame,
        include_sobel=True,
        fallback_to_manual=None,
        coordinate_mode="origin",
    )
    assert isinstance(detached_sobel, SobelResult)

    # 3) detect_document(include_sobel=True) succeeds, populates artifacts, and preserves detection
    det_sobel = pipe.detect_document(include_sobel=True, artifacts=shared_art)
    assert det_sobel.success is True
    assert det_sobel.confidence == pytest.approx(det_no_sobel.confidence)
    assert np.allclose(det_sobel.corners_working, det_no_sobel.corners_working)
    assert np.allclose(det_sobel.corners_full_res, det_no_sobel.corners_full_res)

    expected_shape_a = pipe.frame.padded_shape
    for target_art in (shared_art, pipe.last_artifacts):
        assert target_art is not None
        assert target_art.sobel_gx is not None and target_art.sobel_gx.shape == expected_shape_a
        assert target_art.sobel_gy is not None and target_art.sobel_gy.shape == expected_shape_a
        assert (
            target_art.sobel_magnitude is not None
            and target_art.sobel_magnitude.shape == expected_shape_a
            and target_art.sobel_magnitude.dtype == np.uint8
        )
        assert (
            target_art.sobel_orientation is not None
            and target_art.sobel_orientation.shape == expected_shape_a
            and target_art.sobel_orientation.dtype == np.float32
        )
        assert "sobel" in target_art.stage_timings_ms
    assert "sobel_magnitude" in render_stage_previews(shared_art, max_edge=200, to_rgb=True)

    # 4) Invalid include_sobel and failed new-source detect_document keep Sobel artifacts intact
    prev_mag_snapshot = shared_art.sobel_magnitude.copy()
    prev_sobel_ms = shared_art.stage_timings_ms["sobel"]
    with pytest.raises(ConfigurationError, match="include_sobel"):
        pipe.detect_document(include_sobel="yes", artifacts=shared_art)  # type: ignore[arg-type]
    with pytest.raises(ImageLoadError):
        pipe.detect_document(b"not-a-valid-image", include_sobel=True, artifacts=shared_art)
    assert np.array_equal(shared_art.sobel_magnitude, prev_mag_snapshot)
    assert shared_art.stage_timings_ms["sobel"] == prev_sobel_ms

    # 5) Downstream recalculate_from_corners, rotate, and re_enhance preserve Sobel artifacts
    assert det_sobel.corners_working is not None
    pipe.recalculate_from_corners(
        det_sobel.corners_working,
        enhancement_mode="original",
        artifacts=shared_art,
    )
    assert np.array_equal(shared_art.sobel_magnitude, prev_mag_snapshot)
    assert shared_art.stage_timings_ms["sobel"] == prev_sobel_ms
    pipe.rotate(90, artifacts=shared_art)
    assert np.array_equal(shared_art.sobel_magnitude, prev_mag_snapshot)
    assert shared_art.stage_timings_ms["sobel"] == prev_sobel_ms
    pipe.re_enhance(mode="otsu", artifacts=shared_art)
    assert np.array_equal(shared_art.sobel_magnitude, prev_mag_snapshot)
    assert shared_art.stage_timings_ms["sobel"] == prev_sobel_ms

    # 6) Repeated detection with include_sobel=False clears stale Sobel artifacts on shared_art
    det_cleared = pipe.detect_document(include_sobel=False, artifacts=shared_art)
    assert det_cleared.success is True
    for target_art in (shared_art, pipe.last_artifacts):
        assert target_art is not None
        assert target_art.sobel_gx is None
        assert target_art.sobel_gy is None
        assert target_art.sobel_magnitude is None
        assert target_art.sobel_orientation is None
        assert "sobel" not in target_art.stage_timings_ms

    # 7) Repeated detection on a differently sized image replaces Sobel shapes cleanly
    det_b = pipe.detect_document(scene_b, include_sobel=True, artifacts=shared_art)
    assert det_b.success is True
    assert pipe.frame is not None
    expected_shape_b = pipe.frame.padded_shape
    assert expected_shape_b != expected_shape_a
    assert shared_art.sobel_magnitude is not None
    assert shared_art.sobel_magnitude.shape == expected_shape_b

    # 8) Automatic scan() after Sobel detection clears stale Sobel artifacts on shared_art
    scan_res = pipe.scan(enhancement_mode="original", artifacts=shared_art)
    assert scan_res.warped_image is not None
    assert shared_art.sobel_gx is None
    assert shared_art.sobel_magnitude is None
    assert "sobel" not in shared_art.stage_timings_ms

    # 9) prepare() with a new image clears all stale downstream artifacts & timings on shared_art
    pipe.detect_document(scene_a, include_sobel=True, artifacts=shared_art)
    assert shared_art.sobel_magnitude is not None
    pipe.prepare(scene_b, artifacts=shared_art)
    assert shared_art.sobel_gx is None
    assert shared_art.sobel_magnitude is None
    assert shared_art.canny_edges is None
    assert shared_art.morphology_edges is None
    assert shared_art.contour_overlay is None
    assert shared_art.corner_overlay is None
    assert shared_art.warped_raw is None
    assert set(shared_art.stage_timings_ms.keys()) == {"preprocessing"}


@pytest.mark.unit
def test_prepare_resets_all_downstream_artifacts_and_preserves_atomicity():
    """Verify prepare() clears every downstream artifact/timing on success and preserves on failure."""
    scene_a = _make_quad_coded_scene(width=800, height=600)
    scene_b = _make_quad_coded_scene(width=640, height=480, doc_box=(100, 80, 540, 400))
    pipe = DocumentScannerPipeline()
    shared_art = PipelineArtifacts()

    det = pipe.detect_document(scene_a, include_sobel=True, artifacts=shared_art)
    assert det.success is True and det.corners_working is not None
    scan_res = pipe.recalculate_from_corners(
        det.corners_working,
        enhancement_mode="otsu",
        artifacts=shared_art,
    )
    assert scan_res.warped_image is not None

    # All upstream & downstream artifact fields and multiple stage timings are populated
    assert shared_art.preprocessed is not None
    assert shared_art.sobel_gx is not None
    assert shared_art.sobel_gy is not None
    assert shared_art.sobel_magnitude is not None
    assert shared_art.sobel_orientation is not None
    assert shared_art.canny_edges is not None
    assert shared_art.morphology_edges is not None
    assert shared_art.contour_overlay is not None
    assert shared_art.corner_overlay is not None
    assert shared_art.warped_raw is not None
    assert {"sobel", "canny", "morphology", "transformation", "enhancement", "scanner_total"}.issubset(
        shared_art.stage_timings_ms.keys()
    )

    prev_frame = pipe.frame
    prev_scan = pipe.last_scan_result
    prev_canny = shared_art.canny_edges.copy()
    prev_warped = shared_art.warped_raw.copy()
    prev_timings = dict(shared_art.stage_timings_ms)

    # Failed prepare() must leave pipeline state and caller-owned artifacts untouched
    with pytest.raises(ImageLoadError):
        pipe.prepare(b"corrupt-image-bytes", artifacts=shared_art)

    assert pipe.frame is prev_frame
    assert pipe.last_scan_result is prev_scan
    assert shared_art.preprocessed is prev_frame
    assert np.array_equal(shared_art.canny_edges, prev_canny)
    assert np.array_equal(shared_art.warped_raw, prev_warped)
    assert shared_art.stage_timings_ms == prev_timings

    # Successful prepare() with a new image clears all downstream artifacts & obsolete timings
    new_frame = pipe.prepare(scene_b, artifacts=shared_art)
    assert pipe.frame is new_frame
    assert pipe.last_scan_result is None
    assert shared_art.preprocessed is new_frame
    assert shared_art.sobel_gx is None
    assert shared_art.sobel_gy is None
    assert shared_art.sobel_magnitude is None
    assert shared_art.sobel_orientation is None
    assert shared_art.canny_edges is None
    assert shared_art.morphology_edges is None
    assert shared_art.contour_overlay is None
    assert shared_art.corner_overlay is None
    assert shared_art.warped_raw is None
    assert set(shared_art.stage_timings_ms.keys()) == {"preprocessing"}
    assert shared_art.stage_timings_ms["preprocessing"] >= 0.0
