"""Integration tests for Phase 8 DocumentScannerPipeline and Phase 10 export handoff."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import io
import sys
import time
import tracemalloc

import cv2
import numpy as np
from PIL import Image
import pytest

from src.detection.contours import detect_quad_candidates
from src.export import DocumentExportManager, export_image_bytes, export_pdf_bytes
from src.scanner import DocumentScannerPipeline, render_stage_previews
from src.utils.types import PipelineArtifacts, ScanResult


def _make_exif6_shadowed_doc_bytes() -> bytes:
    """Create a deterministic EXIF-6 off-center shadowed document JPEG."""
    height, width = 900, 1200
    upright = np.full((height, width, 3), 25, dtype=np.uint8)
    x0, y0, x1, y1 = 560, 340, 1140, 840
    doc_w, doc_h = x1 - x0, y1 - y0

    reflectance = np.full((doc_h, doc_w, 3), 0.94, dtype=np.float32)
    for y in range(45, doc_h - 90, 42):
        cv2.line(reflectance, (30, y), (doc_w - 30, y), (0.10, 0.10, 0.10), thickness=4)
    cv2.rectangle(
        reflectance,
        (doc_w - 130, doc_h - 95),
        (doc_w - 40, doc_h - 35),
        (0.12, 0.12, 0.85),
        -1,
    )
    grad = np.linspace(242.0, 88.0, doc_w, dtype=np.float32)[None, :, None]
    upright[y0:y1, x0:x1] = np.clip(np.round(reflectance * grad), 0.0, 255.0).astype(np.uint8)

    raw_pil = Image.fromarray(upright, mode="RGB").transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=96)
    return buf.getvalue()


@pytest.mark.integration
def test_phase8_exif6_scan_and_phase10_export_integration():
    """Verify end-to-end EXIF-6 scan() populates ScanResult/artifacts and exports to PNG & PDF."""
    jpeg_bytes = _make_exif6_shadowed_doc_bytes()
    pipeline = DocumentScannerPipeline()
    artifacts = PipelineArtifacts()

    scan_res = pipeline.scan(
        jpeg_bytes,
        enhancement_mode="otsu",
        enhancement_kwargs={"shadow_correction": True, "despeckle": True},
        artifacts=artifacts,
    )
    assert isinstance(scan_res, ScanResult)
    assert scan_res.detection.success is True
    assert scan_res.manual_override is False
    assert scan_res.warped_image is not None
    assert scan_res.enhancement is not None and scan_res.enhancement.is_binary is True
    assert scan_res.final_image is scan_res.enhancement.image
    assert artifacts.corner_overlay is not None
    assert artifacts.warped_raw is not None
    assert "scanner_total" in artifacts.stage_timings_ms

    previews = render_stage_previews(artifacts, max_edge=400, to_rgb=True)
    assert {"working", "canny_edges", "morphology_edges", "corner_overlay", "warped_raw"}.issubset(
        previews.keys()
    )

    png_res = export_image_bytes(scan_res, fmt="png")
    assert png_res.data.startswith(b"\x89PNG\r\n\x1a\n")

    pdf_res = export_pdf_bytes([scan_res])
    assert pdf_res.data.startswith(b"%PDF-")
    assert pdf_res.page_count == 1


@pytest.mark.integration
def test_phase8_fallback_manual_fullres_rotate_reenhance_reset_and_manager():
    """Verify blank fallback, full-res manual adjustment, rotate, re-enhance, reset, and queue."""
    # 1) Blank image fallback contract
    blank = np.full((320, 420, 3), 128, dtype=np.uint8)
    blank_pipe = DocumentScannerPipeline()
    no_warp = blank_pipe.scan(blank, allow_fallback_quad=False)
    assert no_warp.detection.success is False
    assert no_warp.detection.fallback_used is True
    assert no_warp.detection.corners_working is not None
    assert no_warp.warped_image is None
    assert blank_pipe.frame is not None

    with_fallback = blank_pipe.scan(blank, allow_fallback_quad=True, enhancement_mode="original")
    assert with_fallback.warped_image is not None
    assert with_fallback.detection.fallback_used is True

    # 2) High-res 2000x2600 document -> auto scan -> full_res manual tweak -> rotate -> re_enhance -> reset
    high_res = np.full((2000, 2600, 3), 30, dtype=np.uint8)
    trap = np.array([[500, 260], [2100, 310], [2250, 1740], [360, 1680]], dtype=np.int32)
    cv2.fillConvexPoly(high_res, trap.reshape(-1, 1, 2), (235, 237, 240))
    for y in range(440, 1540, 90):
        cv2.line(high_res, (620, y), (1950, y), (25, 25, 25), thickness=8)

    pipe = DocumentScannerPipeline()
    auto_scan = pipe.scan(high_res, enhancement_mode="grayscale")
    assert auto_scan.detection.success is True
    assert auto_scan.manual_override is False
    auto_conf = auto_scan.detection.confidence

    manual_full = np.array(
        [[510.0, 270.0], [2090.0, 320.0], [2230.0, 1720.0], [380.0, 1660.0]],
        dtype=np.float64,
    )
    manual_scan = pipe.recalculate_from_corners(
        manual_full,
        coordinate_space="full_res",
        enhancement_mode="clahe",
    )
    assert manual_scan.manual_override is True
    assert manual_scan.detection.confidence == pytest.approx(auto_conf)
    assert manual_scan.detection.confidence < 1.0
    assert manual_scan.enhancement is not None and manual_scan.enhancement.mode == "clahe"

    rot_scan = pipe.rotate(90)
    assert rot_scan.rotation_degrees == 90
    assert rot_scan.output_size == (manual_scan.output_size[1], manual_scan.output_size[0])

    bin_scan = pipe.re_enhance(mode="adaptive_gaussian")
    assert bin_scan.rotation_degrees == 90
    assert bin_scan.output_size == rot_scan.output_size
    assert bin_scan.enhancement is not None and bin_scan.enhancement.is_binary is True
    assert set(np.unique(bin_scan.final_image).tolist()).issubset({0, 255})

    # Hand off both auto and manual ScanResults to Phase 10 DocumentExportManager
    mgr = DocumentExportManager()
    p1 = mgr.add_page(auto_scan, title="Auto Page")
    p2 = mgr.add_page(bin_scan, title="Manual Page")
    assert p1.metadata["manual_override"] is False
    assert p2.metadata["manual_override"] is True
    combined_pdf = mgr.export_pdf_bytes()
    assert combined_pdf.data.startswith(b"%PDF-")
    assert combined_pdf.page_count == 2

    # Reset restores automatic corners and 0-degree rotation
    reset_scan = pipe.reset_corners(recalculate=True)
    assert reset_scan.manual_override is False
    assert reset_scan.rotation_degrees == 0
    assert np.allclose(
        reset_scan.detection.corners_working,
        pipe.initial_detection.corners_working,
    )


@pytest.mark.integration
def test_phase8_manual_recalc_rotate_reenhance_direct_export_integration():
    """Verify direct PNG/PDF and queue export from recalculate_from_corners, rotate, and re_enhance."""
    scene = np.full((900, 1200, 3), 25, dtype=np.uint8)
    # Off-center tilted rectangular sheet (wider than tall: 560 x 360) with text lines & red stamp
    sheet_pts = np.array([[420, 260], [980, 275], [970, 635], [410, 620]], dtype=np.int32)
    cv2.fillConvexPoly(scene, sheet_pts.reshape(-1, 1, 2), (235, 236, 238))
    for y in range(320, 560, 45):
        cv2.line(scene, (470, y), (920, y), (25, 25, 25), thickness=4)
    cv2.rectangle(scene, (860, 540), (940, 600), (30, 30, 210), -1)

    pipe = DocumentScannerPipeline()
    pipe.prepare(scene)
    manual_work = np.array(
        [[420.0 * 0.9, 260.0 * 0.9], [980.0 * 0.9, 275.0 * 0.9], [970.0 * 0.9, 635.0 * 0.9], [410.0 * 0.9, 620.0 * 0.9]],
        dtype=np.float64,
    )

    mgr = DocumentExportManager()

    # 1) recalculate_from_corners() -> PNG & PDF export
    recalc_res = pipe.recalculate_from_corners(
        manual_work,
        coordinate_space="working",
        enhancement_mode="original",
    )
    assert recalc_res.manual_override is True
    assert recalc_res.output_size is not None
    recalc_png = export_image_bytes(recalc_res, fmt="png")
    assert recalc_png.data.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(recalc_png.data)) as decoded_recalc:
        assert decoded_recalc.size == recalc_res.output_size
        assert decoded_recalc.mode == "RGB"
        assert np.array_equal(np.asarray(decoded_recalc), recalc_res.final_image[:, :, ::-1])
    recalc_pdf = export_pdf_bytes([recalc_res])
    assert recalc_pdf.data.startswith(b"%PDF-")
    assert recalc_pdf.page_count == 1
    q_recalc = mgr.add_page(recalc_res, title="Recalculated")
    assert q_recalc.metadata["manual_override"] is True

    # 2) rotate(90) -> PNG & PDF export (dimensions swapped 90 deg CW)
    rot_res = pipe.rotate(90)
    assert rot_res.manual_override is True
    assert rot_res.rotation_degrees == 90
    assert rot_res.output_size == (recalc_res.output_size[1], recalc_res.output_size[0])
    rot_png = export_image_bytes(rot_res, fmt="png")
    assert rot_png.data.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(rot_png.data)) as decoded_rot:
        assert decoded_rot.size == rot_res.output_size
        assert np.array_equal(np.asarray(decoded_rot), rot_res.final_image[:, :, ::-1])
    rot_pdf = export_pdf_bytes([rot_res])
    assert rot_pdf.data.startswith(b"%PDF-")
    assert rot_pdf.page_count == 1
    q_rot = mgr.add_page(rot_res, title="Rotated 90")
    assert q_rot.metadata["manual_override"] is True

    # 3) re_enhance(mode="otsu") -> PNG & PDF export (90 deg rotation & binary state preserved)
    enh_res = pipe.re_enhance(mode="otsu")
    assert enh_res.manual_override is True
    assert enh_res.rotation_degrees == 90
    assert enh_res.output_size == rot_res.output_size
    assert enh_res.enhancement is not None and enh_res.enhancement.is_binary is True
    enh_png = export_image_bytes(enh_res, fmt="png")
    assert enh_png.data.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(enh_png.data)) as decoded_enh:
        assert decoded_enh.size == enh_res.output_size
        assert decoded_enh.mode == "L"
        enh_arr = np.asarray(decoded_enh)
        assert set(np.unique(enh_arr).tolist()).issubset({0, 255})
        assert np.array_equal(enh_arr, enh_res.final_image)
    enh_pdf = export_pdf_bytes([enh_res])
    assert enh_pdf.data.startswith(b"%PDF-")
    assert enh_pdf.page_count == 1
    q_enh = mgr.add_page(enh_res, title="Enhanced Otsu")
    assert q_enh.enhancement_mode == "otsu"
    assert q_enh.metadata["manual_override"] is True
    assert q_enh.metadata["is_binary"] is True

    combined_pdf = mgr.export_pdf_bytes()
    assert combined_pdf.data.startswith(b"%PDF-")
    assert combined_pdf.page_count == 3


@pytest.mark.integration
def test_phase8_detect_document_with_sobel_and_stage_previews():
    """Verify detect_document(include_sobel=True) populates stage previews end-to-end."""
    jpeg_bytes = _make_exif6_shadowed_doc_bytes()
    pipe = DocumentScannerPipeline()
    artifacts = PipelineArtifacts()

    det = pipe.detect_document(jpeg_bytes, include_sobel=True, artifacts=artifacts)
    assert det.success is True
    assert artifacts.sobel_gx is not None
    assert artifacts.sobel_gy is not None
    assert artifacts.sobel_magnitude is not None
    assert artifacts.sobel_orientation is not None
    assert "sobel" in artifacts.stage_timings_ms

    previews = render_stage_previews(artifacts, max_edge=400, to_rgb=True)
    assert {
        "working",
        "sobel_magnitude",
        "canny_edges",
        "morphology_edges",
        "corner_overlay",
    }.issubset(previews.keys())

def _make_performance_scene(height: int = 800, width: int = 1000) -> np.ndarray:
    """Create a deterministic off-centre document scene for timing contracts."""
    image = np.full((height, width, 3), 28, dtype=np.uint8)
    corners = np.array(
        [
            [int(width * 0.16), int(height * 0.14)],
            [int(width * 0.83), int(height * 0.17)],
            [int(width * 0.80), int(height * 0.86)],
            [int(width * 0.13), int(height * 0.82)],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(image, corners, (238, 239, 241))
    for y in range(int(height * 0.25), int(height * 0.75), max(24, height // 14)):
        cv2.line(
            image,
            (int(width * 0.22), y),
            (int(width * 0.74), y),
            (24, 24, 24),
            thickness=3,
        )
    cv2.rectangle(
        image,
        (int(width * 0.65), int(height * 0.70)),
        (int(width * 0.74), int(height * 0.77)),
        (25, 25, 210),
        thickness=-1,
    )
    return image


def _assert_finite_nonnegative_timings(timings: dict[str, float]) -> None:
    """Assert every recorded stage duration is a finite non-negative millisecond value."""
    assert timings
    for stage, duration in timings.items():
        assert isinstance(stage, str) and stage
        assert np.isfinite(duration), (stage, duration)
        assert duration >= 0.0, (stage, duration)


@pytest.mark.integration
def test_e2e5_pipeline_stage_and_export_timing_contracts():
    """Verify shared, detached, and export timing lifecycles without latency thresholds."""
    scene = _make_performance_scene()
    pipeline = DocumentScannerPipeline()
    artifacts = PipelineArtifacts()

    prepared = pipeline.prepare(scene, artifacts=artifacts)
    assert prepared is pipeline.frame
    assert "preprocessing" in artifacts.stage_timings_ms
    _assert_finite_nonnegative_timings(artifacts.stage_timings_ms)

    scanned = pipeline.scan(
        enhancement_mode="adaptive_gaussian",
        artifacts=artifacts,
    )
    assert scanned.detection.success is True
    assert scanned.warped_image is not None
    assert scanned.enhancement is not None
    assert artifacts.stage_timings_ms["scanner_total"] == pytest.approx(
        scanned.total_timing_ms
    )
    assert {"preprocessing", "detection_candidates", "transformation", "enhancement",
            "scanner_total"}.issubset(artifacts.stage_timings_ms)
    assert "export" not in artifacts.stage_timings_ms
    _assert_finite_nonnegative_timings(artifacts.stage_timings_ms)

    previous_total = scanned.total_timing_ms
    previous_result = scanned
    reenhanced = pipeline.re_enhance(
        mode="clahe",
        preserve_color_clahe=True,
        artifacts=artifacts,
    )
    assert reenhanced is not previous_result
    assert scanned.total_timing_ms == previous_total
    assert reenhanced.enhancement is not None
    assert artifacts.stage_timings_ms["scanner_total"] == pytest.approx(
        reenhanced.total_timing_ms
    )
    assert "preprocessing" in artifacts.stage_timings_ms
    _assert_finite_nonnegative_timings(artifacts.stage_timings_ms)

    detached = pipeline.re_enhance(mode="otsu")
    assert detached is not reenhanced
    assert detached.enhancement is not None
    assert set(detached.artifacts.stage_timings_ms) == {
        "enhancement",
        "scanner_total",
    }
    _assert_finite_nonnegative_timings(detached.artifacts.stage_timings_ms)

    before_export_total = artifacts.stage_timings_ms["scanner_total"]
    png = export_image_bytes(reenhanced, fmt="png", artifacts=artifacts)
    assert png.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert np.isfinite(png.timing_ms) and png.timing_ms >= 0.0
    assert artifacts.stage_timings_ms["export"] == pytest.approx(png.timing_ms)
    assert artifacts.stage_timings_ms["scanner_total"] == before_export_total

    jpeg = export_image_bytes(reenhanced, fmt="jpeg")
    assert jpeg.data.startswith(b"\xff\xd8")
    assert np.isfinite(jpeg.timing_ms) and jpeg.timing_ms >= 0.0
    pdf = export_pdf_bytes([reenhanced])
    assert pdf.data.startswith(b"%PDF-")
    assert pdf.page_count == 1
    assert np.isfinite(pdf.timing_ms) and pdf.timing_ms >= 0.0
    # Export calls without the explicit shared artifact object are independent.
    assert artifacts.stage_timings_ms["export"] == pytest.approx(png.timing_ms)

    direct = DocumentScannerPipeline().scan(
        scene,
        enhancement_mode="grayscale",
    )
    assert direct.detection.success is True
    assert "preprocessing" not in direct.artifacts.stage_timings_ms
    assert "scanner_total" in direct.artifacts.stage_timings_ms
    assert "export" not in direct.artifacts.stage_timings_ms
    _assert_finite_nonnegative_timings(direct.artifacts.stage_timings_ms)


@pytest.mark.integration
def test_e2e5_conditional_stage_timings_sobel_hough_and_failure():
    """Verify conditional Sobel/Hough timings and absent downstream stages on failure."""
    scene = _make_performance_scene()
    pipeline = DocumentScannerPipeline()
    pipeline.prepare(scene)
    artifacts = PipelineArtifacts()

    without_sobel = pipeline.detect_document(include_sobel=False, artifacts=artifacts)
    assert without_sobel.success is True
    assert "sobel" not in artifacts.stage_timings_ms
    assert artifacts.sobel_gx is None
    assert artifacts.sobel_gy is None

    with_sobel = pipeline.detect_document(include_sobel=True, artifacts=artifacts)
    assert with_sobel.success is True
    assert "sobel" in artifacts.stage_timings_ms
    assert artifacts.sobel_gx is not None
    assert artifacts.sobel_gy is not None
    assert np.isfinite(artifacts.stage_timings_ms["sobel"])
    assert artifacts.stage_timings_ms["sobel"] >= 0.0

    without_sobel_again = pipeline.detect_document(include_sobel=False, artifacts=artifacts)
    assert without_sobel_again.success is True
    assert "sobel" not in artifacts.stage_timings_ms
    assert artifacts.sobel_gx is None
    assert artifacts.sobel_gy is None

    frame = pipeline.frame
    assert frame is not None
    edge_map = np.zeros(frame.padded_bgr.shape[:2], dtype=np.uint8)
    h, w = edge_map.shape
    cv2.rectangle(
        edge_map,
        (int(w * 0.15), int(h * 0.15)),
        (int(w * 0.85), int(h * 0.85)),
        255,
        thickness=3,
    )

    contour_result = detect_quad_candidates(
        edge_map,
        frame=frame,
        hough_trigger="when_empty",
        artifacts=PipelineArtifacts(),
    )
    assert contour_result.success is True
    assert contour_result.hough_used is False
    assert "hough" not in contour_result.timing_ms
    assert np.isfinite(contour_result.timing_ms["detection_candidates"])
    assert contour_result.timing_ms["detection_candidates"] >= 0.0

    always_artifacts = PipelineArtifacts()
    always_result = detect_quad_candidates(
        edge_map,
        frame=frame,
        hough_trigger="always",
        artifacts=always_artifacts,
    )
    assert always_result.hough_used is True
    assert "hough" in always_artifacts.stage_timings_ms
    assert np.isfinite(always_artifacts.stage_timings_ms["hough"])
    assert always_artifacts.stage_timings_ms["hough"] >= 0.0

    sparse_edges = np.zeros_like(edge_map)
    sparse_artifacts = PipelineArtifacts()
    empty_result = detect_quad_candidates(
        sparse_edges,
        frame=frame,
        hough_trigger="when_empty",
        artifacts=sparse_artifacts,
    )
    assert empty_result.success is False
    assert empty_result.hough_used is True
    assert "hough" in sparse_artifacts.stage_timings_ms
    assert np.isfinite(sparse_artifacts.stage_timings_ms["hough"])
    assert sparse_artifacts.stage_timings_ms["hough"] >= 0.0

    blank = np.full((320, 420, 3), 128, dtype=np.uint8)
    failed_artifacts = PipelineArtifacts()
    failed = DocumentScannerPipeline().scan(
        blank,
        allow_fallback_quad=False,
        enhance=True,
        artifacts=failed_artifacts,
    )
    assert failed.detection.success is False
    assert failed.warped_image is None
    assert failed.enhancement is None
    assert "transformation" not in failed_artifacts.stage_timings_ms
    assert "enhancement" not in failed_artifacts.stage_timings_ms
    assert "scanner_total" in failed_artifacts.stage_timings_ms
    _assert_finite_nonnegative_timings(failed_artifacts.stage_timings_ms)

    no_enhancement_artifacts = PipelineArtifacts()
    no_enhancement = DocumentScannerPipeline().scan(
        scene,
        enhance=False,
        artifacts=no_enhancement_artifacts,
    )
    assert no_enhancement.detection.success is True
    assert no_enhancement.warped_image is not None
    assert no_enhancement.enhancement is None
    assert "transformation" in no_enhancement_artifacts.stage_timings_ms
    assert "enhancement" not in no_enhancement_artifacts.stage_timings_ms


@pytest.mark.integration
def test_e2e5_high_resolution_pipeline_and_export_timing_contract():
    """Verify full-resolution retention, bounded working size, and export timing at 12 MP."""
    height, width = 4000, 3000
    high_res = np.full((height, width, 3), 26, dtype=np.uint8)
    corners = np.array(
        [[420, 380], [2580, 420], [2520, 3540], [360, 3480]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(high_res, corners, (239, 240, 242))
    for y in range(650, 3300, 260):
        cv2.line(high_res, (650, y), (2350, y), (22, 22, 22), thickness=8)

    pipeline = DocumentScannerPipeline()
    artifacts = PipelineArtifacts()
    frame = pipeline.prepare(high_res, artifacts=artifacts)
    assert frame.full_res_shape == (4000, 3000)
    assert frame.working_shape == (1080, 810)
    assert frame.padded_shape == (1112, 842)
    assert frame.scale_x == pytest.approx(810 / 3000)
    assert frame.scale_y == pytest.approx(1080 / 4000)
    assert "preprocessing" in artifacts.stage_timings_ms

    result = pipeline.scan(
        enhancement_mode="clahe",
        enhancement_kwargs={"preserve_color_clahe": True},
        artifacts=artifacts,
    )
    assert result.detection.success is True
    assert result.warped_image is not None
    assert result.enhancement is not None
    assert "scanner_total" in artifacts.stage_timings_ms

    png = export_image_bytes(result, fmt="png", artifacts=artifacts)
    jpeg = export_image_bytes(result, fmt="jpeg", artifacts=artifacts)
    pdf = export_pdf_bytes([result], artifacts=artifacts)
    for export_result in (png, jpeg, pdf):
        assert np.isfinite(export_result.timing_ms)
        assert export_result.timing_ms >= 0.0

    with Image.open(io.BytesIO(png.data)) as decoded_png:
        assert decoded_png.format == "PNG"
        assert decoded_png.mode == "RGB"
        assert decoded_png.size == result.output_size
    with Image.open(io.BytesIO(jpeg.data)) as decoded_jpeg:
        assert decoded_jpeg.format == "JPEG"
        assert decoded_jpeg.mode == "RGB"
        assert decoded_jpeg.size == result.output_size

    assert pdf.data.startswith(b"%PDF-")
    assert pdf.page_count == 1
    assert len(pdf.page_sizes_px) == 1
    assert len(pdf.page_sizes_pt) == 1
    assert all(value > 0 for value in pdf.page_sizes_pt[0])
    assert artifacts.stage_timings_ms["export"] == pytest.approx(pdf.timing_ms)
    _assert_finite_nonnegative_timings(artifacts.stage_timings_ms)


@pytest.mark.integration
def test_e2e5_timing_instrumentation_non_interference():
    """Verify explicit timing collection does not change scan or export outputs."""
    scene = _make_performance_scene()
    plain_pipeline = DocumentScannerPipeline()
    measured_pipeline = DocumentScannerPipeline()
    explicit_artifacts = PipelineArtifacts()

    plain = plain_pipeline.scan(
        scene,
        enhancement_mode="clahe",
        enhancement_kwargs={"preserve_color_clahe": True},
    )
    measured = measured_pipeline.scan(
        scene,
        enhancement_mode="clahe",
        enhancement_kwargs={"preserve_color_clahe": True},
        artifacts=explicit_artifacts,
    )

    assert plain.detection.success == measured.detection.success
    assert plain.detection.confidence == pytest.approx(measured.detection.confidence)
    assert np.allclose(plain.detection.corners_working, measured.detection.corners_working)
    assert np.array_equal(plain.warped_image, measured.warped_image)
    assert np.array_equal(plain.final_image, measured.final_image)

    plain_png = export_image_bytes(plain, fmt="png")
    measured_png = export_image_bytes(measured, fmt="png", artifacts=explicit_artifacts)
    assert plain_png.data == measured_png.data
    assert plain_png.dimensions == measured_png.dimensions
    assert plain_png.color_mode == measured_png.color_mode

    plain_jpeg = export_image_bytes(plain, fmt="jpeg")
    measured_jpeg = export_image_bytes(measured, fmt="jpeg", artifacts=explicit_artifacts)
    assert plain_jpeg.data == measured_jpeg.data
    assert plain_jpeg.dimensions == measured_jpeg.dimensions
    assert plain_jpeg.color_mode == measured_jpeg.color_mode

    plain_pdf = export_pdf_bytes([plain])
    measured_pdf = export_pdf_bytes([measured], artifacts=explicit_artifacts)
    assert plain_pdf.data.startswith(b"%PDF-")
    assert measured_pdf.data.startswith(b"%PDF-")
    assert plain_pdf.page_count == measured_pdf.page_count == 1
    assert plain_pdf.page_sizes_px == measured_pdf.page_sizes_px
    assert plain_pdf.page_sizes_pt == measured_pdf.page_sizes_pt
    assert plain_pdf.page_layout == measured_pdf.page_layout
    assert plain_pdf.fit_mode == measured_pdf.fit_mode
    assert plain_pdf.resolution_dpi == measured_pdf.resolution_dpi


@pytest.mark.integration
def test_e2e5_cpu_and_windows_process_memory_telemetry_contract():
    """Validate wall/CPU and Python-heap telemetry, plus Windows process counters."""
    scene = _make_performance_scene()
    pipeline = DocumentScannerPipeline()
    artifacts = PipelineArtifacts()

    tracing_was_active = tracemalloc.is_tracing()
    if not tracing_was_active:
        tracemalloc.start()

    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    try:
        result = pipeline.scan(
            scene,
            enhancement_mode="grayscale",
            artifacts=artifacts,
        )
        pdf = export_pdf_bytes([result], artifacts=artifacts)
        cpu_ms = (time.process_time() - cpu_start) * 1000.0
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        py_current, py_peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing_was_active and tracemalloc.is_tracing():
            tracemalloc.stop()

    assert pdf.data.startswith(b"%PDF-")
    assert wall_ms >= 0.0
    assert cpu_ms >= 0.0
    assert py_peak >= py_current >= 0

    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        process_handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(
            process_handle,
            ctypes.byref(counters),
            counters.cb,
        ):
            raise ctypes.WinError(ctypes.get_last_error())

        assert counters.WorkingSetSize > 0
        assert counters.PeakWorkingSetSize >= counters.WorkingSetSize
        assert counters.PrivateUsage > 0
