"""Integration tests for Phase 8 DocumentScannerPipeline and Phase 10 export handoff."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image
import pytest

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
