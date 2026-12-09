"""Integration tests connecting Phase 2 preprocessing, Phase 3 edges/morphology, and Phase 4 detection."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image
import pytest

from src.detection import (
    CandidateDetectionResult,
    compute_convex_quad_iou,
    detect_quad_candidates,
)
from src.edge_detection import detect_canny_edges
from src.morphology import bridge_edge_gaps
from src.preprocessing import load_and_preprocess, preprocess_frame
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_exif6_offcenter_jpeg_bytes() -> bytes:
    """Create an upright off-center document JPEG encoded with EXIF Orientation 6."""
    upright = np.full((320, 260, 3), 35, dtype=np.uint8)
    # Off-center bottom-right bright document
    upright[175:295, 115:240] = (232, 236, 242)
    pil_upright = Image.fromarray(upright, mode="RGB")
    raw_pil = pil_upright.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    return buf.getvalue()


@pytest.mark.integration
def test_phase2_to_phase4_exif6_offcenter_pipeline():
    """Verify EXIF-corrected off-center document flows cleanly from Phase 2 through Phase 4."""
    frame = load_and_preprocess(_make_exif6_offcenter_jpeg_bytes())
    full_snapshot = frame.full_res_bgr.copy()
    padded_snapshot = frame.padded_bgr.copy()

    artifacts = PipelineArtifacts(preprocessed=frame)
    canny_res = detect_canny_edges(frame, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, artifacts=artifacts)
    det_res = detect_quad_candidates(morph_res.image, frame=frame, artifacts=artifacts)

    assert isinstance(det_res, CandidateDetectionResult)
    assert det_res.success is True
    assert len(det_res.candidates) >= 1

    gt_full = np.array([[115, 175], [240, 175], [240, 295], [115, 295]], dtype=np.float64)
    best_iou = max(
        compute_convex_quad_iou(frame.map_working_to_full_res(c.corners, clip=True), gt_full)
        for c in det_res.candidates
    )
    assert best_iou > 0.85

    assert artifacts.contour_overlay is not None
    assert artifacts.contour_overlay.shape == frame.working_bgr.shape
    assert "detection_candidates" in artifacts.stage_timings_ms
    assert frame.full_res_bgr.flags.writeable is False
    assert np.array_equal(frame.full_res_bgr, full_snapshot)
    assert np.array_equal(frame.padded_bgr, padded_snapshot)


@pytest.mark.integration
def test_phase2_to_phase4_isoluminant_corner_document():
    """Verify multi-channel Canny + Morphology + Phase 4 recovers an isoluminant corner sheet."""
    bgr = np.full((220, 280, 3), (128, 128, 128), dtype=np.uint8)
    bgr[15:115, 155:265] = (255, 90, 154)
    meta = ImageMetadata(source_name="iso_corner.png", width=280, height=220)
    frame = preprocess_frame(bgr, meta)

    canny_res = detect_canny_edges(frame, mode="adaptive_median", multi_channel_fusion=True)
    morph_res = bridge_edge_gaps(canny_res.edges)
    det_res = detect_quad_candidates(morph_res.image, frame=frame)

    assert det_res.success is True
    gt_work = np.array([[155, 15], [265, 15], [265, 115], [155, 115]], dtype=np.float64)
    assert any(compute_convex_quad_iou(c.corners, gt_work) > 0.85 for c in det_res.candidates)


@pytest.mark.integration
def test_phase2_to_phase4_broken_edges_hough_fallback_integration():
    """Verify Phase 4 Hough fallback recovers a document when Phase 3 yields broken segments."""
    bgr = np.full((480, 640, 3), 40, dtype=np.uint8)
    # Draw interrupted segments with 14 px gaps (> Canny continuity, <= Hough max_line_gap_px=20)
    pts = np.array([[100, 75], [540, 75], [540, 405], [100, 405]], dtype=np.float64)
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        vec = p2 - p1
        total = float(np.linalg.norm(vec))
        unit = vec / total
        pos = 0.0
        while pos < total:
            a = tuple(np.round(p1 + pos * unit).astype(int))
            b = tuple(np.round(p1 + min(total, pos + 35.0) * unit).astype(int))
            cv2.line(bgr, a, b, (220, 220, 220), thickness=2)
            pos += 49.0

    meta = ImageMetadata(source_name="broken.png", width=640, height=480)
    frame = preprocess_frame(bgr, meta, border_padding_px=16)
    canny_res = detect_canny_edges(frame, mode="fixed", low_threshold=50, high_threshold=150, multi_channel_fusion=False)
    det_res = detect_quad_candidates(canny_res.edges, frame=frame)

    assert det_res.success is True
    assert det_res.hough_used is True
    assert any(
        c.source == "hough_lines" and compute_convex_quad_iou(c.corners, pts) > 0.90
        for c in det_res.candidates
    )
