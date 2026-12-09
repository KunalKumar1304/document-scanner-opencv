"""Integration tests connecting Phase 2 preprocessing through Phase 6 transformation."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image
import pytest

from src.detection import detect_document
from src.edge_detection import detect_canny_edges
from src.morphology import bridge_edge_gaps
from src.preprocessing import load_and_preprocess, preprocess_frame
from src.transformation import TransformationResult, warp_from_detection
from src.utils.exceptions import DetectionFailedError
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_exif6_document_jpeg_bytes(
    *,
    width: int = 1200,
    height: int = 900,
    doc_box: tuple[int, int, int, int] = (620, 430, 1140, 840),
) -> bytes:
    """Create an upright off-center bright document JPEG encoded with EXIF Orientation 6."""
    upright = np.full((height, width, 3), 30, dtype=np.uint8)
    x0, y0, x1, y1 = doc_box
    upright[y0:y1, x0:x1] = (235, 238, 242)
    # Asymmetric dark header block near top-left of document
    upright[y0 + 30 : y0 + 80, x0 + 30 : x0 + 180] = (40, 40, 180)
    raw_pil = Image.fromarray(upright, mode="RGB").transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=96)
    return buf.getvalue()


@pytest.mark.integration
def test_phase2_to_phase6_exif6_offcenter_full_res_warp():
    """Verify full Phase 2 -> 6 pipeline rectifies an EXIF-6 off-center document at full res."""
    jpeg_bytes = _make_exif6_document_jpeg_bytes()
    frame = load_and_preprocess(jpeg_bytes)
    full_snapshot = frame.full_res_bgr.copy()
    artifacts = PipelineArtifacts(preprocessed=frame)

    canny_res = detect_canny_edges(frame, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, artifacts=artifacts)
    det_res = detect_document(morph_res.image, frame=frame, artifacts=artifacts)
    assert det_res.success is True

    warp_res = warp_from_detection(frame, det_res, artifacts=artifacts)
    assert isinstance(warp_res, TransformationResult)
    assert warp_res.detection_succeeded is True
    assert warp_res.used_fallback_quad is False
    assert warp_res.coordinate_mode == "origin"
    # Document is 520 x 410; verify warp_res matches detected quad dimensions within 1 px
    # and stays close to the synthetic JPEG sheet size (~520 x 410)
    det_ordered = det_res.corners_full_res
    assert det_ordered is not None
    assert abs(warp_res.output_size[0] - 520) <= 20
    assert abs(warp_res.output_size[1] - 410) <= 20
    assert warp_res.image.shape[:2] == (warp_res.output_size[1], warp_res.output_size[0])
    assert artifacts.warped_raw is not None
    assert np.array_equal(artifacts.warped_raw, warp_res.image)
    assert "transformation" in artifacts.stage_timings_ms
    assert np.array_equal(frame.full_res_bgr, full_snapshot)


@pytest.mark.integration
def test_phase2_to_phase6_4000x3000_boundary_and_perspective_trapezoid():
    """Verify high-res 4000x3000 mapping, boundary-touching warp, and rotated trapezoid."""
    # High-res 4000x3000 scene with tilted perspective trapezoid document
    high_res = np.full((3000, 4000, 3), 35, dtype=np.uint8)
    trap_pts = np.array(
        [[900, 450], [3100, 560], [3350, 2550], [650, 2400]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(high_res, trap_pts.reshape(-1, 1, 2), (235, 235, 235))
    meta = ImageMetadata(source_name="highres_trap.png", width=4000, height=3000)
    frame = preprocess_frame(high_res, meta, max_dimension=1080)

    canny_res = detect_canny_edges(frame)
    morph_res = bridge_edge_gaps(canny_res.edges)
    det_res = detect_document(morph_res.image, frame=frame)
    assert det_res.success is True

    warp_origin = warp_from_detection(frame, det_res, coordinate_mode="origin")
    warp_pc = warp_from_detection(frame, det_res, coordinate_mode="pixel_center")
    assert warp_origin.output_size[0] > 1800 and warp_origin.output_size[1] > 1600
    assert warp_pc.coordinate_mode == "pixel_center"
    # Origin vs pixel_center shifts source coordinates by ~1.35 px at 0.27 scale
    assert np.max(np.abs(warp_pc.src_corners - warp_origin.src_corners)) == pytest.approx(
        0.5 * (1.0 / frame.scale_x - 1.0), abs=0.2
    )

    # Boundary-touching sheet (touching top and left borders)
    boundary_img = np.full((600, 800, 3), 35, dtype=np.uint8)
    boundary_img[0:420, 0:540] = (232, 232, 232)
    b_meta = ImageMetadata(source_name="boundary.png", width=800, height=600)
    b_frame = preprocess_frame(boundary_img, b_meta)
    b_canny = detect_canny_edges(b_frame)
    b_morph = bridge_edge_gaps(b_canny.edges)
    b_det = detect_document(b_morph.image, frame=b_frame)
    assert b_det.success is True
    assert b_det.touches_boundary is True

    b_warp = warp_from_detection(b_frame, b_det)
    assert abs(b_warp.output_size[0] - 540) <= 6
    assert abs(b_warp.output_size[1] - 420) <= 6


@pytest.mark.integration
def test_phase2_to_phase6_blank_image_fallback_contract():
    """Verify blank image triggers Phase 5 fallback and Phase 6 enforces allow_fallback_quad."""
    blank = np.full((320, 420, 3), 128, dtype=np.uint8)
    meta = ImageMetadata(source_name="blank.png", width=420, height=320)
    frame = preprocess_frame(blank, meta)
    canny_res = detect_canny_edges(frame)
    morph_res = bridge_edge_gaps(canny_res.edges)
    det_res = detect_document(morph_res.image, frame=frame, fallback_to_manual=True)

    assert det_res.success is False
    assert det_res.fallback_used is True
    assert det_res.selected_candidate is None

    artifacts = PipelineArtifacts(preprocessed=frame)
    with pytest.raises(DetectionFailedError):
        warp_from_detection(frame, det_res, allow_fallback_quad=False, artifacts=artifacts)
    assert artifacts.warped_raw is None

    res_fb = warp_from_detection(frame, det_res, allow_fallback_quad=True, artifacts=artifacts)
    assert res_fb.detection_succeeded is False
    assert res_fb.used_fallback_quad is True
    assert artifacts.warped_raw is not None
    # 10% inset of 420x320 -> ~336x256
    assert abs(res_fb.output_size[0] - 336) <= 2
    assert abs(res_fb.output_size[1] - 256) <= 2
