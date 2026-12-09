"""Integration tests for Phase 7 enhancement (TransformationResult & full Phase 2->7 pipelines)."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image
import pytest

from src.detection import detect_document
from src.edge_detection import detect_canny_edges
from src.enhancement import VALID_ENHANCEMENT_MODES, enhance_document
from src.morphology import bridge_edge_gaps
from src.preprocessing import load_and_preprocess, preprocess_frame
from src.transformation import TransformationResult, warp_from_detection, warp_perspective
from src.utils.types import EnhancementResult, ImageMetadata, PipelineArtifacts, ScanResult


def _make_exif6_shadowed_doc_jpeg_bytes() -> bytes:
    """Create a deterministic EXIF-6 off-center shadowed document JPEG with text and colored stamp."""
    height, width = 900, 1200
    upright = np.full((height, width, 3), 25, dtype=np.uint8)
    x0, y0, x1, y1 = 560, 340, 1140, 840
    doc_w, doc_h = x1 - x0, y1 - y0

    reflectance = np.full((doc_h, doc_w, 3), 0.94, dtype=np.float32)
    for y in range(45, doc_h - 90, 42):
        cv2.line(reflectance, (30, y), (doc_w - 30, y), (0.10, 0.10, 0.10), thickness=4)
    # Red stamp in shadowed lower-right corner (BGR)
    cv2.rectangle(reflectance, (doc_w - 130, doc_h - 95), (doc_w - 40, doc_h - 35), (0.12, 0.12, 0.85), -1)

    grad = np.linspace(242.0, 88.0, doc_w, dtype=np.float32)[None, :, None]
    upright[y0:y1, x0:x1] = np.clip(np.round(reflectance * grad), 0.0, 255.0).astype(np.uint8)

    raw_pil = Image.fromarray(upright, mode="RGB").transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=96)
    return buf.getvalue()


@pytest.mark.integration
def test_transformation_result_to_enhancement_integration():
    """Verify TransformationResult feeds directly into enhance_document across all 7 modes."""
    canvas = np.full((480, 640, 3), 30, dtype=np.uint8)
    doc_patch = np.full((280, 380, 3), (235, 236, 238), dtype=np.uint8)
    for y in range(30, 250, 30):
        cv2.line(doc_patch, (25, y), (355, y), (20, 20, 20), thickness=3)
    canvas[100:380, 130:510] = doc_patch

    corners = np.array([[130.0, 100.0], [509.0, 100.0], [509.0, 379.0], [130.0, 379.0]])
    artifacts = PipelineArtifacts()
    warp_res = warp_perspective(canvas, corners, artifacts=artifacts)
    assert isinstance(warp_res, TransformationResult)
    warp_snapshot = warp_res.image.copy()

    for mode in VALID_ENHANCEMENT_MODES:
        enh_res = enhance_document(warp_res, mode=mode, artifacts=artifacts)
        assert isinstance(enh_res, EnhancementResult)
        assert enh_res.image.shape[:2] == (warp_res.output_size[1], warp_res.output_size[0])
        assert enh_res.image.dtype == np.uint8
        assert "transformation" in artifacts.stage_timings_ms
        assert "enhancement" in artifacts.stage_timings_ms

    # Composable shadow correction + despeckle on TransformationResult
    composed = enhance_document(
        warp_res,
        mode="otsu",
        shadow_correction=True,
        despeckle=True,
        artifacts=artifacts,
    )
    assert composed.shadow_corrected is True
    assert composed.is_binary is True
    assert composed.parameters["shadow_correction"]["enabled"] is True
    assert composed.parameters["despeckle"]["enabled"] is True
    assert np.array_equal(warp_res.image, warp_snapshot)


@pytest.mark.integration
def test_full_pipeline_exif6_shadowed_doc_phase2_to_phase7():
    """Verify deterministic Phase 2->7 pipeline rectifies and binarizes an EXIF-6 shadowed document."""
    jpeg_bytes = _make_exif6_shadowed_doc_jpeg_bytes()
    frame = load_and_preprocess(jpeg_bytes)
    full_snapshot = frame.full_res_bgr.copy()
    artifacts = PipelineArtifacts(preprocessed=frame)

    canny_res = detect_canny_edges(frame, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, artifacts=artifacts)
    det_res = detect_document(morph_res.image, frame=frame, artifacts=artifacts)
    assert det_res.success is True

    warp_res = warp_from_detection(frame, det_res, artifacts=artifacts)
    enh_res = enhance_document(
        warp_res,
        mode="otsu",
        shadow_correction=True,
        despeckle=True,
        artifacts=artifacts,
    )

    assert enh_res.is_binary is True
    assert enh_res.shadow_corrected is True
    assert set(np.unique(enh_res.image).tolist()).issubset({0, 255})
    assert enh_res.image.shape == (warp_res.output_size[1], warp_res.output_size[0])
    # Paper background in both lit left and shadowed right remains clean white (255)
    assert float(np.mean(enh_res.image[10:30, 30:100])) > 240.0
    assert float(np.mean(enh_res.image[10:30, -100:-30])) > 240.0
    assert "enhancement" in artifacts.stage_timings_ms
    assert np.array_equal(frame.full_res_bgr, full_snapshot)


@pytest.mark.integration
def test_full_pipeline_highres_dynamic_adaptive_threshold_and_scan_result():
    """Verify Phase 2->7 high-res perspective warp scales adaptive block_size dynamically."""
    high_res = np.full((2200, 3000, 3), 30, dtype=np.uint8)
    trap = np.array([[550, 260], [2450, 330], [2620, 1920], [420, 1840]], dtype=np.int32)
    cv2.fillConvexPoly(high_res, trap.reshape(-1, 1, 2), (238, 240, 242))
    # Draw crisp dark text bars inside the sheet
    for y in range(520, 1620, 140):
        cv2.line(high_res, (720, y), (2280, y), (22, 22, 22), thickness=12)

    meta = ImageMetadata(source_name="highres_doc.png", width=3000, height=2200)
    frame = preprocess_frame(high_res, meta, max_dimension=1080)
    artifacts = PipelineArtifacts(preprocessed=frame)

    canny_res = detect_canny_edges(frame, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, artifacts=artifacts)
    det_res = detect_document(morph_res.image, frame=frame, artifacts=artifacts)
    assert det_res.success is True

    warp_res = warp_from_detection(frame, det_res, artifacts=artifacts)
    enh_res = enhance_document(warp_res, mode="adaptive_gaussian", artifacts=artifacts)

    assert enh_res.is_binary is True
    assert enh_res.parameters["block_size_mode"] == "dynamic"
    assert enh_res.parameters["block_size"] > 11
    assert enh_res.parameters["block_size"] % 2 == 1
    assert set(np.unique(enh_res.image).tolist()).issubset({0, 255})

    scan = ScanResult(
        metadata=frame.metadata,
        detection=det_res,
        warped_image=warp_res.image,
        enhancement=enh_res,
        output_size=warp_res.output_size,
        artifacts=artifacts,
    )
    assert scan.final_image is enh_res.image
