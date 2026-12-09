"""Integration tests connecting Phase 2 preprocessing to Phase 3 edge detection & morphology."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
import pytest

from src.edge_detection import detect_canny_edges, detect_sobel_edges
from src.morphology import bridge_edge_gaps
from src.preprocessing import load_and_preprocess, preprocess_frame
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_exif6_offcenter_jpeg_bytes() -> bytes:
    """Create an upright off-center document JPEG encoded with EXIF Orientation 6."""
    upright = np.full((300, 220, 3), 35, dtype=np.uint8)
    # Bright document in bottom-right corner
    upright[170:280, 110:205] = (230, 235, 240)
    pil_upright = Image.fromarray(upright, mode="RGB")
    raw_pil = pil_upright.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    raw_pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    return buf.getvalue()


@pytest.mark.integration
def test_phase2_to_phase3_pipeline_and_artifacts_integrity():
    """Verify Phase 2 PreprocessedFrame feeds Sobel, Canny, and Morphology cleanly."""
    jpeg_bytes = _make_exif6_offcenter_jpeg_bytes()
    frame = load_and_preprocess(jpeg_bytes)

    full_snapshot = frame.full_res_bgr.copy()
    padded_snapshot = frame.padded_bgr.copy()
    artifacts = PipelineArtifacts(preprocessed=frame)

    sobel_res = detect_sobel_edges(frame, artifacts=artifacts)
    canny_res = detect_canny_edges(frame, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, artifacts=artifacts)

    # All outputs preserve padded_shape exactly
    assert sobel_res.magnitude.shape == frame.padded_shape
    assert canny_res.edges.shape == frame.padded_shape
    assert morph_res.image.shape == frame.padded_shape
    assert set(np.unique(canny_res.edges)).issubset({0, 255})
    assert set(np.unique(morph_res.image)).issubset({0, 255})

    # Off-center bottom-right document produces edge density in the bottom-right quadrant
    h_pad, w_pad = frame.padded_shape
    br_edges = morph_res.image[h_pad // 2 :, w_pad // 2 :]
    assert int(np.count_nonzero(br_edges)) > 100

    # PipelineArtifacts fields and timings populated accurately
    assert artifacts.preprocessed is frame
    assert artifacts.sobel_gx is sobel_res.gx
    assert artifacts.sobel_gy is sobel_res.gy
    assert artifacts.sobel_magnitude is sobel_res.magnitude
    assert artifacts.sobel_orientation is sobel_res.orientation
    assert artifacts.canny_edges is canny_res.edges
    assert artifacts.morphology_edges is morph_res.image
    assert set(["sobel", "canny", "morphology"]).issubset(artifacts.stage_timings_ms.keys())
    assert all(t >= 0.0 for t in artifacts.stage_timings_ms.values())

    # Phase 2 read-only buffers remain completely untouched
    assert frame.full_res_bgr.flags.writeable is False
    assert frame.padded_bgr.flags.writeable is False
    assert np.array_equal(frame.full_res_bgr, full_snapshot)
    assert np.array_equal(frame.padded_bgr, padded_snapshot)


@pytest.mark.integration
def test_phase2_to_phase3_isoluminant_corner_document():
    """Verify Phase 2 + multi-channel Canny + Morphology recovers isoluminant corner borders."""
    bgr = np.full((180, 240, 3), (128, 128, 128), dtype=np.uint8)
    bgr[15:95, 140:225] = (255, 90, 154)  # Isoluminant top-right corner doc
    meta = ImageMetadata(source_name="iso_corner.png", width=240, height=180)
    frame = preprocess_frame(bgr, meta)

    canny_res = detect_canny_edges(frame, mode="adaptive_median", multi_channel_fusion=True)
    morph_res = bridge_edge_gaps(canny_res.edges)

    assert morph_res.image.shape == frame.padded_shape
    pad = frame.padding_px
    tr_quad = morph_res.image[pad + 5 : pad + 100, pad + 135 : pad + 230]
    assert int(np.count_nonzero(tr_quad)) > 150
