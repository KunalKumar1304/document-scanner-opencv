"""Integration tests for Phase 10 export (Phases 2-7 -> Export & Queue pipelines)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from src.detection import detect_document
from src.edge_detection import detect_canny_edges
from src.enhancement import enhance_document
from src.export import DocumentExportManager, export_image, export_pdf
from src.morphology import bridge_edge_gaps
from src.preprocessing import load_and_preprocess, load_image
from src.transformation import warp_from_detection
from src.utils.types import PipelineArtifacts, ScanResult


def _make_synthetic_doc_bytes(
    *,
    height: int = 800,
    width: int = 1100,
    rect: tuple[int, int, int, int] = (200, 120, 900, 680),
    exif_orientation: int = 1,
) -> bytes:
    """Create a synthetic document photo JPEG with optional EXIF orientation."""
    upright = np.full((height, width, 3), 25, dtype=np.uint8)
    x0, y0, x1, y1 = rect
    doc = np.full((y1 - y0, x1 - x0, 3), (240, 240, 240), dtype=np.uint8)
    for y in range(40, (y1 - y0) - 40, 40):
        cv2.line(doc, (30, y), ((x1 - x0) - 30, y), (20, 20, 20), thickness=4)
    upright[y0:y1, x0:x1] = doc

    pil_img = Image.fromarray(cv2.cvtColor(upright, cv2.COLOR_BGR2RGB), mode="RGB")
    if exif_orientation == 6:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_90)
    buf = io.BytesIO()
    if exif_orientation != 1:
        exif = Image.Exif()
        exif[274] = exif_orientation
        pil_img.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    else:
        pil_img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.mark.integration
def test_full_pipeline_to_image_and_pdf_export_roundtrip(tmp_path: Path):
    """Verify Phase 2->7->10 produces valid PNG, JPEG, and PDF outputs and reloads PNG."""
    raw_bytes = _make_synthetic_doc_bytes(exif_orientation=6)
    frame = load_and_preprocess(raw_bytes)
    artifacts = PipelineArtifacts(preprocessed=frame)

    canny_res = detect_canny_edges(frame, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, artifacts=artifacts)
    det_res = detect_document(morph_res.image, frame=frame, artifacts=artifacts)
    assert det_res.success is True

    warp_res = warp_from_detection(frame, det_res, artifacts=artifacts)
    enh_res = enhance_document(warp_res, mode="adaptive_gaussian", despeckle=True, artifacts=artifacts)

    scan_res = ScanResult(
        metadata=frame.metadata,
        detection=det_res,
        warped_image=warp_res.image,
        enhancement=enh_res,
        rotation_degrees=warp_res.rotation_degrees,
        output_size=warp_res.output_size,
        artifacts=artifacts,
    )

    png_out = export_image(scan_res, tmp_path / "scanned.png", artifacts=artifacts)
    jpg_out = export_image(warp_res, tmp_path / "warped.jpeg", artifacts=artifacts)
    pdf_out = export_pdf(scan_res, tmp_path / "single.pdf", page_layout="A4", artifacts=artifacts)

    assert png_out.output_path == tmp_path / "scanned.png"
    assert jpg_out.output_path == tmp_path / "warped.jpeg"
    assert pdf_out.output_path == tmp_path / "single.pdf"
    assert pdf_out.data.startswith(b"%PDF-")
    assert "transformation" in artifacts.stage_timings_ms
    assert "enhancement" in artifacts.stage_timings_ms
    assert "export" in artifacts.stage_timings_ms

    # Exported PNG reloads cleanly through Phase 2 load_image
    reloaded_bgr, reloaded_meta = load_image(png_out.output_path)
    assert reloaded_meta.original_format == "PNG"
    assert (reloaded_bgr.shape[1], reloaded_bgr.shape[0]) == png_out.dimensions


@pytest.mark.integration
def test_multipage_mixed_orientation_pipeline_via_export_manager(tmp_path: Path):
    """Verify multi-page session export combining landscape and portrait scanned pages."""
    landscape_bytes = _make_synthetic_doc_bytes(
        height=760, width=1080, rect=(160, 120, 920, 640)
    )
    portrait_bytes = _make_synthetic_doc_bytes(
        height=1080, width=760, rect=(120, 160, 640, 920)
    )

    manager = DocumentExportManager()
    for idx, payload in enumerate((landscape_bytes, portrait_bytes), start=1):
        frame = load_and_preprocess(payload)
        canny_res = detect_canny_edges(frame)
        morph_res = bridge_edge_gaps(canny_res.edges)
        det_res = detect_document(morph_res.image, frame=frame)
        assert det_res.success is True
        warp_res = warp_from_detection(frame, det_res)
        enh_res = enhance_document(warp_res, mode="otsu")
        scan_res = ScanResult(
            metadata=frame.metadata,
            detection=det_res,
            warped_image=warp_res.image,
            enhancement=enh_res,
            output_size=warp_res.output_size,
        )
        manager.add_page(scan_res, title=f"Doc {idx}")

    assert manager.page_count == 2
    out_pdf = manager.export_pdf(
        tmp_path / "mixed_session.pdf",
        page_layout="A4",
        page_orientation="auto",
    )
    assert out_pdf.page_count == 2
    assert out_pdf.page_sizes_px[0][0] > out_pdf.page_sizes_px[0][1]
    assert out_pdf.page_sizes_px[1][1] > out_pdf.page_sizes_px[1][0]
    assert out_pdf.output_path.read_bytes().startswith(b"%PDF-")
