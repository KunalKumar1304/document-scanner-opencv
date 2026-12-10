"""Unit tests for Phase 10 image export, PDF export, and queue management."""

from __future__ import annotations

from copy import deepcopy
import errno
import io
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from src.export import (
    DEFAULT_IMAGE_FORMAT,
    DocumentExportManager,
    ImageExportResult,
    PdfExportResult,
    QueuedPage,
    compute_pdf_page_size_px,
    export_image,
    export_image_bytes,
    export_jpeg,
    export_pdf,
    export_pdf_bytes,
    export_png,
    fit_image_to_pdf_page,
    resolve_export_image,
    resolve_image_export_format,
    write_bytes_atomically,
)
from src.transformation import rotate_warped_image, warp_perspective
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, ExportError, InvalidImageError
from src.utils.types import (
    DetectionResult,
    EnhancementResult,
    ImageMetadata,
    PipelineArtifacts,
    ScanResult,
)

_MEDIABOX_RE = re.compile(
    rb"/MediaBox\s*\[\s*0\s+0\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s*\]"
)


def _make_bgr_doc(height: int = 240, width: int = 180) -> np.ndarray:
    """Create a deterministic BGR test image with asymmetric colors and dark text lines."""
    img = np.full((height, width, 3), (245, 240, 235), dtype=np.uint8)
    # Distinct BGR patch: B=210, G=40, R=20
    img[20:60, 20:70] = (210, 40, 20)
    for y in range(80, height - 20, 25):
        img[y : y + 4, 20 : width - 20] = (25, 25, 25)
    return img


def _make_binary_doc(height: int = 240, width: int = 180) -> np.ndarray:
    """Create a deterministic {0, 255} binary document image."""
    img = np.full((height, width), 255, dtype=np.uint8)
    img[30:40, 20 : width - 20] = 0
    img[90:100, 20 : width - 30] = 0
    return img


def _extract_mediaboxes(pdf_bytes: bytes) -> list[tuple[float, float]]:
    """Extract (width_pt, height_pt) MediaBox entries from Pillow-generated PDF bytes."""
    matches = _MEDIABOX_RE.findall(pdf_bytes)
    return [(float(w), float(h)) for w, h in matches]


@pytest.mark.unit
def test_image_export_format_resolution_matrix(tmp_path: Path):
    """Verify format resolution rules and strict separation from export.default_format='pdf'."""
    cfg = load_config(validate=True)
    assert cfg["export"]["default_format"] == "pdf"
    assert DEFAULT_IMAGE_FORMAT == "png"

    # fmt=None with no path / dir / extensionless stem falls back to PNG (not PDF)
    assert resolve_image_export_format(None, None) == "png"
    existing_dir = tmp_path / "out_dir"
    existing_dir.mkdir()
    assert resolve_image_export_format(None, existing_dir) == "png"
    assert resolve_image_export_format(None, str(tmp_path / "trailing") + "/") == "png"
    assert resolve_image_export_format(None, tmp_path / "no_ext_stem") == "png"

    # fmt=None infers from .png, .jpg, .jpeg
    assert resolve_image_export_format(None, tmp_path / "a.png") == "png"
    assert resolve_image_export_format(None, tmp_path / "b.jpg") == "jpeg"
    assert resolve_image_export_format(None, tmp_path / "c.JPEG") == "jpeg"

    # Explicit fmt matching extension succeeds
    assert resolve_image_export_format("png", tmp_path / "a.PNG") == "png"
    assert resolve_image_export_format("jpeg", tmp_path / "b.jpg") == "jpeg"
    assert resolve_image_export_format("jpg", tmp_path / "c.jpeg") == "jpeg"

    # Explicit fmt conflicting with extension raises ExportError
    with pytest.raises(ExportError, match="conflicts"):
        resolve_image_export_format("png", tmp_path / "wrong.jpg")
    with pytest.raises(ExportError, match="conflicts"):
        resolve_image_export_format("jpeg", tmp_path / "wrong.png")

    # Unsupported formats and extensions raise ExportError
    for bad_fmt in ("pdf", "bmp", "tiff", "webp", ""):
        with pytest.raises(ExportError):
            resolve_image_export_format(bad_fmt, None)
    for bad_ext in ("doc.pdf", "doc.bmp", "doc.tiff", "doc.txt"):
        with pytest.raises(ExportError):
            resolve_image_export_format(None, tmp_path / bad_ext)


@pytest.mark.unit
def test_png_and_jpeg_bytes_headers_dpi_and_color_fidelity():
    """Verify PNG/JPEG magic bytes, DPI metadata, BGR->RGB conversion, and binary/gray modes."""
    bgr = _make_bgr_doc(180, 140)
    bgr_snapshot = bgr.copy()
    artifacts = PipelineArtifacts()

    # Default fmt=None encodes as PNG
    png_res = export_image_bytes(bgr, dpi=300, artifacts=artifacts)
    assert isinstance(png_res, ImageExportResult)
    assert png_res.format == "png"
    assert png_res.output_path is None
    assert png_res.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_res.dpi == 300
    assert png_res.dimensions == (140, 180)
    assert png_res.color_mode == "RGB"
    assert "export" in artifacts.stage_timings_ms
    assert np.array_equal(bgr, bgr_snapshot)

    with Image.open(io.BytesIO(png_res.data)) as decoded_png:
        assert decoded_png.format == "PNG"
        assert tuple(round(v) for v in decoded_png.info["dpi"]) == (300, 300)
        pixel = decoded_png.getpixel((30, 30))
        # BGR (210, 40, 20) must be RGB (20, 40, 210)
        assert pixel == (20, 40, 210)

    # JPEG encoding for color and grayscale/binary
    jpg_res = export_image_bytes(bgr, fmt="jpg", dpi=250, quality=95, subsampling=0)
    assert jpg_res.format == "jpeg"
    assert jpg_res.data.startswith(b"\xff\xd8")
    assert jpg_res.data.endswith(b"\xff\xd9")
    assert jpg_res.dpi == 250
    with Image.open(io.BytesIO(jpg_res.data)) as decoded_jpg:
        assert decoded_jpg.format == "JPEG"
        assert decoded_jpg.mode == "RGB"
        assert tuple(round(v) for v in decoded_jpg.info["dpi"]) == (250, 250)

    binary = _make_binary_doc(160, 120)
    bin_png = export_image_bytes(binary, fmt="png")
    assert bin_png.color_mode == "L"
    with Image.open(io.BytesIO(bin_png.data)) as decoded_bin:
        arr = np.asarray(decoded_bin)
        assert arr.shape == (160, 120)
        assert np.array_equal(arr, binary)

    bin_jpg = export_image_bytes(binary, fmt="jpeg")
    assert bin_jpg.color_mode == "L"


@pytest.mark.unit
def test_image_file_export_paths_and_jpeg_extension_policy(tmp_path: Path):
    """Verify directory auto-naming (.jpg for JPEG), .jpeg preservation, and missing parents."""
    img = _make_bgr_doc(120, 100)
    cfg = deepcopy(load_config(validate=True))
    cfg["export"]["output_dir"] = str(tmp_path / "configured_exports")
    cfg["export"]["default_filename_prefix"] = "docscan"

    # output_path=None uses configured output_dir and falls back to PNG
    auto_png = export_image(img, config=cfg)
    assert auto_png.output_path is not None
    assert auto_png.output_path.parent == tmp_path / "configured_exports"
    assert auto_png.output_path.name.startswith("docscan_")
    assert auto_png.output_path.suffix == ".png"
    assert auto_png.output_path.is_file()

    # Auto-generated JPEG filename uses .jpg
    auto_jpg = export_jpeg(img, output_path=None, config=cfg)
    assert auto_jpg.output_path is not None
    assert auto_jpg.output_path.suffix == ".jpg"
    assert auto_jpg.output_path.is_file()

    # Existing directory + fmt='jpeg' generates .jpg inside directory
    target_dir = tmp_path / "batch_dir"
    target_dir.mkdir()
    dir_jpg = export_image(img, target_dir, fmt="jpeg", config=cfg)
    assert dir_jpg.output_path is not None
    assert dir_jpg.output_path.parent == target_dir
    assert dir_jpg.output_path.suffix == ".jpg"

    # Extensionless file stem + fmt='jpeg' appends .jpg
    stem_jpg = export_image(img, tmp_path / "nested" / "scan_item", fmt="jpeg", config=cfg)
    assert stem_jpg.output_path == tmp_path / "nested" / "scan_item.jpg"
    assert stem_jpg.output_path.is_file()

    # Explicitly supplied .jpeg extension is preserved verbatim
    explicit_jpeg = export_image(img, tmp_path / "preserved.jpeg", config=cfg)
    assert explicit_jpeg.output_path == tmp_path / "preserved.jpeg"
    assert explicit_jpeg.format == "jpeg"
    assert explicit_jpeg.output_path.is_file()

    # Convenience export_png creates nested parent dirs
    explicit_png = export_png(img, tmp_path / "deep" / "dir" / "page.png", config=cfg)
    assert explicit_png.output_path == tmp_path / "deep" / "dir" / "page.png"
    assert explicit_png.output_path.is_file()


@pytest.mark.unit
def test_atomic_file_publication_overwrite_and_noclobber(tmp_path: Path):
    """Verify atomic os.replace, atomic os.link no-clobber, failure safety, and tmp cleanup."""
    target = tmp_path / "out.bin"

    # overwrite=False creates new file via os.link and cleans up temp file
    published = write_bytes_atomically(b"first-payload", target, overwrite=False)
    assert published == target
    assert target.read_bytes() == b"first-payload"
    assert [p.name for p in tmp_path.iterdir()] == ["out.bin"]

    # overwrite=False refuses existing file without modifying it
    with pytest.raises(ExportError, match="already exists"):
        write_bytes_atomically(b"second-payload", target, overwrite=False)
    assert target.read_bytes() == b"first-payload"
    assert [p.name for p in tmp_path.iterdir()] == ["out.bin"]

    # overwrite=True atomically replaces existing file
    write_bytes_atomically(b"updated-payload", target, overwrite=True)
    assert target.read_bytes() == b"updated-payload"
    assert [p.name for p in tmp_path.iterdir()] == ["out.bin"]

    # Concurrent creation race during os.link leaves destination intact and cleans temp
    race_target = tmp_path / "race.bin"
    with patch("src.export.image_export.os.link", side_effect=FileExistsError("exists")):
        with pytest.raises(ExportError, match="already exists") as exc_info:
            write_bytes_atomically(b"race-data", race_target, overwrite=False)
        assert isinstance(exc_info.value.__cause__, FileExistsError)
    assert not race_target.exists()
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())

    # Unsupported hard-link filesystem raises ExportError with chained cause and NO O_EXCL/replace fallback
    nolink_target = tmp_path / "nolink.bin"
    orig_err = OSError(errno.EPERM, "Operation not permitted")
    with (
        patch("src.export.image_export.os.link", side_effect=orig_err),
        patch("src.export.image_export.os.replace") as mock_replace,
    ):
        with pytest.raises(ExportError, match="hard link") as exc_info:
            write_bytes_atomically(b"nolink-data", nolink_target, overwrite=False)
        assert exc_info.value.__cause__ is orig_err
        mock_replace.assert_not_called()
    assert not nolink_target.exists()
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())

    # Failed os.replace when overwrite=True preserves existing destination and cleans temp
    with patch("src.export.image_export.os.replace", side_effect=OSError("disk error")):
        with pytest.raises(ExportError, match="Failed to publish"):
            write_bytes_atomically(b"corrupt-attempt", target, overwrite=True)
    assert target.read_bytes() == b"updated-payload"
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())

    # Invalid paths / directory / file-as-parent errors
    dir_path = tmp_path / "subdir"
    dir_path.mkdir()
    with pytest.raises(ExportError):
        write_bytes_atomically(b"data", dir_path, overwrite=True)
    with pytest.raises(ExportError):
        export_image(_make_bgr_doc(64, 64), target / "child.png")
    with pytest.raises(ExportError):
        export_image(_make_bgr_doc(64, 64), "   ")
    with pytest.raises(ExportError):
        export_image(_make_bgr_doc(64, 64), "bad\x00name.png")


@pytest.mark.unit
def test_pdf_export_single_multipage_layouts_and_mixed_orientations(tmp_path: Path):
    """Verify %PDF- header, page counts, A4/Letter/auto MediaBoxes, fit modes, and mixed pages."""
    portrait_bgr = _make_bgr_doc(height=700, width=400)
    landscape_bin = _make_binary_doc(height=420, width=800)

    # Single-page auto layout
    single = export_pdf_bytes(portrait_bgr, resolution_dpi=200)
    assert isinstance(single, PdfExportResult)
    assert single.data.startswith(b"%PDF-")
    assert b"%%EOF" in single.data[-64:]
    assert single.page_count == 1
    assert single.page_sizes_px == ((400, 700),)
    boxes = _extract_mediaboxes(single.data)
    assert len(boxes) == 1
    assert boxes[0] == pytest.approx((400 * 72.0 / 200.0, 700 * 72.0 / 200.0), abs=0.05)

    # Multi-page mixed portrait + landscape under A4 with page_orientation='auto'
    a4_mixed = export_pdf_bytes(
        [portrait_bgr, landscape_bin],
        page_layout="A4",
        fit_mode="contain",
        resolution_dpi=200,
        page_orientation="auto",
    )
    assert a4_mixed.page_count == 2
    assert a4_mixed.page_sizes_px[0] == (1653, 2339)  # portrait A4 @ 200 DPI
    assert a4_mixed.page_sizes_px[1] == (2339, 1653)  # landscape A4 @ 200 DPI
    mixed_boxes = _extract_mediaboxes(a4_mixed.data)
    assert len(mixed_boxes) == 2
    assert mixed_boxes[0][1] > mixed_boxes[0][0]
    assert mixed_boxes[1][0] > mixed_boxes[1][1]

    # Fixed portrait Letter layout
    letter_fixed = export_pdf_bytes(
        [portrait_bgr, landscape_bin],
        page_layout="letter",
        fit_mode="stretch",
        resolution_dpi=200,
        page_orientation="portrait",
    )
    assert letter_fixed.page_sizes_px == ((1700, 2200), (1700, 2200))

    # Fit modes: contain preserves white borders, cover fills entire canvas
    pil_wide = Image.new("RGB", (400, 200), color=(30, 80, 140))
    contained = fit_image_to_pdf_page(pil_wide, (200, 300), fit_mode="contain")
    assert contained.size == (200, 300)
    assert contained.getpixel((100, 5)) == (255, 255, 255)  # top letterbox margin
    assert contained.getpixel((100, 150)) == (30, 80, 140)  # centered content

    covered = fit_image_to_pdf_page(pil_wide, (200, 300), fit_mode="cover")
    assert covered.size == (200, 300)
    assert covered.getpixel((0, 0)) == (30, 80, 140)

    # Disk write + atomic no-clobber
    pdf_path = tmp_path / "combined.pdf"
    written = export_pdf([portrait_bgr, landscape_bin], pdf_path, overwrite=False, title="Scan Batch")
    assert written.output_path == pdf_path
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    with pytest.raises(ExportError, match="already exists"):
        export_pdf([portrait_bgr], pdf_path, overwrite=False)


@pytest.mark.unit
def test_pdf_export_error_cases(tmp_path: Path):
    """Verify PDF empty-input, max_pages, invalid options, and extension validation."""
    img = _make_bgr_doc(100, 80)

    with pytest.raises(ExportError, match="empty"):
        export_pdf_bytes([])
    with pytest.raises(InvalidImageError):
        export_pdf_bytes(None)  # type: ignore[arg-type]
    with pytest.raises(ExportError, match="exceeds maximum"):
        export_pdf_bytes([img, img, img], max_pages=2)
    with pytest.raises(ExportError, match="Unsupported output extension"):
        export_pdf([img], tmp_path / "wrong.png")
    with pytest.raises(ConfigurationError):
        compute_pdf_page_size_px((100, 100), page_layout="B5")
    with pytest.raises(ConfigurationError):
        export_pdf_bytes([img], fit_mode="invalid")
    with pytest.raises(ConfigurationError):
        export_pdf_bytes([img], page_orientation="upside_down")


@pytest.mark.unit
def test_export_source_contracts_and_invalid_inputs():
    """Verify TransformationResult, EnhancementResult, ScanResult, and invalid input errors."""
    bgr = _make_bgr_doc(200, 160)
    corners = np.array([[10, 10], [150, 10], [150, 190], [10, 190]], dtype=np.float64)
    warp_res = warp_perspective(bgr, corners)
    enh_res = EnhancementResult(image=_make_binary_doc(180, 140), mode="otsu", is_binary=True)
    det_res = DetectionResult(success=True, corners_working=corners, corners_full_res=corners)

    scan_with_enh = ScanResult(
        metadata=ImageMetadata(source_name="receipt.jpg", width=160, height=200),
        detection=det_res,
        warped_image=warp_res.image,
        enhancement=enh_res,
    )
    scan_without_enh = ScanResult(
        metadata=ImageMetadata(source_name="receipt.jpg", width=160, height=200),
        detection=det_res,
        warped_image=warp_res.image,
    )
    scan_empty = ScanResult(
        metadata=ImageMetadata(source_name="empty.jpg", width=160, height=200),
        detection=det_res,
    )

    assert resolve_export_image(warp_res) is warp_res.image
    assert resolve_export_image(enh_res) is enh_res.image
    assert resolve_export_image(scan_with_enh) is enh_res.image
    assert resolve_export_image(scan_without_enh) is warp_res.image

    with pytest.raises(InvalidImageError, match="no final_image"):
        resolve_export_image(scan_empty)
    with pytest.raises(InvalidImageError):
        resolve_export_image(np.empty((0, 0), dtype=np.uint8))
    with pytest.raises(InvalidImageError):
        resolve_export_image(np.zeros((20, 20, 3), dtype=np.float32))
    with pytest.raises(InvalidImageError):
        resolve_export_image(np.zeros((20, 20, 4), dtype=np.uint8))

    # Failed export leaves PipelineArtifacts untouched
    artifacts = PipelineArtifacts()
    with pytest.raises(InvalidImageError):
        export_image_bytes(scan_empty, artifacts=artifacts)
    assert "export" not in artifacts.stage_timings_ms


@pytest.mark.unit
def test_document_export_manager_isolation_rotation_and_queue_ops(tmp_path: Path):
    """Verify copy isolation, rotate_warped_image reuse, reorder, delete, and combined PDF."""
    manager = DocumentExportManager(max_pages=3)
    assert manager.is_empty is True
    assert manager.page_count == 0

    src1 = _make_bgr_doc(120, 80)
    src1_orig = src1.copy()
    user_meta = {"nested": ["initial"]}
    added = manager.add_page(src1, title="Page One", metadata=user_meta)
    assert isinstance(added, QueuedPage)
    assert manager.page_count == 1

    # Mutating caller inputs or returned QueuedPage / metadata must NOT affect internal queue
    src1[:] = 0
    user_meta["nested"].append("mutated")
    added.image[:] = 0
    added.metadata["nested"].append("mutated_ret")

    fetched = manager.get_page(0)
    assert np.array_equal(fetched.image, src1_orig)
    assert fetched.metadata == {"nested": ["initial"]}

    fetched.image[:] = 123
    fetched.metadata["extra"] = True
    listed = manager.list_pages()
    assert len(listed) == 1
    assert np.array_equal(listed[0].image, src1_orig)
    assert "extra" not in listed[0].metadata
    listed[0].image[:] = 255
    listed.clear()
    assert manager.page_count == 1
    assert np.array_equal(manager.get_page(0).image, src1_orig)

    # Rotate reuses rotate_warped_image cleanly
    rotated_snapshot = manager.rotate_page(added.page_id, 90)
    expected_rot = rotate_warped_image(src1_orig, 90)
    assert np.array_equal(rotated_snapshot.image, expected_rot)
    assert rotated_snapshot.rotation_degrees == 90
    rotated_snapshot.image[:] = 0
    assert np.array_equal(manager.get_page(0).image, expected_rot)

    with pytest.raises(ConfigurationError):
        manager.rotate_page(0, -90)
    with pytest.raises(ConfigurationError):
        manager.rotate_page(0, True)  # type: ignore[arg-type]

    # Add second page, replace, move, reorder, max_pages, remove, export
    src2 = _make_binary_doc(100, 140)
    p2 = manager.add_page(src2, title="Page Two")
    src3 = _make_bgr_doc(90, 90)
    p3 = manager.add_page(src3, title="Page Three")

    with pytest.raises(ExportError, match="max_pages"):
        manager.add_page(src3)

    # Replace preserves isolation and page_id
    replacement = _make_bgr_doc(110, 70)
    rep_orig = replacement.copy()
    rep_ret = manager.replace_page(p3.page_id, replacement, title="Replaced Three")
    replacement[:] = 0
    rep_ret.image[:] = 0
    assert rep_ret.page_id == p3.page_id
    assert np.array_equal(manager.get_page(p3.page_id).image, rep_orig)

    # Move & Reorder
    manager.move_page(p2.page_id, 0)
    assert [p.page_id for p in manager.list_pages()] == [p2.page_id, added.page_id, p3.page_id]

    with pytest.raises(ExportError, match="permutation"):
        manager.reorder_pages([0, 0, 1])
    assert [p.page_id for p in manager.list_pages()] == [p2.page_id, added.page_id, p3.page_id]

    manager.reorder_pages([p3.page_id, p2.page_id, added.page_id])
    assert [p.page_id for p in manager.list_pages()] == [p3.page_id, p2.page_id, added.page_id]

    # Export individual page and combined multi-page PDF
    single_img = manager.export_page(0, tmp_path / "first.jpg")
    assert single_img.output_path == tmp_path / "first.jpg"
    assert single_img.format == "jpeg"

    pdf_out = manager.export_pdf(tmp_path / "session.pdf", page_layout="A4")
    assert pdf_out.page_count == 3
    assert pdf_out.output_path == tmp_path / "session.pdf"
    assert pdf_out.data.startswith(b"%PDF-")

    # Remove & Clear -> empty PDF fails
    removed = manager.remove_page(p2.page_id)
    assert removed.page_id == p2.page_id
    assert manager.page_count == 2
    assert manager.clear() == 2
    assert manager.is_empty is True

    with pytest.raises(ExportError, match="empty"):
        manager.export_pdf_bytes()
    with pytest.raises(ExportError, match="empty"):
        manager.export_pdf(tmp_path / "empty.pdf")
