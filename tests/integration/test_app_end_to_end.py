"""End-to-end multi-section Streamlit integration tests for Phase 9."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import io

import numpy as np
import cv2
from PIL import Image, ImageDraw
import pytest
from streamlit.testing.v1 import AppTest

from app.state import (
    SessionKeys,
    default_detection_options,
    default_enhancement_options,
    default_warp_options,
    get_config,
    get_export_manager,
    get_pipeline,
    has_pending_corner_changes,
    has_pending_detection_changes,
    has_pending_enhancement_changes,
    has_pending_warp_changes,
)
import src.detection.contours as contours_mod
from src.detection.corners import map_working_corners_to_full_res
import src.detection.scoring as scoring_mod
from src.detection.scoring import build_manual_inset_quad
from src.transformation.geometry import compute_edge_lengths, compute_output_dimensions

# Mirrors app.main.main() while running inside AppTest.from_string (no sibling pages/
# directory) so AppTest preserves callable st.Page hashes across multi-rerun workflows.
_APP_ROUTER_SCRIPT = """
import streamlit as st
from app.main import _render_sidebar_status, build_navigation_pages
from app.state import SessionKeys, ensure_session_state
from src.utils.config import load_config

cfg = load_config(validate=True)
ensure_session_state(cfg)
pages, page_map = build_navigation_pages()
st.session_state[SessionKeys.PAGE_OBJECTS] = page_map
pg = st.navigation(pages)
_render_sidebar_status(cfg)
pg.run()
"""


def _switch_to(at: AppTest, page_key: str) -> AppTest:
    """Pin AppTest to a registered st.Page hash and run it."""
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS][page_key]._script_hash
    return at.run()


def _make_doc_png(
    *,
    width: int = 520,
    height: int = 640,
    bg_color: tuple[int, int, int] = (18, 22, 28),
    doc_rect: tuple[int, int, int, int] = (75, 85, 445, 555),
    exif_orientation: int = 1,
) -> bytes:
    """Create a deterministic synthetic document PNG (optional EXIF orientation)."""
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = doc_rect
    draw.rectangle([x0, y0, x1, y1], fill=(242, 240, 234))
    for y in range(y0 + 50, y1 - 60, 42):
        draw.rectangle([x0 + 35, y, x1 - 45, y + 12], fill=(32, 32, 32))
    draw.rectangle([x1 - 110, y1 - 80, x1 - 30, y1 - 30], fill=(20, 40, 190))

    if exif_orientation == 6:
        img = img.transpose(Image.Transpose.ROTATE_90)
    buf = io.BytesIO()
    if exif_orientation != 1:
        exif = Image.Exif()
        exif[274] = exif_orientation
        img.save(buf, format="PNG", exif=exif.tobytes())
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.integration
def test_complete_eight_section_workflow_and_evaluation():
    """Verify full connected journey: Home -> Upload -> Detection -> Scan -> Enhancement -> Manual -> Export -> Evaluation."""
    doc1_png = _make_doc_png(exif_orientation=6)
    doc2_png = _make_doc_png(width=600, height=460, doc_rect=(65, 55, 535, 405))

    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception
    assert len(at.session_state[SessionKeys.PAGE_OBJECTS]) == 8

    # 1. Home -> Upload Document (EXIF-6 photo)
    at = next(b for b in at.button if b.label == "1. Upload Document").click().run()
    assert len(at.exception) == 0, at.exception
    assert any(t.value == "Upload Document" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["upload"]._script_hash
    at = at.file_uploader[0].upload("doc_one.png", doc1_png, "image/png").run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None
    assert pipe.frame.metadata.exif_orientation == 6
    assert pipe.frame.metadata.exif_transposed is True
    assert has_pending_detection_changes(at.session_state) is False

    # 2. Upload -> Detection: edit Sobel option, detour Home -> Detection, verify pending option persists, then Detect
    at = next(b for b in at.button if b.label == "Proceed to Document Detection").click().run()
    assert any(t.value == "Document Detection" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["detection"]._script_hash
    at = at.checkbox(key="det_widget_include_sobel").check().run()
    assert has_pending_detection_changes(at.session_state) is True

    at = _switch_to(at, "home")
    assert any("Pending changes: detection" in i.value for i in at.sidebar.info)
    at = _switch_to(at, "detection")
    assert at.checkbox(key="det_widget_include_sobel").value is True
    assert get_pipeline(at.session_state).current_detection is None

    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.current_detection is not None and pipe.current_detection.success is True
    assert pipe.last_artifacts is not None and pipe.last_artifacts.sobel_magnitude is not None
    assert has_pending_detection_changes(at.session_state) is False

    # 3. Detection -> Scan Document: select A4 and Scan
    at = next(b for b in at.button if b.label == "Proceed to Scan Document").click().run()
    assert any(t.value == "Scan Document" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["scan"]._script_hash
    at = at.selectbox(key="scan_widget_aspect_ratio").select("A4").run()
    assert has_pending_warp_changes(at.session_state) is True

    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert has_pending_warp_changes(at.session_state) is False
    assert get_pipeline(at.session_state).last_scan_result is not None

    # 4. Scan -> Enhancement: switch to otsu + shadow_correction, apply
    at = next(b for b in at.button if b.label == "Tune Enhancement").click().run()
    assert any(t.value == "Enhancement" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["enhancement"]._script_hash
    at = at.selectbox(key="enh_widget_mode").select("otsu").run()
    at = at.checkbox(key="enh_widget_shadow_correction").check().run()
    assert has_pending_enhancement_changes(at.session_state) is True

    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.last_enhancement is not None
    assert pipe.last_enhancement.mode == "otsu"
    assert pipe.last_enhancement.shadow_corrected is True
    assert has_pending_enhancement_changes(at.session_state) is False

    # 5. Enhancement -> Manual Adjustment: nudge P0 under preserve, apply & rotate 90 CW
    at = next(b for b in at.button if b.label == "Manual Corner Adjustment").click().run()
    assert any(t.value == "Manual Adjustment" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["manual_adjustment"]._script_hash

    at = at.button(key="nudge_0_right").click().run()
    assert len(at.exception) == 0, at.exception
    assert has_pending_corner_changes(at.session_state) is True

    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert has_pending_corner_changes(at.session_state) is False
    at = at.button(key="manual_rot_90_cw").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert pipe.rotation_degrees == 90
    assert pipe.last_enhancement.mode == "otsu"
    manual_size = pipe.last_scan_result.output_size

    # Verify Scan Document reflects rotated manual override and disables orientation/fallback controls
    at = next(b for b in at.button if b.label == "Back to Scan Document").click().run()
    assert any(t.value == "Scan Document" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["scan"]._script_hash
    assert at.selectbox(key="scan_widget_orientation_policy_disabled").disabled is True
    assert at.checkbox(key="scan_widget_allow_fallback_disabled").disabled is True
    assert has_pending_warp_changes(at.session_state) is False

    # 6. Scan -> Export: add Page 1 to queue & prepare single PNG
    at = next(b for b in at.button if b.label == "Open Export & Batch Queue").click().run()
    assert any(t.value == "Export" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["export"]._script_hash

    at = at.button(key="export_queue_add_btn").click().run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    png_bytes, _, png_mime, png_stats = at.session_state["export_single_prepared_payload"]
    assert png_mime == "image/png"
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_stats["dimensions"] == manual_size

    mgr = get_export_manager(at.session_state)
    assert mgr.page_count == 1
    page1_snapshot = mgr.get_page(0).image.copy()

    # 7. Upload corrupt file -> atomic rollback preserves active Page 1 pipeline & queue; then valid Page 2 -> multi-page PDF
    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("corrupt.png", b"not-an-image", "image/png").run()
    assert len(at.exception) == 0, at.exception
    assert len(at.error) >= 1
    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.metadata.source_name == "doc_one.png"
    assert pipe.manual_override is True and pipe.rotation_degrees == 90

    at = at.file_uploader[0].upload("doc_two.png", doc2_png, "image/png").run()
    assert len(at.exception) == 0, at.exception
    assert get_pipeline(at.session_state).frame.metadata.source_name == "doc_two.png"

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert get_pipeline(at.session_state).last_scan_result.warped_image is not None

    at = _switch_to(at, "export")
    at = at.button(key="export_queue_add_btn").click().run()
    assert get_export_manager(at.session_state).page_count == 2
    assert np.array_equal(get_export_manager(at.session_state).get_page(0).image, page1_snapshot)

    at = at.button(key="batch_export_prepare_pdf_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pdf_bytes, _, pdf_stats = at.session_state["batch_export_prepared_batch_payload"]
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_stats["page_count"] == 2

    # 8. Evaluation: verify read-only diagnostics
    at = _switch_to(at, "evaluation")
    assert len(at.exception) == 0, at.exception
    assert any(t.value == "Evaluation" for t in at.title)
    metric_labels = {m.label for m in at.metric}
    assert {
        "Detection Confidence",
        "Reprojection Error",
        "Total Scan Time",
        "Enhancement Mode",
        "Output Size",
    }.issubset(metric_labels)
    assert get_pipeline(at.session_state).frame.metadata.source_name == "doc_two.png"


@pytest.mark.integration
def test_sidebar_clear_doc_and_reset_all_across_sections():
    """Verify Clear Doc keeps the batch queue usable in Export while Reset All clears everything to defaults."""
    doc_png = _make_doc_png()
    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()

    # Upload & scan & enhance & queue one page
    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("doc.png", doc_png, "image/png").run()
    at = _switch_to(at, "detection")
    at = at.checkbox(key="det_widget_include_sobel").check().run()
    at = at.button(key="detection_run_btn").click().run()
    at = _switch_to(at, "scan")
    at = at.selectbox(key="scan_widget_aspect_ratio").select("A4").run()
    at = at.button(key="scan_run_btn").click().run()
    at = at.button(key="scan_single_export_prepare_btn").click().run()
    at = _switch_to(at, "enhancement")
    at = at.selectbox(key="enh_widget_mode").select("grayscale").run()
    at = at.button(key="enh_apply_btn").click().run()
    at = at.button(key="enh_single_export_prepare_btn").click().run()
    at = at.button(key="enh_queue_add_btn").click().run()
    assert get_export_manager(at.session_state).page_count == 1

    # Click Clear Doc from Enhancement -> lands in prerequisite guard, keeps queue usable in Export
    at = at.button(key="sidebar_clear_doc").click().run()
    assert len(at.exception) == 0, at.exception
    assert get_pipeline(at.session_state).frame is None
    assert get_export_manager(at.session_state).page_count == 1
    assert any("No rectified scan is available yet" in i.value or "Upload a document image first" in i.value for i in at.info)

    for sec in ("detection", "scan", "manual_adjustment", "evaluation"):
        at = _switch_to(at, sec)
        assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "export")
    assert len(at.exception) == 0, at.exception
    at = at.button(key="batch_export_prepare_pdf_btn").click().run()
    assert "batch_export_prepared_batch_payload" in at.session_state

    # Click Reset All -> clears queue, batch cache, single-export caches, and pending options to defaults
    at = at.button(key="sidebar_reset_all").click().run()
    assert len(at.exception) == 0, at.exception
    cfg = get_config(at.session_state)
    assert get_export_manager(at.session_state).is_empty is True
    assert "batch_export_prepared_batch_payload" not in at.session_state
    assert "scan_single_export_prepared_payload" not in at.session_state
    assert "enh_single_export_prepared_payload" not in at.session_state
    assert "export_single_prepared_payload" not in at.session_state
    assert at.session_state[SessionKeys.PENDING_DETECTION_OPTIONS] == default_detection_options(cfg)
    assert at.session_state[SessionKeys.PENDING_WARP_OPTIONS] == default_warp_options(cfg)
    assert at.session_state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS] == default_enhancement_options(cfg)
    assert has_pending_detection_changes(at.session_state) is False
    assert has_pending_warp_changes(at.session_state) is False
    assert has_pending_enhancement_changes(at.session_state) is False


@pytest.mark.integration
def test_cross_page_export_cache_invalidation_on_upstream_changes():
    """Verify Detect Document, Scan Document, and Rotate invalidate all three single-export payloads."""
    doc_png = _make_doc_png()
    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()

    def _prepare_all_three(app: AppTest) -> AppTest:
        app = _switch_to(app, "scan")
        app = app.button(key="scan_single_export_prepare_btn").click().run()
        assert "scan_single_export_prepared_payload" in app.session_state

        app = _switch_to(app, "enhancement")
        app = app.button(key="enh_single_export_prepare_btn").click().run()
        assert "enh_single_export_prepared_payload" in app.session_state

        app = _switch_to(app, "export")
        app = app.button(key="export_single_prepare_btn").click().run()
        assert "export_single_prepared_payload" in app.session_state
        return app

    def _assert_all_three_cleared(app: AppTest) -> None:
        assert "scan_single_export_prepared_payload" not in app.session_state
        assert "enh_single_export_prepared_payload" not in app.session_state
        assert "export_single_prepared_payload" not in app.session_state

    # 1. Upload, Detect, and Scan a document
    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("cache_test.png", doc_png, "image/png").run()
    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    size_0 = get_pipeline(at.session_state).last_scan_result.output_size

    # 2. Prepare all three single-export payloads
    at = _prepare_all_three(at)
    _, _, _, enh_stats_0 = at.session_state["enh_single_export_prepared_payload"]
    assert enh_stats_0["dimensions"] == size_0

    # Rotate 90 CW in Scan Document -> invalidates all three payloads
    at = _switch_to(at, "scan")
    at = at.button(key="scan_rot_90_cw").click().run()
    assert len(at.exception) == 0, at.exception
    _assert_all_three_cleared(at)
    size_90 = get_pipeline(at.session_state).last_scan_result.output_size
    assert size_90 == (size_0[1], size_0[0])

    # 3-4. Re-prepare all three, then run Detect Document -> invalidates all three payloads
    at = _prepare_all_three(at)
    _, _, _, enh_stats_90 = at.session_state["enh_single_export_prepared_payload"]
    assert enh_stats_90["dimensions"] == size_90

    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    _assert_all_three_cleared(at)

    # 5-7. Re-scan, re-prepare all three, then run Scan Document again -> invalidates all three again
    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    at = _prepare_all_three(at)

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    _assert_all_three_cleared(at)


@pytest.mark.integration
def test_blank_image_fallback_recovery_via_manual_adjustment():
    """Verify featureless image warning in Scan -> guard in Enhancement -> manual recovery -> Export."""
    blank_buf = io.BytesIO()
    Image.new("RGB", (360, 480), (130, 130, 130)).save(blank_buf, format="PNG")
    blank_png = blank_buf.getvalue()

    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("blank.png", blank_png, "image/png").run()

    # Scan with fallback disabled -> non-fatal warning
    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert get_pipeline(at.session_state).last_scan_result.warped_image is None
    assert any("fallback warping is disabled" in w.value for w in at.warning)

    # Enhancement safely blocks when warped_image is None
    at = _switch_to(at, "enhancement")
    assert len(at.exception) == 0, at.exception
    assert any("No rectified scan is available yet" in i.value for i in at.info)

    # Recover via Manual Adjustment working-space corners -> Export succeeds
    at = _switch_to(at, "manual_adjustment")
    assert len(at.exception) == 0, at.exception
    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert pipe.last_scan_result.final_image is not None

    at = _switch_to(at, "export")
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    payload, _, _, _ = at.session_state["export_single_prepared_payload"]
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")


_COLOUR_PATCH_ROIS: dict[str, tuple[tuple[float, float, float, float], int]] = {
    # Normalized (x0, y0, x1, y1) inside warped document interior -> expected dominant RGB channel index
    "red": ((0.15, 0.17, 0.29, 0.25), 0),
    "green": ((0.43, 0.17, 0.57, 0.25), 1),
    "blue": ((0.71, 0.17, 0.85, 0.25), 2),
}


def _make_colour_doc_png() -> bytes:
    """Create a deterministic synthetic document PNG with R/G/B patches and text bars."""
    img = Image.new("RGB", (520, 640), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 60, 70, 460, 570
    doc_w = x1 - x0
    doc_h = y1 - y0
    draw.rectangle([x0, y0, x1, y1], fill=(242, 240, 234))

    patch_colors = {
        "red": (215, 35, 35),
        "green": (30, 175, 50),
        "blue": (25, 60, 215),
    }
    patch_spans = {
        "red": (0.12, 0.14, 0.32, 0.28),
        "green": (0.40, 0.14, 0.60, 0.28),
        "blue": (0.68, 0.14, 0.88, 0.28),
    }
    for name, (fx0, fy0, fx1, fy1) in patch_spans.items():
        draw.rectangle(
            [
                int(round(x0 + fx0 * doc_w)),
                int(round(y0 + fy0 * doc_h)),
                int(round(x0 + fx1 * doc_w)),
                int(round(y0 + fy1 * doc_h)),
            ],
            fill=patch_colors[name],
        )

    for y in range(y0 + 185, y1 - 50, 42):
        draw.rectangle([x0 + 38, y, x1 - 42, y + 12], fill=(28, 28, 28))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _image_captions(at: AppTest) -> list[str]:
    """Return all st.image captions rendered in the current AppTest tree."""
    return [
        proto.caption
        for el in at.get("image")
        for proto in el.proto.imgs
        if getattr(proto, "caption", None)
    ]


def _assert_roi_colour_dominance(image: np.ndarray, *, is_bgr: bool) -> None:
    """Assert red, green, and blue document ROIs preserve chromatic dominance."""
    assert image.ndim == 3 and image.shape[2] == 3
    rgb = image[:, :, ::-1] if is_bgr else image
    h, w = int(rgb.shape[0]), int(rgb.shape[1])

    for name, ((fx0, fy0, fx1, fy1), dom_idx) in _COLOUR_PATCH_ROIS.items():
        y0, y1 = int(round(fy0 * h)), int(round(fy1 * h))
        x0, x1 = int(round(fx0 * w)), int(round(fx1 * w))
        patch = rgb[y0:y1, x0:x1]
        assert patch.size > 0, f"Empty ROI for {name}"
        means = [float(np.mean(patch[:, :, ch])) for ch in range(3)]
        other_means = [means[ch] for ch in range(3) if ch != dom_idx]
        assert means[dom_idx] - max(other_means) >= 80.0, (
            f"Chromatic dominance lost in {name} ROI: channel means={means}"
        )


def _prepare_and_verify_image_export(
    at: AppTest,
    *,
    fmt_choice: str,
    expected_bgr: np.ndarray,
) -> AppTest:
    """Select PNG or JPEG in Export, prepare download, and validate decoded RGB output."""
    expected_mime = "image/png" if fmt_choice == "PNG" else "image/jpeg"
    expected_ext = ".png" if fmt_choice == "PNG" else ".jpg"
    expected_dims = (int(expected_bgr.shape[1]), int(expected_bgr.shape[0]))
    expected_rgb = expected_bgr[:, :, ::-1]

    at = at.selectbox(key="export_single_fmt").select(fmt_choice).run()
    assert len(at.exception) == 0, at.exception
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception

    download_buttons = at.get("download_button")
    assert any(getattr(btn, "key", None) == "export_single_download_btn" for btn in download_buttons)
    assert any(getattr(btn, "label", None) == f"Download {fmt_choice}" for btn in download_buttons)

    assert "export_single_prepared_payload" in at.session_state
    payload, filename, mime, stats = at.session_state["export_single_prepared_payload"]
    assert isinstance(payload, bytes) and len(payload) > 0
    assert filename.endswith(expected_ext)
    assert mime == expected_mime
    assert stats["format"] == fmt_choice
    assert stats["dimensions"] == expected_dims
    assert stats["color_mode"] == "RGB"

    with Image.open(io.BytesIO(payload)) as decoded_img:
        decoded_img.load()
        assert decoded_img.format == fmt_choice
        assert decoded_img.mode == "RGB"
        assert decoded_img.size == expected_dims
        decoded_rgb = np.asarray(decoded_img, dtype=np.uint8)

    if fmt_choice == "PNG":
        assert np.array_equal(decoded_rgb, expected_rgb)
    else:
        mae = float(np.mean(np.abs(decoded_rgb.astype(np.int16) - expected_rgb.astype(np.int16))))
        assert mae < 10.0, f"JPEG decode MAE too high: {mae:.3f}"
        _assert_roi_colour_dominance(decoded_rgb, is_bgr=False)

    return at


@pytest.mark.integration
def test_enhancement_colour_preservation_and_export_continuity():
    """Verify LAB CLAHE, Brightness/Contrast, Original restoration, PNG/JPEG export, and source immutability."""
    colour_png = _make_colour_doc_png()

    # 1. Upload synthetic colour document and run Detection + Scan
    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("colour_doc.png", colour_png, "image/png").run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.full_res_bgr is not None
    source_bytes_snapshot = pipe.frame.full_res_bgr.tobytes()
    source_sha256_snapshot = hashlib.sha256(source_bytes_snapshot).hexdigest()

    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.current_detection is not None and pipe.current_detection.success is True

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.last_scan_result is not None and pipe.last_scan_result.warped_image is not None

    scan_captions = _image_captions(at)
    assert "Source (Working Frame)" in scan_captions
    assert "Scanned Output (0°)" in scan_captions

    # 2. Navigate to Enhancement: verify before/after previews and apply LAB CLAHE (Preserve Color)
    at = _switch_to(at, "enhancement")
    assert len(at.exception) == 0, at.exception
    initial_enh_captions = _image_captions(at)
    assert "Warped Baseline (0°)" in initial_enh_captions
    assert "Enhanced (adaptive_gaussian, 0°)" in initial_enh_captions

    at = at.selectbox(key="enh_widget_mode").select("clahe").run()
    preserve_box = at.checkbox(key="enh_widget_preserve_color_clahe")
    if preserve_box.value is not True:
        at = preserve_box.check().run()
    assert at.checkbox(key="enh_widget_preserve_color_clahe").value is True

    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    enh_clahe = pipe.last_enhancement
    assert enh_clahe is not None
    assert enh_clahe.mode == "clahe"
    assert enh_clahe.is_binary is False
    assert enh_clahe.parameters["preserve_color"] is True
    assert enh_clahe.parameters["color_space"] == "LAB_L"
    clahe_bgr = enh_clahe.image.copy()
    _assert_roi_colour_dominance(clahe_bgr, is_bgr=True)

    clahe_captions = _image_captions(at)
    assert "Warped Baseline (0°)" in clahe_captions
    assert "Enhanced (clahe, 0°)" in clahe_captions

    # 3. Export CLAHE result separately as PNG and JPEG and decode both
    at = _switch_to(at, "export")
    assert len(at.exception) == 0, at.exception
    assert "export_single_prepared_payload" not in at.session_state
    at = _prepare_and_verify_image_export(at, fmt_choice="PNG", expected_bgr=clahe_bgr)
    at = _prepare_and_verify_image_export(at, fmt_choice="JPEG", expected_bgr=clahe_bgr)

    # 4. Return to Enhancement: apply Brightness/Contrast (alpha=1.35, beta=18.0) against warped baseline
    at = _switch_to(at, "enhancement")
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    warped_baseline = pipe.last_scan_result.warped_image.copy()

    at = at.selectbox(key="enh_widget_mode").select("brightness_contrast").run()
    at = at.slider(key="enh_widget_brightness_alpha").set_value(1.35).run()
    at = at.slider(key="enh_widget_brightness_beta").set_value(18.0).run()
    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    enh_bc = pipe.last_enhancement
    assert enh_bc is not None
    assert enh_bc.mode == "brightness_contrast"
    assert enh_bc.is_binary is False
    assert enh_bc.parameters["alpha"] == pytest.approx(1.35)
    assert enh_bc.parameters["beta"] == pytest.approx(18.0)
    assert float(np.mean(enh_bc.image)) > float(np.mean(warped_baseline))

    # 5. Select Original mode and verify restoration against warped baseline
    at = at.selectbox(key="enh_widget_mode").select("original").run()
    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    enh_orig = pipe.last_enhancement
    assert enh_orig is not None
    assert enh_orig.mode == "original"
    assert enh_orig.image.ndim == 3 and enh_orig.image.shape[2] == 3
    assert enh_orig.parameters["output_channels"] == 3
    assert np.array_equal(enh_orig.image, warped_baseline)
    orig_bgr = enh_orig.image.copy()

    # 6. Export Original result separately as PNG and JPEG and decode both
    at = _switch_to(at, "export")
    assert len(at.exception) == 0, at.exception
    assert "export_single_prepared_payload" not in at.session_state
    at = _prepare_and_verify_image_export(at, fmt_choice="PNG", expected_bgr=orig_bgr)
    at = _prepare_and_verify_image_export(at, fmt_choice="JPEG", expected_bgr=orig_bgr)

    # 7. Confirm full-resolution source image immutability throughout
    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.full_res_bgr is not None
    final_source_bytes = pipe.frame.full_res_bgr.tobytes()
    assert final_source_bytes == source_bytes_snapshot
    assert hashlib.sha256(final_source_bytes).hexdigest() == source_sha256_snapshot


_HIGH_RES_DOC_CORNERS_FULL = np.array(
    [
        [220.0, 300.0],
        [1260.0, 300.0],
        [1260.0, 1700.0],
        [220.0, 1700.0],
    ],
    dtype=np.float64,
)
_HIGH_RES_MANUAL_CORNERS_FULL = np.array(
    [
        [260.0, 340.0],
        [1220.0, 340.0],
        [1220.0, 1660.0],
        [260.0, 1660.0],
    ],
    dtype=np.float64,
)
_EXIF_INVERSE_TRANSPOSE: dict[int, Image.Transpose] = {
    3: Image.Transpose.ROTATE_180,
    6: Image.Transpose.ROTATE_90,
    8: Image.Transpose.ROTATE_270,
}
_HIGH_RES_AUTO_MARKER_ROIS: dict[str, tuple[tuple[float, float, float, float], str]] = {
    "tl_red": ((0.09, 0.07, 0.16, 0.11), "red"),
    "tr_green": ((0.84, 0.07, 0.91, 0.11), "green"),
    "br_blue": ((0.84, 0.89, 0.91, 0.93), "blue"),
    "bl_yellow": ((0.09, 0.89, 0.16, 0.93), "yellow"),
}
_HIGH_RES_MANUAL_MARKER_ROIS: dict[str, tuple[tuple[float, float, float, float], str]] = {
    "tl_red": ((0.06, 0.045, 0.13, 0.09), "red"),
    "tr_green": ((0.87, 0.045, 0.94, 0.09), "green"),
    "br_blue": ((0.87, 0.91, 0.94, 0.955), "blue"),
    "bl_yellow": ((0.06, 0.91, 0.13, 0.955), "yellow"),
}


def _make_high_res_exif_doc_jpeg(*, orientation: int) -> bytes:
    """Create a 1480x2000 upright document encoded as EXIF-tagged JPEG."""
    img = Image.new("RGB", (1480, 2000), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 220, 300, 1260, 1700
    draw.rectangle([x0, y0, x1, y1], fill=(242, 240, 234))

    # Asymmetric four-corner markers inside both auto and manual crop boundaries
    draw.rectangle([300, 380, 400, 480], fill=(215, 35, 35))    # TL Red
    draw.rectangle([1080, 380, 1180, 480], fill=(30, 180, 50))   # TR Green
    draw.rectangle([1080, 1520, 1180, 1620], fill=(25, 65, 215)) # BR Blue
    draw.rectangle([300, 1520, 400, 1620], fill=(230, 200, 30))  # BL Yellow

    # Text-like horizontal bars kept clear of the corner marker regions
    for y in range(560, 1440, 65):
        draw.rectangle([320, y, 1160, y + 20], fill=(30, 30, 30))

    raw_pil = (
        img.transpose(_EXIF_INVERSE_TRANSPOSE[orientation])
        if orientation in _EXIF_INVERSE_TRANSPOSE
        else img.copy()
    )
    exif = Image.Exif()
    exif[274] = orientation
    buf = io.BytesIO()
    raw_pil.save(buf, format="JPEG", quality=95, subsampling=0, exif=exif.tobytes())
    return buf.getvalue()


def _assert_quad_marker_rois(
    image_bgr: np.ndarray,
    rois: dict[str, tuple[tuple[float, float, float, float], str]],
) -> None:
    """Verify four-corner colour markers confirm upright orientation without flips or rotations."""
    assert image_bgr.ndim == 3 and image_bgr.shape[2] == 3
    rgb = image_bgr[:, :, ::-1]
    h, w = int(rgb.shape[0]), int(rgb.shape[1])

    for name, ((fx0, fy0, fx1, fy1), expected_color) in rois.items():
        y0, y1 = int(round(fy0 * h)), int(round(fy1 * h))
        x0, x1 = int(round(fx0 * w)), int(round(fx1 * w))
        patch = rgb[y0:y1, x0:x1]
        assert patch.size > 0, f"Empty ROI for {name}"
        r_m = float(np.mean(patch[:, :, 0]))
        g_m = float(np.mean(patch[:, :, 1]))
        b_m = float(np.mean(patch[:, :, 2]))
        if expected_color == "red":
            assert r_m - max(g_m, b_m) >= 80.0, f"{name} expected red, got RGB=({r_m:.1f}, {g_m:.1f}, {b_m:.1f})"
        elif expected_color == "green":
            assert g_m - max(r_m, b_m) >= 80.0, f"{name} expected green, got RGB=({r_m:.1f}, {g_m:.1f}, {b_m:.1f})"
        elif expected_color == "blue":
            assert b_m - max(r_m, g_m) >= 80.0, f"{name} expected blue, got RGB=({r_m:.1f}, {g_m:.1f}, {b_m:.1f})"
        elif expected_color == "yellow":
            assert min(r_m, g_m) - b_m >= 80.0, f"{name} expected yellow, got RGB=({r_m:.1f}, {g_m:.1f}, {b_m:.1f})"
        else:
            raise AssertionError(f"Unsupported marker color {expected_color!r}")


@pytest.mark.integration
@pytest.mark.parametrize("orientation", [6, 8, 3])
def test_high_res_exif_normalization_and_post_warp_orientation(orientation: int):
    """Verify single-pass EXIF normalization, working downscaling, warped corner markers, and PNG export."""
    jpeg_bytes = _make_high_res_exif_doc_jpeg(orientation=orientation)
    expected_raw_size = (2000, 1480) if orientation in {6, 8} else (1480, 2000)

    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload(f"exif_{orientation}.jpg", jpeg_bytes, "image/jpeg").run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    frame = pipe.frame
    assert frame is not None and frame.full_res_bgr is not None
    meta = frame.metadata
    assert meta.exif_orientation == orientation
    assert meta.exif_transposed is True
    assert (meta.raw_width, meta.raw_height) == expected_raw_size
    assert (meta.width, meta.height) == (1480, 2000)
    assert frame.full_res_shape == (2000, 1480)
    assert frame.working_shape == (1080, 799)
    assert frame.scale_x == pytest.approx(799.0 / 1480.0)
    assert frame.scale_y == pytest.approx(1080.0 / 2000.0)
    source_snapshot = frame.full_res_bgr.tobytes()

    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.current_detection is not None and pipe.current_detection.success is True

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    scan_res = pipe.last_scan_result
    assert scan_res is not None and scan_res.warped_image is not None
    assert scan_res.output_size == (int(scan_res.warped_image.shape[1]), int(scan_res.warped_image.shape[0]))
    _assert_quad_marker_rois(scan_res.warped_image, _HIGH_RES_AUTO_MARKER_ROIS)

    at = _switch_to(at, "export")
    at = at.selectbox(key="export_single_fmt").select("PNG").run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    png_bytes, filename, mime, stats = at.session_state["export_single_prepared_payload"]
    assert mime == "image/png" and filename.endswith(".png")
    assert stats["dimensions"] == scan_res.output_size
    with Image.open(io.BytesIO(png_bytes)) as decoded_png:
        decoded_png.load()
        assert decoded_png.format == "PNG"
        assert decoded_png.size == scan_res.output_size

    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.full_res_bgr.tobytes() == source_snapshot


@pytest.mark.integration
def test_high_res_manual_coordinate_scaling_and_state_integrity():
    """Verify origin vs pixel_center scaling, versioned manual nudges, exact warp size, rotation, and state."""
    jpeg_bytes = _make_high_res_exif_doc_jpeg(orientation=6)

    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    # 1. Upload EXIF-6 high-res document and verify bidirectional coordinate mapping formulas
    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("manual_scaling_exif6.jpg", jpeg_bytes, "image/jpeg").run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    frame = pipe.frame
    assert frame is not None and frame.full_res_bgr is not None
    assert frame.full_res_shape == (2000, 1480)
    assert frame.working_shape == (1080, 799)
    assert frame.scale_x == pytest.approx(799.0 / 1480.0)
    assert frame.scale_y == pytest.approx(1080.0 / 2000.0)
    source_snapshot = frame.full_res_bgr.tobytes()

    scale_vec = np.array([frame.scale_x, frame.scale_y], dtype=np.float64)
    pts_work_origin = _HIGH_RES_MANUAL_CORNERS_FULL * scale_vec
    recovered_origin = map_working_corners_to_full_res(
        pts_work_origin, frame, coordinate_mode="origin", clip=False
    )
    assert float(np.max(np.linalg.norm(recovered_origin - _HIGH_RES_MANUAL_CORNERS_FULL, axis=1))) < 1e-9

    pts_work_pc = (_HIGH_RES_MANUAL_CORNERS_FULL + 0.5) * scale_vec - 0.5
    recovered_pc = map_working_corners_to_full_res(
        pts_work_pc, frame, coordinate_mode="pixel_center", clip=False
    )
    assert float(np.max(np.linalg.norm(recovered_pc - _HIGH_RES_MANUAL_CORNERS_FULL, axis=1))) < 1e-9

    # 2. Run auto detection and measure detection localization error independently
    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    det = get_pipeline(at.session_state).current_detection
    assert det is not None and det.success is True and det.corners_full_res is not None
    auto_det_err = float(np.max(np.linalg.norm(det.corners_full_res - _HIGH_RES_DOC_CORNERS_FULL, axis=1)))
    assert auto_det_err <= 4.0, f"Auto-detection error exceeded 4.0 full-res px: {auto_det_err:.3f}"

    # 3. Navigate to Manual Adjustment, enter deterministic rounded working corners, and exercise nudges
    at = _switch_to(at, "manual_adjustment")
    assert len(at.exception) == 0, at.exception
    assert at.selectbox(key="corner_editor_nudge_step").value == 5

    target_work_rounded = np.round(pts_work_origin, 1)
    ver_init = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    for idx in range(4):
        at = at.number_input(key=f"corner_{idx}_x_v{ver_init}").set_value(float(target_work_rounded[idx, 0])).run()
        at = at.number_input(key=f"corner_{idx}_y_v{ver_init}").set_value(float(target_work_rounded[idx, 1])).run()
    assert len(at.exception) == 0, at.exception

    # Nudge P0 right (+5 px) and back left (-5 px), reacquiring versioned widget keys each rerun
    ver_pre_nudge = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    at = at.button(key="nudge_0_right").click().run()
    assert len(at.exception) == 0, at.exception
    ver_after_right = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    assert ver_after_right > ver_pre_nudge
    assert at.number_input(key=f"corner_0_x_v{ver_after_right}").value == pytest.approx(
        float(target_work_rounded[0, 0]) + 5.0
    )
    assert np.allclose(
        at.session_state[SessionKeys.DRAFT_CORNERS_WORKING][0],
        [float(target_work_rounded[0, 0]) + 5.0, float(target_work_rounded[0, 1])],
    )

    at = at.button(key="nudge_0_left").click().run()
    assert len(at.exception) == 0, at.exception
    ver_after_left = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    assert ver_after_left > ver_after_right
    assert at.number_input(key=f"corner_0_x_v{ver_after_left}").value == pytest.approx(
        float(target_work_rounded[0, 0])
    )
    assert np.allclose(at.session_state[SessionKeys.DRAFT_CORNERS_WORKING], target_work_rounded)

    # 4. Apply in 'origin' coordinate mode and verify mapped corners, exact output dimensions & marker ROIs
    assert at.selectbox(key="manual_widget_coordinate_mode").value == "origin"
    at.session_state["export_single_prepared_payload"] = (b"stale", "stale.png", "image/png", {})
    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert "export_single_prepared_payload" not in at.session_state

    pipe = get_pipeline(at.session_state)
    frame = pipe.frame
    assert pipe.manual_override is True
    assert pipe.last_transformation is not None and pipe.last_transformation.coordinate_mode == "origin"
    expected_origin_full = map_working_corners_to_full_res(
        target_work_rounded, frame, coordinate_mode="origin", clip=True
    )
    mapped_origin_err = float(
        np.max(np.linalg.norm(pipe.current_detection.corners_full_res - expected_origin_full, axis=1))
    )
    assert mapped_origin_err < 1e-6
    quantized_err = float(
        np.max(np.linalg.norm(pipe.current_detection.corners_full_res - _HIGH_RES_MANUAL_CORNERS_FULL, axis=1))
    )
    assert quantized_err < 0.25, f"UI quantization error exceeded 0.25 px: {quantized_err:.4f}"

    top_e, right_e, bottom_e, left_e = compute_edge_lengths(pipe.current_detection.corners_full_res)
    intrinsic_policy = "landscape" if (top_e + bottom_e) > (left_e + right_e) else "portrait"
    expected_dims = compute_output_dimensions(
        pipe.current_detection.corners_full_res,
        orientation_policy=intrinsic_policy,
    )
    assert pipe.last_scan_result.output_size == expected_dims
    assert pipe.last_scan_result.warped_image is not None
    _assert_quad_marker_rois(pipe.last_scan_result.warped_image, _HIGH_RES_MANUAL_MARKER_ROIS)

    # 5. Switch to 'pixel_center' and verify expected sub-pixel mapping offset
    at = at.selectbox(key="manual_widget_coordinate_mode").select("pixel_center").run()
    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.last_transformation.coordinate_mode == "pixel_center"
    expected_pc_full = map_working_corners_to_full_res(
        target_work_rounded, frame, coordinate_mode="pixel_center", clip=True
    )
    assert float(
        np.max(np.linalg.norm(pipe.current_detection.corners_full_res - expected_pc_full, axis=1))
    ) < 1e-6
    expected_offset = np.array(
        [0.5 * (1.0 / frame.scale_x - 1.0), 0.5 * (1.0 / frame.scale_y - 1.0)],
        dtype=np.float64,
    )
    assert np.allclose(
        pipe.current_detection.corners_full_res - expected_origin_full,
        expected_offset,
        atol=1e-6,
    )

    # 6. Rotate 90 CW and verify cross-page Scan, Export, Evaluation consistency & source immutability
    pre_rot_size = pipe.last_scan_result.output_size
    at.session_state["export_single_prepared_payload"] = (b"stale", "stale.png", "image/png", {})
    at = at.button(key="manual_rot_90_cw").click().run()
    assert len(at.exception) == 0, at.exception
    assert "export_single_prepared_payload" not in at.session_state

    pipe = get_pipeline(at.session_state)
    assert pipe.rotation_degrees == 90
    assert pipe.manual_override is True
    rotated_size = pipe.last_scan_result.output_size
    assert rotated_size == (pre_rot_size[1], pre_rot_size[0])

    at = _switch_to(at, "scan")
    assert len(at.exception) == 0, at.exception
    assert at.selectbox(key="scan_widget_orientation_policy_disabled").disabled is True
    assert at.checkbox(key="scan_widget_allow_fallback_disabled").disabled is True

    at = _switch_to(at, "export")
    assert len(at.exception) == 0, at.exception
    at = at.selectbox(key="export_single_fmt").select("PNG").run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    png_bytes, _, _, stats = at.session_state["export_single_prepared_payload"]
    assert stats["dimensions"] == rotated_size
    with Image.open(io.BytesIO(png_bytes)) as rot_png:
        rot_png.load()
        assert rot_png.size == rotated_size

    at = _switch_to(at, "evaluation")
    assert len(at.exception) == 0, at.exception
    assert any(m.label == "Output Size" for m in at.metric)

    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.full_res_bgr.tobytes() == source_snapshot


def _make_empty_bytes() -> bytes:
    """Return an empty zero-byte buffer."""
    return b""


def _make_corrupt_jpeg_bytes() -> bytes:
    """Return malformed JPEG header bytes."""
    return b"\xff\xd8\xff\xe0corrupt"


def _make_gif_bytes() -> bytes:
    """Return a valid 64x64 GIF image payload."""
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 210, 220)).save(buf, format="GIF")
    return buf.getvalue()


def _make_tiny_png_bytes() -> bytes:
    """Return a valid 32x32 PNG below min_image_dimension=64."""
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 210, 220)).save(buf, format="PNG")
    return buf.getvalue()


def _make_oversized_jpg_bytes() -> bytes:
    """Return a payload 1 byte above application.max_upload_size_mb=20."""
    return b"\xff" * (20 * 1024 * 1024 + 1)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("case_name", "filename", "mime_type", "payload_factory", "expected_prefix", "expected_substr"),
    [
        ("empty_bytes", "empty.png", "image/png", _make_empty_bytes, "Image load error:", "empty (0 bytes)"),
        ("corrupt_jpeg", "corrupt.jpg", "image/jpeg", _make_corrupt_jpeg_bytes, "Image load error:", "Failed to decode image"),
        ("spoofed_gif", "spoofed.png", "image/png", _make_gif_bytes, "Invalid image:", "not supported"),
        ("undersized_png", "tiny.png", "image/png", _make_tiny_png_bytes, "Invalid image:", "below minimum 64px"),
        ("oversized_jpeg", "oversized.jpg", "image/jpeg", _make_oversized_jpg_bytes, "Invalid image:", "exceeds maximum allowed size"),
    ],
)
def test_invalid_upload_rejection_matrix_and_state_preservation(
    case_name: str,
    filename: str,
    mime_type: str,
    payload_factory: Callable[[], bytes],
    expected_prefix: str,
    expected_substr: str,
):
    """Verify invalid uploads preserve active state atomically and recover on a subsequent valid upload."""
    baseline_png = _make_doc_png()
    recovered_png = _make_doc_png(width=560, height=680, doc_rect=(65, 75, 495, 605))

    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    # 1. Populate valid scanned + enhanced + single-exported + queued session
    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("baseline.png", baseline_png, "image/png").run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "enhancement")
    at = at.selectbox(key="enh_widget_mode").select("otsu").run()
    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "export")
    at = at.selectbox(key="export_single_fmt").select("PNG").run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert get_export_manager(at.session_state).page_count == 0

    at = at.button(key="export_queue_add_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert get_export_manager(at.session_state).page_count == 1

    # Snapshot all relevant state before invalid upload
    prior_pipe = get_pipeline(at.session_state)
    prior_sig = at.session_state[SessionKeys.UPLOAD_SIGNATURE]
    prior_scan_result = prior_pipe.last_scan_result
    prior_artifacts = prior_pipe.last_artifacts
    assert prior_scan_result is not None and prior_artifacts is not None

    prior_det_opts = at.session_state[SessionKeys.APPLIED_DETECTION_OPTIONS]
    prior_warp_opts = at.session_state[SessionKeys.APPLIED_WARP_OPTIONS]
    prior_enh_opts = at.session_state[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS]
    assert prior_det_opts is not None and prior_warp_opts is not None and prior_enh_opts is not None

    prior_draft_corners = at.session_state[SessionKeys.DRAFT_CORNERS_WORKING].copy()
    prior_draft_ver = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])

    prior_mgr = get_export_manager(at.session_state)
    prior_page0 = prior_mgr.get_page(0).image.copy()
    prior_single_payload = at.session_state["export_single_prepared_payload"]

    # 2. Submit parametrized invalid payload and verify complete atomic preservation
    at = _switch_to(at, "upload")
    bad_payload = payload_factory()
    at = at.file_uploader[0].upload(filename, bad_payload, mime_type).run()
    del bad_payload
    assert len(at.exception) == 0, f"[{case_name}] unexpected exception: {at.exception}"

    assert any(expected_prefix in e.value and expected_substr in e.value for e in at.error), (
        f"[{case_name}] expected error ({expected_prefix} ... {expected_substr}), got {[e.value for e in at.error]}"
    )
    assert any("Previous valid document and results were preserved." in i.value for i in at.info)

    curr_pipe = get_pipeline(at.session_state)
    assert curr_pipe is prior_pipe
    assert curr_pipe.last_scan_result is prior_scan_result
    assert curr_pipe.last_artifacts is prior_artifacts

    assert at.session_state[SessionKeys.UPLOAD_SIGNATURE] == prior_sig
    last_err = at.session_state[SessionKeys.LAST_UPLOAD_ERROR]
    assert isinstance(last_err, str) and expected_prefix in last_err and expected_substr in last_err
    assert at.session_state[SessionKeys.APPLIED_DETECTION_OPTIONS] == prior_det_opts
    assert at.session_state[SessionKeys.APPLIED_WARP_OPTIONS] == prior_warp_opts
    assert at.session_state[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] == prior_enh_opts
    assert np.array_equal(at.session_state[SessionKeys.DRAFT_CORNERS_WORKING], prior_draft_corners)
    assert int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION]) == prior_draft_ver

    curr_mgr = get_export_manager(at.session_state)
    assert curr_mgr is prior_mgr
    assert curr_mgr.page_count == 1
    assert np.array_equal(curr_mgr.get_page(0).image, prior_page0)
    assert "export_single_prepared_payload" in at.session_state
    assert at.session_state["export_single_prepared_payload"] == prior_single_payload

    # 3. Recover via valid upload replacement
    at = at.file_uploader[0].upload("recovered.png", recovered_png, "image/png").run()
    assert len(at.exception) == 0, at.exception

    rec_pipe = get_pipeline(at.session_state)
    assert rec_pipe is not prior_pipe
    assert rec_pipe.frame is not None
    assert rec_pipe.last_scan_result is None
    assert rec_pipe.last_artifacts is not None
    assert rec_pipe.last_artifacts is not prior_artifacts
    assert rec_pipe.last_artifacts.preprocessed is rec_pipe.frame
    assert rec_pipe.last_artifacts.canny_edges is None
    assert rec_pipe.last_artifacts.warped_raw is None

    new_sig = at.session_state[SessionKeys.UPLOAD_SIGNATURE]
    assert new_sig != prior_sig and new_sig[0] == "recovered.png"
    assert at.session_state[SessionKeys.LAST_UPLOAD_ERROR] is None
    assert at.session_state[SessionKeys.APPLIED_DETECTION_OPTIONS] is None
    assert at.session_state[SessionKeys.APPLIED_WARP_OPTIONS] is None
    assert at.session_state[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] is None
    assert at.session_state[SessionKeys.DRAFT_CORNERS_WORKING] is None
    assert int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION]) == prior_draft_ver + 1

    rec_mgr = get_export_manager(at.session_state)
    assert rec_mgr is prior_mgr
    assert rec_mgr.page_count == 1
    assert np.array_equal(rec_mgr.get_page(0).image, prior_page0)

    # 4. Separate single-image export and batch queue operations
    at = _switch_to(at, "export")
    assert len(at.exception) == 0, at.exception
    assert "export_single_prepared_payload" not in at.session_state
    assert get_export_manager(at.session_state).page_count == 1
    assert np.array_equal(get_export_manager(at.session_state).get_page(0).image, prior_page0)

    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    recovered_size = get_pipeline(at.session_state).last_scan_result.output_size
    assert recovered_size is not None

    at = _switch_to(at, "export")
    at = at.selectbox(key="export_single_fmt").select("PNG").run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    png_bytes, _, png_mime, png_stats = at.session_state["export_single_prepared_payload"]
    assert png_mime == "image/png"
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_stats["dimensions"] == recovered_size
    assert get_export_manager(at.session_state).page_count == 1

    at = at.button(key="export_queue_add_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert get_export_manager(at.session_state).page_count == 2
    assert np.array_equal(get_export_manager(at.session_state).get_page(0).image, prior_page0)


@pytest.mark.integration
def test_framework_disallowed_extension_and_empty_session_recovery():
    """Verify Streamlit framework extension rejection separately from empty-session loader rejection & recovery."""
    # AppTest 1: Framework-level rejection of disallowed extension before app code runs
    at1 = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at1.exception) == 0, at1.exception
    at1 = _switch_to(at1, "upload")
    at1 = at1.file_uploader[0].upload("notes.txt", b"plain-text-content", "text/plain").run()
    assert len(at1.exception) >= 1
    assert any("Invalid file extension" in str(exc.value) for exc in at1.exception)

    # AppTest 2: Application-level empty-session corrupt upload failure followed by valid recovery
    at2 = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at2.exception) == 0, at2.exception
    at2 = _switch_to(at2, "upload")
    at2 = at2.file_uploader[0].upload("corrupt.png", b"not-an-image", "image/png").run()
    assert len(at2.exception) == 0, at2.exception
    assert len(at2.error) >= 1
    assert not any("Previous valid document" in i.value for i in at2.info)

    pipe = get_pipeline(at2.session_state)
    assert pipe.frame is None
    assert pipe.current_detection is None
    assert pipe.last_scan_result is None
    assert pipe.last_artifacts is None or pipe.last_artifacts.preprocessed is None
    assert at2.session_state[SessionKeys.UPLOAD_SIGNATURE] is None
    assert bool(at2.session_state[SessionKeys.LAST_UPLOAD_ERROR])

    valid_png = _make_doc_png()
    at2 = at2.file_uploader[0].upload("valid_after_fail.png", valid_png, "image/png").run()
    assert len(at2.exception) == 0, at2.exception
    assert at2.session_state[SessionKeys.LAST_UPLOAD_ERROR] is None
    pipe = get_pipeline(at2.session_state)
    assert pipe.frame is not None and pipe.frame.metadata.source_name == "valid_after_fail.png"

    at2 = _switch_to(at2, "detection")
    at2 = at2.button(key="detection_run_btn").click().run()
    assert len(at2.exception) == 0, at2.exception

    at2 = _switch_to(at2, "scan")
    at2 = at2.button(key="scan_run_btn").click().run()
    assert len(at2.exception) == 0, at2.exception

    at2 = _switch_to(at2, "export")
    at2 = at2.selectbox(key="export_single_fmt").select("PNG").run()
    at2 = at2.button(key="export_single_prepare_btn").click().run()
    assert len(at2.exception) == 0, at2.exception
    payload, _, mime, _ = at2.session_state["export_single_prepared_payload"]
    assert mime == "image/png" and payload.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.integration
def test_detection_failure_manual_corner_recovery_scan_retry_and_export():
    """Verify Detection failure -> disabled fallback Scan -> Manual Stage A -> Scan retry Stage B -> Export Stage C."""
    gray_buf = io.BytesIO()
    Image.new("RGB", (480, 600), (132, 132, 132)).save(gray_buf, format="PNG")
    gray_png = gray_buf.getvalue()

    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload("featureless.png", gray_png, "image/png").run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.full_res_bgr is not None
    source_snapshot = pipe.frame.full_res_bgr.tobytes()

    # Stage A: Detection failure & 10% inset initialization -> Scan warning -> Manual adjustment
    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    det = pipe.current_detection
    assert det is not None and det.success is False and det.fallback_used is True
    assert any("Automatic detection did not find a confident quadrilateral" in w.value for w in at.warning)
    expected_inset = build_manual_inset_quad(pipe.frame.working_shape, inset_ratio=0.10)
    assert np.allclose(at.session_state[SessionKeys.DRAFT_CORNERS_WORKING], expected_inset)

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert get_pipeline(at.session_state).last_scan_result.warped_image is None
    assert any("fallback warping is disabled" in w.value for w in at.warning)

    at = _switch_to(at, "manual_adjustment")
    assert len(at.exception) == 0, at.exception
    custom_corners = [
        (60.0, 80.0),
        (420.0, 80.0),
        (420.0, 520.0),
        (60.0, 520.0),
    ]
    ver_init = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    for idx, (cx, cy) in enumerate(custom_corners):
        at = at.number_input(key=f"corner_{idx}_x_v{ver_init}").set_value(cx).run()
        at = at.number_input(key=f"corner_{idx}_y_v{ver_init}").set_value(cy).run()

    at.session_state["scan_single_export_prepared_payload"] = (b"stale", "s.png", "image/png", {})
    at.session_state["enh_single_export_prepared_payload"] = (b"stale", "e.png", "image/png", {})
    at.session_state["export_single_prepared_payload"] = (b"stale", "x.png", "image/png", {})

    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert np.allclose(pipe.current_detection.corners_working, custom_corners)
    applied_warp_a = at.session_state[SessionKeys.APPLIED_WARP_OPTIONS]
    assert applied_warp_a is not None
    assert applied_warp_a["orientation_policy"] == "preserve"
    assert applied_warp_a["output_aspect_ratio"] == "auto"
    assert pipe.last_transformation is not None
    assert pipe.last_scan_result is not None and pipe.last_scan_result.warped_image is not None
    assert int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION]) > ver_init
    assert "scan_single_export_prepared_payload" not in at.session_state
    assert "enh_single_export_prepared_payload" not in at.session_state
    assert "export_single_prepared_payload" not in at.session_state
    assert any("Applied manual corners and updated full-resolution scan." in s.value for s in at.success)

    # Stage B: Explicit Scan retry with A4 aspect ratio while preserving manual corners
    at = _switch_to(at, "scan")
    assert len(at.exception) == 0, at.exception
    assert at.selectbox(key="scan_widget_orientation_policy_disabled").disabled is True
    assert at.checkbox(key="scan_widget_allow_fallback_disabled").disabled is True

    at.session_state["scan_single_export_prepared_payload"] = (b"stale", "s.png", "image/png", {})
    at.session_state["enh_single_export_prepared_payload"] = (b"stale", "e.png", "image/png", {})
    at.session_state["export_single_prepared_payload"] = (b"stale", "x.png", "image/png", {})

    at = at.selectbox(key="scan_widget_aspect_ratio").select("A4").run()
    assert has_pending_warp_changes(at.session_state) is True

    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert np.allclose(pipe.current_detection.corners_working, custom_corners)
    assert at.session_state[SessionKeys.APPLIED_WARP_OPTIONS]["output_aspect_ratio"] == "A4"
    assert has_pending_warp_changes(at.session_state) is False
    assert pipe.last_scan_result is not None and pipe.last_scan_result.warped_image is not None
    assert pipe.last_scan_result.output_size == (2480, 3508)
    assert "scan_single_export_prepared_payload" not in at.session_state
    assert "enh_single_export_prepared_payload" not in at.session_state
    assert "export_single_prepared_payload" not in at.session_state

    # Stage C: Export PNG and PDF cleanly and verify source immutability
    at = _switch_to(at, "export")
    assert len(at.exception) == 0, at.exception

    at = at.selectbox(key="export_single_fmt").select("PNG").run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    png_bytes, png_name, png_mime, png_stats = at.session_state["export_single_prepared_payload"]
    assert png_mime == "image/png" and png_name.endswith(".png")
    assert png_stats["dimensions"] == (2480, 3508)
    with Image.open(io.BytesIO(png_bytes)) as decoded_png:
        decoded_png.load()
        assert decoded_png.size == (2480, 3508)

    at = at.selectbox(key="export_single_fmt").select("PDF").run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pdf_bytes, pdf_name, pdf_mime, pdf_stats = at.session_state["export_single_prepared_payload"]
    assert pdf_mime == "application/pdf" and pdf_name.endswith(".pdf")
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_stats["format"] == "PDF"
    assert pdf_stats["page_count"] == 1
    assert get_export_manager(at.session_state).page_count == 0

    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.full_res_bgr.tobytes() == source_snapshot


def _make_polygon_doc_png(
    polygon: list[tuple[int, int]] | np.ndarray,
    *,
    width: int = 520,
    height: int = 640,
    bg_bgr: tuple[int, int, int] = (48, 40, 35),
    paper_bgr: tuple[int, int, int] = (238, 240, 240),
) -> bytes:
    """Render a deterministic convex polygon document PNG with safely inset interior bars."""
    canvas = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
    poly_i32 = np.asarray(polygon, dtype=np.int32)
    cv2.fillConvexPoly(canvas, poly_i32, paper_bgr)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly_i32, 255)
    interior_mask = cv2.erode(mask, np.ones((45, 45), dtype=np.uint8))

    x_min, y_min, w_box, h_box = cv2.boundingRect(poly_i32)
    for y in range(y_min + 35, y_min + h_box - 25, 36):
        bar = np.zeros((height, width), dtype=np.uint8)
        cv2.rectangle(bar, (x_min + 25, y), (x_min + w_box - 25, min(height - 1, y + 10)), 255, -1)
        canvas[(bar > 0) & (interior_mask > 0)] = (32, 32, 32)

    ok, encoded = cv2.imencode(".png", canvas)
    assert ok, "Failed to encode synthetic polygon PNG"
    return encoded.tobytes()


def _make_rotated_marker_doc_png(
    *,
    angle_deg: float,
    width: int = 560,
    height: int = 640,
    doc_width: int = 220,
    doc_height: int = 320,
) -> tuple[bytes, np.ndarray]:
    """Create a rotated upright portrait doc with an asymmetric canonical TL red marker."""
    bg_bgr = (48, 40, 35)
    paper_bgr = (238, 240, 240)
    cx, cy = width / 2.0, height / 2.0
    x0 = int(round(cx - doc_width / 2.0))
    y0 = int(round(cy - doc_height / 2.0))
    x1 = x0 + doc_width
    y1 = y0 + doc_height

    upright = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
    cv2.rectangle(upright, (x0, y0), (x1, y1), paper_bgr, -1)
    # Asymmetric bright red square in canonical TL [18:54, 18:54] inside doc (BGR red = ch 2)
    cv2.rectangle(upright, (x0 + 18, y0 + 18), (x0 + 54, y0 + 54), (20, 20, 230), -1)
    # Interior text bars kept strictly clear of all four corner [14:58] verification zones
    for y in range(y0 + 82, y1 - 82, 34):
        cv2.rectangle(upright, (x0 + 28, y), (x1 - 28, y + 10), (30, 30, 30), -1)

    rot_mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    rotated = cv2.warpAffine(
        upright,
        rot_mat,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_bgr,
    )

    canonical_corners = np.array(
        [
            [float(x0), float(y0)],
            [float(x1), float(y0)],
            [float(x1), float(y1)],
            [float(x0), float(y1)],
        ],
        dtype=np.float64,
    )
    ones = np.ones((4, 1), dtype=np.float64)
    planted_corners = np.hstack([canonical_corners, ones]) @ rot_mat.T

    ok, encoded = cv2.imencode(".png", rotated)
    assert ok, "Failed to encode rotated synthetic doc PNG"
    return encoded.tobytes(), planted_corners


def _upload_and_detect(at: AppTest, *, filename: str, png_bytes: bytes) -> tuple[AppTest, bytes]:
    """Upload a PNG image, snapshot source bytes, and run Document Detection."""
    at = _switch_to(at, "upload")
    at = at.file_uploader[0].upload(filename, png_bytes, "image/png").run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None and pipe.frame.full_res_bgr is not None
    source_snapshot = pipe.frame.full_res_bgr.tobytes()

    at = _switch_to(at, "detection")
    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    return at, source_snapshot


def _verify_png_export_matches_bgr(at: AppTest, *, expected_bgr: np.ndarray, expected_size: tuple[int, int]) -> tuple[AppTest, np.ndarray]:
    """Prepare PNG export in Export page, verify dimensions and exact pixel parity, and return decoded pixels."""
    at = _switch_to(at, "export")
    assert len(at.exception) == 0, at.exception
    at = at.selectbox(key="export_single_fmt").select("PNG").run()
    at = at.button(key="export_single_prepare_btn").click().run()
    assert len(at.exception) == 0, at.exception

    png_bytes, filename, mime, stats = at.session_state["export_single_prepared_payload"]
    assert mime == "image/png" and filename.endswith(".png")
    assert stats["dimensions"] == expected_size

    with Image.open(io.BytesIO(png_bytes)) as decoded_png:
        decoded_png.load()
        assert decoded_png.format == "PNG"
        assert decoded_png.size == expected_size
        if expected_bgr.ndim == 2:
            assert decoded_png.mode == "L"
            decoded_gray = np.asarray(decoded_png, dtype=np.uint8)
            assert np.array_equal(decoded_gray, expected_bgr)
            return at, decoded_gray

        assert decoded_png.mode == "RGB"
        png_rgb = np.asarray(decoded_png, dtype=np.uint8)

    expected_rgb = cv2.cvtColor(expected_bgr, cv2.COLOR_BGR2RGB)
    assert np.array_equal(png_rgb, expected_rgb)
    return at, png_rgb


@pytest.mark.integration
@pytest.mark.parametrize(
    ("case_id", "polygon", "expected_edges", "expect_touch", "expect_clipped", "expect_review", "expected_scan_dims"),
    [
        ("touch_left", [(0, 120), (340, 120), (340, 500), (0, 500)], {"left"}, True, False, False, (340, 380)),
        ("touch_right", [(180, 120), (519, 120), (519, 500), (180, 500)], {"right"}, True, False, False, (339, 380)),
        ("touch_top", [(90, 0), (430, 0), (430, 440), (90, 440)], {"top"}, True, False, False, (340, 440)),
        ("touch_bottom", [(90, 200), (430, 200), (430, 639), (90, 639)], {"bottom"}, True, False, False, (340, 439)),
        ("touch_top_left_adj", [(0, 0), (360, 0), (360, 420), (0, 420)], {"top", "left"}, True, False, False, (360, 420)),
        ("touch_opposing_lr", [(0, 140), (519, 140), (519, 480), (0, 480)], {"left", "right"}, True, False, True, (519, 340)),
        ("near_margin_control", [(14, 14), (505, 14), (505, 625), (14, 625)], set(), False, False, False, (491, 611)),
    ],
)
def test_boundary_touching_scenarios_and_near_margin_control(
    case_id: str,
    polygon: list[tuple[int, int]],
    expected_edges: set[str],
    expect_touch: bool,
    expect_clipped: bool,
    expect_review: bool,
    expected_scan_dims: tuple[int, int],
):
    """Verify boundary-touching, opposing-edge manual review without clipping, and near-margin control."""
    png_bytes = _make_polygon_doc_png(polygon)
    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    at, source_snapshot = _upload_and_detect(at, filename=f"{case_id}.png", png_bytes=png_bytes)
    pipe = get_pipeline(at.session_state)
    det = pipe.current_detection
    assert det is not None and det.success is True, f"[{case_id}] detection failed"
    assert det.touches_boundary is expect_touch
    assert det.is_clipped is expect_clipped
    assert det.needs_manual_review is expect_review
    assert det.selected_candidate is not None
    assert set(det.selected_candidate.touching_edges) == expected_edges

    if expect_review:
        assert any("Detection needs manual review" in w.value for w in at.warning)
        assert any("ambiguous boundary contact" in r.lower() for r in det.reasons)
    else:
        assert any("Confident detection" in s.value for s in at.success)

    if expect_touch:
        assert any("Document touches image border" in i.value for i in at.info)
    else:
        assert not any("Document touches image border" in i.value for i in at.info)
        assert not any("clipped at frame boundaries" in w.value for w in at.warning)

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    scan_res = pipe.last_scan_result
    assert scan_res is not None and scan_res.warped_image is not None and scan_res.final_image is not None
    w_out, h_out = scan_res.output_size
    assert abs(w_out - expected_scan_dims[0]) <= 6 and abs(h_out - expected_scan_dims[1]) <= 6

    if case_id == "touch_opposing_lr":
        at = _switch_to(at, "manual_adjustment")
        assert len(at.exception) == 0, at.exception
        ver = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
        assert any(ni.key == f"corner_0_x_v{ver}" for ni in at.number_input)
        assert get_pipeline(at.session_state).current_detection.is_clipped is False

    at, _ = _verify_png_export_matches_bgr(
        at,
        expected_bgr=pipe.last_scan_result.final_image,
        expected_size=scan_res.output_size,
    )
    assert get_pipeline(at.session_state).frame.full_res_bgr.tobytes() == source_snapshot


def _install_clipping_stage_spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Attach non-invasive production-function spies for stages 1-7 using pytest monkeypatch."""
    obs: dict[str, object] = {
        "active": True,
        "find_contours_counts": [],
        "approx_vertex_counts": [],
        "signature_calls": [],
        "simplify_calls": [],
        "validate_calls": [],
        "selection_inputs": [],
        "dedup_calls": [],
    }

    orig_find_contours = contours_mod.cv2.findContours
    orig_approx_poly_dp = contours_mod.cv2.approxPolyDP
    orig_cropped_sig = contours_mod._polygon_has_cropped_corner_signature
    orig_simplify = contours_mod.simplify_polygon_to_quad
    orig_validate_quad = contours_mod.validate_quad_geometry
    orig_dedup = contours_mod.deduplicate_candidates
    orig_rank_and_select = scoring_mod.rank_and_select_document

    def spy_find_contours(*args, **kwargs):
        res = orig_find_contours(*args, **kwargs)
        if obs["active"]:
            contours_seq = res[0] if isinstance(res, tuple) and len(res) >= 1 else []
            obs["find_contours_counts"].append(len(contours_seq))
        return res

    def spy_approx_poly_dp(*args, **kwargs):
        res = orig_approx_poly_dp(*args, **kwargs)
        if obs["active"]:
            obs["approx_vertex_counts"].append(int(len(res)))
        return res

    def spy_cropped_sig(poly_padded, *args, **kwargs):
        res = orig_cropped_sig(poly_padded, *args, **kwargs)
        if obs["active"]:
            obs["signature_calls"].append((int(poly_padded.shape[0]), bool(res)))
        return res

    def spy_simplify(points, *args, **kwargs):
        res = orig_simplify(points, *args, **kwargs)
        if obs["active"]:
            obs["simplify_calls"].append(
                (
                    int(np.asarray(points).shape[0]),
                    tuple(res.shape) if res is not None else None,
                    bool(res is not None and np.all(np.isfinite(res))),
                )
            )
        return res

    def spy_validate_quad(*args, **kwargs):
        analysis, rej_reason = orig_validate_quad(*args, **kwargs)
        if obs["active"]:
            obs["validate_calls"].append(
                (
                    bool(kwargs.get("has_cropped_corner_signature", False)),
                    analysis is not None and rej_reason is None,
                    bool(analysis.is_clipped) if analysis is not None else False,
                    bool(analysis.touches_boundary) if analysis is not None else False,
                    tuple(analysis.touching_edges) if analysis is not None else (),
                )
            )
        return analysis, rej_reason

    def spy_dedup(candidates, *args, **kwargs):
        cand_in = list(candidates)
        dedup_out = orig_dedup(cand_in, *args, **kwargs)
        if obs["active"]:
            obs["dedup_calls"].append((cand_in, list(dedup_out)))
        return dedup_out

    def spy_rank_and_select(candidates_or_result, *args, **kwargs):
        if obs["active"]:
            raw_cands = (
                list(candidates_or_result.candidates)
                if hasattr(candidates_or_result, "candidates")
                else list(candidates_or_result)
            )
            obs["selection_inputs"].append(raw_cands)
        return orig_rank_and_select(candidates_or_result, *args, **kwargs)

    monkeypatch.setattr(contours_mod.cv2, "findContours", spy_find_contours)
    monkeypatch.setattr(contours_mod.cv2, "approxPolyDP", spy_approx_poly_dp)
    monkeypatch.setattr(contours_mod, "_polygon_has_cropped_corner_signature", spy_cropped_sig)
    monkeypatch.setattr(contours_mod, "simplify_polygon_to_quad", spy_simplify)
    monkeypatch.setattr(contours_mod, "validate_quad_geometry", spy_validate_quad)
    monkeypatch.setattr(contours_mod, "deduplicate_candidates", spy_dedup)
    monkeypatch.setattr(scoring_mod, "rank_and_select_document", spy_rank_and_select)
    return obs


@pytest.mark.integration
@pytest.mark.parametrize(
    ("case_id", "pentagon", "expected_edges", "recovery_quad", "expected_output_size"),
    [
        (
            "clipped_top_edge_pentagon",
            [(122, 0), (430, 0), (460, 470), (50, 470), (50, 62)],
            {"top"},
            [(90.0, 40.0), (410.0, 40.0), (440.0, 460.0), (60.0, 460.0)],
            (350, 421),
        ),
        (
            "clipped_right_corner_pentagon",
            [(80, 140), (484, 155), (519, 195), (519, 490), (80, 490)],
            {"right"},
            [(100.0, 165.0), (470.0, 165.0), (470.0, 470.0), (100.0, 470.0)],
            (370, 305),
        ),
    ],
)
def test_clipped_pentagon_detection_manual_review_and_recovery(
    case_id: str,
    pentagon: list[tuple[int, int]],
    expected_edges: set[str],
    recovery_quad: list[tuple[float, float]],
    expected_output_size: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify clipped-pentagon detection stages 1-8, initial snapshot retention, manual recovery, and PNG export."""
    png_bytes = _make_polygon_doc_png(pentagon)
    stage_obs = _install_clipping_stage_spies(monkeypatch)
    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    # Stage A: Automated detection verification (capture local initial_detection before manual recovery)
    at, source_snapshot = _upload_and_detect(at, filename=f"{case_id}.png", png_bytes=png_bytes)
    stage_obs["active"] = False

    # Stages 1-7: Runtime spy evidence from actual production execution
    find_counts: list[int] = stage_obs["find_contours_counts"]  # type: ignore[assignment]
    approx_verts: list[int] = stage_obs["approx_vertex_counts"]  # type: ignore[assignment]
    sig_calls: list[tuple[int, bool]] = stage_obs["signature_calls"]  # type: ignore[assignment]
    simp_calls: list[tuple[int, tuple[int, ...] | None, bool]] = stage_obs["simplify_calls"]  # type: ignore[assignment]
    val_calls: list[tuple[bool, bool, bool, bool, tuple[str, ...]]] = stage_obs["validate_calls"]  # type: ignore[assignment]
    sel_inputs: list[list[object]] = stage_obs["selection_inputs"]  # type: ignore[assignment]
    dedup_calls: list[tuple[list[object], list[object]]] = stage_obs["dedup_calls"]  # type: ignore[assignment]

    assert find_counts and max(find_counts) >= 1, f"[{case_id}] Stage 1 findContours captured no contours"
    assert any(5 <= n_verts <= 8 for n_verts in approx_verts), (
        f"[{case_id}] Stage 2 approxPolyDP produced no 5-8 vertex polygon: {approx_verts}"
    )
    assert any(5 <= n_verts <= 8 and clipped is True for n_verts, clipped in sig_calls), (
        f"[{case_id}] Stage 3 cropped-corner signature did not return True: {sig_calls}"
    )
    assert any(5 <= n_in <= 8 and out_shape == (4, 2) and is_finite for n_in, out_shape, is_finite in simp_calls), (
        f"[{case_id}] Stage 4 simplify_polygon_to_quad did not return valid (4, 2) array: {simp_calls}"
    )
    assert any(
        sig_flag is True and accepted is True and is_clipped is True and touches is True and set(edges) == expected_edges
        for sig_flag, accepted, is_clipped, touches, edges in val_calls
    ), f"[{case_id}] Stage 5 validate_quad_geometry did not accept clipped candidate: {val_calls}"
    assert sel_inputs and any(
        c.source == "contour_simplified"
        and c.is_clipped is True
        and c.touches_boundary is True
        and set(c.touching_edges) == expected_edges
        for c in sel_inputs[-1]
    ), f"[{case_id}] Stage 6 simplified clipped candidate did not reach selection"
    clipped_dedups = [(d_in, d_out) for d_in, d_out in dedup_calls if any(c.is_clipped for c in d_in)]
    assert clipped_dedups and all(
        any(
            c.is_clipped is True and c.touches_boundary is True and set(c.touching_edges) == expected_edges
            for c in d_out
        )
        for _, d_out in clipped_dedups
    ), f"[{case_id}] Stage 7 deduplicate_candidates dropped or stripped clipping metadata"

    # Stage 8: Final DetectionResult classification & UI alerts
    pipe = get_pipeline(at.session_state)
    initial_detection = pipe.current_detection
    assert initial_detection is not None
    assert initial_detection.success is True
    assert initial_detection.touches_boundary is True
    assert initial_detection.is_clipped is True
    assert initial_detection.needs_manual_review is True
    assert initial_detection.selected_candidate is not None
    assert initial_detection.selected_candidate.is_clipped is True
    assert set(initial_detection.selected_candidate.touching_edges) == expected_edges
    assert any(c.is_clipped and c.touches_boundary for c in initial_detection.candidates)
    assert any("confirmed clipping" in reason.lower() for reason in initial_detection.reasons)
    assert any("clipped at frame boundaries" in w.value for w in at.warning)
    assert any("Detection needs manual review" in w.value for w in at.warning)

    # Stage B: Manual corner recovery -> exact output dimensions -> PNG export -> retained snapshot check
    at = _switch_to(at, "manual_adjustment")
    assert len(at.exception) == 0, at.exception
    assert at.selectbox(key="corner_editor_orientation_policy").value == "preserve"
    ver = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    for idx, (cx, cy) in enumerate(recovery_quad):
        at = at.number_input(key=f"corner_{idx}_x_v{ver}").set_value(cx).run()
        at = at.number_input(key=f"corner_{idx}_y_v{ver}").set_value(cy).run()

    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert pipe.last_transformation is not None
    assert pipe.last_transformation.orientation_policy == "preserve"
    assert pipe.last_scan_result is not None and pipe.last_scan_result.warped_image is not None
    assert pipe.last_scan_result.output_size == expected_output_size

    at, _ = _verify_png_export_matches_bgr(
        at,
        expected_bgr=pipe.last_scan_result.final_image,
        expected_size=expected_output_size,
    )

    assert get_pipeline(at.session_state).frame.full_res_bgr.tobytes() == source_snapshot
    assert initial_detection.success is True
    assert initial_detection.touches_boundary is True
    assert initial_detection.is_clipped is True
    assert initial_detection.needs_manual_review is True


@pytest.mark.integration
@pytest.mark.parametrize(
    ("zone", "doc_rect"),
    [
        ("left", (18, 235, 158, 405)),
        ("right", (362, 235, 502, 405)),
        ("top", (190, 18, 330, 188)),
        ("bottom", (190, 452, 330, 622)),
        ("top_left", (18, 18, 158, 188)),
        ("top_right", (362, 18, 502, 188)),
        ("bottom_left", (18, 452, 158, 622)),
        ("bottom_right", (362, 452, 502, 622)),
    ],
)
def test_off_centre_eight_zones_detection_and_scan_e2e(
    zone: str,
    doc_rect: tuple[int, int, int, int],
):
    """Verify off-centre 140x170 documents across eight interior zones detect, scan, and export cleanly."""
    x0, y0, x1, y1 = doc_rect
    poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    planted = np.asarray(poly, dtype=np.float64)
    png_bytes = _make_polygon_doc_png(poly)

    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    at, source_snapshot = _upload_and_detect(at, filename=f"off_centre_{zone}.png", png_bytes=png_bytes)
    det = get_pipeline(at.session_state).current_detection
    assert det is not None and det.success is True, f"[{zone}] detection failed"
    assert det.touches_boundary is False
    assert det.is_clipped is False
    assert det.fallback_used is False
    assert det.corners_full_res is not None
    corner_err = float(np.max(np.linalg.norm(det.corners_full_res - planted, axis=1)))
    assert corner_err <= 4.0, f"[{zone}] corner localization error={corner_err:.3f} > 4.0 px"

    at = _switch_to(at, "scan")
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    scan_res = pipe.last_scan_result
    assert scan_res is not None and scan_res.warped_image is not None and scan_res.final_image is not None
    w_out, h_out = scan_res.output_size
    assert w_out < h_out and abs(w_out - 140) <= 6 and abs(h_out - 170) <= 6

    at, _ = _verify_png_export_matches_bgr(
        at,
        expected_bgr=scan_res.final_image,
        expected_size=scan_res.output_size,
    )
    assert get_pipeline(at.session_state).frame.full_res_bgr.tobytes() == source_snapshot


@pytest.mark.integration
@pytest.mark.parametrize("angle_deg", [18.0, -28.0])
def test_rotated_documents_detection_corner_order_and_scan_e2e(angle_deg: float):
    """Verify canonical TL/TR/BR/BL detection, preserve orientation policy, TL red marker, and PNG parity."""
    png_bytes, planted_corners = _make_rotated_marker_doc_png(angle_deg=angle_deg)
    at = AppTest.from_string(_APP_ROUTER_SCRIPT).run()
    assert len(at.exception) == 0, at.exception

    at, source_snapshot = _upload_and_detect(at, filename=f"rotated_{angle_deg}.png", png_bytes=png_bytes)
    det = get_pipeline(at.session_state).current_detection
    assert det is not None and det.success is True
    assert det.touches_boundary is False
    assert det.is_clipped is False
    assert det.needs_manual_review is False
    assert det.corners_full_res is not None
    corner_err = float(np.max(np.linalg.norm(det.corners_full_res - planted_corners, axis=1)))
    assert corner_err <= 4.0, f"[angle={angle_deg}] canonical TL/TR/BR/BL error={corner_err:.3f} > 4.0 px"

    # Route through Manual Adjustment under 'preserve' so Scan executes preserve orientation policy
    at = _switch_to(at, "manual_adjustment")
    assert len(at.exception) == 0, at.exception
    assert at.selectbox(key="corner_editor_orientation_policy").value == "preserve"
    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    at = _switch_to(at, "scan")
    assert len(at.exception) == 0, at.exception
    assert at.selectbox(key="scan_widget_orientation_policy_disabled").value == "preserve"
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    # Switch enhancement to 'original' so PNG export preserves full-colour pixels for exact BGR->RGB parity
    at = _switch_to(at, "enhancement")
    at = at.selectbox(key="enh_widget_mode").select("original").run()
    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    scan_res = pipe.last_scan_result
    assert scan_res is not None and scan_res.warped_image is not None
    assert pipe.last_transformation is not None
    assert pipe.last_transformation.orientation_policy == "preserve"
    assert pipe.last_transformation.output_orientation == "portrait"
    w_out, h_out = scan_res.output_size
    assert w_out < h_out and abs(w_out - 220) <= 6 and abs(h_out - 320) <= 6

    # OpenCV BGR array: channel 0 = Blue, channel 1 = Green, channel 2 = Red
    warped_bgr = scan_res.warped_image
    tl_bgr = warped_bgr[20:50, 20:50]
    assert float(np.mean(tl_bgr[:, :, 2])) - float(np.mean(tl_bgr[:, :, 1])) > 60.0
    assert float(np.mean(tl_bgr[:, :, 2])) - float(np.mean(tl_bgr[:, :, 0])) > 60.0

    for corner_name, roi in (
        ("TR", warped_bgr[20:50, w_out - 50 : w_out - 20]),
        ("BR", warped_bgr[h_out - 50 : h_out - 20, w_out - 50 : w_out - 20]),
        ("BL", warped_bgr[h_out - 50 : h_out - 20, 20:50]),
    ):
        ch0_mean = float(np.mean(roi[:, :, 0]))
        ch1_mean = float(np.mean(roi[:, :, 1]))
        ch2_mean = float(np.mean(roi[:, :, 2]))
        assert min(ch0_mean, ch1_mean, ch2_mean) > 180.0, f"{corner_name} not bright neutral paper"
        assert max(abs(ch0_mean - ch1_mean), abs(ch1_mean - ch2_mean), abs(ch0_mean - ch2_mean)) < 30.0

    # Pillow RGB array: channel 0 = Red, channel 1 = Green, channel 2 = Blue
    at, png_rgb = _verify_png_export_matches_bgr(
        at,
        expected_bgr=warped_bgr,
        expected_size=scan_res.output_size,
    )
    tl_rgb = png_rgb[20:50, 20:50]
    assert float(np.mean(tl_rgb[:, :, 0])) - float(np.mean(tl_rgb[:, :, 1])) > 60.0
    assert float(np.mean(tl_rgb[:, :, 0])) - float(np.mean(tl_rgb[:, :, 2])) > 60.0

    assert get_pipeline(at.session_state).frame.full_res_bgr.tobytes() == source_snapshot
