"""End-to-end multi-section Streamlit integration tests for Phase 9."""

from __future__ import annotations

import io

import numpy as np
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
