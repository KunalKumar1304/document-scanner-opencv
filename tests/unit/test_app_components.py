"""Unit and headless AppTest component tests for Phase 9, Step 2."""

from __future__ import annotations

import ast
import io
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest
from streamlit.testing.v1 import AppTest

import app.components as components_pkg
from app.components import (
    SOURCE_POINT_LABELS,
    CornerEditorState,
    build_candidate_table_rows,
    build_corner_table_rows,
    build_multipage_pdf_payload,
    build_single_export_payload,
    ensure_draft_corners,
    get_allowed_upload_extensions,
    nudge_working_corner,
    resolve_registered_page,
    to_display_image,
)
from app.state import (
    SessionKeys,
    ensure_session_state,
    get_export_manager,
    get_pipeline,
    try_prepare_upload_atomically,
)
from src.export import DocumentExportManager
from src.scanner import DocumentScannerPipeline, validate_manual_corners
from src.utils.config import load_config
from src.utils.exceptions import ExportError, GeometryError
from src.utils.types import DetectionResult, PipelineArtifacts, QuadCandidate


class _FakeUpload(io.BytesIO):
    """Minimal UploadedFile-like stream carrying filename and independent cursor."""

    def __init__(self, data: bytes, *, name: str) -> None:
        super().__init__(data)
        self.name = name


def _make_synthetic_doc_png(width: int = 420, height: int = 540) -> bytes:
    """Create a bright rectangular synthetic document PNG on a dark background."""
    img = Image.new("RGB", (width, height), color=(20, 20, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 70, width - 60, height - 70], fill=(242, 242, 242))
    for y in range(110, height - 100, 34):
        draw.line([(90, y), (width - 90, y)], fill=(25, 25, 25), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_prepared_state() -> tuple[dict, DocumentScannerPipeline]:
    """Return initialized state dict with a valid prepared synthetic document."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)
    upload = _FakeUpload(_make_synthetic_doc_png(), name="sample.png")
    res = try_prepare_upload_atomically(upload, state=state)
    assert res.prepared is True
    return state, get_pipeline(state)


@pytest.mark.unit
def test_component_imports_and_no_cv2_or_runtime_side_effects():
    """Verify components import cleanly without cv2 or unintended Streamlit runtime calls."""
    assert hasattr(components_pkg, "render_document_uploader")
    assert hasattr(components_pkg, "render_corner_editor")
    assert hasattr(components_pkg, "render_stage_gallery")
    assert hasattr(components_pkg, "render_single_export_controls")

    project_root = Path(__file__).resolve().parents[2]
    comp_dir = project_root / "app" / "components"
    for py_file in comp_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(
                    alias.name != "cv2" and not alias.name.startswith("cv2.")
                    for alias in node.names
                ), f"Forbidden cv2 import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert (
                    node.module != "cv2" and not node.module.startswith("cv2.")
                ), f"Forbidden cv2 import in {py_file}"

    # Verify importing app.components in an isolated subprocess triggers no Streamlit runtime
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import streamlit as st; import app.components; assert not st.runtime.exists()",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr or probe.stdout


@pytest.mark.unit
def test_uploader_extension_normalization_and_atomic_duplicate_behavior():
    """Verify extension stripping, valid/duplicate upload handling, and failure preservation."""
    exts = get_allowed_upload_extensions(
        {"application": {"allowed_extensions": [".JPG", "jpeg", ".png", ".JPG", "  "]}}
    )
    assert exts == ["jpg", "jpeg", "png"]

    state, first_pipe = _make_prepared_state()
    assert first_pipe.frame is not None

    # Duplicate upload skips re-preparation and preserves pipeline identity
    dup = _FakeUpload(_make_synthetic_doc_png(), name="sample.png")
    dup_res = try_prepare_upload_atomically(dup, state=state)
    assert dup_res.skipped_duplicate is True
    assert dup_res.prepared is False
    assert get_pipeline(state) is first_pipe
    assert dup.tell() == 0

    # Failed upload preserves prior active pipeline
    bad = _FakeUpload(b"invalid-image-bytes", name="bad.png")
    bad_res = try_prepare_upload_atomically(bad, state=state)
    assert bad_res.prepared is False
    assert bad_res.error_message is not None
    assert get_pipeline(state) is first_pipe
    assert bad.tell() == 0


@pytest.mark.unit
def test_visualizers_display_conversion_immutability_and_candidates():
    """Verify BGR/gray PIL conversion without mutation and candidate table formatting."""
    bgr = np.zeros((20, 30, 3), dtype=np.uint8)
    bgr[:, :, 0] = 250  # Blue channel in BGR
    bgr_snap = bgr.copy()

    pil_rgb = to_display_image(bgr)
    assert pil_rgb.mode == "RGB"
    assert pil_rgb.size == (30, 20)
    assert pil_rgb.getpixel((0, 0)) == (0, 0, 250)
    assert np.array_equal(bgr, bgr_snap)

    gray = np.full((16, 24), 140, dtype=np.uint8)
    gray_snap = gray.copy()
    pil_l = to_display_image(gray)
    assert pil_l.mode == "L"
    assert pil_l.size == (24, 16)
    assert np.array_equal(gray, gray_snap)

    cand1 = QuadCandidate(
        corners=np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float64),
        source="contour_raw",
        total_score=0.88,
        edge_support=0.9,
        rectangularity=0.95,
        contrast_score=0.8,
        angle_score=0.99,
        area_prior_score=0.75,
        area_ratio=0.45,
        touches_boundary=True,
        touching_edges=("top",),
    )
    det = DetectionResult(
        success=True,
        candidates=[cand1],
        selected_candidate=cand1,
        confidence=0.88,
        is_confident=True,
        needs_manual_review=False,
    )
    rows = build_candidate_table_rows(det)
    assert len(rows) == 1
    assert rows[0]["Selected"] == "Yes"
    assert rows[0]["Total Score"] == 0.88
    assert rows[0]["Boundary"] == "Touches (top)"
    assert build_candidate_table_rows(None) == []


@pytest.mark.unit
def test_corner_editor_initialization_nudge_and_phase8_identity_contract():
    """Verify detection/inset init, clamping, P0 preserve (CW & CCW), and auto reorder."""
    state, pipe = _make_prepared_state()
    frame = pipe.frame
    assert frame is not None

    # 1) Inset fallback initialization before detection
    inset = ensure_draft_corners(frame, pipe, state=state)
    assert inset.shape == (4, 2)
    h_work, w_work = frame.working_shape

    # 2) Nudge clamping and input immutability
    inset_snap = inset.copy()
    nudged = nudge_working_corner(
        inset, corner_index=0, dx=-5000.0, dy=5000.0, working_shape=frame.working_shape
    )
    assert np.array_equal(inset, inset_snap)
    assert nudged[0, 0] == 0.0
    assert nudged[0, 1] == float(h_work - 1)
    with pytest.raises(GeometryError):
        nudge_working_corner(inset, corner_index=4, dx=1.0, dy=1.0, working_shape=frame.working_shape)

    # 3) Detection-based initialization
    state[SessionKeys.DRAFT_CORNERS_WORKING] = None
    det = pipe.detect_document()
    assert det.success is True and det.corners_working is not None
    seeded = ensure_draft_corners(frame, pipe, state=state)
    assert np.allclose(seeded, det.corners_working)

    # 4) Non-TL P0 under preserve: P0 at bottom-right stays Output TL (clockwise BR->BL->TL->TR)
    non_tl_cw = np.array(
        [[340.0, 440.0], [80.0, 440.0], [80.0, 90.0], [340.0, 90.0]],
        dtype=np.float64,
    )
    val_preserve = validate_manual_corners(
        non_tl_cw,
        frame=frame,
        coordinate_space="working",
        auto_reorder=False,
        orientation_policy="preserve",
        raise_on_invalid=False,
    )
    assert val_preserve.is_valid is True
    assert val_preserve.was_reordered is False
    rows_preserve = build_corner_table_rows(non_tl_cw, val_preserve)
    assert [(r["Source Point"], r["Output Slot"]) for r in rows_preserve] == [
        ("P0", "Output TL"),
        ("P1", "Output TR"),
        ("P2", "Output BR"),
        ("P3", "Output BL"),
    ]
    assert rows_preserve[0]["Full-Res X (read-only)"] == pytest.approx(
        val_preserve.ordered_corners_full_res[0, 0], abs=0.1
    )

    # 5) Counterclockwise sequence under preserve keeps P0 as Output TL via [0, 3, 2, 1]
    ccw_p0_br = np.array(
        [[340.0, 440.0], [340.0, 90.0], [80.0, 90.0], [80.0, 440.0]],
        dtype=np.float64,
    )
    val_ccw = validate_manual_corners(
        ccw_p0_br,
        frame=frame,
        coordinate_space="working",
        auto_reorder=False,
        orientation_policy="preserve",
        raise_on_invalid=False,
    )
    assert val_ccw.is_valid is True
    assert val_ccw.was_reordered is True
    rows_ccw = build_corner_table_rows(ccw_p0_br, val_ccw)
    assert [(r["Source Point"], r["Output Slot"]) for r in rows_ccw] == [
        ("P0", "Output TL"),
        ("P3", "Output TR"),
        ("P2", "Output BR"),
        ("P1", "Output BL"),
    ]

    # 6) Automatic ordering (auto_reorder=True) assigns backend canonical TL..BL
    val_auto = validate_manual_corners(
        non_tl_cw,
        frame=frame,
        coordinate_space="working",
        auto_reorder=True,
        orientation_policy="auto",
        raise_on_invalid=False,
    )
    assert val_auto.is_valid is True
    rows_auto = build_corner_table_rows(non_tl_cw, val_auto)
    assert [(r["Source Point"], r["Output Slot"]) for r in rows_auto] == [
        ("P2", "Output TL"),
        ("P3", "Output TR"),
        ("P0", "Output BR"),
        ("P1", "Output BL"),
    ]

    # 7) Invalid crossed corners show unassigned slots and read-only placeholders
    crossed = np.array(
        [[80.0, 90.0], [340.0, 440.0], [340.0, 90.0], [80.0, 440.0]],
        dtype=np.float64,
    )
    val_bad = validate_manual_corners(
        crossed,
        frame=frame,
        coordinate_space="working",
        auto_reorder=False,
        orientation_policy="preserve",
        raise_on_invalid=False,
    )
    assert val_bad.is_valid is False
    rows_bad = build_corner_table_rows(crossed, val_bad)
    assert all(r["Output Slot"] == "Unassigned (invalid geometry)" for r in rows_bad)
    assert all(r["Full-Res X (read-only)"] == "—" for r in rows_bad)
    assert [r["Source Point"] for r in rows_bad] == list(SOURCE_POINT_LABELS)


@pytest.mark.unit
def test_navigation_resolution_and_guard_safety():
    """Verify resolve_registered_page rejects missing, invalid, or non-Page targets safely."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)

    # Empty PAGE_OBJECTS
    assert resolve_registered_page("upload", state=state) is None

    # Non-Page entry & invalid key
    state[SessionKeys.PAGE_OBJECTS] = {"upload": "app/pages/upload.py"}
    assert resolve_registered_page("upload", state=state) is None
    assert resolve_registered_page("missing_page", state=state) is None

    # Valid registered Page switches cleanly inside AppTest
    script = """
import streamlit as st
from app.components.visualizers import render_missing_prerequisite_guard, resolve_registered_page
from app.state import SessionKeys, ensure_session_state

ensure_session_state()

def page_a():
    st.write("AT_PAGE_A")
    render_missing_prerequisite_guard(
        message="Upload required",
        target_page_key="page_b",
        button_label="Go B",
    )
    render_missing_prerequisite_guard(
        message="Invalid target test",
        target_page_key="nonexistent",
        button_label="Bad",
        button_key="bad_guard",
    )

def page_b():
    st.write("AT_PAGE_B")

pa = st.Page(page_a, title="Page A", default=True)
pb = st.Page(page_b, title="Page B")
st.session_state[SessionKeys.PAGE_OBJECTS] = {"page_a": pa, "page_b": pb, "broken": "not_a_page"}
assert resolve_registered_page("broken") is None
assert resolve_registered_page("page_b") is pb
pg = st.navigation([pa, pb])
pg.run()
"""
    at = AppTest.from_string(script).run()
    assert len(at.exception) == 0, at.exception
    # Only the valid target button should exist (the invalid target button is omitted safely)
    assert [b.label for b in at.button] == ["Go B"]
    at.button[0].click().run()
    assert len(at.exception) == 0, at.exception
    assert any("AT_PAGE_B" in m.value for m in at.markdown)


@pytest.mark.unit
def test_export_payload_builders_and_queue_operations():
    """Verify PNG/JPEG/PDF/multipage PDF builders and empty-queue error handling."""
    cfg = load_config(validate=True)
    img_bgr = np.full((120, 180, 3), 235, dtype=np.uint8)

    png_bytes, png_name, png_mime, png_stats = build_single_export_payload(
        img_bgr, fmt="png", config=cfg, filename_stem="page/1"
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_name == "page_1.png"
    assert png_mime == "image/png"
    assert png_stats["dimensions"] == (180, 120)

    jpg_bytes, jpg_name, jpg_mime, _ = build_single_export_payload(
        img_bgr, fmt="jpg", config=cfg, filename_stem="doc"
    )
    assert jpg_bytes.startswith(b"\xff\xd8")
    assert jpg_name == "doc.jpg"
    assert jpg_mime == "image/jpeg"

    pdf_bytes, pdf_name, pdf_mime, pdf_stats = build_single_export_payload(
        img_bgr, fmt="pdf", config=cfg, filename_stem="single"
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_name == "single.pdf"
    assert pdf_mime == "application/pdf"
    assert pdf_stats["page_count"] == 1

    mgr = DocumentExportManager(config=cfg)
    with pytest.raises(ExportError, match="empty"):
        build_multipage_pdf_payload(mgr)

    p1 = mgr.add_page(img_bgr, title="First")
    p2 = mgr.add_page(np.full((160, 100, 3), 220, dtype=np.uint8), title="Second")
    mgr.rotate_page(p1.page_id, 90)
    mgr.move_page(p2.page_id, 0)
    assert [p.title for p in mgr.list_pages()] == ["Second", "First"]

    batch_bytes, batch_name, batch_stats = build_multipage_pdf_payload(
        mgr, filename_stem="bundle"
    )
    assert batch_bytes.startswith(b"%PDF-")
    assert batch_name == "bundle.pdf"
    assert batch_stats["page_count"] == 2

    mgr.remove_page(p2.page_id)
    assert mgr.page_count == 1
    mgr.clear()
    assert mgr.is_empty is True


@pytest.mark.unit
def test_components_render_in_apptest_with_empty_and_populated_state():
    """Verify components render without exceptions in AppTest under empty and active state."""
    empty_script = """
import streamlit as st
from app.components import (
    render_detection_diagnostics,
    render_document_uploader,
    render_image_comparison,
    render_missing_prerequisite_guard,
    render_multipage_queue_controls,
    render_single_export_controls,
    render_stage_gallery,
)
from app.state import ensure_session_state

ensure_session_state()
render_document_uploader()
render_stage_gallery(None)
render_detection_diagnostics(None)
render_image_comparison(None, None)
render_single_export_controls(None)
render_multipage_queue_controls()
render_missing_prerequisite_guard(
    message="No doc",
    target_page_key="upload",
    button_label="Go Upload",
)
"""
    at_empty = AppTest.from_string(empty_script).run()
    assert len(at_empty.exception) == 0, at_empty.exception

    populated_script = """
import io
from PIL import Image, ImageDraw
import streamlit as st
from app.components import (
    render_add_to_queue_button,
    render_corner_editor,
    render_detection_diagnostics,
    render_image_comparison,
    render_multipage_queue_controls,
    render_single_export_controls,
    render_stage_gallery,
)
from app.state import ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    img = Image.new("RGB", (400, 500), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 70, 340, 430], fill=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    try_prepare_upload_atomically(_Upload(buf.getvalue(), "doc.png"))
    pipe = get_pipeline()
    pipe.detect_document()
    pipe.scan(enhancement_mode="otsu")

scan_res = pipe.last_scan_result
render_stage_gallery(pipe.last_artifacts)
render_detection_diagnostics(pipe.current_detection, working_bgr=pipe.frame.working_bgr)
render_image_comparison(scan_res.warped_image, scan_res.final_image)
ed_state = render_corner_editor(pipe.frame, pipe)
assert ed_state.validation.is_valid is True
render_add_to_queue_button(scan_res, default_title="Page 1")
render_single_export_controls(scan_res)
render_multipage_queue_controls()
"""
    at_pop = AppTest.from_string(populated_script).run()
    assert len(at_pop.exception) == 0, at_pop.exception

    # Click nudge, Add to Export Queue, and Prepare PNG Download inside AppTest
    nudge_btn = next(b for b in at_pop.button if b.label == "►")
    at_pop = nudge_btn.click().run()
    assert len(at_pop.exception) == 0, at_pop.exception

    add_btn = next(b for b in at_pop.button if b.label == "Add to Export Queue")
    at_pop = add_btn.click().run()
    assert len(at_pop.exception) == 0, at_pop.exception
    assert get_export_manager(at_pop.session_state).page_count == 1

    prep_single = next(b for b in at_pop.button if b.label == "Prepare PNG Download")
    at_pop = prep_single.click().run()
    assert len(at_pop.exception) == 0, at_pop.exception

    prep_batch = next(b for b in at_pop.button if b.label == "Prepare Multi-Page PDF")
    at_pop = prep_batch.click().run()
    assert len(at_pop.exception) == 0, at_pop.exception
