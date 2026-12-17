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


def test_corner_canvas_commit_validation_clamping_order_and_token_guards() -> None:
    """Verify WP-2 drag-commit validation, clamping, P0-P3 order preservation, and stale/duplicate rejection."""
    import ast
    from pathlib import Path
    import subprocess
    import sys

    from app.components.corner_canvas import (
        _CANVAS_STATE_GEN_KEY,
        apply_canvas_drag_commit,
        sync_canvas_state_token,
    )
    from app.state import SessionKeys, ensure_session_state, set_draft_corners
    from src.scanner.pipeline import DocumentScannerPipeline

    canvas_path = Path("app/components/corner_canvas.py")
    tree = ast.parse(canvas_path.read_text(encoding="utf-8"), filename=str(canvas_path))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "cv2" not in imported

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import streamlit as st, app.components.corner_canvas as cc; "
                "assert not st.runtime.exists(); "
                "assert hasattr(cc, 'render_draggable_corner_canvas')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Prepare a real pipeline frame to verify drag commits do not trigger warp or mutate source buffer
    img_bgr = np.full((640, 520, 3), 24, dtype=np.uint8)
    img_bgr[90:550, 70:450] = 240
    pipe = DocumentScannerPipeline()
    frame = pipe.prepare(img_bgr)
    raw_snapshot = frame.full_res_bgr.copy()

    state: dict[str, object] = {}
    ensure_session_state(state=state)
    initial = np.array(
        [[70.0, 90.0], [450.0, 90.0], [450.0, 550.0], [70.0, 550.0]],
        dtype=np.float64,
    )
    set_draft_corners(initial, state=state, bump_version=False)
    token_0 = sync_canvas_state_token(initial, state=state)
    assert token_0 == "0:1"
    assert state[SessionKeys.DRAFT_CORNERS_VERSION] == 0

    working_shape = (int(frame.working_shape[0]), int(frame.working_shape[1]))
    h_max = float(working_shape[0] - 1)
    w_max = float(working_shape[1] - 1)

    # Malformed payloads, stale tokens, bad mount/seq, wrong shapes, non-finite values -> rejected
    invalid_payloads: list[object] = [
        None,
        [],
        {"corners": initial.tolist(), "stateToken": "0:0", "mountId": "m1", "commitSeq": 1},
        {"corners": initial.tolist(), "stateToken": token_0, "mountId": "", "commitSeq": 1},
        {"corners": initial.tolist(), "stateToken": token_0, "mountId": "m1", "commitSeq": 0},
        {"corners": initial.tolist(), "stateToken": token_0, "mountId": "m1", "commitSeq": True},
        {"corners": "bad", "stateToken": token_0, "mountId": "m1", "commitSeq": 1},
        {"corners": [[10.0, 20.0], [30.0, 40.0]], "stateToken": token_0, "mountId": "m1", "commitSeq": 1},
        {
            "corners": [[10.0, 20.0], [float("nan"), 20.0], [30.0, 40.0], [10.0, 40.0]],
            "stateToken": token_0,
            "mountId": "m1",
            "commitSeq": 1,
        },
        {
            "corners": [[10.0, 20.0], [float("inf"), 20.0], [30.0, 40.0], [10.0, 40.0]],
            "stateToken": token_0,
            "mountId": "m1",
            "commitSeq": 1,
        },
    ]
    for bad_payload in invalid_payloads:
        ok, committed = apply_canvas_drag_commit(
            bad_payload,
            expected_token=token_0,
            working_shape=working_shape,
            state=state,
        )
        assert ok is False
        assert committed is None
        assert state[SessionKeys.DRAFT_CORNERS_VERSION] == 0
        np.testing.assert_allclose(state[SessionKeys.DRAFT_CORNERS_WORKING], initial)

    # Valid commit with deliberate non-canonical P0-P3 order and out-of-bounds floats:
    # must preserve exact P0-P3 order, clamp to [0, w-1] x [0, h-1], round to 0.1, bump version & gen
    dragged_raw = [
        [w_max - 4.14, h_max - 20.26],  # P0 placed near bottom-right
        [60.04, h_max - 15.0],          # P1 near bottom-left
        [-12.0, h_max + 45.0],          # P2 clamped to (0.0, h_max)
        [w_max + 80.0, -5.0],           # P3 clamped to (w_max, 0.0)
    ]
    ok, committed = apply_canvas_drag_commit(
        {"corners": dragged_raw, "stateToken": token_0, "mountId": "m1", "commitSeq": 1},
        expected_token=token_0,
        working_shape=working_shape,
        state=state,
    )
    assert ok is True
    assert committed is not None
    expected_committed = np.array(
        [
            [round(w_max - 4.14, 1), round(h_max - 20.26, 1)],
            [60.0, round(h_max - 15.0, 1)],
            [0.0, h_max],
            [w_max, 0.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(committed, expected_committed)
    np.testing.assert_allclose(state[SessionKeys.DRAFT_CORNERS_WORKING], expected_committed)
    assert state[SessionKeys.DRAFT_CORNERS_VERSION] == 1
    assert state[_CANVAS_STATE_GEN_KEY] == 2
    assert pipe.last_transformation is None
    assert pipe.manual_override is False
    assert np.array_equal(frame.full_res_bgr, raw_snapshot)

    # Same token (now stale) and duplicate (mountId, commitSeq) must both be rejected
    token_1 = sync_canvas_state_token(committed, state=state)
    assert token_1 == "1:2"
    ok_stale, _ = apply_canvas_drag_commit(
        {"corners": initial.tolist(), "stateToken": token_0, "mountId": "m1", "commitSeq": 2},
        expected_token=token_1,
        working_shape=working_shape,
        state=state,
    )
    assert ok_stale is False

    ok_dup, _ = apply_canvas_drag_commit(
        {"corners": initial.tolist(), "stateToken": token_1, "mountId": "m1", "commitSeq": 1},
        expected_token=token_1,
        working_shape=working_shape,
        state=state,
    )
    assert ok_dup is False

    # External numerical edit (same version, altered coords) advances state_gen and invalidates token_1
    edited = committed.copy()
    edited[0, 0] -= 10.0
    token_after_num = sync_canvas_state_token(edited, state=state)
    assert token_after_num == "1:3"
    ok_post_num, _ = apply_canvas_drag_commit(
        {"corners": initial.tolist(), "stateToken": token_1, "mountId": "m1", "commitSeq": 2},
        expected_token=token_after_num,
        working_shape=working_shape,
        state=state,
    )
    assert ok_post_num is False


@pytest.mark.unit
def test_corner_canvas_viewport_geometry_zoom_limits_and_pan_bounds() -> None:
    """Verify fitted preview geometry (including 240px floor), zoom limits, and pan clamping."""
    from app.components.corner_canvas import (
        VIEWPORT_MIN_HEIGHT_PX,
        ZOOM_DEFAULT,
        ZOOM_MAX,
        ZOOM_MIN,
        ZOOM_STEP,
        clamp_pan_offset,
        clamp_zoom,
        compute_fitted_preview_size,
        step_zoom,
    )

    # Zoom bounds and step increments
    assert clamp_zoom(0.1) == ZOOM_MIN == 0.5
    assert clamp_zoom(10.0) == ZOOM_MAX == 4.0
    assert clamp_zoom(2.35) == pytest.approx(2.35, abs=1e-9)
    assert clamp_zoom(float("nan")) == ZOOM_DEFAULT
    assert clamp_zoom(float("inf")) == ZOOM_DEFAULT
    assert clamp_zoom(True) == ZOOM_DEFAULT
    assert clamp_zoom("bad") == ZOOM_DEFAULT

    assert step_zoom(1.0, ZOOM_STEP) == pytest.approx(1.25, abs=1e-9)
    assert step_zoom(1.0, -ZOOM_STEP) == pytest.approx(0.75, abs=1e-9)
    assert step_zoom(ZOOM_MIN, -ZOOM_STEP) == ZOOM_MIN
    assert step_zoom(ZOOM_MAX, ZOOM_STEP) == ZOOM_MAX
    assert step_zoom(1.37, ZOOM_STEP) == pytest.approx(1.62, abs=1e-9)

    # 1) Width-limited landscape
    fw, fh, vw, vh = compute_fitted_preview_size(800, 600, 600.0, 1000.0)
    assert (fw, fh, vw, vh) == pytest.approx((600.0, 450.0, 600.0, 450.0), abs=1e-9)
    assert clamp_pan_offset(40.0, -30.0, vw, vh, fw, fh) == pytest.approx((0.0, 0.0), abs=1e-9)

    # 2) Height-limited landscape: fitted width < viewport width -> centered horizontally
    fw, fh, vw, vh = compute_fitted_preview_size(800, 600, 1200.0, 700.0)
    assert vw == pytest.approx(1200.0, abs=1e-9)
    assert vh == pytest.approx(476.0, abs=1e-9)
    assert fh == pytest.approx(476.0, abs=1e-9)
    assert fw == pytest.approx(800.0 * (476.0 / 600.0), abs=1e-9)
    assert fw < vw
    px, py = clamp_pan_offset(0.0, 0.0, vw, vh, fw, fh)
    assert px == pytest.approx((1200.0 - fw) * 0.5, abs=1e-9)
    assert py == pytest.approx(0.0, abs=1e-9)

    # 3) Portrait image
    fw, fh, vw, vh = compute_fitted_preview_size(720, 1080, 600.0, 800.0)
    assert vw == pytest.approx(600.0, abs=1e-9)
    assert vh == pytest.approx(544.0, abs=1e-9)
    assert fw == pytest.approx(720.0 * (544.0 / 1080.0), abs=1e-9)
    px, py = clamp_pan_offset(-100.0, 50.0, vw, vh, fw, fh)
    assert px == pytest.approx((600.0 - fw) * 0.5, abs=1e-9)
    assert py == pytest.approx(0.0, abs=1e-9)

    # 4) Extremely wide image hits 240px minimum viewport height floor and centers vertically
    fw, fh, vw, vh = compute_fitted_preview_size(1000, 120, 500.0, 800.0)
    assert vw == pytest.approx(500.0, abs=1e-9)
    assert vh == pytest.approx(VIEWPORT_MIN_HEIGHT_PX, abs=1e-9)
    assert (fw, fh) == pytest.approx((500.0, 60.0), abs=1e-9)
    assert clamp_pan_offset(0.0, 0.0, vw, vh, fw, fh) == pytest.approx((0.0, 90.0), abs=1e-9)
    # Zoomed out to 0.5x centers along both axes
    assert clamp_pan_offset(-999.0, 999.0, vw, vh, fw * 0.5, fh * 0.5) == pytest.approx(
        (125.0, 105.0), abs=1e-9
    )

    # 5) Zoomed-in pan clamping keeps >= 85% viewport occupied (<= 28px edge margin)
    px_hi, py_hi = clamp_pan_offset(500.0, 500.0, 800.0, 600.0, 1600.0, 1200.0)
    px_lo, py_lo = clamp_pan_offset(-5000.0, -5000.0, 800.0, 600.0, 1600.0, 1200.0)
    assert (px_hi, py_hi) == pytest.approx((28.0, 28.0), abs=1e-9)
    assert (px_lo, py_lo) == pytest.approx((800.0 - 1600.0 - 28.0, 600.0 - 1200.0 - 28.0), abs=1e-9)


@pytest.mark.unit
def test_corner_canvas_cursor_zoom_resize_svg_projection_and_roundtrips() -> None:
    """Verify cursor-centered zoom, resize center invariance, independent X/Y SVG projection, and bounded round trips."""
    from app.components.corner_canvas import (
        apply_canvas_drag_commit,
        compute_cursor_centered_zoom,
        compute_fitted_preview_size,
        compute_resize_pan,
        sync_canvas_state_token,
        viewport_to_working_coords,
        working_to_svg_pixel_coords,
        working_to_viewport_coords,
    )
    from app.state import ensure_session_state, set_draft_corners

    w_work, h_work = 800, 600
    fw, fh, vw, vh = compute_fitted_preview_size(w_work, h_work, 800.0, 1000.0)
    assert (fw, fh, vw, vh) == pytest.approx((800.0, 600.0, 800.0, 600.0), abs=1e-9)

    # Cursor-centered zoom: 1.0x -> 2.0x around cursor (600, 150) keeps underlying working point stationary
    cursor_x, cursor_y = 600.0, 150.0
    wx_before, wy_before = viewport_to_working_coords(
        cursor_x, cursor_y, w_work, h_work, fw, fh, 1.0, 0.0, 0.0
    )
    z_new, px_new, py_new = compute_cursor_centered_zoom(
        1.0, 2.0, 0.0, 0.0, cursor_x, cursor_y, vw, vh, fw, fh
    )
    assert (z_new, px_new, py_new) == pytest.approx((2.0, -600.0, -150.0), abs=1e-9)
    vp_x_after, vp_y_after = working_to_viewport_coords(
        wx_before, wy_before, w_work, h_work, fw, fh, z_new, px_new, py_new
    )
    assert (vp_x_after, vp_y_after) == pytest.approx((cursor_x, cursor_y), abs=1e-9)

    # Zooming out near edge respects pan boundary clamping without losing image accessibility
    z_out, px_out, py_out = compute_cursor_centered_zoom(
        3.0, 1.5, -1628.0, -1228.0, 50.0, 50.0, vw, vh, fw, fh
    )
    assert z_out == pytest.approx(1.5, abs=1e-9)
    assert px_out >= vw - fw * z_out - 28.0 - 1e-9
    assert py_out >= vh - fh * z_out - 28.0 - 1e-9
    assert px_out <= 28.0 + 1e-9
    assert py_out <= 28.0 + 1e-9

    # Resize recalculation keeps the working point at the viewport center anchored when unclamped
    center_wx, center_wy = viewport_to_working_coords(
        0.5 * vw, 0.5 * vh, w_work, h_work, fw, fh, 2.0, -600.0, -150.0
    )
    fw_narrow, fh_narrow, vw_narrow, vh_narrow = compute_fitted_preview_size(w_work, h_work, 400.0, 800.0)
    rpx_unclamped, rpy_unclamped = compute_resize_pan(
        2.0, -600.0, -150.0, vw, vh, fw, fh, vw_narrow, vh_narrow, fw_narrow, fh_narrow
    )
    rx_center, ry_center = working_to_viewport_coords(
        center_wx, center_wy, w_work, h_work, fw_narrow, fh_narrow, 2.0, rpx_unclamped, rpy_unclamped
    )
    assert (rx_center, ry_center) == pytest.approx((0.5 * vw_narrow, 0.5 * vh_narrow), abs=1e-9)

    # Resize to a wide height-limited viewport clamps pan safely so empty margin never exceeds 28px
    fw2, fh2, vw2, vh2 = compute_fitted_preview_size(w_work, h_work, 1200.0, 700.0)
    rpx_clamped, rpy_clamped = compute_resize_pan(
        2.0, -600.0, -150.0, vw, vh, fw, fh, vw2, vh2, fw2, fh2
    )
    assert rpx_clamped == pytest.approx(vw2 - fw2 * 2.0 - 28.0, abs=1e-9)
    assert rpy_clamped >= vh2 - fh2 * 2.0 - 28.0 - 1e-9

    # Independent X/Y SVG screen-pixel projection across zoom levels (asymmetric aspect)
    aw_asym, ah_asym = 100, 50  # maxX=99, maxY=49 while aspect=2:1
    for z in (0.5, 1.0, 2.0, 4.0):
        cw, ch = 400.0 * z, 200.0 * z
        assert working_to_svg_pixel_coords(99.0, 49.0, aw_asym, ah_asym, cw, ch) == pytest.approx(
            (cw, ch), abs=1e-9
        )
        assert working_to_svg_pixel_coords(49.5, 24.5, aw_asym, ah_asym, cw, ch) == pytest.approx(
            (0.5 * cw, 0.5 * ch), abs=1e-9
        )

    # Bounded float round-trip across zoom levels and non-zero pan
    test_pts = [(0.0, 0.0), (123.45, 234.67), (799.0, 599.0), (412.3, 198.7)]
    for z, pan in ((0.5, (200.0, 150.0)), (1.0, (0.0, 0.0)), (2.0, (-600.0, -150.0)), (4.0, (-1800.0, -1100.0))):
        for wx, wy in test_pts:
            vpx, vpy = working_to_viewport_coords(wx, wy, w_work, h_work, fw, fh, z, pan[0], pan[1])
            wx_rt, wy_rt = viewport_to_working_coords(vpx, vpy, w_work, h_work, fw, fh, z, pan[0], pan[1])
            assert wx_rt == pytest.approx(wx, abs=1e-9)
            assert wy_rt == pytest.approx(wy, abs=1e-9)

    # End-to-end simulated drag round-trip delegates 0.1-px rounding exclusively to apply_canvas_drag_commit
    state: dict[str, object] = {}
    ensure_session_state(state=state)
    base_corners = np.array([[100.0, 100.0], [700.0, 100.0], [700.0, 500.0], [100.0, 500.0]], dtype=np.float64)
    set_draft_corners(base_corners, state=state, bump_version=False)
    token = sync_canvas_state_token(base_corners, state=state)

    target_wx, target_wy = 345.67, 412.34
    vpx, vpy = working_to_viewport_coords(target_wx, target_wy, w_work, h_work, fw, fh, 4.0, -900.0, -700.0)
    unrounded_wx, unrounded_wy = viewport_to_working_coords(
        vpx, vpy, w_work, h_work, fw, fh, 4.0, -900.0, -700.0
    )
    assert unrounded_wx == pytest.approx(target_wx, abs=1e-9)
    assert unrounded_wy == pytest.approx(target_wy, abs=1e-9)

    dragged = base_corners.tolist()
    dragged[2] = [unrounded_wx, unrounded_wy]
    ok, committed = apply_canvas_drag_commit(
        {"corners": dragged, "stateToken": token, "mountId": "m-zoom", "commitSeq": 1},
        expected_token=token,
        working_shape=(h_work, w_work),
        state=state,
    )
    assert ok is True
    assert committed is not None
    assert committed[2, 0] == pytest.approx(target_wx, abs=0.05)
    assert committed[2, 1] == pytest.approx(target_wy, abs=0.05)
    assert committed[2, 0] == pytest.approx(345.7, abs=1e-9)
    assert committed[2, 1] == pytest.approx(412.3, abs=1e-9)


@pytest.mark.unit
def test_corner_canvas_document_key_persistence_and_state_protection() -> None:
    """Verify documentKey stability across reruns/transforms, reset on new upload, and view-only state isolation."""
    from app.components.corner_canvas import (
        _CANVAS_JS,
        _CANVAS_LAST_SNAPSHOT_KEY,
        _CANVAS_SEEN_COMMITS_KEY,
        _CANVAS_STATE_GEN_KEY,
        apply_canvas_drag_commit,
        build_corner_canvas_payload,
        compute_cursor_centered_zoom,
        compute_resize_pan,
        sync_canvas_state_token,
        viewport_to_working_coords,
    )
    from app.state import SessionKeys, set_draft_corners, try_prepare_upload_atomically

    state, pipe = _make_prepared_state()
    frame = pipe.frame
    assert frame is not None
    working_snap = frame.working_bgr.copy()
    full_snap = frame.full_res_bgr.copy()

    h_work, w_work = frame.working_shape
    initial = np.array(
        [[60.0, 70.0], [w_work - 60.0, 70.0], [w_work - 60.0, h_work - 70.0], [60.0, h_work - 70.0]],
        dtype=np.float64,
    )
    set_draft_corners(initial, state=state, bump_version=False)
    token_0 = sync_canvas_state_token(initial, state=state)
    ver_0 = int(state[SessionKeys.DRAFT_CORNERS_VERSION])
    gen_0 = int(state[_CANVAS_STATE_GEN_KEY])
    snap_0 = state[_CANVAS_LAST_SNAPSHOT_KEY]
    seen_0 = list(state.get(_CANVAS_SEEN_COMMITS_KEY, ()))

    payload_0 = build_corner_canvas_payload(frame, initial, is_valid=True, state_token=token_0, state=state)
    doc_key_0 = payload_0["documentKey"]
    assert payload_0["minZoom"] == 0.5
    assert payload_0["defaultZoom"] == 1.0
    assert payload_0["maxZoom"] == 4.0
    assert payload_0["zoomStep"] == 0.25

    # View-only calculations and repeated payload builds must not mutate corners, versions, tokens, or image buffers
    compute_cursor_centered_zoom(1.0, 2.5, 0.0, 0.0, 200.0, 200.0, 600.0, 600.0, 420.0, 540.0)
    compute_resize_pan(2.5, -100.0, -100.0, 600.0, 600.0, 420.0, 540.0, 800.0, 700.0, 544.0, 700.0)
    viewport_to_working_coords(120.0, 140.0, w_work, h_work, 420.0, 540.0, 2.5, -100.0, -100.0)
    payload_repeat = build_corner_canvas_payload(frame, initial, is_valid=True, state_token=token_0, state=state)

    assert payload_repeat["documentKey"] == doc_key_0
    assert int(state[SessionKeys.DRAFT_CORNERS_VERSION]) == ver_0
    assert int(state[_CANVAS_STATE_GEN_KEY]) == gen_0
    assert state[_CANVAS_LAST_SNAPSHOT_KEY] == snap_0
    assert list(state.get(_CANVAS_SEEN_COMMITS_KEY, ())) == seen_0
    np.testing.assert_array_equal(state[SessionKeys.DRAFT_CORNERS_WORKING], initial)
    np.testing.assert_array_equal(frame.working_bgr, working_snap)
    np.testing.assert_array_equal(frame.full_res_bgr, full_snap)
    assert pipe.last_transformation is None

    # Drag commit, detect, recalculate, rotate, and reset keep the SAME documentKey
    edited = initial.copy()
    edited[0, 0] += 5.0
    ok, committed = apply_canvas_drag_commit(
        {"corners": edited.tolist(), "stateToken": token_0, "mountId": "m-doc", "commitSeq": 1},
        expected_token=token_0,
        working_shape=(h_work, w_work),
        state=state,
    )
    assert ok is True and committed is not None
    token_1 = sync_canvas_state_token(committed, state=state)
    assert build_corner_canvas_payload(frame, committed, is_valid=True, state_token=token_1, state=state)["documentKey"] == doc_key_0

    pipe.detect_document()
    pipe.recalculate_from_corners(committed, coordinate_space="working", orientation_policy="preserve")
    pipe.rotate(90, enhance=True)
    pipe.reset_corners(to_inset=True, recalculate=True)
    assert build_corner_canvas_payload(frame, committed, is_valid=True, state_token=token_1, state=state)["documentKey"] == doc_key_0

    # Loading a genuinely new document advances documentKey
    new_upload = _FakeUpload(_make_synthetic_doc_png(width=500, height=620), name="second_doc.png")
    prep_res = try_prepare_upload_atomically(new_upload, state=state)
    assert prep_res.prepared is True
    new_pipe = get_pipeline(state)
    assert new_pipe.frame is not None
    new_corners = np.array([[50.0, 50.0], [450.0, 50.0], [450.0, 570.0], [50.0, 570.0]], dtype=np.float64)
    new_token = sync_canvas_state_token(new_corners, state=state)
    new_payload = build_corner_canvas_payload(
        new_pipe.frame, new_corners, is_valid=True, state_token=new_token, state=state
    )
    assert new_payload["documentKey"] != doc_key_0

    # Verify JS lifecycle and single canonical Python rounding contract markers
    assert "safeAcquireCapture" in _CANVAS_JS
    assert "safeReleaseCapture" in _CANVAS_JS
    assert "lostpointercapture" in _CANVAS_JS
    assert "pointercancel" in _CANVAS_JS
    assert "Math.round(Math.max(0, Math.min(maxX" not in _CANVAS_JS
