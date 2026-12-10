"""Unit and headless AppTest tests for Phase 9, Step 5 (Sections 6-8: Manual Adjustment, Export, Evaluation)."""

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

import app.main as app_main
import app.pages as pages_pkg
from app.pages import evaluation, export, manual_adjustment
from app.state import (
    SessionKeys,
    get_export_manager,
    get_pipeline,
    reset_active_document,
)


def _make_synthetic_doc_png() -> bytes:
    """Create a deterministic dark-background PNG containing a bright text-like sheet."""
    img = Image.new("RGB", (480, 600), (16, 20, 26))
    draw = ImageDraw.Draw(img)
    draw.rectangle([75, 85, 405, 515], fill=(242, 240, 234))
    draw.rectangle([105, 135, 375, 165], fill=(32, 32, 32))
    draw.rectangle([105, 195, 345, 215], fill=(55, 55, 55))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.unit
def test_advanced_pages_imports_all_eight_routes_and_no_cv2():
    """Verify all 8 sections are exported/routed without cv2 imports or runtime side effects."""
    expected_keys = [spec.key for spec in app_main.SECTION_SPECS]
    assert len(expected_keys) == 8
    assert set(app_main._IMPLEMENTED_PAGE_RENDERERS.keys()) == set(expected_keys)

    for name in ("manual_adjustment", "export", "evaluation"):
        assert name in pages_pkg.__all__
        mod = getattr(pages_pkg, name)
        assert callable(mod.render)

    project_root = Path(__file__).resolve().parents[2]
    pages_dir = project_root / "app" / "pages"
    for py_file in pages_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "cv2" and not alias.name.startswith("cv2.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "cv2" and not node.module.startswith("cv2.")

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import streamlit as st; "
                "import app.pages, app.pages.manual_adjustment, app.pages.export, app.pages.evaluation, app.main; "
                "assert not st.runtime.exists(); "
                "assert len(app.main._IMPLEMENTED_PAGE_RENDERERS) == 8; "
                "print('ok')"
            ),
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr or probe.stdout


@pytest.mark.unit
def test_manual_adjustment_directly_after_upload_preserve_p0_rotate_reset_and_invalid_guard():
    """Verify Manual Adjustment works even when current_detection is None, preserves P0, rotates, and resets safely."""
    png_bytes = _make_synthetic_doc_png()

    # Guard on empty state
    empty_script = """
import streamlit as st
from app.pages import manual_adjustment, upload
from app.state import SessionKeys, ensure_session_state

ensure_session_state()
p_up = st.Page(upload.render, title="Upload", url_path="upload")
p_man = st.Page(manual_adjustment.render, title="Manual", url_path="manual", default=True)
st.session_state[SessionKeys.PAGE_OBJECTS] = {"upload": p_up, "manual_adjustment": p_man}
st.navigation([p_man, p_up]).run()
"""
    at_empty = AppTest.from_string(empty_script).run()
    assert len(at_empty.exception) == 0, at_empty.exception
    assert at_empty.button(key="manual_guard_upload").label == "Go to Upload Document"

    # Uploaded only (pipeline.current_detection is None)
    upload_only_script = f"""
import io
from app.pages import manual_adjustment
from app.state import ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    try_prepare_upload_atomically(_Upload({png_bytes!r}, "upload_only.png"))

manual_adjustment.render()
"""
    at = AppTest.from_string(upload_only_script).run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.current_detection is None

    # Set non-TL-first P0 clockwise quad (bottom-right -> bottom-left -> top-left -> top-right) under preserve
    ver = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    pts = [(400.0, 510.0), (80.0, 510.0), (80.0, 90.0), (400.0, 90.0)]
    for idx, (x_val, y_val) in enumerate(pts):
        at = at.number_input(key=f"corner_{idx}_x_v{ver}").set_value(x_val).run()
        at = at.number_input(key=f"corner_{idx}_y_v{ver}").set_value(y_val).run()

    assert at.button(key="manual_apply_btn").disabled is False
    at.session_state["export_single_prepared_payload"] = (b"stale", "stale.png", "image/png", {})
    at = at.button(key="manual_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert "export_single_prepared_payload" not in at.session_state

    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert pipe.last_transformation is not None
    assert pipe.last_transformation.orientation_policy == "preserve"
    assert np.allclose(pipe.current_detection.corners_working[0], [400.0, 510.0])
    size_0 = pipe.last_scan_result.output_size

    # Rotate 90 CW on manual scan
    at = at.button(key="manual_rot_90_cw").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.rotation_degrees == 90
    assert pipe.manual_override is True
    assert pipe.last_scan_result.output_size == (size_0[1], size_0[0])

    # Reset to Auto Corners while initial_detection is None -> safely falls back to 10% inset without error
    at = at.button(key="manual_reset_auto_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is False
    assert pipe.rotation_degrees == 0
    assert pipe.current_detection.fallback_used is True

    # Crossed/invalid corner disables Apply button
    ver_after = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    at = at.number_input(key=f"corner_0_x_v{ver_after}").set_value(400.0).run()
    at = at.number_input(key=f"corner_0_y_v{ver_after}").set_value(500.0).run()
    assert at.button(key="manual_apply_btn").disabled is True


@pytest.mark.unit
def test_export_page_queue_survival_across_reset_and_snapshot_isolation():
    """Verify Export queue survives active-document resets and queued pages stay isolated across scan mutations."""
    png_bytes = _make_synthetic_doc_png()

    empty_script = """
import streamlit as st
from app.pages import export, upload
from app.state import SessionKeys, ensure_session_state

ensure_session_state()
p_up = st.Page(upload.render, title="Upload", url_path="upload")
p_exp = st.Page(export.render, title="Export", url_path="export", default=True)
st.session_state[SessionKeys.PAGE_OBJECTS] = {"upload": p_up, "export": p_exp}
st.navigation([p_exp, p_up]).run()
"""
    at_empty = AppTest.from_string(empty_script).run()
    assert len(at_empty.exception) == 0, at_empty.exception
    assert at_empty.button(key="export_guard_upload").label == "Go to Upload Document"

    queue_script = f"""
import io
from app.pages import export
from app.state import ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None and not st.session_state.get("_allow_empty_doc"):
    try_prepare_upload_atomically(_Upload({png_bytes!r}, "page1.png"))
    pipe = get_pipeline()
    pipe.detect_document()
    pipe.scan(enhance=True, enhancement_mode="original")

export.render()
"""
    # Inject import streamlit in snippet
    queue_script = "import streamlit as st\n" + queue_script
    at = AppTest.from_string(queue_script).run()
    assert len(at.exception) == 0, at.exception

    # Add original color scan to queue and capture exact snapshot
    at = at.button(key="export_queue_add_btn").click().run()
    assert len(at.exception) == 0, at.exception
    mgr = get_export_manager(at.session_state)
    assert mgr.page_count == 1
    snap_page = mgr.get_page(0)
    snap_shape = snap_page.image.shape
    snap_pixels = snap_page.image.copy()
    assert snap_page.enhancement_mode == "original"

    # Prepare single PNG export, then mutate active scan (re-enhance + rotate)
    at = at.button(key="export_single_prepare_btn").click().run()
    assert "export_single_prepared_payload" in at.session_state

    pipe = get_pipeline(at.session_state)
    pipe.re_enhance(mode="grayscale")
    pipe.rotate(90, enhance=True)

    # Next Export rerun automatically invalidates stale single export cache while queued page stays untouched
    at = at.run()
    assert len(at.exception) == 0, at.exception
    assert "export_single_prepared_payload" not in at.session_state

    mgr_after = get_export_manager(at.session_state)
    assert mgr_after.page_count == 1
    persisted_snap = mgr_after.get_page(0)
    assert persisted_snap.image.shape == snap_shape
    assert np.array_equal(persisted_snap.image, snap_pixels)
    assert persisted_snap.rotation_degrees == 0
    assert persisted_snap.enhancement_mode == "original"

    # Add rotated grayscale scan (2nd page), then reset active document -> queue STILL accessible and exports PDF!
    at = at.button(key="export_queue_add_btn").click().run()
    assert get_export_manager(at.session_state).page_count == 2

    at.session_state["_allow_empty_doc"] = True
    reset_active_document(state=at.session_state)
    at = at.run()
    assert len(at.exception) == 0, at.exception
    assert get_pipeline(at.session_state).frame is None
    assert get_export_manager(at.session_state).page_count == 2

    at = at.button(key="batch_export_prepare_pdf_btn").click().run()
    assert len(at.exception) == 0, at.exception
    pdf_bytes, pdf_name, stats = at.session_state["batch_export_prepared_batch_payload"]
    assert pdf_bytes.startswith(b"%PDF-")
    assert pdf_name == "scanned_document.pdf"
    assert stats["page_count"] == 2


@pytest.mark.unit
def test_evaluation_page_read_only_diagnostics_empty_and_populated():
    """Verify Evaluation renders safely when empty and displays real read-only telemetry when populated."""
    empty_eval = """
import streamlit as st
from app.pages import evaluation, upload
from app.state import SessionKeys, ensure_session_state

ensure_session_state()
p_up = st.Page(upload.render, title="Upload", url_path="upload")
p_eval = st.Page(evaluation.render, title="Evaluation", url_path="evaluation", default=True)
st.session_state[SessionKeys.PAGE_OBJECTS] = {"upload": p_up, "evaluation": p_eval}
st.navigation([p_eval, p_up]).run()
"""
    at_empty = AppTest.from_string(empty_eval).run()
    assert len(at_empty.exception) == 0, at_empty.exception
    assert at_empty.button(key="eval_guard_upload").label == "Go to Upload Document"
    assert any(m.label == "Python" for m in at_empty.metric)

    png_bytes = _make_synthetic_doc_png()
    pop_eval = f"""
import io
import numpy as np
from app.pages import evaluation
from app.state import ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    try_prepare_upload_atomically(_Upload({png_bytes!r}, "eval_doc.png"))
    pipe = get_pipeline()
    pipe.detect_document(include_sobel=True)
    pipe.scan(enhance=True)
    shifted = np.array(pipe.current_detection.corners_working, copy=True)
    shifted[0, 0] += 4.0
    pipe.recalculate_from_corners(shifted, coordinate_space="working", orientation_policy="preserve")

evaluation.render()
"""
    at = AppTest.from_string(pop_eval).run()
    assert len(at.exception) == 0, at.exception

    metric_labels = [m.label for m in at.metric]
    assert "Detection Confidence" in metric_labels
    assert "Reprojection Error" in metric_labels
    assert "Total Scan Time" in metric_labels
    assert "Enhancement Mode" in metric_labels
    assert "Output Size" in metric_labels
    assert any("Mean working displacement" in c.value for c in at.caption)

    # Evaluation must remain strictly read-only on pipeline outputs
    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert pipe.last_artifacts is not None
    assert pipe.last_artifacts.corner_overlay is not None
    assert pipe.last_artifacts.warped_raw is not None
