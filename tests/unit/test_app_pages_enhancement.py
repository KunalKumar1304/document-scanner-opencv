"""Unit and headless AppTest tests for Phase 9, Step 4 (Section 5: Enhancement)."""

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

import app.pages as pages_pkg
from app.pages import enhancement
from app.state import (
    SessionKeys,
    default_enhancement_options,
    get_config,
    get_export_manager,
    get_pipeline,
    has_pending_enhancement_changes,
)


def _make_synthetic_doc_png() -> bytes:
    """Create a deterministic dark-background PNG containing a bright text-like sheet."""
    img = Image.new("RGB", (480, 600), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    draw.rectangle([75, 85, 405, 515], fill=(242, 240, 234))
    draw.rectangle([105, 135, 375, 165], fill=(35, 35, 35))
    draw.rectangle([105, 195, 345, 215], fill=(55, 55, 55))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.unit
def test_enhancement_page_imports_and_no_cv2_or_runtime_side_effects():
    """Verify Enhancement page exports cleanly with zero cv2 imports or runtime side effects."""
    assert hasattr(pages_pkg, "enhancement")
    assert "enhancement" in pages_pkg.__all__
    assert callable(enhancement.render)

    project_root = Path(__file__).resolve().parents[2]
    enh_file = project_root / "app" / "pages" / "enhancement.py"
    tree = ast.parse(enh_file.read_text(encoding="utf-8"), filename=str(enh_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "cv2" and not alias.name.startswith("cv2.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "cv2" and not node.module.startswith("cv2.")

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import streamlit as st; "
                "import app.pages, app.pages.enhancement, app.main; "
                "assert not st.runtime.exists(); "
                "assert app.main._IMPLEMENTED_PAGE_RENDERERS['enhancement'] is app.pages.enhancement.render; "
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
def test_enhancement_missing_upload_and_missing_scan_guards():
    """Verify Enhancement safely guards empty upload and unscanned/unwarped pipeline states."""
    no_upload_script = """
import streamlit as st
from app.pages import enhancement, upload
from app.state import SessionKeys, ensure_session_state

ensure_session_state()
p_up = st.Page(upload.render, title="Upload Document", url_path="upload")
p_enh = st.Page(enhancement.render, title="Enhancement", url_path="enhancement", default=True)
st.session_state[SessionKeys.PAGE_OBJECTS] = {"upload": p_up, "enhancement": p_enh}
st.navigation([p_enh, p_up]).run()
"""
    at_empty = AppTest.from_string(no_upload_script).run()
    assert len(at_empty.exception) == 0, at_empty.exception
    assert any("Upload a document image first" in i.value for i in at_empty.info)
    assert at_empty.button(key="enh_guard_upload").label == "Go to Upload Document"

    no_scan_script = """
import io
from PIL import Image
import streamlit as st
from app.pages import enhancement, scan
from app.state import SessionKeys, ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    buf = io.BytesIO()
    Image.new("RGB", (360, 480), (120, 120, 120)).save(buf, format="PNG")
    try_prepare_upload_atomically(_Upload(buf.getvalue(), "unscanned.png"))

p_scan = st.Page(scan.render, title="Scan Document", url_path="scan")
p_enh = st.Page(enhancement.render, title="Enhancement", url_path="enhancement", default=True)
st.session_state[SessionKeys.PAGE_OBJECTS] = {"scan": p_scan, "enhancement": p_enh}
st.navigation([p_enh, p_scan]).run()
"""
    at_unscanned = AppTest.from_string(no_scan_script).run()
    assert len(at_unscanned.exception) == 0, at_unscanned.exception
    assert any("No rectified scan is available yet" in i.value for i in at_unscanned.info)
    assert at_unscanned.button(key="enh_guard_scan").label == "Go to Scan Document"


@pytest.mark.unit
def test_enhancement_mode_sync_default_preservation_apply_and_reset():
    """Verify mode transitions sync dependent widgets/options, preserve defaults, and apply cleanly."""
    png_bytes = _make_synthetic_doc_png()
    enh_script = f"""
import io
import streamlit as st
from app.pages import enhancement
from app.state import ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    raw = {png_bytes!r}
    try_prepare_upload_atomically(_Upload(raw, "doc_page.png"))
    pipe = get_pipeline()
    pipe.detect_document()
    pipe.scan(enhance=True)

enhancement.render()
"""
    at = AppTest.from_string(enh_script).run()
    assert len(at.exception) == 0, at.exception
    assert has_pending_enhancement_changes(at.session_state) is False

    expected_keys = set(default_enhancement_options(get_config(at.session_state)).keys())
    assert set(at.session_state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS].keys()) == expected_keys

    # Switch to otsu + enable despeckle -> pending changes True without mutating pipeline
    at = at.selectbox(key="enh_widget_mode").select("otsu").run()
    assert at.checkbox(key="enh_widget_despeckle").disabled is False
    at = at.checkbox(key="enh_widget_despeckle").check().run()
    assert has_pending_enhancement_changes(at.session_state) is True
    assert get_pipeline(at.session_state).last_enhancement.mode == "adaptive_gaussian"

    # Switch to shadow_corrected -> shadow_correction forced True/disabled, despeckle forced False/disabled
    at = at.selectbox(key="enh_widget_mode").select("shadow_corrected").run()
    assert len(at.exception) == 0, at.exception
    assert at.checkbox(key="enh_widget_shadow_correction").disabled is True
    assert at.checkbox(key="enh_widget_shadow_correction").value is True
    assert at.checkbox(key="enh_widget_despeckle").disabled is True
    assert at.checkbox(key="enh_widget_despeckle").value is False
    assert at.session_state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]["shadow_correction"] is True
    assert at.session_state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]["despeckle"] is False

    # Seed stale download payload caches for both Enhancement and Scan before applying
    at.session_state["enh_single_export_prepared_payload"] = (b"old", "old.png", "image/png", {})
    at.session_state["scan_single_export_prepared_payload"] = (b"old", "old.png", "image/png", {})

    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert "enh_single_export_prepared_payload" not in at.session_state
    assert "scan_single_export_prepared_payload" not in at.session_state
    pipe = get_pipeline(at.session_state)
    assert pipe.last_enhancement is not None
    assert pipe.last_enhancement.mode == "shadow_corrected"
    assert pipe.last_enhancement.shadow_corrected is True
    assert has_pending_enhancement_changes(at.session_state) is False
    assert set(at.session_state[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS].keys()) == expected_keys

    # Switch to original -> shadow_correction forced False/disabled
    at = at.selectbox(key="enh_widget_mode").select("original").run()
    assert at.checkbox(key="enh_widget_shadow_correction").disabled is True
    assert at.checkbox(key="enh_widget_shadow_correction").value is False
    at = at.button(key="enh_apply_btn").click().run()
    assert get_pipeline(at.session_state).last_enhancement.mode == "original"

    # Test CLAHE + color preservation and Brightness/Contrast modes
    at = at.selectbox(key="enh_widget_mode").select("clahe").run()
    at = at.button(key="enh_apply_btn").click().run()
    assert get_pipeline(at.session_state).last_enhancement.mode == "clahe"

    at = at.selectbox(key="enh_widget_mode").select("brightness_contrast").run()
    at = at.slider(key="enh_widget_brightness_beta").set_value(12.0).run()
    at = at.button(key="enh_apply_btn").click().run()
    enh_bc = get_pipeline(at.session_state).last_enhancement
    assert enh_bc.mode == "brightness_contrast"
    assert enh_bc.parameters["beta"] == 12.0

    # Reset to Defaults restores full default dictionary and clears widget state cleanly
    at = at.button(key="enh_reset_defaults_btn").click().run()
    assert len(at.exception) == 0, at.exception
    defaults = default_enhancement_options(get_config(at.session_state))
    assert at.session_state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS] == defaults
    assert at.selectbox(key="enh_widget_mode").value == defaults["mode"]


@pytest.mark.unit
def test_enhancement_preserves_rotation_manual_corners_and_handles_failure_atomically():
    """Verify Enhancement keeps 90-deg rotation & manual corners and leaves prior state intact on failure."""
    png_bytes = _make_synthetic_doc_png()
    manual_rot_script = f"""
import io
import numpy as np
import streamlit as st
from app.pages import enhancement
from app.state import ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    raw = {png_bytes!r}
    try_prepare_upload_atomically(_Upload(raw, "manual_rot.png"))
    pipe = get_pipeline()
    pipe.detect_document()
    custom_work = np.array(
        [[80.0, 90.0], [400.0, 90.0], [400.0, 510.0], [80.0, 510.0]],
        dtype=np.float64,
    )
    pipe.recalculate_from_corners(custom_work, coordinate_space="working", orientation_policy="preserve")
    pipe.rotate(90, enhance=True)

enhancement.render()
"""
    at = AppTest.from_string(manual_rot_script).run()
    assert len(at.exception) == 0, at.exception

    pipe_before = get_pipeline(at.session_state)
    expected_size = pipe_before.last_scan_result.output_size
    assert pipe_before.rotation_degrees == 90
    assert pipe_before.manual_override is True

    # Apply grayscale enhancement on rotated manual scan
    at = at.selectbox(key="enh_widget_mode").select("grayscale").run()
    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe_after = get_pipeline(at.session_state)
    assert pipe_after.rotation_degrees == 90
    assert pipe_after.manual_override is True
    assert pipe_after.last_enhancement.mode == "grayscale"
    assert pipe_after.last_scan_result.output_size == expected_size
    assert np.allclose(
        pipe_after.current_detection.corners_working,
        [[80.0, 90.0], [400.0, 90.0], [400.0, 510.0], [80.0, 510.0]],
    )

    # Queue handoff uses enhanced grayscale rotated output
    at = at.button(key="enh_queue_add_btn").click().run()
    assert len(at.exception) == 0, at.exception
    mgr = get_export_manager(at.session_state)
    assert mgr.page_count == 1
    assert mgr.get_page(0).image.ndim == 2

    # Trigger invalid backend parameters (min_block_size > max_block_size) -> atomic error
    at = at.selectbox(key="enh_widget_mode").select("adaptive_gaussian").run()
    at = at.number_input(key="enh_widget_adaptive_min_block_size").set_value(105).run()
    at = at.number_input(key="enh_widget_adaptive_max_block_size").set_value(51).run()
    at = at.button(key="enh_apply_btn").click().run()
    assert len(at.exception) == 0, at.exception
    assert len(at.error) >= 1

    pipe_err = get_pipeline(at.session_state)
    assert pipe_err.last_enhancement.mode == "grayscale"
    assert pipe_err.rotation_degrees == 90
    assert pipe_err.manual_override is True
    assert at.session_state[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS]["mode"] == "grayscale"
