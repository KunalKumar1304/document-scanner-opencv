"""Unit and headless AppTest tests for Phase 9, Step 3 (Sections 1-4)."""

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
from app.pages import detection, home, scan, upload
from app.state import (
    SessionKeys,
    get_export_manager,
    get_pipeline,
    has_pending_detection_changes,
    has_pending_warp_changes,
)

_APP_MAIN = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


def _make_synthetic_doc_png(width: int = 440, height: int = 580) -> bytes:
    """Create a bright rectangular synthetic document PNG on a dark background."""
    img = Image.new("RGB", (width, height), color=(20, 20, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([70, 80, width - 70, height - 80], fill=(242, 242, 242))
    for y in range(120, height - 110, 36):
        draw.line([(100, y), (width - 100, y)], fill=(25, 25, 25), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.unit
def test_pages_core_imports_and_no_cv2_or_runtime_side_effects():
    """Verify Sections 1-4 import cleanly without cv2 or Streamlit runtime side effects."""
    for mod in (home, upload, detection, scan):
        assert callable(getattr(mod, "render", None))
    assert hasattr(pages_pkg, "home")
    assert hasattr(pages_pkg, "upload")
    assert hasattr(pages_pkg, "detection")
    assert hasattr(pages_pkg, "scan")

    project_root = Path(__file__).resolve().parents[2]
    pages_dir = project_root / "app" / "pages"
    for py_file in pages_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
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

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import streamlit as st; import app.pages; assert not st.runtime.exists()",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr or probe.stdout


@pytest.mark.unit
def test_empty_state_navigation_and_prerequisite_guards():
    """Verify Home boots, switches to Upload, and Detection/Scan guard empty state safely."""
    at = AppTest.from_file(_APP_MAIN).run()
    assert len(at.exception) == 0, at.exception
    assert len(at.session_state[SessionKeys.PAGE_OBJECTS]) == 8

    # Click Home -> Upload Document quick button
    upload_btn = next(b for b in at.button if b.label == "1. Upload Document")
    at = upload_btn.click().run()
    assert len(at.exception) == 0, at.exception
    assert any(t.value == "Upload Document" for t in at.title)

    # Guard checks on Detection and Scan with no uploaded image
    guard_script = """
import streamlit as st
from app.pages import detection, scan, upload
from app.state import SessionKeys, ensure_session_state

ensure_session_state()

def go_upload():
    upload.render()

p_up = st.Page(go_upload, title="Upload", url_path="upload")
p_det = st.Page(detection.render, title="Detection", url_path="detection", default=True)
p_scan = st.Page(scan.render, title="Scan", url_path="scan")
st.session_state[SessionKeys.PAGE_OBJECTS] = {
    "upload": p_up,
    "detection": p_det,
    "scan": p_scan,
}
pg = st.navigation([p_det, p_scan, p_up])
pg.run()
"""
    at_det = AppTest.from_string(guard_script).run()
    assert len(at_det.exception) == 0, at_det.exception
    assert any("Upload a document image first" in i.value for i in at_det.info)
    assert any(b.label == "Go to Upload Document" for b in at_det.button)

    scan_guard_script = guard_script.replace(
        'st.Page(detection.render, title="Detection", url_path="detection", default=True)',
        'st.Page(detection.render, title="Detection", url_path="detection")',
    ).replace(
        'st.Page(scan.render, title="Scan", url_path="scan")',
        'st.Page(scan.render, title="Scan", url_path="scan", default=True)',
    )
    at_scan = AppTest.from_string(scan_guard_script).run()
    assert len(at_scan.exception) == 0, at_scan.exception
    assert any("Upload a document image first" in i.value for i in at_scan.info)
    assert any(b.label == "Go to Upload Document" for b in at_scan.button)


@pytest.mark.unit
def test_end_to_end_upload_detect_scan_rotate_and_export_handoff():
    """Verify full AppTest journey across Home -> Upload -> Detection (Sobel) -> Scan -> Rotate."""
    png_bytes = _make_synthetic_doc_png()

    # Use AppTest.from_string (which has no sibling pages/ directory) so st.navigation
    # callable pages stay pinned when updating at._page_hash after st.switch_page().
    e2e_script = """
import streamlit as st
from app.main import _render_sidebar_status
from app.pages import detection, home, scan, upload
from app.state import SessionKeys, ensure_session_state

cfg = ensure_session_state()
pages = {
    "home": st.Page(home.render, title="Home", url_path="home", default=True),
    "upload": st.Page(upload.render, title="Upload Document", url_path="upload"),
    "detection": st.Page(detection.render, title="Document Detection", url_path="detection"),
    "scan": st.Page(scan.render, title="Scan Document", url_path="scan"),
}
st.session_state[SessionKeys.PAGE_OBJECTS] = pages
pg = st.navigation(list(pages.values()))
_render_sidebar_status(cfg)
pg.run()
"""
    at = AppTest.from_string(e2e_script).run()
    assert len(at.exception) == 0, at.exception

    # 1) Navigate Home -> Upload Document and simulate real file upload
    at = next(b for b in at.button if b.label == "1. Upload Document").click().run()
    assert len(at.exception) == 0, at.exception
    assert any(t.value == "Upload Document" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["upload"]._script_hash
    at = at.file_uploader[0].upload("synthetic_doc.png", png_bytes, "image/png").run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.frame is not None
    assert pipe.frame.metadata.source_name == "synthetic_doc.png"
    assert pipe.initial_detection is None  # Explicit control: upload must not auto-detect
    assert has_pending_detection_changes(at.session_state) is False
    assert has_pending_warp_changes(at.session_state) is False

    # 2) Navigate Upload -> Document Detection, enable Sobel, then click Detect Document
    at = next(b for b in at.button if b.label == "Proceed to Document Detection").click().run()
    assert len(at.exception) == 0, at.exception
    assert any(t.value == "Document Detection" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["detection"]._script_hash

    sobel_cb = at.checkbox(key="det_widget_include_sobel")
    at = sobel_cb.check().run()
    assert has_pending_detection_changes(at.session_state) is True
    assert any("Detection settings changed" in i.value for i in at.info)

    at = at.button(key="detection_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.current_detection is not None and pipe.current_detection.success is True
    assert pipe.last_artifacts is not None
    assert pipe.last_artifacts.sobel_magnitude is not None
    assert has_pending_detection_changes(at.session_state) is False
    assert at.session_state[SessionKeys.DRAFT_CORNERS_WORKING] is not None

    # 3) Navigate Detection -> Scan Document, change aspect ratio, then click Scan Document
    at = next(b for b in at.button if b.label == "Proceed to Scan Document").click().run()
    assert len(at.exception) == 0, at.exception
    assert any(t.value == "Scan Document" for t in at.title)
    at._page_hash = at.session_state[SessionKeys.PAGE_OBJECTS]["scan"]._script_hash

    aspect_sb = at.selectbox(key="scan_widget_aspect_ratio")
    at = aspect_sb.select("A4").run()
    assert has_pending_warp_changes(at.session_state) is True
    assert any("Scan settings changed" in i.value for i in at.info)

    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    scan_0 = pipe.last_scan_result
    assert scan_0 is not None and scan_0.warped_image is not None
    assert scan_0.rotation_degrees == 0
    size_0 = scan_0.output_size
    assert size_0 is not None
    assert has_pending_warp_changes(at.session_state) is False

    # Prepare PNG at 0 deg, then Rotate 90 CW and verify stale cache cleared & latest ScanResult used
    at = at.button(key="scan_single_export_prepare_btn").click().run()
    assert "scan_single_export_prepared_payload" in at.session_state

    at = at.button(key="scan_rot_90_cw").click().run()
    assert len(at.exception) == 0, at.exception
    assert "scan_single_export_prepared_payload" not in at.session_state

    pipe = get_pipeline(at.session_state)
    scan_90 = pipe.last_scan_result
    assert scan_90 is not None and scan_90.rotation_degrees == 90
    assert scan_90.output_size == (size_0[1], size_0[0])

    # Queue handoff & single download after rotation must use rotated scan_90
    at = at.button(key="scan_queue_add_btn").click().run()
    assert len(at.exception) == 0, at.exception
    export_mgr = get_export_manager(at.session_state)
    assert export_mgr.page_count == 1
    queued = export_mgr.get_page(0)
    assert (queued.image.shape[1], queued.image.shape[0]) == scan_90.output_size

    at = at.button(key="scan_single_export_prepare_btn").click().run()
    payload, _, _, stats = at.session_state["scan_single_export_prepared_payload"]
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert stats["dimensions"] == scan_90.output_size


@pytest.mark.unit
def test_scan_preserves_manual_corners_and_handles_orientation_and_fallback():
    """Verify Scan Document preserves manual override, syncs preserve policy, and handles blank fallback."""
    manual_script = """
import io
import numpy as np
from PIL import Image, ImageDraw
import streamlit as st
from app.pages import scan
from app.state import SessionKeys, ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    img = Image.new("RGB", (440, 560), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    draw.rectangle([70, 80, 370, 480], fill=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    try_prepare_upload_atomically(_Upload(buf.getvalue(), "manual.png"))
    pipe = get_pipeline()
    pipe.detect_document()
    custom_work = np.array(
        [[360.0, 470.0], [80.0, 470.0], [80.0, 90.0], [360.0, 90.0]],
        dtype=np.float64,
    )
    pipe.recalculate_from_corners(custom_work, coordinate_space="working", orientation_policy="preserve")
    st.session_state[SessionKeys.PENDING_WARP_OPTIONS]["orientation_policy"] = "portrait"

scan.render()
"""
    at = AppTest.from_string(manual_script).run()
    assert len(at.exception) == 0, at.exception
    assert any("Manual corner override is active" in i.value for i in at.info)

    disabled_orient = at.selectbox(key="scan_widget_orientation_policy_disabled")
    assert disabled_orient.disabled is True
    assert disabled_orient.value == "preserve"

    # Change aspect ratio while keeping manual override active and click Scan Document
    at = at.selectbox(key="scan_widget_aspect_ratio").select("letter").run()
    at = at.button(key="scan_run_btn").click().run()
    assert len(at.exception) == 0, at.exception

    pipe = get_pipeline(at.session_state)
    assert pipe.manual_override is True
    assert pipe.last_transformation is not None
    assert pipe.last_transformation.orientation_policy == "preserve"
    assert np.allclose(
        pipe.current_detection.corners_working,
        [[360.0, 470.0], [80.0, 470.0], [80.0, 90.0], [360.0, 90.0]],
    )
    assert at.session_state[SessionKeys.APPLIED_WARP_OPTIONS]["orientation_policy"] == "preserve"
    assert has_pending_warp_changes(at.session_state) is False

    # Blank image fallback test (allow_fallback_quad=False -> no crash, no exportable image)
    blank_script = """
import io
from PIL import Image
from app.pages import scan
from app.state import ensure_session_state, get_pipeline, try_prepare_upload_atomically

class _Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name

ensure_session_state()
pipe = get_pipeline()
if pipe.frame is None:
    buf = io.BytesIO()
    Image.new("RGB", (320, 400), (128, 128, 128)).save(buf, format="PNG")
    try_prepare_upload_atomically(_Upload(buf.getvalue(), "blank.png"))

scan.render()
"""
    at_blank = AppTest.from_string(blank_script).run()
    assert len(at_blank.exception) == 0, at_blank.exception
    at_blank = at_blank.button(key="scan_run_btn").click().run()
    assert len(at_blank.exception) == 0, at_blank.exception
    assert get_pipeline(at_blank.session_state).last_scan_result.warped_image is None
    assert any("fallback warping is disabled" in w.value for w in at_blank.warning)


@pytest.mark.unit
def test_home_page_user_friendly_content_and_no_developer_env_details():
    """Verify WP-1 Home renders user workflow/capabilities cleanly without developer runtime diagnostics."""
    at = AppTest.from_file(_APP_MAIN).run()
    assert len(at.exception) == 0, at.exception

    titles = [t.value for t in at.title]
    assert any("Welcome to Document Scanner" in t for t in titles)

    all_markdown = "\n".join(m.value for m in at.markdown)
    all_subheaders = [s.value for s in at.subheader]
    all_text = "\n".join(
        [
            *(t.value for t in at.title),
            *(c.value for c in at.caption),
            *(s.value for s in at.subheader),
            *(m.value for m in at.markdown),
            *(s.value for s in at.success),
        ]
    )

    assert "How It Works" in all_subheaders
    assert "Key Capabilities" in all_subheaders
    for step_phrase in (
        "Upload a document",
        "Detect document boundaries",
        "Adjust corners if necessary",
        "Scan and enhance",
        "Export the result",
    ):
        assert step_phrase in all_markdown

    # Supported Formats & About user expander present without technical diagnostics
    assert any("Supported Formats & About" in exp.label for exp in at.expander)
    assert not any("Technical Information" in exp.label for exp in at.expander)

    # Developer runtime/package tables and technical internals omitted cleanly
    assert len(at.dataframe) == 0
    for forbidden in (
        "Runtime ready",
        "Python 3.",
        "opencv-python",
        "PyYAML",
        "adaptive_gaussian",
        "Supported Modes & Environment",
    ):
        assert forbidden not in all_text, f"Developer diagnostic leaked onto Home: {forbidden!r}"

    # All four quick-action navigation buttons & widget keys preserved
    btn_by_key = {b.key: b.label for b in at.button}
    assert btn_by_key.get("home_nav_upload") == "1. Upload Document"
    assert btn_by_key.get("home_nav_detection") == "2. Document Detection"
    assert btn_by_key.get("home_nav_scan") == "3. Scan Document"
    assert btn_by_key.get("home_nav_export") == "4. Export & Queue"
