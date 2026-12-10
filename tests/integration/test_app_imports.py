"""Integration tests for Phase 9 Streamlit app imports, isolation, and entry-point routing."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

import app.main as app_main
import app.pages as app_pages
from app.state import SessionKeys

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_APP_DIR = _PROJECT_ROOT / "app"
_APP_MAIN = str(_APP_DIR / "main.py")


@pytest.mark.integration
def test_app_and_cv_import_isolation_and_zero_cv2_in_app():
    """Verify full app/ isolation from cv2, src/ isolation from streamlit, and 8-section parity."""
    py_files = sorted(_APP_DIR.rglob("*.py"))
    assert len(py_files) >= 15

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "cv2" and not alias.name.startswith(
                        "cv2."
                    ), f"Forbidden cv2 import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert (
                    node.module != "cv2" and not node.module.startswith("cv2.")
                ), f"Forbidden cv2 import in {py_file}"

    # 8-section alignment across SECTION_SPECS, _IMPLEMENTED_PAGE_RENDERERS, and app.pages.__all__
    spec_keys = [spec.key for spec in app_main.SECTION_SPECS]
    assert len(spec_keys) == 8
    assert set(app_main._IMPLEMENTED_PAGE_RENDERERS.keys()) == set(spec_keys)
    assert set(app_pages.__all__) == set(spec_keys)

    # CV core must never import streamlit
    cv_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import src, src.preprocessing, src.edge_detection, src.morphology, "
                "src.detection, src.transformation, src.enhancement, src.scanner, src.export, src.utils; "
                "assert 'streamlit' not in sys.modules; "
                "print('cv_isolated')"
            ),
        ],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cv_probe.returncode == 0, cv_probe.stderr or cv_probe.stdout

    # Importing app modules must not spin up a Streamlit runtime
    app_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import streamlit as st; "
                "import app, app.state, app.components, app.pages, app.main; "
                "assert not st.runtime.exists(); "
                "print('app_import_clean')"
            ),
        ],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert app_probe.returncode == 0, app_probe.stderr or app_probe.stdout


@pytest.mark.integration
def test_main_entrypoint_registers_all_eight_pages_and_routes_cleanly():
    """Verify app/main.py boots from project root, initializes state, and routes Home buttons."""
    at = AppTest.from_file(_APP_MAIN).run()
    assert len(at.exception) == 0, at.exception

    # Session state initialized with all 8 registered Page objects
    for req_key in (
        SessionKeys.APP_CONFIG,
        SessionKeys.SCANNER_PIPELINE,
        SessionKeys.EXPORT_MANAGER,
        SessionKeys.PENDING_DETECTION_OPTIONS,
        SessionKeys.PENDING_WARP_OPTIONS,
        SessionKeys.PENDING_ENHANCEMENT_OPTIONS,
        SessionKeys.PAGE_OBJECTS,
    ):
        assert req_key in at.session_state

    page_objects = at.session_state[SessionKeys.PAGE_OBJECTS]
    assert list(page_objects.keys()) == [spec.key for spec in app_main.SECTION_SPECS]

    # Route directly from app/main.py Home quick-action buttons to Sections 2, 3, 4, and 7
    expected_targets = (
        ("1. Upload Document", "Upload Document"),
        ("2. Document Detection", "Document Detection"),
        ("3. Scan Document", "Scan Document"),
        ("4. Export & Queue", "Export"),
    )
    for btn_label, expected_title in expected_targets:
        fresh = AppTest.from_file(_APP_MAIN).run()
        assert len(fresh.exception) == 0, fresh.exception
        fresh = next(b for b in fresh.button if b.label == btn_label).click().run()
        assert len(fresh.exception) == 0, fresh.exception
        assert any(t.value == expected_title for t in fresh.title), (
            f"Expected title {expected_title!r} after clicking {btn_label!r}, "
            f"got {[t.value for t in fresh.title]}"
        )
