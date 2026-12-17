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

    # WP-3 readable Enhancement Diagnostics & collapsed technical JSON expander
    assert "Enhancement Method" in metric_labels
    assert "Output Type" in metric_labels
    assert "Shadow Correction" in metric_labels
    assert "Processing Time" in metric_labels
    json_expanders = [
        exp for exp in at.expander if exp.label == "Technical Enhancement Parameters (JSON)"
    ]
    assert len(json_expanders) == 1
    assert json_expanders[0].proto.expanded is False
    assert len(json_expanders[0].json) == 1


@pytest.mark.unit
def test_evaluation_enhancement_diagnostic_summary_all_modes_and_missing_params():
    """Verify WP-3 build_enhancement_diagnostic_summary formats all 7 modes safely without mutation."""
    from src.utils.config import load_config
    from src.utils.types import EnhancementResult

    cfg = load_config(validate=True)
    color_img = np.full((32, 32, 3), 200, dtype=np.uint8)
    gray_img = np.full((32, 32), 200, dtype=np.uint8)

    cases = [
        (
            "clahe",
            color_img,
            False,
            False,
            {
                "clip_limit": 2.0,
                "effective_tile_grid_size": [8, 8],
                "tile_grid_clamped": False,
                "preserve_color": True,
                "color_space": "LAB_L",
            },
            14.25,
            "CLAHE (Local Contrast)",
            "Color (3-Channel)",
            "Disabled",
            "14.25 ms",
            {
                "Contrast Clip Limit": "2.0",
                "Local Tile Grid": "8 x 8",
                "Colour Preservation": "Enabled (CIE LAB Luminance)",
                "Configuration": "Default CLAHE settings",
            },
        ),
        (
            "adaptive_gaussian",
            gray_img,
            True,
            True,
            {
                "adaptive_method": "ADAPTIVE_THRESH_GAUSSIAN_C",
                "block_size": 25,
                "block_size_mode": "dynamic",
                "c_constant": 10.0,
                "threshold_type": "THRESH_BINARY",
                "shadow_correction": {
                    "enabled": True,
                    "dilation_kernel_size": 7,
                    "median_blur_ksize": 21,
                    "color_space": "HSV_V",
                },
                "despeckle": {"enabled": True, "min_speckle_area": 4, "removed_components": 3},
            },
            22.5,
            "Adaptive Gaussian Threshold",
            "Black & White (Binary)",
            "Enabled",
            "22.50 ms",
            {
                "Threshold Method": "Gaussian Weighted",
                "Block Size": "25 px (Dynamic)",
                "Threshold Offset": "10",
                "Background Kernel Size": "7 px",
                "Noise Cleanup (Despeckle)": "Enabled (removed 3 speckles < 4 px)",
            },
        ),
        (
            "otsu",
            gray_img,
            True,
            False,
            {"computed_threshold": 148.0, "thresh_type": "THRESH_BINARY_INV", "despeckle": {"enabled": False}},
            8.1,
            "Otsu Binary Threshold",
            "Black & White (Binary)",
            "Disabled",
            "8.10 ms",
            {
                "Computed Threshold": "148.0",
                "Noise Cleanup (Despeckle)": "Disabled",
            },
        ),
        (
            "brightness_contrast",
            color_img,
            False,
            False,
            {"alpha": 1.35, "beta": 18.0},
            5.0,
            "Brightness & Contrast",
            "Color (3-Channel)",
            "Disabled",
            "5.00 ms",
            {
                "Contrast Multiplier": "1.35",
                "Brightness Offset": "+18.0",
            },
        ),
        (
            "shadow_corrected",
            color_img,
            False,
            True,
            {"dilation_kernel_size": 9, "median_blur_ksize": 25, "color_space": "HSV_V"},
            18.4,
            "Shadow Correction",
            "Color (3-Channel)",
            "Enabled",
            "18.40 ms",
            {
                "Background Kernel Size": "9 px",
                "Illumination Smoothing": "25 px",
                "Shadow Colour Handling": "HSV Value (Colour Preserved)",
            },
        ),
        (
            "grayscale",
            gray_img,
            False,
            False,
            {"input_channels": 3, "output_channels": 1},
            1.2,
            "Grayscale",
            "Grayscale",
            "Disabled",
            "1.20 ms",
            {"Channel Mapping": "3 -> 1 channel(s)"},
        ),
        (
            "original",
            color_img,
            False,
            False,
            {"input_channels": 3, "output_channels": 3},
            0.5,
            "Original (Unmodified)",
            "Color (3-Channel)",
            "Disabled",
            "0.50 ms",
            {"Channel Mapping": "3 -> 3 channel(s)"},
        ),
    ]

    for (
        mode,
        arr,
        is_bin,
        shadow_corr,
        params,
        timing,
        exp_method,
        exp_out,
        exp_shadow,
        exp_time,
        exp_kv,
    ) in cases:
        params_snap = dict(params)
        enh = EnhancementResult(
            image=arr,
            mode=mode,
            parameters=params,
            shadow_corrected=shadow_corr,
            is_binary=is_bin,
            timing_ms=timing,
        )
        metrics, rows = evaluation.build_enhancement_diagnostic_summary(enh, cfg)
        assert dict(metrics) == {
            "Enhancement Method": exp_method,
            "Output Type": exp_out,
            "Shadow Correction": exp_shadow,
            "Processing Time": exp_time,
        }
        row_map = {r["Setting"]: r["Value"] for r in rows}
        for key, val in exp_kv.items():
            assert row_map[key] == val
        assert enh.parameters == params_snap

    # Missing/partial parameters must not crash or invent/assume enabled features
    sparse_enh = EnhancementResult(
        image=color_img,
        mode="clahe",
        parameters={},
        shadow_corrected=False,
        is_binary=False,
        timing_ms=3.0,
    )
    sparse_metrics, sparse_rows = evaluation.build_enhancement_diagnostic_summary(sparse_enh, cfg)
    assert dict(sparse_metrics)["Shadow Correction"] == "Disabled"
    assert sparse_rows == []


def test_manual_adjustment_side_by_side_sync_drag_apply_reset_and_immutability() -> None:
    """Verify WP-2 side-by-side layout, numeric/drag sync, validation guard, explicit Apply, and immutability."""
    from app.components.corner_canvas import (
        _CANVAS_DOC_GEN_KEY,
        _CANVAS_STATE_GEN_KEY,
        apply_canvas_drag_commit,
        sync_canvas_state_token,
    )
    from app.state import SessionKeys, ensure_session_state, get_pipeline
    from src.scanner.pipeline import DocumentScannerPipeline

    img_bgr = np.full((640, 520, 3), 24, dtype=np.uint8)
    img_bgr[80:560, 70:450] = 240

    pipe = DocumentScannerPipeline()
    frame = pipe.prepare(img_bgr)
    pipe.detect_document()
    raw_before = frame.full_res_bgr.copy()

    def _run_manual_page() -> None:
        from app.pages import manual_adjustment as ma_page

        ma_page.render()

    at = AppTest.from_function(_run_manual_page, default_timeout=15.0)
    ensure_session_state(state=at.session_state)
    at.session_state[SessionKeys.SCANNER_PIPELINE] = pipe
    at = at.run()
    assert len(at.exception) == 0, at.exception

    # Side-by-side workspace should expose columns and preserve all editor widget keys
    assert len(at.columns) >= 2
    doc_gen_0 = int(at.session_state[_CANVAS_DOC_GEN_KEY])
    ver0 = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    assert any(n.key == f"corner_0_x_v{ver0}" for n in at.number_input)
    assert any(n.key == f"corner_3_y_v{ver0}" for n in at.number_input)
    assert any(b.key == "manual_apply_btn" for b in at.button)

    # Editing numeric coordinate must sync into DRAFT_CORNERS_WORKING on rerun, advance state_gen,
    # reject a stale drag commit token, and MUST NOT auto-warp without clicking Apply
    gen_before_num = int(at.session_state[_CANVAS_STATE_GEN_KEY])
    old_token = f"{ver0}:{gen_before_num}"
    x0_input = next(n for n in at.number_input if n.key == f"corner_0_x_v{ver0}")
    orig_x0 = float(x0_input.value)
    at = x0_input.set_value(orig_x0 + 18.0).run()
    assert len(at.exception) == 0, at.exception

    synced_after_num = np.asarray(at.session_state[SessionKeys.DRAFT_CORNERS_WORKING], dtype=np.float64)
    assert abs(float(synced_after_num[0, 0]) - round(orig_x0 + 18.0, 1)) <= 0.11
    gen_after_num = int(at.session_state[_CANVAS_STATE_GEN_KEY])
    assert gen_after_num > gen_before_num

    current_token = sync_canvas_state_token(synced_after_num, state=at.session_state)
    assert current_token != old_token

    h_work, w_work = int(frame.working_shape[0]), int(frame.working_shape[1])
    ok_stale, _ = apply_canvas_drag_commit(
        {"corners": synced_after_num.tolist(), "stateToken": old_token, "mountId": "m-ui", "commitSeq": 1},
        expected_token=current_token,
        working_shape=(h_work, w_work),
        state=at.session_state,
    )
    assert ok_stale is False

    live_pipe = get_pipeline(at.session_state)
    assert live_pipe.manual_override is False
    assert live_pipe.last_transformation is None

    # Valid canvas drag commit bumps DRAFT_CORNERS_VERSION, updates versioned number inputs on rerun,
    # and still waits for explicit Apply before warping
    dragged = synced_after_num.copy()
    dragged[1, 0] = float(w_work - 55)
    dragged[1, 1] = 75.0
    ok_drag, committed_drag = apply_canvas_drag_commit(
        {"corners": dragged.tolist(), "stateToken": current_token, "mountId": "m-ui", "commitSeq": 2},
        expected_token=current_token,
        working_shape=(h_work, w_work),
        state=at.session_state,
    )
    assert ok_drag is True
    assert committed_drag is not None

    at = at.run()
    assert len(at.exception) == 0, at.exception
    ver1 = int(at.session_state[SessionKeys.DRAFT_CORNERS_VERSION])
    assert ver1 == ver0 + 1
    x1_input = next(n for n in at.number_input if n.key == f"corner_1_x_v{ver1}")
    assert abs(float(x1_input.value) - float(w_work - 55)) <= 0.11
    assert get_pipeline(at.session_state).last_transformation is None

    # Collinear / tiny degenerate quad via invalid drag disables Apply button regardless of auto-reorder
    token_v1 = sync_canvas_state_token(committed_drag, state=at.session_state)
    crossed = np.array(
        [[100.0, 100.0], [105.0, 105.0], [110.0, 110.0], [112.0, 112.0]],
        dtype=np.float64,
    )
    ok_cross, _ = apply_canvas_drag_commit(
        {"corners": crossed.tolist(), "stateToken": token_v1, "mountId": "m-ui", "commitSeq": 3},
        expected_token=token_v1,
        working_shape=(h_work, w_work),
        state=at.session_state,
    )
    assert ok_cross is True
    at = at.run()
    assert len(at.exception) == 0, at.exception
    apply_btn_invalid = next(b for b in at.button if b.key == "manual_apply_btn")
    assert apply_btn_invalid.disabled is True

    # Reset button restores valid quadrilateral and enables Apply
    reset_btn = next(b for b in at.button if "Reset" in b.label)
    at = reset_btn.click().run()
    assert len(at.exception) == 0, at.exception
    apply_btn_valid = next(b for b in at.button if b.key == "manual_apply_btn")
    assert apply_btn_valid.disabled is False

    # Explicit Apply triggers perspective warp
    at = apply_btn_valid.click().run()
    assert len(at.exception) == 0, at.exception
    live_pipe = get_pipeline(at.session_state)
    assert live_pipe.manual_override is True
    assert live_pipe.last_transformation is not None
    assert live_pipe.last_scan_result is not None

    # Rotation controls still operate cleanly without mutating original full_res_bgr
    rot_cw = next((b for b in at.button if "90" in b.label and ("CW" in b.label or "Rotate" in b.label)), None)
    if rot_cw is not None:
        at = rot_cw.click().run()
        assert len(at.exception) == 0, at.exception
        assert get_pipeline(at.session_state).rotation_degrees == 90
        rot_0 = next((b for b in at.button if "0" in b.label and "90" not in b.label and "180" not in b.label and "270" not in b.label), None)
        if rot_0 is not None:
            at = rot_0.click().run()
            assert len(at.exception) == 0, at.exception
            assert get_pipeline(at.session_state).rotation_degrees == 0

    assert int(at.session_state[_CANVAS_DOC_GEN_KEY]) == doc_gen_0
    assert np.array_equal(frame.full_res_bgr, raw_before)
