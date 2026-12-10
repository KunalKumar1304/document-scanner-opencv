"""Focused unit tests for Phase 9 Step 1 session-state and pending-change logic."""

from __future__ import annotations

import copy
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from app.state import (
    SessionKeys,
    ensure_session_state,
    get_export_manager,
    get_pending_status_summary,
    get_pipeline,
    has_pending_corner_changes,
    has_pending_detection_changes,
    has_pending_enhancement_changes,
    has_pending_warp_changes,
    reset_active_document,
    reset_entire_session,
    set_draft_corners,
    sync_draft_corners_from_pipeline,
    try_prepare_upload_atomically,
)
from src.utils.config import load_config


class _SeekableUpload(io.BytesIO):
    """Minimal UploadedFile-like binary stream preserving name and stream position."""

    def __init__(self, data: bytes, *, name: str) -> None:
        super().__init__(data)
        self.name = name


def _make_synthetic_doc_png(width: int = 400, height: int = 520) -> bytes:
    """Build a crisp synthetic document PNG on a dark background via Pillow."""
    img = Image.new("RGB", (width, height), color=(25, 25, 25))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 70, width - 60, height - 70], fill=(242, 242, 242))
    for y in range(110, height - 100, 32):
        draw.line([(95, y), (width - 95, y)], fill=(30, 30, 30), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _prepare_valid_doc(state: dict, *, name: str = "doc.png") -> None:
    """Upload and prepare a valid synthetic document into state atomically."""
    upload = _SeekableUpload(_make_synthetic_doc_png(), name=name)
    res = try_prepare_upload_atomically(upload, state=state)
    assert res.prepared is True
    assert upload.tell() == 0


@pytest.mark.unit
def test_fresh_session_has_no_pending_changes():
    """Verify a newly initialized session reports zero pending changes."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)

    assert has_pending_detection_changes(state) is False
    assert has_pending_warp_changes(state) is False
    assert has_pending_enhancement_changes(state) is False
    assert has_pending_corner_changes(state) is False
    assert get_pending_status_summary(state) == {
        "detection": False,
        "warp": False,
        "enhancement": False,
        "corners": False,
    }


@pytest.mark.unit
def test_uploaded_document_with_default_options_has_no_pending_changes():
    """Uploading a document with unmodified defaults must not show pending changes."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)
    _prepare_valid_doc(state)

    assert has_pending_detection_changes(state) is False
    assert has_pending_warp_changes(state) is False
    assert has_pending_enhancement_changes(state) is False
    assert has_pending_corner_changes(state) is False
    assert get_pending_status_summary(state) == {
        "detection": False,
        "warp": False,
        "enhancement": False,
        "corners": False,
    }


@pytest.mark.unit
def test_modified_detection_and_warp_settings_before_first_operation():
    """Modifying options before the first detection or scan flags them as pending."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)
    _prepare_valid_doc(state)

    state[SessionKeys.PENDING_DETECTION_OPTIONS]["include_sobel"] = True
    assert has_pending_detection_changes(state) is True
    assert has_pending_warp_changes(state) is False

    state[SessionKeys.PENDING_WARP_OPTIONS]["output_aspect_ratio"] = "A4"
    assert has_pending_warp_changes(state) is True
    assert get_pending_status_summary(state) == {
        "detection": True,
        "warp": True,
        "enhancement": False,
        "corners": False,
    }


@pytest.mark.unit
def test_applied_settings_unchanged_then_modified_after_application():
    """Verify pending status clears on application and flags again on subsequent edits."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)
    _prepare_valid_doc(state)
    pipeline = get_pipeline(state)

    # Apply detection with modified option
    state[SessionKeys.PENDING_DETECTION_OPTIONS]["coordinate_mode"] = "pixel_center"
    assert has_pending_detection_changes(state) is True
    pipeline.detect_document(**state[SessionKeys.PENDING_DETECTION_OPTIONS])
    state[SessionKeys.APPLIED_DETECTION_OPTIONS] = copy.deepcopy(
        state[SessionKeys.PENDING_DETECTION_OPTIONS]
    )
    assert has_pending_detection_changes(state) is False

    # Modify detection after application
    state[SessionKeys.PENDING_DETECTION_OPTIONS]["include_sobel"] = True
    assert has_pending_detection_changes(state) is True

    # Apply warp + enhancement via scan()
    state[SessionKeys.PENDING_WARP_OPTIONS]["output_aspect_ratio"] = "letter"
    assert has_pending_warp_changes(state) is True
    enh_opts = copy.deepcopy(state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS])
    enh_mode = enh_opts.pop("mode")
    pipeline.scan(
        **state[SessionKeys.PENDING_WARP_OPTIONS],
        enhance=True,
        enhancement_mode=enh_mode,
        enhancement_kwargs=enh_opts,
    )
    state[SessionKeys.APPLIED_WARP_OPTIONS] = copy.deepcopy(
        state[SessionKeys.PENDING_WARP_OPTIONS]
    )
    state[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] = copy.deepcopy(
        state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]
    )
    assert has_pending_warp_changes(state) is False
    assert has_pending_enhancement_changes(state) is False

    # Modify warp and enhancement after application
    state[SessionKeys.PENDING_WARP_OPTIONS]["interpolation"] = "INTER_CUBIC"
    state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]["mode"] = "otsu"
    assert has_pending_warp_changes(state) is True
    assert has_pending_enhancement_changes(state) is True


@pytest.mark.unit
def test_enhancement_pending_status_when_transformation_exists_without_enhancement():
    """Verify enhancement pending logic when warped scan exists before first enhancement."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)
    _prepare_valid_doc(state)
    pipeline = get_pipeline(state)

    # Run warp with enhance=False so last_transformation exists but last_enhancement is None
    pipeline.scan(**state[SessionKeys.PENDING_WARP_OPTIONS], enhance=False)
    state[SessionKeys.APPLIED_WARP_OPTIONS] = copy.deepcopy(
        state[SessionKeys.PENDING_WARP_OPTIONS]
    )
    assert pipeline.last_transformation is not None
    assert pipeline.last_enhancement is None

    # Default enhancement options are not considered modified
    assert has_pending_enhancement_changes(state) is False

    # Modifying an enhancement control before first enhancement reports pending=True
    state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]["mode"] = "clahe"
    assert has_pending_enhancement_changes(state) is True

    # Applying enhancement clears pending enhancement status
    enh_opts = copy.deepcopy(state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS])
    enh_mode = enh_opts.pop("mode")
    pipeline.re_enhance(mode=enh_mode, **enh_opts)
    state[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] = copy.deepcopy(
        state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]
    )
    assert has_pending_enhancement_changes(state) is False


@pytest.mark.unit
def test_no_active_document_never_reports_pending_changes_even_with_custom_options():
    """With no active document, customized pending options must still report False."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)

    state[SessionKeys.PENDING_DETECTION_OPTIONS]["include_sobel"] = True
    state[SessionKeys.PENDING_WARP_OPTIONS]["output_aspect_ratio"] = "A4"
    state[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]["mode"] = "otsu"

    assert has_pending_detection_changes(state) is False
    assert has_pending_warp_changes(state) is False
    assert has_pending_enhancement_changes(state) is False
    assert has_pending_corner_changes(state) is False


@pytest.mark.unit
def test_corner_change_status_remains_unaffected():
    """Verify working-space draft corner comparison continues tracking edits accurately."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)
    _prepare_valid_doc(state)
    pipeline = get_pipeline(state)

    det = pipeline.detect_document()
    assert det.corners_working is not None

    synced = sync_draft_corners_from_pipeline(state=state)
    assert synced is not None
    assert has_pending_corner_changes(state) is False

    nudged = np.array(synced, dtype=np.float64, copy=True)
    nudged[0, 0] += 5.0
    set_draft_corners(nudged, state=state)
    assert has_pending_corner_changes(state) is True


@pytest.mark.unit
def test_atomic_upload_preserves_prior_pipeline_and_resets_work_cleanly():
    """Verify failed uploads preserve valid state and resets honor scope boundaries."""
    state: dict = {}
    ensure_session_state(load_config(validate=True), state=state)
    _prepare_valid_doc(state, name="first.png")

    valid_pipeline = get_pipeline(state)
    valid_sig = state[SessionKeys.UPLOAD_SIGNATURE]
    get_export_manager(state).add_page(np.full((80, 80, 3), 210, dtype=np.uint8), title="P1")

    corrupt_upload = _SeekableUpload(b"not-a-valid-image", name="corrupt.png")
    failed = try_prepare_upload_atomically(corrupt_upload, state=state)
    assert failed.prepared is False
    assert failed.error_message is not None
    assert corrupt_upload.tell() == 0
    assert get_pipeline(state) is valid_pipeline
    assert state[SessionKeys.UPLOAD_SIGNATURE] == valid_sig

    reset_active_document(state=state)
    assert get_pipeline(state).frame is None
    assert get_export_manager(state).page_count == 1

    reset_entire_session(state=state)
    assert get_export_manager(state).page_count == 0
    assert get_pending_status_summary(state) == {
        "detection": False,
        "warp": False,
        "enhancement": False,
        "corners": False,
    }


@pytest.mark.unit
def test_app_layer_contains_no_cv2_imports():
    """Verify frontend files under app/ do not import OpenCV directly."""
    app_root = Path(__file__).resolve().parents[2] / "app"
    for py_file in app_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "import cv2" not in text, f"Forbidden cv2 import in {py_file}"
        assert "from cv2" not in text, f"Forbidden cv2 import in {py_file}"
