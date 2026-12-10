"""Streamlit application entry point for the Document Scanner (Phase 9, Step 1).

Configures the project root on ``sys.path`` before importing local packages,
loads and validates ``config.yaml``, initializes ``st.session_state``, renders the
global sidebar status and reset controls, and registers all eight planned
application sections via ``st.navigation`` and ``st.Page``.

Full interactive component and page views belong to subsequent approved steps.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.pages import (
    detection,
    enhancement,
    evaluation,
    export,
    home,
    manual_adjustment,
    scan,
    upload,
)
from app.state import (
    SessionKeys,
    ensure_session_state,
    format_scanner_error,
    get_export_manager,
    get_pending_status_summary,
    get_pipeline,
    reset_active_document,
    reset_entire_session,
)
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import ConfigurationError, ScannerError


@dataclass(frozen=True, slots=True)
class SectionSpec:
    """Metadata describing one of the eight planned application sections."""

    key: str
    title: str
    url_path: str
    icon: str
    summary: str
    default: bool = False


SECTION_SPECS: tuple[SectionSpec, ...] = (
    SectionSpec(
        key="home",
        title="Home",
        url_path="home",
        icon=":material/home:",
        summary="Application overview, workflow guide, and active session readiness.",
        default=True,
    ),
    SectionSpec(
        key="upload",
        title="Upload Document",
        url_path="upload",
        icon=":material/upload_file:",
        summary="EXIF-safe image upload, validation, and preprocessing inspection.",
    ),
    SectionSpec(
        key="detection",
        title="Document Detection",
        url_path="detection",
        icon=":material/document_scanner:",
        summary="Classical Sobel/Canny/morphology boundary detection and candidate scoring.",
    ),
    SectionSpec(
        key="scan",
        title="Scan Document",
        url_path="scan",
        icon=":material/crop:",
        summary="Full-resolution perspective rectification, rotation, and queue addition.",
    ),
    SectionSpec(
        key="enhancement",
        title="Enhancement",
        url_path="enhancement",
        icon=":material/tune:",
        summary="Classical tonal, CLAHE, adaptive thresholding, Otsu, and shadow filters.",
    ),
    SectionSpec(
        key="manual_adjustment",
        title="Manual Adjustment",
        url_path="manual-adjustment",
        icon=":material/edit_square:",
        summary="Working-resolution 4-corner editing, live geometric validation, and reset.",
    ),
    SectionSpec(
        key="export",
        title="Export",
        url_path="export",
        icon=":material/download:",
        summary="Browser downloads for PNG, JPEG, single-page PDF, and multi-page PDF.",
    ),
    SectionSpec(
        key="evaluation",
        title="Evaluation",
        url_path="evaluation",
        icon=":material/analytics:",
        summary="Pipeline stage timings, geometric diagnostics, and environment metrics.",
    ),
)


def _clear_cached_export_payloads(*, include_batch: bool) -> None:
    """Clear prepared download caches and per-page UI sync markers on reset."""
    for key in (
        "scan_single_export_prepared_payload",
        "enh_single_export_prepared_payload",
        "export_single_prepared_payload",
        "_scan_last_scan_sig",
        "_enh_last_scan_sig",
        "_export_last_scan_sig",
        "_enh_last_synced_mode",
    ):
        st.session_state.pop(key, None)
    if include_batch:
        st.session_state.pop("batch_export_prepared_batch_payload", None)


def _describe_detection_status() -> str:
    """Return a concise human-readable detection status label for the sidebar."""
    pipeline = get_pipeline()
    det = pipeline.current_detection
    if det is None:
        return "Not run"
    if pipeline.manual_override:
        return f"Manual override ({det.confidence:.2f})"
    if det.fallback_used:
        return "Fallback (10% inset)"
    if det.is_confident and not det.needs_manual_review:
        return f"Confident ({det.confidence:.2f})"
    return f"Needs review ({det.confidence:.2f})"


def _render_sidebar_status(config: dict[str, Any]) -> None:
    """Render persistent global application status and reset controls in the sidebar."""
    pipeline = get_pipeline()
    export_mgr = get_export_manager()
    pending = get_pending_status_summary()

    app_title = str(get_config_value(config, "application.title", "Document Scanner"))
    version = str(get_config_value(config, "project.version", "0.1.0"))

    with st.sidebar:
        st.subheader(app_title)
        st.caption(f"Classical CV Pipeline • v{version}")
        st.divider()

        st.markdown("**Session Status**")
        frame = pipeline.frame
        if frame is not None:
            meta = frame.metadata
            st.text(f"Document: {meta.source_name}")
            st.text(f"Full Res: {meta.width} x {meta.height} px")
            h_work, w_work = frame.working_shape
            st.text(f"Working: {w_work} x {h_work} px")
        else:
            st.text("Document: None loaded")

        st.text(f"Detection: {_describe_detection_status()}")

        last_t = pipeline.last_transformation
        if last_t is not None:
            out_w, out_h = last_t.output_size
            st.text(f"Scan: {out_w} x {out_h} px ({pipeline.rotation_degrees}°)")
        else:
            st.text("Scan: Not generated")

        last_enh = pipeline.last_enhancement
        if last_enh is not None:
            st.text(f"Enhancement: {last_enh.mode}")
        else:
            st.text("Enhancement: None")

        st.text(f"Export Queue: {export_mgr.page_count} / {export_mgr.max_pages} pages")

        dirty_stages = [name for name, is_dirty in pending.items() if is_dirty]
        if dirty_stages:
            st.info(f"Pending changes: {', '.join(dirty_stages)}")

        upload_err = st.session_state.get(SessionKeys.LAST_UPLOAD_ERROR)
        if upload_err:
            st.error(upload_err)

        st.divider()
        col_clear, col_reset = st.columns(2)
        with col_clear:
            if st.button("Clear Doc", key="sidebar_clear_doc", use_container_width=True):
                reset_active_document()
                _clear_cached_export_payloads(include_batch=False)
                st.rerun()
        with col_reset:
            if st.button("Reset All", key="sidebar_reset_all", use_container_width=True):
                reset_entire_session()
                _clear_cached_export_payloads(include_batch=True)
                st.rerun()


def _make_section_placeholder(spec: SectionSpec) -> Callable[[], None]:
    """Create a Step 1 section shell view preserving page routing until Steps 3-5."""

    def _render_section() -> None:
        pipeline = get_pipeline()
        export_mgr = get_export_manager()
        st.title(spec.title)
        st.caption(spec.summary)
        st.info(
            "Step 1 shell active: navigation and session-state infrastructure are initialized. "
            "Interactive controls for this section will be implemented in subsequent steps."
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            doc_label = pipeline.frame.metadata.source_name if pipeline.frame is not None else "None"
            st.metric("Active Document", doc_label)
        with col2:
            st.metric("Detection State", _describe_detection_status())
        with col3:
            st.metric("Queued Export Pages", f"{export_mgr.page_count} / {export_mgr.max_pages}")

    _render_section.__name__ = f"render_{spec.key}_shell"
    return _render_section


_IMPLEMENTED_PAGE_RENDERERS: dict[str, Callable[[], None]] = {
    "home": home.render,
    "upload": upload.render,
    "detection": detection.render,
    "scan": scan.render,
    "enhancement": enhancement.render,
    "manual_adjustment": manual_adjustment.render,
    "export": export.render,
    "evaluation": evaluation.render,
}


def build_navigation_pages() -> tuple[list[Any], dict[str, Any]]:
    """Build all eight ``st.Page`` entries and return ``(ordered_pages, page_map)``."""
    ordered_pages: list[Any] = []
    page_map: dict[str, Any] = {}
    for spec in SECTION_SPECS:
        renderer = _IMPLEMENTED_PAGE_RENDERERS.get(spec.key) or _make_section_placeholder(spec)
        page = st.Page(
            renderer,
            title=spec.title,
            icon=spec.icon,
            url_path=spec.url_path,
            default=spec.default,
        )
        ordered_pages.append(page)
        page_map[spec.key] = page
    return ordered_pages, page_map


def main() -> None:
    """Initialize configuration, session state, sidebar status, and page navigation."""
    try:
        config = load_config(validate=True)
    except ConfigurationError as exc:
        st.set_page_config(page_title="Document Scanner", layout="wide")
        st.error(format_scanner_error(exc))
        st.stop()
        return

    page_title = str(get_config_value(config, "application.title", "Document Scanner"))
    st.set_page_config(
        page_title=page_title,
        page_icon=":material/document_scanner:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    try:
        ensure_session_state(config)
    except ScannerError as exc:
        st.error(format_scanner_error(exc))
        st.stop()
        return

    _render_sidebar_status(config)

    ordered_pages, page_map = build_navigation_pages()
    st.session_state[SessionKeys.PAGE_OBJECTS] = page_map

    active_page = st.navigation(ordered_pages, position="sidebar")
    active_page.run()


if __name__ == "__main__":
    main()
