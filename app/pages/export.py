"""Export section view for the Document Scanner (Phase 9, Step 5)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.components import (
    render_add_to_queue_button,
    render_missing_prerequisite_guard,
    render_multipage_queue_controls,
    render_single_export_controls,
    resolve_registered_page,
    to_display_image,
)
from app.components.export_controls import _SINGLE_EXPORT_CACHE_SUFFIX
from app.state import (
    ensure_session_state,
    format_scanner_error,
    get_export_manager,
    get_pipeline,
)
from src.utils.exceptions import ScannerError

_EXPORT_SINGLE_PREFIX = "export_single"
_LAST_SCAN_SIG_KEY = "_export_last_scan_sig"


def render() -> None:
    """Render Section 7 (Export): single-page browser downloads and multi-page PDF queue."""
    st_map = ensure_session_state()
    pipeline = get_pipeline(st_map)
    export_mgr = get_export_manager(st_map)

    st.title("Export")
    st.caption(
        "Download the active scan as PNG, JPEG, or single-page PDF, or assemble and download "
        "a multi-page PDF from the persistent document queue."
    )

    latest_scan = pipeline.last_scan_result
    exportable_scan = (
        latest_scan
        if latest_scan is not None and latest_scan.final_image is not None
        else None
    )

    if exportable_scan is None and export_mgr.is_empty:
        st_map.pop(_LAST_SCAN_SIG_KEY, None)
        st_map.pop(f"{_EXPORT_SINGLE_PREFIX}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)
        st_map.pop("batch_export_prepared_batch_payload", None)
        if pipeline.frame is None:
            render_missing_prerequisite_guard(
                message=(
                    "No scanned document or queued export pages are available yet. "
                    "Upload and scan a document first."
                ),
                target_page_key="upload",
                button_label="Go to Upload Document",
                button_key="export_guard_upload",
                state=st_map,
            )
        else:
            render_missing_prerequisite_guard(
                message=(
                    "The active document has not been scanned yet and the export queue is empty. "
                    "Run Scan Document (or Manual Adjustment) first."
                ),
                target_page_key="scan",
                button_label="Go to Scan Document",
                button_key="export_guard_scan",
                state=st_map,
            )
        return

    st.subheader("Active Scan Export (Single Page)")
    if exportable_scan is None:
        st_map.pop(_LAST_SCAN_SIG_KEY, None)
        st_map.pop(f"{_EXPORT_SINGLE_PREFIX}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)
        st.info(
            "No active scanned output is loaded right now, but your previously queued pages "
            "below remain ready for multi-page PDF export."
        )
        c_up, c_scan = st.columns(2)
        up_page = resolve_registered_page("upload", state=st_map)
        scan_page = resolve_registered_page("scan", state=st_map)
        with c_up:
            if up_page is not None and st.button(
                "Upload New Document", key="export_no_scan_upload", width="stretch"
            ):
                st.switch_page(up_page)
        with c_scan:
            if pipeline.frame is not None and scan_page is not None and st.button(
                "Go to Scan Document", key="export_no_scan_scan", width="stretch"
            ):
                st.switch_page(scan_page)
    else:
        # Invalidate cached single-export payload if another page generated a new ScanResult
        curr_sig = (id(exportable_scan), id(exportable_scan.final_image))
        if st_map.get(_LAST_SCAN_SIG_KEY) != curr_sig:
            st_map[_LAST_SCAN_SIG_KEY] = curr_sig
            st_map.pop(f"{_EXPORT_SINGLE_PREFIX}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)

        source_name = (
            pipeline.frame.metadata.source_name
            if pipeline.frame is not None
            else (exportable_scan.metadata.source_name or "scan")
        )
        source_stem = Path(source_name).stem or "scan"
        final_img = exportable_scan.final_image
        out_w = int(final_img.shape[1])
        out_h = int(final_img.shape[0])
        enh_mode = (
            exportable_scan.enhancement.mode
            if exportable_scan.enhancement is not None
            else "raw"
        )

        col_prev, col_ctrl = st.columns([1, 2])
        with col_prev:
            try:
                st.image(
                    to_display_image(final_img),
                    caption=f"{source_name} ({out_w} x {out_h} px, {exportable_scan.rotation_degrees}°, {enh_mode})",
                    width="stretch",
                )
            except ScannerError as exc:
                st.error(format_scanner_error(exc))
        with col_ctrl:
            render_add_to_queue_button(
                exportable_scan,
                default_title=source_name,
                key_prefix="export_queue",
                state=st_map,
            )
            render_single_export_controls(
                exportable_scan,
                default_stem=source_stem,
                key_prefix=_EXPORT_SINGLE_PREFIX,
                state=st_map,
            )

    st.divider()
    st.subheader("Multi-Page Document Queue & Combined PDF")
    render_multipage_queue_controls(key_prefix="batch_export", state=st_map)

    st.divider()
    n1, n2, n3 = st.columns(3)
    scan_page = resolve_registered_page("scan", state=st_map)
    enh_page = resolve_registered_page("enhancement", state=st_map)
    manual_page = resolve_registered_page("manual_adjustment", state=st_map)
    with n1:
        if scan_page is not None and st.button(
            "Back to Scan Document", key="export_go_scan", width="stretch"
        ):
            st.switch_page(scan_page)
    with n2:
        if enh_page is not None and st.button(
            "Tune Enhancement", key="export_go_enhancement", width="stretch"
        ):
            st.switch_page(enh_page)
    with n3:
        if manual_page is not None and st.button(
            "Manual Corner Adjustment", key="export_go_manual", width="stretch"
        ):
            st.switch_page(manual_page)


__all__ = ["render"]
