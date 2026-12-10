"""Document Detection section view for the Document Scanner (Phase 9, Step 3)."""

from __future__ import annotations

import copy

import streamlit as st

from app.components import (
    render_detection_diagnostics,
    render_missing_prerequisite_guard,
    render_stage_gallery,
    resolve_registered_page,
)
from app.state import (
    SessionKeys,
    ensure_session_state,
    format_scanner_error,
    get_pipeline,
    has_pending_detection_changes,
    sync_draft_corners_from_pipeline,
)
from src.utils.exceptions import ScannerError

_COORDINATE_MODE_OPTIONS: tuple[str, ...] = ("origin", "pixel_center")


def render() -> None:
    """Render Section 3 (Document Detection): options, explicit detection, and stage previews."""
    st_map = ensure_session_state()
    pipeline = get_pipeline(st_map)

    st.title("Document Detection")
    st.caption(
        "Run classical edge, morphology, contour/Hough, and position-invariant candidate scoring."
    )

    if pipeline.frame is None:
        render_missing_prerequisite_guard(
            message="Upload a document image first before running document boundary detection.",
            target_page_key="upload",
            button_label="Go to Upload Document",
            button_key="detection_guard_upload",
            state=st_map,
        )
        return

    pending_det = st_map[SessionKeys.PENDING_DETECTION_OPTIONS]

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        include_sobel = st.checkbox(
            "Include Sobel gradient diagnostics",
            value=bool(pending_det.get("include_sobel", False)),
            key="det_widget_include_sobel",
            help="Computes Sobel Gx/Gy magnitude & orientation previews in PipelineArtifacts.",
        )
    with col_opt2:
        curr_mode = str(pending_det.get("coordinate_mode", "origin"))
        mode_idx = (
            _COORDINATE_MODE_OPTIONS.index(curr_mode)
            if curr_mode in _COORDINATE_MODE_OPTIONS
            else 0
        )
        coordinate_mode = st.selectbox(
            "Working-to-Full-Res Mapping Mode",
            options=list(_COORDINATE_MODE_OPTIONS),
            index=mode_idx,
            key="det_widget_coordinate_mode",
        )

    pending_det["include_sobel"] = bool(include_sobel)
    pending_det["coordinate_mode"] = str(coordinate_mode)

    if has_pending_detection_changes(st_map):
        st.info("Detection settings changed — click 'Detect Document' to apply.")

    if st.button("Detect Document", key="detection_run_btn", type="primary"):
        try:
            det_res = pipeline.detect_document(
                include_sobel=bool(pending_det["include_sobel"]),
                coordinate_mode=str(pending_det["coordinate_mode"]),
            )
            st_map[SessionKeys.APPLIED_DETECTION_OPTIONS] = copy.deepcopy(pending_det)
            st_map[SessionKeys.APPLIED_WARP_OPTIONS] = None
            st_map[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] = None
            st_map.pop("scan_single_export_prepared_payload", None)
            st_map.pop("enh_single_export_prepared_payload", None)
            st_map.pop("export_single_prepared_payload", None)
            sync_draft_corners_from_pipeline(state=st_map, bump_version=True)

            if det_res.success:
                st.success(f"Detection completed (confidence = {det_res.confidence:.2f}).")
            else:
                st.warning(
                    "Automatic detection did not find a confident quadrilateral; "
                    "10% inset fallback corners are ready for manual adjustment."
                )
        except ScannerError as exc:
            st.error(format_scanner_error(exc))

    st.divider()
    render_detection_diagnostics(
        pipeline.current_detection,
        working_bgr=pipeline.frame.working_bgr,
        manual_override=pipeline.manual_override,
    )

    st.subheader("Intermediate Pipeline Stages")
    render_stage_gallery(pipeline.last_artifacts)

    st.divider()
    c_scan, c_manual = st.columns(2)
    scan_page = resolve_registered_page("scan", state=st_map)
    manual_page = resolve_registered_page("manual_adjustment", state=st_map)
    with c_scan:
        if scan_page is not None and st.button(
            "Proceed to Scan Document",
            key="detection_go_scan",
            width="stretch",
        ):
            st.switch_page(scan_page)
    with c_manual:
        if manual_page is not None and st.button(
            "Adjust Corners Manually",
            key="detection_go_manual",
            width="stretch",
        ):
            st.switch_page(manual_page)


__all__ = ["render"]
