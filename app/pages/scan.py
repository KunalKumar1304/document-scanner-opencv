"""Scan Document section view for the Document Scanner (Phase 9, Step 3)."""

from __future__ import annotations

import copy
from pathlib import Path

import streamlit as st

from app.components import (
    render_add_to_queue_button,
    render_image_comparison,
    render_missing_prerequisite_guard,
    render_single_export_controls,
    resolve_registered_page,
)
from app.state import (
    SessionKeys,
    ensure_session_state,
    format_scanner_error,
    get_pipeline,
    has_pending_warp_changes,
    sync_draft_corners_from_pipeline,
)
from src.utils.exceptions import ScannerError

_ASPECT_OPTIONS: tuple[str, ...] = ("auto", "A4", "letter")
_ORIENT_OPTIONS: tuple[str, ...] = ("auto", "portrait", "landscape")
_INTERP_OPTIONS: tuple[str, ...] = ("INTER_LINEAR", "INTER_CUBIC")
_BORDER_OPTIONS: tuple[str, ...] = (
    "BORDER_REPLICATE",
    "BORDER_CONSTANT",
    "BORDER_REFLECT",
    "BORDER_REFLECT_101",
)
_COORD_OPTIONS: tuple[str, ...] = ("origin", "pixel_center")
_SCAN_EXPORT_CACHE_KEY = "scan_single_export_prepared_payload"


def _select_index(options: tuple[str, ...], value: str, default: int = 0) -> int:
    """Return index of value in options, falling back safely to default."""
    return options.index(value) if value in options else default


def render() -> None:
    """Render Section 4 (Scan Document): perspective rectification, rotation, and export handoff."""
    st_map = ensure_session_state()
    pipeline = get_pipeline(st_map)

    st.title("Scan Document")
    st.caption(
        "Apply full-resolution perspective transformation, lossless 90° rotation, and queue handoff."
    )

    if pipeline.frame is None:
        render_missing_prerequisite_guard(
            message="Upload a document image first before scanning.",
            target_page_key="upload",
            button_label="Go to Upload Document",
            button_key="scan_guard_upload",
            state=st_map,
        )
        return

    pending_warp = st_map[SessionKeys.PENDING_WARP_OPTIONS]
    det = pipeline.current_detection
    is_manual = bool(
        pipeline.manual_override and det is not None and det.corners_working is not None
    )

    if is_manual:
        active_manual_policy = (
            pipeline.last_transformation.orientation_policy
            if pipeline.last_transformation is not None
            else "preserve"
        )
        st.info(
            "Manual corner override is active: orientation is controlled by Manual Adjustment "
            "(P0 → Output TL). Scan Document's orientation policy and fallback controls are disabled "
            "while manual corners remain active."
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        aspect_val = st.selectbox(
            "Output Aspect Ratio",
            options=list(_ASPECT_OPTIONS),
            index=_select_index(
                _ASPECT_OPTIONS, str(pending_warp.get("output_aspect_ratio", "auto"))
            ),
            key="scan_widget_aspect_ratio",
        )
    with c2:
        if is_manual:
            st.selectbox(
                "Orientation Policy (Manual Override)",
                options=[active_manual_policy],
                index=0,
                disabled=True,
                key="scan_widget_orientation_policy_disabled",
            )
        else:
            orient_val = st.selectbox(
                "Orientation Policy",
                options=list(_ORIENT_OPTIONS),
                index=_select_index(
                    _ORIENT_OPTIONS, str(pending_warp.get("orientation_policy", "auto"))
                ),
                key="scan_widget_orientation_policy",
            )
            pending_warp["orientation_policy"] = str(orient_val)
    with c3:
        interp_val = st.selectbox(
            "Interpolation",
            options=list(_INTERP_OPTIONS),
            index=_select_index(
                _INTERP_OPTIONS, str(pending_warp.get("interpolation", "INTER_LINEAR"))
            ),
            key="scan_widget_interpolation",
        )

    c4, c5, c6 = st.columns(3)
    with c4:
        border_val = st.selectbox(
            "Border Mode",
            options=list(_BORDER_OPTIONS),
            index=_select_index(
                _BORDER_OPTIONS, str(pending_warp.get("border_mode", "BORDER_REPLICATE"))
            ),
            key="scan_widget_border_mode",
        )
    with c5:
        coord_val = st.selectbox(
            "Coordinate Mode",
            options=list(_COORD_OPTIONS),
            index=_select_index(
                _COORD_OPTIONS, str(pending_warp.get("coordinate_mode", "origin"))
            ),
            key="scan_widget_coordinate_mode",
        )
    with c6:
        st.write("")
        if is_manual:
            st.checkbox(
                "Allow 10% inset fallback",
                value=False,
                disabled=True,
                key="scan_widget_allow_fallback_disabled",
            )
        else:
            fallback_val = st.checkbox(
                "Allow 10% inset fallback",
                value=bool(pending_warp.get("allow_fallback_quad", False)),
                key="scan_widget_allow_fallback",
                help="If automatic detection fails, warp using the 10% inset fallback rectangle.",
            )
            pending_warp["allow_fallback_quad"] = bool(fallback_val)

    pending_warp["output_aspect_ratio"] = str(aspect_val)
    pending_warp["interpolation"] = str(interp_val)
    pending_warp["border_mode"] = str(border_val)
    pending_warp["coordinate_mode"] = str(coord_val)

    if has_pending_warp_changes(st_map):
        st.info("Scan settings changed — click 'Scan Document' to apply.")

    # Explicit processing controls: Scan Document and lossless 90-degree rotations
    act_col, r90_col, r270_col, r180_col, r0_col = st.columns([2, 1, 1, 1, 1])
    with act_col:
        scan_clicked = st.button(
            "Scan Document",
            key="scan_run_btn",
            type="primary",
            width="stretch",
        )
    rot_disabled = pipeline.last_transformation is None
    with r90_col:
        rot_cw_clicked = st.button(
            "Rotate 90° CW",
            key="scan_rot_90_cw",
            disabled=rot_disabled,
            width="stretch",
        )
    with r270_col:
        rot_ccw_clicked = st.button(
            "Rotate 90° CCW",
            key="scan_rot_90_ccw",
            disabled=rot_disabled,
            width="stretch",
        )
    with r180_col:
        rot_180_clicked = st.button(
            "Rotate 180°",
            key="scan_rot_180",
            disabled=rot_disabled,
            width="stretch",
        )
    with r0_col:
        rot_0_clicked = st.button(
            "Reset 0°",
            key="scan_rot_0",
            disabled=rot_disabled,
            width="stretch",
        )

    if scan_clicked:
        try:
            if is_manual:
                assert det is not None and det.corners_working is not None
                pipeline.recalculate_from_corners(
                    det.corners_working,
                    coordinate_space="working",
                    coordinate_mode=str(pending_warp["coordinate_mode"]),
                    auto_reorder=False,
                    orientation_policy=None,
                    rotation_degrees=None,
                    output_aspect_ratio=str(pending_warp["output_aspect_ratio"]),
                    interpolation=str(pending_warp["interpolation"]),
                    border_mode=str(pending_warp["border_mode"]),
                    enhance=True,
                )
                actual_policy = (
                    pipeline.last_transformation.orientation_policy
                    if pipeline.last_transformation is not None
                    else "preserve"
                )
                pending_warp["orientation_policy"] = actual_policy
                pending_warp["allow_fallback_quad"] = False
                st_map[SessionKeys.APPLIED_WARP_OPTIONS] = copy.deepcopy(pending_warp)
            else:
                pipeline.scan(
                    output_aspect_ratio=str(pending_warp["output_aspect_ratio"]),
                    orientation_policy=str(pending_warp["orientation_policy"]),
                    interpolation=str(pending_warp["interpolation"]),
                    border_mode=str(pending_warp["border_mode"]),
                    coordinate_mode=str(pending_warp["coordinate_mode"]),
                    allow_fallback_quad=bool(pending_warp["allow_fallback_quad"]),
                    rotation_degrees=pipeline.rotation_degrees,
                    enhance=True,
                )
                st_map[SessionKeys.APPLIED_WARP_OPTIONS] = copy.deepcopy(pending_warp)

            st_map.pop(_SCAN_EXPORT_CACHE_KEY, None)
            st_map.pop("enh_single_export_prepared_payload", None)
            st_map.pop("export_single_prepared_payload", None)
            sync_draft_corners_from_pipeline(state=st_map, bump_version=True)
        except ScannerError as exc:
            st.error(format_scanner_error(exc))

    rot_action: tuple[int, bool] | None = None
    if rot_cw_clicked:
        rot_action = (90, True)
    elif rot_ccw_clicked:
        rot_action = (-90, True)
    elif rot_180_clicked:
        rot_action = (180, True)
    elif rot_0_clicked:
        rot_action = (0, False)

    if rot_action is not None:
        deg, is_relative = rot_action
        try:
            pipeline.rotate(deg, relative=is_relative, enhance=True)
            st_map.pop(_SCAN_EXPORT_CACHE_KEY, None)
            st_map.pop("enh_single_export_prepared_payload", None)
            st_map.pop("export_single_prepared_payload", None)
        except ScannerError as exc:
            st.error(format_scanner_error(exc))

    # Always read latest state from pipeline after action buttons
    latest_scan = pipeline.last_scan_result
    latest_transform = pipeline.last_transformation

    st.divider()
    if latest_scan is None:
        st.info("Click 'Scan Document' to rectify the document at full resolution.")
        return

    if latest_scan.warped_image is None or latest_transform is None:
        st.warning(
            "Automatic detection did not produce a confident document boundary and fallback "
            "warping is disabled. Adjust the corners in Manual Adjustment or enable 'Allow 10% "
            "inset fallback'."
        )
        manual_page = resolve_registered_page("manual_adjustment", state=st_map)
        if manual_page is not None and st.button(
            "Open Manual Adjustment",
            key="scan_fallback_go_manual",
        ):
            st.switch_page(manual_page)
        return

    out_w, out_h = latest_scan.output_size or (
        int(latest_scan.warped_image.shape[1]),
        int(latest_scan.warped_image.shape[0]),
    )
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Output Size", f"{out_w} x {out_h} px")
    with m2:
        st.metric("Rotation", f"{latest_scan.rotation_degrees}°")
    with m3:
        st.metric("Reprojection Err", f"{latest_transform.reprojection_error_px:.4f} px")
    with m4:
        st.metric(
            "Mode",
            "Manual Override" if latest_scan.manual_override else latest_transform.output_orientation.title(),
        )

    render_image_comparison(
        pipeline.frame.working_bgr,
        latest_scan.final_image,
        left_caption="Source (Working Frame)",
        right_caption=f"Scanned Output ({latest_scan.rotation_degrees}°)",
    )

    exportable_scan = latest_scan if latest_scan.final_image is not None else None
    if exportable_scan is None:
        st_map.pop("_scan_last_scan_sig", None)
        st_map.pop(_SCAN_EXPORT_CACHE_KEY, None)
    else:
        curr_sig = (id(exportable_scan), id(exportable_scan.final_image))
        if st_map.get("_scan_last_scan_sig") != curr_sig:
            st_map["_scan_last_scan_sig"] = curr_sig
            st_map.pop(_SCAN_EXPORT_CACHE_KEY, None)
    source_stem = Path(pipeline.frame.metadata.source_name).stem or "scan"

    st.subheader("Export & Queue Handoff")
    render_add_to_queue_button(
        exportable_scan,
        default_title=pipeline.frame.metadata.source_name,
        key_prefix="scan_queue",
        state=st_map,
    )
    render_single_export_controls(
        exportable_scan,
        default_stem=source_stem,
        key_prefix="scan_single_export",
        state=st_map,
    )

    st.divider()
    n1, n2, n3 = st.columns(3)
    enh_page = resolve_registered_page("enhancement", state=st_map)
    manual_page = resolve_registered_page("manual_adjustment", state=st_map)
    export_page = resolve_registered_page("export", state=st_map)
    with n1:
        if enh_page is not None and st.button(
            "Tune Enhancement", key="scan_go_enhancement", width="stretch"
        ):
            st.switch_page(enh_page)
    with n2:
        if manual_page is not None and st.button(
            "Manual Corner Adjustment", key="scan_go_manual", width="stretch"
        ):
            st.switch_page(manual_page)
    with n3:
        if export_page is not None and st.button(
            "Open Export & Batch Queue", key="scan_go_export", width="stretch"
        ):
            st.switch_page(export_page)


__all__ = ["render"]
