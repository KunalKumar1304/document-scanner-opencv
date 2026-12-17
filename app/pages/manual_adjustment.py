"""Manual Adjustment section view for the Document Scanner (Phase 9, Step 5)."""

from __future__ import annotations

import copy

import streamlit as st

from app.components import (
    render_corner_editor,
    render_image_comparison,
    render_missing_prerequisite_guard,
    resolve_registered_page,
)
from app.components.export_controls import _SINGLE_EXPORT_CACHE_SUFFIX
from app.state import (
    SessionKeys,
    ensure_session_state,
    format_scanner_error,
    get_config,
    get_pipeline,
    has_pending_corner_changes,
    has_pending_warp_changes,
    sync_draft_corners_from_pipeline,
)
from src.utils.exceptions import ScannerError

_ASPECT_OPTIONS: tuple[str, ...] = ("auto", "A4", "letter")
_INTERP_OPTIONS: tuple[str, ...] = ("INTER_LINEAR", "INTER_CUBIC")
_BORDER_OPTIONS: tuple[str, ...] = (
    "BORDER_REPLICATE",
    "BORDER_CONSTANT",
    "BORDER_REFLECT",
    "BORDER_REFLECT_101",
)
_COORD_OPTIONS: tuple[str, ...] = ("origin", "pixel_center")
_VALID_RESET_POLICIES: frozenset[str] = frozenset({"auto", "portrait", "landscape"})
_EXPORT_PREFIXES: tuple[str, ...] = (
    "scan_single_export",
    "enh_single_export",
    "export_single",
)
_MANUAL_NOTICE_KEY = "_manual_adj_notice"


def _select_index(options: tuple[str, ...], value: str, default: int = 0) -> int:
    """Return index of value in options, falling back safely to default."""
    return options.index(value) if value in options else default


def _invalidate_single_export_caches(st_map: dict | object) -> None:
    """Clear single-export download payload caches across all scanner pages."""
    for prefix in _EXPORT_PREFIXES:
        st_map.pop(f"{prefix}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)


def render() -> None:
    """Render Section 6 (Manual Adjustment): corner editor, validation, warp, rotation, and reset."""
    st_map = ensure_session_state()
    cfg = get_config(st_map)
    pipeline = get_pipeline(st_map)

    st.title("Manual Adjustment")
    st.caption(
        "Refine P0–P3 document corners in working resolution, validate geometry, "
        "and recalculate full-resolution perspective rectification."
    )

    if pipeline.frame is None:
        render_missing_prerequisite_guard(
            message="Upload a document image first before adjusting document corners.",
            target_page_key="upload",
            button_label="Go to Upload Document",
            button_key="manual_guard_upload",
            state=st_map,
        )
        return

    notice = st_map.pop(_MANUAL_NOTICE_KEY, None)
    if isinstance(notice, tuple) and len(notice) == 2:
        level, text = notice
        if level == "success":
            st.success(text)
        elif level == "info":
            st.info(text)

    def _render_rectification_and_actions(editor_state: Any) -> None:
        st.markdown("**Rectification & Actions**")
        pending_warp = st_map[SessionKeys.PENDING_WARP_OPTIONS]
        w1, w2 = st.columns(2)
        with w1:
            pending_warp["output_aspect_ratio"] = str(
                st.selectbox(
                    "Output Aspect Ratio",
                    options=list(_ASPECT_OPTIONS),
                    index=_select_index(
                        _ASPECT_OPTIONS, str(pending_warp.get("output_aspect_ratio", "auto"))
                    ),
                    key="manual_widget_aspect_ratio",
                )
            )
            pending_warp["border_mode"] = str(
                st.selectbox(
                    "Border Mode",
                    options=list(_BORDER_OPTIONS),
                    index=_select_index(
                        _BORDER_OPTIONS, str(pending_warp.get("border_mode", "BORDER_REPLICATE"))
                    ),
                    key="manual_widget_border_mode",
                )
            )
        with w2:
            pending_warp["interpolation"] = str(
                st.selectbox(
                    "Interpolation",
                    options=list(_INTERP_OPTIONS),
                    index=_select_index(
                        _INTERP_OPTIONS, str(pending_warp.get("interpolation", "INTER_LINEAR"))
                    ),
                    key="manual_widget_interpolation",
                )
            )
            pending_warp["coordinate_mode"] = str(
                st.selectbox(
                    "Coordinate Mode",
                    options=list(_COORD_OPTIONS),
                    index=_select_index(
                        _COORD_OPTIONS, str(pending_warp.get("coordinate_mode", "origin"))
                    ),
                    key="manual_widget_coordinate_mode",
                )
            )

        if has_pending_corner_changes(st_map) or has_pending_warp_changes(st_map):
            st.info(
                "Pending corner or rectification changes detected — click "
                "'Apply Corners & Recalculate' to update the scan."
            )

        apply_clicked = st.button(
            "Apply Corners & Recalculate",
            key="manual_apply_btn",
            type="primary",
            disabled=not editor_state.validation.is_valid,
            width="stretch",
        )
        r_auto, r_inset = st.columns(2)
        with r_auto:
            reset_auto_clicked = st.button(
                "Reset to Auto Corners",
                key="manual_reset_auto_btn",
                width="stretch",
            )
        with r_inset:
            reset_inset_clicked = st.button(
                "Reset to 10% Inset",
                key="manual_reset_inset_btn",
                width="stretch",
            )

        if apply_clicked:
            try:
                pipeline.recalculate_from_corners(
                    editor_state.corners_working,
                    coordinate_space="working",
                    coordinate_mode=str(pending_warp["coordinate_mode"]),
                    auto_reorder=bool(editor_state.auto_reorder),
                    orientation_policy=editor_state.orientation_policy,
                    rotation_degrees=None,
                    output_aspect_ratio=str(pending_warp["output_aspect_ratio"]),
                    interpolation=str(pending_warp["interpolation"]),
                    border_mode=str(pending_warp["border_mode"]),
                    enhance=True,
                )
                actual_policy = (
                    pipeline.last_transformation.orientation_policy
                    if pipeline.last_transformation is not None
                    else str(editor_state.orientation_policy or "preserve")
                )
                pending_warp["orientation_policy"] = actual_policy
                pending_warp["allow_fallback_quad"] = False
                st_map[SessionKeys.APPLIED_WARP_OPTIONS] = copy.deepcopy(pending_warp)
                sync_draft_corners_from_pipeline(state=st_map, bump_version=True)
                _invalidate_single_export_caches(st_map)
                st_map[_MANUAL_NOTICE_KEY] = (
                    "success",
                    "Applied manual corners and updated full-resolution scan.",
                )
                st.rerun()
            except ScannerError as exc:
                st.error(format_scanner_error(exc))

        if reset_auto_clicked or reset_inset_clicked:
            to_inset = bool(reset_inset_clicked)
            eff_reset_policy = (
                str(editor_state.orientation_policy)
                if editor_state.orientation_policy in _VALID_RESET_POLICIES
                else "auto"
            )
            try:
                reset_res = pipeline.reset_corners(
                    to_inset=to_inset,
                    recalculate=True,
                    rotation_degrees=0,
                    coordinate_mode=str(pending_warp["coordinate_mode"]),
                    output_aspect_ratio=str(pending_warp["output_aspect_ratio"]),
                    orientation_policy=eff_reset_policy,
                    interpolation=str(pending_warp["interpolation"]),
                    border_mode=str(pending_warp["border_mode"]),
                    enhance=True,
                )
                actual_policy = (
                    pipeline.last_transformation.orientation_policy
                    if pipeline.last_transformation is not None
                    else eff_reset_policy
                )
                pending_warp["orientation_policy"] = actual_policy
                pending_warp["allow_fallback_quad"] = bool(reset_res.detection.fallback_used)
                st_map[SessionKeys.APPLIED_WARP_OPTIONS] = copy.deepcopy(pending_warp)
                sync_draft_corners_from_pipeline(state=st_map, bump_version=True)
                _invalidate_single_export_caches(st_map)
                if reset_res.detection.fallback_used:
                    st_map[_MANUAL_NOTICE_KEY] = (
                        "info",
                        "Corners reset to 10% inset rectangle and rectified.",
                    )
                else:
                    st_map[_MANUAL_NOTICE_KEY] = (
                        "success",
                        "Corners reset to automatic detection and rectified.",
                    )
                st.rerun()
            except ScannerError as exc:
                st.error(format_scanner_error(exc))

        rot_disabled = pipeline.last_transformation is None
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            rot_cw_clicked = st.button(
                "Rotate 90° CW",
                key="manual_rot_90_cw",
                disabled=rot_disabled,
                width="stretch",
            )
        with r2:
            rot_ccw_clicked = st.button(
                "Rotate 90° CCW",
                key="manual_rot_90_ccw",
                disabled=rot_disabled,
                width="stretch",
            )
        with r3:
            rot_180_clicked = st.button(
                "Rotate 180°",
                key="manual_rot_180",
                disabled=rot_disabled,
                width="stretch",
            )
        with r4:
            rot_0_clicked = st.button(
                "Reset 0°",
                key="manual_rot_0",
                disabled=rot_disabled,
                width="stretch",
            )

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
                _invalidate_single_export_caches(st_map)
            except ScannerError as exc:
                st.error(format_scanner_error(exc))

    render_corner_editor(
        pipeline.frame,
        pipeline,
        config=cfg,
        state=st_map,
        extra_controls_renderer=_render_rectification_and_actions,
    )

    for warn in pipeline.last_validation_warnings:
        st.warning(warn)

    latest_scan = pipeline.last_scan_result
    latest_transform = pipeline.last_transformation

    st.divider()
    if latest_scan is None or latest_scan.warped_image is None or latest_transform is None:
        st.info(
            "Adjust the corners above and click 'Apply Corners & Recalculate' to preview "
            "the rectified document."
        )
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
            "Corner State",
            "Manual Override" if latest_scan.manual_override else "Automatic / Reset",
        )

    render_image_comparison(
        pipeline.frame.working_bgr,
        latest_scan.final_image,
        left_caption="Source (Working Frame)",
        right_caption=f"Rectified Output ({latest_scan.rotation_degrees}°)",
    )

    st.divider()
    n1, n2, n3 = st.columns(3)
    scan_page = resolve_registered_page("scan", state=st_map)
    enh_page = resolve_registered_page("enhancement", state=st_map)
    export_page = resolve_registered_page("export", state=st_map)
    with n1:
        if scan_page is not None and st.button(
            "Back to Scan Document", key="manual_go_scan", width="stretch"
        ):
            st.switch_page(scan_page)
    with n2:
        if enh_page is not None and st.button(
            "Tune Enhancement", key="manual_go_enhancement", width="stretch"
        ):
            st.switch_page(enh_page)
    with n3:
        if export_page is not None and st.button(
            "Open Export & Batch Queue", key="manual_go_export", width="stretch"
        ):
            st.switch_page(export_page)


__all__ = ["render"]
