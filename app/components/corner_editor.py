"""Working-resolution 4-corner manual editor component (Phase 9, Step 2).

Edits source-image corner identities ``P0, P1, P2, P3`` strictly in working-frame
coordinates while displaying full-resolution coordinates read-only. Delegates all
geometric validation, ``P0`` preservation, and canonical reordering exclusively to
Phase 8's :func:`src.scanner.validate_manual_corners`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import streamlit as st

from app.components.visualizers import to_display_image
from app.state import (
    SessionKeys,
    ensure_session_state,
    format_scanner_error,
    set_draft_corners,
    sync_draft_corners_from_pipeline,
)
from src.detection.corners import CORNER_LABELS
from src.scanner import (
    DocumentScannerPipeline,
    ManualValidationResult,
    compute_reset_corners,
    render_corner_overlay,
    validate_manual_corners,
)
from src.utils.exceptions import GeometryError, ScannerError
from src.utils.types import PreprocessedFrame

SOURCE_POINT_LABELS: tuple[str, str, str, str] = ("P0", "P1", "P2", "P3")
_PRESERVE_ROLE_HINTS: tuple[str, str, str, str] = (
    "Output TL",
    "Output TR",
    "Output BR",
    "Output BL",
)


@dataclass(slots=True)
class CornerEditorState:
    """Current working-space corner coordinates, validation status, and policy choices."""

    corners_working: np.ndarray
    validation: ManualValidationResult
    auto_reorder: bool
    orientation_policy: str | None


def ensure_draft_corners(
    frame: PreprocessedFrame,
    pipeline: DocumentScannerPipeline,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> np.ndarray:
    """Ensure ``DRAFT_CORNERS_WORKING`` holds a valid ``(4, 2)`` working-space array."""
    st_map = ensure_session_state(state=state)
    existing = st_map.get(SessionKeys.DRAFT_CORNERS_WORKING)
    if existing is not None:
        try:
            arr = np.asarray(existing, dtype=np.float64)
            if arr.shape == (4, 2) and np.all(np.isfinite(arr)):
                return np.array(arr, dtype=np.float64, copy=True)
        except (TypeError, ValueError):
            pass

    det = pipeline.current_detection
    if det is not None and det.corners_working is not None:
        synced = sync_draft_corners_from_pipeline(state=st_map, bump_version=False)
        if synced is not None:
            return np.array(synced, dtype=np.float64, copy=True)

    cfg = st_map[SessionKeys.APP_CONFIG]
    inset_work, _, _ = compute_reset_corners(
        frame,
        initial_detection=pipeline.initial_detection,
        to_inset=True,
        config=cfg,
    )
    return set_draft_corners(inset_work, state=st_map, bump_version=False)


def nudge_working_corner(
    corners: Any,
    *,
    corner_index: int,
    dx: float,
    dy: float,
    working_shape: tuple[int, int],
) -> np.ndarray:
    """Return an owned ``(4, 2)`` copy with ``corner_index`` shifted and clamped."""
    if isinstance(corner_index, bool) or not isinstance(corner_index, int) or not (0 <= corner_index < 4):
        raise GeometryError(f"corner_index must be in 0..3, got {corner_index!r}.")
    if not isinstance(working_shape, (tuple, list)) or len(working_shape) != 2:
        raise GeometryError(f"working_shape must be (height, width), got {working_shape!r}.")

    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    if h_work < 1 or w_work < 1:
        raise GeometryError(f"working_shape must have positive dimensions, got {working_shape!r}.")

    pts = np.array(corners, dtype=np.float64, copy=True)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        raise GeometryError("corners must be a finite (4, 2) coordinate array.")

    pts[corner_index, 0] = float(np.clip(pts[corner_index, 0] + float(dx), 0.0, float(w_work - 1)))
    pts[corner_index, 1] = float(np.clip(pts[corner_index, 1] + float(dy), 0.0, float(h_work - 1)))
    return np.ascontiguousarray(pts, dtype=np.float64)


def _match_source_labels(
    source_corners: np.ndarray,
    ordered_corners: np.ndarray,
) -> list[str]:
    """Identify which source point P0..P3 corresponds to each backend-ordered corner."""
    remaining = set(range(4))
    matched: list[str] = []
    for row in ordered_corners:
        best_idx = min(
            remaining,
            key=lambda idx: float(np.linalg.norm(source_corners[idx] - row)),
        )
        matched.append(SOURCE_POINT_LABELS[best_idx])
        remaining.remove(best_idx)
    return matched


def build_corner_table_rows(
    corners_working: Any,
    validation: ManualValidationResult,
) -> list[dict[str, Any]]:
    """Format working-space and read-only full-resolution corner correspondence rows."""
    pts_work = np.asarray(corners_working, dtype=np.float64)
    if pts_work.shape != (4, 2):
        return []

    if (
        validation.is_valid
        and validation.ordered_corners_working is not None
        and validation.ordered_corners_full_res is not None
    ):
        ord_work = validation.ordered_corners_working
        ord_full = validation.ordered_corners_full_res
        src_labels = _match_source_labels(pts_work, ord_work)
        rows: list[dict[str, Any]] = []
        for dst_idx in range(4):
            rows.append(
                {
                    "Source Point": src_labels[dst_idx],
                    "Output Slot": f"Output {CORNER_LABELS[dst_idx]}",
                    "Working X (px)": round(float(ord_work[dst_idx, 0]), 1),
                    "Working Y (px)": round(float(ord_work[dst_idx, 1]), 1),
                    "Full-Res X (read-only)": round(float(ord_full[dst_idx, 0]), 1),
                    "Full-Res Y (read-only)": round(float(ord_full[dst_idx, 1]), 1),
                }
            )
        return rows

    return [
        {
            "Source Point": SOURCE_POINT_LABELS[idx],
            "Output Slot": "Unassigned (invalid geometry)",
            "Working X (px)": round(float(pts_work[idx, 0]), 1),
            "Working Y (px)": round(float(pts_work[idx, 1]), 1),
            "Full-Res X (read-only)": "—",
            "Full-Res Y (read-only)": "—",
        }
        for idx in range(4)
    ]


def render_corner_editor(
    frame: PreprocessedFrame,
    pipeline: DocumentScannerPipeline,
    *,
    config: dict[str, Any] | None = None,
    state: MutableMapping[str, Any] | None = None,
) -> CornerEditorState:
    """Render working-space ``P0..P3`` inputs, nudges, validation, and corner overlay."""
    st_map = ensure_session_state(config=config, state=state)
    eff_cfg = config if config is not None else st_map[SessionKeys.APP_CONFIG]
    h_work, w_work = frame.working_shape

    draft_corners = ensure_draft_corners(frame, pipeline, state=st_map)
    version = int(st_map.get(SessionKeys.DRAFT_CORNERS_VERSION, 0))

    st.caption(
        "Coordinates are edited in working resolution "
        f"([0, {w_work - 1}] x [0, {h_work - 1}] px). "
        "P0–P3 identify your four source-image points: under 'preserve', P0 maps to Output TL "
        "(P0→TL, P1→TR, P2→BR, P3→BL; counterclockwise sequences keep P0 at Output TL). "
        "Under 'auto', 'portrait', 'landscape', or Auto-Reorder, the backend assigns output corners."
    )

    opt_col1, opt_col2, opt_col3 = st.columns(3)
    with opt_col1:
        auto_reorder = st.checkbox(
            "Auto-reorder corners",
            value=False,
            key="corner_editor_auto_reorder",
            help="Allow the backend to canonically reorder unordered or crossed points.",
        )
    with opt_col2:
        policy_choices = (
            ["auto", "portrait", "landscape"]
            if auto_reorder
            else ["preserve", "auto", "portrait", "landscape"]
        )
        selected_policy = st.selectbox(
            "Orientation Policy",
            options=policy_choices,
            index=0,
            key="corner_editor_orientation_policy",
            help="'preserve' keeps P0 mapped to Output TL; other policies select output top edge.",
        )
    with opt_col3:
        nudge_step = st.selectbox(
            "Nudge Step (px)",
            options=[1, 5, 20],
            index=1,
            key="corner_editor_nudge_step",
        )

    updated = np.array(draft_corners, dtype=np.float64, copy=True)
    nudge_request: tuple[int, float, float] | None = None

    grid_cols = st.columns(2)
    for idx in range(4):
        role_hint = (
            f" → {_PRESERVE_ROLE_HINTS[idx]}"
            if selected_policy == "preserve" and not auto_reorder
            else ""
        )
        with grid_cols[idx % 2]:
            st.markdown(f"**Point {idx + 1} ({SOURCE_POINT_LABELS[idx]}{role_hint})**")
            c_x, c_y = st.columns(2)
            with c_x:
                new_x = st.number_input(
                    f"{SOURCE_POINT_LABELS[idx]} X",
                    min_value=0.0,
                    max_value=float(w_work - 1),
                    value=float(np.clip(updated[idx, 0], 0.0, float(w_work - 1))),
                    step=1.0,
                    format="%.1f",
                    key=f"corner_{idx}_x_v{version}",
                )
            with c_y:
                new_y = st.number_input(
                    f"{SOURCE_POINT_LABELS[idx]} Y",
                    min_value=0.0,
                    max_value=float(h_work - 1),
                    value=float(np.clip(updated[idx, 1], 0.0, float(h_work - 1))),
                    step=1.0,
                    format="%.1f",
                    key=f"corner_{idx}_y_v{version}",
                )
            updated[idx, 0] = float(new_x)
            updated[idx, 1] = float(new_y)

            b_left, b_right, b_up, b_down = st.columns(4)
            step_f = float(nudge_step)
            if b_left.button("◄", key=f"nudge_{idx}_left", width="stretch"):
                nudge_request = (idx, -step_f, 0.0)
            if b_right.button("►", key=f"nudge_{idx}_right", width="stretch"):
                nudge_request = (idx, step_f, 0.0)
            if b_up.button("▲", key=f"nudge_{idx}_up", width="stretch"):
                nudge_request = (idx, 0.0, -step_f)
            if b_down.button("▼", key=f"nudge_{idx}_down", width="stretch"):
                nudge_request = (idx, 0.0, step_f)

    if nudge_request is not None:
        n_idx, dx, dy = nudge_request
        nudged = nudge_working_corner(
            updated,
            corner_index=n_idx,
            dx=dx,
            dy=dy,
            working_shape=frame.working_shape,
        )
        set_draft_corners(nudged, state=st_map, bump_version=True)
        st.rerun()

    set_draft_corners(updated, state=st_map, bump_version=False)

    validation = validate_manual_corners(
        updated,
        frame=frame,
        coordinate_space="working",
        auto_reorder=auto_reorder,
        orientation_policy=selected_policy,
        config=eff_cfg,
        raise_on_invalid=False,
    )

    if validation.is_valid:
        st.success(
            f"Valid quadrilateral | Area ratio: {validation.area_ratio:.3f} | "
            f"Taper ratio: {validation.taper_ratio:.3f}"
        )
    else:
        for err in validation.errors:
            st.error(err)

    for warn in validation.warnings:
        st.warning(warn)

    try:
        if validation.is_valid and validation.ordered_corners_working is not None:
            overlay_bgr = render_corner_overlay(
                frame.working_bgr,
                validation.ordered_corners_working,
                labels=CORNER_LABELS,
                indexed=True,
            )
            caption = "Validated Output Assignment (1: Output TL, 2: Output TR, 3: Output BR, 4: Output BL)"
        else:
            overlay_bgr = render_corner_overlay(
                frame.working_bgr,
                updated,
                labels=SOURCE_POINT_LABELS,
                indexed=False,
                polygon_color=(0, 140, 255),
            )
            caption = "Draft Source Points (P0, P1, P2, P3) — fix invalid geometry before applying"
        st.image(to_display_image(overlay_bgr), caption=caption, width="stretch")
    except ScannerError as exc:
        st.error(format_scanner_error(exc))

    rows = build_corner_table_rows(updated, validation)
    if rows:
        st.markdown("**Source Point → Output Slot Correspondence & Full-Resolution Coordinates (Read-Only)**")
        st.dataframe(rows, width="stretch", hide_index=True)

    return CornerEditorState(
        corners_working=updated,
        validation=validation,
        auto_reorder=auto_reorder,
        orientation_policy=selected_policy,
    )


__all__ = [
    "SOURCE_POINT_LABELS",
    "CornerEditorState",
    "ensure_draft_corners",
    "nudge_working_corner",
    "build_corner_table_rows",
    "render_corner_editor",
]
