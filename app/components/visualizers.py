"""Read-only image display, stage gallery, diagnostics, and safe navigation helpers.

Converts OpenCV BGR/grayscale arrays to Pillow ``RGB``/``L`` images without
importing ``cv2``, renders pipeline stage previews and detection candidate
diagnostics, and safely resolves registered ``streamlit.navigation.page.Page``
objects from ``SessionKeys.PAGE_OBJECTS``.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

import numpy as np
from PIL import Image
import streamlit as st
from streamlit.navigation.page import Page as StreamlitPage

from app.state import SessionKeys, ensure_session_state, format_scanner_error
from src.export import ExportSource, numpy_to_pil_image, resolve_export_image
from src.scanner import render_candidate_overlay, render_stage_previews
from src.utils.exceptions import ScannerError
from src.utils.logger import get_logger
from src.utils.types import DetectionResult, PipelineArtifacts

logger = get_logger(__name__)

_STAGE_DISPLAY_LABELS: dict[str, str] = {
    "working": "Working Frame",
    "blurred": "Smoothed Gray",
    "sobel_magnitude": "Sobel Magnitude",
    "canny_edges": "Canny Edges",
    "morphology_edges": "Morphology Edges",
    "contour_overlay": "Contour Candidates",
    "corner_overlay": "Corner Overlay",
    "warped_raw": "Warped Raw",
}


def to_display_image(image: ExportSource) -> Image.Image:
    """Convert a BGR/grayscale ndarray or scanner result into a Pillow RGB/L image."""
    arr = resolve_export_image(image)
    return numpy_to_pil_image(arr)


def build_candidate_table_rows(detection: DetectionResult | None) -> list[dict[str, Any]]:
    """Build display-ready candidate ranking rows for a :class:`DetectionResult`."""
    if detection is None or not detection.candidates:
        return []

    rows: list[dict[str, Any]] = []
    for idx, cand in enumerate(detection.candidates, start=1):
        is_selected = cand is detection.selected_candidate
        if cand.is_clipped:
            boundary = "Clipped"
        elif cand.touches_boundary:
            edges = ", ".join(cand.touching_edges) if cand.touching_edges else "edge"
            boundary = f"Touches ({edges})"
        else:
            boundary = "Inside frame"

        rows.append(
            {
                "Rank": idx,
                "Selected": "Yes" if is_selected else "",
                "Source": cand.source,
                "Total Score": round(float(cand.total_score), 3),
                "Edge Support": round(float(cand.edge_support), 3),
                "Rectangularity": round(float(cand.rectangularity), 3),
                "Contrast": round(float(cand.contrast_score), 3),
                "Angle": round(float(cand.angle_score), 3),
                "Area Prior": round(float(cand.area_prior_score), 3),
                "Area Ratio": round(float(cand.area_ratio), 3),
                "Boundary": boundary,
            }
        )
    return rows


def resolve_registered_page(
    target_page_key: str,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> StreamlitPage | None:
    """Resolve ``target_page_key`` to a registered Streamlit ``Page`` or ``None``."""
    st_map = ensure_session_state(state=state)
    page_objects = st_map.get(SessionKeys.PAGE_OBJECTS)
    if not isinstance(page_objects, Mapping) or not isinstance(target_page_key, str):
        return None
    if target_page_key not in page_objects:
        return None
    candidate = page_objects[target_page_key]
    if not isinstance(candidate, StreamlitPage):
        return None
    return candidate


def render_missing_prerequisite_guard(
    *,
    message: str,
    target_page_key: str,
    button_label: str,
    button_key: str | None = None,
    state: MutableMapping[str, Any] | None = None,
) -> bool:
    """Display prerequisite guidance and switch page only for a registered ``Page``."""
    st.info(message)
    target_page = resolve_registered_page(target_page_key, state=state)
    if target_page is None:
        st_map = ensure_session_state(state=state)
        page_objects = st_map.get(SessionKeys.PAGE_OBJECTS)
        if isinstance(page_objects, Mapping) and len(page_objects) > 0:
            logger.warning(
                "Requested navigation target %r is missing or not a registered Streamlit Page.",
                target_page_key,
            )
        st.caption("Use the sidebar navigation to open the target section.")
        return False

    eff_key = button_key or f"nav_guard_{target_page_key}"
    if st.button(button_label, key=eff_key):
        st.switch_page(target_page)
        return True
    return False


def render_image_comparison(
    left_image: ExportSource | None,
    right_image: ExportSource | None,
    *,
    left_caption: str = "Before",
    right_caption: str = "After",
    empty_right_message: str = "No output generated yet.",
) -> None:
    """Render side-by-side RGB/grayscale previews without mutating source buffers."""
    col_left, col_right = st.columns(2)
    with col_left:
        if left_image is None:
            st.info(f"{left_caption}: unavailable.")
        else:
            try:
                st.image(to_display_image(left_image), caption=left_caption, width="stretch")
            except ScannerError as exc:
                st.error(format_scanner_error(exc))

    with col_right:
        if right_image is None:
            st.info(empty_right_message)
        else:
            try:
                st.image(to_display_image(right_image), caption=right_caption, width="stretch")
            except ScannerError as exc:
                st.error(format_scanner_error(exc))


def render_stage_gallery(
    artifacts: PipelineArtifacts | None,
    *,
    max_edge: int = 720,
) -> dict[str, np.ndarray]:
    """Render tabbed RGB previews for all populated ``PipelineArtifacts`` buffers."""
    if artifacts is None:
        st.info("No intermediate pipeline artifacts available yet.")
        return {}

    try:
        previews = render_stage_previews(artifacts, max_edge=max_edge, to_rgb=True)
    except ScannerError as exc:
        st.error(format_scanner_error(exc))
        return {}

    if not previews:
        st.info("No intermediate pipeline stage images have been populated yet.")
        return {}

    ordered_keys = [k for k in _STAGE_DISPLAY_LABELS if k in previews] + [
        k for k in previews if k not in _STAGE_DISPLAY_LABELS
    ]
    tab_labels = [_STAGE_DISPLAY_LABELS.get(k, k) for k in ordered_keys]
    tabs = st.tabs(tab_labels)
    for tab, key, label in zip(tabs, ordered_keys, tab_labels):
        with tab:
            st.image(previews[key], caption=label, channels="RGB", width="stretch")
    return previews


def render_detection_diagnostics(
    detection: DetectionResult | None,
    *,
    working_bgr: np.ndarray | None = None,
    manual_override: bool = False,
) -> None:
    """Render detection status, confidence, boundary alerts, overlay, and score table."""
    if detection is None:
        st.info("Document detection has not been run yet.")
        return

    if manual_override:
        st.info(f"Manual override active (initial auto confidence: {detection.confidence:.2f})")
    elif detection.fallback_used:
        st.warning(
            "Automatic detection did not find a valid quadrilateral; "
            "10% inset fallback corners are prepared for manual adjustment."
        )
    elif detection.is_confident and not detection.needs_manual_review:
        st.success(f"Confident detection (confidence = {detection.confidence:.2f})")
    else:
        st.warning(
            f"Detection needs manual review (confidence = {detection.confidence:.2f}). "
            "Verify corners in Manual Adjustment if needed."
        )

    if detection.is_clipped:
        st.warning("Document appears clipped at frame boundaries; manual verification advised.")
    elif detection.touches_boundary:
        st.info("Document touches image border; boundary padding/Hough recovery applied.")

    if working_bgr is not None:
        try:
            overlay_bgr = render_candidate_overlay(working_bgr, detection)
            st.image(
                to_display_image(overlay_bgr),
                caption="Detected Boundary & Runner-Up Candidates",
                width="stretch",
            )
        except ScannerError as exc:
            st.error(format_scanner_error(exc))

    if detection.reasons:
        with st.expander("Diagnostic Reasons", expanded=False):
            for reason in detection.reasons:
                st.write(f"- {reason}")

    rows = build_candidate_table_rows(detection)
    if rows:
        st.markdown("**Candidate Ranking Breakdown**")
        st.dataframe(rows, width="stretch", hide_index=True)


__all__ = [
    "to_display_image",
    "build_candidate_table_rows",
    "resolve_registered_page",
    "render_missing_prerequisite_guard",
    "render_image_comparison",
    "render_stage_gallery",
    "render_detection_diagnostics",
]
