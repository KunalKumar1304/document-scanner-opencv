"""Upload Document section view for the Document Scanner (Phase 9, Step 3)."""

from __future__ import annotations

import streamlit as st

from app.components import (
    render_document_uploader,
    resolve_registered_page,
    to_display_image,
)
from app.state import ensure_session_state, get_pipeline, format_scanner_error
from src.utils.exceptions import ScannerError


def render() -> None:
    """Render Section 2 (Upload Document): atomic upload, preprocessing metrics, and previews."""
    ensure_session_state()
    st.title("Upload Document")
    st.caption(
        "Upload a document photo for EXIF normalization, validation, and working-frame preprocessing."
    )

    render_document_uploader(key="upload_page_file_uploader", show_metadata=True)

    pipeline = get_pipeline()
    frame = pipeline.frame
    if frame is None:
        st.info("Select an image above to begin preprocessing and document detection.")
        return

    st.divider()
    st.subheader("Preprocessed Frame Details")
    h_full, w_full = frame.full_res_shape
    h_work, w_work = frame.working_shape
    h_pad, w_pad = frame.padded_shape

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Full Resolution", f"{w_full} x {h_full} px")
    with m2:
        st.metric("Working Frame", f"{w_work} x {h_work} px")
    with m3:
        st.metric("Padded Frame", f"{w_pad} x {h_pad} px")
    with m4:
        st.metric("Scale (x, y)", f"{frame.scale_x:.3f}, {frame.scale_y:.3f}")

    st.caption(f"Reversible border padding applied: {frame.padding_px} px")

    col_work, col_blur = st.columns(2)
    with col_work:
        try:
            st.image(
                to_display_image(frame.working_bgr),
                caption="EXIF-Corrected Working Frame",
                width="stretch",
            )
        except ScannerError as exc:
            st.error(format_scanner_error(exc))
    with col_blur:
        if frame.blurred is not None:
            try:
                st.image(
                    to_display_image(frame.blurred),
                    caption="Preprocessed Smoothed Grayscale (Padded)",
                    width="stretch",
                )
            except ScannerError as exc:
                st.error(format_scanner_error(exc))
        else:
            st.info("Smoothed grayscale preview unavailable.")

    st.divider()
    c_det, c_scan = st.columns(2)
    det_page = resolve_registered_page("detection")
    scan_page = resolve_registered_page("scan")
    with c_det:
        if det_page is not None and st.button(
            "Proceed to Document Detection",
            key="upload_go_detection",
            width="stretch",
        ):
            st.switch_page(det_page)
    with c_scan:
        if scan_page is not None and st.button(
            "Proceed to Scan Document",
            key="upload_go_scan",
            width="stretch",
        ):
            st.switch_page(scan_page)


__all__ = ["render"]
