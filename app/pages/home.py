"""Home section view for the Document Scanner Streamlit application (Phase 9, Step 3)."""

from __future__ import annotations

import streamlit as st

from app.components import (
    get_allowed_upload_extensions,
    render_image_metadata_summary,
    resolve_registered_page,
)
from app.state import (
    ensure_session_state,
    get_config,
    get_export_manager,
    get_pending_status_summary,
    get_pipeline,
)
from src.utils.config import get_config_value


def _render_nav_button(page_key: str, label: str, *, button_key: str) -> None:
    """Render a navigation button using only validated registered Page objects."""
    target_page = resolve_registered_page(page_key)
    if target_page is None:
        return
    if st.button(label, key=button_key, width="stretch"):
        st.switch_page(target_page)


def render() -> None:
    """Render Section 1 (Home): user welcome, workflow guidance, status summary, and quick navigation."""
    ensure_session_state()
    config = get_config()
    pipeline = get_pipeline()
    export_mgr = get_export_manager()
    pending = get_pending_status_summary()

    app_title = str(get_config_value(config, "application.title", "Document Scanner"))

    st.title(f"Welcome to {app_title}")
    st.caption(
        "Turn photos of receipts, forms, notes, and printed pages into cleanly cropped, "
        "easy-to-read images and multi-page PDFs."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        doc_label = pipeline.frame.metadata.source_name if pipeline.frame is not None else "None"
        st.metric("Active Document", doc_label)
    with c2:
        det = pipeline.current_detection
        if det is None:
            det_label = "Not run"
        elif pipeline.manual_override:
            det_label = f"Manual ({det.confidence:.2f})"
        elif det.fallback_used:
            det_label = "Fallback"
        else:
            det_label = f"{'Confident' if det.is_confident else 'Review'} ({det.confidence:.2f})"
        st.metric("Detection", det_label)
    with c3:
        scan_res = pipeline.last_scan_result
        if scan_res is not None and scan_res.output_size is not None:
            w_out, h_out = scan_res.output_size
            scan_label = f"{w_out} x {h_out} ({scan_res.rotation_degrees}°)"
        else:
            scan_label = "Not scanned"
        st.metric("Scan Output", scan_label)
    with c4:
        st.metric("Export Queue", f"{export_mgr.page_count} / {export_mgr.max_pages}")

    dirty_stages = [name for name, dirty in pending.items() if dirty]
    if dirty_stages:
        st.info(f"Pending unapplied changes: {', '.join(dirty_stages)}")

    st.subheader("Quick Actions")
    nav_cols = st.columns(4)
    with nav_cols[0]:
        _render_nav_button("upload", "1. Upload Document", button_key="home_nav_upload")
    with nav_cols[1]:
        _render_nav_button("detection", "2. Document Detection", button_key="home_nav_detection")
    with nav_cols[2]:
        _render_nav_button("scan", "3. Scan Document", button_key="home_nav_scan")
    with nav_cols[3]:
        _render_nav_button("export", "4. Export & Queue", button_key="home_nav_export")

    if pipeline.frame is not None:
        st.subheader("Loaded Document Metadata")
        render_image_metadata_summary(pipeline.frame.metadata)

    st.divider()
    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.subheader("How It Works")
        st.markdown(
            """
1. **Upload a document** — Choose a photo or scanned image from your device.
2. **Detect document boundaries** — Automatically locate the four corners of your page.
3. **Adjust corners if necessary** — Drag corner handles directly on the preview or fine-tune coordinates.
4. **Scan and enhance** — Straighten perspective and choose crisp black-and-white or natural colour readability enhancements.
5. **Export the result** — Download as PNG, JPEG, or combine pages into a clean PDF document.
"""
        )

    with col_right:
        st.subheader("Key Capabilities")
        st.markdown(
            """
- **Automatic Page Framing:** Finds page edges and straightens tilted photos without distorting text.
- **Interactive Corner Fine-Tuning:** Drag corners on the document preview or nudge coordinates whenever manual touch-up is needed.
- **Clean Readability Filters:** Choose crisp black-and-white document scans, shadow cleanup, or colour-preserving contrast enhancement.
- **Flexible Downloads & Multi-Page PDFs:** Save individual images or queue multiple scanned pages into a single PDF.
"""
        )

    allowed_exts = [ext.upper() for ext in get_allowed_upload_extensions(config)]
    formats_text = ", ".join(allowed_exts) if allowed_exts else "JPG, JPEG, PNG, BMP, TIF, TIFF"
    with st.expander("Supported Formats & About", expanded=False):
        st.markdown(
            f"**{app_title}** helps you capture, straighten, clean up, and export paper documents."
        )
        st.markdown(f"- **Supported Input Images:** {formats_text}")
        st.markdown("- **Supported Export Formats:** PNG, JPEG, Single-Page PDF, Multi-Page PDF")


__all__ = ["render"]
