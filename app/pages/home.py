"""Home section view for the Document Scanner Streamlit application (Phase 9, Step 3)."""

from __future__ import annotations

import streamlit as st

from app.components import render_image_metadata_summary, resolve_registered_page
from app.state import (
    ensure_session_state,
    get_config,
    get_export_manager,
    get_pending_status_summary,
    get_pipeline,
)
from src.enhancement import VALID_ENHANCEMENT_MODES
from src.export import VALID_PDF_LAYOUTS
from src.utils.config import get_config_value
from src.utils.environment import inspect_environment


def _render_nav_button(page_key: str, label: str, *, button_key: str) -> None:
    """Render a navigation button using only validated registered Page objects."""
    target_page = resolve_registered_page(page_key)
    if target_page is None:
        return
    if st.button(label, key=button_key, width="stretch"):
        st.switch_page(target_page)


def render() -> None:
    """Render Section 1 (Home): overview, readiness checks, session summary, and navigation."""
    ensure_session_state()
    config = get_config()
    pipeline = get_pipeline()
    export_mgr = get_export_manager()
    pending = get_pending_status_summary()

    app_title = str(get_config_value(config, "application.title", "Document Scanner"))
    version = str(get_config_value(config, "project.version", "0.1.0"))
    description = str(
        get_config_value(
            config,
            "project.description",
            "Document Scanner using Classical Edge Detection and Perspective Transform",
        )
    )

    st.title(app_title)
    st.caption(f"{description} (v{version})")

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

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Classical Pipeline Workflow")
        st.markdown(
            """
1. **Upload Document:** EXIF-safe ingestion, aspect-preserving resize, and border padding.
2. **Document Detection:** Classical Sobel/Canny edges, morphology, contours/Hough quads, and confidence scoring.
3. **Scan Document:** Full-resolution homography rectification, lossless 90° rotation, and queue handoff.
4. **Enhancement:** Classical grayscale, CLAHE, adaptive Gaussian, Otsu, brightness/contrast, and shadow correction.
5. **Manual Adjustment:** Working-space `P0–P3` corner refinement with live geometric validation.
6. **Export:** Browser downloads for PNG, JPEG, single-page PDF, and multi-page PDF.
"""
        )

    with col_right:
        st.subheader("Supported Modes & Environment")
        st.markdown(f"- **Enhancement Modes:** `{', '.join(VALID_ENHANCEMENT_MODES)}`")
        st.markdown(f"- **PDF Layouts:** `{', '.join(sorted(VALID_PDF_LAYOUTS))}`")
        env = inspect_environment()
        if env.get("all_critical_packages_available"):
            st.success(f"Runtime ready — Python {env.get('python_version')}")
        else:
            st.warning("One or more critical packages reported unavailable.")

        pkg_rows = [
            {
                "Package": info.get("distribution", name),
                "Installed": "Yes" if info.get("installed") else "No",
                "Version": info.get("version") or "—",
            }
            for name, info in env.get("packages", {}).items()
        ]
        if pkg_rows:
            st.dataframe(pkg_rows, width="stretch", hide_index=True)


__all__ = ["render"]
