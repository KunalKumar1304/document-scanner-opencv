"""Browser-based export controls and multi-page queue UI component (Phase 9, Step 2).

Integrates Phase 10 ``export_image_bytes()``, ``export_pdf_bytes()``, and
``DocumentExportManager`` exclusively through browser downloads (``st.download_button``)
without exposing server-side disk export or importing ``cv2``.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import streamlit as st

from app.components.visualizers import to_display_image
from app.state import (
    SessionKeys,
    ensure_session_state,
    format_scanner_error,
    get_export_manager,
)
from src.export import (
    VALID_PAGE_ORIENTATIONS,
    VALID_PDF_FIT_MODES,
    VALID_PDF_LAYOUTS,
    DocumentExportManager,
    ExportSource,
    export_image_bytes,
    export_pdf_bytes,
)
from src.utils.config import get_config_value
from src.utils.exceptions import ExportError, ScannerError

_SINGLE_EXPORT_CACHE_SUFFIX = "_prepared_payload"
_BATCH_EXPORT_CACHE_SUFFIX = "_prepared_batch_payload"


def _sanitize_filename_stem(stem: str, *, fallback: str = "scan") -> str:
    """Return a clean download filename stem stripped of forbidden path characters."""
    cleaned = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in stem.strip())
    return cleaned.strip(".") or fallback


def build_single_export_payload(
    source: ExportSource,
    *,
    fmt: str,
    config: dict[str, Any] | None = None,
    filename_stem: str = "scan",
    dpi: int | None = None,
    compression_level: int | None = None,
    optimize: bool | None = None,
    quality: int | None = None,
    subsampling: int | None = None,
    page_layout: str | None = None,
    fit_mode: str | None = None,
    resolution_dpi: int | None = None,
    pdf_jpeg_quality: int | None = None,
    page_orientation: str = "auto",
    title: str | None = None,
) -> tuple[bytes, str, str, dict[str, Any]]:
    """Encode PNG, JPEG, or single-page PDF bytes via Phase 10 APIs."""
    if not isinstance(fmt, str) or not fmt.strip():
        raise ExportError(f"Export format must be a non-empty string, got {fmt!r}.")
    norm_fmt = fmt.strip().lower()
    if norm_fmt == "jpg":
        norm_fmt = "jpeg"

    stem = _sanitize_filename_stem(filename_stem, fallback="scan")

    if norm_fmt in {"png", "jpeg"}:
        res = export_image_bytes(
            source,
            fmt=norm_fmt,
            dpi=dpi,
            compression_level=compression_level,
            optimize=optimize,
            quality=quality,
            subsampling=subsampling,
            config=config,
        )
        ext = ".png" if res.format == "png" else ".jpg"
        mime = "image/png" if res.format == "png" else "image/jpeg"
        stats: dict[str, Any] = {
            "format": res.format.upper(),
            "size_bytes": res.size_bytes,
            "dimensions": res.dimensions,
            "dpi": res.dpi,
            "color_mode": res.color_mode,
            "timing_ms": res.timing_ms,
        }
        return res.data, f"{stem}{ext}", mime, stats

    if norm_fmt == "pdf":
        res_pdf = export_pdf_bytes(
            source,
            page_layout=page_layout,
            fit_mode=fit_mode,
            resolution_dpi=resolution_dpi,
            jpeg_quality=pdf_jpeg_quality,
            page_orientation=page_orientation,
            title=title,
            config=config,
        )
        stats = {
            "format": "PDF",
            "size_bytes": res_pdf.size_bytes,
            "page_count": res_pdf.page_count,
            "page_layout": res_pdf.page_layout,
            "resolution_dpi": res_pdf.resolution_dpi,
            "timing_ms": res_pdf.timing_ms,
        }
        return res_pdf.data, f"{stem}.pdf", "application/pdf", stats

    raise ExportError(f"Unsupported export format {fmt!r}; expected 'png', 'jpeg', or 'pdf'.")


def build_multipage_pdf_payload(
    export_manager: DocumentExportManager,
    *,
    filename_stem: str = "scanned_document",
    page_layout: str | None = None,
    fit_mode: str | None = None,
    resolution_dpi: int | None = None,
    jpeg_quality: int | None = None,
    page_orientation: str = "auto",
    title: str | None = None,
) -> tuple[bytes, str, dict[str, Any]]:
    """Encode all pages queued in ``export_manager`` as combined PDF bytes."""
    res = export_manager.export_pdf_bytes(
        page_layout=page_layout,
        fit_mode=fit_mode,
        resolution_dpi=resolution_dpi,
        jpeg_quality=jpeg_quality,
        page_orientation=page_orientation,
        title=title,
    )
    stem = _sanitize_filename_stem(filename_stem, fallback="scanned_document")
    stats = {
        "format": "PDF",
        "size_bytes": res.size_bytes,
        "page_count": res.page_count,
        "page_layout": res.page_layout,
        "resolution_dpi": res.resolution_dpi,
        "timing_ms": res.timing_ms,
    }
    return res.data, f"{stem}.pdf", stats


def render_add_to_queue_button(
    source: ExportSource | None,
    *,
    default_title: str = "",
    key_prefix: str = "queue",
    state: MutableMapping[str, Any] | None = None,
) -> bool:
    """Render title input and explicit button to append a copy-isolated scan to the queue."""
    st_map = ensure_session_state(state=state)
    export_mgr = get_export_manager(st_map)

    if source is None:
        st.info("No completed scan available to queue yet.")
        return False

    c_title, c_btn = st.columns([2, 1])
    with c_title:
        page_title = st.text_input(
            "Queue Page Title",
            value=default_title,
            key=f"{key_prefix}_title_input",
            placeholder=f"Page {export_mgr.page_count + 1}",
        )
    with c_btn:
        st.write("")
        clicked = st.button(
            "Add to Export Queue",
            key=f"{key_prefix}_add_btn",
            width="stretch",
        )

    if clicked:
        try:
            eff_title = page_title.strip() or None
            queued = export_mgr.add_page(source, title=eff_title)
            st.success(
                f"Added '{queued.title}' to export queue ({export_mgr.page_count} / {export_mgr.max_pages})."
            )
            return True
        except ScannerError as exc:
            st.error(format_scanner_error(exc))
    return False


def render_single_export_controls(
    source: ExportSource | None,
    *,
    default_stem: str = "scan",
    key_prefix: str = "single_export",
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Render PNG/JPEG/PDF options, explicit Prepare Download button, and browser download."""
    st_map = ensure_session_state(state=state)
    cfg = st_map[SessionKeys.APP_CONFIG]
    cache_key = f"{key_prefix}{_SINGLE_EXPORT_CACHE_SUFFIX}"

    if source is None:
        st.info("No scanned or enhanced image available for export yet.")
        return

    c_fmt, c_name = st.columns(2)
    with c_fmt:
        fmt_choice = st.selectbox(
            "Export Format",
            options=["PNG", "JPEG", "PDF"],
            index=0,
            key=f"{key_prefix}_fmt",
        )
    with c_name:
        stem_input = st.text_input(
            "Download Filename (without extension)",
            value=default_stem,
            key=f"{key_prefix}_stem",
        )

    kwargs: dict[str, Any] = {}
    if fmt_choice == "PNG":
        c1, c2 = st.columns(2)
        with c1:
            kwargs["dpi"] = int(
                st.number_input(
                    "PNG DPI",
                    min_value=72,
                    max_value=1200,
                    value=int(get_config_value(cfg, "export.dpi", 300)),
                    step=10,
                    key=f"{key_prefix}_png_dpi",
                )
            )
        with c2:
            kwargs["compression_level"] = int(
                st.slider(
                    "PNG Compression",
                    min_value=0,
                    max_value=9,
                    value=int(get_config_value(cfg, "export.png.compression_level", 6)),
                    key=f"{key_prefix}_png_comp",
                )
            )
    elif fmt_choice == "JPEG":
        c1, c2 = st.columns(2)
        with c1:
            kwargs["quality"] = int(
                st.slider(
                    "JPEG Quality",
                    min_value=1,
                    max_value=100,
                    value=int(get_config_value(cfg, "export.jpeg.quality", 92)),
                    key=f"{key_prefix}_jpg_qual",
                )
            )
        with c2:
            kwargs["dpi"] = int(
                st.number_input(
                    "JPEG DPI",
                    min_value=72,
                    max_value=1200,
                    value=int(get_config_value(cfg, "export.dpi", 300)),
                    step=10,
                    key=f"{key_prefix}_jpg_dpi",
                )
            )
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            layout_opts = sorted(VALID_PDF_LAYOUTS)
            default_layout = str(get_config_value(cfg, "export.pdf.page_layout", "auto"))
            kwargs["page_layout"] = st.selectbox(
                "PDF Page Layout",
                options=layout_opts,
                index=layout_opts.index(default_layout) if default_layout in layout_opts else 0,
                key=f"{key_prefix}_pdf_layout",
            )
        with c2:
            fit_opts = sorted(VALID_PDF_FIT_MODES)
            default_fit = str(get_config_value(cfg, "export.pdf.fit_mode", "contain"))
            kwargs["fit_mode"] = st.selectbox(
                "PDF Fit Mode",
                options=fit_opts,
                index=fit_opts.index(default_fit) if default_fit in fit_opts else 0,
                key=f"{key_prefix}_pdf_fit",
            )
        with c3:
            orient_opts = sorted(VALID_PAGE_ORIENTATIONS)
            kwargs["page_orientation"] = st.selectbox(
                "Page Orientation",
                options=orient_opts,
                index=orient_opts.index("auto"),
                key=f"{key_prefix}_pdf_orient",
            )
        c4, c5 = st.columns(2)
        with c4:
            kwargs["resolution_dpi"] = int(
                st.number_input(
                    "PDF Resolution DPI",
                    min_value=72,
                    max_value=600,
                    value=int(get_config_value(cfg, "export.pdf.resolution_dpi", 200)),
                    step=10,
                    key=f"{key_prefix}_pdf_dpi",
                )
            )
        with c5:
            kwargs["pdf_jpeg_quality"] = int(
                st.slider(
                    "PDF Image Quality",
                    min_value=1,
                    max_value=100,
                    value=int(get_config_value(cfg, "export.pdf.jpeg_quality", 85)),
                    key=f"{key_prefix}_pdf_qual",
                )
            )

    if st.button(f"Prepare {fmt_choice} Download", key=f"{key_prefix}_prepare_btn"):
        try:
            payload, filename, mime, stats = build_single_export_payload(
                source,
                fmt=fmt_choice,
                config=cfg,
                filename_stem=stem_input,
                **kwargs,
            )
            st_map[cache_key] = (payload, filename, mime, stats)
        except ScannerError as exc:
            st.error(format_scanner_error(exc))

    cached = st_map.get(cache_key)
    if cached is not None:
        payload, filename, mime, stats = cached
        st.caption(
            f"Prepared `{filename}` ({stats['size_bytes'] / 1024.0:.1f} KB, "
            f"encoded in {stats['timing_ms']:.1f} ms)."
        )
        st.download_button(
            label=f"Download {stats['format']}",
            data=payload,
            file_name=filename,
            mime=mime,
            key=f"{key_prefix}_download_btn",
        )


def render_multipage_queue_controls(
    *,
    key_prefix: str = "batch_export",
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Render queued page list, reorder/rotate/remove/clear controls, and multi-page PDF download."""
    st_map = ensure_session_state(state=state)
    cfg = st_map[SessionKeys.APP_CONFIG]
    export_mgr = get_export_manager(st_map)
    batch_cache_key = f"{key_prefix}{_BATCH_EXPORT_CACHE_SUFFIX}"

    pages = export_mgr.list_pages()
    if not pages:
        st.info("Multi-page export queue is empty. Add scans from Scan Document or Enhancement.")
        st_map.pop(batch_cache_key, None)
        return

    total_raw_mb = sum(int(page.image.nbytes) for page in pages) / (1024.0 * 1024.0)
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown(
            f"**Queued Pages:** {export_mgr.page_count} / {export_mgr.max_pages} "
            f"(~{total_raw_mb:.1f} MB uncompressed)"
        )
    with h2:
        if st.button("Clear Queue", key=f"{key_prefix}_clear_btn", width="stretch"):
            export_mgr.clear()
            st_map.pop(batch_cache_key, None)
            st.rerun()

    for idx, page in enumerate(pages):
        with st.container(border=True):
            col_thumb, col_info, col_actions = st.columns([1, 2, 2])
            with col_thumb:
                try:
                    st.image(to_display_image(page.image), width="stretch")
                except ScannerError as exc:
                    st.error(format_scanner_error(exc))
            with col_info:
                h_p, w_p = int(page.image.shape[0]), int(page.image.shape[1])
                st.markdown(f"**{idx + 1}. {page.title}**")
                st.caption(
                    f"Size: {w_p} x {h_p} px | Rotation: {page.rotation_degrees}° | "
                    f"Mode: {page.enhancement_mode or 'raw'}"
                )
            with col_actions:
                b_rot, b_up, b_down, b_rm = st.columns(4)
                if b_rot.button("↻ 90°", key=f"{key_prefix}_rot_{page.page_id}", width="stretch"):
                    try:
                        export_mgr.rotate_page(page.page_id, 90)
                        st_map.pop(batch_cache_key, None)
                        st.rerun()
                    except ScannerError as exc:
                        st.error(format_scanner_error(exc))
                if b_up.button(
                    "↑",
                    key=f"{key_prefix}_up_{page.page_id}",
                    disabled=(idx == 0),
                    width="stretch",
                ):
                    try:
                        export_mgr.move_page(page.page_id, idx - 1)
                        st_map.pop(batch_cache_key, None)
                        st.rerun()
                    except ScannerError as exc:
                        st.error(format_scanner_error(exc))
                if b_down.button(
                    "↓",
                    key=f"{key_prefix}_down_{page.page_id}",
                    disabled=(idx >= len(pages) - 1),
                    width="stretch",
                ):
                    try:
                        export_mgr.move_page(page.page_id, idx + 1)
                        st_map.pop(batch_cache_key, None)
                        st.rerun()
                    except ScannerError as exc:
                        st.error(format_scanner_error(exc))
                if b_rm.button("✕", key=f"{key_prefix}_rm_{page.page_id}", width="stretch"):
                    try:
                        export_mgr.remove_page(page.page_id)
                        st_map.pop(batch_cache_key, None)
                        st.rerun()
                    except ScannerError as exc:
                        st.error(format_scanner_error(exc))

    st.divider()
    st.markdown("**Multi-Page PDF Settings**")
    c1, c2, c3 = st.columns(3)
    with c1:
        layout_opts = sorted(VALID_PDF_LAYOUTS)
        default_layout = str(get_config_value(cfg, "export.pdf.page_layout", "auto"))
        pdf_layout = st.selectbox(
            "Batch PDF Layout",
            options=layout_opts,
            index=layout_opts.index(default_layout) if default_layout in layout_opts else 0,
            key=f"{key_prefix}_pdf_layout",
        )
    with c2:
        fit_opts = sorted(VALID_PDF_FIT_MODES)
        default_fit = str(get_config_value(cfg, "export.pdf.fit_mode", "contain"))
        pdf_fit = st.selectbox(
            "Batch Fit Mode",
            options=fit_opts,
            index=fit_opts.index(default_fit) if default_fit in fit_opts else 0,
            key=f"{key_prefix}_pdf_fit",
        )
    with c3:
        orient_opts = sorted(VALID_PAGE_ORIENTATIONS)
        pdf_orient = st.selectbox(
            "Batch Orientation",
            options=orient_opts,
            index=orient_opts.index("auto"),
            key=f"{key_prefix}_pdf_orient",
        )

    c4, c5, c6 = st.columns(3)
    with c4:
        pdf_dpi = int(
            st.number_input(
                "Batch PDF DPI",
                min_value=72,
                max_value=600,
                value=int(get_config_value(cfg, "export.pdf.resolution_dpi", 200)),
                step=10,
                key=f"{key_prefix}_pdf_dpi",
            )
        )
    with c5:
        pdf_qual = int(
            st.slider(
                "Batch PDF JPEG Quality",
                min_value=1,
                max_value=100,
                value=int(get_config_value(cfg, "export.pdf.jpeg_quality", 85)),
                key=f"{key_prefix}_pdf_qual",
            )
        )
    with c6:
        batch_stem = st.text_input(
            "Combined PDF Filename",
            value="scanned_document",
            key=f"{key_prefix}_pdf_stem",
        )

    if st.button("Prepare Multi-Page PDF", key=f"{key_prefix}_prepare_pdf_btn"):
        try:
            payload, filename, stats = build_multipage_pdf_payload(
                export_mgr,
                filename_stem=batch_stem,
                page_layout=pdf_layout,
                fit_mode=pdf_fit,
                resolution_dpi=pdf_dpi,
                jpeg_quality=pdf_qual,
                page_orientation=pdf_orient,
            )
            st_map[batch_cache_key] = (payload, filename, stats)
        except ScannerError as exc:
            st.error(format_scanner_error(exc))

    cached_batch = st_map.get(batch_cache_key)
    if cached_batch is not None:
        payload, filename, stats = cached_batch
        st.caption(
            f"Prepared `{filename}` ({stats['page_count']} pages, "
            f"{stats['size_bytes'] / 1024.0:.1f} KB, {stats['timing_ms']:.1f} ms)."
        )
        st.download_button(
            label="Download Multi-Page PDF",
            data=payload,
            file_name=filename,
            mime="application/pdf",
            key=f"{key_prefix}_download_pdf_btn",
        )


__all__ = [
    "build_single_export_payload",
    "build_multipage_pdf_payload",
    "render_add_to_queue_button",
    "render_single_export_controls",
    "render_multipage_queue_controls",
]
