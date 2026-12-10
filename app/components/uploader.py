"""Reusable document upload component and metadata summary cards.

Delegates file validation, EXIF normalization, and preprocessing atomically to
``app.state.try_prepare_upload_atomically()`` without modifying the active
valid pipeline on upload errors or re-decoding duplicate uploads across reruns.
"""

from __future__ import annotations

from collections.abc import Iterable, MutableMapping
from typing import Any

import streamlit as st

from app.state import (
    SessionKeys,
    UploadPreparationResult,
    ensure_session_state,
    get_pipeline,
    try_prepare_upload_atomically,
)
from src.utils.config import get_config_value
from src.utils.types import ImageMetadata

_DEFAULT_ALLOWED_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
)


def get_allowed_upload_extensions(config: dict[str, Any] | None = None) -> list[str]:
    """Return normalized extension strings (without leading dots) for ``st.file_uploader``."""
    raw = get_config_value(
        config or {},
        "application.allowed_extensions",
        _DEFAULT_ALLOWED_EXTENSIONS,
    )
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raw = _DEFAULT_ALLOWED_EXTENSIONS

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        cleaned = item.strip().lower().lstrip(".")
        if cleaned and cleaned not in seen:
            normalized.append(cleaned)
            seen.add(cleaned)

    return normalized or [ext.lstrip(".") for ext in _DEFAULT_ALLOWED_EXTENSIONS]


def _format_file_size(size_bytes: int | None) -> str:
    """Format byte size cleanly for UI metadata display."""
    if size_bytes is None or size_bytes < 0:
        return "Unknown"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024.0:.1f} KB"
    return f"{size_bytes / (1024.0 * 1024.0):.2f} MB"


def render_image_metadata_summary(metadata: ImageMetadata | None) -> None:
    """Render structured EXIF, format, and dimension metrics for ``ImageMetadata``."""
    if metadata is None:
        st.info("No document metadata available yet.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Source File", metadata.source_name or "<unnamed>")
    with c2:
        st.metric("Format", metadata.original_format or "Unknown")
    with c3:
        st.metric("EXIF-Corrected Size", f"{metadata.width} x {metadata.height} px")
    with c4:
        st.metric("File Size", _format_file_size(metadata.file_size_bytes))

    orient_note = "Transposed" if metadata.exif_transposed else "Unchanged"
    st.caption(
        f"Raw dimensions: {metadata.raw_width} x {metadata.raw_height} px | "
        f"EXIF Orientation tag: {metadata.exif_orientation} ({orient_note}) | "
        f"Aspect ratio: {metadata.aspect_ratio:.2f} "
        f"({'Portrait' if metadata.is_portrait else 'Landscape/Square'})"
    )


def render_document_uploader(
    *,
    key: str = "document_file_uploader",
    show_metadata: bool = True,
    state: MutableMapping[str, Any] | None = None,
) -> UploadPreparationResult | None:
    """Render ``st.file_uploader`` and atomically prepare valid newly uploaded images."""
    st_map = ensure_session_state(state=state)
    cfg = st_map[SessionKeys.APP_CONFIG]
    allowed_types = get_allowed_upload_extensions(cfg)
    max_mb = get_config_value(cfg, "application.max_upload_size_mb", 20)

    uploaded_file = st.file_uploader(
        "Choose a document image",
        type=allowed_types,
        accept_multiple_files=False,
        key=key,
        help=f"Allowed formats: {', '.join('.' + ext for ext in allowed_types)} | Max size: {max_mb} MB",
    )

    prep_result: UploadPreparationResult | None = None
    if uploaded_file is not None:
        force_reload = st.button(
            "Reload Uploaded Image",
            key=f"{key}_reload_btn",
            help="Re-preprocess the currently selected upload and reset downstream results.",
        )
        prep_result = try_prepare_upload_atomically(
            uploaded_file,
            state=st_map,
            force=force_reload,
        )
        if prep_result.prepared and prep_result.metadata is not None:
            st.success(
                f"Prepared '{prep_result.metadata.source_name}' "
                f"({prep_result.metadata.width} x {prep_result.metadata.height} px)."
            )
        elif prep_result.skipped_duplicate:
            st.caption("Using cached preprocessed frame for the currently loaded file.")
        elif prep_result.error_message:
            st.error(prep_result.error_message)
            if get_pipeline(st_map).frame is not None:
                st.info("Previous valid document and results were preserved.")

    pipeline = get_pipeline(st_map)
    if show_metadata and pipeline.frame is not None:
        render_image_metadata_summary(pipeline.frame.metadata)

    return prep_result


__all__ = [
    "get_allowed_upload_extensions",
    "render_image_metadata_summary",
    "render_document_uploader",
]
