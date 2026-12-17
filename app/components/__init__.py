"""Reusable UI components for the Streamlit Document Scanner application."""

from __future__ import annotations

from app.components.corner_canvas import (
    apply_canvas_drag_commit,
    render_draggable_corner_canvas,
    sync_canvas_state_token,
)
from app.components.corner_editor import (
    SOURCE_POINT_LABELS,
    CornerEditorState,
    build_corner_table_rows,
    ensure_draft_corners,
    nudge_working_corner,
    render_corner_editor,
)
from app.components.export_controls import (
    build_multipage_pdf_payload,
    build_single_export_payload,
    render_add_to_queue_button,
    render_multipage_queue_controls,
    render_single_export_controls,
)
from app.components.uploader import (
    get_allowed_upload_extensions,
    render_document_uploader,
    render_image_metadata_summary,
)
from app.components.visualizers import (
    build_candidate_table_rows,
    render_detection_diagnostics,
    render_image_comparison,
    render_missing_prerequisite_guard,
    render_stage_gallery,
    resolve_registered_page,
    to_display_image,
)

__all__ = [
    "SOURCE_POINT_LABELS",
    "CornerEditorState",
    "get_allowed_upload_extensions",
    "render_image_metadata_summary",
    "render_document_uploader",
    "to_display_image",
    "build_candidate_table_rows",
    "resolve_registered_page",
    "render_missing_prerequisite_guard",
    "render_image_comparison",
    "render_stage_gallery",
    "render_detection_diagnostics",
    "ensure_draft_corners",
    "nudge_working_corner",
    "build_corner_table_rows",
    "render_corner_editor",
    "sync_canvas_state_token",
    "apply_canvas_drag_commit",
    "render_draggable_corner_canvas",
    "build_single_export_payload",
    "build_multipage_pdf_payload",
    "render_add_to_queue_button",
    "render_single_export_controls",
    "render_multipage_queue_controls",
]
