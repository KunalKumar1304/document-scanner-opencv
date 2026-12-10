"""Document scanner pipeline coordinator and manual adjustment module (Phase 8)."""

from src.scanner.pipeline import (
    DocumentScannerPipeline,
    ManualValidationResult,
    compute_reset_corners,
    validate_manual_corners,
)
from src.scanner.visualizer import (
    render_candidate_overlay,
    render_corner_overlay,
    render_stage_previews,
)

__all__ = [
    "ManualValidationResult",
    "DocumentScannerPipeline",
    "validate_manual_corners",
    "compute_reset_corners",
    "render_corner_overlay",
    "render_candidate_overlay",
    "render_stage_previews",
]
