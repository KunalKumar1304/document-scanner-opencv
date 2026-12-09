"""Perspective transformation and homography module (Phase 6)."""

from src.transformation.geometry import (
    DEFAULT_MAX_OUTPUT_DIMENSION,
    DEFAULT_MIN_OUTPUT_DIMENSION,
    OutputDimensionsResult,
    analyze_output_dimensions,
    compute_edge_lengths,
    compute_opposing_edge_taper_ratio,
    compute_output_dimensions,
)
from src.transformation.perspective import (
    TransformationResult,
    build_destination_rectangle,
    compute_perspective_matrix,
    rotate_warped_image,
    warp_from_detection,
    warp_perspective,
)

__all__ = [
    "DEFAULT_MIN_OUTPUT_DIMENSION",
    "DEFAULT_MAX_OUTPUT_DIMENSION",
    "OutputDimensionsResult",
    "TransformationResult",
    "compute_edge_lengths",
    "compute_opposing_edge_taper_ratio",
    "analyze_output_dimensions",
    "compute_output_dimensions",
    "build_destination_rectangle",
    "compute_perspective_matrix",
    "rotate_warped_image",
    "warp_perspective",
    "warp_from_detection",
]
