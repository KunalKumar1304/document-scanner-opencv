"""Document boundary and corner detection module (Phase 4 candidate detection)."""

from src.detection.contours import (
    STANDARD_REJECTION_KEYS,
    CandidateDetectionResult,
    detect_quad_candidates,
    extract_contour_candidates,
    simplify_polygon_to_quad,
)
from src.detection.geometry import (
    BoundaryAnalysisResult,
    compute_convex_quad_iou,
    compute_quad_cyclic_alignment_distance,
    deduplicate_candidates,
    order_quad_cyclic,
    sort_candidates_deterministically,
    validate_binary_edge_map,
    validate_quad_geometry,
)
from src.detection.line_quad import (
    cluster_dominant_lines,
    detect_hough_quad_candidates,
    detect_hough_segments,
)

__all__ = [
    "STANDARD_REJECTION_KEYS",
    "BoundaryAnalysisResult",
    "CandidateDetectionResult",
    "validate_binary_edge_map",
    "order_quad_cyclic",
    "validate_quad_geometry",
    "compute_quad_cyclic_alignment_distance",
    "compute_convex_quad_iou",
    "deduplicate_candidates",
    "sort_candidates_deterministically",
    "simplify_polygon_to_quad",
    "extract_contour_candidates",
    "detect_quad_candidates",
    "detect_hough_segments",
    "cluster_dominant_lines",
    "detect_hough_quad_candidates",
]
