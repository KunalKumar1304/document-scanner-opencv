"""Edge detection module (Sobel, Canny, multi-channel edge analysis)."""

from src.edge_detection.canny import (
    CannyResult,
    compute_adaptive_median_thresholds,
    compute_adaptive_otsu_thresholds,
    detect_canny_adaptive_median,
    detect_canny_adaptive_otsu,
    detect_canny_edges,
    detect_canny_fixed,
    detect_canny_multi_channel,
)
from src.edge_detection.sobel import (
    SobelResult,
    compute_gradient_magnitude,
    compute_gradient_orientation,
    compute_sobel_gradients,
    detect_sobel_edges,
)

__all__ = [
    "SobelResult",
    "CannyResult",
    "compute_sobel_gradients",
    "compute_gradient_magnitude",
    "compute_gradient_orientation",
    "detect_sobel_edges",
    "compute_adaptive_median_thresholds",
    "compute_adaptive_otsu_thresholds",
    "detect_canny_fixed",
    "detect_canny_adaptive_median",
    "detect_canny_adaptive_otsu",
    "detect_canny_multi_channel",
    "detect_canny_edges",
]
