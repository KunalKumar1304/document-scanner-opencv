"""Image thresholding and classical visual enhancement module (Phase 7)."""

from src.enhancement.filters import (
    VALID_ENHANCEMENT_MODES,
    apply_adaptive_gaussian,
    apply_brightness_contrast,
    apply_clahe,
    apply_grayscale,
    apply_original,
    apply_otsu_threshold,
    compute_adaptive_block_size,
)
from src.enhancement.postprocess import (
    apply_shadow_correction,
    despeckle_binary,
    enhance_document,
)

__all__ = [
    "VALID_ENHANCEMENT_MODES",
    "compute_adaptive_block_size",
    "apply_original",
    "apply_grayscale",
    "apply_clahe",
    "apply_adaptive_gaussian",
    "apply_otsu_threshold",
    "apply_brightness_contrast",
    "apply_shadow_correction",
    "despeckle_binary",
    "enhance_document",
]
