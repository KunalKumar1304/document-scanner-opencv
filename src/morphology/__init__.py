"""Morphological operations module (dilation, erosion, opening, closing)."""

from src.morphology.operations import (
    MorphologyResult,
    apply_closing,
    apply_dilation,
    apply_erosion,
    apply_morphology_sequence,
    apply_opening,
    bridge_edge_gaps,
    create_kernel,
)

__all__ = [
    "MorphologyResult",
    "create_kernel",
    "apply_dilation",
    "apply_erosion",
    "apply_opening",
    "apply_closing",
    "apply_morphology_sequence",
    "bridge_edge_gaps",
]
