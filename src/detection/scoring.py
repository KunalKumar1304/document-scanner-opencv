"""Position-invariant candidate scoring, ranking, and confidence estimation (Phase 5).

Evaluates Phase 4 quadrilateral candidates using five normalized [0, 1] classical
computer vision features (boundary-aware edge support, rectangularity, normal-strip
interior-exterior contrast, angle orthogonality, and a bounded area prior), ranks
candidates with config-driven weights without center or largest-contour bias, and
produces a heuristic confidence estimate with explicit uncertainty gating.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from src.detection.contours import CandidateDetectionResult, detect_quad_candidates
from src.detection.geometry import (
    clone_candidate,
    compute_convex_quad_iou,
    compute_interior_angles_deg,
    is_int,
    is_real_number,
    polygon_signed_area,
    validate_binary_edge_map,
)
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    GeometryError,
    InvalidImageError,
)
from src.utils.logger import get_logger
from src.utils.types import (
    DetectionResult,
    PipelineArtifacts,
    PreprocessedFrame,
    QuadCandidate,
)

logger = get_logger(__name__)

_BOUNDARY_EDGE_ORDER: tuple[str, ...] = ("top", "right", "bottom", "left")
_SCORING_WEIGHT_KEYS: tuple[str, ...] = (
    "edge_support",
    "rectangularity",
    "contrast",
    "angle_orthogonality",
    "area_prior",
)
_SOURCE_PRIORITY: dict[str, int] = {
    "contour_raw": 0,
    "contour_hull": 1,
    "contour_simplified": 2,
    "hough_lines": 3,
}
_DISTINCT_COMPETITOR_IOU_THRESHOLD = 0.70
_MARGIN_PENALTY_MAX = 0.15
_BOUNDARY_AMBIGUITY_PENALTY = 0.10
_CLIPPED_PENALTY = 0.25


@dataclass(slots=True)
class EdgeSupportDetails:
    """Detailed boundary-aware edge-support evaluation across all 4 quad sides."""

    score: float
    per_edge_raw: tuple[float, float, float, float]
    edge_classifications: tuple[str, str, str, str]
    boundary_coincident_edges: tuple[str, ...]
    unavailable_boundary_edges: tuple[str, ...]
    weak_or_missing_visible_edges: tuple[int, ...]


@dataclass(slots=True)
class ConfidenceAssessment:
    """Heuristic confidence estimate and uncertainty diagnostics for ranked candidates."""

    confidence: float
    confidence_level: str
    is_confident: bool
    needs_manual_review: bool
    margin_over_runner_up: float
    distinct_competitor_score: float | None
    boundary_category: str
    uncertainty_flags: tuple[str, ...]
    reasons: list[str]


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller config dict or load the validated default config."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _validate_quad_corners(corners: Any) -> np.ndarray:
    """Validate (4, 2) finite working-frame coordinates and return float64 copy."""
    try:
        pts = np.asarray(corners, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"Invalid quadrilateral corners: {exc}") from exc
    if pts.shape != (4, 2):
        raise GeometryError(f"Expected (4, 2) quadrilateral corners, got {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise GeometryError("Quadrilateral corners contain non-finite values (NaN or Inf).")
    return np.ascontiguousarray(pts, dtype=np.float64)


def _resolve_scoring_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract and validate Phase 5 scoring, confidence, and fallback parameters."""
    raw_weights = get_config_value(cfg, "detection.scoring.weights", None)
    if raw_weights is None:
        weights = {
            "edge_support": 0.35,
            "rectangularity": 0.25,
            "contrast": 0.20,
            "angle_orthogonality": 0.10,
            "area_prior": 0.10,
        }
    else:
        if not isinstance(raw_weights, dict) or not raw_weights:
            raise ConfigurationError("detection.scoring.weights must be a non-empty mapping.")
        unknown = set(raw_weights.keys()) - set(_SCORING_WEIGHT_KEYS)
        if unknown:
            raise ConfigurationError(
                f"Unknown keys in detection.scoring.weights: {sorted(unknown)}."
            )
        weights = {k: 0.0 for k in _SCORING_WEIGHT_KEYS}
        for k, v in raw_weights.items():
            if not is_real_number(v) or float(v) < 0.0:
                raise ConfigurationError(
                    f"detection.scoring.weights.{k} must be a finite non-negative number."
                )
            weights[k] = float(v)
        if abs(sum(weights.values()) - 1.0) > 1e-6:
            raise ConfigurationError("detection.scoring.weights must sum to 1.0.")

    ideal_range = get_config_value(cfg, "detection.scoring.ideal_area_ratio_range", [0.08, 0.85])
    if (
        not isinstance(ideal_range, (list, tuple))
        or len(ideal_range) != 2
        or not is_real_number(ideal_range[0])
        or not is_real_number(ideal_range[1])
        or not (0.0 < float(ideal_range[0]) < float(ideal_range[1]) <= 1.0)
    ):
        raise ConfigurationError(
            "detection.scoring.ideal_area_ratio_range must satisfy 0 < low < high <= 1."
        )

    min_area_ratio = get_config_value(cfg, "detection.min_contour_area_ratio", 0.03)
    max_area_ratio = get_config_value(cfg, "detection.max_contour_area_ratio", 0.98)
    if (
        not is_real_number(min_area_ratio)
        or not is_real_number(max_area_ratio)
        or not (0.0 < float(min_area_ratio) < float(max_area_ratio) <= 1.0)
    ):
        raise ConfigurationError(
            "detection area ratios must satisfy 0 < min_contour_area_ratio < max_contour_area_ratio <= 1."
        )

    band_px = get_config_value(cfg, "detection.scoring.edge_support_band_px", 3.0)
    samples_edge = get_config_value(cfg, "detection.scoring.edge_samples_per_edge", 64)
    strip_offset = get_config_value(cfg, "detection.scoring.contrast_strip_offset_px", 6.0)
    strip_width = get_config_value(cfg, "detection.scoring.contrast_strip_width_px", 4.0)
    contrast_norm = get_config_value(cfg, "detection.scoring.contrast_saturation_norm", 64.0)
    touch_tol = get_config_value(cfg, "detection.boundary_touch_tolerance_px", 4.0)

    for name, val in (
        ("edge_support_band_px", band_px),
        ("contrast_strip_offset_px", strip_offset),
        ("contrast_strip_width_px", strip_width),
        ("contrast_saturation_norm", contrast_norm),
    ):
        if not is_real_number(val) or float(val) <= 0.0:
            raise ConfigurationError(f"detection.scoring.{name} must be > 0, got {val!r}.")
    if not is_int(samples_edge) or samples_edge < 4:
        raise ConfigurationError(
            f"detection.scoring.edge_samples_per_edge must be an integer >= 4, got {samples_edge!r}."
        )
    if not is_real_number(touch_tol) or float(touch_tol) < 0.0:
        raise ConfigurationError(
            f"detection.boundary_touch_tolerance_px must be >= 0, got {touch_tol!r}."
        )

    conf_thresh = get_config_value(cfg, "detection.confidence.confident_threshold", 0.60)
    rev_thresh = get_config_value(cfg, "detection.confidence.review_threshold", 0.45)
    min_margin = get_config_value(cfg, "detection.confidence.min_margin_over_runner_up", 0.05)
    if (
        not is_real_number(conf_thresh)
        or not is_real_number(rev_thresh)
        or not (0.0 < float(rev_thresh) <= float(conf_thresh) <= 1.0)
    ):
        raise ConfigurationError(
            "detection.confidence thresholds must satisfy 0 < review_threshold <= confident_threshold <= 1."
        )
    if not is_real_number(min_margin) or not (0.0 <= float(min_margin) <= 1.0):
        raise ConfigurationError(
            f"detection.confidence.min_margin_over_runner_up must be in [0, 1], got {min_margin!r}."
        )

    fallback_enabled = get_config_value(cfg, "detection.fallback_to_manual", True)
    if not isinstance(fallback_enabled, bool):
        raise ConfigurationError(
            f"detection.fallback_to_manual must be a boolean, got {fallback_enabled!r}."
        )
    inset_ratio = get_config_value(cfg, "detection.manual_default_inset_ratio", 0.10)
    if not is_real_number(inset_ratio) or not (0.0 < float(inset_ratio) < 0.5):
        raise ConfigurationError(
            f"detection.manual_default_inset_ratio must be in (0, 0.5), got {inset_ratio!r}."
        )

    pad_mode = get_config_value(cfg, "preprocessing.border_padding_mode", "constant")
    if not isinstance(pad_mode, str) or pad_mode not in {"constant", "replicate"}:
        raise ConfigurationError(
            f"preprocessing.border_padding_mode must be 'constant' or 'replicate', got {pad_mode!r}."
        )

    return {
        "weights": weights,
        "ideal_area_ratio_range": (float(ideal_range[0]), float(ideal_range[1])),
        "min_area_ratio": float(min_area_ratio),
        "max_area_ratio": float(max_area_ratio),
        "edge_support_band_px": float(band_px),
        "edge_samples_per_edge": int(samples_edge),
        "contrast_strip_offset_px": float(strip_offset),
        "contrast_strip_width_px": float(strip_width),
        "contrast_saturation_norm": float(contrast_norm),
        "boundary_touch_tolerance_px": float(touch_tol),
        "confident_threshold": float(conf_thresh),
        "review_threshold": float(rev_thresh),
        "min_margin_over_runner_up": float(min_margin),
        "fallback_to_manual": bool(fallback_enabled),
        "manual_default_inset_ratio": float(inset_ratio),
        "border_padding_mode": pad_mode,
    }


def _resolve_working_image(
    image: np.ndarray | None,
    frame: PreprocessedFrame | None,
    *,
    working_shape: tuple[int, int],
    padding_px: int,
) -> tuple[np.ndarray | None, str]:
    """Resolve and strictly validate the working-space photometric image.

    Precedence:
      1. Explicit ``image`` argument (must match ``working_shape`` exactly).
      2. ``frame.working_bgr`` (preferred 3-channel BGR working image).
      3. ``frame.gray`` fallback (unpadded from ``padded_shape`` if needed).
      4. ``None`` when neither ``image`` nor ``frame`` provides a usable image.
    """
    h_work, w_work = int(working_shape[0]), int(working_shape[1])

    def _check_uint8_image(arr: Any, name: str) -> np.ndarray:
        if not isinstance(arr, np.ndarray):
            raise InvalidImageError(
                f"Expected {name} to be numpy.ndarray, got {type(arr).__name__}."
            )
        if arr.size == 0:
            raise InvalidImageError(f"{name} array is empty.")
        if arr.dtype != np.uint8:
            raise InvalidImageError(f"Expected uint8 {name} array, got dtype={arr.dtype}.")
        if not (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 3)):
            raise InvalidImageError(
                f"Expected 2D grayscale or (H, W, 3) BGR {name}, got shape {arr.shape}."
            )
        return arr

    if image is not None:
        arr = _check_uint8_image(image, "image")
        if arr.shape[:2] != (h_work, w_work):
            raise InvalidImageError(
                f"Image dimensions {arr.shape[:2]} do not match working_shape {(h_work, w_work)}.",
                context={"expected_shape": (h_work, w_work), "actual_shape": arr.shape[:2]},
            )
        return np.ascontiguousarray(arr, dtype=np.uint8), "explicit_image"

    if frame is None:
        return None, "missing_image"

    if frame.working_bgr is not None:
        wb = _check_uint8_image(frame.working_bgr, "frame.working_bgr")
        if wb.ndim != 3 or wb.shape != (h_work, w_work, 3):
            raise InvalidImageError(
                f"PreprocessedFrame.working_bgr shape {wb.shape} does not match "
                f"expected {(h_work, w_work, 3)}."
            )
        return wb, "frame.working_bgr"

    if frame.gray is not None:
        gr = _check_uint8_image(frame.gray, "frame.gray")
        if gr.ndim != 2:
            raise InvalidImageError(
                f"PreprocessedFrame.gray must be 2D, got shape {gr.shape}."
            )
        expected_padded = (h_work + 2 * padding_px, w_work + 2 * padding_px)
        if gr.shape == expected_padded and padding_px > 0:
            unpadded = gr[padding_px : padding_px + h_work, padding_px : padding_px + w_work]
            return np.ascontiguousarray(unpadded, dtype=np.uint8), "frame.gray"
        if gr.shape == (h_work, w_work):
            return np.ascontiguousarray(gr, dtype=np.uint8), "frame.gray"
        raise InvalidImageError(
            f"PreprocessedFrame.gray shape {gr.shape} does not match "
            f"padded_shape {expected_padded} or working_shape {(h_work, w_work)}."
        )

    return None, "missing_image"


def _build_distance_map(edge_u8: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance transform (float32) to nearest foreground edge pixel."""
    inv = np.where(edge_u8 > 0, np.uint8(0), np.uint8(255))
    return cv2.distanceTransform(inv, cv2.DIST_L2, 3)


def _edge_coincident_border(
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    width: int,
    height: int,
    tolerance_px: float,
) -> str | None:
    """Return border name if both endpoints lie within tolerance of the same frame edge."""
    checks = (
        ("top", float(p0[1]) <= tolerance_px and float(p1[1]) <= tolerance_px),
        (
            "right",
            float(p0[0]) >= float(width - 1) - tolerance_px
            and float(p1[0]) >= float(width - 1) - tolerance_px,
        ),
        (
            "bottom",
            float(p0[1]) >= float(height - 1) - tolerance_px
            and float(p1[1]) >= float(height - 1) - tolerance_px,
        ),
        ("left", float(p0[0]) <= tolerance_px and float(p1[0]) <= tolerance_px),
    )
    for name, matched in checks:
        if matched:
            return name
    return None


def _sample_working_border_intensity(
    working_image: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    samples: int = 24,
) -> float:
    """Return mean scalar intensity [0, 255] along a working-frame segment."""
    h_work, w_work = int(working_image.shape[0]), int(working_image.shape[1])
    ts = np.linspace(0.05, 0.95, samples, dtype=np.float64)[:, None]
    pts = p0[None, :] + ts * (p1 - p0)[None, :]
    xs = np.clip(np.rint(pts[:, 0]).astype(np.intp), 0, w_work - 1)
    ys = np.clip(np.rint(pts[:, 1]).astype(np.intp), 0, h_work - 1)
    vals = working_image[ys, xs]
    if working_image.ndim == 3:
        return float(np.mean(vals))
    return float(np.mean(vals))


def _infer_padding_mode(
    frame: PreprocessedFrame | None,
    *,
    padding_px: int,
    configured_mode: str,
) -> str:
    """Infer whether border padding is replicate or constant without assuming blindly."""
    if frame is None or padding_px <= 0 or frame.padded_bgr is None:
        return configured_mode
    pad_bgr = frame.padded_bgr
    if pad_bgr.shape[0] < 2 * padding_px + 1 or pad_bgr.shape[1] < 2 * padding_px + 1:
        return configured_mode
    top_strip = pad_bgr[:padding_px, :, :]
    if bool(np.all(top_strip == 0)):
        return "constant"
    return "replicate"


def analyze_edge_support(
    corners_working: np.ndarray,
    edge_map: np.ndarray,
    *,
    frame: PreprocessedFrame | None = None,
    working_image: np.ndarray | None = None,
    padding_px: int | None = None,
    working_shape: tuple[int, int] | None = None,
    band_px: float = 3.0,
    samples_per_edge: int = 64,
    boundary_touch_tolerance_px: float = 4.0,
    border_padding_mode: str = "constant",
    distance_map: np.ndarray | None = None,
) -> EdgeSupportDetails:
    """Evaluate boundary-aware edge support distinguishing visible vs. boundary edges."""
    pts = _validate_quad_corners(corners_working)
    if not is_real_number(band_px) or float(band_px) <= 0.0:
        raise ConfigurationError(f"edge_support_band_px must be > 0, got {band_px!r}.")
    if not is_int(samples_per_edge) or samples_per_edge < 4:
        raise ConfigurationError(
            f"edge_samples_per_edge must be an integer >= 4, got {samples_per_edge!r}."
        )
    if not is_real_number(boundary_touch_tolerance_px) or float(boundary_touch_tolerance_px) < 0.0:
        raise ConfigurationError(
            f"boundary_touch_tolerance_px must be >= 0, got {boundary_touch_tolerance_px!r}."
        )

    edge_u8, inferred_work_shape, inferred_pad = validate_binary_edge_map(edge_map, frame=frame)
    eff_work_shape = working_shape if working_shape is not None else inferred_work_shape
    eff_pad = int(padding_px) if padding_px is not None else int(inferred_pad)
    if eff_pad < 0:
        raise ConfigurationError(f"padding_px must be >= 0, got {eff_pad!r}.")

    h_work, w_work = int(eff_work_shape[0]), int(eff_work_shape[1])
    if h_work <= 0 or w_work <= 0:
        raise GeometryError(f"Invalid working_shape {eff_work_shape}.")

    h_pad, w_pad = int(edge_u8.shape[0]), int(edge_u8.shape[1])
    if distance_map is not None:
        if (
            not isinstance(distance_map, np.ndarray)
            or distance_map.shape != edge_u8.shape
        ):
            raise InvalidImageError(
                f"distance_map shape {getattr(distance_map, 'shape', None)} does not match "
                f"edge_map shape {edge_u8.shape}."
            )
        dist = distance_map
    else:
        dist = _build_distance_map(edge_u8)

    eff_pad_mode = _infer_padding_mode(
        frame, padding_px=eff_pad, configured_mode=border_padding_mode
    )
    ts = np.linspace(0.05, 0.95, int(samples_per_edge), dtype=np.float64)[:, None]

    raw_scores: list[float] = []
    classifications: list[str] = []
    boundary_coincident: list[str] = []
    unavailable_boundary: list[str] = []
    weak_visible: list[int] = []

    for k in range(4):
        p0 = pts[k]
        p1 = pts[(k + 1) % 4]
        sample_pts = p0[None, :] + ts * (p1 - p0)[None, :] + float(eff_pad)
        xs = np.clip(np.rint(sample_pts[:, 0]).astype(np.intp), 0, w_pad - 1)
        ys = np.clip(np.rint(sample_pts[:, 1]).astype(np.intp), 0, h_pad - 1)
        dists = dist[ys, xs].astype(np.float64)
        support_vals = np.maximum(0.0, 1.0 - dists / float(band_px))
        raw_k = float(np.mean(support_vals))
        raw_k = min(1.0, max(0.0, raw_k))
        raw_scores.append(raw_k)

        border_name = _edge_coincident_border(
            p0,
            p1,
            width=w_work,
            height=h_work,
            tolerance_px=float(boundary_touch_tolerance_px),
        )
        if border_name is None:
            if raw_k >= 0.50:
                classifications.append("visible_supported")
            elif raw_k >= 0.15:
                classifications.append("visible_weak")
                weak_visible.append(k)
            else:
                classifications.append("visible_missing")
                weak_visible.append(k)
        else:
            if border_name not in boundary_coincident:
                boundary_coincident.append(border_name)
            if raw_k >= 0.50:
                classifications.append("boundary_supported")
            else:
                # Only treat weak border support as unavailable exterior evidence when
                # the edge-map/padding setup physically cannot supply border contrast.
                exterior_unavailable = False
                if eff_pad == 0 or eff_pad_mode == "replicate":
                    exterior_unavailable = True
                elif working_image is not None:
                    mean_intensity = _sample_working_border_intensity(working_image, p0, p1)
                    if mean_intensity <= 35.0:
                        exterior_unavailable = True

                if exterior_unavailable:
                    classifications.append("boundary_unavailable")
                    if border_name not in unavailable_boundary:
                        unavailable_boundary.append(border_name)
                else:
                    classifications.append("boundary_weak_or_missing")

    unavail_indices = {
        idx for idx, cls in enumerate(classifications) if cls == "boundary_unavailable"
    }
    if 1 <= len(unavail_indices) <= 2:
        eval_indices = [idx for idx in range(4) if idx not in unavail_indices]
    else:
        eval_indices = [0, 1, 2, 3]

    eval_vals = [raw_scores[idx] for idx in eval_indices]
    agg_score = 0.70 * float(np.mean(eval_vals)) + 0.30 * float(min(eval_vals))
    agg_score = min(1.0, max(0.0, agg_score))

    ordered_coincident = tuple(
        edge for edge in _BOUNDARY_EDGE_ORDER if edge in boundary_coincident
    )
    ordered_unavail = tuple(
        edge for edge in _BOUNDARY_EDGE_ORDER if edge in unavailable_boundary
    )
    return EdgeSupportDetails(
        score=agg_score,
        per_edge_raw=(raw_scores[0], raw_scores[1], raw_scores[2], raw_scores[3]),
        edge_classifications=(
            classifications[0],
            classifications[1],
            classifications[2],
            classifications[3],
        ),
        boundary_coincident_edges=ordered_coincident,
        unavailable_boundary_edges=ordered_unavail,
        weak_or_missing_visible_edges=tuple(weak_visible),
    )


def compute_edge_support(
    corners_working: np.ndarray,
    edge_map: np.ndarray,
    *,
    frame: PreprocessedFrame | None = None,
    working_image: np.ndarray | None = None,
    padding_px: int | None = None,
    working_shape: tuple[int, int] | None = None,
    band_px: float = 3.0,
    samples_per_edge: int = 64,
    boundary_touch_tolerance_px: float = 4.0,
    border_padding_mode: str = "constant",
    distance_map: np.ndarray | None = None,
) -> float:
    """Compute normalized [0, 1] boundary-aware edge support for a quadrilateral."""
    return analyze_edge_support(
        corners_working,
        edge_map,
        frame=frame,
        working_image=working_image,
        padding_px=padding_px,
        working_shape=working_shape,
        band_px=band_px,
        samples_per_edge=samples_per_edge,
        boundary_touch_tolerance_px=boundary_touch_tolerance_px,
        border_padding_mode=border_padding_mode,
        distance_map=distance_map,
    ).score


def compute_rectangularity_score(
    corners_working: np.ndarray,
    *,
    precomputed_rectangularity: float | None = None,
) -> float:
    """Compute normalized [0, 1] rectangularity (area / minAreaRect_area)."""
    pts = _validate_quad_corners(corners_working)
    if (
        precomputed_rectangularity is not None
        and is_real_number(precomputed_rectangularity)
        and 0.0 < float(precomputed_rectangularity) <= 1.0
    ):
        return float(precomputed_rectangularity)

    area = abs(polygon_signed_area(pts))
    rect = cv2.minAreaRect(pts.astype(np.float32))
    rect_area = float(rect[1][0]) * float(rect[1][1])
    if rect_area <= 1e-9:
        return 0.0
    return min(1.0, max(0.0, area / rect_area))


def compute_contrast_score(
    corners_working: np.ndarray,
    working_image: np.ndarray | None,
    *,
    offset_px: float = 6.0,
    strip_width_px: float = 4.0,
    samples_per_edge: int = 48,
    contrast_norm: float = 64.0,
) -> float:
    """Compute normalized [0, 1] interior-exterior normal-strip photometric contrast."""
    pts = _validate_quad_corners(corners_working)
    if not is_real_number(offset_px) or float(offset_px) <= 0.0:
        raise ConfigurationError(f"contrast_strip_offset_px must be > 0, got {offset_px!r}.")
    if not is_real_number(strip_width_px) or float(strip_width_px) <= 0.0:
        raise ConfigurationError(
            f"contrast_strip_width_px must be > 0, got {strip_width_px!r}."
        )
    if not is_int(samples_per_edge) or samples_per_edge < 4:
        raise ConfigurationError(
            f"samples_per_edge must be an integer >= 4, got {samples_per_edge!r}."
        )
    if not is_real_number(contrast_norm) or float(contrast_norm) <= 0.0:
        raise ConfigurationError(
            f"contrast_saturation_norm must be > 0, got {contrast_norm!r}."
        )

    if working_image is None:
        return 0.0
    if not isinstance(working_image, np.ndarray) or working_image.size == 0:
        raise InvalidImageError("working_image must be a non-empty numpy.ndarray.")
    if working_image.dtype != np.uint8 or not (
        working_image.ndim == 2 or (working_image.ndim == 3 and working_image.shape[2] == 3)
    ):
        raise InvalidImageError(
            f"Expected uint8 2D or (H, W, 3) working_image, got shape={working_image.shape}, "
            f"dtype={working_image.dtype}."
        )

    h_work, w_work = int(working_image.shape[0]), int(working_image.shape[1])
    signed_area = polygon_signed_area(pts)
    if abs(signed_area) <= 1e-6:
        return 0.0
    # In image coords (y downward), signed_area > 0 means CCW on screen (x-right, y-down):
    # edge vector (dx, dy) rotated +90 deg gives (dy, -dx) pointing outward.
    outward_sign = 1.0 if signed_area > 0.0 else -1.0

    ts = np.linspace(0.08, 0.92, int(samples_per_edge), dtype=np.float64)
    depths = np.linspace(
        float(offset_px),
        float(offset_px) + float(strip_width_px),
        3,
        dtype=np.float64,
    )

    edge_contrasts: list[float] = []
    is_color = working_image.ndim == 3

    for k in range(4):
        p0 = pts[k]
        p1 = pts[(k + 1) % 4]
        edge_vec = p1 - p0
        edge_len = float(np.linalg.norm(edge_vec))
        if edge_len <= 1e-6:
            continue
        unit_dir = edge_vec / edge_len
        outward_normal = outward_sign * np.array([unit_dir[1], -unit_dir[0]], dtype=np.float64)

        base_pts = p0[None, :] + ts[:, None] * edge_vec[None, :]  # (M, 2)
        in_pts = (
            base_pts[:, None, :] - depths[None, :, None] * outward_normal[None, None, :]
        ).reshape(-1, 2)
        out_pts = (
            base_pts[:, None, :] + depths[None, :, None] * outward_normal[None, None, :]
        ).reshape(-1, 2)

        in_x = np.rint(in_pts[:, 0]).astype(np.intp)
        in_y = np.rint(in_pts[:, 1]).astype(np.intp)
        in_mask = (in_x >= 0) & (in_x < w_work) & (in_y >= 0) & (in_y < h_work)

        out_x = np.rint(out_pts[:, 0]).astype(np.intp)
        out_y = np.rint(out_pts[:, 1]).astype(np.intp)
        out_mask = (out_x >= 0) & (out_x < w_work) & (out_y >= 0) & (out_y < h_work)

        if int(np.count_nonzero(in_mask)) < 4 or int(np.count_nonzero(out_mask)) < 4:
            continue

        in_vals = working_image[in_y[in_mask], in_x[in_mask]].astype(np.float64)
        out_vals = working_image[out_y[out_mask], out_x[out_mask]].astype(np.float64)

        if is_color:
            mu_in = np.mean(in_vals, axis=0)
            mu_out = np.mean(out_vals, axis=0)
            delta = float(np.linalg.norm(mu_in - mu_out)) / math.sqrt(3.0)
        else:
            mu_in = float(np.mean(in_vals))
            mu_out = float(np.mean(out_vals))
            delta = abs(mu_in - mu_out)

        c_k = min(1.0, max(0.0, delta / float(contrast_norm)))
        edge_contrasts.append(c_k)

    if not edge_contrasts:
        return 0.0

    score = 0.70 * float(np.mean(edge_contrasts)) + 0.30 * float(min(edge_contrasts))
    return min(1.0, max(0.0, score))


def compute_angle_orthogonality_score(
    corners_working: np.ndarray,
    *,
    max_deviation_deg: float = 65.0,
) -> float:
    """Compute normalized [0, 1] interior-angle orthogonality prior around 90 degrees."""
    pts = _validate_quad_corners(corners_working)
    if not is_real_number(max_deviation_deg) or float(max_deviation_deg) <= 0.0:
        raise ConfigurationError(
            f"max_deviation_deg must be > 0, got {max_deviation_deg!r}."
        )
    angles = compute_interior_angles_deg(pts)
    per_corner = [
        max(0.0, 1.0 - abs(float(ang) - 90.0) / float(max_deviation_deg))
        for ang in angles
    ]
    score = 0.65 * float(np.mean(per_corner)) + 0.35 * float(min(per_corner))
    return min(1.0, max(0.0, score))


def compute_area_prior_score(
    area_ratio: float,
    *,
    ideal_range: tuple[float, float] = (0.08, 0.85),
    min_area_ratio: float = 0.03,
    max_area_ratio: float = 0.98,
) -> float:
    """Compute bounded [0, 1] area prior with flat 1.0 plateau in ideal_range."""
    if not is_real_number(area_ratio) or float(area_ratio) < 0.0:
        raise GeometryError(f"area_ratio must be finite and >= 0, got {area_ratio!r}.")
    r = float(area_ratio)
    r_lo, r_hi = float(ideal_range[0]), float(ideal_range[1])
    r_min, r_max = float(min_area_ratio), float(max_area_ratio)
    if not (0.0 < r_lo < r_hi <= 1.0):
        raise ConfigurationError(f"ideal_range must satisfy 0 < low < high <= 1, got {ideal_range}.")

    if r_lo <= r <= r_hi:
        return 1.0
    if r < r_lo:
        denom = max(1e-9, r_lo - r_min)
        t = min(1.0, max(0.0, (r - r_min) / denom))
        return 0.35 + 0.65 * t
    denom = max(1e-9, r_max - r_hi)
    t = min(1.0, max(0.0, (r - r_hi) / denom))
    return 1.0 - 0.90 * t


def _detect_working_boundary_contacts(
    corners_working: np.ndarray,
    *,
    working_shape: tuple[int, int],
    tolerance_px: float,
) -> tuple[str, ...]:
    """Detect which working-frame edges ('top','right','bottom','left') a quad contacts."""
    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    flags = {
        "top": float(np.min(corners_working[:, 1])) <= tolerance_px,
        "right": float(np.max(corners_working[:, 0])) >= float(w_work - 1) - tolerance_px,
        "bottom": float(np.max(corners_working[:, 1])) >= float(h_work - 1) - tolerance_px,
        "left": float(np.min(corners_working[:, 0])) <= tolerance_px,
    }
    return tuple(edge for edge in _BOUNDARY_EDGE_ORDER if flags[edge])


def _classify_boundary_category(
    touching_edges: tuple[str, ...],
    *,
    is_clipped: bool,
) -> tuple[str, bool, float]:
    """Classify boundary status into category, ambiguity flag, and confidence penalty."""
    if is_clipped:
        return "confirmed_clipped", False, _CLIPPED_PENALTY
    if not touching_edges:
        return "none", False, 0.0
    if len(touching_edges) == 1:
        return "single_edge", False, 0.0
    touch_set = set(touching_edges)
    opposing = ({"left", "right"}.issubset(touch_set)) or (
        {"top", "bottom"}.issubset(touch_set)
    )
    if len(touching_edges) == 2 and not opposing:
        return "adjacent_edges", False, 0.0
    return "opposing_or_multi_edge", True, _BOUNDARY_AMBIGUITY_PENALTY


def _score_candidate_internal(
    candidate: QuadCandidate,
    edge_u8: np.ndarray,
    working_image: np.ndarray | None,
    *,
    working_shape: tuple[int, int],
    padding_px: int,
    frame: PreprocessedFrame | None,
    params: dict[str, Any],
    distance_map: np.ndarray,
    contrast_available: bool,
) -> QuadCandidate:
    """Score a single candidate without mutating the caller's QuadCandidate instance."""
    if not isinstance(candidate, QuadCandidate):
        raise GeometryError(
            f"Expected QuadCandidate instance, got {type(candidate).__name__}."
        )
    scored = clone_candidate(candidate)
    pts = _validate_quad_corners(scored.corners)
    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    work_area = float(h_work * w_work)

    if not is_real_number(scored.area) or float(scored.area) <= 0.0:
        scored.area = abs(polygon_signed_area(pts))
    if not is_real_number(scored.area_ratio) or float(scored.area_ratio) <= 0.0:
        scored.area_ratio = float(scored.area) / work_area if work_area > 0.0 else 0.0

    edge_details = analyze_edge_support(
        pts,
        edge_u8,
        frame=frame,
        working_image=working_image,
        padding_px=padding_px,
        working_shape=working_shape,
        band_px=params["edge_support_band_px"],
        samples_per_edge=params["edge_samples_per_edge"],
        boundary_touch_tolerance_px=params["boundary_touch_tolerance_px"],
        border_padding_mode=params["border_padding_mode"],
        distance_map=distance_map,
    )
    rect_score = compute_rectangularity_score(
        pts, precomputed_rectangularity=scored.rectangularity
    )
    contrast_score = (
        compute_contrast_score(
            pts,
            working_image,
            offset_px=params["contrast_strip_offset_px"],
            strip_width_px=params["contrast_strip_width_px"],
            contrast_norm=params["contrast_saturation_norm"],
        )
        if contrast_available
        else 0.0
    )
    angle_score = compute_angle_orthogonality_score(pts)
    area_prior = compute_area_prior_score(
        scored.area_ratio,
        ideal_range=params["ideal_area_ratio_range"],
        min_area_ratio=params["min_area_ratio"],
        max_area_ratio=params["max_area_ratio"],
    )

    breakdown = {
        "edge_support": float(edge_details.score),
        "rectangularity": float(rect_score),
        "contrast": float(contrast_score),
        "angle_orthogonality": float(angle_score),
        "area_prior": float(area_prior),
    }
    weights = params["weights"]
    total = sum(float(weights[k]) * float(breakdown[k]) for k in _SCORING_WEIGHT_KEYS)
    total = min(1.0, max(0.0, float(total)))

    # Keep boundary fields self-consistent with working-frame geometry
    geom_touching = _detect_working_boundary_contacts(
        pts,
        working_shape=working_shape,
        tolerance_px=params["boundary_touch_tolerance_px"],
    )
    merged_touch_set = set(scored.touching_edges) | set(geom_touching)
    scored.touching_edges = tuple(
        edge for edge in _BOUNDARY_EDGE_ORDER if edge in merged_touch_set
    )
    scored.touches_boundary = len(scored.touching_edges) > 0

    scored.rectangularity = float(rect_score)
    scored.edge_support = float(edge_details.score)
    scored.contrast_score = float(contrast_score)
    scored.angle_score = float(angle_score)
    scored.area_prior_score = float(area_prior)
    scored.total_score = float(total)
    scored.feature_breakdown = breakdown

    scored.reasons.append(
        "score_breakdown: "
        f"total={total:.3f} ("
        f"edge_support={breakdown['edge_support']:.3f}, "
        f"rectangularity={breakdown['rectangularity']:.3f}, "
        f"contrast={breakdown['contrast']:.3f}, "
        f"angle_orthogonality={breakdown['angle_orthogonality']:.3f}, "
        f"area_prior={breakdown['area_prior']:.3f})"
    )
    if not contrast_available:
        scored.reasons.append(
            "contrast evidence unavailable (neither image nor PreprocessedFrame provided); "
            "contrast_score=0.000"
        )
    if edge_details.unavailable_boundary_edges:
        scored.reasons.append(
            "boundary-coincident edge(s) with unavailable exterior edge evidence "
            f"({', '.join(edge_details.unavailable_boundary_edges)})"
        )
    if edge_details.weak_or_missing_visible_edges:
        scored.reasons.append(
            "visible edge(s) weak or missing edge evidence "
            f"(indices={list(edge_details.weak_or_missing_visible_edges)})"
        )
    return scored


def score_candidate(
    candidate: QuadCandidate,
    edge_map: np.ndarray,
    image: np.ndarray | None = None,
    *,
    frame: PreprocessedFrame | None = None,
    config: dict[str, Any] | None = None,
    distance_map: np.ndarray | None = None,
) -> QuadCandidate:
    """Compute all 5 normalized scoring features for one candidate (non-mutating)."""
    cfg = _resolve_config_dict(config)
    params = _resolve_scoring_params(cfg)
    edge_u8, working_shape, padding_px = validate_binary_edge_map(edge_map, frame=frame)
    working_image, image_source = _resolve_working_image(
        image, frame, working_shape=working_shape, padding_px=padding_px
    )
    contrast_available = image_source != "missing_image"
    dist = distance_map if distance_map is not None else _build_distance_map(edge_u8)
    return _score_candidate_internal(
        candidate,
        edge_u8,
        working_image,
        working_shape=working_shape,
        padding_px=padding_px,
        frame=frame,
        params=params,
        distance_map=dist,
        contrast_available=contrast_available,
    )


def _ranked_sort_key(cand: QuadCandidate) -> tuple[Any, ...]:
    """Deterministic descending quality sort key with structural tie-breakers."""
    pts = np.asarray(cand.corners, dtype=np.float64)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    src_rank = _SOURCE_PRIORITY.get(cand.source, 99)
    return (
        -round(float(cand.total_score), 6),
        -round(float(cand.edge_support), 6),
        -round(float(cand.rectangularity), 6),
        -round(float(cand.area_prior_score), 6),
        src_rank,
        round(cy, 3),
        round(cx, 3),
    )


def rank_candidates(
    candidates: Sequence[QuadCandidate],
    edge_map: np.ndarray,
    image: np.ndarray | None = None,
    *,
    frame: PreprocessedFrame | None = None,
    config: dict[str, Any] | None = None,
) -> list[QuadCandidate]:
    """Score and rank candidates descending by total_score (zero input mutation)."""
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise GeometryError("candidates must be a sequence of QuadCandidate instances.")
    cfg = _resolve_config_dict(config)
    params = _resolve_scoring_params(cfg)
    edge_u8, working_shape, padding_px = validate_binary_edge_map(edge_map, frame=frame)
    working_image, image_source = _resolve_working_image(
        image, frame, working_shape=working_shape, padding_px=padding_px
    )
    if not candidates:
        return []
    contrast_available = image_source != "missing_image"
    dist = _build_distance_map(edge_u8)
    scored = [
        _score_candidate_internal(
            cand,
            edge_u8,
            working_image,
            working_shape=working_shape,
            padding_px=padding_px,
            frame=frame,
            params=params,
            distance_map=dist,
            contrast_available=contrast_available,
        )
        for cand in candidates
    ]
    return sorted(scored, key=_ranked_sort_key)


def estimate_confidence(
    ranked_candidates: Sequence[QuadCandidate],
    *,
    config: dict[str, Any] | None = None,
    contrast_available: bool = True,
) -> ConfidenceAssessment:
    """Compute a heuristic confidence estimate and three-tier decision flags.

    Note: This produces a deterministic heuristic confidence estimate from
    weighted feature scores, distinct-competitor separation, boundary-contact
    category, clipping evidence, and missing-contrast status. Empirical weight
    and threshold calibration on project datasets occurs in Phase 11.
    """
    cfg = _resolve_config_dict(config)
    params = _resolve_scoring_params(cfg)
    conf_thresh = params["confident_threshold"]
    rev_thresh = params["review_threshold"]
    min_margin = params["min_margin_over_runner_up"]

    if not ranked_candidates:
        return ConfidenceAssessment(
            confidence=0.0,
            confidence_level="low",
            is_confident=False,
            needs_manual_review=True,
            margin_over_runner_up=0.0,
            distinct_competitor_score=None,
            boundary_category="none",
            uncertainty_flags=("no_candidates",),
            reasons=["no valid quadrilateral candidates available; confidence=0.000 (low)"],
        )

    winner = ranked_candidates[0]
    s1 = min(1.0, max(0.0, float(winner.total_score)))

    # Identify strongest spatially distinct competitor (IoU < 0.70)
    distinct_scores: list[float] = []
    for cand in ranked_candidates[1:]:
        iou = compute_convex_quad_iou(winner.corners, cand.corners)
        if iou < _DISTINCT_COMPETITOR_IOU_THRESHOLD:
            distinct_scores.append(min(1.0, max(0.0, float(cand.total_score))))

    if distinct_scores:
        s2 = max(distinct_scores)
        margin = max(0.0, s1 - s2)
        if min_margin > 0.0 and margin < min_margin:
            pi_margin = _MARGIN_PENALTY_MAX * (1.0 - margin / min_margin)
            margin_ambiguous = True
        elif min_margin == 0.0 and margin == 0.0:
            pi_margin = 0.0
            margin_ambiguous = True
        else:
            pi_margin = 0.0
            margin_ambiguous = False
    else:
        s2 = None
        margin = 1.0
        pi_margin = 0.0
        margin_ambiguous = False

    boundary_category, ambiguous_boundary, boundary_or_clip_penalty = (
        _classify_boundary_category(winner.touching_edges, is_clipped=winner.is_clipped)
    )

    c_raw = min(1.0, max(0.0, s1 - pi_margin - boundary_or_clip_penalty))
    if winner.is_clipped:
        confidence = min(c_raw, max(0.0, conf_thresh - 0.01))
    else:
        confidence = c_raw

    if confidence >= conf_thresh:
        confidence_level = "high"
    elif confidence >= rev_thresh:
        confidence_level = "intermediate"
    else:
        confidence_level = "low"

    uncertainty_flags: list[str] = []
    if winner.is_clipped:
        uncertainty_flags.append("confirmed_clipping")
    if ambiguous_boundary:
        uncertainty_flags.append("ambiguous_boundary_contact")
    if margin_ambiguous:
        uncertainty_flags.append("low_margin_over_distinct_competitor")
    if not contrast_available:
        uncertainty_flags.append("missing_contrast_evidence")

    is_confident = (confidence >= conf_thresh) and (len(uncertainty_flags) == 0)
    needs_manual_review = not is_confident

    reasons = [
        f"heuristic confidence={confidence:.3f} ({confidence_level}; "
        f"top_score={s1:.3f}, thresholds=[review={rev_thresh:.2f}, confident={conf_thresh:.2f}])"
    ]
    if s2 is not None:
        reasons.append(
            f"distinct competitor margin={margin:.3f} (runner_up_score={s2:.3f}, "
            f"min_margin={min_margin:.2f}, penalty={pi_margin:.3f})"
        )
    if boundary_category in {"single_edge", "adjacent_edges"}:
        reasons.append(
            f"informational boundary contact ({boundary_category}: "
            f"{', '.join(winner.touching_edges)}); no penalty applied"
        )
    elif boundary_category == "opposing_or_multi_edge":
        reasons.append(
            f"ambiguous boundary contact ({', '.join(winner.touching_edges)}); "
            f"penalty={_BOUNDARY_AMBIGUITY_PENALTY:.2f}, manual review required"
        )
    elif boundary_category == "confirmed_clipped":
        reasons.append(
            f"confirmed clipping detected (touching_edges={', '.join(winner.touching_edges) or 'none'}); "
            "automatic acceptance blocked, manual review required"
        )
    if not contrast_available:
        reasons.append(
            "missing_contrast_evidence: neither image nor PreprocessedFrame supplied; "
            "manual review required"
        )
    if confidence_level in {"intermediate", "low"} and not uncertainty_flags:
        reasons.append(
            f"confidence level '{confidence_level}' below confident_threshold={conf_thresh:.2f}; "
            "manual review required"
        )

    return ConfidenceAssessment(
        confidence=float(confidence),
        confidence_level=confidence_level,
        is_confident=bool(is_confident),
        needs_manual_review=bool(needs_manual_review),
        margin_over_runner_up=float(margin),
        distinct_competitor_score=s2,
        boundary_category=boundary_category,
        uncertainty_flags=tuple(uncertainty_flags),
        reasons=reasons,
    )


def build_manual_inset_quad(
    working_shape: tuple[int, int],
    *,
    inset_ratio: float = 0.10,
) -> np.ndarray:
    """Construct canonical (4, 2) float64 inset rectangle in working-frame space."""
    if not isinstance(working_shape, (tuple, list)) or len(working_shape) != 2:
        raise GeometryError(f"Expected 2-tuple working_shape, got {working_shape!r}.")
    h_work, w_work = working_shape[0], working_shape[1]
    if not is_int(h_work) or not is_int(w_work) or h_work <= 0 or w_work <= 0:
        raise GeometryError(f"working_shape dimensions must be positive ints, got {working_shape!r}.")
    if not is_real_number(inset_ratio) or not (0.0 < float(inset_ratio) < 0.5):
        raise ConfigurationError(
            f"manual_default_inset_ratio must be in (0, 0.5), got {inset_ratio!r}."
        )

    ratio = float(inset_ratio)
    dx = ratio * float(w_work - 1)
    dy = ratio * float(h_work - 1)
    x0 = dx
    x1 = float(w_work - 1) - dx
    y0 = dy
    y1 = float(h_work - 1) - dy
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _draw_ranked_overlay(
    working_bgr: np.ndarray,
    ranked_candidates: Sequence[QuadCandidate],
) -> np.ndarray:
    """Render ranked candidates with top winner in green and runners-up in orange."""
    canvas = np.array(working_bgr, dtype=np.uint8, copy=True, order="C")
    for idx, cand in enumerate(ranked_candidates):
        pts = np.round(cand.corners).astype(np.int32).reshape(-1, 1, 2)
        color = (0, 220, 0) if idx == 0 else (255, 180, 0)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    return canvas


def rank_and_select_document(
    candidates_or_result: CandidateDetectionResult | Sequence[QuadCandidate],
    edge_map: np.ndarray,
    image: np.ndarray | None = None,
    *,
    frame: PreprocessedFrame | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
    fallback_to_manual: bool | None = None,
    raise_on_empty: bool = False,
) -> DetectionResult:
    """Rank Phase 4 candidates, estimate heuristic confidence, and build DetectionResult."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )
    if fallback_to_manual is not None and not isinstance(fallback_to_manual, bool):
        raise ConfigurationError(
            f"fallback_to_manual must be a boolean or None, got {fallback_to_manual!r}."
        )
    if not isinstance(raise_on_empty, bool):
        raise ConfigurationError(
            f"raise_on_empty must be a boolean, got {raise_on_empty!r}."
        )

    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    params = _resolve_scoring_params(cfg)
    edge_u8, working_shape, padding_px = validate_binary_edge_map(edge_map, frame=frame)
    working_image, image_source = _resolve_working_image(
        image, frame, working_shape=working_shape, padding_px=padding_px
    )
    contrast_available = image_source != "missing_image"

    if isinstance(candidates_or_result, CandidateDetectionResult):
        raw_candidates = candidates_or_result.candidates
        upstream_reasons = list(candidates_or_result.reasons)
        upstream_timings = dict(candidates_or_result.timing_ms)
    elif isinstance(candidates_or_result, Sequence) and not isinstance(
        candidates_or_result, (str, bytes)
    ):
        raw_candidates = candidates_or_result
        upstream_reasons = []
        upstream_timings = {}
    else:
        raise GeometryError(
            "candidates_or_result must be CandidateDetectionResult or a sequence of QuadCandidate."
        )

    eff_fallback = (
        fallback_to_manual
        if fallback_to_manual is not None
        else params["fallback_to_manual"]
    )

    if not raw_candidates:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings = dict(upstream_timings)
        timings["scoring"] = elapsed_ms
        if artifacts is not None:
            artifacts.stage_timings_ms["scoring"] = elapsed_ms

        if raise_on_empty:
            raise DetectionFailedError(
                "No valid quadrilateral document boundary detected.",
                context={"working_shape": working_shape, "fallback_to_manual": eff_fallback},
            )

        reasons = list(upstream_reasons)
        if eff_fallback:
            corners_work = build_manual_inset_quad(
                working_shape, inset_ratio=params["manual_default_inset_ratio"]
            )
            corners_full = (
                frame.map_working_to_full_res(corners_work, clip=True)
                if frame is not None
                else None
            )
            reasons.append(
                f"automatic detection failed (0 valid candidates); generated manual "
                f"{int(round(params['manual_default_inset_ratio'] * 100))}% inset fallback "
                "quad (fallback_used=True, success=False)"
            )
            fallback_used = True
        else:
            corners_work = None
            corners_full = None
            reasons.append(
                "automatic detection failed (0 valid candidates); manual fallback disabled "
                "(fallback_used=False, success=False)"
            )
            fallback_used = False

        return DetectionResult(
            success=False,
            corners_working=corners_work,
            corners_full_res=corners_full,
            confidence=0.0,
            is_confident=False,
            needs_manual_review=True,
            touches_boundary=False,
            is_clipped=False,
            selected_candidate=None,
            candidates=[],
            reasons=reasons,
            fallback_used=fallback_used,
            timing_ms=timings,
        )

    dist = _build_distance_map(edge_u8)
    scored = [
        _score_candidate_internal(
            cand,
            edge_u8,
            working_image,
            working_shape=working_shape,
            padding_px=padding_px,
            frame=frame,
            params=params,
            distance_map=dist,
            contrast_available=contrast_available,
        )
        for cand in raw_candidates
    ]
    ranked = sorted(scored, key=_ranked_sort_key)

    assessment = estimate_confidence(
        ranked, config=cfg, contrast_available=contrast_available
    )
    winner = ranked[0]
    corners_work = np.array(winner.corners, dtype=np.float64, copy=True)
    corners_full = (
        frame.map_working_to_full_res(corners_work, clip=True)
        if frame is not None
        else None
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    timings = dict(upstream_timings)
    timings["scoring"] = elapsed_ms
    if artifacts is not None:
        artifacts.stage_timings_ms["scoring"] = elapsed_ms
        if frame is not None and frame.working_bgr is not None:
            artifacts.contour_overlay = _draw_ranked_overlay(frame.working_bgr, ranked)

    reasons = [*upstream_reasons, *assessment.reasons]

    return DetectionResult(
        success=True,
        corners_working=corners_work,
        corners_full_res=corners_full,
        confidence=assessment.confidence,
        is_confident=assessment.is_confident,
        needs_manual_review=assessment.needs_manual_review,
        touches_boundary=bool(winner.touches_boundary),
        is_clipped=bool(winner.is_clipped),
        selected_candidate=winner,
        candidates=ranked,
        reasons=reasons,
        fallback_used=False,
        timing_ms=timings,
    )


def detect_document(
    edge_map: np.ndarray,
    image: np.ndarray | None = None,
    *,
    frame: PreprocessedFrame | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
    fallback_to_manual: bool | None = None,
    raise_on_empty: bool = False,
    **detect_kwargs: Any,
) -> DetectionResult:
    """Execute Phase 4 candidate detection followed by Phase 5 ranking & confidence."""
    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    _resolve_scoring_params(cfg)
    edge_u8, working_shape, padding_px = validate_binary_edge_map(edge_map, frame=frame)
    _resolve_working_image(
        image, frame, working_shape=working_shape, padding_px=padding_px
    )

    cand_result = detect_quad_candidates(
        edge_u8,
        frame=frame,
        config=cfg,
        artifacts=artifacts,
        raise_on_empty=raise_on_empty,
        **detect_kwargs,
    )
    det_result = rank_and_select_document(
        cand_result,
        edge_u8,
        image=image,
        frame=frame,
        config=cfg,
        artifacts=artifacts,
        fallback_to_manual=fallback_to_manual,
        raise_on_empty=raise_on_empty,
    )

    total_ms = (time.perf_counter() - t0) * 1000.0
    det_result.timing_ms["detection"] = total_ms
    if artifacts is not None:
        artifacts.stage_timings_ms["detection"] = total_ms
    return det_result


__all__ = [
    "EdgeSupportDetails",
    "ConfidenceAssessment",
    "analyze_edge_support",
    "compute_edge_support",
    "compute_rectangularity_score",
    "compute_contrast_score",
    "compute_angle_orthogonality_score",
    "compute_area_prior_score",
    "score_candidate",
    "rank_candidates",
    "estimate_confidence",
    "build_manual_inset_quad",
    "rank_and_select_document",
    "detect_document",
]
