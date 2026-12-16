"""Reproducible evaluation engine and experiment protocol for classical scanning (Phase 11).

Evaluates ``DocumentScannerPipeline`` detections against frozen ground-truth
annotations in full-resolution EXIF-corrected image coordinates while enforcing:

- Strict convex quadrilateral geometry validation prior to analytical IoU.
- Zero-score enforcement for failed detections, fallback inset quads, missing
  predictions, and geometrically invalid predictions.
- Dihedral-invariant (all 8 cyclic shifts and reversals) corner localization
  error metrics (MCE, MaxCE, RMSE, and diagonal-normalized NMCE).
- Strict separation between standard 4-corner documents and clipped polygons.
- Stage-wise wall-clock timing via ``time.perf_counter()`` with image loading
  timed separately and unavailable stage timings preserved as ``None``.
- Read-only frozen manifest verification gating via Step 5 utilities.
- Authoritative Exp1–Exp6 protocol schema validation without fabricating
  unapproved threshold or weight overrides.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml

from src.detection.geometry import (
    compute_convex_quad_iou,
    order_quad_cyclic,
    polygon_signed_area,
)
from src.preprocessing.loader import load_image
from src.scanner.pipeline import DocumentScannerPipeline
from src.utils.config import get_config_value, load_config, validate_config
from src.utils.environment import inspect_environment
from src.utils.exceptions import ConfigurationError, GeometryError, ScannerError
from src.utils.paths import get_project_root
from src.utils.types import DetectionResult, PipelineArtifacts


DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = (0.75, 0.85, 0.90)
DEFAULT_CONFIDENCE_BINS: tuple[float, ...] = (0.0, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0)
DEFAULT_STRATIFICATION_FIELDS: tuple[str, ...] = (
    "document_orientation_deg",
    "position_category",
    "lighting_condition",
    "background_type",
    "exif_stratum",
    "touches_boundary",
    "aspect_category",
)

STAGE_TIMING_KEYS: tuple[str, ...] = (
    "image_loading",
    "preprocessing",
    "sobel",
    "canny",
    "edge_detection",
    "morphology",
    "contours",
    "hough",
    "contour_extraction",
    "detection_candidates",
    "scoring",
    "detection",
    "transformation",
    "enhancement",
    "scanner_total",
    "total_pipeline",
)

VALID_DETECTION_OUTCOMES: frozenset[str] = frozenset(
    {
        "valid_success",
        "invalid_prediction",
        "missing_prediction",
        "fallback_failure",
        "failed_detection",
    }
)

AUTHORITATIVE_EXPERIMENT_DIRS: dict[str, str] = {
    "exp1": "experiments/exp1_edge_detection",
    "exp2": "experiments/exp2_canny_parameters",
    "exp3": "experiments/exp3_blur_parameters",
    "exp4": "experiments/exp4_morphology",
    "exp5": "experiments/exp5_thresholding",
    "exp6": "experiments/exp6_detection_evaluation",
}


@dataclass(frozen=True, slots=True)
class CornerErrorMetrics:
    """Dihedral-invariant corner localization errors for one valid 4-corner match."""

    mce_px: float
    max_ce_px: float
    rmse_px: float
    nmce: float
    image_diagonal_px: float
    per_corner_error_px: tuple[float, float, float, float]
    alignment_reversed: bool
    alignment_shift: int


@dataclass(frozen=True, slots=True)
class SampleEvaluationResult:
    """Per-image evaluation record preserving standard vs. clipped semantics."""

    sample_id: str
    filename: str
    image_width: int
    image_height: int
    is_clipped: bool
    gt_vertex_count: int
    outcome: str
    is_valid_prediction: bool
    pipeline_success: bool
    fallback_used: bool
    selected_source: str | None
    confidence: float
    is_confident: bool
    needs_manual_review: bool
    det_touches_boundary: bool
    det_is_clipped: bool
    iou: float | None
    acc_at_thresholds: dict[str, bool] | None
    corner_errors: CornerErrorMetrics | None
    invalid_reason: str | None
    timings_ms: dict[str, float | None]
    attributes: dict[str, Any] = field(default_factory=dict)
    gt_clipped_edges: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-sample record into a JSON-safe dictionary."""
        return {
            "sample_id": self.sample_id,
            "filename": self.filename,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "is_clipped": self.is_clipped,
            "gt_vertex_count": self.gt_vertex_count,
            "outcome": self.outcome,
            "is_valid_prediction": self.is_valid_prediction,
            "pipeline_success": self.pipeline_success,
            "fallback_used": self.fallback_used,
            "selected_source": self.selected_source,
            "confidence": self.confidence,
            "is_confident": self.is_confident,
            "needs_manual_review": self.needs_manual_review,
            "det_touches_boundary": self.det_touches_boundary,
            "det_is_clipped": self.det_is_clipped,
            "iou": self.iou,
            "acc_at_thresholds": dict(self.acc_at_thresholds) if self.acc_at_thresholds is not None else None,
            "corner_errors": asdict(self.corner_errors) if self.corner_errors is not None else None,
            "invalid_reason": self.invalid_reason,
            "timings_ms": dict(self.timings_ms),
            "attributes": dict(self.attributes),
            "gt_clipped_edges": list(self.gt_clipped_edges),
        }


@dataclass(frozen=True, slots=True)
class ExperimentDefinition:
    """Validated experiment specification aligned with Phase 11 protocol governance."""

    experiment_id: str
    objective: str
    independent_variable: str
    controlled_variables: tuple[str, ...]
    config_overrides: dict[str, Any] = field(default_factory=dict)
    dataset_manifest_version: str = "1.0.0"
    result_subdir: str = ""
    status: str = "ready"

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "objective": self.objective,
            "independent_variable": self.independent_variable,
            "controlled_variables": list(self.controlled_variables),
            "config_overrides": copy.deepcopy(self.config_overrides),
            "dataset_manifest_version": self.dataset_manifest_version,
            "result_subdir": self.result_subdir,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Validated configuration governing a reproducible dataset evaluation run."""

    manifest_path: str = "results/metrics/personal_dataset_manifest.json"
    verify_manifest: bool = True
    expected_dataset_version: str = "1.0.0"
    output_dir: str = "results/metrics/evaluation"
    iou_thresholds: tuple[float, ...] = DEFAULT_IOU_THRESHOLDS
    confidence_bins: tuple[float, ...] = DEFAULT_CONFIDENCE_BINS
    stratification_fields: tuple[str, ...] = DEFAULT_STRATIFICATION_FIELDS
    max_upload_size_mb: float = 100.0
    include_sobel: bool = False
    run_full_scan: bool = False
    enhance_on_scan: bool = True
    coordinate_mode: str = "origin"
    bounds_tolerance_px: float = 1.0
    experiments: dict[str, ExperimentDefinition] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": self.manifest_path,
            "verify_manifest": self.verify_manifest,
            "expected_dataset_version": self.expected_dataset_version,
            "output_dir": self.output_dir,
            "iou_thresholds": list(self.iou_thresholds),
            "confidence_bins": list(self.confidence_bins),
            "stratification_fields": list(self.stratification_fields),
            "max_upload_size_mb": self.max_upload_size_mb,
            "include_sobel": self.include_sobel,
            "run_full_scan": self.run_full_scan,
            "enhance_on_scan": self.enhance_on_scan,
            "coordinate_mode": self.coordinate_mode,
            "bounds_tolerance_px": self.bounds_tolerance_px,
        }


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _deep_merge_dicts(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``base`` updated recursively from ``overrides``."""
    merged = copy.deepcopy(base)
    for key, val in overrides.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _format_acc_key(threshold: float) -> str:
    return f"acc_at_{threshold:.2f}"


def validate_convex_quad(
    corners: Any,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
    bounds_tolerance_px: float = 1.0,
) -> tuple[np.ndarray | None, str | None]:
    """Validate that ``corners`` is a strictly convex, non-self-intersecting (4, 2) quad.

    Returns ``(canonical_float64_quad, None)`` when valid or ``(None, reason)``.
    """
    if not _is_real(bounds_tolerance_px) or float(bounds_tolerance_px) < 0.0:
        raise ConfigurationError(f"bounds_tolerance_px must be >= 0, got {bounds_tolerance_px!r}.")

    try:
        pts = np.asarray(corners, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None, "non_numeric_coordinates"

    if pts.shape != (4, 2):
        return None, f"expected_shape_4x2_got_{pts.shape}"
    if not np.all(np.isfinite(pts)):
        return None, "non_finite_coordinates"

    if image_width is not None or image_height is not None:
        if (
            image_width is None
            or image_height is None
            or isinstance(image_width, bool)
            or isinstance(image_height, bool)
            or int(image_width) <= 0
            or int(image_height) <= 0
        ):
            raise GeometryError(
                f"Invalid image dimensions for bounds validation: {(image_width, image_height)!r}"
            )
        tol = float(bounds_tolerance_px)
        min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
        min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
        if min_x < -tol or min_y < -tol or max_x > float(image_width) + tol or max_y > float(image_height) + tol:
            return None, "coordinates_out_of_image_bounds"

    try:
        ordered = order_quad_cyclic(pts, validate_input_order=True)
    except GeometryError as exc:
        return None, f"invalid_convex_quad:{exc}"

    if abs(polygon_signed_area(ordered)) <= 1e-6:
        return None, "degenerate_zero_area"

    return ordered, None


def compute_quad_iou_strict(
    pred_corners: Any,
    gt_corners: Any,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
    bounds_tolerance_px: float = 1.0,
) -> tuple[float, bool, str | None]:
    """Compute exact analytical convex quadrilateral IoU with strict pre-validation.

    Raises ``GeometryError`` if ``gt_corners`` is malformed or non-convex.
    Returns ``(0.0, False, reason)`` if ``pred_corners`` fails geometry or bounds checks.
    """
    gt_valid, gt_reason = validate_convex_quad(
        gt_corners,
        image_width=image_width,
        image_height=image_height,
        bounds_tolerance_px=bounds_tolerance_px,
    )
    if gt_valid is None:
        raise GeometryError(f"Ground-truth quadrilateral is invalid: {gt_reason}")

    pred_valid, pred_reason = validate_convex_quad(
        pred_corners,
        image_width=image_width,
        image_height=image_height,
        bounds_tolerance_px=bounds_tolerance_px,
    )
    if pred_valid is None:
        return 0.0, False, pred_reason

    iou = compute_convex_quad_iou(pred_valid, gt_valid)
    return float(max(0.0, min(1.0, iou))), True, None


def compute_corner_localization_metrics(
    pred_corners: Any,
    gt_corners: Any,
    *,
    image_width: int,
    image_height: int,
) -> CornerErrorMetrics:
    """Compute dihedral-invariant corner localization errors in full-res pixel space.

    Evaluates all 8 symmetries of the square group $D_4$ (4 cyclic shifts across both
    forward and reversed GT sequences) to find the vertex correspondence minimizing MCE,
    then reports MCE, MaxCE, RMSE, and diagonal-normalized NMCE.
    """
    if (
        isinstance(image_width, bool)
        or isinstance(image_height, bool)
        or int(image_width) <= 0
        or int(image_height) <= 0
    ):
        raise GeometryError(
            f"image_width and image_height must be positive integers, got {(image_width, image_height)!r}."
        )

    pred_pts = np.asarray(pred_corners, dtype=np.float64)
    gt_pts = np.asarray(gt_corners, dtype=np.float64)
    if pred_pts.shape != (4, 2) or not np.all(np.isfinite(pred_pts)):
        raise GeometryError(f"Invalid pred_corners shape/finiteness: {pred_pts.shape}")
    if gt_pts.shape != (4, 2) or not np.all(np.isfinite(gt_pts)):
        raise GeometryError(f"Invalid gt_corners shape/finiteness: {gt_pts.shape}")

    diag = math.hypot(float(image_width), float(image_height))

    best_key: tuple[float, float, float, int, int] | None = None
    best_result: CornerErrorMetrics | None = None

    for rev_flag, seq_gt in ((False, gt_pts), (True, gt_pts[::-1])):
        for shift in range(4):
            aligned_gt = np.roll(seq_gt, shift=shift, axis=0)
            dists = np.linalg.norm(pred_pts - aligned_gt, axis=1)
            mce = float(np.mean(dists))
            rmse = float(math.sqrt(float(np.mean(np.square(dists)))))
            max_ce = float(np.max(dists))
            cand_key = (mce, rmse, max_ce, 1 if rev_flag else 0, shift)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_result = CornerErrorMetrics(
                    mce_px=mce,
                    max_ce_px=max_ce,
                    rmse_px=rmse,
                    nmce=mce / diag,
                    image_diagonal_px=diag,
                    per_corner_error_px=(
                        float(dists[0]),
                        float(dists[1]),
                        float(dists[2]),
                        float(dists[3]),
                    ),
                    alignment_reversed=rev_flag,
                    alignment_shift=shift,
                )

    assert best_result is not None
    return best_result


def _extract_sample_timings(
    artifacts: PipelineArtifacts | None,
    *,
    image_loading_ms: float | None,
    total_pipeline_ms: float | None,
) -> dict[str, float | None]:
    """Build per-sample timing dictionary, preserving missing stages as ``None``."""
    stage_map = artifacts.stage_timings_ms if artifacts is not None else {}

    def _opt(key: str) -> float | None:
        val = stage_map.get(key)
        return float(val) if _is_real(val) and float(val) >= 0.0 else None

    canny_ms = _opt("canny")
    sobel_ms = _opt("sobel")
    contours_ms = _opt("contours")
    hough_ms = _opt("hough")

    # Preserve None rather than substituting 0.0 if a component stage was skipped or unavailable
    if canny_ms is not None and sobel_ms is not None:
        edge_ms: float | None = canny_ms + sobel_ms
    else:
        edge_ms = canny_ms

    if contours_ms is not None and hough_ms is not None:
        contour_extract_ms: float | None = contours_ms + hough_ms
    else:
        contour_extract_ms = contours_ms

    return {
        "image_loading": float(image_loading_ms) if _is_real(image_loading_ms) else None,
        "preprocessing": _opt("preprocessing"),
        "sobel": sobel_ms,
        "canny": canny_ms,
        "edge_detection": edge_ms,
        "morphology": _opt("morphology"),
        "contours": contours_ms,
        "hough": hough_ms,
        "contour_extraction": contour_extract_ms,
        "detection_candidates": _opt("detection_candidates"),
        "scoring": _opt("scoring"),
        "detection": _opt("detection"),
        "transformation": _opt("transformation"),
        "enhancement": _opt("enhancement"),
        "scanner_total": _opt("scanner_total"),
        "total_pipeline": float(total_pipeline_ms) if _is_real(total_pipeline_ms) else None,
    }


def evaluate_detection_sample(
    detection: DetectionResult,
    *,
    sample_id: str,
    filename: str,
    image_width: int,
    image_height: int,
    gt_corners: Sequence[Sequence[float]] | np.ndarray,
    is_clipped: bool = False,
    gt_clipped_edges: Sequence[str] = (),
    attributes: Mapping[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
    image_loading_ms: float | None = None,
    total_pipeline_ms: float | None = None,
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
    bounds_tolerance_px: float = 1.0,
) -> SampleEvaluationResult:
    """Evaluate one ``DetectionResult`` against full-res EXIF-corrected ground truth."""
    if not isinstance(detection, DetectionResult):
        raise GeometryError(f"Expected DetectionResult, got {type(detection).__name__}.")
    if (
        isinstance(image_width, bool)
        or isinstance(image_height, bool)
        or int(image_width) <= 0
        or int(image_height) <= 0
    ):
        raise GeometryError(f"Invalid image dimensions {(image_width, image_height)!r}.")

    gt_arr = np.asarray(gt_corners, dtype=np.float64)
    if gt_arr.ndim != 2 or gt_arr.shape[1] != 2 or not np.all(np.isfinite(gt_arr)):
        raise GeometryError(f"Sample {sample_id}: invalid ground-truth coordinates shape {gt_arr.shape}.")

    if is_clipped:
        if gt_arr.shape[0] < 3:
            raise GeometryError(
                f"Clipped sample {sample_id} requires >= 3 GT vertices, got {gt_arr.shape[0]}."
            )
    else:
        gt_valid, gt_err = validate_convex_quad(
            gt_arr,
            image_width=int(image_width),
            image_height=int(image_height),
            bounds_tolerance_px=bounds_tolerance_px,
        )
        if gt_valid is None:
            raise GeometryError(f"Standard sample {sample_id} has invalid GT quad: {gt_err}")

    selected_src = (
        str(detection.selected_candidate.source)
        if detection.selected_candidate is not None
        else None
    )
    confidence = float(detection.confidence) if _is_real(detection.confidence) else 0.0
    timings_ms = _extract_sample_timings(
        artifacts,
        image_loading_ms=image_loading_ms,
        total_pipeline_ms=total_pipeline_ms,
    )

    # Strict outcome classification: fallback inset quads & failures never get IoU credit
    outcome: str
    is_valid_pred = False
    invalid_reason: str | None = None
    validated_pred: np.ndarray | None = None

    if detection.fallback_used or (not detection.success and detection.fallback_used):
        outcome = "fallback_failure"
        invalid_reason = "synthetic_fallback_quad_used"
    elif not detection.success:
        outcome = "failed_detection"
        invalid_reason = "detection_failed"
    elif detection.corners_full_res is None:
        outcome = "missing_prediction"
        invalid_reason = "corners_full_res_is_none"
    else:
        validated_pred, geom_err = validate_convex_quad(
            detection.corners_full_res,
            image_width=int(image_width),
            image_height=int(image_height),
            bounds_tolerance_px=bounds_tolerance_px,
        )
        if validated_pred is None:
            outcome = "invalid_prediction"
            invalid_reason = geom_err
        else:
            outcome = "valid_success"
            is_valid_pred = True

    if is_clipped:
        # Clipped samples are NEVER scored on 4-corner standard IoU or localization error
        return SampleEvaluationResult(
            sample_id=sample_id,
            filename=filename,
            image_width=int(image_width),
            image_height=int(image_height),
            is_clipped=True,
            gt_vertex_count=int(gt_arr.shape[0]),
            outcome=outcome,
            is_valid_prediction=is_valid_pred,
            pipeline_success=bool(detection.success),
            fallback_used=bool(detection.fallback_used),
            selected_source=selected_src,
            confidence=confidence,
            is_confident=bool(detection.is_confident),
            needs_manual_review=bool(detection.needs_manual_review),
            det_touches_boundary=bool(detection.touches_boundary),
            det_is_clipped=bool(detection.is_clipped),
            iou=None,
            acc_at_thresholds=None,
            corner_errors=None,
            invalid_reason=invalid_reason,
            timings_ms=timings_ms,
            attributes=dict(attributes or {}),
            gt_clipped_edges=tuple(str(e) for e in gt_clipped_edges),
        )

    if is_valid_pred and validated_pred is not None:
        iou_val, ok, err = compute_quad_iou_strict(
            validated_pred,
            gt_arr,
            image_width=int(image_width),
            image_height=int(image_height),
            bounds_tolerance_px=bounds_tolerance_px,
        )
        if not ok:
            iou_val = 0.0
            is_valid_pred = False
            outcome = "invalid_prediction"
            invalid_reason = err
            corner_err = None
        else:
            corner_err = compute_corner_localization_metrics(
                validated_pred,
                gt_arr,
                image_width=int(image_width),
                image_height=int(image_height),
            )
    else:
        iou_val = 0.0
        corner_err = None

    acc_map = {_format_acc_key(float(t)): bool(iou_val >= float(t)) for t in iou_thresholds}

    return SampleEvaluationResult(
        sample_id=sample_id,
        filename=filename,
        image_width=int(image_width),
        image_height=int(image_height),
        is_clipped=False,
        gt_vertex_count=4,
        outcome=outcome,
        is_valid_prediction=is_valid_pred,
        pipeline_success=bool(detection.success),
        fallback_used=bool(detection.fallback_used),
        selected_source=selected_src,
        confidence=confidence,
        is_confident=bool(detection.is_confident),
        needs_manual_review=bool(detection.needs_manual_review),
        det_touches_boundary=bool(detection.touches_boundary),
        det_is_clipped=bool(detection.is_clipped),
        iou=float(iou_val),
        acc_at_thresholds=acc_map,
        corner_errors=corner_err,
        invalid_reason=invalid_reason,
        timings_ms=timings_ms,
        attributes=dict(attributes or {}),
        gt_clipped_edges=tuple(str(e) for e in gt_clipped_edges),
    )


def _summarize_numeric(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "p95": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute tie-aware average ranks using NumPy only (no SciPy required)."""
    n = int(values.size)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    dx = x - float(np.mean(x))
    dy = y - float(np.mean(y))
    denom = math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy)))
    if denom <= 1e-12:
        return None
    return float(np.sum(dx * dy) / denom)


def _compute_confidence_iou_analysis(
    standard_samples: Sequence[SampleEvaluationResult],
    confidence_bins: Sequence[float],
) -> dict[str, Any]:
    """Analyze correspondence between detector confidence and localization IoU."""
    if not standard_samples:
        return {
            "sample_count": 0,
            "pearson_r": None,
            "spearman_rho": None,
            "bins": [],
            "by_is_confident": {},
            "by_detection_status": {},
        }

    confs = np.asarray([s.confidence for s in standard_samples], dtype=np.float64)
    ious = np.asarray([float(s.iou or 0.0) for s in standard_samples], dtype=np.float64)
    pearson_r = _pearson_corr(confs, ious)
    spearman_rho = _pearson_corr(_average_ranks(confs), _average_ranks(ious))

    bins_out: list[dict[str, Any]] = []
    n_bins = len(confidence_bins) - 1
    for idx in range(n_bins):
        lo = float(confidence_bins[idx])
        hi = float(confidence_bins[idx + 1])
        is_last = idx == (n_bins - 1)
        if is_last:
            members = [s for s in standard_samples if lo <= s.confidence <= hi + 1e-9]
        else:
            members = [s for s in standard_samples if lo <= s.confidence < hi]

        member_ious = [float(m.iou or 0.0) for m in members]
        member_confs = [float(m.confidence) for m in members]
        valid_cnt = sum(1 for m in members if m.is_valid_prediction)
        bins_out.append(
            {
                "bin_range": [lo, hi],
                "bin_label": f"[{lo:.2f}, {hi:.2f}{']' if is_last else ')'}",
                "count": len(members),
                "valid_count": valid_cnt,
                "failed_or_invalid_count": len(members) - valid_cnt,
                "mean_confidence": float(np.mean(member_confs)) if member_confs else None,
                "mean_iou": float(np.mean(member_ious)) if member_ious else None,
                "acc_at_0.75": (
                    sum(1 for v in member_ious if v >= 0.75) / float(len(members))
                    if members
                    else None
                ),
                "acc_at_0.85": (
                    sum(1 for v in member_ious if v >= 0.85) / float(len(members))
                    if members
                    else None
                ),
            }
        )

    by_confident: dict[str, dict[str, Any]] = {}
    for flag, label in ((True, "confident"), (False, "not_confident")):
        grp = [s for s in standard_samples if s.is_confident is flag]
        grp_ious = [float(s.iou or 0.0) for s in grp]
        grp_confs = [float(s.confidence) for s in grp]
        by_confident[label] = {
            "count": len(grp),
            "valid_count": sum(1 for s in grp if s.is_valid_prediction),
            "mean_confidence": float(np.mean(grp_confs)) if grp_confs else None,
            "mean_iou": float(np.mean(grp_ious)) if grp_ious else None,
        }

    succ_grp = [s for s in standard_samples if s.is_valid_prediction]
    fail_grp = [s for s in standard_samples if not s.is_valid_prediction]
    by_status = {
        "successful": {
            "count": len(succ_grp),
            "mean_confidence": float(np.mean([s.confidence for s in succ_grp])) if succ_grp else None,
            "mean_iou": float(np.mean([float(s.iou or 0.0) for s in succ_grp])) if succ_grp else None,
        },
        "unsuccessful": {
            "count": len(fail_grp),
            "mean_confidence": float(np.mean([s.confidence for s in fail_grp])) if fail_grp else None,
            "mean_iou": float(np.mean([float(s.iou or 0.0) for s in fail_grp])) if fail_grp else None,
        },
    }

    return {
        "sample_count": len(standard_samples),
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "bins": bins_out,
        "by_is_confident": by_confident,
        "by_detection_status": by_status,
    }


def aggregate_timings(samples: Sequence[SampleEvaluationResult]) -> dict[str, Any]:
    """Aggregate per-stage timings, preserving unavailable stages cleanly."""
    total_n = len(samples)
    stages_out: dict[str, Any] = {}
    for key in STAGE_TIMING_KEYS:
        vals = [float(s.timings_ms[key]) for s in samples if s.timings_ms.get(key) is not None]
        if not vals:
            stages_out[key] = {
                "status": "unavailable",
                "available_count": 0,
                "unavailable_count": total_n,
                "mean_ms": None,
                "median_ms": None,
                "std_ms": None,
                "min_ms": None,
                "max_ms": None,
                "p95_ms": None,
            }
        else:
            stats = _summarize_numeric(vals)
            stages_out[key] = {
                "status": "available" if len(vals) == total_n else "partial",
                "available_count": len(vals),
                "unavailable_count": total_n - len(vals),
                "mean_ms": stats["mean"],
                "median_ms": stats["median"],
                "std_ms": stats["std"],
                "min_ms": stats["min"],
                "max_ms": stats["max"],
                "p95_ms": stats["p95"],
            }
    return {"sample_count": total_n, "stages": stages_out}


def aggregate_standard_metrics(
    standard_samples: Sequence[SampleEvaluationResult],
    *,
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
    confidence_bins: Sequence[float] = DEFAULT_CONFIDENCE_BINS,
) -> dict[str, Any]:
    """Compute aggregate detection, IoU, threshold accuracy, and corner errors."""
    n = len(standard_samples)
    if n == 0:
        return {
            "total_samples": 0,
            "detection_outcomes": {k: 0 for k in sorted(VALID_DETECTION_OUTCOMES)} | {"hough_selected_count": 0},
            "valid_detection_rate": None,
            "pipeline_success_rate": None,
            "fallback_rate": None,
            "failure_rate": None,
            "iou": {"all_samples": _summarize_numeric([]), "valid_predictions_only": _summarize_numeric([])},
            "accuracy_at_thresholds": {_format_acc_key(float(t)): None for t in iou_thresholds},
            "corner_localization_errors": {
                "valid_prediction_count": 0,
                "excluded_failed_or_invalid_count": 0,
                "mce_px": _summarize_numeric([]),
                "max_ce_px": _summarize_numeric([]),
                "rmse_px": _summarize_numeric([]),
                "nmce": _summarize_numeric([]),
            },
            "confidence_vs_iou": _compute_confidence_iou_analysis([], confidence_bins),
            "timings": aggregate_timings([]),
        }

    outcomes = {k: sum(1 for s in standard_samples if s.outcome == k) for k in sorted(VALID_DETECTION_OUTCOMES)}
    hough_used = sum(
        1 for s in standard_samples if s.is_valid_prediction and s.selected_source == "hough_lines"
    )
    valid_cnt = outcomes["valid_success"]
    pipeline_succ_cnt = sum(1 for s in standard_samples if s.pipeline_success and not s.fallback_used)

    all_ious = [float(s.iou or 0.0) for s in standard_samples]
    valid_samples = [s for s in standard_samples if s.is_valid_prediction]
    valid_ious = [float(s.iou or 0.0) for s in valid_samples]

    # Failed & invalid predictions remain in the denominator with IoU = 0.0
    acc_thresholds = {
        _format_acc_key(float(t)): sum(1 for v in all_ious if v >= float(t)) / float(n)
        for t in iou_thresholds
    }

    valid_ce = [s.corner_errors for s in valid_samples if s.corner_errors is not None]
    corner_errors_summary = {
        "valid_prediction_count": len(valid_ce),
        "excluded_failed_or_invalid_count": n - len(valid_ce),
        "mce_px": _summarize_numeric([c.mce_px for c in valid_ce]),
        "max_ce_px": _summarize_numeric([c.max_ce_px for c in valid_ce]),
        "rmse_px": _summarize_numeric([c.rmse_px for c in valid_ce]),
        "nmce": _summarize_numeric([c.nmce for c in valid_ce]),
    }

    return {
        "total_samples": n,
        "detection_outcomes": {**outcomes, "hough_selected_count": hough_used},
        "valid_detection_rate": valid_cnt / float(n),
        "pipeline_success_rate": pipeline_succ_cnt / float(n),
        "fallback_rate": outcomes["fallback_failure"] / float(n),
        "failure_rate": (n - valid_cnt) / float(n),
        "iou": {
            "all_samples": _summarize_numeric(all_ious),
            "valid_predictions_only": _summarize_numeric(valid_ious),
        },
        "accuracy_at_thresholds": acc_thresholds,
        "corner_localization_errors": corner_errors_summary,
        "confidence_vs_iou": _compute_confidence_iou_analysis(standard_samples, confidence_bins),
        "timings": aggregate_timings(standard_samples),
    }


def aggregate_clipped_metrics(clipped_samples: Sequence[SampleEvaluationResult]) -> dict[str, Any]:
    """Summarize detection outcomes separately for genuinely clipped documents."""
    n = len(clipped_samples)
    outcomes = {k: sum(1 for s in clipped_samples if s.outcome == k) for k in sorted(VALID_DETECTION_OUTCOMES)}
    return {
        "total_clipped": n,
        "standard_4_corner_metrics_excluded": True,
        "detection_outcomes": outcomes,
        "flagged_is_clipped_count": sum(1 for s in clipped_samples if s.det_is_clipped),
        "flagged_touches_boundary_count": sum(1 for s in clipped_samples if s.det_touches_boundary),
        "flagged_needs_manual_review_count": sum(1 for s in clipped_samples if s.needs_manual_review),
        "timings": aggregate_timings(clipped_samples),
        "samples": [s.to_dict() for s in clipped_samples],
    }


def aggregate_by_condition(
    standard_samples: Sequence[SampleEvaluationResult],
    clipped_samples: Sequence[SampleEvaluationResult],
    *,
    stratification_fields: Sequence[str] = DEFAULT_STRATIFICATION_FIELDS,
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
    confidence_bins: Sequence[float] = DEFAULT_CONFIDENCE_BINS,
) -> dict[str, Any]:
    """Compute stratified metrics over ground-truth annotation attributes."""
    stratified: dict[str, dict[str, Any]] = {}
    for field_name in stratification_fields:
        groups: dict[str, list[SampleEvaluationResult]] = {}
        for sample in standard_samples:
            raw_val = sample.attributes.get(field_name)
            label = "unknown" if raw_val is None or raw_val == "" else str(raw_val)
            groups.setdefault(label, []).append(sample)

        field_summary: dict[str, Any] = {}
        for label in sorted(groups.keys()):
            sub = aggregate_standard_metrics(
                groups[label],
                iou_thresholds=iou_thresholds,
                confidence_bins=confidence_bins,
            )
            field_summary[label] = {
                "sample_count": sub["total_samples"],
                "valid_detection_rate": sub["valid_detection_rate"],
                "fallback_rate": sub["fallback_rate"],
                "mean_iou": sub["iou"]["all_samples"]["mean"],
                "median_iou": sub["iou"]["all_samples"]["median"],
                "accuracy_at_thresholds": sub["accuracy_at_thresholds"],
                "mean_mce_px": sub["corner_localization_errors"]["mce_px"]["mean"],
                "mean_nmce": sub["corner_localization_errors"]["nmce"]["mean"],
                "detection_outcomes": sub["detection_outcomes"],
            }
        stratified[field_name] = field_summary

    stratified["standard_vs_clipped"] = {
        "standard": {
            "sample_count": len(standard_samples),
            "valid_detection_rate": (
                sum(1 for s in standard_samples if s.is_valid_prediction) / float(len(standard_samples))
                if standard_samples
                else None
            ),
            "four_corner_evaluated": True,
        },
        "clipped": {
            "sample_count": len(clipped_samples),
            "pipeline_success_count": sum(1 for s in clipped_samples if s.is_valid_prediction),
            "flagged_needs_manual_review_count": sum(
                1 for s in clipped_samples if s.needs_manual_review
            ),
            "four_corner_evaluated": False,
        },
    }
    return stratified


def validate_experiment_definition(
    exp_id: str,
    raw: Mapping[str, Any],
    *,
    base_config: dict[str, Any],
) -> ExperimentDefinition:
    """Validate an experiment definition and any candidate pipeline config overrides."""
    if not isinstance(exp_id, str) or not exp_id.strip():
        raise ConfigurationError(f"Invalid experiment_id: {exp_id!r}")
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"Experiment {exp_id!r} definition must be a mapping.")

    objective = raw.get("objective")
    indep = raw.get("independent_variable")
    controlled = raw.get("controlled_variables", [])
    status = str(raw.get("status", "ready")).strip()
    if status not in {"ready", "pending_authoritative_definition"}:
        raise ConfigurationError(
            f"Experiment {exp_id!r} invalid status={status!r}; expected 'ready' or 'pending_authoritative_definition'."
        )
    if not isinstance(objective, str) or not objective.strip():
        raise ConfigurationError(f"Experiment {exp_id!r} requires a non-empty 'objective' string.")
    if not isinstance(indep, str) or not indep.strip():
        raise ConfigurationError(f"Experiment {exp_id!r} requires a non-empty 'independent_variable' string.")
    if not isinstance(controlled, Sequence) or isinstance(controlled, (str, bytes)):
        raise ConfigurationError(f"Experiment {exp_id!r} 'controlled_variables' must be a list of strings.")

    overrides = raw.get("config_overrides", {})
    if not isinstance(overrides, Mapping):
        raise ConfigurationError(f"Experiment {exp_id!r} 'config_overrides' must be a mapping.")
    if overrides:
        merged = _deep_merge_dicts(base_config, overrides)
        validate_config(merged)

    return ExperimentDefinition(
        experiment_id=exp_id.strip(),
        objective=objective.strip(),
        independent_variable=indep.strip(),
        controlled_variables=tuple(str(c) for c in controlled),
        config_overrides=copy.deepcopy(dict(overrides)),
        dataset_manifest_version=str(raw.get("dataset_manifest_version", "1.0.0")),
        result_subdir=str(raw.get("result_subdir", exp_id.strip())),
        status=status,
    )


def load_evaluation_config(config_path: Path | str) -> EvaluationConfig:
    """Load and strictly validate ``experiments/configs/evaluation_config.yaml``."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigurationError(f"Evaluation config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in evaluation config {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"Evaluation config {path} must define a YAML mapping.")

    thresholds = raw.get("iou_thresholds", list(DEFAULT_IOU_THRESHOLDS))
    if not isinstance(thresholds, Sequence) or isinstance(thresholds, (str, bytes)) or not thresholds:
        raise ConfigurationError("iou_thresholds must be a non-empty sequence of floats in (0, 1].")
    parsed_thresh: list[float] = []
    for t in thresholds:
        if not _is_real(t) or not (0.0 < float(t) <= 1.0):
            raise ConfigurationError(f"Each IoU threshold must be in (0, 1], got {t!r}.")
        parsed_thresh.append(float(t))
    if sorted(parsed_thresh) != parsed_thresh or len(set(parsed_thresh)) != len(parsed_thresh):
        raise ConfigurationError("iou_thresholds must be strictly increasing.")

    bins = raw.get("confidence_bins", list(DEFAULT_CONFIDENCE_BINS))
    if not isinstance(bins, Sequence) or isinstance(bins, (str, bytes)) or len(bins) < 2:
        raise ConfigurationError("confidence_bins must contain at least 2 increasing edges in [0, 1].")
    parsed_bins: list[float] = []
    for b in bins:
        if not _is_real(b) or not (0.0 <= float(b) <= 1.0):
            raise ConfigurationError(f"Confidence bin edge must be in [0, 1], got {b!r}.")
        parsed_bins.append(float(b))
    for i in range(len(parsed_bins) - 1):
        if parsed_bins[i + 1] <= parsed_bins[i]:
            raise ConfigurationError("confidence_bins must be strictly increasing.")

    strat_fields = raw.get("stratification_fields", list(DEFAULT_STRATIFICATION_FIELDS))
    if not isinstance(strat_fields, Sequence) or isinstance(strat_fields, (str, bytes)) or not strat_fields:
        raise ConfigurationError("stratification_fields must be a non-empty list of strings.")

    max_mb = raw.get("max_upload_size_mb", 100.0)
    if not _is_real(max_mb) or float(max_mb) <= 0.0:
        raise ConfigurationError(f"max_upload_size_mb must be > 0, got {max_mb!r}.")

    bounds_tol = raw.get("bounds_tolerance_px", 1.0)
    if not _is_real(bounds_tol) or float(bounds_tol) < 0.0:
        raise ConfigurationError(f"bounds_tolerance_px must be >= 0, got {bounds_tol!r}.")

    coord_mode = str(raw.get("coordinate_mode", "origin"))
    if coord_mode not in {"origin", "pixel_center"}:
        raise ConfigurationError(f"coordinate_mode must be 'origin' or 'pixel_center', got {coord_mode!r}.")

    for bname in ("verify_manifest", "include_sobel", "run_full_scan", "enhance_on_scan"):
        if bname in raw and not isinstance(raw[bname], bool):
            raise ConfigurationError(f"{bname} must be a boolean, got {raw[bname]!r}.")

    base_pipeline_cfg = load_config(validate=True)
    raw_exps = raw.get("experiments", {})
    if not isinstance(raw_exps, Mapping):
        raise ConfigurationError("'experiments' in evaluation config must be a mapping.")
    parsed_exps: dict[str, ExperimentDefinition] = {}
    for exp_id, exp_spec in raw_exps.items():
        parsed_exps[str(exp_id)] = validate_experiment_definition(
            str(exp_id), exp_spec, base_config=base_pipeline_cfg
        )

    return EvaluationConfig(
        manifest_path=str(raw.get("manifest_path", "results/metrics/personal_dataset_manifest.json")),
        verify_manifest=bool(raw.get("verify_manifest", True)),
        expected_dataset_version=str(raw.get("expected_dataset_version", "1.0.0")),
        output_dir=str(raw.get("output_dir", "results/metrics/evaluation")),
        iou_thresholds=tuple(parsed_thresh),
        confidence_bins=tuple(parsed_bins),
        stratification_fields=tuple(str(f) for f in strat_fields),
        max_upload_size_mb=float(max_mb),
        include_sobel=bool(raw.get("include_sobel", False)),
        run_full_scan=bool(raw.get("run_full_scan", False)),
        enhance_on_scan=bool(raw.get("enhance_on_scan", True)),
        coordinate_mode=coord_mode,
        bounds_tolerance_px=float(bounds_tol),
        experiments=parsed_exps,
    )


def _verify_frozen_manifest(
    *,
    manifest_path: Path,
    photos_dir: Path,
    annotations_dir: Path,
    expected_total: int,
    expected_standard: int,
    expected_clipped: int,
) -> dict[str, Any]:
    """Verify frozen manifest integrity using Step 5's read-only verifier."""
    from experiments.freeze_personal_dataset import FreezeConfig, verify_personal_manifest

    cfg = FreezeConfig(
        expected_total_count=expected_total,
        expected_standard_count=expected_standard,
        expected_clipped_count=expected_clipped,
    )
    return verify_personal_manifest(
        photos_dir=photos_dir,
        annotations_dir=annotations_dir,
        manifest_path=manifest_path,
        config=cfg,
    )


def build_metric_definitions() -> dict[str, str]:
    """Return authoritative mathematical definitions recorded for reproducibility."""
    return {
        "iou": (
            "Analytical convex quadrilateral intersection area divided by union area "
            "(src.detection.geometry.compute_convex_quad_iou). Failed, fallback, missing, "
            "or non-convex/out-of-bounds predictions strictly receive IoU = 0.0."
        ),
        "corner_errors": (
            "Minimum over all 8 D4 symmetries (4 cyclic shifts x 2 reversals) minimizing MCE: "
            "MCE = mean(||pred_i - gt_pi(i)||_2), MaxCE = max(||pred_i - gt_pi(i)||_2), "
            "RMSE = sqrt(mean(||pred_i - gt_pi(i)||_2^2)), NMCE = MCE / sqrt(W^2 + H^2). "
            "Reported only over geometrically valid predictions; failed/invalid excluded."
        ),
        "acc_at_thresholds": (
            "Fraction of all standard documents with IoU >= threshold (0.75, 0.85, 0.90). "
            "Failed, fallback, and invalid predictions remain in the denominator with IoU = 0.0."
        ),
        "clipped_policy": (
            "Documents with is_clipped=True are excluded from standard 4-corner IoU, Acc@tau, "
            "and corner error statistics; reported separately for detection outcome and review flags."
        ),
        "timing_policy": (
            "Measured with time.perf_counter() in ms. Image loading via load_image() is measured "
            "independently from scanner processing. Unexecuted stages remain null/unavailable, never 0.0."
        ),
    }


def _resolve_path(path_or_str: Path | str) -> Path:
    p = Path(path_or_str)
    return p if p.is_absolute() else (get_project_root() / p)


def evaluate_manifest_dataset(
    *,
    manifest_path: Path | str,
    photos_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
    eval_config: EvaluationConfig | None = None,
    pipeline_config: dict[str, Any] | None = None,
    experiment: ExperimentDefinition | None = None,
    manifest_verifier: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a verified frozen dataset manifest end-to-end with full reproducibility."""
    cfg_eval = eval_config or EvaluationConfig()
    eff_manifest_path = _resolve_path(manifest_path)
    if not eff_manifest_path.exists():
        raise ScannerError(f"Frozen dataset manifest not found: {eff_manifest_path}")

    try:
        manifest = json.loads(eff_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ScannerError(f"Failed to parse manifest {eff_manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict) or "images" not in manifest:
        raise ScannerError(f"Malformed manifest JSON in {eff_manifest_path}.")

    images = manifest.get("images", [])
    if not isinstance(images, list) or len(images) == 0:
        raise ScannerError(
            f"Evaluation dataset is empty ({len(images) if isinstance(images, list) else 0} records)."
        )

    base_cfg = copy.deepcopy(pipeline_config) if pipeline_config is not None else load_config(validate=True)
    eff_photos_dir = (
        _resolve_path(photos_dir)
        if photos_dir is not None
        else _resolve_path(get_config_value(base_cfg, "experiments.dataset_paths.personal_photos", "data/raw/personal_photos"))
    )
    eff_ann_dir = (
        _resolve_path(annotations_dir)
        if annotations_dir is not None
        else _resolve_path(get_config_value(base_cfg, "experiments.dataset_paths.annotations", "data/annotations"))
    )

    if experiment is not None and experiment.status == "pending_authoritative_definition":
        raise ConfigurationError(
            f"Experiment {experiment.experiment_id!r} cannot be executed because its authoritative "
            "parameter definition is missing (status='pending_authoritative_definition')."
        )

    total_expected = int(manifest.get("total_image_count", len(images)))
    std_expected = int(manifest.get("standard_image_count", sum(1 for r in images if not r.get("is_clipped", False))))
    clip_expected = int(manifest.get("clipped_image_count", sum(1 for r in images if r.get("is_clipped", False))))

    verification_result: dict[str, Any]
    if cfg_eval.verify_manifest:
        verifier = manifest_verifier or _verify_frozen_manifest
        verification_result = verifier(
            manifest_path=eff_manifest_path,
            photos_dir=eff_photos_dir,
            annotations_dir=eff_ann_dir,
            expected_total=total_expected,
            expected_standard=std_expected,
            expected_clipped=clip_expected,
        )
        if not verification_result.get("verified", False):
            raise ScannerError(
                "Frozen dataset manifest verification failed; aborting evaluation: "
                + "; ".join(verification_result.get("errors", []))
            )
    else:
        verification_result = {"verified": False, "skipped_by_config": True}

    dataset_version = str(manifest.get("dataset_version", ""))
    if cfg_eval.expected_dataset_version and dataset_version != cfg_eval.expected_dataset_version:
        raise ConfigurationError(
            f"Manifest dataset_version {dataset_version!r} != expected {cfg_eval.expected_dataset_version!r}."
        )

    if experiment is not None and experiment.config_overrides:
        base_cfg = _deep_merge_dicts(base_cfg, experiment.config_overrides)
    validate_config(base_cfg)

    pipeline = DocumentScannerPipeline(config=base_cfg)
    ordered_records = sorted(images, key=lambda rec: (str(rec.get("sample_id", "")), str(rec.get("filename", ""))))

    standard_results: list[SampleEvaluationResult] = []
    clipped_results: list[SampleEvaluationResult] = []

    for rec in ordered_records:
        sample_id = str(rec["sample_id"])
        filename = str(rec["filename"])
        img_path = eff_photos_dir / filename

        t_load0 = time.perf_counter()
        full_bgr, meta = load_image(
            img_path,
            config=base_cfg,
            max_upload_size_mb=cfg_eval.max_upload_size_mb,
            exif_auto_orient=True,
        )
        image_loading_ms = (time.perf_counter() - t_load0) * 1000.0

        actual_h, actual_w = int(full_bgr.shape[0]), int(full_bgr.shape[1])
        expected_w = int(rec.get("corrected_width", actual_w))
        expected_h = int(rec.get("corrected_height", actual_h))
        if (actual_w, actual_h) != (expected_w, expected_h):
            raise GeometryError(
                f"{sample_id} ({filename}): loaded EXIF-corrected shape {(actual_w, actual_h)} "
                f"!= manifest {(expected_w, expected_h)}."
            )

        artifacts = PipelineArtifacts()
        t_pipe0 = time.perf_counter()
        pipeline.prepare(full_bgr, metadata=meta, artifacts=artifacts)
        if cfg_eval.run_full_scan:
            scan_res = pipeline.scan(
                coordinate_mode=cfg_eval.coordinate_mode,
                enhance=cfg_eval.enhance_on_scan,
                artifacts=artifacts,
            )
            det_res = scan_res.detection
        else:
            det_res = pipeline.detect_document(
                include_sobel=cfg_eval.include_sobel,
                coordinate_mode=cfg_eval.coordinate_mode,
                artifacts=artifacts,
            )
        total_pipeline_ms = (time.perf_counter() - t_pipe0) * 1000.0

        attrs = {field_name: rec.get(field_name) for field_name in cfg_eval.stratification_fields}
        attrs["is_clipped"] = bool(rec.get("is_clipped", False))

        sample_eval = evaluate_detection_sample(
            det_res,
            sample_id=sample_id,
            filename=filename,
            image_width=actual_w,
            image_height=actual_h,
            gt_corners=rec["corners"],
            is_clipped=bool(rec.get("is_clipped", False)),
            gt_clipped_edges=rec.get("clipped_edges", []),
            attributes=attrs,
            artifacts=artifacts,
            image_loading_ms=image_loading_ms,
            total_pipeline_ms=total_pipeline_ms,
            iou_thresholds=cfg_eval.iou_thresholds,
            bounds_tolerance_px=cfg_eval.bounds_tolerance_px,
        )
        if sample_eval.is_clipped:
            clipped_results.append(sample_eval)
        else:
            standard_results.append(sample_eval)

    standard_agg = aggregate_standard_metrics(
        standard_results,
        iou_thresholds=cfg_eval.iou_thresholds,
        confidence_bins=cfg_eval.confidence_bins,
    )
    clipped_agg = aggregate_clipped_metrics(clipped_results)
    condition_agg = aggregate_by_condition(
        standard_results,
        clipped_results,
        stratification_fields=cfg_eval.stratification_fields,
        iou_thresholds=cfg_eval.iou_thresholds,
        confidence_bins=cfg_eval.confidence_bins,
    )

    exp_id = experiment.experiment_id if experiment is not None else "baseline"
    eval_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    repro = {
        "dataset_name": str(manifest.get("dataset_name", "")),
        "dataset_version": dataset_version,
        "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
        "schema_version": str(manifest.get("schema_version", "")),
        "coordinate_space": str(manifest.get("coordinate_space", "")),
        "experiment_id": exp_id,
        "experiment_definition": experiment.to_dict() if experiment is not None else None,
        "evaluation_config": cfg_eval.to_dict(),
        "effective_pipeline_config_sha256": _canonical_sha256(base_cfg),
        "effective_pipeline_scoring_weights": copy.deepcopy(get_config_value(base_cfg, "detection.scoring.weights", {})),
        "image_count": {
            "total": len(ordered_records),
            "standard": len(standard_results),
            "clipped": len(clipped_results),
        },
        "evaluation_date_utc": eval_date,
        "runtime_environment": inspect_environment(),
        "metric_definitions": build_metric_definitions(),
        "manifest_verification": verification_result,
        "evaluation_status": "completed",
    }

    return {
        "reproducibility": repro,
        "standard_metrics": standard_agg,
        "clipped_metrics": clipped_agg,
        "condition_wise_metrics": condition_agg,
        "all_timings": aggregate_timings(standard_results + clipped_results),
        "samples": [s.to_dict() for s in sorted(standard_results + clipped_results, key=lambda x: (x.sample_id, x.filename))],
    }


__all__ = [
    "AUTHORITATIVE_EXPERIMENT_DIRS",
    "CornerErrorMetrics",
    "DEFAULT_CONFIDENCE_BINS",
    "DEFAULT_IOU_THRESHOLDS",
    "DEFAULT_STRATIFICATION_FIELDS",
    "EvaluationConfig",
    "ExperimentDefinition",
    "STAGE_TIMING_KEYS",
    "SampleEvaluationResult",
    "VALID_DETECTION_OUTCOMES",
    "aggregate_by_condition",
    "aggregate_clipped_metrics",
    "aggregate_standard_metrics",
    "aggregate_timings",
    "build_metric_definitions",
    "compute_corner_localization_metrics",
    "compute_quad_iou_strict",
    "evaluate_detection_sample",
    "evaluate_manifest_dataset",
    "load_evaluation_config",
    "validate_convex_quad",
    "validate_experiment_definition",
]
