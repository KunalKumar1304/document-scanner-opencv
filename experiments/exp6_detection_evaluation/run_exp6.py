"""Phase 11 — Exp6: Candidate Scoring Weight Tuning, Grouped Nested CV & Threshold Study.

Evaluates whether constrained simplex optimization over the five existing Phase 5
scoring features improves out-of-fold localization accuracy and calibration on
the Exp3 and Exp5 pre-CLAHE front-ends while keeping production weights,
production thresholds, ``src/``, ``app/``, ``config.yaml``, and ``archives/``
completely untouched:

- Primary evaluation evidence: Repeated Stratified Nested 4-Fold CV
  (5 repeats x 4 outer folds x 3 inner folds) under authoritative dHash <= 5
  grouping (plus explicit dHash <= 10 grouped sensitivity & optional 56-fold
  LOOCV sensitivity).
- Exact deterministic simplex lattice: 1,431 vectors at step=0.05 reduced via
  Farthest-First integer L2 traversal (initialized at production baseline) to
  300 vectors (covering radius L2 <= 0.0707), evaluated on cached Phase 4/5
  candidate feature tables with exact downstream validity accounting.
- Separately counted 5 full end-to-end pipeline executions (3 production-weight
  references + 2 diagnostic/descriptive consensus CV-tuned arms) and decoupled
  post-hoc confidence threshold sensitivity.
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.exp5_thresholding.run_exp5 import (  # noqa: E402
    Exp5TrackBArmConfig,
    _aggregate_track_b_timings,
    _enrich_track_b_timings,
    preprocess_frame_with_conditioning,
)
from src.detection.contours import detect_quad_candidates  # noqa: E402
from src.detection.corners import map_working_corners_to_full_res  # noqa: E402
from src.detection.geometry import compute_convex_quad_iou  # noqa: E402
from src.detection.scoring import (  # noqa: E402
    _BOUNDARY_AMBIGUITY_PENALTY,
    _CLIPPED_PENALTY,
    _DISTINCT_COMPETITOR_IOU_THRESHOLD,
    _MARGIN_PENALTY_MAX,
    _SCORING_WEIGHT_KEYS,
    _SOURCE_PRIORITY,
    _classify_boundary_category,
    _ranked_sort_key,
    _resolve_scoring_params,
    detect_document as run_document_detection,
    rank_candidates,
)
from src.edge_detection.canny import detect_canny_edges  # noqa: E402
from src.morphology.operations import bridge_edge_gaps  # noqa: E402
from src.preprocessing.loader import load_image  # noqa: E402
from src.scanner.evaluator import (  # noqa: E402
    DEFAULT_CONFIDENCE_BINS,
    DEFAULT_IOU_THRESHOLDS,
    DEFAULT_STRATIFICATION_FIELDS,
    SampleEvaluationResult,
    _average_ranks,
    _pearson_corr,
    _verify_frozen_manifest,
    aggregate_by_condition,
    aggregate_clipped_metrics,
    aggregate_standard_metrics,
    build_metric_definitions,
    compute_corner_localization_metrics,
    compute_quad_iou_strict,
    evaluate_detection_sample,
    validate_convex_quad,
)
from src.utils.config import get_config_value, load_config, validate_config  # noqa: E402
from src.utils.environment import inspect_environment  # noqa: E402
from src.utils.exceptions import ConfigurationError, GeometryError, ScannerError  # noqa: E402
from src.utils.paths import get_project_root  # noqa: E402
from src.utils.types import DetectionResult, ImageMetadata, PipelineArtifacts  # noqa: E402


DEFAULT_EXP6_CONFIG_PATH = _PROJECT_ROOT / "experiments" / "configs" / "exp6_detection_evaluation.yaml"

APPROVED_PIPELINE_ARM_IDS: tuple[str, ...] = (
    "pipe_native_baseline_prod_w",
    "pipe_exp3_otsu_k3_prod_w",
    "pipe_pre_clahe_otsu_k3_prod_w",
    "pipe_exp3_otsu_k3_cv_consensus_w",
    "pipe_pre_clahe_otsu_k3_cv_consensus_w",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _safe_finite(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_path(path_or_str: Path | str) -> Path:
    p = Path(path_or_str)
    return p if p.is_absolute() else (get_project_root() / p)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _json_dumps_strict(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        _atomic_write_text(path, "")
        return path.as_posix()
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return path.as_posix()


@dataclass(frozen=True, slots=True)
class Exp6FrontendConfig:
    """Validated front-end definition (blur + Canny + optional working conditioning)."""

    frontend_id: str
    label: str
    conditioning: dict[str, Any]
    gaussian_blur: dict[str, Any] = field(default_factory=dict)
    canny: dict[str, Any] = field(default_factory=dict)

    def to_track_b_arm(self, *, weights: Mapping[str, float] | None = None) -> Exp5TrackBArmConfig:
        return Exp5TrackBArmConfig(
            arm_id=self.frontend_id,
            group="exp6_frontend",
            label=self.label,
            conditioning=copy.deepcopy(self.conditioning),
            gaussian_blur=copy.deepcopy(self.gaussian_blur),
            canny=copy.deepcopy(self.canny),
        )

    def build_pipeline_config(
        self,
        base_cfg: dict[str, Any],
        *,
        weights: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        cfg = self.to_track_b_arm().build_pipeline_config(base_cfg)
        if weights is not None:
            cfg["detection"]["scoring"]["weights"] = {k: float(weights[k]) for k in _SCORING_WEIGHT_KEYS}
        validate_config(cfg)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "frontend_id": self.frontend_id,
            "label": self.label,
            "conditioning": copy.deepcopy(self.conditioning),
            "gaussian_blur": copy.deepcopy(self.gaussian_blur),
            "canny": copy.deepcopy(self.canny),
        }


@dataclass(frozen=True, slots=True)
class Exp6PipelineArmConfig:
    """Validated full end-to-end pipeline verification arm."""

    arm_id: str
    frontend_id: str
    weights_source: str
    label: str
    evidence_role: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "frontend_id": self.frontend_id,
            "weights_source": self.weights_source,
            "label": self.label,
            "evidence_role": self.evidence_role,
        }


@dataclass(frozen=True, slots=True)
class Exp6Config:
    """Complete validated Exp6 configuration."""

    experiment_id: str
    objective: str
    independent_variable: str
    controlled_variables: tuple[str, ...]
    manifest_path: str
    verify_manifest: bool
    expected_dataset_version: str
    max_upload_size_mb: float
    coordinate_mode: str
    bounds_tolerance_px: float
    metrics_dir: str
    plot_path: str
    comparisons_dir: str
    iou_thresholds: tuple[float, ...]
    confidence_bins: tuple[float, ...]
    stratification_fields: tuple[str, ...]
    production_weights: dict[str, float]
    production_thresholds: dict[str, float]
    simplex_step_size: float
    simplex_sum_units: int
    simplex_bounds_units: dict[str, tuple[int, int]]
    expected_full_lattice_count: int
    reduction_method: str
    reduced_count: int
    l2_shrinkage_lambda: float
    acc_085_tie_weight: float
    evaluate_full_lattice_sensitivity: bool
    outer_folds: int
    inner_folds: int
    primary_dhash_threshold: int
    sensitivity_dhash_threshold: int
    repeat_seeds: tuple[int, ...]
    cv_stratify_fields: tuple[str, ...]
    bootstrap_resamples: int
    bootstrap_seed: int
    run_loocv_sensitivity: bool
    threshold_confident_grid: tuple[float, ...]
    threshold_review_grid: tuple[float, ...]
    threshold_margin_grid: tuple[float, ...]
    frontends: dict[str, Exp6FrontendConfig]
    pipeline_arms: tuple[Exp6PipelineArmConfig, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "objective": self.objective,
            "independent_variable": self.independent_variable,
            "controlled_variables": list(self.controlled_variables),
            "manifest_path": self.manifest_path,
            "verify_manifest": self.verify_manifest,
            "expected_dataset_version": self.expected_dataset_version,
            "max_upload_size_mb": self.max_upload_size_mb,
            "coordinate_mode": self.coordinate_mode,
            "bounds_tolerance_px": self.bounds_tolerance_px,
            "metrics_dir": self.metrics_dir,
            "plot_path": self.plot_path,
            "comparisons_dir": self.comparisons_dir,
            "iou_thresholds": list(self.iou_thresholds),
            "confidence_bins": list(self.confidence_bins),
            "stratification_fields": list(self.stratification_fields),
            "production_weights": dict(self.production_weights),
            "production_thresholds": dict(self.production_thresholds),
            "simplex_search": {
                "step_size": self.simplex_step_size,
                "sum_units": self.simplex_sum_units,
                "bounds_units": {k: list(v) for k, v in self.simplex_bounds_units.items()},
                "expected_full_lattice_count": self.expected_full_lattice_count,
                "reduction_method": self.reduction_method,
                "reduced_count": self.reduced_count,
                "l2_shrinkage_lambda": self.l2_shrinkage_lambda,
                "acc_085_tie_weight": self.acc_085_tie_weight,
                "evaluate_full_lattice_sensitivity": self.evaluate_full_lattice_sensitivity,
            },
            "cross_validation": {
                "outer_folds": self.outer_folds,
                "inner_folds": self.inner_folds,
                "primary_dhash_threshold": self.primary_dhash_threshold,
                "sensitivity_dhash_threshold": self.sensitivity_dhash_threshold,
                "repeat_seeds": list(self.repeat_seeds),
                "stratify_fields": list(self.cv_stratify_fields),
                "bootstrap_resamples": self.bootstrap_resamples,
                "bootstrap_seed": self.bootstrap_seed,
                "run_loocv_sensitivity": self.run_loocv_sensitivity,
            },
            "threshold_sensitivity": {
                "confident_thresholds": list(self.threshold_confident_grid),
                "review_thresholds": list(self.threshold_review_grid),
                "min_margins": list(self.threshold_margin_grid),
            },
            "frontends": {k: v.to_dict() for k, v in self.frontends.items()},
            "pipeline_arms": [a.to_dict() for a in self.pipeline_arms],
        }


def _validate_weights_mapping(raw: Mapping[str, Any], *, ctx: str) -> dict[str, float]:
    if not isinstance(raw, Mapping) or set(raw.keys()) != set(_SCORING_WEIGHT_KEYS):
        raise ConfigurationError(f"{ctx} must have exact keys {list(_SCORING_WEIGHT_KEYS)}.")
    out: dict[str, float] = {}
    for k in _SCORING_WEIGHT_KEYS:
        val = raw[k]
        if not _is_real(val) or float(val) < 0.0:
            raise ConfigurationError(f"{ctx}.{k} must be finite and >= 0, got {val!r}.")
        out[k] = float(val)
    if abs(sum(out.values()) - 1.0) > 1e-6:
        raise ConfigurationError(f"{ctx} must sum to 1.0, got {sum(out.values())}.")
    return out


def load_exp6_config(config_path: Path | str = DEFAULT_EXP6_CONFIG_PATH) -> Exp6Config:
    """Load and validate the Exp6 configuration YAML."""
    path = _resolve_path(config_path)
    if not path.exists():
        raise ConfigurationError(f"Exp6 config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigurationError(f"Failed to parse Exp6 YAML {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Exp6 config {path} must deserialize to a mapping.")

    ds = raw.get("dataset", {}) or {}
    out = raw.get("output", {}) or {}
    ev = raw.get("evaluator", {}) or {}
    pb = raw.get("production_baseline", {}) or {}
    ss = raw.get("simplex_search", {}) or {}
    cv = raw.get("cross_validation", {}) or {}
    ts = raw.get("threshold_sensitivity", {}) or {}

    coord_mode = str(ds.get("coordinate_mode", "origin"))
    if coord_mode not in {"origin", "pixel_center"}:
        raise ConfigurationError(f"Invalid coordinate_mode={coord_mode!r}.")

    prod_w = _validate_weights_mapping(pb.get("weights", {}), ctx="production_baseline.weights")
    raw_pt = pb.get("thresholds", {}) or {}
    conf_t = float(raw_pt.get("confident_threshold", 0.60))
    rev_t = float(raw_pt.get("review_threshold", 0.45))
    margin_t = float(raw_pt.get("min_margin_over_runner_up", 0.05))
    if not (0.0 < rev_t <= conf_t <= 1.0) or not (0.0 <= margin_t <= 1.0):
        raise ConfigurationError("production_baseline.thresholds invalid.")

    sum_units = int(ss.get("sum_units", 20))
    step_size = float(ss.get("step_size", 0.05))
    if sum_units <= 0 or abs(sum_units * step_size - 1.0) > 1e-6:
        raise ConfigurationError(f"simplex_search sum_units={sum_units} inconsistent with step_size={step_size}.")

    raw_bounds = ss.get("bounds", {}) or {}
    if set(raw_bounds.keys()) != set(_SCORING_WEIGHT_KEYS):
        raise ConfigurationError(f"simplex_search.bounds must define {list(_SCORING_WEIGHT_KEYS)}.")
    bounds_units: dict[str, tuple[int, int]] = {}
    for k in _SCORING_WEIGHT_KEYS:
        pair = raw_bounds[k]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not _is_real(pair[0]) or not _is_real(pair[1]):
            raise ConfigurationError(f"simplex_search.bounds.{k} must be [low, high].")
        lo_f, hi_f = float(pair[0]), float(pair[1])
        if lo_f < 0.0 or lo_f > hi_f or hi_f > 1.0:
            raise ConfigurationError(f"simplex_search.bounds.{k} invalid range {pair}.")
        lo_u = int(round(lo_f * sum_units))
        hi_u = int(round(hi_f * sum_units))
        if abs(lo_u * step_size - lo_f) > 1e-6 or abs(hi_u * step_size - hi_f) > 1e-6:
            raise ConfigurationError(f"simplex_search.bounds.{k}={pair} is not aligned to step_size={step_size}.")
        bounds_units[k] = (lo_u, hi_u)

    exp_full = int(ss.get("expected_full_lattice_count", 1431))
    red_cnt = int(ss.get("reduced_count", 300))
    red_method = str(ss.get("reduction_method", "farthest_first_integer_l2"))
    if red_method != "farthest_first_integer_l2":
        raise ConfigurationError(f"Unsupported reduction_method={red_method!r}.")
    if exp_full < 1 or not (1 <= red_cnt <= exp_full):
        raise ConfigurationError(f"reduced_count={red_cnt} must satisfy 1 <= reduced_count <= {exp_full}.")
    l2_lam = float(ss.get("l2_shrinkage_lambda", 0.01))
    acc_tw = float(ss.get("acc_085_tie_weight", 0.05))
    if l2_lam < 0.0 or acc_tw < 0.0:
        raise ConfigurationError("l2_shrinkage_lambda and acc_085_tie_weight must be >= 0.")

    outer_k = int(cv.get("outer_folds", 4))
    inner_k = int(cv.get("inner_folds", 3))
    if outer_k < 2 or inner_k < 2:
        raise ConfigurationError("outer_folds and inner_folds must be >= 2.")
    prim_dh = int(cv.get("primary_dhash_threshold", 5))
    sens_dh = int(cv.get("sensitivity_dhash_threshold", 10))
    if prim_dh < 0 or sens_dh < prim_dh:
        raise ConfigurationError("Invalid dHash CV thresholds.")
    seeds = tuple(int(x) for x in cv.get("repeat_seeds", [1106, 1107, 1108, 1109, 1110]))
    if not seeds:
        raise ConfigurationError("cross_validation.repeat_seeds must be non-empty.")

    raw_frontends = raw.get("frontends", []) or []
    frontends: dict[str, Exp6FrontendConfig] = {}
    for fitem in raw_frontends:
        fid = str(fitem["frontend_id"]).strip()
        if not fid or fid in frontends:
            raise ConfigurationError(f"Duplicate or empty frontend_id={fid!r}.")
        cond = copy.deepcopy(fitem.get("conditioning", {"type": "none"}))
        if str(cond.get("type", "none")) not in {"none", "clahe", "shadow_correction"}:
            raise ConfigurationError(f"Unsupported conditioning type in frontend {fid!r}.")
        frontends[fid] = Exp6FrontendConfig(
            frontend_id=fid,
            label=str(fitem.get("label", fid)),
            conditioning=cond,
            gaussian_blur=copy.deepcopy(fitem.get("gaussian_blur", {}) or {}),
            canny=copy.deepcopy(fitem.get("canny", {}) or {}),
        )

    raw_arms = raw.get("pipeline_arms", []) or []
    arms: list[Exp6PipelineArmConfig] = []
    seen_arm_ids: set[str] = set()
    for aitem in raw_arms:
        aid = str(aitem["arm_id"]).strip()
        fid = str(aitem["frontend_id"]).strip()
        wsrc = str(aitem["weights_source"]).strip()
        if not aid or aid in seen_arm_ids:
            raise ConfigurationError(f"Duplicate or empty pipeline arm_id={aid!r}.")
        if fid not in frontends:
            raise ConfigurationError(f"Pipeline arm {aid!r} references unknown frontend_id={fid!r}.")
        if wsrc not in {"production", "cv_consensus"}:
            raise ConfigurationError(f"Pipeline arm {aid!r} has invalid weights_source={wsrc!r}.")
        seen_arm_ids.add(aid)
        arms.append(
            Exp6PipelineArmConfig(
                arm_id=aid,
                frontend_id=fid,
                weights_source=wsrc,
                label=str(aitem.get("label", aid)),
                evidence_role=str(aitem.get("evidence_role", "diagnostic_descriptive_only")),
            )
        )
    if not arms:
        raise ConfigurationError("Exp6 requires at least one pipeline_arm.")

    return Exp6Config(
        experiment_id=str(raw.get("experiment_id", "exp6_detection_evaluation")),
        objective=str(raw.get("objective", "")),
        independent_variable=str(raw.get("independent_variable", "detection_scoring_weights")),
        controlled_variables=tuple(str(x) for x in (raw.get("controlled_variables") or [])),
        manifest_path=str(ds.get("manifest_path", "results/metrics/personal_dataset_manifest.json")),
        verify_manifest=bool(ds.get("verify_manifest", True)),
        expected_dataset_version=str(ds.get("expected_dataset_version", "1.0.0")),
        max_upload_size_mb=float(ds.get("max_upload_size_mb", 100.0)),
        coordinate_mode=coord_mode,
        bounds_tolerance_px=float(ds.get("bounds_tolerance_px", 1.0)),
        metrics_dir=str(out.get("metrics_dir", "results/metrics/exp6")),
        plot_path=str(out.get("plot_path", "results/plots/exp6_weight_tuning_cv.png")),
        comparisons_dir=str(out.get("comparisons_dir", "results/comparisons/exp6_re_rankings")),
        iou_thresholds=tuple(float(x) for x in ev.get("iou_thresholds", DEFAULT_IOU_THRESHOLDS)),
        confidence_bins=tuple(float(x) for x in ev.get("confidence_bins", DEFAULT_CONFIDENCE_BINS)),
        stratification_fields=tuple(str(x) for x in ev.get("stratification_fields", DEFAULT_STRATIFICATION_FIELDS)),
        production_weights=prod_w,
        production_thresholds={"confident_threshold": conf_t, "review_threshold": rev_t, "min_margin_over_runner_up": margin_t},
        simplex_step_size=step_size,
        simplex_sum_units=sum_units,
        simplex_bounds_units=bounds_units,
        expected_full_lattice_count=exp_full,
        reduction_method=red_method,
        reduced_count=red_cnt,
        l2_shrinkage_lambda=l2_lam,
        acc_085_tie_weight=acc_tw,
        evaluate_full_lattice_sensitivity=bool(ss.get("evaluate_full_lattice_sensitivity", True)),
        outer_folds=outer_k,
        inner_folds=inner_k,
        primary_dhash_threshold=prim_dh,
        sensitivity_dhash_threshold=sens_dh,
        repeat_seeds=seeds,
        cv_stratify_fields=tuple(str(x) for x in cv.get("stratify_fields", ("background_type", "lighting_condition", "aspect_category"))),
        bootstrap_resamples=int(cv.get("bootstrap_resamples", 10000)),
        bootstrap_seed=int(cv.get("bootstrap_seed", 1106)),
        run_loocv_sensitivity=bool(cv.get("run_loocv_sensitivity", True)),
        threshold_confident_grid=tuple(float(x) for x in ts.get("confident_thresholds", (0.50, 0.55, 0.60, 0.65, 0.70))),
        threshold_review_grid=tuple(float(x) for x in ts.get("review_thresholds", (0.40, 0.45, 0.50))),
        threshold_margin_grid=tuple(float(x) for x in ts.get("min_margins", (0.03, 0.05, 0.08, 0.10))),
        frontends=frontends,
        pipeline_arms=tuple(arms),
    )


def _weights_dict_to_tuple(weights: Mapping[str, float]) -> tuple[float, ...]:
    return tuple(float(weights[k]) for k in _SCORING_WEIGHT_KEYS)


def _weights_tuple_to_dict(vec: Sequence[float]) -> dict[str, float]:
    return {k: float(vec[i]) for i, k in enumerate(_SCORING_WEIGHT_KEYS)}


def generate_bounded_simplex_lattice(
    *,
    sum_units: int,
    bounds_units: Mapping[str, tuple[int, int]],
    production_weights: Mapping[str, float],
    expected_count: int | None = None,
) -> tuple[list[tuple[int, int, int, int, int]], int]:
    """Enumerate all integer simplex points in deterministic lexicographic order."""
    (e0, e1) = bounds_units["edge_support"]
    (r0, r1) = bounds_units["rectangularity"]
    (c0, c1) = bounds_units["contrast"]
    (a0, a1) = bounds_units["angle_orthogonality"]
    (p0, p1) = bounds_units["area_prior"]

    points: list[tuple[int, int, int, int, int]] = []
    for ue in range(e0, e1 + 1):
        for ur in range(r0, r1 + 1):
            for uc in range(c0, c1 + 1):
                for ua in range(a0, a1 + 1):
                    up = sum_units - (ue + ur + uc + ua)
                    if p0 <= up <= p1:
                        points.append((ue, ur, uc, ua, up))

    if expected_count is not None and len(points) != expected_count:
        raise ConfigurationError(
            f"Simplex lattice produced {len(points)} vectors, expected {expected_count}."
        )
    base_units = tuple(int(round(float(production_weights[k]) * sum_units)) for k in _SCORING_WEIGHT_KEYS)
    if sum(base_units) != sum_units or base_units not in points:
        raise ConfigurationError(f"Production baseline {base_units} missing from simplex lattice.")
    return points, points.index(base_units)


def reduce_simplex_farthest_first(
    full_points: Sequence[tuple[int, int, int, int, int]],
    *,
    baseline_idx: int,
    target_count: int,
    sum_units: int,
) -> dict[str, Any]:
    """Deterministic Greedy Farthest-First reduction in exact integer squared-L2 space."""
    n = len(full_points)
    if not (1 <= target_count <= n):
        raise ConfigurationError(f"target_count={target_count} out of [1, {n}].")

    u_full = np.asarray(full_points, dtype=np.int64)
    # Exact integer squared L2 distance matrix (N x N) avoids float rounding tie drift
    diff = u_full[:, None, :] - u_full[None, :, :]
    d2_int = np.sum(diff * diff, axis=2)

    selected_indices: list[int] = [baseline_idx]
    min_d2 = d2_int[baseline_idx].copy()
    sum_d2 = d2_int[baseline_idx].astype(np.float64)
    avail = np.ones(n, dtype=bool)
    avail[baseline_idx] = False
    # Break exact integer min_d2 ties without lexicographic first-axis bias:
    # maximize total pairwise dispersion across selected points, then fixed RNG rank.
    rng = np.random.default_rng(1106)
    tie_eps = rng.random(n) * 1e-9
    for _ in range(1, target_count):
        max_m = np.max(min_d2[avail])
        cand = np.flatnonzero(avail & (min_d2 == max_m))
        best_pos = int(np.argmax(sum_d2[cand] + tie_eps[cand]))
        nxt = int(cand[best_pos])
        selected_indices.append(nxt)
        avail[nxt] = False
        min_d2 = np.minimum(min_d2, d2_int[nxt])
        sum_d2 += d2_int[nxt]

    max_cover_d2 = int(np.max(min_d2))
    covering_radius_l2 = float(math.sqrt(float(max_cover_d2)) / float(sum_units))

    w_full = u_full.astype(np.float64) / float(sum_units)
    u_sub = u_full[selected_indices]
    w_sub = w_full[selected_indices]

    coverage_audit: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(_SCORING_WEIGHT_KEYS):
        full_col = w_full[:, idx]
        sub_col = w_sub[:, idx]
        coverage_audit[name] = {
            "full_min": float(np.min(full_col)),
            "full_max": float(np.max(full_col)),
            "reduced_min": float(np.min(sub_col)),
            "reduced_max": float(np.max(sub_col)),
            "full_mean": float(np.mean(full_col)),
            "reduced_mean": float(np.mean(sub_col)),
            "mean_shift": float(np.mean(sub_col) - np.mean(full_col)),
            "full_std": float(np.std(full_col)),
            "reduced_std": float(np.std(sub_col)),
        }

    return {
        "full_count": n,
        "reduced_count": len(selected_indices),
        "baseline_index_in_full": baseline_idx,
        "baseline_index_in_reduced": 0,
        "selected_indices": selected_indices,
        "reduced_units": [tuple(int(x) for x in row) for row in u_sub],
        "reduced_weights": w_sub,
        "full_weights": w_full,
        "covering_radius_l2": covering_radius_l2,
        "covering_radius_int_d2": max_cover_d2,
        "feature_coverage_audit": coverage_audit,
    }


@dataclass(slots=True)
class CachedCandidate:
    """Weight-independent cached representation of one Phase 4 QuadCandidate."""

    features: tuple[float, float, float, float, float]
    source: str
    src_rank: int
    cy: float
    cx: float
    corners_working: np.ndarray
    corners_full_res: np.ndarray | None
    touches_boundary: bool
    touching_edges: tuple[str, ...]
    is_clipped: bool
    gt_valid_pred: bool
    gt_iou: float
    gt_acc_075: bool
    gt_acc_085: bool
    gt_acc_090: bool
    gt_mce_px: float | None
    gt_nmce: float | None
    invalid_reason: str | None


@dataclass(slots=True)
class CachedImageEntry:
    """Cached candidate pool & GT alignment data for one frozen dataset image."""

    sample_id: str
    filename: str
    image_width: int
    image_height: int
    dhash_hex: str
    is_clipped: bool
    gt_clipped_edges: tuple[str, ...]
    attributes: dict[str, Any]
    timings_ms: dict[str, float | None]
    pre_conditioning_ms: float | None
    contrast_available: bool
    candidates: tuple[CachedCandidate, ...]
    feature_matrix: np.ndarray  # (M, 5), pre-ordered by exact secondary _ranked_sort_key!
    pairwise_iou: np.ndarray    # (M, M)
    oracle_best_candidate_iou: float | None


def _secondary_sort_key(cand: CachedCandidate) -> tuple[Any, ...]:
    return (
        -round(float(cand.features[0]), 6),
        -round(float(cand.features[1]), 6),
        -round(float(cand.features[4]), 6),
        int(cand.src_rank),
        round(float(cand.cy), 3),
        round(float(cand.cx), 3),
    )


def build_cached_image_entry(
    full_bgr: np.ndarray,
    metadata: ImageMetadata,
    *,
    record: Mapping[str, Any],
    frontend: Exp6FrontendConfig,
    frontend_cfg: dict[str, Any],
    coordinate_mode: str,
    bounds_tolerance_px: float,
    load_ms: float,
    stratification_fields: Sequence[str],
) -> CachedImageEntry:
    """Run Phases 2-5 feature extraction once and cache candidate table for one image."""
    sid = str(record["sample_id"])
    fn = str(record["filename"])
    h_full, w_full = int(full_bgr.shape[0]), int(full_bgr.shape[1])
    is_clipped = bool(record.get("is_clipped", False))
    gt_corners = record["corners"]
    attrs = {f: record.get(f) for f in stratification_fields}
    attrs["is_clipped"] = is_clipped

    artifacts = PipelineArtifacts()
    t_prep0 = time.perf_counter()
    frame, pre_cond_ms, _ = preprocess_frame_with_conditioning(
        full_bgr,
        metadata,
        config=frontend_cfg,
        conditioning=frontend.conditioning,
    )
    total_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
    artifacts.preprocessed = frame
    artifacts.stage_timings_ms["preprocessing"] = max(0.0, total_prep_ms - (pre_cond_ms or 0.0))
    if pre_cond_ms is not None:
        artifacts.stage_timings_ms["pre_conditioning"] = pre_cond_ms

    canny_res = detect_canny_edges(frame, config=frontend_cfg, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, config=frontend_cfg, artifacts=artifacts)
    cand_res = detect_quad_candidates(morph_res.image, frame=frame, config=frontend_cfg, artifacts=artifacts)
    scored_raw = rank_candidates(
        cand_res.candidates,
        morph_res.image,
        frame=frame,
        config=frontend_cfg,
    )

    cached_list: list[CachedCandidate] = []
    for c in scored_raw:
        bd = c.feature_breakdown
        feats = tuple(float(bd[k]) for k in _SCORING_WEIGHT_KEYS)
        pts_w = np.asarray(c.corners, dtype=np.float64)
        cx = float(np.mean(pts_w[:, 0]))
        cy = float(np.mean(pts_w[:, 1]))
        if coordinate_mode == "pixel_center":
            corners_full = map_working_corners_to_full_res(pts_w, frame, coordinate_mode="pixel_center", clip=True)
        else:
            corners_full = frame.map_working_to_full_res(pts_w, clip=True)

        if is_clipped:
            vp, gerr = validate_convex_quad(
                corners_full,
                image_width=w_full,
                image_height=h_full,
                bounds_tolerance_px=bounds_tolerance_px,
            )
            gt_valid = vp is not None
            iou_v = 0.0
            a75 = a85 = a90 = False
            mce_v = nmce_v = None
            inv_reason = gerr
        else:
            iou_v, gt_valid, inv_reason = compute_quad_iou_strict(
                corners_full,
                gt_corners,
                image_width=w_full,
                image_height=h_full,
                bounds_tolerance_px=bounds_tolerance_px,
            )
            if gt_valid:
                ce = compute_corner_localization_metrics(
                    corners_full,
                    gt_corners,
                    image_width=w_full,
                    image_height=h_full,
                )
                mce_v = float(ce.mce_px)
                nmce_v = float(ce.nmce)
            else:
                mce_v = nmce_v = None
            a75 = bool(gt_valid and iou_v >= 0.75)
            a85 = bool(gt_valid and iou_v >= 0.85)
            a90 = bool(gt_valid and iou_v >= 0.90)

        cached_list.append(
            CachedCandidate(
                features=(feats[0], feats[1], feats[2], feats[3], feats[4]),
                source=str(c.source),
                src_rank=_SOURCE_PRIORITY.get(c.source, 99),
                cy=cy,
                cx=cx,
                corners_working=pts_w.copy(),
                corners_full_res=corners_full.copy() if corners_full is not None else None,
                touches_boundary=bool(c.touches_boundary),
                touching_edges=tuple(c.touching_edges),
                is_clipped=bool(c.is_clipped),
                gt_valid_pred=bool(gt_valid),
                gt_iou=float(iou_v if gt_valid else 0.0),
                gt_acc_075=a75,
                gt_acc_085=a85,
                gt_acc_090=a90,
                gt_mce_px=mce_v,
                gt_nmce=nmce_v,
                invalid_reason=inv_reason,
            )
        )

    # Sort once by exact secondary _ranked_sort_key so ties on total_score resolve by lowest index
    cached_list.sort(key=_secondary_sort_key)
    m_cnt = len(cached_list)
    if m_cnt > 0:
        feat_mat = np.asarray([c.features for c in cached_list], dtype=np.float64)
        pw_iou = np.eye(m_cnt, dtype=np.float64)
        for i in range(m_cnt):
            for j in range(i + 1, m_cnt):
                val = compute_convex_quad_iou(cached_list[i].corners_working, cached_list[j].corners_working)
                pw_iou[i, j] = pw_iou[j, i] = float(val)
    else:
        feat_mat = np.zeros((0, 5), dtype=np.float64)
        pw_iou = np.zeros((0, 0), dtype=np.float64)

    oracle_best: float | None = None
    if not is_clipped:
        valid_ious = [c.gt_iou for c in cached_list if c.gt_valid_pred]
        oracle_best = max(valid_ious) if valid_ious else 0.0

    timings_out = dict(artifacts.stage_timings_ms)
    timings_out["image_loading"] = float(load_ms)

    del frame, canny_res, morph_res, cand_res, scored_raw
    return CachedImageEntry(
        sample_id=sid,
        filename=fn,
        image_width=w_full,
        image_height=h_full,
        dhash_hex=str(record["dhash_hex"]),
        is_clipped=is_clipped,
        gt_clipped_edges=tuple(str(x) for x in record.get("clipped_edges", ())),
        attributes=attrs,
        timings_ms=timings_out,
        pre_conditioning_ms=pre_cond_ms,
        contrast_available=True,
        candidates=tuple(cached_list),
        feature_matrix=feat_mat,
        pairwise_iou=pw_iou,
        oracle_best_candidate_iou=oracle_best,
    )


def score_cached_entry(
    entry: CachedImageEntry,
    weights_vec: Sequence[float],
    *,
    confident_threshold: float = 0.60,
    review_threshold: float = 0.45,
    min_margin_over_runner_up: float = 0.05,
) -> dict[str, Any]:
    """Rescore cached candidates with exact Phase 5 linear weights, tie-breaks, and confidence gating."""
    if not entry.candidates:
        return {
            "sample_id": entry.sample_id,
            "filename": entry.filename,
            "is_clipped": entry.is_clipped,
            "winner_idx": None,
            "selected_source": None,
            "is_valid_prediction": False,
            "outcome": "fallback_failure",
            "iou": None if entry.is_clipped else 0.0,
            "acc_at_0.75": False if not entry.is_clipped else None,
            "acc_at_0.85": False if not entry.is_clipped else None,
            "acc_at_0.90": False if not entry.is_clipped else None,
            "mce_px": None,
            "nmce": None,
            "confidence": 0.0,
            "confidence_level": "low",
            "is_confident": False,
            "needs_manual_review": True,
            "det_touches_boundary": False,
            "det_is_clipped": False,
            "uncertainty_flags": ("no_candidates",),
            "winner_total_score": 0.0,
        }

    w = np.asarray(weights_vec, dtype=np.float64)
    raw_scores = entry.feature_matrix @ w
    clipped_scores = [min(1.0, max(0.0, float(x))) for x in raw_scores]
    rounded_scores = [round(x, 6) for x in clipped_scores]

    # entry.candidates is already ordered ascending by secondary tie-breakers, so first max wins exact tie-break
    best_r = max(rounded_scores)
    winner_idx = rounded_scores.index(best_r)
    winner = entry.candidates[winner_idx]
    s1 = clipped_scores[winner_idx]

    distinct_scores = [
        clipped_scores[j]
        for j in range(len(entry.candidates))
        if j != winner_idx and float(entry.pairwise_iou[winner_idx, j]) < _DISTINCT_COMPETITOR_IOU_THRESHOLD
    ]
    if distinct_scores:
        s2: float | None = max(distinct_scores)
        margin = max(0.0, s1 - s2)
        if min_margin_over_runner_up > 0.0 and margin < min_margin_over_runner_up:
            pi_margin = _MARGIN_PENALTY_MAX * (1.0 - margin / float(min_margin_over_runner_up))
            margin_ambiguous = True
        elif min_margin_over_runner_up == 0.0 and margin == 0.0:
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

    _, ambiguous_boundary, boundary_or_clip_penalty = _classify_boundary_category(
        winner.touching_edges, is_clipped=winner.is_clipped
    )
    c_raw = min(1.0, max(0.0, s1 - pi_margin - boundary_or_clip_penalty))
    if winner.is_clipped:
        confidence = min(c_raw, max(0.0, float(confident_threshold) - 0.01))
    else:
        confidence = c_raw

    if confidence >= confident_threshold:
        conf_level = "high"
    elif confidence >= review_threshold:
        conf_level = "intermediate"
    else:
        conf_level = "low"

    flags: list[str] = []
    if winner.is_clipped:
        flags.append("confirmed_clipping")
    if ambiguous_boundary:
        flags.append("ambiguous_boundary_contact")
    if margin_ambiguous:
        flags.append("low_margin_over_distinct_competitor")
    if not entry.contrast_available:
        flags.append("missing_contrast_evidence")

    is_confident = (confidence >= confident_threshold) and (len(flags) == 0)
    needs_manual_review = not is_confident

    if entry.is_clipped:
        outcome = "valid_success" if winner.gt_valid_pred else "invalid_prediction"
        iou_val: float | None = None
        a75 = a85 = a90 = None
        mce_val = nmce_val = None
    else:
        if winner.gt_valid_pred:
            outcome = "valid_success"
            iou_val = float(winner.gt_iou)
            a75, a85, a90 = winner.gt_acc_075, winner.gt_acc_085, winner.gt_acc_090
            mce_val, nmce_val = winner.gt_mce_px, winner.gt_nmce
        else:
            outcome = "invalid_prediction"
            iou_val = 0.0
            a75 = a85 = a90 = False
            mce_val = nmce_val = None

    return {
        "sample_id": entry.sample_id,
        "filename": entry.filename,
        "is_clipped": entry.is_clipped,
        "winner_idx": int(winner_idx),
        "selected_source": winner.source,
        "is_valid_prediction": bool(winner.gt_valid_pred),
        "outcome": outcome,
        "iou": iou_val,
        "acc_at_0.75": a75,
        "acc_at_0.85": a85,
        "acc_at_0.90": a90,
        "mce_px": mce_val,
        "nmce": nmce_val,
        "confidence": float(confidence),
        "confidence_level": conf_level,
        "is_confident": bool(is_confident),
        "needs_manual_review": bool(needs_manual_review),
        "det_touches_boundary": bool(winner.touches_boundary),
        "det_is_clipped": bool(winner.is_clipped),
        "uncertainty_flags": tuple(flags),
        "winner_total_score": float(s1),
    }


def precompute_weight_grid_matrices(
    std_entries: Sequence[CachedImageEntry],
    weights_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact (N_std, N_weights) validity, IoU, and Acc@0.85 matrices on cached features."""
    n_img = len(std_entries)
    n_w = int(weights_matrix.shape[0])
    valid_mat = np.zeros((n_img, n_w), dtype=np.float64)
    iou_mat = np.zeros((n_img, n_w), dtype=np.float64)
    acc85_mat = np.zeros((n_img, n_w), dtype=np.float64)

    for i, entry in enumerate(std_entries):
        if not entry.candidates:
            continue
        scores_mat = np.clip(entry.feature_matrix @ weights_matrix.T, 0.0, 1.0)
        rounded_mat = np.round(scores_mat, 6)
        winner_indices = np.argmax(rounded_mat, axis=0)
        cand_valid = np.asarray([1.0 if c.gt_valid_pred else 0.0 for c in entry.candidates], dtype=np.float64)
        cand_iou = np.asarray([float(c.gt_iou) for c in entry.candidates], dtype=np.float64)
        cand_a85 = np.asarray([1.0 if c.gt_acc_085 else 0.0 for c in entry.candidates], dtype=np.float64)

        valid_mat[i, :] = cand_valid[winner_indices]
        iou_mat[i, :] = cand_iou[winner_indices]
        acc85_mat[i, :] = cand_a85[winner_indices]

    return valid_mat, iou_mat, acc85_mat


def build_dhash_components(
    entries: Sequence[CachedImageEntry],
    *,
    dhash_threshold: int,
) -> dict[str, Any]:
    """Group images via exact Union-Find connected components on dHash Hamming distance."""
    n = len(entries)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    hashes = [int(e.dhash_hex, 16) for e in entries]
    edges: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            hd = (hashes[i] ^ hashes[j]).bit_count()
            if hd <= dhash_threshold:
                edges.append({"a": entries[i].sample_id, "b": entries[j].sample_id, "hamming": int(hd)})
                _union(i, j)

    groups_map: dict[int, list[int]] = {}
    for i in range(n):
        groups_map.setdefault(_find(i), []).append(i)
    components = [groups_map[k] for k in sorted(groups_map.keys())]
    sizes = sorted([len(g) for g in components], reverse=True)
    size_hist: dict[str, int] = {}
    for sz in sorted(set(sizes)):
        size_hist[str(sz)] = sum(1 for x in sizes if x == sz)

    multi_groups = [
        [
            {
                "sample_id": entries[idx].sample_id,
                "lighting_condition": entries[idx].attributes.get("lighting_condition"),
                "background_type": entries[idx].attributes.get("background_type"),
                "aspect_category": entries[idx].attributes.get("aspect_category"),
            }
            for idx in grp
        ]
        for grp in components
        if len(grp) > 1
    ]
    return {
        "dhash_threshold": int(dhash_threshold),
        "image_count": n,
        "edge_count": len(edges),
        "edges": edges,
        "component_count": len(components),
        "largest_component_size": int(sizes[0]) if sizes else 0,
        "size_distribution": size_hist,
        "multi_image_groups": multi_groups,
        "components": components,
    }


def build_stratified_group_folds(
    entries: Sequence[CachedImageEntry],
    components: Sequence[Sequence[int]],
    *,
    n_folds: int,
    seed: int,
    stratify_fields: Sequence[str],
    subset_indices: Sequence[int] | None = None,
) -> list[list[int]]:
    """Assign whole components to K balanced folds without ever splitting a group."""
    allowed = set(subset_indices) if subset_indices is not None else set(range(len(entries)))
    active_comps: list[list[int]] = []
    for grp in components:
        filtered = [idx for idx in grp if idx in allowed]
        if filtered:
            if subset_indices is None and len(filtered) != len(grp):  # pragma: no cover
                raise AssertionError("Component split invariant violated.")
            active_comps.append(filtered)

    rng = np.random.default_rng(seed)
    multi = [list(g) for g in active_comps if len(g) > 1]
    singles = [list(g) for g in active_comps if len(g) == 1]
    if len(multi) > 1:
        perm_m = rng.permutation(len(multi))
        multi = [multi[int(k)] for k in perm_m]
        multi.sort(key=lambda g: -len(g))
    if singles:
        perm_s = rng.permutation(len(singles))
        singles = [singles[int(k)] for k in perm_s]
    ordered_comps = multi + singles

    total_n = sum(len(g) for g in ordered_comps)
    base_cap, rem = divmod(total_n, n_folds)
    max_target = [base_cap + (1 if f < rem else 0) for f in range(n_folds)]

    # Target marginal counts per stratum level across folds
    global_strata: dict[tuple[str, str], int] = {}
    for g in ordered_comps:
        for idx in g:
            for field_name in stratify_fields:
                key = (str(field_name), str(entries[idx].attributes.get(field_name)))
                global_strata[key] = global_strata.get(key, 0) + 1

    folds: list[list[int]] = [[] for _ in range(n_folds)]
    fold_strata: list[dict[tuple[str, str], int]] = [{} for _ in range(n_folds)]

    for comp in ordered_comps:
        c_size = len(comp)
        comp_strata: dict[tuple[str, str], int] = {}
        for idx in comp:
            for field_name in stratify_fields:
                key = (str(field_name), str(entries[idx].attributes.get(field_name)))
                comp_strata[key] = comp_strata.get(key, 0) + 1

        best_key: tuple[int, float, int, int] | None = None
        best_f = 0
        for f in range(n_folds):
            projected_len = len(folds[f]) + c_size
            overflow = max(0, projected_len - max_target[f])
            # L1 marginal imbalance change across all stratified fields
            imbalance = 0.0
            for skey, add_cnt in comp_strata.items():
                target_f = float(global_strata[skey]) * (float(max_target[f]) / float(max(1, total_n)))
                cur_cnt = float(fold_strata[f].get(skey, 0))
                imbalance += abs((cur_cnt + float(add_cnt)) - target_f) - abs(cur_cnt - target_f)
            cand_key = (overflow, round(imbalance, 9), projected_len, f)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_f = f

        folds[best_f].extend(comp)
        for skey, add_cnt in comp_strata.items():
            fold_strata[best_f][skey] = fold_strata[best_f].get(skey, 0) + add_cnt

    for f in range(n_folds):
        folds[f].sort()
    return folds


def select_optimal_weight_index(
    *,
    inner_valid_rates: np.ndarray,
    inner_mean_ious: np.ndarray,
    inner_acc85s: np.ndarray,
    l2_dist2_to_baseline: np.ndarray,
    l2_shrinkage_lambda: float,
    acc_tie_weight: float,
) -> int:
    """Apply the fixed lexicographic selection rule uniformly across folds and front-ends."""
    best_key: tuple[float, float, float, int] | None = None
    best_idx = 0
    for w_idx in range(int(inner_valid_rates.size)):
        vr = round(float(inner_valid_rates[w_idx]), 9)
        dist2 = float(l2_dist2_to_baseline[w_idx])
        j_obj = (
            float(inner_mean_ious[w_idx])
            + float(acc_tie_weight) * float(inner_acc85s[w_idx])
            - float(l2_shrinkage_lambda) * dist2
        )
        key = (vr, round(j_obj, 12), -round(dist2, 12), -w_idx)
        if best_key is None or key > best_key:
            best_key = key
            best_idx = w_idx
    return int(best_idx)


def compute_exact_mcnemar(base_hits: Sequence[bool], cand_hits: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary accuracy outcomes."""
    n = len(base_hits)
    if n != len(cand_hits):
        raise ValueError("Mismatched paired lengths for McNemar test.")
    n01 = sum(1 for b, c in zip(base_hits, cand_hits) if (not b) and c)  # candidate fixes baseline miss
    n10 = sum(1 for b, c in zip(base_hits, cand_hits) if b and (not c))  # candidate breaks baseline hit
    m = n01 + n10
    if m == 0:
        p_val = 1.0
    else:
        obs = math.comb(m, n01)
        p_val = sum(math.comb(m, k) for k in range(m + 1) if math.comb(m, k) <= obs) * (0.5 ** m)
        p_val = min(1.0, max(0.0, float(p_val)))
    return {
        "n": n,
        "n01_improved": int(n01),
        "n10_regressed": int(n10),
        "discordant_total": int(m),
        "exact_p_value": float(p_val),
    }


def compute_wilcoxon_signed_rank(deltas: Sequence[float]) -> dict[str, Any]:
    """Pure-NumPy two-sided tie-aware Wilcoxon signed-rank test on paired differences."""
    arr = np.asarray(deltas, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = int(nz.size)
    if m == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "p_value": 1.0, "method": "degenerate_zero_diff"}

    ranks = _average_ranks(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_plus, w_minus)

    # Exact bitmask enumeration when m <= 18 and no ties (otherwise normal approx with tie correction)
    _, counts = np.unique(np.abs(nz), return_counts=True)
    has_ties = bool(np.any(counts > 1))
    if m <= 18 and not has_ties:
        r_int = ranks.astype(np.int64)
        total_combs = 1 << m
        extreme = 0
        for mask in range(total_combs):
            wp = 0
            for b in range(m):
                if (mask >> b) & 1:
                    wp += int(r_int[b])
            wm = int(m * (m + 1) // 2) - wp
            if min(wp, wm) <= int(round(w_stat)):
                extreme += 1
        p_val = min(1.0, max(0.0, float(extreme) / float(total_combs)))
        method = "exact"
    else:
        mean_w = float(m * (m + 1)) / 4.0
        tie_term = float(np.sum(counts * (counts * counts - 1)))
        var_w = (float(m * (m + 1) * (2 * m + 1)) - 0.5 * tie_term) / 24.0
        if var_w <= 1e-12:
            p_val = 1.0
        else:
            z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
            z = max(0.0, z)
            p_val = min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))
        method = "normal_approx_tie_corrected"
    return {
        "n_nonzero": m,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "p_value": float(p_val),
        "method": method,
    }


def compute_paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 1106,
) -> dict[str, float]:
    """Deterministic paired nonparametric bootstrap 95% CI over independent image units."""
    arr = np.asarray(deltas, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def _evaluate_oof_predictions(
    *,
    std_entries: Sequence[CachedImageEntry],
    oof_weight_indices: Sequence[int],
    candidate_weights: np.ndarray,
    thresholds: Mapping[str, float],
    confidence_bins: Sequence[float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute OOF metrics, calibration, and subgroup scores for N non-overlapping standard images."""
    samples_scored: list[dict[str, Any]] = []
    for i, entry in enumerate(std_entries):
        w_vec = candidate_weights[oof_weight_indices[i]]
        res = score_cached_entry(
            entry,
            w_vec,
            confident_threshold=float(thresholds["confident_threshold"]),
            review_threshold=float(thresholds["review_threshold"]),
            min_margin_over_runner_up=float(thresholds["min_margin_over_runner_up"]),
        )
        res["attributes"] = dict(entry.attributes)
        samples_scored.append(res)

    n = len(samples_scored)
    ious = [float(s["iou"] or 0.0) for s in samples_scored]
    valid_cnt = sum(1 for s in samples_scored if s["is_valid_prediction"])
    mces = [float(s["mce_px"]) for s in samples_scored if s["mce_px"] is not None]
    nmces = [float(s["nmce"]) for s in samples_scored if s["nmce"] is not None]
    confs = np.asarray([float(s["confidence"]) for s in samples_scored], dtype=np.float64)
    iou_arr = np.asarray(ious, dtype=np.float64)
    a85_arr = np.asarray([1.0 if v >= 0.85 else 0.0 for v in ious], dtype=np.float64)

    pearson_r = _pearson_corr(confs, iou_arr)
    spearman_rho = _pearson_corr(_average_ranks(confs), _average_ranks(iou_arr)) if n >= 2 else None
    conf_true = [s for s in samples_scored if s["is_confident"]]
    false_conf_cnt = sum(1 for s in conf_true if float(s["iou"] or 0.0) < 0.75)

    # Confidence-bin calibration (explicitly keyed on confidence bin, not IoU)
    cal_bins: list[dict[str, Any]] = []
    ece_sum = 0.0
    for b_i in range(len(confidence_bins) - 1):
        lo = float(confidence_bins[b_i])
        hi = float(confidence_bins[b_i + 1])
        is_last = b_i == len(confidence_bins) - 2
        if is_last:
            mem = [s for s in samples_scored if lo <= float(s["confidence"]) <= hi + 1e-9]
        else:
            mem = [s for s in samples_scored if lo <= float(s["confidence"]) < hi]
        cnt = len(mem)
        if cnt > 0:
            mc = float(np.mean([float(m["confidence"]) for m in mem]))
            mi = float(np.mean([float(m["iou"] or 0.0) for m in mem]))
            acc85_bin = float(np.mean([1.0 if float(m["iou"] or 0.0) >= 0.85 else 0.0 for m in mem]))
            ece_sum += (float(cnt) / float(n)) * abs(mc - acc85_bin)
        else:
            mc = mi = acc85_bin = None
        cal_bins.append(
            {
                "confidence_bin_label": f"[{lo:.2f}, {hi:.2f}{']' if is_last else ')'}",
                "count": cnt,
                "bin_mean_confidence": mc,
                "bin_mean_iou": mi,
                "bin_acc_at_0.85": acc85_bin,
            }
        )

    subgroups: dict[str, dict[str, Any]] = {}
    for field_name in ("background_type", "lighting_condition", "aspect_category"):
        vals = sorted({str(s["attributes"].get(field_name)) for s in samples_scored})
        subgroups[field_name] = {}
        for v in vals:
            grp = [s for s in samples_scored if str(s["attributes"].get(field_name)) == v]
            g_ious = [float(s["iou"] or 0.0) for s in grp]
            subgroups[field_name][v] = {
                "sample_count": len(grp),
                "mean_iou": float(np.mean(g_ious)),
                "acc_at_0.85": float(np.mean([1.0 if x >= 0.85 else 0.0 for x in g_ious])),
            }

    agg = {
        "standard_count": n,
        "valid_detection_rate": float(valid_cnt / float(n)) if n > 0 else 0.0,
        "mean_iou": float(np.mean(iou_arr)) if n > 0 else 0.0,
        "median_iou": float(np.median(iou_arr)) if n > 0 else 0.0,
        "acc_at_0.75": float(np.mean([1.0 if v >= 0.75 else 0.0 for v in ious])) if n > 0 else 0.0,
        "acc_at_0.85": float(np.mean(a85_arr)) if n > 0 else 0.0,
        "acc_at_0.90": float(np.mean([1.0 if v >= 0.90 else 0.0 for v in ious])) if n > 0 else 0.0,
        "mce_px_valid": float(np.mean(mces)) if mces else None,
        "nmce_valid": float(np.mean(nmces)) if nmces else None,
        "confidence_pearson_r": _safe_finite(pearson_r),
        "confidence_spearman_rho": _safe_finite(spearman_rho),
        "confident_count": len(conf_true),
        "false_confident_lt075_count": false_conf_cnt,
        "false_confident_lt075_rate": float(false_conf_cnt / float(len(conf_true))) if conf_true else 0.0,
        "ece_vs_acc85": float(ece_sum) if n > 0 else None,
        "confidence_bins": cal_bins,
        "subgroups": subgroups,
    }
    return agg, samples_scored


def run_nested_cv_for_frontend(
    *,
    frontend_id: str,
    std_entries: Sequence[CachedImageEntry],
    clip_entries: Sequence[CachedImageEntry],
    simplex_bundle: dict[str, Any],
    exp_cfg: Exp6Config,
    dhash_threshold: int,
    label: str,
    run_loocv: bool = False,
) -> dict[str, Any]:
    """Execute Repeated Stratified Grouped Nested 4-Fold CV (strictly leakage-free)."""
    w_mat: np.ndarray = simplex_bundle["reduced_weights"]
    w_base = np.asarray([exp_cfg.production_weights[k] for k in _SCORING_WEIGHT_KEYS], dtype=np.float64)
    dist2_vec = np.sum((w_mat - w_base[None, :]) ** 2, axis=1)

    valid_mat, iou_mat, acc85_mat = precompute_weight_grid_matrices(std_entries, w_mat)
    n_std = len(std_entries)
    comp_info = build_dhash_components(std_entries, dhash_threshold=dhash_threshold)
    components = comp_info["components"]

    # Production baseline OOF reference on cached features (exact fixed weights idx 0)
    prod_agg, prod_samples = _evaluate_oof_predictions(
        std_entries=std_entries,
        oof_weight_indices=[0] * n_std,
        candidate_weights=w_mat,
        thresholds=exp_cfg.production_thresholds,
        confidence_bins=exp_cfg.confidence_bins,
    )
    prod_ious = [float(s["iou"] or 0.0) for s in prod_samples]
    prod_a75 = [bool(s["acc_at_0.75"]) for s in prod_samples]
    prod_a85 = [bool(s["acc_at_0.85"]) for s in prod_samples]
    prod_a90 = [bool(s["acc_at_0.90"]) for s in prod_samples]
    prod_clip = [
        score_cached_entry(
            ce,
            w_mat[0],
            confident_threshold=exp_cfg.production_thresholds["confident_threshold"],
            review_threshold=exp_cfg.production_thresholds["review_threshold"],
            min_margin_over_runner_up=exp_cfg.production_thresholds["min_margin_over_runner_up"],
        )
        for ce in clip_entries
    ]

    repeat_records: list[dict[str, Any]] = []
    outer_fold_rows: list[dict[str, Any]] = []
    per_image_repeat_ious = np.zeros((len(exp_cfg.repeat_seeds), n_std), dtype=np.float64)
    per_image_repeat_a85 = np.zeros((len(exp_cfg.repeat_seeds), n_std), dtype=np.float64)
    all_selected_w_indices: list[int] = []
    canonical_oof_samples: list[dict[str, Any]] = []

    for rep_idx, seed in enumerate(exp_cfg.repeat_seeds):
        outer_folds = build_stratified_group_folds(
            std_entries,
            components,
            n_folds=exp_cfg.outer_folds,
            seed=seed,
            stratify_fields=exp_cfg.cv_stratify_fields,
        )
        oof_w_indices = [0] * n_std
        for f_idx, test_idx in enumerate(outer_folds):
            test_set = set(test_idx)
            train_idx = [i for i in range(n_std) if i not in test_set]
            # Assert strict non-overlap and group integrity
            if not train_idx or not test_idx or test_set.intersection(train_idx):  # pragma: no cover
                raise AssertionError("Outer CV fold overlap or empty split.")

            inner_folds = build_stratified_group_folds(
                std_entries,
                components,
                n_folds=exp_cfg.inner_folds,
                seed=seed * 100 + f_idx,
                stratify_fields=exp_cfg.cv_stratify_fields,
                subset_indices=train_idx,
            )
            # Average inner validation performance across inner_k validation folds
            inner_vr = np.mean(np.stack([np.mean(valid_mat[iv, :], axis=0) for iv in inner_folds if iv], axis=0), axis=0)
            inner_mi = np.mean(np.stack([np.mean(iou_mat[iv, :], axis=0) for iv in inner_folds if iv], axis=0), axis=0)
            inner_a85 = np.mean(np.stack([np.mean(acc85_mat[iv, :], axis=0) for iv in inner_folds if iv], axis=0), axis=0)

            best_w_idx = select_optimal_weight_index(
                inner_valid_rates=inner_vr,
                inner_mean_ious=inner_mi,
                inner_acc85s=inner_a85,
                l2_dist2_to_baseline=dist2_vec,
                l2_shrinkage_lambda=exp_cfg.l2_shrinkage_lambda,
                acc_tie_weight=exp_cfg.acc_085_tie_weight,
            )
            all_selected_w_indices.append(best_w_idx)
            for ti in test_idx:
                oof_w_indices[ti] = best_w_idx

            # Record outer fold held-out metrics alongside training objective
            fold_test_valid = float(np.mean(valid_mat[test_idx, best_w_idx]))
            fold_test_iou = float(np.mean(iou_mat[test_idx, best_w_idx]))
            fold_test_a85 = float(np.mean(acc85_mat[test_idx, best_w_idx]))
            fold_base_iou = float(np.mean(iou_mat[test_idx, 0]))
            sel_w_dict = _weights_tuple_to_dict(w_mat[best_w_idx])

            # Clipped safety check under this fold's selected weights
            fold_clip_res = [
                score_cached_entry(
                    ce,
                    w_mat[best_w_idx],
                    confident_threshold=exp_cfg.production_thresholds["confident_threshold"],
                    review_threshold=exp_cfg.production_thresholds["review_threshold"],
                    min_margin_over_runner_up=exp_cfg.production_thresholds["min_margin_over_runner_up"],
                )
                for ce in clip_entries
            ]
            outer_fold_rows.append(
                {
                    "analysis_tag": label,
                    "frontend_id": frontend_id,
                    "repeat_idx": rep_idx + 1,
                    "seed": int(seed),
                    "outer_fold": f_idx + 1,
                    "train_count": len(train_idx),
                    "test_count": len(test_idx),
                    "selected_w_idx": best_w_idx,
                    **{f"w_{k}": sel_w_dict[k] for k in _SCORING_WEIGHT_KEYS},
                    "inner_valid_rate": float(inner_vr[best_w_idx]),
                    "inner_mean_iou": float(inner_mi[best_w_idx]),
                    "heldout_valid_rate": fold_test_valid,
                    "heldout_mean_iou": fold_test_iou,
                    "heldout_base_mean_iou": fold_base_iou,
                    "heldout_delta_iou": float(fold_test_iou - fold_base_iou),
                    "heldout_acc_at_0.85": fold_test_a85,
                    "clipped_manual_review_count": sum(1 for r in fold_clip_res if r["needs_manual_review"]),
                }
            )

        rep_agg, rep_samples = _evaluate_oof_predictions(
            std_entries=std_entries,
            oof_weight_indices=oof_w_indices,
            candidate_weights=w_mat,
            thresholds=exp_cfg.production_thresholds,
            confidence_bins=exp_cfg.confidence_bins,
        )
        rep_ious = [float(s["iou"] or 0.0) for s in rep_samples]
        rep_a75 = [bool(s["acc_at_0.75"]) for s in rep_samples]
        rep_a85 = [bool(s["acc_at_0.85"]) for s in rep_samples]
        rep_a90 = [bool(s["acc_at_0.90"]) for s in rep_samples]
        per_image_repeat_ious[rep_idx, :] = np.asarray(rep_ious, dtype=np.float64)
        per_image_repeat_a85[rep_idx, :] = np.asarray([1.0 if x else 0.0 for x in rep_a85], dtype=np.float64)

        mcnemar_75 = compute_exact_mcnemar(prod_a75, rep_a75)
        mcnemar_85 = compute_exact_mcnemar(prod_a85, rep_a85)
        mcnemar_90 = compute_exact_mcnemar(prod_a90, rep_a90)
        wilcoxon = compute_wilcoxon_signed_rank([c - b for b, c in zip(prod_ious, rep_ious)])

        repeat_records.append(
            {
                "repeat_idx": rep_idx + 1,
                "seed": int(seed),
                "oof_metrics": rep_agg,
                "paired_vs_production": {
                    "delta_mean_iou": float(rep_agg["mean_iou"] - prod_agg["mean_iou"]),
                    "delta_acc_at_0.85": float(rep_agg["acc_at_0.85"] - prod_agg["acc_at_0.85"]),
                    "mcnemar_0.75": mcnemar_75,
                    "mcnemar_0.85": mcnemar_85,
                    "mcnemar_0.90": mcnemar_90,
                    "wilcoxon_delta_iou": wilcoxon,
                },
            }
        )
        if rep_idx == 0:
            canonical_oof_samples = rep_samples

    # Image-level repeat-averaged paired deltas (N=56 independent images; NEVER pooled 5x56=280!)
    mean_img_oof_iou = np.mean(per_image_repeat_ious, axis=0)
    mean_img_oof_a85 = np.mean(per_image_repeat_a85, axis=0)
    img_deltas_iou = mean_img_oof_iou - np.asarray(prod_ious, dtype=np.float64)
    img_deltas_a85 = mean_img_oof_a85 - np.asarray([1.0 if x else 0.0 for x in prod_a85], dtype=np.float64)

    boot_delta_iou = compute_paired_bootstrap_ci(
        img_deltas_iou, n_resamples=exp_cfg.bootstrap_resamples, seed=exp_cfg.bootstrap_seed
    )
    boot_delta_a85 = compute_paired_bootstrap_ci(
        img_deltas_a85, n_resamples=exp_cfg.bootstrap_resamples, seed=exp_cfg.bootstrap_seed + 1
    )

    rep_mean_ious = [r["oof_metrics"]["mean_iou"] for r in repeat_records]
    rep_a85s = [r["oof_metrics"]["acc_at_0.85"] for r in repeat_records]
    rep_valid_rates = [r["oof_metrics"]["valid_detection_rate"] for r in repeat_records]
    fold_ious = [row["heldout_mean_iou"] for row in outer_fold_rows]

    # Consensus weight vector (diagnostic/descriptive ONLY): component-wise median snapped to nearest grid point
    sel_vecs = w_mat[all_selected_w_indices]
    med_vec = np.median(sel_vecs, axis=0)
    nearest_consensus_idx = int(np.argmin(np.sum((w_mat - med_vec[None, :]) ** 2, axis=1)))
    consensus_w_dict = _weights_tuple_to_dict(w_mat[nearest_consensus_idx])

    # Clipped audit under consensus weights (diagnostic/descriptive only)
    cons_clip = [
        score_cached_entry(
            ce,
            w_mat[nearest_consensus_idx],
            confident_threshold=exp_cfg.production_thresholds["confident_threshold"],
            review_threshold=exp_cfg.production_thresholds["review_threshold"],
            min_margin_over_runner_up=exp_cfg.production_thresholds["min_margin_over_runner_up"],
        )
        for ce in clip_entries
    ]

    # Optional 56-fold LOOCV sensitivity analysis
    loocv_summary: dict[str, Any] | None = None
    if run_loocv and n_std >= 3:
        loocv_w_indices: list[int] = []
        for i in range(n_std):
            tr = [j for j in range(n_std) if j != i]
            tr_vr = np.mean(valid_mat[tr, :], axis=0)
            tr_mi = np.mean(iou_mat[tr, :], axis=0)
            tr_a85 = np.mean(acc85_mat[tr, :], axis=0)
            loocv_w_indices.append(
                select_optimal_weight_index(
                    inner_valid_rates=tr_vr,
                    inner_mean_ious=tr_mi,
                    inner_acc85s=tr_a85,
                    l2_dist2_to_baseline=dist2_vec,
                    l2_shrinkage_lambda=exp_cfg.l2_shrinkage_lambda,
                    acc_tie_weight=exp_cfg.acc_085_tie_weight,
                )
            )
        loocv_agg, _ = _evaluate_oof_predictions(
            std_entries=std_entries,
            oof_weight_indices=loocv_w_indices,
            candidate_weights=w_mat,
            thresholds=exp_cfg.production_thresholds,
            confidence_bins=exp_cfg.confidence_bins,
        )
        loocv_summary = {
            "role": "sensitivity_analysis_only_not_for_promotion",
            "fold_count": n_std,
            "oof_metrics": loocv_agg,
            "unique_weights_selected": len(set(loocv_w_indices)),
        }

    # Optional full-1431 vs 300-reduced grid sensitivity check on global training view
    full_lattice_sens: dict[str, Any] | None = None
    if exp_cfg.evaluate_full_lattice_sensitivity:
        w_full = simplex_bundle["full_weights"]
        full_dist2 = np.sum((w_full - w_base[None, :]) ** 2, axis=1)
        fv, fi, fa = precompute_weight_grid_matrices(std_entries, w_full)
        full_best = select_optimal_weight_index(
            inner_valid_rates=np.mean(fv, axis=0),
            inner_mean_ious=np.mean(fi, axis=0),
            inner_acc85s=np.mean(fa, axis=0),
            l2_dist2_to_baseline=full_dist2,
            l2_shrinkage_lambda=exp_cfg.l2_shrinkage_lambda,
            acc_tie_weight=exp_cfg.acc_085_tie_weight,
        )
        red_best = select_optimal_weight_index(
            inner_valid_rates=np.mean(valid_mat, axis=0),
            inner_mean_ious=np.mean(iou_mat, axis=0),
            inner_acc85s=np.mean(acc85_mat, axis=0),
            l2_dist2_to_baseline=dist2_vec,
            l2_shrinkage_lambda=exp_cfg.l2_shrinkage_lambda,
            acc_tie_weight=exp_cfg.acc_085_tie_weight,
        )
        full_lattice_sens = {
            "role": "diagnostic_covering_audit_only",
            "full_lattice_best_weights": _weights_tuple_to_dict(w_full[full_best]),
            "full_lattice_in_sample_mean_iou": float(np.mean(fi[:, full_best])),
            "reduced_300_best_weights": _weights_tuple_to_dict(w_mat[red_best]),
            "reduced_300_in_sample_mean_iou": float(np.mean(iou_mat[:, red_best])),
            "in_sample_iou_gap": float(np.mean(fi[:, full_best]) - np.mean(iou_mat[:, red_best])),
        }

    return {
        "analysis_tag": label,
        "frontend_id": frontend_id,
        "evidence_role": "primary_oof_evidence" if dhash_threshold == exp_cfg.primary_dhash_threshold else "grouped_sensitivity_only",
        "dhash_grouping": {k: v for k, v in comp_info.items() if k != "components"},
        "production_baseline_cached": prod_agg,
        "canonical_repeat_1_oof": repeat_records[0],
        "repeated_nested_cv_summary": {
            "repeats": len(exp_cfg.repeat_seeds),
            "outer_folds_per_repeat": exp_cfg.outer_folds,
            "total_outer_folds": len(outer_fold_rows),
            "note": "Repeated predictions of identical images are aggregated per repeat / per image (N=56), never pooled into N=280 independent tests.",
            "oof_valid_rate_mean": float(np.mean(rep_valid_rates)),
            "oof_mean_iou_mean": float(np.mean(rep_mean_ious)),
            "oof_mean_iou_std_across_repeats": float(np.std(rep_mean_ious)),
            "oof_mean_iou_range": [float(np.min(rep_mean_ious)), float(np.max(rep_mean_ious))],
            "oof_acc85_mean": float(np.mean(rep_a85s)),
            "oof_acc85_std_across_repeats": float(np.std(rep_a85s)),
            "outer_fold_mean_iou_iqr": [
                float(np.percentile(fold_ious, 25)),
                float(np.percentile(fold_ious, 50)),
                float(np.percentile(fold_ious, 75)),
            ],
            "image_level_repeat_avg_n56_delta_iou": boot_delta_iou,
            "image_level_repeat_avg_n56_delta_acc85": boot_delta_a85,
            "wins_ties_losses_gt005_repeat1": {
                "wins": sum(1 for b, c in zip(prod_ious, [float(s["iou"] or 0.0) for s in canonical_oof_samples]) if c - b > 0.005),
                "losses": sum(1 for b, c in zip(prod_ious, [float(s["iou"] or 0.0) for s in canonical_oof_samples]) if b - c > 0.005),
                "ties": sum(1 for b, c in zip(prod_ious, [float(s["iou"] or 0.0) for s in canonical_oof_samples]) if abs(c - b) <= 0.005),
            },
        },
        "repeats": repeat_records,
        "outer_fold_rows": outer_fold_rows,
        "consensus_weights_descriptive_only": {
            "evidence_role": "diagnostic_descriptive_only_never_claim_oof",
            "weights": consensus_w_dict,
            "weights_index_in_reduced": nearest_consensus_idx,
            "unique_outer_weights_selected": len(set(all_selected_w_indices)),
            "weight_mean_across_20_folds": _weights_tuple_to_dict(np.mean(sel_vecs, axis=0)),
            "weight_std_across_20_folds": _weights_tuple_to_dict(np.std(sel_vecs, axis=0)),
        },
        "clipped_safety_audit": {
            "production_manual_review_count": sum(1 for r in prod_clip if r["needs_manual_review"]),
            "production_clipped_records": [
                {
                    "sample_id": r["sample_id"],
                    "selected_source": r["selected_source"],
                    "confidence": r["confidence"],
                    "needs_manual_review": r["needs_manual_review"],
                    "det_touches_boundary": r["det_touches_boundary"],
                    "det_is_clipped": r["det_is_clipped"],
                }
                for r in prod_clip
            ],
            "consensus_manual_review_count": sum(1 for r in cons_clip if r["needs_manual_review"]),
            "consensus_clipped_records": [
                {
                    "sample_id": r["sample_id"],
                    "selected_source": r["selected_source"],
                    "confidence": r["confidence"],
                    "needs_manual_review": r["needs_manual_review"],
                    "det_touches_boundary": r["det_touches_boundary"],
                    "det_is_clipped": r["det_is_clipped"],
                }
                for r in cons_clip
            ],
            "min_fold_manual_review_count": min((row["clipped_manual_review_count"] for row in outer_fold_rows), default=0),
        },
        "loocv_sensitivity": loocv_summary,
        "full_lattice_sensitivity": full_lattice_sens,
        "canonical_oof_samples": canonical_oof_samples,
    }


def run_decoupled_threshold_sensitivity(
    *,
    std_entries: Sequence[CachedImageEntry],
    clip_entries: Sequence[CachedImageEntry],
    weights_vec: Sequence[float],
    frontend_id: str,
    weights_label: str,
    exp_cfg: Exp6Config,
) -> list[dict[str, Any]]:
    """Evaluate confidence/review/margin thresholds separately without changing candidate ranking."""
    rows: list[dict[str, Any]] = []
    for conf_t in exp_cfg.threshold_confident_grid:
        for rev_t in exp_cfg.threshold_review_grid:
            if rev_t >= conf_t:
                continue
            for margin_t in exp_cfg.threshold_margin_grid:
                std_out = [
                    score_cached_entry(
                        e,
                        weights_vec,
                        confident_threshold=conf_t,
                        review_threshold=rev_t,
                        min_margin_over_runner_up=margin_t,
                    )
                    for e in std_entries
                ]
                clip_out = [
                    score_cached_entry(
                        e,
                        weights_vec,
                        confident_threshold=conf_t,
                        review_threshold=rev_t,
                        min_margin_over_runner_up=margin_t,
                    )
                    for e in clip_entries
                ]
                n = len(std_out)
                conf_preds = [s for s in std_out if s["is_confident"]]
                rev_preds = [s for s in std_out if s["needs_manual_review"]]
                lt075 = [s for s in std_out if float(s["iou"] or 0.0) < 0.75]
                false_conf = sum(1 for s in conf_preds if float(s["iou"] or 0.0) < 0.75)
                rev_recall_lt075 = (
                    float(sum(1 for s in lt075 if s["needs_manual_review"]) / float(len(lt075)))
                    if lt075
                    else None
                )
                rows.append(
                    {
                        "frontend_id": frontend_id,
                        "weights_label": weights_label,
                        "confident_threshold": float(conf_t),
                        "review_threshold": float(rev_t),
                        "min_margin_over_runner_up": float(margin_t),
                        "standard_count": n,
                        "confident_rate": float(len(conf_preds) / float(n)) if n else 0.0,
                        "manual_review_rate": float(len(rev_preds) / float(n)) if n else 0.0,
                        "false_confident_lt075_count": false_conf,
                        "false_confident_lt075_rate": float(false_conf / float(len(conf_preds))) if conf_preds else 0.0,
                        "review_recall_of_lt075": rev_recall_lt075,
                        "clipped_manual_review_count": sum(1 for s in clip_out if s["needs_manual_review"]),
                    }
                )
    return rows


def run_single_pipeline_arm_image(
    full_bgr: np.ndarray,
    metadata: ImageMetadata,
    *,
    frontend: Exp6FrontendConfig,
    arm_pipeline_cfg: dict[str, Any],
    coordinate_mode: str = "origin",
) -> tuple[DetectionResult, PipelineArtifacts, float, float | None]:
    """Execute Phases 2-5 end-to-end for one Exp6 full pipeline verification arm."""
    artifacts = PipelineArtifacts()
    t0 = time.perf_counter()
    t_prep0 = time.perf_counter()
    frame, pre_cond_ms, _ = preprocess_frame_with_conditioning(
        full_bgr,
        metadata,
        config=arm_pipeline_cfg,
        conditioning=frontend.conditioning,
    )
    total_prep_ms = (time.perf_counter() - t_prep0) * 1000.0
    artifacts.preprocessed = frame
    artifacts.stage_timings_ms["preprocessing"] = max(0.0, total_prep_ms - (pre_cond_ms or 0.0))
    if pre_cond_ms is not None:
        artifacts.stage_timings_ms["pre_conditioning"] = pre_cond_ms

    canny_res = detect_canny_edges(frame, config=arm_pipeline_cfg, artifacts=artifacts)
    morph_res = bridge_edge_gaps(canny_res.edges, config=arm_pipeline_cfg, artifacts=artifacts)
    det_res = run_document_detection(
        morph_res.image,
        frame=frame,
        config=arm_pipeline_cfg,
        artifacts=artifacts,
        fallback_to_manual=None,
        raise_on_empty=False,
    )
    if det_res.corners_working is not None and coordinate_mode == "pixel_center":
        det_res.corners_full_res = map_working_corners_to_full_res(
            det_res.corners_working, frame, coordinate_mode=coordinate_mode, clip=True
        )
    total_ms = (time.perf_counter() - t0) * 1000.0
    return det_res, artifacts, total_ms, pre_cond_ms


def _render_exp6_plot(summary: dict[str, Any], plot_path: Path) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    cv_map = summary["cross_validation_primary"]
    fids = [fid for fid in ("exp3_otsu_k3", "pre_clahe_otsu_k3") if fid in cv_map]
    if fids:
        x = np.arange(len(fids))
        base_ious = [float(cv_map[f]["production_baseline_cached"]["mean_iou"]) for f in fids]
        oof_ious = [float(cv_map[f]["repeated_nested_cv_summary"]["oof_mean_iou_mean"]) for f in fids]
        oracle_ious = [float(summary["oracle_summary"][f]["mean_oracle_best_iou"]) for f in fids]
        ax1.bar(x - 0.25, base_ious, 0.24, label="Prod Weights")
        ax1.bar(x, oof_ious, 0.24, label="Repeated OOF Mean")
        ax1.bar(x + 0.25, oracle_ious, 0.24, label="Phase 4 Oracle")
        ax1.set_xticks(x)
        ax1.set_xticklabels(fids, fontsize=9)
        ax1.set_ylim(0.0, 1.05)
        ax1.legend(fontsize=8)
    ax1.set_title("OOF Weight Tuning vs Baseline & Oracle Ceiling")
    ax1.grid(axis="y", alpha=0.3)

    if fids:
        k = np.arange(len(_SCORING_WEIGHT_KEYS))
        bw = [float(summary["reproducibility"]["production_weights"][w]) for w in _SCORING_WEIGHT_KEYS]
        ax2.bar(k - 0.22, bw, 0.22, label="Production")
        for idx_f, fid in enumerate(fids):
            cw = [float(cv_map[fid]["consensus_weights_descriptive_only"]["weights"][w]) for w in _SCORING_WEIGHT_KEYS]
            ax2.bar(k + idx_f * 0.22, cw, 0.22, label=f"{fid} (consensus)")
        ax2.set_xticks(k)
        ax2.set_xticklabels([w.replace("_", "\n") for w in _SCORING_WEIGHT_KEYS], fontsize=8)
        ax2.set_ylim(0.0, 0.65)
        ax2.legend(fontsize=8)
    ax2.set_title("Scoring Weight Vectors (Production vs Consensus Descriptive)")
    ax2.grid(axis="y", alpha=0.3)

    if fids:
        for fid in fids:
            sub = cv_map[fid]["canonical_repeat_1_oof"]["oof_metrics"]["subgroups"]["background_type"]
            cats = sorted(sub.keys())
            xs = np.arange(len(cats))
            ax3.plot(xs, [sub[c]["mean_iou"] for c in cats], marker="o", label=f"{fid} OOF")
            ax3.set_xticks(xs)
            ax3.set_xticklabels(cats, rotation=15, fontsize=8)
        ax3.set_ylim(0.0, 1.05)
        ax3.legend(fontsize=8)
    ax3.set_title("Background-Type Subgroup OOF Mean IoU (Repeat 1)")
    ax3.grid(axis="y", alpha=0.3)

    pipe_rows = summary["pipeline_comparison_table"]
    if pipe_rows:
        xp = np.arange(len(pipe_rows))
        ax4.bar(xp - 0.18, [float(r["mean_iou"] or 0.0) for r in pipe_rows], 0.36, label="Mean IoU")
        ax4.bar(xp + 0.18, [float(r["acc_at_0.85"] or 0.0) for r in pipe_rows], 0.36, label="Acc@0.85")
        ax4.set_xticks(xp)
        ax4.set_xticklabels([r["arm_id"].replace("pipe_", "") for r in pipe_rows], rotation=22, ha="right", fontsize=7)
        ax4.set_ylim(0.0, 1.05)
        ax4.legend(fontsize=8)
    ax4.set_title("5 Full Pipeline Executions (Prod Ref vs Descriptive Consensus)")
    ax4.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    tmp = plot_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, plot_path)


def _save_reranking_visuals(
    *,
    changed_samples: Sequence[dict[str, Any]],
    eff_photos_dir: Path,
    base_pipeline_cfg: dict[str, Any],
    max_upload_size_mb: float,
    comparisons_dir: Path,
    max_visual_samples: int = 8,
) -> list[str]:
    """Render side-by-side GT/baseline/tuned overlays on images where rank changed."""
    if not changed_samples or max_visual_samples <= 0:
        return []
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for item in list(changed_samples)[:max_visual_samples]:
        fn = str(item["filename"])
        img, _ = load_image(
            eff_photos_dir / fn,
            config=base_pipeline_cfg,
            max_upload_size_mb=max_upload_size_mb,
            exif_auto_orient=True,
        )
        h, w = img.shape[:2]
        scale = min(1.0, 900.0 / float(max(h, w)))
        vis = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
        del img

        def _draw(pts: Any, color: tuple[int, int, int], thickness: int) -> None:
            if pts is None:
                return
            arr = np.round(np.asarray(pts, dtype=np.float64) * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [arr], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

        _draw(item.get("gt_corners"), (0, 220, 0), 3)       # Green = GT
        _draw(item.get("base_corners"), (0, 140, 255), 2)   # Orange = Prod baseline
        _draw(item.get("tuned_corners"), (255, 80, 0), 2)   # Blue = CV consensus
        cv2.putText(
            vis,
            f"{item['arm_id']} {item['sample_id']} base={item['base_iou']:.3f} tuned={item['tuned_iou']:.3f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out_path = comparisons_dir / f"{item['arm_id']}_{item['sample_id']}.png"
        ok, buf = cv2.imencode(".png", vis)
        if ok:
            tmp = out_path.with_suffix(".tmp.png")
            tmp.write_bytes(buf.tobytes())
            os.replace(tmp, out_path)
            saved.append(out_path.as_posix())
        del vis
    return saved


def run_exp6_experiment(
    *,
    config_path: Path | str = DEFAULT_EXP6_CONFIG_PATH,
    photos_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
    metrics_dir: Path | str | None = None,
    plot_path: Path | str | None = None,
    comparisons_dir: Path | str | None = None,
    save_outputs: bool = True,
    run_loocv: bool | None = None,
    max_visual_samples: int = 8,
) -> dict[str, Any]:
    """Run complete Exp6 cached CV evaluation, 5 full pipeline verifications, and diagnostics."""
    t_bench0 = time.perf_counter()
    exp_cfg = load_exp6_config(config_path)
    base_cfg = load_config(validate=True)

    eff_manifest_path = _resolve_path(exp_cfg.manifest_path)
    if not eff_manifest_path.exists():
        raise ScannerError(f"Frozen dataset manifest not found: {eff_manifest_path}")
    try:
        manifest = json.loads(eff_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ScannerError(f"Failed to parse manifest {eff_manifest_path}: {exc}") from exc
    images = manifest.get("images", []) if isinstance(manifest, dict) else []
    if not isinstance(images, list) or not images:
        raise ScannerError("Evaluation dataset manifest contains 0 images.")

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

    total_expected = int(manifest.get("total_image_count", len(images)))
    std_expected = int(manifest.get("standard_image_count", sum(1 for r in images if not r.get("is_clipped", False))))
    clip_expected = int(manifest.get("clipped_image_count", sum(1 for r in images if r.get("is_clipped", False))))
    if exp_cfg.verify_manifest:
        verification_result = _verify_frozen_manifest(
            manifest_path=eff_manifest_path,
            photos_dir=eff_photos_dir,
            annotations_dir=eff_ann_dir,
            expected_total=total_expected,
            expected_standard=std_expected,
            expected_clipped=clip_expected,
        )
        if not verification_result.get("verified", False):
            raise ScannerError("Frozen dataset manifest verification failed: " + "; ".join(verification_result.get("errors", [])))
    else:
        verification_result = {"verified": False, "skipped_by_config": True}

    if exp_cfg.expected_dataset_version and str(manifest.get("dataset_version", "")) != exp_cfg.expected_dataset_version:
        raise ConfigurationError("Manifest dataset_version mismatch.")

    ordered_records = sorted(images, key=lambda rec: (str(rec.get("sample_id", "")), str(rec.get("filename", ""))))
    eff_metrics_dir = _resolve_path(metrics_dir) if metrics_dir is not None else _resolve_path(exp_cfg.metrics_dir)
    eff_plot_path = _resolve_path(plot_path) if plot_path is not None else _resolve_path(exp_cfg.plot_path)
    eff_comp_dir = _resolve_path(comparisons_dir) if comparisons_dir is not None else _resolve_path(exp_cfg.comparisons_dir)

    print(f"[Exp6] Generating bounded simplex lattice ({exp_cfg.expected_full_lattice_count} -> {exp_cfg.reduced_count})...", flush=True)
    full_points, base_idx = generate_bounded_simplex_lattice(
        sum_units=exp_cfg.simplex_sum_units,
        bounds_units=exp_cfg.simplex_bounds_units,
        production_weights=exp_cfg.production_weights,
        expected_count=exp_cfg.expected_full_lattice_count,
    )
    simplex_bundle = reduce_simplex_farthest_first(
        full_points,
        baseline_idx=base_idx,
        target_count=exp_cfg.reduced_count,
        sum_units=exp_cfg.simplex_sum_units,
    )

    # --- Stage 1: Extract Phase 4/5 cached candidate tables for tuned front-ends (one image at a time) ---
    tuned_fids = [fid for fid in ("exp3_otsu_k3", "pre_clahe_otsu_k3") if fid in exp_cfg.frontends]
    frontend_cfgs = {fid: exp_cfg.frontends[fid].build_pipeline_config(base_cfg) for fid in tuned_fids}
    cached_by_frontend: dict[str, list[CachedImageEntry]] = {fid: [] for fid in tuned_fids}

    t_cache0 = time.perf_counter()
    print(f"[Exp6][Stage 1/3] Caching Phase 4/5 candidate features across {len(ordered_records)} images...", flush=True)
    for idx, rec in enumerate(ordered_records):
        sid = str(rec["sample_id"])
        fn = str(rec["filename"])
        t_l0 = time.perf_counter()
        full_bgr, meta = load_image(
            eff_photos_dir / fn,
            config=base_cfg,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
            exif_auto_orient=True,
        )
        load_ms = (time.perf_counter() - t_l0) * 1000.0
        ah, aw = int(full_bgr.shape[0]), int(full_bgr.shape[1])
        ew, eh = int(rec.get("corrected_width", aw)), int(rec.get("corrected_height", ah))
        if (aw, ah) != (ew, eh):
            del full_bgr, meta
            raise GeometryError(f"{sid} ({fn}): loaded shape {(aw, ah)} != manifest {(ew, eh)}.")

        for fid in tuned_fids:
            entry = build_cached_image_entry(
                full_bgr,
                meta,
                record=rec,
                frontend=exp_cfg.frontends[fid],
                frontend_cfg=frontend_cfgs[fid],
                coordinate_mode=exp_cfg.coordinate_mode,
                bounds_tolerance_px=exp_cfg.bounds_tolerance_px,
                load_ms=load_ms,
                stratification_fields=exp_cfg.stratification_fields,
            )
            cached_by_frontend[fid].append(entry)
        del full_bgr, meta
        if idx == 0 or (idx + 1) % 10 == 0 or (idx + 1) == len(ordered_records):
            print(f"[Exp6][Stage 1/3] cached {idx + 1}/{len(ordered_records)} images | elapsed={time.perf_counter() - t_cache0:.1f}s", flush=True)
    cache_wall_s = time.perf_counter() - t_cache0
    gc.collect()

    # --- Stage 2: Oracle Ceiling, Repeated Nested CV, Sensitivity & Decoupled Thresholds ---
    t_cv0 = time.perf_counter()
    eff_loocv = exp_cfg.run_loocv_sensitivity if run_loocv is None else bool(run_loocv)
    print(f"[Exp6][Stage 2/3] Running Repeated Grouped Nested CV ({len(exp_cfg.repeat_seeds)}x{exp_cfg.outer_folds}x{exp_cfg.inner_folds})...", flush=True)

    cv_primary: dict[str, Any] = {}
    cv_dhash10_sensitivity: dict[str, Any] = {}
    oracle_summary: dict[str, Any] = {}
    oracle_rows: list[dict[str, Any]] = []
    cv_fold_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    consensus_weights_by_frontend: dict[str, dict[str, float]] = {}

    for fid in tuned_fids:
        all_entries = cached_by_frontend[fid]
        std_entries = [e for e in all_entries if not e.is_clipped]
        clip_entries = [e for e in all_entries if e.is_clipped]

        # Oracle ceiling audit
        base_scored = [score_cached_entry(e, simplex_bundle["reduced_weights"][0]) for e in std_entries]
        base_ious = [float(s["iou"] or 0.0) for s in base_scored]
        oracle_ious = [float(e.oracle_best_candidate_iou or 0.0) for e in std_entries]
        cluttered_idx = [i for i, e in enumerate(std_entries) if e.attributes.get("background_type") == "cluttered"]
        oracle_summary[fid] = {
            "standard_count": len(std_entries),
            "mean_winner_prod_iou": float(np.mean(base_ious)) if base_ious else 0.0,
            "mean_oracle_best_iou": float(np.mean(oracle_ious)) if oracle_ious else 0.0,
            "mean_ranking_headroom_iou": float(np.mean([o - b for o, b in zip(oracle_ious, base_ious)])) if base_ious else 0.0,
            "cluttered_mean_winner_iou": float(np.mean([base_ious[i] for i in cluttered_idx])) if cluttered_idx else None,
            "cluttered_mean_oracle_iou": float(np.mean([oracle_ious[i] for i in cluttered_idx])) if cluttered_idx else None,
            "zero_candidate_count": sum(1 for e in std_entries if len(e.candidates) == 0),
        }
        for i, e in enumerate(std_entries):
            oracle_rows.append(
                {
                    "frontend_id": fid,
                    "sample_id": e.sample_id,
                    "filename": e.filename,
                    "background_type": e.attributes.get("background_type"),
                    "lighting_condition": e.attributes.get("lighting_condition"),
                    "candidate_count": len(e.candidates),
                    "prod_winner_iou": base_ious[i],
                    "oracle_best_candidate_iou": oracle_ious[i],
                    "ranking_headroom_iou": float(oracle_ious[i] - base_ious[i]),
                    "prod_winner_confidence": base_scored[i]["confidence"],
                }
            )

        # Primary dHash <= 5 nested CV
        prim_res = run_nested_cv_for_frontend(
            frontend_id=fid,
            std_entries=std_entries,
            clip_entries=clip_entries,
            simplex_bundle=simplex_bundle,
            exp_cfg=exp_cfg,
            dhash_threshold=exp_cfg.primary_dhash_threshold,
            label=f"primary_dhash_le_{exp_cfg.primary_dhash_threshold}",
            run_loocv=eff_loocv,
        )
        cv_primary[fid] = prim_res
        cv_fold_rows.extend(prim_res["outer_fold_rows"])
        consensus_weights_by_frontend[fid] = prim_res["consensus_weights_descriptive_only"]["weights"]

        # Secondary dHash <= 10 sensitivity analysis
        sens_res = run_nested_cv_for_frontend(
            frontend_id=fid,
            std_entries=std_entries,
            clip_entries=clip_entries,
            simplex_bundle=simplex_bundle,
            exp_cfg=exp_cfg,
            dhash_threshold=exp_cfg.sensitivity_dhash_threshold,
            label=f"sensitivity_dhash_le_{exp_cfg.sensitivity_dhash_threshold}",
            run_loocv=False,
        )
        cv_dhash10_sensitivity[fid] = {
            k: sens_res[k]
            for k in (
                "analysis_tag",
                "frontend_id",
                "evidence_role",
                "dhash_grouping",
                "repeated_nested_cv_summary",
                "consensus_weights_descriptive_only",
                "clipped_safety_audit",
            )
        }
        cv_fold_rows.extend(sens_res["outer_fold_rows"])

        # Decoupled post-hoc threshold sensitivity on fixed production & consensus weights
        threshold_rows.extend(
            run_decoupled_threshold_sensitivity(
                std_entries=std_entries,
                clip_entries=clip_entries,
                weights_vec=_weights_dict_to_tuple(exp_cfg.production_weights),
                frontend_id=fid,
                weights_label="production",
                exp_cfg=exp_cfg,
            )
        )
        threshold_rows.extend(
            run_decoupled_threshold_sensitivity(
                std_entries=std_entries,
                clip_entries=clip_entries,
                weights_vec=_weights_dict_to_tuple(consensus_weights_by_frontend[fid]),
                frontend_id=fid,
                weights_label="cv_consensus_descriptive_only",
                exp_cfg=exp_cfg,
            )
        )
    cv_wall_s = time.perf_counter() - t_cv0

    # --- Stage 3: Execute exact 5 full end-to-end pipeline verification arms (one image at a time) ---
    t_pipe0 = time.perf_counter()
    print(f"[Exp6][Stage 3/3] Executing {len(exp_cfg.pipeline_arms)} full pipeline verification arms across {len(ordered_records)} images...", flush=True)
    arm_cfgs_by_id: dict[str, dict[str, Any]] = {}
    arm_weights_by_id: dict[str, dict[str, float]] = {}
    for arm in exp_cfg.pipeline_arms:
        fe = exp_cfg.frontends[arm.frontend_id]
        w_dict = exp_cfg.production_weights if arm.weights_source == "production" else consensus_weights_by_frontend[arm.frontend_id]
        arm_weights_by_id[arm.arm_id] = dict(w_dict)
        arm_cfgs_by_id[arm.arm_id] = fe.build_pipeline_config(base_cfg, weights=w_dict)

    std_res_by_arm: dict[str, list[SampleEvaluationResult]] = {a.arm_id: [] for a in exp_cfg.pipeline_arms}
    clip_res_by_arm: dict[str, list[SampleEvaluationResult]] = {a.arm_id: [] for a in exp_cfg.pipeline_arms}
    winner_corners_by_arm: dict[str, dict[str, np.ndarray | None]] = {a.arm_id: {} for a in exp_cfg.pipeline_arms}
    gt_corners_by_sid: dict[str, Any] = {str(r["sample_id"]): r["corners"] for r in ordered_records}

    for idx, rec in enumerate(ordered_records):
        sid = str(rec["sample_id"])
        fn = str(rec["filename"])
        t_l0 = time.perf_counter()
        full_bgr, meta = load_image(
            eff_photos_dir / fn,
            config=base_cfg,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
            exif_auto_orient=True,
        )
        load_ms = (time.perf_counter() - t_l0) * 1000.0
        ah, aw = int(full_bgr.shape[0]), int(full_bgr.shape[1])
        attrs = {f: rec.get(f) for f in exp_cfg.stratification_fields}
        attrs["is_clipped"] = bool(rec.get("is_clipped", False))

        for arm in exp_cfg.pipeline_arms:
            det_res, artifacts, tot_ms, pre_cond_ms = run_single_pipeline_arm_image(
                full_bgr,
                meta,
                frontend=exp_cfg.frontends[arm.frontend_id],
                arm_pipeline_cfg=arm_cfgs_by_id[arm.arm_id],
                coordinate_mode=exp_cfg.coordinate_mode,
            )
            se = evaluate_detection_sample(
                det_res,
                sample_id=sid,
                filename=fn,
                image_width=aw,
                image_height=ah,
                gt_corners=rec["corners"],
                is_clipped=bool(rec.get("is_clipped", False)),
                gt_clipped_edges=rec.get("clipped_edges", []),
                attributes=attrs,
                artifacts=artifacts,
                image_loading_ms=load_ms,
                total_pipeline_ms=tot_ms,
                iou_thresholds=exp_cfg.iou_thresholds,
                bounds_tolerance_px=exp_cfg.bounds_tolerance_px,
            )
            enriched = _enrich_track_b_timings(se, pre_cond_ms)
            winner_corners_by_arm[arm.arm_id][sid] = det_res.corners_full_res
            if enriched.is_clipped:
                clip_res_by_arm[arm.arm_id].append(enriched)
            else:
                std_res_by_arm[arm.arm_id].append(enriched)
        del full_bgr, meta
        if idx == 0 or (idx + 1) % 10 == 0 or (idx + 1) == len(ordered_records):
            print(f"[Exp6][Stage 3/3] evaluated {idx + 1}/{len(ordered_records)} images | elapsed={time.perf_counter() - t_pipe0:.1f}s", flush=True)

    # Verify cached-vs-live parity on every tuned/ref arm sharing a cached frontend
    parity_checks: dict[str, Any] = {}
    for arm in exp_cfg.pipeline_arms:
        if arm.frontend_id not in cached_by_frontend:
            continue
        live_by_sid = {s.sample_id: s for s in (std_res_by_arm[arm.arm_id] + clip_res_by_arm[arm.arm_id])}
        w_vec = _weights_dict_to_tuple(arm_weights_by_id[arm.arm_id])
        max_iou_diff = 0.0
        max_conf_diff = 0.0
        flag_mismatches = 0
        for ce in cached_by_frontend[arm.frontend_id]:
            c_res = score_cached_entry(
                ce,
                w_vec,
                confident_threshold=exp_cfg.production_thresholds["confident_threshold"],
                review_threshold=exp_cfg.production_thresholds["review_threshold"],
                min_margin_over_runner_up=exp_cfg.production_thresholds["min_margin_over_runner_up"],
            )
            l_res = live_by_sid[ce.sample_id]
            if c_res["iou"] is not None and l_res.iou is not None:
                max_iou_diff = max(max_iou_diff, abs(float(c_res["iou"]) - float(l_res.iou)))
            max_conf_diff = max(max_conf_diff, abs(float(c_res["confidence"]) - float(l_res.confidence)))
            if (
                c_res["is_valid_prediction"] != l_res.is_valid_prediction
                or c_res["is_confident"] != l_res.is_confident
                or c_res["needs_manual_review"] != l_res.needs_manual_review
                or c_res["det_is_clipped"] != l_res.det_is_clipped
            ):
                flag_mismatches += 1
        parity_checks[arm.arm_id] = {
            "max_iou_diff": float(max_iou_diff),
            "max_confidence_diff": float(max_conf_diff),
            "flag_mismatches": int(flag_mismatches),
            "parity_ok": bool(max_iou_diff <= 1e-9 and max_conf_diff <= 1e-9 and flag_mismatches == 0),
        }

    pipeline_reports: dict[str, dict[str, Any]] = {}
    pipeline_table: list[dict[str, Any]] = []
    for arm in exp_cfg.pipeline_arms:
        std_res = std_res_by_arm[arm.arm_id]
        clip_res = clip_res_by_arm[arm.arm_id]
        std_agg = aggregate_standard_metrics(std_res, iou_thresholds=exp_cfg.iou_thresholds, confidence_bins=exp_cfg.confidence_bins)
        clip_agg = aggregate_clipped_metrics(clip_res)
        cond_agg = aggregate_by_condition(std_res, clip_res, stratification_fields=exp_cfg.stratification_fields, iou_thresholds=exp_cfg.iou_thresholds, confidence_bins=exp_cfg.confidence_bins)
        all_s = std_res + clip_res
        tm_all = _aggregate_track_b_timings(all_s)
        std_agg["timings"] = _aggregate_track_b_timings(std_res)
        clip_agg["timings"] = _aggregate_track_b_timings(clip_res)

        pipeline_reports[arm.arm_id] = {
            "reproducibility": {
                "dataset_name": str(manifest.get("dataset_name", "")),
                "dataset_version": str(manifest.get("dataset_version", "")),
                "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
                "experiment_id": f"{exp_cfg.experiment_id}:{arm.arm_id}",
                "arm_definition": arm.to_dict(),
                "weights": arm_weights_by_id[arm.arm_id],
                "effective_pipeline_config_sha256": _canonical_sha256(arm_cfgs_by_id[arm.arm_id]),
                "image_count": {"total": len(ordered_records), "standard": len(std_res), "clipped": len(clip_res)},
                "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "runtime_environment": inspect_environment(),
                "metric_definitions": build_metric_definitions(),
                "manifest_verification": verification_result,
            },
            "standard_metrics": std_agg,
            "clipped_metrics": clip_agg,
            "condition_wise_metrics": cond_agg,
            "all_timings": tm_all,
            "samples": [s.to_dict() for s in sorted(all_s, key=lambda x: (x.sample_id, x.filename))],
        }
        ce = std_agg["corner_localization_errors"]
        acc = std_agg["accuracy_at_thresholds"]
        stages = tm_all["stages"]
        pipeline_table.append(
            {
                "arm_id": arm.arm_id,
                "frontend_id": arm.frontend_id,
                "weights_source": arm.weights_source,
                "evidence_role": arm.evidence_role,
                "label": arm.label,
                "standard_count": std_agg["total_samples"],
                "valid_detection_rate": std_agg["valid_detection_rate"],
                "fallback_rate": std_agg["fallback_rate"],
                "mean_iou": std_agg["iou"]["all_samples"]["mean"],
                "median_iou": std_agg["iou"]["all_samples"]["median"],
                "acc_at_0.75": acc.get("acc_at_0.75"),
                "acc_at_0.85": acc.get("acc_at_0.85"),
                "acc_at_0.90": acc.get("acc_at_0.90"),
                "mce_px_valid": ce["mce_px"]["mean"],
                "nmce_valid": ce["nmce"]["mean"],
                "clipped_manual_review_count": clip_agg["flagged_needs_manual_review_count"],
                "total_pipeline_mean_ms": stages["total_pipeline"]["mean_ms"],
                "scoring_mean_ms": stages["scoring"]["mean_ms"],
                "effective_config_sha256": pipeline_reports[arm.arm_id]["reproducibility"]["effective_pipeline_config_sha256"],
            }
        )
    pipeline_wall_s = time.perf_counter() - t_pipe0
    total_wall_s = time.perf_counter() - t_bench0

    # Strip sample lists out of primary CV JSON to keep exp6_summary.json clean and compact
    cv_primary_compact = {
        fid: {k: v for k, v in data.items() if k not in {"canonical_oof_samples", "outer_fold_rows"}}
        for fid, data in cv_primary.items()
    }

    summary: dict[str, Any] = {
        "reproducibility": {
            "experiment_id": exp_cfg.experiment_id,
            "objective": exp_cfg.objective,
            "dataset_name": str(manifest.get("dataset_name", "")),
            "dataset_version": str(manifest.get("dataset_version", "")),
            "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
            "exp6_config_sha256": _canonical_sha256(exp_cfg.to_dict()),
            "controlled_baseline_sha256": _canonical_sha256(base_cfg),
            "production_weights": dict(exp_cfg.production_weights),
            "production_thresholds": dict(exp_cfg.production_thresholds),
            "execution_budget_report": {
                "full_pipeline_executions_count": len(exp_cfg.pipeline_arms),
                "cached_weight_vectors_per_frontend": simplex_bundle["reduced_count"],
                "full_lattice_vectors": simplex_bundle["full_count"],
                "reduction_covering_radius_l2": simplex_bundle["covering_radius_l2"],
            },
            "wall_clock_timings_s": {
                "feature_caching_wall_s": float(cache_wall_s),
                "nested_cv_wall_s": float(cv_wall_s),
                "full_pipeline_verification_wall_s": float(pipeline_wall_s),
                "total_benchmark_wall_s": float(total_wall_s),
            },
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_environment": inspect_environment(),
            "metric_definitions": build_metric_definitions(),
            "manifest_verification": verification_result,
        },
        "simplex_reduction_audit": {
            "full_count": simplex_bundle["full_count"],
            "reduced_count": simplex_bundle["reduced_count"],
            "covering_radius_l2": simplex_bundle["covering_radius_l2"],
            "feature_coverage_audit": simplex_bundle["feature_coverage_audit"],
        },
        "oracle_summary": oracle_summary,
        "cross_validation_primary": cv_primary_compact,
        "cross_validation_dhash10_sensitivity": cv_dhash10_sensitivity,
        "cached_vs_live_parity": parity_checks,
        "pipeline_comparison_table": pipeline_table,
        "threshold_sensitivity_row_count": len(threshold_rows),
    }

    output_paths: dict[str, Any] = {}
    if save_outputs:
        eff_metrics_dir.mkdir(parents=True, exist_ok=True)
        arm_paths: dict[str, dict[str, str]] = {}
        for aid, rep in pipeline_reports.items():
            adir = eff_metrics_dir / aid
            adir.mkdir(parents=True, exist_ok=True)
            aj = adir / "arm_report.json"
            _atomic_write_text(aj, _json_dumps_strict(rep))
            s_rows = []
            for s in rep["samples"]:
                ce = s.get("corner_errors") or {}
                tm = s.get("timings_ms") or {}
                s_rows.append(
                    {
                        "sample_id": s["sample_id"],
                        "filename": s["filename"],
                        "is_clipped": s["is_clipped"],
                        "outcome": s["outcome"],
                        "iou": s["iou"],
                        "confidence": s["confidence"],
                        "mce_px": ce.get("mce_px"),
                        "nmce": ce.get("nmce"),
                        "scoring_ms": tm.get("scoring"),
                        "detection_ms": tm.get("detection"),
                        "total_pipeline_ms": tm.get("total_pipeline"),
                    }
                )
            ac = _write_csv(adir / "per_sample_metrics.csv", s_rows)
            arm_paths[aid] = {"report_json": aj.as_posix(), "samples_csv": ac}

        comp_csv = _write_csv(eff_metrics_dir / "exp6_comparison_table.csv", pipeline_table)
        folds_csv = _write_csv(eff_metrics_dir / "exp6_cv_fold_results.csv", cv_fold_rows)
        thresh_csv = _write_csv(eff_metrics_dir / "exp6_threshold_sensitivity.csv", threshold_rows)
        oracle_csv = _write_csv(eff_metrics_dir / "exp6_oracle_diagnostics.csv", oracle_rows)
        sum_json = eff_metrics_dir / "exp6_summary.json"
        _atomic_write_text(sum_json, _json_dumps_strict(summary))
        _render_exp6_plot(summary, eff_plot_path)

        # Render re-ranking visual comparisons where consensus weights shifted IoU > 0.01 vs prod weights
        changed: list[dict[str, Any]] = []
        for aid, base_aid in (
            ("pipe_exp3_otsu_k3_cv_consensus_w", "pipe_exp3_otsu_k3_prod_w"),
            ("pipe_pre_clahe_otsu_k3_cv_consensus_w", "pipe_pre_clahe_otsu_k3_prod_w"),
        ):
            if aid not in std_res_by_arm or base_aid not in std_res_by_arm:
                continue
            bmap = {s.sample_id: s for s in std_res_by_arm[base_aid]}
            for ts in std_res_by_arm[aid]:
                bs = bmap[ts.sample_id]
                if abs(float(ts.iou or 0.0) - float(bs.iou or 0.0)) > 0.01:
                    changed.append(
                        {
                            "arm_id": aid,
                            "sample_id": ts.sample_id,
                            "filename": ts.filename,
                            "gt_corners": gt_corners_by_sid[ts.sample_id],
                            "base_corners": winner_corners_by_arm[base_aid].get(ts.sample_id),
                            "tuned_corners": winner_corners_by_arm[aid].get(ts.sample_id),
                            "base_iou": float(bs.iou or 0.0),
                            "tuned_iou": float(ts.iou or 0.0),
                        }
                    )
        vis_paths = _save_reranking_visuals(
            changed_samples=changed,
            eff_photos_dir=eff_photos_dir,
            base_pipeline_cfg=base_cfg,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
            comparisons_dir=eff_comp_dir,
            max_visual_samples=max_visual_samples,
        )
        output_paths = {
            "summary_json": sum_json.as_posix(),
            "comparison_csv": comp_csv,
            "cv_fold_results_csv": folds_csv,
            "threshold_sensitivity_csv": thresh_csv,
            "oracle_diagnostics_csv": oracle_csv,
            "plot_path": eff_plot_path.as_posix(),
            "comparisons_dir": eff_comp_dir.as_posix(),
            "comparison_visuals": vis_paths,
            "per_arm": arm_paths,
        }
        print(f"[Exp6] Completed in {total_wall_s:.1f}s -> saved {sum_json.as_posix()}", flush=True)

    return {
        "summary": summary,
        "cv_primary": cv_primary,
        "pipeline_reports": pipeline_reports,
        "threshold_rows": threshold_rows,
        "oracle_rows": oracle_rows,
        "output_paths": output_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Exp6 Candidate Scoring Weight Tuning & Nested CV Runner.")
    parser.add_argument("--config", default=str(DEFAULT_EXP6_CONFIG_PATH), help="Path to Exp6 YAML config.")
    parser.add_argument("--no-loocv", action="store_true", help="Skip optional 56-fold LOOCV sensitivity.")
    parser.add_argument("--no-save", action="store_true", help="Run evaluation without writing result files.")
    args = parser.parse_args(argv)

    try:
        res = run_exp6_experiment(
            config_path=args.config,
            save_outputs=(not args.no_save),
            run_loocv=(False if args.no_loocv else None),
        )
    except (ConfigurationError, ScannerError, GeometryError) as exc:
        print(f"EXP6 FAILED: {exc}")
        return 1

    print("EXP6 COMPLETED:")
    for r in res["summary"]["pipeline_comparison_table"]:
        print(
            f"  {r['arm_id']:36s} role={r['evidence_role']:27s} "
            f"valid={r['valid_detection_rate']:.3f} mean_iou={r['mean_iou']:.4f} "
            f"acc85={r['acc_at_0.85']:.3f} ms={r['total_pipeline_mean_ms']:.2f}"
        )
    return 0


__all__ = [
    "APPROVED_PIPELINE_ARM_IDS",
    "CachedCandidate",
    "CachedImageEntry",
    "DEFAULT_EXP6_CONFIG_PATH",
    "Exp6Config",
    "Exp6FrontendConfig",
    "Exp6PipelineArmConfig",
    "build_cached_image_entry",
    "build_dhash_components",
    "build_stratified_group_folds",
    "compute_exact_mcnemar",
    "compute_paired_bootstrap_ci",
    "compute_wilcoxon_signed_rank",
    "generate_bounded_simplex_lattice",
    "load_exp6_config",
    "main",
    "precompute_weight_grid_matrices",
    "reduce_simplex_farthest_first",
    "run_decoupled_threshold_sensitivity",
    "run_exp6_experiment",
    "run_nested_cv_for_frontend",
    "run_single_pipeline_arm_image",
    "score_cached_entry",
    "select_optimal_weight_index",
]


if __name__ == "__main__":
    raise SystemExit(main())
