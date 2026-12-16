"""Phase 11 — Exp1 Edge Detection Ablation Runner & Experiment-Local Adapter.

Compares classical Canny (fixed, adaptive median, adaptive Otsu; single vs.
five-channel fusion), Sobel gradient binarization (Otsu, 90th-percentile non-zero),
and binary Canny+Sobel OR edge extraction across the frozen dataset while keeping
all completed ``src/`` pipeline modules and ``config.yaml`` unmodified.
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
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

from experiments.freeze_personal_dataset import FreezeConfig, verify_personal_manifest  # noqa: E402
from src.detection.corners import map_working_corners_to_full_res  # noqa: E402
from src.detection.geometry import validate_binary_edge_map  # noqa: E402
from src.detection.scoring import detect_document as run_document_detection  # noqa: E402
from src.edge_detection.canny import CannyResult, detect_canny_edges  # noqa: E402
from src.edge_detection.sobel import SobelResult, detect_sobel_edges  # noqa: E402
from src.morphology.operations import bridge_edge_gaps  # noqa: E402
from src.preprocessing.loader import load_image  # noqa: E402
from src.preprocessing.transform import preprocess_frame  # noqa: E402
from src.scanner.evaluator import (  # noqa: E402
    DEFAULT_CONFIDENCE_BINS,
    DEFAULT_IOU_THRESHOLDS,
    DEFAULT_STRATIFICATION_FIELDS,
    SampleEvaluationResult,
    aggregate_by_condition,
    aggregate_clipped_metrics,
    aggregate_standard_metrics,
    build_metric_definitions,
    evaluate_detection_sample,
)
from src.utils.config import get_config_value, load_config, validate_config  # noqa: E402
from src.utils.environment import inspect_environment  # noqa: E402
from src.utils.exceptions import (  # noqa: E402
    ConfigurationError,
    GeometryError,
    InvalidImageError,
    ScannerError,
)
from src.utils.paths import get_project_root  # noqa: E402
from src.utils.types import DetectionResult, ImageMetadata, PipelineArtifacts, PreprocessedFrame  # noqa: E402


DEFAULT_EXP1_CONFIG_PATH = _PROJECT_ROOT / "experiments" / "configs" / "exp1_edge_detection.yaml"

VALID_EXTRACTOR_TYPES: frozenset[str] = frozenset(
    {"canny", "sobel_otsu", "sobel_percentile", "canny_or_sobel"}
)
APPROVED_ARM_IDS: tuple[str, ...] = (
    "canny_fixed_single",
    "canny_adaptive_median_single",
    "canny_adaptive_otsu_single",
    "canny_multi_adaptive_median",
    "canny_multi_adaptive_otsu",
    "sobel_binary_otsu",
    "sobel_binary_percentile",
    "canny_or_sobel",
)

EXP1_STAGE_TIMING_KEYS: tuple[str, ...] = (
    "image_loading",
    "preprocessing",
    "canny",
    "sobel",
    "sobel_binarization",
    "or_combine",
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


@dataclass(frozen=True, slots=True)
class Exp1ArmConfig:
    """Validated specification for a single Exp1 edge-extractor arm."""

    arm_id: str
    label: str
    extractor_type: str
    is_baseline: bool = False
    canny: dict[str, Any] = field(default_factory=dict)
    sobel: dict[str, Any] = field(default_factory=dict)
    sobel_normalize: bool = True
    percentile: float = 90.0
    nonzero_only: bool = True
    combine_operator: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "label": self.label,
            "extractor_type": self.extractor_type,
            "is_baseline": self.is_baseline,
            "canny": copy.deepcopy(self.canny),
            "sobel": copy.deepcopy(self.sobel),
            "sobel_normalize": self.sobel_normalize,
            "percentile": self.percentile,
            "nonzero_only": self.nonzero_only,
            "combine_operator": self.combine_operator,
        }


@dataclass(frozen=True, slots=True)
class Exp1Config:
    """Validated Exp1 experiment configuration loaded from YAML."""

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
    baseline_arm_id: str
    arms: tuple[Exp1ArmConfig, ...]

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
            "baseline_arm_id": self.baseline_arm_id,
            "arms": [a.to_dict() for a in self.arms],
        }


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _resolve_path(path_or_str: Path | str) -> Path:
    p = Path(path_or_str)
    return p if p.is_absolute() else (get_project_root() / p)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _validate_arm_spec(raw_arm: Any, *, base_pipeline_cfg: dict[str, Any]) -> Exp1ArmConfig:
    if not isinstance(raw_arm, Mapping):
        raise ConfigurationError("Each Exp1 arm configuration must be a mapping.")

    arm_id = str(raw_arm.get("arm_id", "")).strip()
    label = str(raw_arm.get("label", arm_id)).strip()
    ext_type = str(raw_arm.get("extractor_type", "")).strip()
    if not arm_id:
        raise ConfigurationError("Exp1 arm missing non-empty 'arm_id'.")
    if ext_type not in VALID_EXTRACTOR_TYPES:
        raise ConfigurationError(
            f"Exp1 arm {arm_id!r} invalid extractor_type={ext_type!r}; "
            f"expected one of {sorted(VALID_EXTRACTOR_TYPES)}."
        )

    is_baseline = bool(raw_arm.get("is_baseline", False))
    if not isinstance(raw_arm.get("is_baseline", False), bool):
        raise ConfigurationError(f"Exp1 arm {arm_id!r} 'is_baseline' must be a boolean.")

    canny_raw = copy.deepcopy(dict(raw_arm.get("canny", {}) or {}))
    sobel_raw = copy.deepcopy(dict(raw_arm.get("sobel", {}) or {}))
    bin_raw = dict(raw_arm.get("binarization", {}) or {})

    if ext_type in {"canny", "canny_or_sobel"}:
        if "multi_channel_fusion" not in canny_raw or not isinstance(canny_raw["multi_channel_fusion"], bool):
            raise ConfigurationError(
                f"Exp1 arm {arm_id!r} must explicitly specify boolean canny.multi_channel_fusion."
            )
        test_cfg = copy.deepcopy(base_pipeline_cfg)
        test_cfg["edge_detection"]["canny"].update(canny_raw)
        validate_config(test_cfg)

    sobel_normalize = True
    if ext_type in {"sobel_otsu", "sobel_percentile", "canny_or_sobel"}:
        if "normalize" in sobel_raw:
            if not isinstance(sobel_raw["normalize"], bool):
                raise ConfigurationError(f"Exp1 arm {arm_id!r} sobel.normalize must be a boolean.")
            sobel_normalize = bool(sobel_raw.pop("normalize"))
        test_cfg = copy.deepcopy(base_pipeline_cfg)
        test_cfg["edge_detection"]["sobel"].update(sobel_raw)
        validate_config(test_cfg)

    percentile = 90.0
    nonzero_only = True
    if ext_type == "sobel_percentile":
        raw_p = bin_raw.get("percentile", 90.0)
        if not _is_real(raw_p) or not (0.0 < float(raw_p) < 100.0):
            raise ConfigurationError(
                f"Exp1 arm {arm_id!r} percentile must satisfy 0 < p < 100, got {raw_p!r}."
            )
        percentile = float(raw_p)
        nonzero_only = bool(bin_raw.get("nonzero_only", True))
        if not isinstance(bin_raw.get("nonzero_only", True), bool):
            raise ConfigurationError(f"Exp1 arm {arm_id!r} nonzero_only must be boolean.")

    combine_op = raw_arm.get("combine_operator")
    if ext_type == "canny_or_sobel":
        if combine_op != "bitwise_or":
            raise ConfigurationError(
                f"Exp1 arm {arm_id!r} requires combine_operator='bitwise_or', got {combine_op!r}."
            )

    return Exp1ArmConfig(
        arm_id=arm_id,
        label=label,
        extractor_type=ext_type,
        is_baseline=is_baseline,
        canny=canny_raw,
        sobel=sobel_raw,
        sobel_normalize=sobel_normalize,
        percentile=percentile,
        nonzero_only=nonzero_only,
        combine_operator=str(combine_op) if combine_op is not None else None,
    )


def load_exp1_config(config_path: Path | str = DEFAULT_EXP1_CONFIG_PATH) -> Exp1Config:
    """Load and validate the Exp1 edge-detection experiment configuration."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigurationError(f"Exp1 config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in Exp1 config {path}: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"Exp1 config {path} must define a YAML mapping.")

    ds = raw.get("dataset", {})
    out = raw.get("output", {})
    ev = raw.get("evaluator", {})
    if not isinstance(ds, Mapping) or not isinstance(out, Mapping) or not isinstance(ev, Mapping):
        raise ConfigurationError("Exp1 config 'dataset', 'output', and 'evaluator' must be mappings.")

    coord_mode = str(ds.get("coordinate_mode", "origin"))
    if coord_mode not in {"origin", "pixel_center"}:
        raise ConfigurationError(f"Invalid coordinate_mode={coord_mode!r}.")

    max_mb = ds.get("max_upload_size_mb", 100.0)
    if not _is_real(max_mb) or float(max_mb) <= 0.0:
        raise ConfigurationError(f"max_upload_size_mb must be > 0, got {max_mb!r}.")

    bounds_tol = ds.get("bounds_tolerance_px", 1.0)
    if not _is_real(bounds_tol) or float(bounds_tol) < 0.0:
        raise ConfigurationError(f"bounds_tolerance_px must be >= 0, got {bounds_tol!r}.")

    thresholds = ev.get("iou_thresholds", list(DEFAULT_IOU_THRESHOLDS))
    bins = ev.get("confidence_bins", list(DEFAULT_CONFIDENCE_BINS))
    strat_fields = ev.get("stratification_fields", list(DEFAULT_STRATIFICATION_FIELDS))
    if not isinstance(thresholds, Sequence) or isinstance(thresholds, (str, bytes)) or not thresholds:
        raise ConfigurationError("evaluator.iou_thresholds must be a non-empty list.")
    if not isinstance(bins, Sequence) or isinstance(bins, (str, bytes)) or len(bins) < 2:
        raise ConfigurationError("evaluator.confidence_bins must contain >= 2 edges.")

    raw_arms = raw.get("arms", [])
    if not isinstance(raw_arms, Sequence) or isinstance(raw_arms, (str, bytes)) or not raw_arms:
        raise ConfigurationError("Exp1 config 'arms' must be a non-empty list.")

    base_pipeline_cfg = load_config(validate=True)
    parsed_arms: list[Exp1ArmConfig] = []
    seen_ids: set[str] = set()
    for entry in raw_arms:
        arm = _validate_arm_spec(entry, base_pipeline_cfg=base_pipeline_cfg)
        if arm.arm_id in seen_ids:
            raise ConfigurationError(f"Duplicate arm_id in Exp1 config: {arm.arm_id!r}.")
        seen_ids.add(arm.arm_id)
        parsed_arms.append(arm)

    baseline_id = str(raw.get("baseline_arm_id", "canny_multi_adaptive_median")).strip()
    if baseline_id not in seen_ids:
        raise ConfigurationError(f"baseline_arm_id={baseline_id!r} not present in configured arms.")

    return Exp1Config(
        experiment_id=str(raw.get("experiment_id", "exp1_edge_detection")),
        objective=str(raw.get("objective", "")).strip(),
        independent_variable=str(raw.get("independent_variable", "edge_detector_arm")).strip(),
        controlled_variables=tuple(str(v) for v in raw.get("controlled_variables", [])),
        manifest_path=str(ds.get("manifest_path", "results/metrics/personal_dataset_manifest.json")),
        verify_manifest=bool(ds.get("verify_manifest", True)),
        expected_dataset_version=str(ds.get("expected_dataset_version", "1.0.0")),
        max_upload_size_mb=float(max_mb),
        coordinate_mode=coord_mode,
        bounds_tolerance_px=float(bounds_tol),
        metrics_dir=str(out.get("metrics_dir", "results/metrics/exp1")),
        plot_path=str(out.get("plot_path", "results/plots/exp1_edge_comparison.png")),
        comparisons_dir=str(out.get("comparisons_dir", "results/comparisons/exp1_edge_maps")),
        iou_thresholds=tuple(float(t) for t in thresholds),
        confidence_bins=tuple(float(b) for b in bins),
        stratification_fields=tuple(str(f) for f in strat_fields),
        baseline_arm_id=baseline_id,
        arms=tuple(parsed_arms),
    )


def _validate_2d_uint8(arr: Any, *, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise InvalidImageError(f"Expected numpy.ndarray for {name}, got {type(arr).__name__}.")
    if arr.size == 0 or arr.ndim != 2 or arr.dtype != np.uint8:
        raise InvalidImageError(
            f"{name} must be a non-empty 2D uint8 array, got shape={getattr(arr, 'shape', None)}, dtype={getattr(arr, 'dtype', None)}."
        )
    return np.ascontiguousarray(arr, dtype=np.uint8)


def binarize_sobel_otsu(magnitude: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Binarize a 2D uint8 Sobel magnitude map via Otsu thresholding."""
    mag = _validate_2d_uint8(magnitude, name="sobel_magnitude")
    min_v = int(mag.min())
    max_v = int(mag.max())
    if min_v == max_v:
        return np.zeros(mag.shape, dtype=np.uint8), {
            "method": "otsu",
            "threshold": None,
            "constant_or_empty": True,
            "foreground_pixels": 0,
        }

    thresh, binary = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = np.ascontiguousarray(binary, dtype=np.uint8)
    return out, {
        "method": "otsu",
        "threshold": float(thresh),
        "constant_or_empty": False,
        "foreground_pixels": int(np.count_nonzero(out)),
    }


def binarize_sobel_percentile(
    magnitude: np.ndarray,
    *,
    percentile: float = 90.0,
    nonzero_only: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Binarize a 2D uint8 Sobel magnitude map using a percentile threshold."""
    if not _is_real(percentile) or not (0.0 < float(percentile) < 100.0):
        raise ConfigurationError(f"percentile must satisfy 0 < p < 100, got {percentile!r}.")
    if not isinstance(nonzero_only, bool):
        raise ConfigurationError(f"nonzero_only must be a boolean, got {nonzero_only!r}.")

    mag = _validate_2d_uint8(magnitude, name="sobel_magnitude")
    min_v = int(mag.min())
    max_v = int(mag.max())
    sample_vals = mag[mag > 0] if nonzero_only else mag.ravel()

    # Deterministic empty output on flat/all-zero magnitude maps (never fabricate edges)
    if sample_vals.size == 0 or min_v == max_v:
        return np.zeros(mag.shape, dtype=np.uint8), {
            "method": "percentile",
            "percentile": float(percentile),
            "nonzero_only": nonzero_only,
            "threshold": None,
            "nonzero_pixels": int(np.count_nonzero(mag)),
            "constant_or_empty": True,
            "foreground_pixels": 0,
        }

    thresh = float(np.percentile(sample_vals, float(percentile)))
    out = np.where((mag > 0) & (mag >= thresh), np.uint8(255), np.uint8(0))
    out_u8 = np.ascontiguousarray(out, dtype=np.uint8)
    return out_u8, {
        "method": "percentile",
        "percentile": float(percentile),
        "nonzero_only": nonzero_only,
        "threshold": thresh,
        "nonzero_pixels": int(sample_vals.size),
        "constant_or_empty": False,
        "foreground_pixels": int(np.count_nonzero(out_u8)),
    }


def combine_canny_and_sobel_or(canny_edges: np.ndarray, sobel_edges: np.ndarray) -> np.ndarray:
    """Combine binary Canny and binary Sobel edge maps via pixelwise bitwise OR."""
    c_u8, _, _ = validate_binary_edge_map(canny_edges)
    s_u8, _, _ = validate_binary_edge_map(sobel_edges)
    if c_u8.shape != s_u8.shape:
        raise InvalidImageError(
            f"Edge map dimensions differ for bitwise OR: canny={c_u8.shape}, sobel={s_u8.shape}."
        )
    return np.ascontiguousarray(cv2.bitwise_or(c_u8, s_u8), dtype=np.uint8)


def _build_arm_pipeline_config(
    base_cfg: dict[str, Any],
    arm: Exp1ArmConfig,
) -> dict[str, Any]:
    """Return isolated pipeline config preserving all controlled settings for ``arm``."""
    cfg = copy.deepcopy(base_cfg)
    if arm.canny:
        cfg["edge_detection"]["canny"].update(copy.deepcopy(arm.canny))
    if arm.sobel:
        cfg["edge_detection"]["sobel"].update(copy.deepcopy(arm.sobel))
    validate_config(cfg)
    return cfg


def extract_exp1_edge_map(
    frame: PreprocessedFrame,
    *,
    arm: Exp1ArmConfig,
    arm_pipeline_cfg: dict[str, Any],
    artifacts: PipelineArtifacts,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the arm-specific edge extractor and populate stage artifacts & timings."""
    diag: dict[str, Any] = {"extractor_type": arm.extractor_type}
    canny_res: CannyResult | None = None
    sobel_res: SobelResult | None = None
    sobel_bin_ms: float | None = None
    or_combine_ms: float | None = None

    if arm.extractor_type == "canny":
        canny_res = detect_canny_edges(frame, config=arm_pipeline_cfg, artifacts=artifacts)
        edge_map = canny_res.edges
        diag["canny"] = {
            "mode": canny_res.mode,
            "base_mode": canny_res.base_mode,
            "fusion_enabled": canny_res.fusion_enabled,
            "channels_used": list(canny_res.channels_used),
            "low_threshold": canny_res.low_threshold,
            "high_threshold": canny_res.high_threshold,
        }
    elif arm.extractor_type == "sobel_otsu":
        sobel_res = detect_sobel_edges(
            frame,
            config=arm_pipeline_cfg,
            normalize=arm.sobel_normalize,
            artifacts=artifacts,
        )
        t_bin0 = time.perf_counter()
        edge_map, bin_meta = binarize_sobel_otsu(sobel_res.magnitude)
        sobel_bin_ms = (time.perf_counter() - t_bin0) * 1000.0
        artifacts.stage_timings_ms["sobel_binarization"] = sobel_bin_ms
        diag["sobel_binarization"] = bin_meta
    elif arm.extractor_type == "sobel_percentile":
        sobel_res = detect_sobel_edges(
            frame,
            config=arm_pipeline_cfg,
            normalize=arm.sobel_normalize,
            artifacts=artifacts,
        )
        t_bin0 = time.perf_counter()
        edge_map, bin_meta = binarize_sobel_percentile(
            sobel_res.magnitude,
            percentile=arm.percentile,
            nonzero_only=arm.nonzero_only,
        )
        sobel_bin_ms = (time.perf_counter() - t_bin0) * 1000.0
        artifacts.stage_timings_ms["sobel_binarization"] = sobel_bin_ms
        diag["sobel_binarization"] = bin_meta
    elif arm.extractor_type == "canny_or_sobel":
        canny_res = detect_canny_edges(frame, config=arm_pipeline_cfg, artifacts=artifacts)
        sobel_res = detect_sobel_edges(
            frame,
            config=arm_pipeline_cfg,
            normalize=arm.sobel_normalize,
            artifacts=artifacts,
        )
        t_bin0 = time.perf_counter()
        sobel_bin, bin_meta = binarize_sobel_otsu(sobel_res.magnitude)
        sobel_bin_ms = (time.perf_counter() - t_bin0) * 1000.0
        artifacts.stage_timings_ms["sobel_binarization"] = sobel_bin_ms

        t_or0 = time.perf_counter()
        edge_map = combine_canny_and_sobel_or(canny_res.edges, sobel_bin)
        or_combine_ms = (time.perf_counter() - t_or0) * 1000.0
        artifacts.stage_timings_ms["or_combine"] = or_combine_ms
        diag["canny"] = {
            "mode": canny_res.mode,
            "base_mode": canny_res.base_mode,
            "fusion_enabled": canny_res.fusion_enabled,
            "channels_used": list(canny_res.channels_used),
        }
        diag["sobel_binarization"] = bin_meta
    else:  # pragma: no cover - guarded by load_exp1_config
        raise ConfigurationError(f"Unsupported extractor_type={arm.extractor_type!r}")

    validated_edge_map, _, _ = validate_binary_edge_map(edge_map, frame=frame)
    if validated_edge_map.shape != frame.padded_shape:
        raise InvalidImageError(
            f"Edge map shape {validated_edge_map.shape} != padded_shape {frame.padded_shape}."
        )

    edge_total_ms = 0.0
    if artifacts.stage_timings_ms.get("canny") is not None:
        edge_total_ms += float(artifacts.stage_timings_ms["canny"])
    if artifacts.stage_timings_ms.get("sobel") is not None:
        edge_total_ms += float(artifacts.stage_timings_ms["sobel"])
    if sobel_bin_ms is not None:
        edge_total_ms += sobel_bin_ms
    if or_combine_ms is not None:
        edge_total_ms += or_combine_ms
    artifacts.stage_timings_ms["edge_detection"] = edge_total_ms

    return validated_edge_map, diag


def run_single_image_with_adapter(
    full_bgr: np.ndarray,
    metadata: ImageMetadata,
    *,
    arm: Exp1ArmConfig,
    arm_pipeline_cfg: dict[str, Any],
    coordinate_mode: str = "origin",
) -> tuple[DetectionResult, PipelineArtifacts, np.ndarray, float, dict[str, Any]]:
    """Execute Phases 2-5 on one preloaded image via the experiment-local adapter."""
    if coordinate_mode not in {"origin", "pixel_center"}:
        raise ConfigurationError(f"Invalid coordinate_mode={coordinate_mode!r}.")

    artifacts = PipelineArtifacts()
    t_pipe0 = time.perf_counter()

    t_prep0 = time.perf_counter()
    frame = preprocess_frame(full_bgr, metadata, config=arm_pipeline_cfg)
    prep_ms = (time.perf_counter() - t_prep0) * 1000.0
    artifacts.preprocessed = frame
    artifacts.stage_timings_ms["preprocessing"] = prep_ms

    edge_map, edge_diag = extract_exp1_edge_map(
        frame,
        arm=arm,
        arm_pipeline_cfg=arm_pipeline_cfg,
        artifacts=artifacts,
    )
    morph_res = bridge_edge_gaps(edge_map, config=arm_pipeline_cfg, artifacts=artifacts)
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
            det_res.corners_working,
            frame,
            coordinate_mode=coordinate_mode,
            clip=True,
        )

    total_pipeline_ms = (time.perf_counter() - t_pipe0) * 1000.0
    return det_res, artifacts, edge_map, total_pipeline_ms, edge_diag


def _enrich_exp1_timings(
    sample_eval: SampleEvaluationResult,
    artifacts: PipelineArtifacts,
) -> SampleEvaluationResult:
    """Attach Exp1-specific timing fields while keeping unexecuted stages ``None``."""
    stage_map = artifacts.stage_timings_ms
    enriched = dict(sample_eval.timings_ms)
    for k in ("sobel_binarization", "or_combine", "edge_detection"):
        val = stage_map.get(k)
        enriched[k] = float(val) if _is_real(val) and float(val) >= 0.0 else None
    return SampleEvaluationResult(
        sample_id=sample_eval.sample_id,
        filename=sample_eval.filename,
        image_width=sample_eval.image_width,
        image_height=sample_eval.image_height,
        is_clipped=sample_eval.is_clipped,
        gt_vertex_count=sample_eval.gt_vertex_count,
        outcome=sample_eval.outcome,
        is_valid_prediction=sample_eval.is_valid_prediction,
        pipeline_success=sample_eval.pipeline_success,
        fallback_used=sample_eval.fallback_used,
        selected_source=sample_eval.selected_source,
        confidence=sample_eval.confidence,
        is_confident=sample_eval.is_confident,
        needs_manual_review=sample_eval.needs_manual_review,
        det_touches_boundary=sample_eval.det_touches_boundary,
        det_is_clipped=sample_eval.det_is_clipped,
        iou=sample_eval.iou,
        acc_at_thresholds=sample_eval.acc_at_thresholds,
        corner_errors=sample_eval.corner_errors,
        invalid_reason=sample_eval.invalid_reason,
        timings_ms=enriched,
        attributes=sample_eval.attributes,
        gt_clipped_edges=sample_eval.gt_clipped_edges,
    )


def _aggregate_exp1_timings(samples: Sequence[SampleEvaluationResult]) -> dict[str, Any]:
    total_n = len(samples)
    stages: dict[str, Any] = {}
    for key in EXP1_STAGE_TIMING_KEYS:
        vals = [float(s.timings_ms[key]) for s in samples if s.timings_ms.get(key) is not None]
        if not vals:
            stages[key] = {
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
            arr = np.asarray(vals, dtype=np.float64)
            stages[key] = {
                "status": "available" if len(vals) == total_n else "partial",
                "available_count": len(vals),
                "unavailable_count": total_n - len(vals),
                "mean_ms": float(np.mean(arr)),
                "median_ms": float(np.median(arr)),
                "std_ms": float(np.std(arr)),
                "min_ms": float(np.min(arr)),
                "max_ms": float(np.max(arr)),
                "p95_ms": float(np.percentile(arr, 95)),
            }
    return {"sample_count": total_n, "stages": stages}


def _evaluate_arm(
    *,
    arm: Exp1ArmConfig,
    exp_cfg: Exp1Config,
    base_pipeline_cfg: dict[str, Any],
    manifest: dict[str, Any],
    ordered_records: list[dict[str, Any]],
    photos_dir: Path,
    verification_result: dict[str, Any],
    capture_edge_samples: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run one Exp1 edge-extractor arm across the verified dataset manifest."""
    arm_pipeline_cfg = _build_arm_pipeline_config(base_pipeline_cfg, arm)
    standard_results: list[SampleEvaluationResult] = []
    clipped_results: list[SampleEvaluationResult] = []
    captured_edges: dict[str, np.ndarray] = {}

    for rec in ordered_records:
        sample_id = str(rec["sample_id"])
        filename = str(rec["filename"])
        img_path = photos_dir / filename

        t_load0 = time.perf_counter()
        full_bgr, meta = load_image(
            img_path,
            config=arm_pipeline_cfg,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
            exif_auto_orient=True,
        )
        image_loading_ms = (time.perf_counter() - t_load0) * 1000.0

        actual_h, actual_w = int(full_bgr.shape[0]), int(full_bgr.shape[1])
        expected_w = int(rec.get("corrected_width", actual_w))
        expected_h = int(rec.get("corrected_height", actual_h))
        if (actual_w, actual_h) != (expected_w, expected_h):
            raise GeometryError(
                f"{sample_id} ({filename}): loaded shape {(actual_w, actual_h)} != manifest {(expected_w, expected_h)}."
            )

        det_res, artifacts, edge_map, total_pipeline_ms, _ = run_single_image_with_adapter(
            full_bgr,
            meta,
            arm=arm,
            arm_pipeline_cfg=arm_pipeline_cfg,
            coordinate_mode=exp_cfg.coordinate_mode,
        )

        if capture_edge_samples and sample_id in capture_edge_samples:
            pad_px = artifacts.preprocessed.padding_px if artifacts.preprocessed is not None else 0
            if pad_px > 0:
                captured_edges[sample_id] = edge_map[pad_px:-pad_px, pad_px:-pad_px].copy()
            else:
                captured_edges[sample_id] = edge_map.copy()

        attrs = {f: rec.get(f) for f in exp_cfg.stratification_fields}
        attrs["is_clipped"] = bool(rec.get("is_clipped", False))

        base_eval = evaluate_detection_sample(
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
            iou_thresholds=exp_cfg.iou_thresholds,
            bounds_tolerance_px=exp_cfg.bounds_tolerance_px,
        )
        enriched = _enrich_exp1_timings(base_eval, artifacts)
        if enriched.is_clipped:
            clipped_results.append(enriched)
        else:
            standard_results.append(enriched)

    standard_agg = aggregate_standard_metrics(
        standard_results,
        iou_thresholds=exp_cfg.iou_thresholds,
        confidence_bins=exp_cfg.confidence_bins,
    )
    all_samples = standard_results + clipped_results
    exp1_timings = _aggregate_exp1_timings(all_samples)
    standard_agg["timings"] = _aggregate_exp1_timings(standard_results)
    clipped_agg = aggregate_clipped_metrics(clipped_results)
    clipped_agg["timings"] = _aggregate_exp1_timings(clipped_results)
    condition_agg = aggregate_by_condition(
        standard_results,
        clipped_results,
        stratification_fields=exp_cfg.stratification_fields,
        iou_thresholds=exp_cfg.iou_thresholds,
        confidence_bins=exp_cfg.confidence_bins,
    )

    arm_report = {
        "reproducibility": {
            "dataset_name": str(manifest.get("dataset_name", "")),
            "dataset_version": str(manifest.get("dataset_version", "")),
            "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
            "schema_version": str(manifest.get("schema_version", "")),
            "coordinate_space": str(manifest.get("coordinate_space", "")),
            "experiment_id": exp_cfg.experiment_id,
            "configuration_id": arm.arm_id,
            "arm_definition": arm.to_dict(),
            "effective_pipeline_config": arm_pipeline_cfg,
            "effective_pipeline_config_sha256": _canonical_sha256(arm_pipeline_cfg),
            "image_count": {
                "total": len(ordered_records),
                "standard": len(standard_results),
                "clipped": len(clipped_results),
            },
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_environment": inspect_environment(),
            "metric_definitions": build_metric_definitions(),
            "manifest_verification": verification_result,
            "evaluation_status": "completed",
        },
        "standard_metrics": standard_agg,
        "clipped_metrics": clipped_agg,
        "condition_wise_metrics": condition_agg,
        "all_timings": exp1_timings,
        "samples": [s.to_dict() for s in sorted(all_samples, key=lambda x: (x.sample_id, x.filename))],
    }
    return arm_report, captured_edges


def _build_comparison_row(arm: Exp1ArmConfig, arm_report: dict[str, Any]) -> dict[str, Any]:
    std = arm_report["standard_metrics"]
    clip = arm_report["clipped_metrics"]
    tm = arm_report["all_timings"]["stages"]
    ce = std["corner_localization_errors"]
    acc = std["accuracy_at_thresholds"]
    return {
        "arm_id": arm.arm_id,
        "label": arm.label,
        "extractor_type": arm.extractor_type,
        "is_baseline": arm.is_baseline,
        "standard_count": std["total_samples"],
        "valid_detection_rate": std["valid_detection_rate"],
        "fallback_rate": std["fallback_rate"],
        "mean_iou": std["iou"]["all_samples"]["mean"],
        "median_iou": std["iou"]["all_samples"]["median"],
        "acc_at_0.75": acc.get("acc_at_0.75"),
        "acc_at_0.85": acc.get("acc_at_0.85"),
        "acc_at_0.90": acc.get("acc_at_0.90"),
        "mce_px_valid": ce["mce_px"]["mean"],
        "nmce_valid": ce["nmce"]["mean"],
        "clipped_count": clip["total_clipped"],
        "clipped_manual_review_count": clip["flagged_needs_manual_review_count"],
        "edge_detection_mean_ms": tm["edge_detection"]["mean_ms"],
        "sobel_binarization_mean_ms": tm["sobel_binarization"]["mean_ms"],
        "total_pipeline_mean_ms": tm["total_pipeline"]["mean_ms"],
        "image_loading_mean_ms": tm["image_loading"]["mean_ms"],
        "effective_config_sha256": arm_report["reproducibility"]["effective_pipeline_config_sha256"],
    }


def _render_exp1_plot(comparison_rows: list[dict[str, Any]], plot_path: Path) -> None:
    """Save clean comparison bar charts for Exp1 accuracy and CPU runtime."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    arms = [r["arm_id"] for r in comparison_rows]
    mean_ious = [float(r["mean_iou"] or 0.0) for r in comparison_rows]
    acc85 = [float(r["acc_at_0.85"] or 0.0) for r in comparison_rows]
    pipe_ms = [float(r["total_pipeline_mean_ms"] or 0.0) for r in comparison_rows]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(arms))
    width = 0.36

    axes[0].bar(x - width / 2, mean_ious, width, label="Mean IoU")
    axes[0].bar(x + width / 2, acc85, width, label="Acc@0.85")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(arms, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Exp1: Edge Extractor Localization Accuracy")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, pipe_ms, color="#4C78A8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arms, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylabel("Mean Pipeline Time (ms)")
    axes[1].set_title("Exp1: Mean Scanner Processing Time (Excl. Load)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    tmp_path = plot_path.with_suffix(".tmp.png")
    fig.savefig(tmp_path, dpi=150)
    plt.close(fig)
    os.replace(tmp_path, plot_path)


def _save_visual_comparisons(
    *,
    sample_edges: dict[str, dict[str, np.ndarray]],
    comparisons_dir: Path,
) -> list[str]:
    """Write deterministic tiled binary edge-map contact strips per representative sample."""
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    # sample_edges maps sample_id -> {arm_id: binary_edge_2d}
    for sample_id in sorted(sample_edges.keys()):
        arm_maps = sample_edges[sample_id]
        if not arm_maps:
            continue
        tiles: list[np.ndarray] = []
        target_w, target_h = 280, 210
        for arm_id, edge_2d in arm_maps.items():
            bgr_tile = cv2.cvtColor(edge_2d, cv2.COLOR_GRAY2BGR)
            resized = cv2.resize(bgr_tile, (target_w, target_h), interpolation=cv2.INTER_AREA)
            cv2.putText(
                resized,
                arm_id[:26],
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(resized)
        # Pad into a 2x4 grid if <= 8 tiles
        cols = min(4, len(tiles))
        rows = math.ceil(len(tiles) / cols)
        blank = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        grid_rows: list[np.ndarray] = []
        for r in range(rows):
            row_tiles = tiles[r * cols : (r + 1) * cols]
            while len(row_tiles) < cols:
                row_tiles.append(blank)
            grid_rows.append(np.hstack(row_tiles))
        strip = np.vstack(grid_rows)
        out_path = comparisons_dir / f"{sample_id}_edge_maps.png"
        ok, buf = cv2.imencode(".png", strip)
        if ok:
            tmp = out_path.with_suffix(".tmp.png")
            tmp.write_bytes(buf.tobytes())
            os.replace(tmp, out_path)
            saved_paths.append(out_path.as_posix())
    return saved_paths


def save_exp1_outputs(
    summary: dict[str, Any],
    arm_reports: dict[str, dict[str, Any]],
    *,
    sample_edges: dict[str, dict[str, np.ndarray]],
    metrics_dir: Path,
    plot_path: Path,
    comparisons_dir: Path,
) -> dict[str, Any]:
    """Persist Exp1 summary JSON, CSV table, per-arm reports, plot, and visual strips."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = metrics_dir / "exp1_summary.json"
    table_csv_path = metrics_dir / "exp1_comparison_table.csv"

    _atomic_write_text(summary_json_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")

    rows = summary["comparison_table"]
    if rows:
        fieldnames = list(rows[0].keys())
        tmp_csv = table_csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_csv, table_csv_path)

    per_arm_paths: dict[str, dict[str, str]] = {}
    for arm_id, arm_rep in arm_reports.items():
        arm_dir = metrics_dir / arm_id
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_json = arm_dir / "arm_report.json"
        arm_csv = arm_dir / "per_sample_metrics.csv"
        _atomic_write_text(arm_json, json.dumps(arm_rep, indent=2, sort_keys=True) + "\n")

        s_rows: list[dict[str, Any]] = []
        for s in arm_rep["samples"]:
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
                    "image_loading_ms": tm.get("image_loading"),
                    "preprocessing_ms": tm.get("preprocessing"),
                    "canny_ms": tm.get("canny"),
                    "sobel_ms": tm.get("sobel"),
                    "sobel_binarization_ms": tm.get("sobel_binarization"),
                    "edge_detection_ms": tm.get("edge_detection"),
                    "morphology_ms": tm.get("morphology"),
                    "detection_ms": tm.get("detection"),
                    "total_pipeline_ms": tm.get("total_pipeline"),
                }
            )
        if s_rows:
            tmp_s = arm_csv.with_suffix(".csv.tmp")
            with tmp_s.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(s_rows[0].keys()))
                writer.writeheader()
                writer.writerows(s_rows)
            os.replace(tmp_s, arm_csv)
        per_arm_paths[arm_id] = {"report_json": arm_json.as_posix(), "samples_csv": arm_csv.as_posix()}

    _render_exp1_plot(rows, plot_path)
    comparison_strips = _save_visual_comparisons(
        sample_edges=sample_edges,
        comparisons_dir=comparisons_dir,
    )
    return {
        "summary_json": summary_json_path.as_posix(),
        "comparison_csv": table_csv_path.as_posix(),
        "plot_path": plot_path.as_posix(),
        "comparison_strips": comparison_strips,
        "per_arm": per_arm_paths,
    }


def run_exp1_experiment(
    *,
    config_path: Path | str = DEFAULT_EXP1_CONFIG_PATH,
    arm_ids: Sequence[str] | None = None,
    photos_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
    metrics_dir: Path | str | None = None,
    plot_path: Path | str | None = None,
    comparisons_dir: Path | str | None = None,
    save_outputs: bool = True,
    max_visual_samples: int = 4,
) -> dict[str, Any]:
    """Verify frozen manifest and run approved Exp1 edge-detection configurations."""
    exp_cfg = load_exp1_config(config_path)
    base_pipeline_cfg = load_config(validate=True)

    eff_manifest_path = _resolve_path(exp_cfg.manifest_path)
    if not eff_manifest_path.exists():
        raise ScannerError(f"Frozen dataset manifest not found: {eff_manifest_path}")
    try:
        manifest = json.loads(eff_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ScannerError(f"Failed to parse manifest {eff_manifest_path}: {exc}") from exc

    images = manifest.get("images", [])
    if not isinstance(images, list) or not images:
        raise ScannerError("Evaluation dataset manifest contains 0 images.")

    eff_photos_dir = (
        _resolve_path(photos_dir)
        if photos_dir is not None
        else _resolve_path(get_config_value(base_pipeline_cfg, "experiments.dataset_paths.personal_photos", "data/raw/personal_photos"))
    )
    eff_ann_dir = (
        _resolve_path(annotations_dir)
        if annotations_dir is not None
        else _resolve_path(get_config_value(base_pipeline_cfg, "experiments.dataset_paths.annotations", "data/annotations"))
    )

    total_exp = int(manifest.get("total_image_count", len(images)))
    std_exp = int(manifest.get("standard_image_count", sum(1 for r in images if not r.get("is_clipped", False))))
    clip_exp = int(manifest.get("clipped_image_count", sum(1 for r in images if r.get("is_clipped", False))))

    if exp_cfg.verify_manifest:
        verification = verify_personal_manifest(
            photos_dir=eff_photos_dir,
            annotations_dir=eff_ann_dir,
            manifest_path=eff_manifest_path,
            config=FreezeConfig(
                expected_total_count=total_exp,
                expected_standard_count=std_exp,
                expected_clipped_count=clip_exp,
            ),
        )
        if not verification.get("verified", False):
            raise ScannerError(
                "Frozen dataset manifest verification failed; aborting Exp1: "
                + "; ".join(verification.get("errors", []))
            )
    else:
        verification = {"verified": False, "skipped_by_config": True}

    dataset_ver = str(manifest.get("dataset_version", ""))
    if exp_cfg.expected_dataset_version and dataset_ver != exp_cfg.expected_dataset_version:
        raise ConfigurationError(
            f"Manifest dataset_version {dataset_ver!r} != expected {exp_cfg.expected_dataset_version!r}."
        )

    arm_lookup = {a.arm_id: a for a in exp_cfg.arms}
    if arm_ids is not None:
        selected_arms: list[Exp1ArmConfig] = []
        for aid in arm_ids:
            if aid not in arm_lookup:
                raise ConfigurationError(f"Unknown Exp1 arm_id={aid!r}; valid={list(arm_lookup.keys())}.")
            selected_arms.append(arm_lookup[aid])
    else:
        selected_arms = list(exp_cfg.arms)

    ordered_records = sorted(
        images,
        key=lambda rec: (str(rec.get("sample_id", "")), str(rec.get("filename", ""))),
    )
    rep_sample_ids = {str(r["sample_id"]) for r in ordered_records[: max(0, int(max_visual_samples))]}
    sample_edges: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in rep_sample_ids}

    arm_reports: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []
    for arm in selected_arms:
        rep, cap = _evaluate_arm(
            arm=arm,
            exp_cfg=exp_cfg,
            base_pipeline_cfg=base_pipeline_cfg,
            manifest=manifest,
            ordered_records=ordered_records,
            photos_dir=eff_photos_dir,
            verification_result=verification,
            capture_edge_samples=rep_sample_ids,
        )
        arm_reports[arm.arm_id] = rep
        comparison_rows.append(_build_comparison_row(arm, rep))
        for sid, edge_img in cap.items():
            sample_edges[sid][arm.arm_id] = edge_img

    summary = {
        "reproducibility": {
            "experiment_id": exp_cfg.experiment_id,
            "objective": exp_cfg.objective,
            "dataset_name": str(manifest.get("dataset_name", "")),
            "dataset_version": dataset_ver,
            "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
            "exp1_config_sha256": _canonical_sha256(exp_cfg.to_dict()),
            "controlled_baseline_sha256": _canonical_sha256(base_pipeline_cfg),
            "image_count": {"total": len(ordered_records), "standard": std_exp, "clipped": clip_exp},
            "arms_executed": [a.arm_id for a in selected_arms],
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_environment": inspect_environment(),
            "metric_definitions": build_metric_definitions(),
            "manifest_verification": verification,
        },
        "comparison_table": comparison_rows,
    }

    output_paths: dict[str, Any] = {}
    if save_outputs:
        eff_metrics_dir = _resolve_path(metrics_dir) if metrics_dir is not None else _resolve_path(exp_cfg.metrics_dir)
        eff_plot_path = _resolve_path(plot_path) if plot_path is not None else _resolve_path(exp_cfg.plot_path)
        eff_comp_dir = _resolve_path(comparisons_dir) if comparisons_dir is not None else _resolve_path(exp_cfg.comparisons_dir)
        output_paths = save_exp1_outputs(
            summary,
            arm_reports,
            sample_edges=sample_edges,
            metrics_dir=eff_metrics_dir,
            plot_path=eff_plot_path,
            comparisons_dir=eff_comp_dir,
        )

    return {
        "summary": summary,
        "arm_reports": arm_reports,
        "output_paths": output_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Exp1 Edge Detection Ablation Runner.")
    parser.add_argument("--config", default=str(DEFAULT_EXP1_CONFIG_PATH), help="Path to exp1 YAML config.")
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm IDs to execute.")
    parser.add_argument("--no-save", action="store_true", help="Run evaluation without writing result files.")
    args = parser.parse_args(argv)

    try:
        result = run_exp1_experiment(
            config_path=args.config,
            arm_ids=args.arms,
            save_outputs=(not args.no_save),
        )
    except (ConfigurationError, ScannerError, GeometryError, InvalidImageError) as exc:
        print(f"EXP1 FAILED: {exc}")
        return 1

    print("EXP1 COMPLETED:")
    for row in result["summary"]["comparison_table"]:
        print(
            f"  {row['arm_id']:30s} valid={row['valid_detection_rate']:.3f} "
            f"mean_iou={row['mean_iou']:.4f} acc85={row['acc_at_0.85']:.3f} "
            f"ms={row['total_pipeline_mean_ms']:.2f}"
        )
    return 0


__all__ = [
    "APPROVED_ARM_IDS",
    "DEFAULT_EXP1_CONFIG_PATH",
    "EXP1_STAGE_TIMING_KEYS",
    "Exp1ArmConfig",
    "Exp1Config",
    "VALID_EXTRACTOR_TYPES",
    "binarize_sobel_otsu",
    "binarize_sobel_percentile",
    "combine_canny_and_sobel_or",
    "extract_exp1_edge_map",
    "load_exp1_config",
    "main",
    "run_exp1_experiment",
    "run_single_image_with_adapter",
    "save_exp1_outputs",
]


if __name__ == "__main__":
    raise SystemExit(main())
