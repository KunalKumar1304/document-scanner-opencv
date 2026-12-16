"""Phase 11 — Exp4 Morphological Kernel Shape, Size & Iteration Sensitivity Runner.

Evaluates 21 controlled binary edge-map morphology configurations using an
experiment-local adapter that reuses completed ``src/`` modules without modifying
production pipeline code or ``config.yaml``:

- Group A (4): Closing iterations ``0, 1, 2, 3`` on ``RECT [5, 5]`` (native front-end)
- Group B (4): Rectangular closing kernel size ``[3, 3], [7, 7], [9, 9]`` + ``[3, 3] i=1``
- Group C (4): Kernel shape comparison (``ELLIPSE`` & ``CROSS`` vs ``RECT`` at ``[3, 3]`` & ``[5, 5]``)
- Group D (6): Alternative operations (``dilate``, ``open``, ``erode``, ``close -> open``)
- Group E (3): Exp3 best front-end (``gaussian_blur=[3, 3] auto``, ``adaptive_otsu`` 5-ch Canny)
               morphology check (``none``, ``RECT [3, 3] close(1)``, ``RECT [5, 5] close(2)``)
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

from src.detection.corners import map_working_corners_to_full_res  # noqa: E402
from src.detection.scoring import detect_document as run_document_detection  # noqa: E402
from src.edge_detection.canny import detect_canny_edges  # noqa: E402
from src.morphology.operations import MorphologyResult, apply_morphology_sequence, bridge_edge_gaps  # noqa: E402
from src.preprocessing.loader import load_image  # noqa: E402
from src.preprocessing.transform import preprocess_frame  # noqa: E402
from src.scanner.evaluator import (  # noqa: E402
    DEFAULT_CONFIDENCE_BINS,
    DEFAULT_IOU_THRESHOLDS,
    DEFAULT_STRATIFICATION_FIELDS,
    SampleEvaluationResult,
    _verify_frozen_manifest,
    aggregate_by_condition,
    aggregate_clipped_metrics,
    aggregate_standard_metrics,
    aggregate_timings,
    build_metric_definitions,
    evaluate_detection_sample,
)
from src.utils.config import get_config_value, load_config, validate_config  # noqa: E402
from src.utils.environment import inspect_environment  # noqa: E402
from src.utils.exceptions import ConfigurationError, GeometryError, ScannerError  # noqa: E402
from src.utils.paths import get_project_root  # noqa: E402
from src.utils.types import DetectionResult, ImageMetadata, PipelineArtifacts  # noqa: E402


DEFAULT_EXP4_CONFIG_PATH = _PROJECT_ROOT / "experiments" / "configs" / "exp4_morphology.yaml"

APPROVED_EXP4_ARM_IDS: tuple[str, ...] = (
    "morph_identity_none",
    "morph_close_rect_5_i1",
    "morph_close_rect_5_i2",
    "morph_close_rect_5_i3",
    "morph_close_rect_3_i1",
    "morph_close_rect_3_i2",
    "morph_close_rect_7_i2",
    "morph_close_rect_9_i2",
    "morph_close_ellipse_3_i2",
    "morph_close_ellipse_5_i2",
    "morph_close_cross_3_i2",
    "morph_close_cross_5_i2",
    "morph_dilate_rect_3_i1",
    "morph_dilate_rect_3_i2",
    "morph_dilate_rect_5_i1",
    "morph_open_rect_3_i1",
    "morph_erode_rect_3_i1",
    "morph_close_open_rect_3_i2_1",
    "morph_otsu_k3_none",
    "morph_otsu_k3_close_rect_3_i1",
    "morph_otsu_k3_close_rect_5_i2",
)

_VALID_SHAPES: frozenset[str] = frozenset({"RECT", "CROSS", "ELLIPSE"})
_VALID_OPS: frozenset[str] = frozenset({"close", "dilate", "open", "erode"})
_OP_TO_ITER_KEY: dict[str, str] = {
    "close": "closing",
    "dilate": "dilation",
    "open": "opening",
    "erode": "erosion",
}
_VALID_ITER_KEYS: frozenset[str] = frozenset(_OP_TO_ITER_KEY.values())
_ALLOWED_GROUP_E_CANNY_KEYS: frozenset[str] = frozenset(
    {"mode", "multi_channel_fusion", "aperture_size", "l2_gradient"}
)
_ALLOWED_GROUP_E_BLUR_KEYS: frozenset[str] = frozenset({"ksize", "sigma_x", "sigma_y"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_path(path_or_str: Path | str) -> Path:
    p = Path(path_or_str)
    return p if p.is_absolute() else (get_project_root() / p)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True, slots=True)
class Exp4ArmConfig:
    """Validated morphological parameter arm."""

    arm_id: str
    group: str
    label: str
    kernel_shape: str
    kernel_size: tuple[int, int]
    operations: tuple[str, ...]
    iterations: dict[str, int]
    is_baseline: bool = False
    is_exp3_reference: bool = False
    gaussian_blur: dict[str, Any] = field(default_factory=dict)
    canny: dict[str, Any] = field(default_factory=dict)

    def build_pipeline_config(self, base_cfg: dict[str, Any]) -> dict[str, Any]:
        """Return a deep-copied, validated pipeline config with arm overrides."""
        cfg = copy.deepcopy(base_cfg)
        if self.gaussian_blur:
            cfg["preprocessing"]["gaussian_blur"].update(copy.deepcopy(self.gaussian_blur))
        if self.canny:
            cfg["edge_detection"]["canny"].update(copy.deepcopy(self.canny))
        cfg["morphology"]["kernel_shape"] = self.kernel_shape
        cfg["morphology"]["kernel_size"] = [int(self.kernel_size[0]), int(self.kernel_size[1])]
        cfg["morphology"]["iterations"] = dict(self.iterations)
        validate_config(cfg)
        return cfg

    def effective_signature(self, base_cfg: dict[str, Any]) -> tuple[Any, ...]:
        """Canonical tuple detecting redundant morphology + front-end behavior."""
        merged = self.build_pipeline_config(base_cfg)
        blur = merged["preprocessing"]["gaussian_blur"]
        canny = merged["edge_detection"]["canny"]
        eff_ops = tuple((op, int(self.iterations[_OP_TO_ITER_KEY[op]])) for op in self.operations)
        if not eff_ops:
            morph_sig: tuple[Any, ...] = ("IDENTITY",)
        else:
            morph_sig = (self.kernel_shape, tuple(self.kernel_size), eff_ops)
        return (
            tuple(int(x) for x in blur["ksize"]),
            float(blur.get("sigma_x", 0.0)),
            float(blur.get("sigma_y", 0.0)),
            str(canny["mode"]),
            bool(canny.get("multi_channel_fusion", True)),
            int(canny.get("aperture_size", 3)),
            bool(canny.get("l2_gradient", False)),
            morph_sig,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "group": self.group,
            "label": self.label,
            "is_baseline": self.is_baseline,
            "is_exp3_reference": self.is_exp3_reference,
            "gaussian_blur": copy.deepcopy(self.gaussian_blur),
            "canny": copy.deepcopy(self.canny),
            "morphology": {
                "kernel_shape": self.kernel_shape,
                "kernel_size": list(self.kernel_size),
                "operations": list(self.operations),
                "iterations": dict(self.iterations),
            },
        }


@dataclass(frozen=True, slots=True)
class Exp4Config:
    """Complete Exp4 YAML configuration."""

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
    exp3_reference_arm_id: str
    historical_references: dict[str, Any]
    arms: tuple[Exp4ArmConfig, ...]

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
            "exp3_reference_arm_id": self.exp3_reference_arm_id,
            "historical_references": copy.deepcopy(self.historical_references),
            "arms": [a.to_dict() for a in self.arms],
        }


def _validate_exp4_arm(raw_arm: Any, *, base_pipeline_cfg: dict[str, Any]) -> Exp4ArmConfig:
    if not isinstance(raw_arm, Mapping):
        raise ConfigurationError("Each Exp4 arm entry must be a mapping.")

    arm_id = str(raw_arm.get("arm_id", "")).strip()
    if not arm_id:
        raise ConfigurationError("Exp4 arm missing non-empty 'arm_id'.")

    group = str(raw_arm.get("group", "")).strip()
    if not group:
        raise ConfigurationError(f"Exp4 arm {arm_id!r} missing non-empty 'group'.")

    allowed_top = {
        "arm_id",
        "group",
        "label",
        "is_baseline",
        "is_exp3_reference",
        "morphology",
        "gaussian_blur",
        "canny",
    }
    extra_top = set(raw_arm.keys()) - allowed_top
    if extra_top:
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} contains disallowed keys {sorted(extra_top)}; non-morphology stages must remain controlled."
        )

    if group != "E_exp3_ref_check" and (raw_arm.get("gaussian_blur") is not None or raw_arm.get("canny") is not None):
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} (group={group!r}) cannot override gaussian_blur or canny; front-end must remain controlled."
        )

    label = str(raw_arm.get("label", arm_id)).strip()
    morph = raw_arm.get("morphology")
    if not isinstance(morph, Mapping):
        raise ConfigurationError(f"Exp4 arm {arm_id!r} requires a 'morphology' mapping.")

    allowed_morph = {"kernel_shape", "kernel_size", "operations", "iterations"}
    extra_m = set(morph.keys()) - allowed_morph
    if extra_m:
        raise ConfigurationError(f"Exp4 arm {arm_id!r} invalid morphology keys: {sorted(extra_m)}.")

    shape = morph.get("kernel_shape")
    if not isinstance(shape, str) or shape not in _VALID_SHAPES:
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} morphology.kernel_shape must be one of {sorted(_VALID_SHAPES)}, got {shape!r}."
        )

    ksize = morph.get("kernel_size")
    if not isinstance(ksize, (list, tuple)) or len(ksize) != 2:
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} morphology.kernel_size must be a 2-element [kh, kw] sequence, got {ksize!r}."
        )
    kh, kw = ksize[0], ksize[1]
    if not _is_int(kh) or not _is_int(kw) or kh < 1 or kw < 1 or kh % 2 == 0 or kw % 2 == 0:
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} morphology.kernel_size must contain positive odd integers, got {ksize!r}."
        )

    raw_ops = morph.get("operations")
    if not isinstance(raw_ops, (list, tuple)):
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} morphology.operations must be a list of operation names."
        )
    ops: list[str] = []
    seen_ops: set[str] = set()
    for op in raw_ops:
        if not isinstance(op, str) or op not in _VALID_OPS:
            raise ConfigurationError(
                f"Exp4 arm {arm_id!r} unsupported morphology op {op!r}; expected {sorted(_VALID_OPS)}."
            )
        if op in seen_ops:
            raise ConfigurationError(
                f"Exp4 arm {arm_id!r} repeats operation {op!r} inside operations list."
            )
        seen_ops.add(op)
        ops.append(op)

    raw_iters = morph.get("iterations")
    if not isinstance(raw_iters, Mapping):
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} morphology.iterations must be a mapping."
        )
    extra_ik = set(raw_iters.keys()) - _VALID_ITER_KEYS
    if extra_ik:
        raise ConfigurationError(
            f"Exp4 arm {arm_id!r} invalid morphology.iterations keys: {sorted(extra_ik)}."
        )
    iters: dict[str, int] = {k: 0 for k in sorted(_VALID_ITER_KEYS)}
    for k, v in raw_iters.items():
        if not _is_int(v) or v < 0:
            raise ConfigurationError(
                f"Exp4 arm {arm_id!r} morphology.iterations.{k} must be an integer >= 0, got {v!r}."
            )
        iters[k] = int(v)

    if not ops:
        if any(v != 0 for v in iters.values()):
            raise ConfigurationError(
                f"Exp4 arm {arm_id!r} has empty operations=[] so all iterations must be 0, got {iters}."
            )
    else:
        active_keys = {_OP_TO_ITER_KEY[op] for op in ops}
        for op_key in active_keys:
            if iters[op_key] <= 0:
                raise ConfigurationError(
                    f"Exp4 arm {arm_id!r} includes op requiring '{op_key}' > 0, got {iters[op_key]}."
                )
        for k, v in iters.items():
            if k not in active_keys and v != 0:
                raise ConfigurationError(
                    f"Exp4 arm {arm_id!r} specifies non-zero iterations.{k}={v} for inactive op."
                )

    blur_dict: dict[str, Any] = {}
    if raw_arm.get("gaussian_blur") is not None:
        raw_blur = raw_arm["gaussian_blur"]
        if not isinstance(raw_blur, Mapping):
            raise ConfigurationError(f"Exp4 arm {arm_id!r} gaussian_blur must be a mapping.")
        extra_b = set(raw_blur.keys()) - _ALLOWED_GROUP_E_BLUR_KEYS
        if extra_b:
            raise ConfigurationError(f"Exp4 arm {arm_id!r} disallowed blur keys: {sorted(extra_b)}.")
        blur_dict = copy.deepcopy(dict(raw_blur))

    canny_dict: dict[str, Any] = {}
    if raw_arm.get("canny") is not None:
        raw_canny = raw_arm["canny"]
        if not isinstance(raw_canny, Mapping):
            raise ConfigurationError(f"Exp4 arm {arm_id!r} canny must be a mapping.")
        extra_c = set(raw_canny.keys()) - _ALLOWED_GROUP_E_CANNY_KEYS
        if extra_c:
            raise ConfigurationError(
                f"Exp4 arm {arm_id!r} disallowed Canny keys {sorted(extra_c)} (adaptive-median sigma belongs to Exp2)."
            )
        canny_dict = copy.deepcopy(dict(raw_canny))

    arm = Exp4ArmConfig(
        arm_id=arm_id,
        group=group,
        label=label,
        kernel_shape=shape,
        kernel_size=(int(kh), int(kw)),
        operations=tuple(ops),
        iterations=iters,
        is_baseline=bool(raw_arm.get("is_baseline", False)),
        is_exp3_reference=bool(raw_arm.get("is_exp3_reference", False)),
        gaussian_blur=blur_dict,
        canny=canny_dict,
    )
    arm.build_pipeline_config(base_pipeline_cfg)
    return arm


def load_exp4_config(config_path: Path | str = DEFAULT_EXP4_CONFIG_PATH) -> Exp4Config:
    """Load and strictly validate the 21-arm Exp4 morphology YAML config."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigurationError(f"Exp4 config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in Exp4 config {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"Exp4 config {path} must define a YAML mapping.")

    ds = raw.get("dataset", {})
    out = raw.get("output", {})
    ev = raw.get("evaluator", {})
    if not isinstance(ds, Mapping) or not isinstance(out, Mapping) or not isinstance(ev, Mapping):
        raise ConfigurationError("Exp4 config 'dataset', 'output', and 'evaluator' must be mappings.")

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
        raise ConfigurationError("Exp4 config 'arms' must be a non-empty list.")

    base_pipeline_cfg = load_config(validate=True)
    parsed_arms: list[Exp4ArmConfig] = []
    seen_ids: set[str] = set()
    seen_sigs: dict[tuple[Any, ...], str] = {}

    for entry in raw_arms:
        arm = _validate_exp4_arm(entry, base_pipeline_cfg=base_pipeline_cfg)
        if arm.arm_id in seen_ids:
            raise ConfigurationError(f"Duplicate arm_id in Exp4 config: {arm.arm_id!r}.")
        sig = arm.effective_signature(base_pipeline_cfg)
        if sig in seen_sigs:
            raise ConfigurationError(
                f"Duplicate effective morphology configuration between {seen_sigs[sig]!r} and {arm.arm_id!r}: {sig}"
            )
        seen_ids.add(arm.arm_id)
        seen_sigs[sig] = arm.arm_id
        parsed_arms.append(arm)

    baseline_id = str(raw.get("baseline_arm_id", "morph_close_rect_5_i2")).strip()
    if baseline_id not in seen_ids:
        raise ConfigurationError(f"baseline_arm_id={baseline_id!r} missing from configured arms.")
    exp3_ref_id = str(raw.get("exp3_reference_arm_id", "morph_otsu_k3_close_rect_5_i2")).strip()
    if exp3_ref_id not in seen_ids:
        raise ConfigurationError(f"exp3_reference_arm_id={exp3_ref_id!r} missing from configured arms.")

    hist_refs = copy.deepcopy(dict(raw.get("historical_references", {}) or {}))
    return Exp4Config(
        experiment_id=str(raw.get("experiment_id", "exp4_morphology")),
        objective=str(raw.get("objective", "")).strip(),
        independent_variable=str(raw.get("independent_variable", "morphology_arm")).strip(),
        controlled_variables=tuple(str(v) for v in raw.get("controlled_variables", [])),
        manifest_path=str(ds.get("manifest_path", "results/metrics/personal_dataset_manifest.json")),
        verify_manifest=bool(ds.get("verify_manifest", True)),
        expected_dataset_version=str(ds.get("expected_dataset_version", "1.0.0")),
        max_upload_size_mb=float(max_mb),
        coordinate_mode=coord_mode,
        bounds_tolerance_px=float(bounds_tol),
        metrics_dir=str(out.get("metrics_dir", "results/metrics/exp4")),
        plot_path=str(out.get("plot_path", "results/plots/exp4_morphology_sensitivity.png")),
        comparisons_dir=str(out.get("comparisons_dir", "results/comparisons/exp4_edge_maps")),
        iou_thresholds=tuple(float(t) for t in thresholds),
        confidence_bins=tuple(float(b) for b in bins),
        stratification_fields=tuple(str(f) for f in strat_fields),
        baseline_arm_id=baseline_id,
        exp3_reference_arm_id=exp3_ref_id,
        historical_references=hist_refs,
        arms=tuple(parsed_arms),
    )


def apply_exp4_morphology(
    edge_map: np.ndarray,
    *,
    arm: Exp4ArmConfig,
    arm_pipeline_cfg: dict[str, Any],
    artifacts: PipelineArtifacts | None = None,
) -> MorphologyResult:
    """Apply Exp4 arm morphology cleanly using native ``src.morphology`` primitives."""
    if not arm.operations:
        return bridge_edge_gaps(
            edge_map,
            config=arm_pipeline_cfg,
            kernel_shape=arm.kernel_shape,
            kernel_size=arm.kernel_size,
            close_iterations=0,
            dilate_iterations=0,
            open_iterations=0,
            artifacts=artifacts,
        )
    if arm.operations == ("close",):
        return bridge_edge_gaps(
            edge_map,
            config=arm_pipeline_cfg,
            artifacts=artifacts,
        )
    return apply_morphology_sequence(
        edge_map,
        operations=arm.operations,
        config=arm_pipeline_cfg,
        kernel_shape=arm.kernel_shape,
        kernel_size=arm.kernel_size,
        iterations=arm.iterations,
        require_binary=True,
        artifacts=artifacts,
    )


def run_single_image_with_adapter(
    full_bgr: np.ndarray,
    metadata: ImageMetadata,
    *,
    arm: Exp4ArmConfig,
    arm_pipeline_cfg: dict[str, Any],
    coordinate_mode: str = "origin",
) -> tuple[DetectionResult, PipelineArtifacts, MorphologyResult, float]:
    """Execute Phases 2-5 on one preloaded image via Exp4's local morphology adapter."""
    if coordinate_mode not in {"origin", "pixel_center"}:
        raise ConfigurationError(f"Invalid coordinate_mode={coordinate_mode!r}.")

    artifacts = PipelineArtifacts()
    t_pipe0 = time.perf_counter()

    t_prep0 = time.perf_counter()
    frame = preprocess_frame(full_bgr, metadata, config=arm_pipeline_cfg)
    prep_ms = (time.perf_counter() - t_prep0) * 1000.0
    artifacts.preprocessed = frame
    artifacts.stage_timings_ms["preprocessing"] = prep_ms

    canny_res = detect_canny_edges(frame, config=arm_pipeline_cfg, artifacts=artifacts)
    morph_res = apply_exp4_morphology(
        canny_res.edges,
        arm=arm,
        arm_pipeline_cfg=arm_pipeline_cfg,
        artifacts=artifacts,
    )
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
    return det_res, artifacts, morph_res, total_pipeline_ms


def _evaluate_arm(
    *,
    arm: Exp4ArmConfig,
    exp_cfg: Exp4Config,
    base_pipeline_cfg: dict[str, Any],
    manifest: dict[str, Any],
    ordered_records: list[dict[str, Any]],
    photos_dir: Path,
    verification_result: dict[str, Any],
) -> dict[str, Any]:
    """Run one Exp4 arm across every sample in the verified frozen manifest."""
    arm_pipeline_cfg = arm.build_pipeline_config(base_pipeline_cfg)
    standard_results: list[SampleEvaluationResult] = []
    clipped_results: list[SampleEvaluationResult] = []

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

        det_res, artifacts, _, total_pipeline_ms = run_single_image_with_adapter(
            full_bgr,
            meta,
            arm=arm,
            arm_pipeline_cfg=arm_pipeline_cfg,
            coordinate_mode=exp_cfg.coordinate_mode,
        )

        attrs = {f: rec.get(f) for f in exp_cfg.stratification_fields}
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
            iou_thresholds=exp_cfg.iou_thresholds,
            bounds_tolerance_px=exp_cfg.bounds_tolerance_px,
        )
        if sample_eval.is_clipped:
            clipped_results.append(sample_eval)
        else:
            standard_results.append(sample_eval)

    standard_agg = aggregate_standard_metrics(
        standard_results,
        iou_thresholds=exp_cfg.iou_thresholds,
        confidence_bins=exp_cfg.confidence_bins,
    )
    clipped_agg = aggregate_clipped_metrics(clipped_results)
    condition_agg = aggregate_by_condition(
        standard_results,
        clipped_results,
        stratification_fields=exp_cfg.stratification_fields,
        iou_thresholds=exp_cfg.iou_thresholds,
        confidence_bins=exp_cfg.confidence_bins,
    )
    all_samples = standard_results + clipped_results
    all_timings = aggregate_timings(all_samples)

    return {
        "reproducibility": {
            "dataset_name": str(manifest.get("dataset_name", "")),
            "dataset_version": str(manifest.get("dataset_version", "")),
            "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
            "schema_version": str(manifest.get("schema_version", "")),
            "coordinate_space": str(manifest.get("coordinate_space", "")),
            "experiment_id": f"{exp_cfg.experiment_id}:{arm.arm_id}",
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
        "all_timings": all_timings,
        "samples": [s.to_dict() for s in sorted(all_samples, key=lambda x: (x.sample_id, x.filename))],
    }


def _format_ops_spec(arm: Exp4ArmConfig) -> str:
    if not arm.operations:
        return "identity(0)"
    return " -> ".join(f"{op}({arm.iterations[_OP_TO_ITER_KEY[op]]})" for op in arm.operations)


def _build_comparison_row(
    arm: Exp4ArmConfig,
    report: dict[str, Any],
    *,
    baseline_row: dict[str, Any] | None = None,
    exp3_ref_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    std = report["standard_metrics"]
    clip = report["clipped_metrics"]
    tm = report["all_timings"]["stages"]
    ce = std["corner_localization_errors"]
    acc = std["accuracy_at_thresholds"]
    eff_canny = report["reproducibility"]["effective_pipeline_config"]["edge_detection"]["canny"]
    eff_blur = report["reproducibility"]["effective_pipeline_config"]["preprocessing"]["gaussian_blur"]

    row: dict[str, Any] = {
        "arm_id": arm.arm_id,
        "group": arm.group,
        "label": arm.label,
        "is_baseline": arm.is_baseline,
        "is_exp3_reference": arm.is_exp3_reference,
        "kernel_shape": arm.kernel_shape,
        "kernel_size": str(list(arm.kernel_size)),
        "operations_spec": _format_ops_spec(arm),
        "blur_ksize": str(eff_blur.get("ksize")),
        "canny_mode": eff_canny.get("mode"),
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
        "morphology_mean_ms": tm["morphology"]["mean_ms"],
        "canny_mean_ms": tm["canny"]["mean_ms"],
        "detection_mean_ms": tm["detection"]["mean_ms"],
        "total_pipeline_mean_ms": tm["total_pipeline"]["mean_ms"],
        "image_loading_mean_ms": tm["image_loading"]["mean_ms"],
        "delta_iou_vs_baseline": None,
        "delta_iou_vs_exp3_ref": None,
        "effective_config_sha256": report["reproducibility"]["effective_pipeline_config_sha256"],
    }
    if baseline_row is not None and row["mean_iou"] is not None and baseline_row["mean_iou"] is not None:
        row["delta_iou_vs_baseline"] = float(row["mean_iou"]) - float(baseline_row["mean_iou"])
    if exp3_ref_row is not None and row["mean_iou"] is not None and exp3_ref_row["mean_iou"] is not None:
        row["delta_iou_vs_exp3_ref"] = float(row["mean_iou"]) - float(exp3_ref_row["mean_iou"])
    return row


def _render_exp4_plot(rows: list[dict[str, Any]], plot_path: Path) -> None:
    """Save multi-panel morphology sensitivity charts across Groups A-E."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_ab, ax_c, ax_d, ax_e = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    grp_ab = [r for r in rows if r["group"] in {"A_closing_iterations", "B_kernel_size"}]
    if grp_ab:
        x = np.arange(len(grp_ab))
        ax_ab.bar(x - 0.18, [float(r["mean_iou"] or 0.0) for r in grp_ab], 0.36, label="Mean IoU")
        ax_ab.bar(x + 0.18, [float(r["acc_at_0.85"] or 0.0) for r in grp_ab], 0.36, label="Acc@0.85")
        ax_ab.set_xticks(x)
        ax_ab.set_xticklabels([r["arm_id"].replace("morph_", "") for r in grp_ab], rotation=28, ha="right", fontsize=8)
        ax_ab.legend(fontsize=8)
    ax_ab.set_ylim(0.0, 1.05)
    ax_ab.set_title("Groups A & B: Closing Iterations & Kernel Size")
    ax_ab.set_ylabel("Score")
    ax_ab.grid(axis="y", alpha=0.3)

    grp_c = [r for r in rows if r["group"] == "C_kernel_shape"] + [r for r in rows if r["arm_id"] in {"morph_close_rect_3_i2", "morph_close_rect_5_i2"}]
    if grp_c:
        xc = np.arange(len(grp_c))
        ax_c.bar(xc - 0.18, [float(r["mean_iou"] or 0.0) for r in grp_c], 0.36, label="Mean IoU")
        ax_c.bar(xc + 0.18, [float(r["acc_at_0.85"] or 0.0) for r in grp_c], 0.36, label="Acc@0.85")
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels([r["arm_id"].replace("morph_close_", "") for r in grp_c], rotation=28, ha="right", fontsize=8)
        ax_c.legend(fontsize=8)
    ax_c.set_ylim(0.0, 1.05)
    ax_c.set_title("Group C: Kernel Shape (RECT vs ELLIPSE vs CROSS)")
    ax_c.grid(axis="y", alpha=0.3)

    grp_d = [r for r in rows if r["group"] == "D_operations"]
    if grp_d:
        xd = np.arange(len(grp_d))
        ax_d.bar(xd - 0.25, [float(r["mean_iou"] or 0.0) for r in grp_d], 0.25, label="Mean IoU")
        ax_d.bar(xd, [float(r["acc_at_0.85"] or 0.0) for r in grp_d], 0.25, label="Acc@0.85")
        ax_d.bar(xd + 0.25, [float(r["valid_detection_rate"] or 0.0) for r in grp_d], 0.25, label="Valid Rate")
        ax_d.set_xticks(xd)
        ax_d.set_xticklabels([r["arm_id"].replace("morph_", "") for r in grp_d], rotation=28, ha="right", fontsize=8)
        ax_d.legend(fontsize=8)
    ax_d.set_ylim(0.0, 1.05)
    ax_d.set_title("Group D: Dilate, Open, Erode & Close->Open")
    ax_d.set_ylabel("Score / Rate")
    ax_d.grid(axis="y", alpha=0.3)

    grp_e = [r for r in rows if r["group"] == "E_exp3_ref_check"]
    if grp_e:
        xe = np.arange(len(grp_e))
        ax_e.bar(xe - 0.18, [float(r["mean_iou"] or 0.0) for r in grp_e], 0.36, label="Mean IoU")
        ax_e.bar(xe + 0.18, [float(r["acc_at_0.85"] or 0.0) for r in grp_e], 0.36, label="Acc@0.85")
        ax_e.set_xticks(xe)
        ax_e.set_xticklabels([r["arm_id"].replace("morph_otsu_k3_", "") for r in grp_e], rotation=20, ha="right", fontsize=8)
        ax_e.legend(fontsize=8)
    ax_e.set_ylim(0.0, 1.05)
    ax_e.set_title("Group E: Exp3 Front-End (blur=[3,3], Otsu 5-ch)")
    ax_e.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    tmp = plot_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, plot_path)


def _save_visual_comparisons(
    *,
    sample_records: Sequence[Mapping[str, Any]],
    photos_dir: Path,
    selected_arms: Sequence[Exp4ArmConfig],
    base_pipeline_cfg: dict[str, Any],
    comparisons_dir: Path,
    max_upload_size_mb: float,
) -> list[str]:
    """Save binary morphology output edge maps across key arms on representative samples."""
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    key_ids = {
        "morph_identity_none",
        "morph_close_rect_5_i2",
        "morph_close_rect_9_i2",
        "morph_close_ellipse_5_i2",
        "morph_close_cross_5_i2",
        "morph_dilate_rect_5_i1",
        "morph_open_rect_3_i1",
        "morph_erode_rect_3_i1",
        "morph_close_open_rect_3_i2_1",
        "morph_otsu_k3_close_rect_3_i1",
    }
    visual_arms = [a for a in selected_arms if a.arm_id in key_ids] or list(selected_arms)[:8]

    saved: list[str] = []
    for rec in sample_records:
        sid = str(rec["sample_id"])
        full_bgr, meta = load_image(
            photos_dir / str(rec["filename"]),
            config=base_pipeline_cfg,
            max_upload_size_mb=max_upload_size_mb,
            exif_auto_orient=True,
        )
        tiles: list[np.ndarray] = []
        tw, th = 280, 210
        for arm in visual_arms:
            arm_cfg = arm.build_pipeline_config(base_pipeline_cfg)
            frame = preprocess_frame(full_bgr, meta, config=arm_cfg)
            canny_res = detect_canny_edges(frame, config=arm_cfg)
            morph_res = apply_exp4_morphology(canny_res.edges, arm=arm, arm_pipeline_cfg=arm_cfg)
            pad_px = frame.padding_px
            edge_2d = morph_res.image[pad_px:-pad_px, pad_px:-pad_px] if pad_px > 0 else morph_res.image
            tile = cv2.resize(cv2.cvtColor(edge_2d, cv2.COLOR_GRAY2BGR), (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, arm.arm_id.replace("morph_", "")[:24], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 220, 255), 1, cv2.LINE_AA)
            tiles.append(tile)

        cols = min(4, len(tiles))
        rows_cnt = math.ceil(len(tiles) / cols)
        blank = np.zeros((th, tw, 3), dtype=np.uint8)
        grid_rows: list[np.ndarray] = []
        for r in range(rows_cnt):
            row_tiles = tiles[r * cols : (r + 1) * cols]
            while len(row_tiles) < cols:
                row_tiles.append(blank)
            grid_rows.append(np.hstack(row_tiles))
        strip = np.vstack(grid_rows)
        out_path = comparisons_dir / f"{sid}_morph_edge_maps.png"
        ok, buf = cv2.imencode(".png", strip)
        if ok:
            tmp = out_path.with_suffix(".tmp.png")
            tmp.write_bytes(buf.tobytes())
            os.replace(tmp, out_path)
            saved.append(out_path.as_posix())
    return saved


def save_exp4_outputs(
    summary: dict[str, Any],
    arm_reports: dict[str, dict[str, Any]],
    *,
    metrics_dir: Path,
    plot_path: Path,
    comparisons_dir: Path,
    visual_paths: list[str],
) -> dict[str, Any]:
    """Persist Exp4 summary JSON, CSV table, per-arm reports, and plot."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = metrics_dir / "exp4_summary.json"
    table_csv_path = metrics_dir / "exp4_comparison_table.csv"

    _atomic_write_text(summary_json_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")

    rows = summary["comparison_table"]
    if rows:
        tmp_csv = table_csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_csv, table_csv_path)

    per_arm_paths: dict[str, dict[str, str]] = {}
    for arm_id, rep in arm_reports.items():
        arm_dir = metrics_dir / arm_id
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_json = arm_dir / "arm_report.json"
        arm_csv = arm_dir / "per_sample_metrics.csv"
        _atomic_write_text(arm_json, json.dumps(rep, indent=2, sort_keys=True) + "\n")

        s_rows: list[dict[str, Any]] = []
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
                    "image_loading_ms": tm.get("image_loading"),
                    "preprocessing_ms": tm.get("preprocessing"),
                    "canny_ms": tm.get("canny"),
                    "morphology_ms": tm.get("morphology"),
                    "contours_ms": tm.get("contours"),
                    "hough_ms": tm.get("hough"),
                    "scoring_ms": tm.get("scoring"),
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

    _render_exp4_plot(rows, plot_path)
    return {
        "summary_json": summary_json_path.as_posix(),
        "comparison_csv": table_csv_path.as_posix(),
        "plot_path": plot_path.as_posix(),
        "comparisons_dir": comparisons_dir.as_posix(),
        "comparison_strips": visual_paths,
        "per_arm": per_arm_paths,
    }


def run_exp4_experiment(
    *,
    config_path: Path | str = DEFAULT_EXP4_CONFIG_PATH,
    arm_ids: Sequence[str] | None = None,
    photos_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
    metrics_dir: Path | str | None = None,
    plot_path: Path | str | None = None,
    comparisons_dir: Path | str | None = None,
    save_outputs: bool = True,
    max_visual_samples: int = 4,
) -> dict[str, Any]:
    """Run Exp4 morphological parameter sweep via local adapter and Step 6 evaluator."""
    exp_cfg = load_exp4_config(config_path)
    base_pipeline_cfg = load_config(validate=True)

    eff_manifest_path = _resolve_path(exp_cfg.manifest_path)
    if not eff_manifest_path.exists():
        raise ScannerError(f"Frozen dataset manifest not found: {eff_manifest_path}")
    try:
        manifest = json.loads(eff_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ScannerError(f"Failed to parse manifest {eff_manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ScannerError(f"Malformed manifest JSON in {eff_manifest_path}.")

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
            raise ScannerError(
                "Frozen dataset manifest verification failed; aborting Exp4: "
                + "; ".join(verification_result.get("errors", []))
            )
    else:
        verification_result = {"verified": False, "skipped_by_config": True}

    dataset_version = str(manifest.get("dataset_version", ""))
    if exp_cfg.expected_dataset_version and dataset_version != exp_cfg.expected_dataset_version:
        raise ConfigurationError(
            f"Manifest dataset_version {dataset_version!r} != expected {exp_cfg.expected_dataset_version!r}."
        )

    arm_lookup = {a.arm_id: a for a in exp_cfg.arms}
    if arm_ids is not None:
        selected_arms: list[Exp4ArmConfig] = []
        for aid in arm_ids:
            if aid not in arm_lookup:
                raise ConfigurationError(f"Unknown Exp4 arm_id={aid!r}; valid={list(arm_lookup.keys())}.")
            selected_arms.append(arm_lookup[aid])
    else:
        selected_arms = list(exp_cfg.arms)

    ordered_records = sorted(images, key=lambda rec: (str(rec.get("sample_id", "")), str(rec.get("filename", ""))))
    arm_reports: dict[str, dict[str, Any]] = {}
    for arm in selected_arms:
        arm_reports[arm.arm_id] = _evaluate_arm(
            arm=arm,
            exp_cfg=exp_cfg,
            base_pipeline_cfg=base_pipeline_cfg,
            manifest=manifest,
            ordered_records=ordered_records,
            photos_dir=eff_photos_dir,
            verification_result=verification_result,
        )

    raw_rows = {arm.arm_id: _build_comparison_row(arm, arm_reports[arm.arm_id]) for arm in selected_arms}
    base_ref_row = raw_rows.get(exp_cfg.baseline_arm_id)
    exp3_ref_row = raw_rows.get(exp_cfg.exp3_reference_arm_id)
    comparison_rows = [
        _build_comparison_row(
            arm,
            arm_reports[arm.arm_id],
            baseline_row=base_ref_row,
            exp3_ref_row=exp3_ref_row,
        )
        for arm in selected_arms
    ]

    first_rep = arm_reports[selected_arms[0].arm_id]["reproducibility"]
    summary = {
        "reproducibility": {
            "experiment_id": exp_cfg.experiment_id,
            "objective": exp_cfg.objective,
            "dataset_name": first_rep["dataset_name"],
            "dataset_version": first_rep["dataset_version"],
            "manifest_sha256": first_rep["manifest_sha256"],
            "exp4_config_sha256": _canonical_sha256(exp_cfg.to_dict()),
            "controlled_baseline_sha256": _canonical_sha256(base_pipeline_cfg),
            "baseline_arm_id": exp_cfg.baseline_arm_id,
            "exp3_reference_arm_id": exp_cfg.exp3_reference_arm_id,
            "historical_references": copy.deepcopy(exp_cfg.historical_references),
            "image_count": first_rep["image_count"],
            "arms_executed": [a.arm_id for a in selected_arms],
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_environment": inspect_environment(),
            "metric_definitions": build_metric_definitions(),
            "manifest_verification": verification_result,
        },
        "comparison_table": comparison_rows,
    }

    output_paths: dict[str, Any] = {}
    if save_outputs:
        eff_metrics_dir = _resolve_path(metrics_dir) if metrics_dir is not None else _resolve_path(exp_cfg.metrics_dir)
        eff_plot_path = _resolve_path(plot_path) if plot_path is not None else _resolve_path(exp_cfg.plot_path)
        eff_comp_dir = _resolve_path(comparisons_dir) if comparisons_dir is not None else _resolve_path(exp_cfg.comparisons_dir)
        visual_paths = _save_visual_comparisons(
            sample_records=ordered_records[: max(0, int(max_visual_samples))],
            photos_dir=eff_photos_dir,
            selected_arms=selected_arms,
            base_pipeline_cfg=base_pipeline_cfg,
            comparisons_dir=eff_comp_dir,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
        )
        output_paths = save_exp4_outputs(
            summary,
            arm_reports,
            metrics_dir=eff_metrics_dir,
            plot_path=eff_plot_path,
            comparisons_dir=eff_comp_dir,
            visual_paths=visual_paths,
        )

    return {
        "summary": summary,
        "arm_reports": arm_reports,
        "output_paths": output_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Exp4 Morphology Sensitivity Runner.")
    parser.add_argument("--config", default=str(DEFAULT_EXP4_CONFIG_PATH), help="Path to exp4 YAML config.")
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm IDs to execute.")
    parser.add_argument("--no-save", action="store_true", help="Run evaluation without writing result files.")
    args = parser.parse_args(argv)

    try:
        res = run_exp4_experiment(
            config_path=args.config,
            arm_ids=args.arms,
            save_outputs=(not args.no_save),
        )
    except (ConfigurationError, ScannerError, GeometryError) as exc:
        print(f"EXP4 FAILED: {exc}")
        return 1

    print("EXP4 COMPLETED:")
    for row in res["summary"]["comparison_table"]:
        print(
            f"  {row['arm_id']:30s} valid={row['valid_detection_rate']:.3f} "
            f"mean_iou={row['mean_iou']:.4f} acc85={row['acc_at_0.85']:.3f} "
            f"ms={row['total_pipeline_mean_ms']:.2f}"
        )
    return 0


__all__ = [
    "APPROVED_EXP4_ARM_IDS",
    "DEFAULT_EXP4_CONFIG_PATH",
    "Exp4ArmConfig",
    "Exp4Config",
    "apply_exp4_morphology",
    "load_exp4_config",
    "main",
    "run_exp4_experiment",
    "run_single_image_with_adapter",
    "save_exp4_outputs",
]


if __name__ == "__main__":
    raise SystemExit(main())
