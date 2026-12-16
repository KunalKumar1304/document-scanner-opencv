"""Phase 11 — Exp5 Enhancement & Thresholding Sensitivity Runner and Local Adapters.

Evaluates 28 controlled configurations cleanly across two distinct tracks while
keeping ``src/``, ``app/``, ``config.yaml``, ``archives/``, and Phase 5 weights untouched:

- Track A (22 arms): Post-warp Phase 7 Enhancement & Thresholding across:
  1. 56 GT-warped standard Personal Dataset pages (using one fixed reference
     Otsu paper mask derived per original unenhanced warped page).
  2. 60 direct unwarped SmartDoc-QA stress frames streamed read-only from ZIP
     (retaining Q75 uniformity strictly as a separate unwarped proxy).
- Track B (6 arms): Pre-detection working-frame (<= 1080 px) CLAHE & Shadow
  Correction probe on the frozen 60-image Personal Dataset via local preprocessing
  adapter ``preprocess_frame_with_conditioning()`` (strictly after resizing and
  before border padding, grayscale, Gaussian blur, and Canny).
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Mapping, Sequence
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.detection.corners import map_working_corners_to_full_res  # noqa: E402
from src.detection.scoring import detect_document as run_document_detection  # noqa: E402
from src.edge_detection.canny import detect_canny_edges  # noqa: E402
from src.enhancement.filters import (  # noqa: E402
    _to_grayscale_u8,
    apply_adaptive_gaussian,
    apply_clahe,
    apply_grayscale,
    apply_original,
    apply_otsu_threshold,
)
from src.enhancement.postprocess import (  # noqa: E402
    apply_shadow_correction,
    despeckle_binary,
)
from src.morphology.operations import bridge_edge_gaps  # noqa: E402
from src.preprocessing.loader import load_image, validate_image_array  # noqa: E402
from src.preprocessing.transform import (  # noqa: E402
    apply_bilateral_filter,
    apply_border_padding,
    apply_gaussian_blur,
    resize_to_longest_edge,
    to_grayscale,
)
from src.scanner.evaluator import (  # noqa: E402
    DEFAULT_CONFIDENCE_BINS,
    DEFAULT_IOU_THRESHOLDS,
    DEFAULT_STRATIFICATION_FIELDS,
    STAGE_TIMING_KEYS,
    SampleEvaluationResult,
    _verify_frozen_manifest,
    aggregate_by_condition,
    aggregate_clipped_metrics,
    aggregate_standard_metrics,
    build_metric_definitions,
    evaluate_detection_sample,
)
from src.transformation.perspective import warp_perspective  # noqa: E402
from src.utils.config import get_config_value, load_config, validate_config  # noqa: E402
from src.utils.environment import inspect_environment  # noqa: E402
from src.utils.exceptions import (  # noqa: E402
    ConfigurationError,
    GeometryError,
    InvalidImageError,
    ScannerError,
)
from src.utils.paths import get_project_root  # noqa: E402
from src.utils.types import (  # noqa: E402
    DetectionResult,
    EnhancementResult,
    ImageMetadata,
    PipelineArtifacts,
    PreprocessedFrame,
)


DEFAULT_EXP5_CONFIG_PATH = _PROJECT_ROOT / "experiments" / "configs" / "exp5_thresholding.yaml"

APPROVED_TRACK_A_ARM_IDS: tuple[str, ...] = (
    "enh_original",
    "enh_grayscale",
    "enh_clahe_c2_g8",
    "enh_clahe_c4_g8",
    "enh_clahe_c1_g8",
    "enh_clahe_c2_g16",
    "enh_adap_dyn_c10",
    "enh_adap_dyn_c5",
    "enh_adap_dyn_c15",
    "enh_adap_fix15_c10",
    "enh_adap_fix51_c10",
    "enh_otsu_raw",
    "enh_otsu_blur_k3",
    "enh_otsu_blur_k5",
    "enh_shadow_d7_m21",
    "enh_shadow_d15_m31",
    "enh_shadow_d3_m11",
    "enh_shadow_adap",
    "enh_shadow_otsu",
    "enh_shadow_clahe",
    "enh_clahe_adap",
    "enh_adap_despeckle",
)

APPROVED_TRACK_B_ARM_IDS: tuple[str, ...] = (
    "det_native_baseline",
    "det_exp3_otsu_k3_ref",
    "det_pre_clahe_native",
    "det_pre_clahe_otsu_k3",
    "det_pre_shadow_native",
    "det_pre_shadow_otsu_k3",
)

EXP5_TRACK_B_TIMING_KEYS: tuple[str, ...] = (
    "image_loading",
    "pre_conditioning",
    *STAGE_TIMING_KEYS[1:],
)

_ALLOWED_STEP_OPS: frozenset[str] = frozenset(
    {
        "original",
        "grayscale",
        "clahe",
        "adaptive_gaussian",
        "otsu",
        "gaussian_blur",
        "shadow_correction",
        "despeckle",
    }
)
_ALLOWED_TRACK_B_COND_TYPES: frozenset[str] = frozenset({"none", "clahe", "shadow_correction"})
_ALLOWED_TRACK_B_BLUR_KEYS: frozenset[str] = frozenset({"ksize", "sigma_x", "sigma_y"})
_ALLOWED_TRACK_B_CANNY_KEYS: frozenset[str] = frozenset(
    {"mode", "multi_channel_fusion", "aperture_size", "l2_gradient"}
)
_VALID_PADDING_MODES: frozenset[str] = frozenset({"constant", "replicate"})
_REF_MASK_DIAG_PRECEDENCE: tuple[str, ...] = (
    "ref_bg_mask_flat_source",
    "ref_bg_mask_empty",
    "ref_bg_mask_too_small",
    "degenerate_dark_background",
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


def _summarize_numeric(values: Sequence[float]) -> dict[str, Any]:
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


@dataclass(frozen=True, slots=True)
class Exp5TrackAArmConfig:
    """Validated Track A post-warp enhancement/thresholding arm."""

    arm_id: str
    group: str
    label: str
    mode: str
    is_binary: bool
    steps: tuple[dict[str, Any], ...]

    def effective_signature(self) -> tuple[Any, ...]:
        norm_steps: list[tuple[tuple[str, Any], ...]] = []
        for st in self.steps:
            items = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in st.items()))
            norm_steps.append(items)
        return (bool(self.is_binary), tuple(norm_steps))

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "group": self.group,
            "label": self.label,
            "mode": self.mode,
            "is_binary": self.is_binary,
            "steps": copy.deepcopy(list(self.steps)),
        }


@dataclass(frozen=True, slots=True)
class Exp5TrackBArmConfig:
    """Validated Track B working-resolution pre-detection conditioning arm."""

    arm_id: str
    group: str
    label: str
    conditioning: dict[str, Any]
    is_baseline: bool = False
    is_exp3_reference: bool = False
    gaussian_blur: dict[str, Any] = field(default_factory=dict)
    canny: dict[str, Any] = field(default_factory=dict)

    def build_pipeline_config(self, base_cfg: dict[str, Any]) -> dict[str, Any]:
        cfg = copy.deepcopy(base_cfg)
        if self.gaussian_blur:
            cfg["preprocessing"]["gaussian_blur"].update(copy.deepcopy(self.gaussian_blur))
        if self.canny:
            cfg["edge_detection"]["canny"].update(copy.deepcopy(self.canny))
        validate_config(cfg)
        return cfg

    def effective_signature(self, base_cfg: dict[str, Any]) -> tuple[Any, ...]:
        merged = self.build_pipeline_config(base_cfg)
        blur = merged["preprocessing"]["gaussian_blur"]
        canny = merged["edge_detection"]["canny"]
        cond_sig = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in self.conditioning.items()))
        return (
            cond_sig,
            tuple(int(x) for x in blur["ksize"]),
            float(blur.get("sigma_x", 0.0)),
            float(blur.get("sigma_y", 0.0)),
            str(canny["mode"]),
            bool(canny.get("multi_channel_fusion", True)),
            int(canny.get("aperture_size", 3)),
            bool(canny.get("l2_gradient", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "group": self.group,
            "label": self.label,
            "is_baseline": self.is_baseline,
            "is_exp3_reference": self.is_exp3_reference,
            "conditioning": copy.deepcopy(self.conditioning),
            "gaussian_blur": copy.deepcopy(self.gaussian_blur),
            "canny": copy.deepcopy(self.canny),
        }


@dataclass(frozen=True, slots=True)
class Exp5Config:
    """Complete Exp5 YAML configuration."""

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
    smartdoc_qa_zip: str
    smartdoc_qa_sample_count: int
    smartdoc_qa_max_member_bytes: int
    smartdoc_qa_max_pixels: int
    defer_external_x3: bool
    metrics_dir: str
    plot_path: str
    comparisons_dir: str
    iou_thresholds: tuple[float, ...]
    confidence_bins: tuple[float, ...]
    stratification_fields: tuple[str, ...]
    track_a_continuous_baseline_id: str
    track_a_binary_baseline_id: str
    track_b_baseline_id: str
    track_b_exp3_reference_id: str
    historical_references: dict[str, Any]
    track_a_arms: tuple[Exp5TrackAArmConfig, ...]
    track_b_arms: tuple[Exp5TrackBArmConfig, ...]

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
            "smartdoc_qa_zip": self.smartdoc_qa_zip,
            "smartdoc_qa_sample_count": self.smartdoc_qa_sample_count,
            "smartdoc_qa_max_member_bytes": self.smartdoc_qa_max_member_bytes,
            "smartdoc_qa_max_pixels": self.smartdoc_qa_max_pixels,
            "defer_external_x3": self.defer_external_x3,
            "metrics_dir": self.metrics_dir,
            "plot_path": self.plot_path,
            "comparisons_dir": self.comparisons_dir,
            "iou_thresholds": list(self.iou_thresholds),
            "confidence_bins": list(self.confidence_bins),
            "stratification_fields": list(self.stratification_fields),
            "track_a_continuous_baseline_id": self.track_a_continuous_baseline_id,
            "track_a_binary_baseline_id": self.track_a_binary_baseline_id,
            "track_b_baseline_id": self.track_b_baseline_id,
            "track_b_exp3_reference_id": self.track_b_exp3_reference_id,
            "historical_references": copy.deepcopy(self.historical_references),
            "track_a_arms": [a.to_dict() for a in self.track_a_arms],
            "track_b_arms": [a.to_dict() for a in self.track_b_arms],
        }


def _validate_shadow_params(step: Mapping[str, Any], *, ctx: str) -> dict[str, Any]:
    dil = step.get("dilation_kernel_size", 7)
    med = step.get("median_blur_ksize", 21)
    if not _is_int(dil) or dil < 1 or dil % 2 == 0:
        raise ConfigurationError(f"{ctx} dilation_kernel_size must be an odd int >= 1, got {dil!r}.")
    if not _is_int(med) or med < 3 or med % 2 == 0:
        raise ConfigurationError(f"{ctx} median_blur_ksize must be an odd int >= 3, got {med!r}.")
    return {"dilation_kernel_size": int(dil), "median_blur_ksize": int(med)}


def _validate_clahe_params(step: Mapping[str, Any], *, ctx: str) -> dict[str, Any]:
    clip = step.get("clip_limit", 2.0)
    grid = step.get("tile_grid_size", [8, 8])
    preserve = step.get("preserve_color", True)
    if not _is_real(clip) or float(clip) <= 0.0 or float(clip) > 100.0:
        raise ConfigurationError(f"{ctx} clip_limit must be in (0, 100], got {clip!r}.")
    if not isinstance(grid, (list, tuple)) or len(grid) != 2 or not _is_int(grid[0]) or not _is_int(grid[1]) or grid[0] < 1 or grid[1] < 1:
        raise ConfigurationError(f"{ctx} tile_grid_size must be 2 ints >= 1, got {grid!r}.")
    if not isinstance(preserve, bool):
        raise ConfigurationError(f"{ctx} preserve_color must be boolean, got {preserve!r}.")
    return {"clip_limit": float(clip), "tile_grid_size": [int(grid[0]), int(grid[1])], "preserve_color": preserve}


def _validate_track_a_step(raw_step: Any, *, arm_id: str, idx: int) -> dict[str, Any]:
    if not isinstance(raw_step, Mapping):
        raise ConfigurationError(f"Exp5 Track A arm {arm_id!r} step {idx} must be a mapping.")
    op = str(raw_step.get("op", "")).strip()
    if op == "brightness_contrast":
        raise ConfigurationError(f"Exp5 Track A arm {arm_id!r} cannot include excluded op 'brightness_contrast'.")
    if op not in _ALLOWED_STEP_OPS:
        raise ConfigurationError(f"Exp5 Track A arm {arm_id!r} invalid op={op!r}; allowed={sorted(_ALLOWED_STEP_OPS)}.")

    ctx = f"Exp5 Track A arm {arm_id!r} step[{idx}]({op})"
    if op in {"original", "grayscale"}:
        extra = set(raw_step.keys()) - {"op"}
        if extra:
            raise ConfigurationError(f"{ctx} unexpected keys: {sorted(extra)}.")
        return {"op": op}
    if op == "clahe":
        extra = set(raw_step.keys()) - {"op", "clip_limit", "tile_grid_size", "preserve_color"}
        if extra:
            raise ConfigurationError(f"{ctx} unexpected keys: {sorted(extra)}.")
        return {"op": "clahe", **_validate_clahe_params(raw_step, ctx=ctx)}
    if op == "shadow_correction":
        extra = set(raw_step.keys()) - {"op", "dilation_kernel_size", "median_blur_ksize"}
        if extra:
            raise ConfigurationError(f"{ctx} unexpected keys: {sorted(extra)}.")
        return {"op": "shadow_correction", **_validate_shadow_params(raw_step, ctx=ctx)}
    if op == "gaussian_blur":
        ksize = raw_step.get("ksize", [3, 3])
        if not isinstance(ksize, (list, tuple)) or len(ksize) != 2 or not _is_int(ksize[0]) or not _is_int(ksize[1]) or ksize[0] < 1 or ksize[1] < 1 or ksize[0] % 2 == 0 or ksize[1] % 2 == 0:
            raise ConfigurationError(f"{ctx} ksize must be positive odd ints, got {ksize!r}.")
        sx = raw_step.get("sigma_x", 0.0)
        sy = raw_step.get("sigma_y", 0.0)
        if not _is_real(sx) or float(sx) < 0.0 or not _is_real(sy) or float(sy) < 0.0:
            raise ConfigurationError(f"{ctx} sigma_x/sigma_y must be >= 0.")
        return {"op": "gaussian_blur", "ksize": [int(ksize[0]), int(ksize[1])], "sigma_x": float(sx), "sigma_y": float(sy)}
    if op == "otsu":
        ttype = str(raw_step.get("thresh_type", "THRESH_BINARY"))
        if ttype != "THRESH_BINARY":
            raise ConfigurationError(f"{ctx} Exp5 binary polarity requires thresh_type='THRESH_BINARY', got {ttype!r}.")
        return {"op": "otsu", "thresh_type": ttype}
    if op == "adaptive_gaussian":
        bmode = str(raw_step.get("block_size_mode", "dynamic"))
        if bmode not in {"dynamic", "fixed"}:
            raise ConfigurationError(f"{ctx} block_size_mode must be 'dynamic' or 'fixed', got {bmode!r}.")
        c_val = raw_step.get("c_constant", 10.0)
        if not _is_real(c_val) or not (-255.0 <= float(c_val) <= 255.0):
            raise ConfigurationError(f"{ctx} c_constant out of range [-255, 255]: {c_val!r}.")
        meth = str(raw_step.get("adaptive_method", "ADAPTIVE_THRESH_GAUSSIAN_C"))
        if meth not in {"ADAPTIVE_THRESH_GAUSSIAN_C", "ADAPTIVE_THRESH_MEAN_C"}:
            raise ConfigurationError(f"{ctx} invalid adaptive_method={meth!r}.")
        ttype = str(raw_step.get("threshold_type", "THRESH_BINARY"))
        if ttype != "THRESH_BINARY":
            raise ConfigurationError(f"{ctx} Exp5 binary polarity requires threshold_type='THRESH_BINARY', got {ttype!r}.")
        out: dict[str, Any] = {
            "op": "adaptive_gaussian",
            "block_size_mode": bmode,
            "c_constant": float(c_val),
            "adaptive_method": meth,
            "threshold_type": ttype,
        }
        if bmode == "fixed":
            bs = raw_step.get("block_size", 11)
            if not _is_int(bs) or bs < 3 or bs % 2 == 0:
                raise ConfigurationError(f"{ctx} fixed block_size must be odd int >= 3, got {bs!r}.")
            out["block_size"] = int(bs)
        else:
            ratio = raw_step.get("block_size_ratio", 0.025)
            mn = raw_step.get("min_block_size", 11)
            mx = raw_step.get("max_block_size", 101)
            if not _is_real(ratio) or not (0.0 < float(ratio) < 1.0):
                raise ConfigurationError(f"{ctx} block_size_ratio must be in (0, 1), got {ratio!r}.")
            if not _is_int(mn) or mn < 3 or mn % 2 == 0 or not _is_int(mx) or mx < 3 or mx % 2 == 0 or mn > mx:
                raise ConfigurationError(f"{ctx} invalid dynamic min/max_block_size ({mn!r}, {mx!r}).")
            out["block_size_ratio"] = float(ratio)
            out["min_block_size"] = int(mn)
            out["max_block_size"] = int(mx)
        return out
    # despeckle
    area = raw_step.get("min_speckle_area", 4)
    if not _is_int(area) or area < 1:
        raise ConfigurationError(f"{ctx} min_speckle_area must be int >= 1, got {area!r}.")
    return {"op": "despeckle", "min_speckle_area": int(area)}


def _validate_track_a_arm(raw: Any) -> Exp5TrackAArmConfig:
    if not isinstance(raw, Mapping):
        raise ConfigurationError("Track A arm entry must be a mapping.")
    arm_id = str(raw.get("arm_id", "")).strip()
    if not arm_id:
        raise ConfigurationError("Track A arm missing non-empty 'arm_id'.")
    group = str(raw.get("group", "")).strip()
    label = str(raw.get("label", arm_id)).strip()
    mode = str(raw.get("mode", "")).strip()
    is_binary = raw.get("is_binary")
    if not group or not mode or not isinstance(is_binary, bool):
        raise ConfigurationError(f"Track A arm {arm_id!r} requires group, mode, and boolean is_binary.")
    allowed_keys = {"arm_id", "group", "label", "mode", "is_binary", "steps"}
    extra = set(raw.keys()) - allowed_keys
    if extra:
        raise ConfigurationError(f"Track A arm {arm_id!r} unexpected keys: {sorted(extra)}.")

    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)) or not raw_steps:
        raise ConfigurationError(f"Track A arm {arm_id!r} requires non-empty steps list.")
    steps = tuple(_validate_track_a_step(st, arm_id=arm_id, idx=i) for i, st in enumerate(raw_steps))
    has_binary_op = any(st["op"] in {"adaptive_gaussian", "otsu", "despeckle"} for st in steps)
    if is_binary != has_binary_op:
        raise ConfigurationError(f"Track A arm {arm_id!r} is_binary={is_binary} mismatches step ops {[s['op'] for s in steps]}.")
    return Exp5TrackAArmConfig(arm_id=arm_id, group=group, label=label, mode=mode, is_binary=is_binary, steps=steps)


def _validate_track_b_arm(raw: Any, *, base_pipeline_cfg: dict[str, Any]) -> Exp5TrackBArmConfig:
    if not isinstance(raw, Mapping):
        raise ConfigurationError("Track B arm entry must be a mapping.")
    arm_id = str(raw.get("arm_id", "")).strip()
    if not arm_id:
        raise ConfigurationError("Track B arm missing non-empty 'arm_id'.")
    allowed = {"arm_id", "group", "label", "is_baseline", "is_exp3_reference", "conditioning", "gaussian_blur", "canny"}
    extra = set(raw.keys()) - allowed
    if extra:
        raise ConfigurationError(f"Track B arm {arm_id!r} disallowed keys {sorted(extra)}.")
    group = str(raw.get("group", "")).strip()
    label = str(raw.get("label", arm_id)).strip()

    raw_cond = raw.get("conditioning")
    if not isinstance(raw_cond, Mapping):
        raise ConfigurationError(f"Track B arm {arm_id!r} requires a 'conditioning' mapping.")
    ctype = str(raw_cond.get("type", "")).strip()
    if ctype not in _ALLOWED_TRACK_B_COND_TYPES:
        raise ConfigurationError(
            f"Track B arm {arm_id!r} conditioning.type must be one of {sorted(_ALLOWED_TRACK_B_COND_TYPES)}, got {ctype!r}."
        )
    if ctype == "none":
        cond = {"type": "none"}
    elif ctype == "clahe":
        cond = {"type": "clahe", **_validate_clahe_params(raw_cond, ctx=f"Track B {arm_id}")}
    else:
        cond = {"type": "shadow_correction", **_validate_shadow_params(raw_cond, ctx=f"Track B {arm_id}")}

    blur_dict: dict[str, Any] = {}
    if raw.get("gaussian_blur") is not None:
        rb = raw["gaussian_blur"]
        if not isinstance(rb, Mapping) or (set(rb.keys()) - _ALLOWED_TRACK_B_BLUR_KEYS):
            raise ConfigurationError(f"Track B arm {arm_id!r} invalid gaussian_blur keys.")
        blur_dict = copy.deepcopy(dict(rb))

    canny_dict: dict[str, Any] = {}
    if raw.get("canny") is not None:
        rc = raw["canny"]
        if not isinstance(rc, Mapping) or (set(rc.keys()) - _ALLOWED_TRACK_B_CANNY_KEYS):
            raise ConfigurationError(f"Track B arm {arm_id!r} invalid canny keys (canny.sigma belongs to Exp2).")
        canny_dict = copy.deepcopy(dict(rc))

    arm = Exp5TrackBArmConfig(
        arm_id=arm_id,
        group=group,
        label=label,
        conditioning=cond,
        is_baseline=bool(raw.get("is_baseline", False)),
        is_exp3_reference=bool(raw.get("is_exp3_reference", False)),
        gaussian_blur=blur_dict,
        canny=canny_dict,
    )
    arm.build_pipeline_config(base_pipeline_cfg)
    return arm


def load_exp5_config(config_path: Path | str = DEFAULT_EXP5_CONFIG_PATH) -> Exp5Config:
    """Load and strictly validate the 28-arm Exp5 configuration."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigurationError(f"Exp5 config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in Exp5 config {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"Exp5 config {path} must define a YAML mapping.")

    ds = raw.get("dataset", {})
    out = raw.get("output", {})
    ev = raw.get("evaluator", {})
    if not isinstance(ds, Mapping) or not isinstance(out, Mapping) or not isinstance(ev, Mapping):
        raise ConfigurationError("Exp5 config 'dataset', 'output', and 'evaluator' must be mappings.")

    coord_mode = str(ds.get("coordinate_mode", "origin"))
    if coord_mode not in {"origin", "pixel_center"}:
        raise ConfigurationError(f"Invalid coordinate_mode={coord_mode!r}.")
    max_mb = ds.get("max_upload_size_mb", 100.0)
    if not _is_real(max_mb) or float(max_mb) <= 0.0:
        raise ConfigurationError(f"max_upload_size_mb must be > 0, got {max_mb!r}.")
    bounds_tol = ds.get("bounds_tolerance_px", 1.0)
    if not _is_real(bounds_tol) or float(bounds_tol) < 0.0:
        raise ConfigurationError(f"bounds_tolerance_px must be >= 0, got {bounds_tol!r}.")
    sd_count = ds.get("smartdoc_qa_sample_count", 60)
    sd_bytes = ds.get("smartdoc_qa_max_member_bytes", 33554432)
    sd_pix = ds.get("smartdoc_qa_max_pixels", 80000000)
    if not _is_int(sd_count) or sd_count < 0 or not _is_int(sd_bytes) or sd_bytes < 1024 or not _is_int(sd_pix) or sd_pix < 1000:
        raise ConfigurationError("Invalid SmartDoc-QA resource limits in Exp5 config.")

    thresholds = ev.get("iou_thresholds", list(DEFAULT_IOU_THRESHOLDS))
    bins = ev.get("confidence_bins", list(DEFAULT_CONFIDENCE_BINS))
    strat_fields = ev.get("stratification_fields", list(DEFAULT_STRATIFICATION_FIELDS))
    if not isinstance(thresholds, Sequence) or isinstance(thresholds, (str, bytes)) or not thresholds:
        raise ConfigurationError("evaluator.iou_thresholds must be non-empty.")
    if not isinstance(bins, Sequence) or isinstance(bins, (str, bytes)) or len(bins) < 2:
        raise ConfigurationError("evaluator.confidence_bins must contain >= 2 edges.")

    raw_a = raw.get("track_a_arms", [])
    raw_b = raw.get("track_b_arms", [])
    if not isinstance(raw_a, Sequence) or isinstance(raw_a, (str, bytes)) or not raw_a:
        raise ConfigurationError("Exp5 config 'track_a_arms' must be a non-empty list.")
    if not isinstance(raw_b, Sequence) or isinstance(raw_b, (str, bytes)) or not raw_b:
        raise ConfigurationError("Exp5 config 'track_b_arms' must be a non-empty list.")

    seen_ids: set[str] = set()
    parsed_a: list[Exp5TrackAArmConfig] = []
    sigs_a: dict[tuple[Any, ...], str] = {}
    for entry in raw_a:
        arm = _validate_track_a_arm(entry)
        if arm.arm_id in seen_ids:
            raise ConfigurationError(f"Duplicate arm_id in Exp5 config: {arm.arm_id!r}.")
        sig = arm.effective_signature()
        if sig in sigs_a:
            raise ConfigurationError(f"Duplicate effective Track A config between {sigs_a[sig]!r} and {arm.arm_id!r}.")
        seen_ids.add(arm.arm_id)
        sigs_a[sig] = arm.arm_id
        parsed_a.append(arm)

    base_pipeline_cfg = load_config(validate=True)
    parsed_b: list[Exp5TrackBArmConfig] = []
    sigs_b: dict[tuple[Any, ...], str] = {}
    for entry in raw_b:
        arm = _validate_track_b_arm(entry, base_pipeline_cfg=base_pipeline_cfg)
        if arm.arm_id in seen_ids:
            raise ConfigurationError(f"Duplicate arm_id in Exp5 config: {arm.arm_id!r}.")
        sig = arm.effective_signature(base_pipeline_cfg)
        if sig in sigs_b:
            raise ConfigurationError(f"Duplicate effective Track B config between {sigs_b[sig]!r} and {arm.arm_id!r}.")
        seen_ids.add(arm.arm_id)
        sigs_b[sig] = arm.arm_id
        parsed_b.append(arm)

    a_ids = {a.arm_id for a in parsed_a}
    b_ids = {b.arm_id for b in parsed_b}
    cont_base = str(raw.get("track_a_continuous_baseline_id", "enh_original")).strip()
    bin_base = str(raw.get("track_a_binary_baseline_id", "enh_adap_dyn_c10")).strip()
    tb_base = str(raw.get("track_b_baseline_id", "det_native_baseline")).strip()
    tb_ref = str(raw.get("track_b_exp3_reference_id", "det_exp3_otsu_k3_ref")).strip()
    if cont_base not in a_ids or bin_base not in a_ids:
        raise ConfigurationError("track_a baseline IDs must exist in track_a_arms.")
    if tb_base not in b_ids or tb_ref not in b_ids:
        raise ConfigurationError("track_b reference IDs must exist in track_b_arms.")

    return Exp5Config(
        experiment_id=str(raw.get("experiment_id", "exp5_thresholding")),
        objective=str(raw.get("objective", "")).strip(),
        independent_variable=str(raw.get("independent_variable", "exp5_arm")).strip(),
        controlled_variables=tuple(str(v) for v in raw.get("controlled_variables", [])),
        manifest_path=str(ds.get("manifest_path", "results/metrics/personal_dataset_manifest.json")),
        verify_manifest=bool(ds.get("verify_manifest", True)),
        expected_dataset_version=str(ds.get("expected_dataset_version", "1.0.0")),
        max_upload_size_mb=float(max_mb),
        coordinate_mode=coord_mode,
        bounds_tolerance_px=float(bounds_tol),
        smartdoc_qa_zip=str(ds.get("smartdoc_qa_zip", "archives/Dataset SmartDoc-QA.zip")),
        smartdoc_qa_sample_count=int(sd_count),
        smartdoc_qa_max_member_bytes=int(sd_bytes),
        smartdoc_qa_max_pixels=int(sd_pix),
        defer_external_x3=bool(ds.get("defer_external_x3", True)),
        metrics_dir=str(out.get("metrics_dir", "results/metrics/exp5")),
        plot_path=str(out.get("plot_path", "results/plots/exp5_enhancement_sensitivity.png")),
        comparisons_dir=str(out.get("comparisons_dir", "results/comparisons/exp5_enhancements")),
        iou_thresholds=tuple(float(t) for t in thresholds),
        confidence_bins=tuple(float(b) for b in bins),
        stratification_fields=tuple(str(f) for f in strat_fields),
        track_a_continuous_baseline_id=cont_base,
        track_a_binary_baseline_id=bin_base,
        track_b_baseline_id=tb_base,
        track_b_exp3_reference_id=tb_ref,
        historical_references=copy.deepcopy(dict(raw.get("historical_references", {}) or {})),
        track_a_arms=tuple(parsed_a),
        track_b_arms=tuple(parsed_b),
    )


def run_shadow_correction_guarded(
    image: np.ndarray,
    *,
    dilation_kernel_size: int,
    median_blur_ksize: int,
    config: dict[str, Any] | None = None,
) -> tuple[EnhancementResult | None, dict[str, Any]]:
    """Validate shadow kernels against image dimensions without silent clamping."""
    if not isinstance(image, np.ndarray) or image.ndim < 2 or image.size == 0 or image.dtype != np.uint8:
        raise InvalidImageError("shadow_correction requires a non-empty uint8 2D or 3-channel image.")
    if not _is_int(dilation_kernel_size) or dilation_kernel_size < 1 or dilation_kernel_size % 2 == 0:
        raise ConfigurationError(f"dilation_kernel_size must be odd int >= 1, got {dilation_kernel_size!r}.")
    if not _is_int(median_blur_ksize) or median_blur_ksize < 3 or median_blur_ksize % 2 == 0:
        raise ConfigurationError(f"median_blur_ksize must be odd int >= 3, got {median_blur_ksize!r}.")

    h, w = int(image.shape[0]), int(image.shape[1])
    min_dim = min(h, w)
    req_dil = int(dilation_kernel_size)
    req_med = int(median_blur_ksize)

    if min_dim < 3 or max(req_dil, req_med) > min_dim:
        reason = (
            f"min_dim={min_dim} < 3"
            if min_dim < 3
            else f"max(dilation={req_dil}, median={req_med})={max(req_dil, req_med)} > min_dim={min_dim}"
        )
        return None, {
            "status": "skipped_unsupported_kernel_for_image_dims",
            "requested_dilation_kernel_size": req_dil,
            "requested_median_blur_ksize": req_med,
            "effective_dilation_kernel_size": None,
            "effective_median_blur_ksize": None,
            "image_shape": [h, w],
            "reason": reason,
        }

    res = apply_shadow_correction(
        image,
        dilation_kernel_size=req_dil,
        median_blur_ksize=req_med,
        config=config,
        artifacts=None,
    )
    return res, {
        "status": "executed",
        "requested_dilation_kernel_size": req_dil,
        "requested_median_blur_ksize": req_med,
        "effective_dilation_kernel_size": int(res.parameters["dilation_kernel_size"]),
        "effective_median_blur_ksize": int(res.parameters["median_blur_ksize"]),
        "image_shape": [h, w],
        "reason": None,
    }


def preprocess_frame_with_conditioning(
    full_res_bgr: np.ndarray,
    metadata: ImageMetadata,
    *,
    config: dict[str, Any] | None = None,
    conditioning: Mapping[str, Any] | None = None,
    upscale: bool = False,
) -> tuple[PreprocessedFrame, float | None, dict[str, Any]]:
    """Experiment-local preprocessing adapter inserting conditioning cleanly post-resize."""
    cfg = copy.deepcopy(config) if config is not None else load_config(validate=True)
    resize_mode = get_config_value(cfg, "preprocessing.resize_mode", "longest_edge")
    if resize_mode != "longest_edge":
        raise ConfigurationError(f"Unsupported preprocessing.resize_mode={resize_mode!r}.")
    preserve_aspect = get_config_value(cfg, "preprocessing.preserve_aspect_ratio", True)
    if preserve_aspect is not True:
        raise ConfigurationError("preprocessing.preserve_aspect_ratio must be True.")
    min_dim = get_config_value(cfg, "preprocessing.min_image_dimension", 64)
    if not _is_int(min_dim) or min_dim < 16:
        raise ConfigurationError(f"preprocessing.min_image_dimension must be >= 16, got {min_dim!r}.")
    eff_max_dim = get_config_value(cfg, "preprocessing.max_dimension", 1080)
    if not _is_int(eff_max_dim) or eff_max_dim < min_dim:
        raise ConfigurationError(f"preprocessing.max_dimension ({eff_max_dim!r}) < min_dim ({min_dim}).")
    eff_pad_px = get_config_value(cfg, "preprocessing.border_padding_px", 16)
    if not _is_int(eff_pad_px) or eff_pad_px < 0:
        raise ConfigurationError(f"preprocessing.border_padding_px invalid: {eff_pad_px!r}.")
    eff_pad_mode = get_config_value(cfg, "preprocessing.border_padding_mode", "constant")
    if not isinstance(eff_pad_mode, str) or eff_pad_mode not in _VALID_PADDING_MODES:
        raise ConfigurationError(f"preprocessing.border_padding_mode invalid: {eff_pad_mode!r}.")
    color_conversion = get_config_value(cfg, "preprocessing.color_conversion", "BGR2GRAY")
    if color_conversion != "BGR2GRAY":
        raise ConfigurationError(f"Unsupported preprocessing.color_conversion={color_conversion!r}.")

    validate_image_array(full_res_bgr, min_image_dimension=min_dim, require_color=True)
    h_full, w_full = int(full_res_bgr.shape[0]), int(full_res_bgr.shape[1])
    if not isinstance(metadata, ImageMetadata) or metadata.width != w_full or metadata.height != h_full:
        raise InvalidImageError("Metadata dimensions mismatch full_res_bgr.")
    if metadata.channels != 3 or metadata.color_mode != "BGR":
        raise InvalidImageError("Expected 3-channel BGR ImageMetadata.")

    retained_full_res = np.array(full_res_bgr, dtype=np.uint8, copy=True, order="C")
    retained_full_res.setflags(write=False)

    longest = max(h_full, w_full)
    if longest == eff_max_dim or (longest < eff_max_dim and not upscale):
        working_unconditioned = retained_full_res
        scale_x = 1.0
        scale_y = 1.0
    else:
        working_unconditioned, scale_x, scale_y = resize_to_longest_edge(
            retained_full_res, eff_max_dim, upscale=upscale
        )

    cond_type = str((conditioning or {}).get("type", "none")).strip()
    if cond_type not in _ALLOWED_TRACK_B_COND_TYPES:
        raise ConfigurationError(f"Unsupported Track B conditioning type={cond_type!r}.")

    pre_cond_ms: float | None = None
    cond_diag: dict[str, Any] = {"type": cond_type, "status": "none", "working_shape": [int(working_unconditioned.shape[0]), int(working_unconditioned.shape[1])]}
    if cond_type == "none":
        working_bgr = (
            working_unconditioned.view()
            if (working_unconditioned is retained_full_res)
            else working_unconditioned
        )
        working_bgr.setflags(write=False)
    elif cond_type == "clahe":
        t_c0 = time.perf_counter()
        c_res = apply_clahe(
            working_unconditioned,
            clip_limit=float(conditioning["clip_limit"]),
            tile_grid_size=list(conditioning["tile_grid_size"]),
            preserve_color=bool(conditioning.get("preserve_color", True)),
            config=cfg,
            artifacts=None,
        )
        pre_cond_ms = (time.perf_counter() - t_c0) * 1000.0
        working_bgr = np.array(c_res.image, dtype=np.uint8, copy=True, order="C")
        working_bgr.setflags(write=False)
        cond_diag["status"] = "executed"
        cond_diag["parameters"] = c_res.parameters
    else:  # shadow_correction
        t_c0 = time.perf_counter()
        s_res, s_diag = run_shadow_correction_guarded(
            working_unconditioned,
            dilation_kernel_size=int(conditioning["dilation_kernel_size"]),
            median_blur_ksize=int(conditioning["median_blur_ksize"]),
            config=cfg,
        )
        pre_cond_ms = (time.perf_counter() - t_c0) * 1000.0
        cond_diag.update(s_diag)
        if s_res is None:
            working_bgr = np.array(working_unconditioned, dtype=np.uint8, copy=True, order="C")
        else:
            working_bgr = np.array(s_res.image, dtype=np.uint8, copy=True, order="C")
        working_bgr.setflags(write=False)

    if eff_pad_px == 0:
        padded_bgr = working_bgr.view()
    else:
        padded_bgr = apply_border_padding(working_bgr, eff_pad_px, mode=eff_pad_mode, value=0)
        padded_bgr.setflags(write=False)

    gray = to_grayscale(padded_bgr, color_conversion=color_conversion)
    bilateral_enabled = bool(get_config_value(cfg, "preprocessing.bilateral_filter.enabled", False))
    if bilateral_enabled:
        blurred = apply_bilateral_filter(
            gray,
            d=get_config_value(cfg, "preprocessing.bilateral_filter.d", 9),
            sigma_color=get_config_value(cfg, "preprocessing.bilateral_filter.sigma_color", 75.0),
            sigma_space=get_config_value(cfg, "preprocessing.bilateral_filter.sigma_space", 75.0),
        )
    else:
        blurred = apply_gaussian_blur(
            gray,
            ksize=get_config_value(cfg, "preprocessing.gaussian_blur.ksize", [5, 5]),
            sigma_x=get_config_value(cfg, "preprocessing.gaussian_blur.sigma_x", 0.0),
            sigma_y=get_config_value(cfg, "preprocessing.gaussian_blur.sigma_y", 0.0),
        )

    frame = PreprocessedFrame(
        full_res_bgr=retained_full_res,
        working_bgr=working_bgr,
        padded_bgr=padded_bgr,
        gray=gray,
        metadata=metadata,
        blurred=blurred,
        scale_x=scale_x,
        scale_y=scale_y,
        padding_px=eff_pad_px,
    )
    return frame, pre_cond_ms, cond_diag


_U8_LEVELS = np.arange(256, dtype=np.float64)


@dataclass(slots=True)
class TrackAReferenceCache:
    """Per-image original grayscale, Sobel gradient, and Laplacian invariants reused across arms."""

    shape: tuple[int, int]
    orig_gray: np.ndarray
    d0: np.ndarray
    norm0: float
    lap_orig: float


def _histogram_u8(gray: np.ndarray) -> np.ndarray:
    return np.bincount(gray.ravel(), minlength=256)


def _u8_mean_std_from_hist(counts: np.ndarray, levels: np.ndarray, total_px: int) -> tuple[float, float]:
    if total_px <= 0:
        return 0.0, 0.0
    mu = float(np.sum(levels * counts) / float(total_px))
    var = float(np.sum(((levels - mu) ** 2) * counts) / float(total_px))
    return mu, math.sqrt(max(0.0, var))


def _u8_percentile_from_cdf(cdf: np.ndarray, total_px: int, q: float) -> float:
    if total_px <= 0:
        return 0.0
    if total_px == 1:
        return float(int(np.searchsorted(cdf, 0, side="right")))
    v = (float(q) / 100.0) * float(total_px - 1)
    i0 = int(math.floor(v))
    i1 = int(math.ceil(v))
    frac = v - float(i0)
    x0 = float(int(np.searchsorted(cdf, i0, side="right")))
    if i1 == i0:
        return x0
    x1 = float(int(np.searchsorted(cdf, i1, side="right")))
    return x0 + frac * (x1 - x0)


def _sobel_centered_norm(gray: np.ndarray) -> tuple[np.ndarray, float]:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gx *= gx
    gy *= gy
    gx += gy
    del gy
    np.sqrt(gx, out=gx)
    g = gx.ravel()
    d = g - float(np.mean(g))
    del gx, g
    norm = float(np.dot(d, d))
    return d, norm


def prepare_track_a_reference_cache(orig_image: np.ndarray) -> TrackAReferenceCache:
    """Precompute original-image grayscale, Sobel, and Laplacian invariants once per Track A image."""
    orig_gray = _to_grayscale_u8(orig_image)
    d0, norm0 = _sobel_centered_norm(orig_gray)
    lap_arr = cv2.Laplacian(orig_gray, cv2.CV_64F)
    lap_orig = float(np.var(lap_arr))
    del lap_arr
    return TrackAReferenceCache(
        shape=(int(orig_gray.shape[0]), int(orig_gray.shape[1])),
        orig_gray=orig_gray,
        d0=d0,
        norm0=norm0,
        lap_orig=lap_orig,
    )


def compute_reference_document_bg_mask(orig_image: np.ndarray) -> tuple[np.ndarray | None, str | None, dict[str, Any]]:
    """Derive one fixed Otsu paper mask per original unenhanced GT-warped image.

    Mutually exclusive diagnostic precedence:
      1. ref_bg_mask_flat_source
      2. ref_bg_mask_empty
      3. ref_bg_mask_too_small
    """
    orig_gray = _to_grayscale_u8(orig_image)
    counts = _histogram_u8(orig_gray)
    _, std_orig = _u8_mean_std_from_hist(counts, _U8_LEVELS, int(orig_gray.size))
    if std_orig <= 1e-12:
        return None, "ref_bg_mask_flat_source", {"otsu_threshold": None, "bg_pixel_count": 0}

    t_otsu, otsu_bin = cv2.threshold(orig_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = np.asarray(otsu_bin == 255, dtype=bool)
    cnt = int(np.count_nonzero(mask))
    if cnt == 0:
        return None, "ref_bg_mask_empty", {"otsu_threshold": float(t_otsu), "bg_pixel_count": 0}
    if cnt < 16:
        return None, "ref_bg_mask_too_small", {"otsu_threshold": float(t_otsu), "bg_pixel_count": cnt}
    return mask, None, {"otsu_threshold": float(t_otsu), "bg_pixel_count": cnt}


def _sobel_gradient_corr(
    orig_gray: np.ndarray,
    enh_gray: np.ndarray,
    *,
    ref_cache: TrackAReferenceCache | None = None,
) -> tuple[float | None, str | None]:
    if ref_cache is not None and ref_cache.shape == (int(enh_gray.shape[0]), int(enh_gray.shape[1])):
        d0, norm0 = ref_cache.d0, ref_cache.norm0
    else:
        d0, norm0 = _sobel_centered_norm(orig_gray)
    if norm0 <= 1e-12:
        return None, "degenerate_constant_gradient"

    d1, norm1 = _sobel_centered_norm(enh_gray)
    if norm1 <= 1e-12:
        del d1
        return None, "degenerate_constant_gradient"
    corr = float(np.dot(d0, d1) / math.sqrt(norm0 * norm1))
    del d1
    corr = max(-1.0, min(1.0, corr))
    return _safe_finite(corr), None


def _otsu_separability_eta(gray: np.ndarray, *, counts: np.ndarray | None = None) -> tuple[float | None, str | None]:
    hist = (counts if counts is not None else _histogram_u8(gray)).astype(np.float64)
    total = float(np.sum(hist))
    if total <= 0.0:
        return None, "degenerate_flat_image"
    probs = hist / total
    mu_t = float(np.sum(probs * _U8_LEVELS))
    var_t = float(np.sum(probs * ((_U8_LEVELS - mu_t) ** 2)))
    if var_t <= 1e-12:
        return None, "degenerate_flat_image"
    w0 = np.cumsum(probs)
    m0 = np.cumsum(probs * _U8_LEVELS)
    valid = (w0 > 1e-12) & ((1.0 - w0) > 1e-12)
    if not bool(np.any(valid)):
        return None, "degenerate_flat_image"
    between = ((mu_t * w0[valid] - m0[valid]) ** 2) / (w0[valid] * (1.0 - w0[valid]))
    eta = float(np.max(between) / var_t)
    return _safe_finite(max(0.0, min(1.0, eta))), None


def compute_track_a_sample_metrics(
    *,
    orig_image: np.ndarray,
    enh_image: np.ndarray,
    is_binary: bool,
    ref_doc_bg_mask: np.ndarray | None,
    ref_bg_mask_diag: str | None,
    uniformity_mode: str,
    ref_cache: TrackAReferenceCache | None = None,
) -> dict[str, Any]:
    """Compute separated continuous-tone or binary metrics for Track A."""
    enh_gray = _to_grayscale_u8(enh_image)
    use_cache = ref_cache is not None and ref_cache.shape == (int(enh_gray.shape[0]), int(enh_gray.shape[1]))
    orig_gray = ref_cache.orig_gray if use_cache else _to_grayscale_u8(orig_image)
    grad_corr, grad_diag = _sobel_gradient_corr(
        orig_gray, enh_gray, ref_cache=ref_cache if use_cache else None
    )

    counts = _histogram_u8(enh_gray)
    total_px = int(enh_gray.size)

    if is_binary:
        strict_binary = bool(int(counts[0] + counts[255]) == total_px)
        ink_px = int(counts[0])
        ink_ratio = float(ink_px / float(total_px)) if total_px > 0 else 0.0
        is_blank = ink_ratio < 0.005
        is_saturated = ink_ratio > 0.60

        speckle_count = 0
        speckle_px = 0
        if strict_binary and ink_px > 0:
            fg_mask = (enh_gray == 0).view(np.uint8)
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
            del fg_mask
            if n_lbl > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                small = areas < 4
                speckle_count = int(np.count_nonzero(small))
                speckle_px = int(np.sum(areas[small]))

        mpix = float(total_px) / 1_000_000.0 if total_px > 0 else 1.0
        return {
            "metric_group": "binary",
            "strict_binary_valid": strict_binary,
            "foreground_ink_ratio": _safe_finite(ink_ratio),
            "degenerate_blank": bool(is_blank),
            "degenerate_saturated_black": bool(is_saturated),
            "speckle_component_count_lt4px": speckle_count,
            "speckle_per_megapixel": _safe_finite(float(speckle_count) / mpix),
            "speckle_pixel_fraction": _safe_finite(float(speckle_px) / float(total_px) if total_px > 0 else 0.0),
            "binary_gradient_corr_vs_original": grad_corr,
            "gradient_diagnostic": grad_diag,
        }

    # Continuous-tone group (exact O(256) uint8 histogram statistics; zero float64 image copies)
    cdf = np.cumsum(counts)
    lum_mean, lum_std = _u8_mean_std_from_hist(counts, _U8_LEVELS, total_px)
    p05 = _u8_percentile_from_cdf(cdf, total_px, 5.0)
    p95 = _u8_percentile_from_cdf(cdf, total_px, 95.0)
    dyn_range = p95 - p05
    if (p95 + p05) <= 1e-9:
        michelson: float | None = None
        michelson_diag: str | None = "degenerate_zero_signal"
    else:
        michelson = _safe_finite(dyn_range / (p95 + p05))
        michelson_diag = None

    # Strictly separated GT-document uniformity vs unwarped SmartDoc Q75 proxy
    uniformity_cv: float | None = None
    uniformity_diag: str | None = None
    if uniformity_mode == "gt_document_ref_mask":
        if ref_bg_mask_diag is not None or ref_doc_bg_mask is None:
            uniformity_diag = ref_bg_mask_diag or "ref_bg_mask_empty"
        else:
            bg_vals_u8 = enh_gray[ref_doc_bg_mask]
            if bg_vals_u8.size == 0:
                uniformity_diag = "ref_bg_mask_empty"
            else:
                bg_counts = _histogram_u8(bg_vals_u8)
                mu_bg, std_bg = _u8_mean_std_from_hist(bg_counts, _U8_LEVELS, int(bg_vals_u8.size))
                if mu_bg <= 1e-9:
                    uniformity_diag = "degenerate_dark_background"
                else:
                    uniformity_cv = _safe_finite(std_bg / mu_bg)
            del bg_vals_u8
    else:  # smartdoc_q75_proxy
        q75 = _u8_percentile_from_cdf(cdf, total_px, 75.0)
        sel = _U8_LEVELS >= q75
        bg_counts = counts[sel]
        bg_total = int(np.sum(bg_counts))
        if bg_total == 0:
            uniformity_diag = "degenerate_dark_background"
        else:
            mu_bg, std_bg = _u8_mean_std_from_hist(bg_counts, _U8_LEVELS[sel], bg_total)
            if mu_bg <= 1e-9:
                uniformity_diag = "degenerate_dark_background"
            else:
                uniformity_cv = _safe_finite(std_bg / mu_bg)

    if use_cache:
        lap_orig = ref_cache.lap_orig
    else:
        lap_orig_arr = cv2.Laplacian(orig_gray, cv2.CV_64F)
        lap_orig = float(np.var(lap_orig_arr))
        del lap_orig_arr
    lap_enh_arr = cv2.Laplacian(enh_gray, cv2.CV_64F)
    lap_enh = float(np.var(lap_enh_arr))
    del lap_enh_arr
    lap_ratio = _safe_finite(lap_enh / lap_orig) if lap_orig > 1e-9 else None

    probs = counts.astype(np.float64) / float(total_px) if total_px > 0 else np.zeros(256, dtype=np.float64)
    nz = probs[probs > 0.0]
    entropy = _safe_finite(float(-np.sum(nz * np.log2(nz))))
    otsu_eta, otsu_diag = _otsu_separability_eta(enh_gray, counts=counts)

    uniformity_key = (
        "doc_region_background_uniformity_cv"
        if uniformity_mode == "gt_document_ref_mask"
        else "smartdoc_q75_uniformity_proxy_cv"
    )
    return {
        "metric_group": "continuous",
        "luminance_mean": _safe_finite(lum_mean),
        "luminance_std": _safe_finite(lum_std),
        "dynamic_range_p95_p05": _safe_finite(dyn_range),
        "michelson_contrast": michelson,
        "michelson_diagnostic": michelson_diag,
        uniformity_key: uniformity_cv,
        "uniformity_diagnostic": uniformity_diag,
        "gradient_corr_vs_original": grad_corr,
        "gradient_diagnostic": grad_diag,
        "laplacian_variance_ratio": lap_ratio,
        "shannon_entropy_bits": entropy,
        "otsu_separability_eta": otsu_eta,
        "otsu_diagnostic": otsu_diag,
    }


def apply_track_a_arm(
    image: np.ndarray,
    *,
    arm: Exp5TrackAArmConfig,
    pipeline_config: dict[str, Any],
) -> tuple[np.ndarray | None, float, dict[str, Any]]:
    """Execute one Track A configuration step sequence cleanly on an input image."""
    t0 = time.perf_counter()
    current = np.array(image, dtype=np.uint8, copy=True, order="C")
    step_diags: list[dict[str, Any]] = []

    for step in arm.steps:
        op = step["op"]
        if op == "original":
            res = apply_original(current, artifacts=None)
            current = res.image
            step_diags.append({"op": op, "status": "executed"})
        elif op == "grayscale":
            res = apply_grayscale(current, artifacts=None)
            current = res.image
            step_diags.append({"op": op, "status": "executed"})
        elif op == "clahe":
            res = apply_clahe(
                current,
                clip_limit=float(step["clip_limit"]),
                tile_grid_size=list(step["tile_grid_size"]),
                preserve_color=bool(step["preserve_color"]),
                config=pipeline_config,
                artifacts=None,
            )
            current = res.image
            step_diags.append({"op": op, "status": "executed", "params": res.parameters})
        elif op == "shadow_correction":
            s_res, s_diag = run_shadow_correction_guarded(
                current,
                dilation_kernel_size=int(step["dilation_kernel_size"]),
                median_blur_ksize=int(step["median_blur_ksize"]),
                config=pipeline_config,
            )
            step_diags.append({"op": op, **s_diag})
            if s_res is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return None, elapsed_ms, {"status": s_diag["status"], "steps": step_diags}
            current = s_res.image
        elif op == "gaussian_blur":
            gray_in = _to_grayscale_u8(current)
            kx, ky = int(step["ksize"][0]), int(step["ksize"][1])
            blurred = cv2.GaussianBlur(
                gray_in, (kx, ky), sigmaX=float(step["sigma_x"]), sigmaY=float(step["sigma_y"])
            )
            current = np.ascontiguousarray(blurred, dtype=np.uint8)
            step_diags.append({"op": op, "status": "executed", "ksize": [kx, ky]})
        elif op == "otsu":
            res = apply_otsu_threshold(
                current, thresh_type=str(step["thresh_type"]), config=pipeline_config, artifacts=None
            )
            current = res.image
            step_diags.append({"op": op, "status": "executed", "computed_threshold": res.parameters.get("computed_threshold")})
        elif op == "adaptive_gaussian":
            res = apply_adaptive_gaussian(
                current,
                block_size_mode=str(step["block_size_mode"]),
                block_size=step.get("block_size"),
                block_size_ratio=step.get("block_size_ratio"),
                min_block_size=step.get("min_block_size"),
                max_block_size=step.get("max_block_size"),
                c_constant=float(step["c_constant"]),
                adaptive_method=str(step["adaptive_method"]),
                threshold_type=str(step["threshold_type"]),
                config=pipeline_config,
                artifacts=None,
            )
            current = res.image
            step_diags.append({"op": op, "status": "executed", "effective_block_size": res.parameters.get("block_size")})
        elif op == "despeckle":
            cleaned = despeckle_binary(
                current,
                min_speckle_area=int(step["min_speckle_area"]),
                threshold_type="THRESH_BINARY",
            )
            current = cleaned
            step_diags.append({"op": op, "status": "executed", "min_speckle_area": int(step["min_speckle_area"])})
        else:  # pragma: no cover
            raise ConfigurationError(f"Unsupported Exp5 step op={op!r}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return current, elapsed_ms, {"status": "executed", "steps": step_diags}


def _aggregate_track_a_arm(
    *,
    arm: Exp5TrackAArmConfig,
    samples_out: list[dict[str, Any]],
    uniformity_mode: str,
) -> dict[str, Any]:
    exec_samples = [s for s in samples_out if s["status"] == "executed"]
    skip_samples = [s for s in samples_out if s["status"] != "executed"]
    enh_times = [float(s["enhancement_ms"]) for s in samples_out if s.get("enhancement_ms") is not None]
    warp_times = [float(s["warp_ms"]) for s in samples_out if s.get("warp_ms") is not None]

    row: dict[str, Any] = {
        "arm_id": arm.arm_id,
        "group": arm.group,
        "label": arm.label,
        "mode": arm.mode,
        "is_binary": arm.is_binary,
        "sample_count": len(samples_out),
        "executed_count": len(exec_samples),
        "skipped_unsupported_kernel_count": len(skip_samples),
        "enhancement_mean_ms": _summarize_numeric(enh_times)["mean"],
        "enhancement_median_ms": _summarize_numeric(enh_times)["median"],
        "enhancement_p95_ms": _summarize_numeric(enh_times)["p95"],
        "warp_mean_ms": _summarize_numeric(warp_times)["mean"],
    }

    if arm.is_binary:
        ink_vals = [s["metrics"]["foreground_ink_ratio"] for s in exec_samples if s["metrics"].get("foreground_ink_ratio") is not None]
        spk_mp = [s["metrics"]["speckle_per_megapixel"] for s in exec_samples if s["metrics"].get("speckle_per_megapixel") is not None]
        g_vals = [s["metrics"]["binary_gradient_corr_vs_original"] for s in exec_samples if s["metrics"].get("binary_gradient_corr_vs_original") is not None]
        row.update(
            {
                "non_binary_failure_count": sum(1 for s in exec_samples if not s["metrics"].get("strict_binary_valid", False)),
                "mean_foreground_ink_ratio": _summarize_numeric(ink_vals)["mean"],
                "degenerate_blank_count": sum(1 for s in exec_samples if s["metrics"].get("degenerate_blank")),
                "degenerate_saturated_black_count": sum(1 for s in exec_samples if s["metrics"].get("degenerate_saturated_black")),
                "mean_speckles_per_mp": _summarize_numeric(spk_mp)["mean"],
                "median_speckles_per_mp": _summarize_numeric(spk_mp)["median"],
                "mean_binary_gradient_corr": _summarize_numeric(g_vals)["mean"],
            }
        )
    else:
        u_key = (
            "doc_region_background_uniformity_cv"
            if uniformity_mode == "gt_document_ref_mask"
            else "smartdoc_q75_uniformity_proxy_cv"
        )
        u_vals = [s["metrics"][u_key] for s in exec_samples if s["metrics"].get(u_key) is not None]
        g_vals = [s["metrics"]["gradient_corr_vs_original"] for s in exec_samples if s["metrics"].get("gradient_corr_vs_original") is not None]
        m_vals = [s["metrics"]["michelson_contrast"] for s in exec_samples if s["metrics"].get("michelson_contrast") is not None]
        l_vals = [s["metrics"]["laplacian_variance_ratio"] for s in exec_samples if s["metrics"].get("laplacian_variance_ratio") is not None]
        e_vals = [s["metrics"]["shannon_entropy_bits"] for s in exec_samples if s["metrics"].get("shannon_entropy_bits") is not None]
        o_vals = [s["metrics"]["otsu_separability_eta"] for s in exec_samples if s["metrics"].get("otsu_separability_eta") is not None]

        diag_counts = {k: 0 for k in _REF_MASK_DIAG_PRECEDENCE}
        for s in exec_samples:
            d = s["metrics"].get("uniformity_diagnostic")
            if d in diag_counts:
                diag_counts[d] += 1

        row.update(
            {
                f"mean_{u_key}": _summarize_numeric(u_vals)["mean"],
                f"median_{u_key}": _summarize_numeric(u_vals)["median"],
                "uniformity_valid_count": len(u_vals),
                "uniformity_diagnostics": diag_counts,
                "mean_michelson_contrast": _summarize_numeric(m_vals)["mean"],
                "mean_gradient_corr_vs_original": _summarize_numeric(g_vals)["mean"],
                "mean_laplacian_variance_ratio": _summarize_numeric(l_vals)["mean"],
                "mean_shannon_entropy_bits": _summarize_numeric(e_vals)["mean"],
                "mean_otsu_separability_eta": _summarize_numeric(o_vals)["mean"],
            }
        )

    return row


def run_single_track_b_image(
    full_bgr: np.ndarray,
    metadata: ImageMetadata,
    *,
    arm: Exp5TrackBArmConfig,
    arm_pipeline_cfg: dict[str, Any],
    coordinate_mode: str = "origin",
) -> tuple[DetectionResult, PipelineArtifacts, float, float | None, dict[str, Any]]:
    """Execute Phases 2-5 via local preprocessing adapter with optional working-frame conditioning."""
    if coordinate_mode not in {"origin", "pixel_center"}:
        raise ConfigurationError(f"Invalid coordinate_mode={coordinate_mode!r}.")

    artifacts = PipelineArtifacts()
    t_pipe0 = time.perf_counter()

    t_prep0 = time.perf_counter()
    frame, pre_cond_ms, cond_diag = preprocess_frame_with_conditioning(
        full_bgr,
        metadata,
        config=arm_pipeline_cfg,
        conditioning=arm.conditioning,
    )
    total_prep_elapsed_ms = (time.perf_counter() - t_prep0) * 1000.0
    pure_prep_ms = max(0.0, total_prep_elapsed_ms - (pre_cond_ms or 0.0))

    artifacts.preprocessed = frame
    artifacts.stage_timings_ms["preprocessing"] = pure_prep_ms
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

    total_pipeline_ms = (time.perf_counter() - t_pipe0) * 1000.0
    return det_res, artifacts, total_pipeline_ms, pre_cond_ms, cond_diag


def _enrich_track_b_timings(
    sample_eval: SampleEvaluationResult,
    pre_conditioning_ms: float | None,
) -> SampleEvaluationResult:
    enriched = dict(sample_eval.timings_ms)
    enriched["pre_conditioning"] = float(pre_conditioning_ms) if pre_conditioning_ms is not None else None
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


def _aggregate_track_b_timings(samples: Sequence[SampleEvaluationResult]) -> dict[str, Any]:
    total_n = len(samples)
    stages: dict[str, Any] = {}
    for key in EXP5_TRACK_B_TIMING_KEYS:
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
            stats = _summarize_numeric(vals)
            stages[key] = {
                "status": "available" if len(vals) == total_n else "partial",
                "available_count": len(vals),
                "unavailable_count": total_n - len(vals),
                **{f"{k}_ms": stats[k] for k in ("mean", "median", "std", "min", "max", "p95")},
            }
    return {"sample_count": total_n, "stages": stages}


def iter_smartdoc_qa_samples(
    zip_path: Path,
    *,
    sample_count: int,
    max_member_bytes: int,
    max_pixels: int,
    max_upload_size_mb: float,
    base_pipeline_cfg: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Yield deterministic unwarped SmartDoc-QA frames one at a time read-only."""
    if sample_count <= 0:
        return
    if not zip_path.exists():
        raise ScannerError(f"SmartDoc-QA archive not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        candidates = sorted(
            [
                zi
                for zi in zf.infolist()
                if not zi.is_dir()
                and "__MACOSX" not in zi.filename
                and Path(zi.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
            ],
            key=lambda zi: zi.filename,
        )
        if not candidates:
            raise ScannerError(f"SmartDoc-QA archive {zip_path} contains no readable image entries.")

        target_n = min(sample_count, len(candidates))
        indices: list[int] = []
        seen_idx: set[int] = set()
        for i in range(target_n):
            idx = int((i * len(candidates)) // target_n)
            while idx in seen_idx and idx + 1 < len(candidates):
                idx += 1
            seen_idx.add(idx)
            indices.append(idx)

        for rank, idx in enumerate(indices):
            zi = candidates[idx]
            if int(zi.file_size) > max_member_bytes:
                continue
            with zf.open(zi, "r") as stream:
                chunks: list[bytes] = []
                total_read = 0
                oversized = False
                while True:
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    total_read += len(chunk)
                    if total_read > max_member_bytes:
                        oversized = True
                        break
                    chunks.append(chunk)
                if oversized:
                    continue
                raw_bytes = b"".join(chunks)

            with Image.open(io.BytesIO(raw_bytes)) as im_hdr:
                pw, ph = im_hdr.size
                if int(pw) * int(ph) > max_pixels:
                    continue

            bgr, _ = load_image(
                raw_bytes,
                config=base_pipeline_cfg,
                max_upload_size_mb=max_upload_size_mb,
                exif_auto_orient=True,
            )
            del raw_bytes
            yield {
                "sample_id": f"smartdoc_{rank + 1:04d}",
                "member_name": zi.filename,
                "filename": Path(zi.filename).name,
                "image": bgr,
            }


def stream_smartdoc_qa_sample(
    zip_path: Path,
    *,
    sample_count: int,
    max_member_bytes: int,
    max_pixels: int,
    max_upload_size_mb: float,
    base_pipeline_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Stream deterministic unwarped SmartDoc-QA images read-only with bounded memory checks."""
    return list(
        iter_smartdoc_qa_samples(
            zip_path,
            sample_count=sample_count,
            max_member_bytes=max_member_bytes,
            max_pixels=max_pixels,
            max_upload_size_mb=max_upload_size_mb,
            base_pipeline_cfg=base_pipeline_cfg,
        )
    )


def _snapshot_file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_exp5_plot(summary: dict[str, Any], plot_path: Path) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_c, ax_b, ax_s, ax_t = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    cont_rows = summary["track_a_personal_continuous_table"]
    if cont_rows:
        xc = np.arange(len(cont_rows))
        ax_c.bar(xc - 0.18, [float(r["mean_doc_region_background_uniformity_cv"] or 0.0) for r in cont_rows], 0.36, label="Doc BG Unif CV (lower=flatter)")
        ax_c.bar(xc + 0.18, [float(r["mean_gradient_corr_vs_original"] or 0.0) for r in cont_rows], 0.36, label="Gradient Corr")
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels([r["arm_id"].replace("enh_", "") for r in cont_rows], rotation=28, ha="right", fontsize=8)
        ax_c.legend(fontsize=8)
    ax_c.set_title("Track A Personal (GT-Warped): Continuous Tone")
    ax_c.grid(axis="y", alpha=0.3)

    bin_rows = summary["track_a_personal_binary_table"]
    if bin_rows:
        xb = np.arange(len(bin_rows))
        ax_b.bar(xb - 0.18, [float(r["mean_foreground_ink_ratio"] or 0.0) for r in bin_rows], 0.36, label="Ink Ratio")
        ax_b.bar(xb + 0.18, [float(r["mean_binary_gradient_corr"] or 0.0) for r in bin_rows], 0.36, label="Binary Grad Corr")
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels([r["arm_id"].replace("enh_", "") for r in bin_rows], rotation=28, ha="right", fontsize=8)
        ax_b.legend(fontsize=8)
    ax_b.set_title("Track A Personal (GT-Warped): Binary Thresholding")
    ax_b.grid(axis="y", alpha=0.3)

    sd_rows = summary["smartdoc_stress_continuous_table"] + summary["smartdoc_stress_binary_table"]
    if sd_rows:
        xs = np.arange(len(sd_rows))
        ax_s.bar(xs, [float(r["enhancement_mean_ms"] or 0.0) for r in sd_rows], color="#72B7B2")
        ax_s.set_xticks(xs)
        ax_s.set_xticklabels([r["arm_id"].replace("enh_", "") for r in sd_rows], rotation=42, ha="right", fontsize=7)
    ax_s.set_title("SmartDoc-QA Unwarped Stress: Enhancement Latency (ms)")
    ax_s.set_ylabel("Mean ms")
    ax_s.grid(axis="y", alpha=0.3)

    tb_rows = summary["track_b_table"]
    if tb_rows:
        xt = np.arange(len(tb_rows))
        ax_t.bar(xt - 0.18, [float(r["mean_iou"] or 0.0) for r in tb_rows], 0.36, label="Mean IoU")
        ax_t.bar(xt + 0.18, [float(r["acc_at_0.85"] or 0.0) for r in tb_rows], 0.36, label="Acc@0.85")
        ax_t.set_xticks(xt)
        ax_t.set_xticklabels([r["arm_id"].replace("det_", "") for r in tb_rows], rotation=24, ha="right", fontsize=8)
        ax_t.legend(fontsize=8)
    ax_t.set_ylim(0.0, 1.05)
    ax_t.set_title("Track B Personal: Pre-Detection Conditioning IoU")
    ax_t.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    tmp = plot_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, plot_path)


_VISUAL_KEY_IDS: frozenset[str] = frozenset(
    {
        "enh_original",
        "enh_clahe_c2_g8",
        "enh_adap_dyn_c10",
        "enh_otsu_raw",
        "enh_otsu_blur_k3",
        "enh_shadow_d7_m21",
        "enh_shadow_adap",
        "enh_shadow_otsu",
        "enh_clahe_adap",
        "enh_adap_despeckle",
    }
)


def _select_visual_arms(selected_track_a_arms: Sequence[Exp5TrackAArmConfig]) -> list[Exp5TrackAArmConfig]:
    return [a for a in selected_track_a_arms if a.arm_id in _VISUAL_KEY_IDS] or list(selected_track_a_arms)[:8]


def _render_visual_tile(
    out_img: np.ndarray | None,
    *,
    arm_id: str,
    tw: int = 260,
    th: int = 340,
) -> np.ndarray:
    if out_img is None:
        tile = np.zeros((th, tw, 3), dtype=np.uint8)
        cv2.putText(tile, "SKIPPED", (40, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
    else:
        vis = cv2.cvtColor(out_img, cv2.COLOR_GRAY2BGR) if out_img.ndim == 2 else out_img
        tile = cv2.resize(vis, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, arm_id.replace("enh_", "")[:22], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    return tile


def _write_visual_strip_from_tiles(
    *,
    sample_id: str,
    tiles: Sequence[np.ndarray],
    comparisons_dir: Path,
    tw: int = 260,
    th: int = 340,
) -> str | None:
    if not tiles:
        return None
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    cols = min(5, len(tiles))
    rows_cnt = math.ceil(len(tiles) / cols)
    blank = np.zeros((th, tw, 3), dtype=np.uint8)
    grid_rows: list[np.ndarray] = []
    for r in range(rows_cnt):
        rt = list(tiles[r * cols : (r + 1) * cols])
        while len(rt) < cols:
            rt.append(blank)
        grid_rows.append(np.hstack(rt))
    strip = np.vstack(grid_rows)
    out_path = comparisons_dir / f"{sample_id}_enhancements.png"
    ok, buf = cv2.imencode(".png", strip)
    if not ok:
        return None
    tmp = out_path.with_suffix(".tmp.png")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, out_path)
    return out_path.as_posix()


def _save_visual_comparisons(
    *,
    warped_samples: Sequence[Mapping[str, Any]],
    selected_track_a_arms: Sequence[Exp5TrackAArmConfig],
    base_pipeline_cfg: dict[str, Any],
    comparisons_dir: Path,
) -> list[str]:
    visual_arms = _select_visual_arms(selected_track_a_arms)
    saved: list[str] = []
    tw, th = 260, 340
    for item in warped_samples:
        sid = str(item["sample_id"])
        warped_bgr = item["warped_image"]
        tiles = [
            _render_visual_tile(
                apply_track_a_arm(warped_bgr, arm=arm, pipeline_config=base_pipeline_cfg)[0],
                arm_id=arm.arm_id,
                tw=tw,
                th=th,
            )
            for arm in visual_arms
        ]
        written = _write_visual_strip_from_tiles(
            sample_id=sid, tiles=tiles, comparisons_dir=comparisons_dir, tw=tw, th=th
        )
        if written is not None:
            saved.append(written)
    return saved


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


def _save_track_a_personal_outputs(
    *,
    metrics_dir: Path,
    ta_cont_table: list[dict[str, Any]],
    ta_bin_table: list[dict[str, Any]],
    track_a_personal_reports: dict[str, dict[str, Any]],
) -> tuple[str, str, dict[str, dict[str, str]]]:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ta_cont_csv = _write_csv(metrics_dir / "exp5_track_a_continuous.csv", ta_cont_table)
    ta_bin_csv = _write_csv(metrics_dir / "exp5_track_a_binary.csv", ta_bin_table)
    ta_paths: dict[str, dict[str, str]] = {}
    for aid, rep in track_a_personal_reports.items():
        adir = metrics_dir / "track_a" / aid
        adir.mkdir(parents=True, exist_ok=True)
        aj = adir / "arm_report.json"
        _atomic_write_text(aj, _json_dumps_strict(rep))
        flat_rows = [
            {
                "sample_id": s["sample_id"],
                "filename": s["filename"],
                "status": s["status"],
                "enhancement_ms": s["enhancement_ms"],
                "warp_ms": s["warp_ms"],
                **{k: v for k, v in s["metrics"].items()},
            }
            for s in rep["samples"]
        ]
        ac = _write_csv(adir / "per_sample_metrics.csv", flat_rows)
        ta_paths[aid] = {"report_json": aj.as_posix(), "samples_csv": ac}
    return ta_cont_csv, ta_bin_csv, ta_paths


def _save_smartdoc_stress_outputs(
    *,
    metrics_dir: Path,
    sd_cont_table: list[dict[str, Any]],
    sd_bin_table: list[dict[str, Any]],
) -> tuple[str, str]:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    sd_cont_csv = _write_csv(metrics_dir / "exp5_smartdoc_stress_continuous.csv", sd_cont_table)
    sd_bin_csv = _write_csv(metrics_dir / "exp5_smartdoc_stress_binary.csv", sd_bin_table)
    return sd_cont_csv, sd_bin_csv


def _save_track_b_outputs(
    *,
    metrics_dir: Path,
    track_b_table: list[dict[str, Any]],
    track_b_reports: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, dict[str, str]]]:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    tb_csv = _write_csv(metrics_dir / "exp5_track_b_table.csv", track_b_table)
    tb_paths: dict[str, dict[str, str]] = {}
    for aid, rep in track_b_reports.items():
        bdir = metrics_dir / "track_b" / aid
        bdir.mkdir(parents=True, exist_ok=True)
        bj = bdir / "arm_report.json"
        _atomic_write_text(bj, _json_dumps_strict(rep))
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
                    "image_loading_ms": tm.get("image_loading"),
                    "pre_conditioning_ms": tm.get("pre_conditioning"),
                    "preprocessing_ms": tm.get("preprocessing"),
                    "canny_ms": tm.get("canny"),
                    "morphology_ms": tm.get("morphology"),
                    "detection_ms": tm.get("detection"),
                    "total_pipeline_ms": tm.get("total_pipeline"),
                }
            )
        bc = _write_csv(bdir / "per_sample_metrics.csv", s_rows)
        tb_paths[aid] = {"report_json": bj.as_posix(), "samples_csv": bc}
    return tb_csv, tb_paths


def save_exp5_outputs(
    summary: dict[str, Any],
    track_a_personal_reports: dict[str, dict[str, Any]],
    track_b_reports: dict[str, dict[str, Any]],
    *,
    metrics_dir: Path,
    plot_path: Path,
    comparisons_dir: Path,
    visual_paths: list[str],
) -> dict[str, Any]:
    """Persist all Exp5 JSON summaries, CSV tables, per-arm reports, and visual figures."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ta_cont_csv, ta_bin_csv, ta_paths = _save_track_a_personal_outputs(
        metrics_dir=metrics_dir,
        ta_cont_table=summary["track_a_personal_continuous_table"],
        ta_bin_table=summary["track_a_personal_binary_table"],
        track_a_personal_reports=track_a_personal_reports,
    )
    sd_cont_csv, sd_bin_csv = _save_smartdoc_stress_outputs(
        metrics_dir=metrics_dir,
        sd_cont_table=summary["smartdoc_stress_continuous_table"],
        sd_bin_table=summary["smartdoc_stress_binary_table"],
    )
    tb_csv, tb_paths = _save_track_b_outputs(
        metrics_dir=metrics_dir,
        track_b_table=summary["track_b_table"],
        track_b_reports=track_b_reports,
    )
    summary_json_path = metrics_dir / "exp5_summary.json"
    _atomic_write_text(summary_json_path, _json_dumps_strict(summary))
    _render_exp5_plot(summary, plot_path)
    return {
        "summary_json": summary_json_path.as_posix(),
        "track_a_continuous_csv": ta_cont_csv,
        "track_a_binary_csv": ta_bin_csv,
        "smartdoc_stress_continuous_csv": sd_cont_csv,
        "smartdoc_stress_binary_csv": sd_bin_csv,
        "track_b_csv": tb_csv,
        "plot_path": plot_path.as_posix(),
        "comparisons_dir": comparisons_dir.as_posix(),
        "comparison_strips": visual_paths,
        "track_a_per_arm": ta_paths,
        "track_b_per_arm": tb_paths,
    }


def run_exp5_experiment(
    *,
    config_path: Path | str = DEFAULT_EXP5_CONFIG_PATH,
    track_a_arm_ids: Sequence[str] | None = None,
    track_b_arm_ids: Sequence[str] | None = None,
    photos_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
    smartdoc_zip_path: Path | str | None = None,
    include_smartdoc: bool = True,
    metrics_dir: Path | str | None = None,
    plot_path: Path | str | None = None,
    comparisons_dir: Path | str | None = None,
    save_outputs: bool = True,
    max_visual_samples: int = 4,
) -> dict[str, Any]:
    """Run Exp5 Tracks A & B plus optional SmartDoc-QA stress test with strict integrity checks."""
    t_bench0 = time.perf_counter()
    exp_cfg = load_exp5_config(config_path)
    base_pipeline_cfg = load_config(validate=True)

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
            raise ScannerError("Frozen dataset manifest verification failed: " + "; ".join(verification_result.get("errors", [])))
    else:
        verification_result = {"verified": False, "skipped_by_config": True}

    if exp_cfg.expected_dataset_version and str(manifest.get("dataset_version", "")) != exp_cfg.expected_dataset_version:
        raise ConfigurationError("Manifest dataset_version mismatch.")

    map_a = {a.arm_id: a for a in exp_cfg.track_a_arms}
    if track_a_arm_ids is not None:
        sel_a = []
        for aid in track_a_arm_ids:
            if aid not in map_a:
                raise ConfigurationError(f"Unknown Exp5 Track A arm_id={aid!r}.")
            sel_a.append(map_a[aid])
    else:
        sel_a = list(exp_cfg.track_a_arms)

    map_b = {b.arm_id: b for b in exp_cfg.track_b_arms}
    if track_b_arm_ids is not None:
        sel_b = []
        for aid in track_b_arm_ids:
            if aid not in map_b:
                raise ConfigurationError(f"Unknown Exp5 Track B arm_id={aid!r}.")
            sel_b.append(map_b[aid])
    else:
        sel_b = list(exp_cfg.track_b_arms)

    ordered_records = sorted(images, key=lambda rec: (str(rec.get("sample_id", "")), str(rec.get("filename", ""))))
    std_records = [rec for rec in ordered_records if not bool(rec.get("is_clipped", False))]

    eff_metrics_dir = _resolve_path(metrics_dir) if metrics_dir is not None else _resolve_path(exp_cfg.metrics_dir)
    eff_plot_path = _resolve_path(plot_path) if plot_path is not None else _resolve_path(exp_cfg.plot_path)
    eff_comp_dir = _resolve_path(comparisons_dir) if comparisons_dir is not None else _resolve_path(exp_cfg.comparisons_dir)

    print(
        f"[Exp5] Starting benchmark: {len(sel_a)} Track A arms, {len(sel_b)} Track B arms "
        f"(standard={len(std_records)}, total={len(ordered_records)}, smartdoc={bool(include_smartdoc and exp_cfg.smartdoc_qa_sample_count > 0)})",
        flush=True,
    )

    # --- Stage 1: Track A Personal (Image-by-image GT-warped + per-image reference cache) ---
    t_ta_p0 = time.perf_counter()
    personal_samples_by_arm: dict[str, list[dict[str, Any]]] = {arm.arm_id: [] for arm in sel_a}
    visual_arms = _select_visual_arms(sel_a)
    visual_arm_ids = {arm.arm_id for arm in visual_arms}
    eff_max_vis = max(0, int(max_visual_samples))
    visual_paths: list[str] = []

    print(
        f"[Exp5][Stage 1/3 Track A Personal] Processing {len(std_records)} GT-warped standard images x {len(sel_a)} arms...",
        flush=True,
    )
    for idx, rec in enumerate(std_records):
        sid = str(rec["sample_id"])
        fn = str(rec["filename"])
        full_bgr, meta = load_image(
            eff_photos_dir / fn,
            config=base_pipeline_cfg,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
            exif_auto_orient=True,
        )
        ah, aw = int(full_bgr.shape[0]), int(full_bgr.shape[1])
        ew = int(rec.get("corrected_width", aw))
        eh = int(rec.get("corrected_height", ah))
        if (aw, ah) != (ew, eh):
            del full_bgr, meta
            raise GeometryError(f"{sid} ({fn}): loaded shape {(aw, ah)} != manifest {(ew, eh)}.")

        t_w0 = time.perf_counter()
        wres = warp_perspective(
            full_bgr,
            rec["corners"],
            config=base_pipeline_cfg,
            validate_input_order=False,
        )
        warp_ms = (time.perf_counter() - t_w0) * 1000.0
        del full_bgr, meta

        warped_img = wres.image
        del wres
        ref_mask, ref_diag, _ = compute_reference_document_bg_mask(warped_img)
        ref_cache = prepare_track_a_reference_cache(warped_img)
        collect_tiles = save_outputs and idx < eff_max_vis
        tile_by_arm_id: dict[str, np.ndarray] = {}

        for arm in sel_a:
            out_img, enh_ms, exec_diag = apply_track_a_arm(
                warped_img, arm=arm, pipeline_config=base_pipeline_cfg
            )
            if out_img is None:
                personal_samples_by_arm[arm.arm_id].append(
                    {
                        "sample_id": sid,
                        "filename": fn,
                        "status": exec_diag["status"],
                        "enhancement_ms": enh_ms,
                        "warp_ms": warp_ms,
                        "execution_diagnostics": exec_diag,
                        "metrics": {},
                    }
                )
            else:
                m = compute_track_a_sample_metrics(
                    orig_image=warped_img,
                    enh_image=out_img,
                    is_binary=arm.is_binary,
                    ref_doc_bg_mask=ref_mask,
                    ref_bg_mask_diag=ref_diag,
                    uniformity_mode="gt_document_ref_mask",
                    ref_cache=ref_cache,
                )
                personal_samples_by_arm[arm.arm_id].append(
                    {
                        "sample_id": sid,
                        "filename": fn,
                        "status": "executed",
                        "enhancement_ms": enh_ms,
                        "warp_ms": warp_ms,
                        "execution_diagnostics": exec_diag,
                        "metrics": m,
                    }
                )
            if collect_tiles and arm.arm_id in visual_arm_ids:
                tile_by_arm_id[arm.arm_id] = _render_visual_tile(out_img, arm_id=arm.arm_id)
            del out_img

        if collect_tiles and tile_by_arm_id:
            ordered_tiles = [tile_by_arm_id[arm.arm_id] for arm in visual_arms if arm.arm_id in tile_by_arm_id]
            written = _write_visual_strip_from_tiles(
                sample_id=sid, tiles=ordered_tiles, comparisons_dir=eff_comp_dir
            )
            if written is not None:
                visual_paths.append(written)
            del ordered_tiles
        del tile_by_arm_id, ref_cache, ref_mask, warped_img

        if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == len(std_records):
            print(
                f"[Exp5][Stage 1/3 Track A Personal] image {idx + 1}/{len(std_records)} ({sid}, {len(sel_a)} arms) | "
                f"elapsed={time.perf_counter() - t_ta_p0:.1f}s",
                flush=True,
            )

    track_a_personal_reports: dict[str, dict[str, Any]] = {}
    ta_cont_table: list[dict[str, Any]] = []
    ta_bin_table: list[dict[str, Any]] = []
    for arm in sel_a:
        arm_samples = personal_samples_by_arm[arm.arm_id]
        agg = _aggregate_track_a_arm(arm=arm, samples_out=arm_samples, uniformity_mode="gt_document_ref_mask")
        track_a_personal_reports[arm.arm_id] = {"arm": arm.to_dict(), "summary": agg, "samples": arm_samples}
        if arm.is_binary:
            ta_bin_table.append(agg)
        else:
            ta_cont_table.append(agg)
    track_a_personal_wall_s = time.perf_counter() - t_ta_p0

    ta_cont_csv = ""
    ta_bin_csv = ""
    ta_paths: dict[str, dict[str, str]] = {}
    if save_outputs:
        ta_cont_csv, ta_bin_csv, ta_paths = _save_track_a_personal_outputs(
            metrics_dir=eff_metrics_dir,
            ta_cont_table=ta_cont_table,
            ta_bin_table=ta_bin_table,
            track_a_personal_reports=track_a_personal_reports,
        )
        print(
            f"[Exp5][Stage 1/3 Track A Personal] Completed & saved in {track_a_personal_wall_s:.1f}s -> {eff_metrics_dir.as_posix()}",
            flush=True,
        )
    gc.collect()

    # --- Stage 2: Track A SmartDoc-QA Stress (One frame streamed at a time read-only) ---
    t_ta_s0 = time.perf_counter()
    eff_sd_zip = _resolve_path(smartdoc_zip_path) if smartdoc_zip_path is not None else _resolve_path(exp_cfg.smartdoc_qa_zip)
    sd_enabled = bool(include_smartdoc and exp_cfg.smartdoc_qa_sample_count > 0)
    pre_sd_sha = _snapshot_file_sha256(eff_sd_zip) if sd_enabled else None

    sd_samples_by_arm: dict[str, list[dict[str, Any]]] = {arm.arm_id: [] for arm in sel_a}
    smartdoc_processed_count = 0
    if sd_enabled:
        print(
            f"[Exp5][Stage 2/3 Track A SmartDoc-QA] Streaming up to {exp_cfg.smartdoc_qa_sample_count} frames from "
            f"{eff_sd_zip.name} x {len(sel_a)} arms...",
            flush=True,
        )
        for ss in iter_smartdoc_qa_samples(
            eff_sd_zip,
            sample_count=exp_cfg.smartdoc_qa_sample_count,
            max_member_bytes=exp_cfg.smartdoc_qa_max_member_bytes,
            max_pixels=exp_cfg.smartdoc_qa_max_pixels,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
            base_pipeline_cfg=base_pipeline_cfg,
        ):
            smartdoc_processed_count += 1
            sd_img = ss["image"]
            sd_sid = ss["sample_id"]
            sd_fn = ss["filename"]
            sh, sw = int(sd_img.shape[0]), int(sd_img.shape[1])
            if smartdoc_processed_count == 1:
                print(
                    f"[Exp5][Stage 2/3 Track A SmartDoc-QA] frame 1 ({sd_sid}, {sw}x{sh}) starting {len(sel_a)} arms...",
                    flush=True,
                )

            sd_ref_cache = prepare_track_a_reference_cache(sd_img)
            for arm_idx, arm in enumerate(sel_a, start=1):
                out_img, enh_ms, exec_diag = apply_track_a_arm(
                    sd_img, arm=arm, pipeline_config=base_pipeline_cfg
                )
                if out_img is None:
                    sd_samples_by_arm[arm.arm_id].append(
                        {
                            "sample_id": sd_sid,
                            "filename": sd_fn,
                            "status": exec_diag["status"],
                            "enhancement_ms": enh_ms,
                            "warp_ms": None,
                            "execution_diagnostics": exec_diag,
                            "metrics": {},
                        }
                    )
                else:
                    m = compute_track_a_sample_metrics(
                        orig_image=sd_img,
                        enh_image=out_img,
                        is_binary=arm.is_binary,
                        ref_doc_bg_mask=None,
                        ref_bg_mask_diag=None,
                        uniformity_mode="smartdoc_q75_proxy",
                        ref_cache=sd_ref_cache,
                    )
                    sd_samples_by_arm[arm.arm_id].append(
                        {
                            "sample_id": sd_sid,
                            "filename": sd_fn,
                            "status": "executed",
                            "enhancement_ms": enh_ms,
                            "warp_ms": None,
                            "execution_diagnostics": exec_diag,
                            "metrics": m,
                        }
                    )
                if smartdoc_processed_count == 1 and (arm_idx % 5 == 0 or arm_idx == len(sel_a)):
                    print(
                        f"[Exp5][Stage 2/3 Track A SmartDoc-QA] frame 1 arm {arm_idx}/{len(sel_a)} ({arm.arm_id}) | "
                        f"elapsed={time.perf_counter() - t_ta_s0:.1f}s",
                        flush=True,
                    )
                del out_img

            del sd_ref_cache, sd_img, ss
            if (
                smartdoc_processed_count == 1
                or smartdoc_processed_count % 5 == 0
                or smartdoc_processed_count == exp_cfg.smartdoc_qa_sample_count
            ):
                print(
                    f"[Exp5][Stage 2/3 Track A SmartDoc-QA] frame {smartdoc_processed_count}/{exp_cfg.smartdoc_qa_sample_count} "
                    f"({sd_sid}, {sw}x{sh}) | elapsed={time.perf_counter() - t_ta_s0:.1f}s",
                    flush=True,
                )

    post_sd_sha = _snapshot_file_sha256(eff_sd_zip) if pre_sd_sha is not None else None
    if pre_sd_sha != post_sd_sha:
        raise ScannerError("SmartDoc-QA archive SHA-256 changed during read-only streaming!")

    sd_cont_table: list[dict[str, Any]] = []
    sd_bin_table: list[dict[str, Any]] = []
    if smartdoc_processed_count > 0:
        for arm in sel_a:
            sd_agg = _aggregate_track_a_arm(
                arm=arm, samples_out=sd_samples_by_arm[arm.arm_id], uniformity_mode="smartdoc_q75_proxy"
            )
            if arm.is_binary:
                sd_bin_table.append(sd_agg)
            else:
                sd_cont_table.append(sd_agg)
    track_a_smartdoc_wall_s = time.perf_counter() - t_ta_s0

    sd_cont_csv = ""
    sd_bin_csv = ""
    if save_outputs:
        sd_cont_csv, sd_bin_csv = _save_smartdoc_stress_outputs(
            metrics_dir=eff_metrics_dir,
            sd_cont_table=sd_cont_table,
            sd_bin_table=sd_bin_table,
        )
        print(
            f"[Exp5][Stage 2/3 Track A SmartDoc-QA] Completed & saved in {track_a_smartdoc_wall_s:.1f}s "
            f"(frames={smartdoc_processed_count})",
            flush=True,
        )
    gc.collect()

    # --- Stage 3: Track B Personal (Image-by-image Pre-Detection Conditioning via Local Adapter) ---
    t_tb0 = time.perf_counter()
    track_b_reports: dict[str, dict[str, Any]] = {}
    if sel_b:
        print(
            f"[Exp5][Stage 3/3 Track B Personal] Evaluating {len(ordered_records)} images x {len(sel_b)} arms...",
            flush=True,
        )
        arm_cfg_by_id = {arm.arm_id: arm.build_pipeline_config(base_pipeline_cfg) for arm in sel_b}
        tb_std_by_arm: dict[str, list[SampleEvaluationResult]] = {arm.arm_id: [] for arm in sel_b}
        tb_clip_by_arm: dict[str, list[SampleEvaluationResult]] = {arm.arm_id: [] for arm in sel_b}
        tb_diags_by_arm: dict[str, list[dict[str, Any]]] = {arm.arm_id: [] for arm in sel_b}

        for idx, rec in enumerate(ordered_records):
            sid = str(rec["sample_id"])
            fn = str(rec["filename"])
            t_l0 = time.perf_counter()
            full_bgr, meta = load_image(
                eff_photos_dir / fn,
                config=base_pipeline_cfg,
                max_upload_size_mb=exp_cfg.max_upload_size_mb,
                exif_auto_orient=True,
            )
            load_ms = (time.perf_counter() - t_l0) * 1000.0
            ah, aw = int(full_bgr.shape[0]), int(full_bgr.shape[1])
            ew = int(rec.get("corrected_width", aw))
            eh = int(rec.get("corrected_height", ah))
            if (aw, ah) != (ew, eh):
                del full_bgr, meta
                raise GeometryError(f"{sid} ({fn}): loaded shape {(aw, ah)} != manifest {(ew, eh)}.")

            attrs = {f: rec.get(f) for f in exp_cfg.stratification_fields}
            attrs["is_clipped"] = bool(rec.get("is_clipped", False))

            for arm in sel_b:
                det_res, artifacts, total_pipe_ms, pre_cond_ms, cdiag = run_single_track_b_image(
                    full_bgr,
                    meta,
                    arm=arm,
                    arm_pipeline_cfg=arm_cfg_by_id[arm.arm_id],
                    coordinate_mode=exp_cfg.coordinate_mode,
                )
                tb_diags_by_arm[arm.arm_id].append({"sample_id": sid, **cdiag})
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
                    total_pipeline_ms=total_pipe_ms,
                    iou_thresholds=exp_cfg.iou_thresholds,
                    bounds_tolerance_px=exp_cfg.bounds_tolerance_px,
                )
                enriched = _enrich_track_b_timings(se, pre_cond_ms)
                if enriched.is_clipped:
                    tb_clip_by_arm[arm.arm_id].append(enriched)
                else:
                    tb_std_by_arm[arm.arm_id].append(enriched)

            del full_bgr, meta
            if idx == 0 or (idx + 1) % 5 == 0 or (idx + 1) == len(ordered_records):
                print(
                    f"[Exp5][Stage 3/3 Track B Personal] image {idx + 1}/{len(ordered_records)} ({sid}, {len(sel_b)} arms) | "
                    f"elapsed={time.perf_counter() - t_tb0:.1f}s",
                    flush=True,
                )

        for arm in sel_b:
            std_res = tb_std_by_arm[arm.arm_id]
            clip_res = tb_clip_by_arm[arm.arm_id]
            arm_cfg = arm_cfg_by_id[arm.arm_id]
            std_agg = aggregate_standard_metrics(
                std_res, iou_thresholds=exp_cfg.iou_thresholds, confidence_bins=exp_cfg.confidence_bins
            )
            clip_agg = aggregate_clipped_metrics(clip_res)
            cond_agg = aggregate_by_condition(
                std_res,
                clip_res,
                stratification_fields=exp_cfg.stratification_fields,
                iou_thresholds=exp_cfg.iou_thresholds,
                confidence_bins=exp_cfg.confidence_bins,
            )
            all_b = std_res + clip_res
            tb_timings = _aggregate_track_b_timings(all_b)
            std_agg["timings"] = _aggregate_track_b_timings(std_res)
            clip_agg["timings"] = _aggregate_track_b_timings(clip_res)

            track_b_reports[arm.arm_id] = {
                "reproducibility": {
                    "dataset_name": str(manifest.get("dataset_name", "")),
                    "dataset_version": str(manifest.get("dataset_version", "")),
                    "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
                    "experiment_id": f"{exp_cfg.experiment_id}:{arm.arm_id}",
                    "configuration_id": arm.arm_id,
                    "arm_definition": arm.to_dict(),
                    "effective_pipeline_config_sha256": _canonical_sha256(arm_cfg),
                    "image_count": {"total": len(ordered_records), "standard": len(std_res), "clipped": len(clip_res)},
                    "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "runtime_environment": inspect_environment(),
                    "metric_definitions": build_metric_definitions(),
                    "manifest_verification": verification_result,
                },
                "conditioning_diagnostics": tb_diags_by_arm[arm.arm_id],
                "standard_metrics": std_agg,
                "clipped_metrics": clip_agg,
                "condition_wise_metrics": cond_agg,
                "all_timings": tb_timings,
                "samples": [s.to_dict() for s in sorted(all_b, key=lambda x: (x.sample_id, x.filename))],
            }
    track_b_personal_wall_s = time.perf_counter() - t_tb0

    # Build Track B comparison table with baseline & Exp3 ref deltas
    def _tb_row(arm: Exp5TrackBArmConfig, b_ref: dict[str, Any] | None = None, e3_ref: dict[str, Any] | None = None) -> dict[str, Any]:
        rep = track_b_reports[arm.arm_id]
        std = rep["standard_metrics"]
        clip = rep["clipped_metrics"]
        ce = std["corner_localization_errors"]
        acc = std["accuracy_at_thresholds"]
        tm = rep["all_timings"]["stages"]
        mean_iou = std["iou"]["all_samples"]["mean"]
        return {
            "arm_id": arm.arm_id,
            "label": arm.label,
            "conditioning_type": arm.conditioning["type"],
            "is_baseline": arm.is_baseline,
            "is_exp3_reference": arm.is_exp3_reference,
            "standard_count": std["total_samples"],
            "valid_detection_rate": std["valid_detection_rate"],
            "fallback_rate": std["fallback_rate"],
            "mean_iou": mean_iou,
            "median_iou": std["iou"]["all_samples"]["median"],
            "acc_at_0.75": acc.get("acc_at_0.75"),
            "acc_at_0.85": acc.get("acc_at_0.85"),
            "acc_at_0.90": acc.get("acc_at_0.90"),
            "mce_px_valid": ce["mce_px"]["mean"],
            "nmce_valid": ce["nmce"]["mean"],
            "clipped_manual_review_count": clip["flagged_needs_manual_review_count"],
            "pre_conditioning_mean_ms": tm["pre_conditioning"]["mean_ms"],
            "preprocessing_mean_ms": tm["preprocessing"]["mean_ms"],
            "canny_mean_ms": tm["canny"]["mean_ms"],
            "total_pipeline_mean_ms": tm["total_pipeline"]["mean_ms"],
            "delta_iou_vs_baseline": (float(mean_iou) - float(b_ref["mean_iou"])) if (b_ref is not None and mean_iou is not None and b_ref["mean_iou"] is not None) else None,
            "delta_iou_vs_exp3_ref": (float(mean_iou) - float(e3_ref["mean_iou"])) if (e3_ref is not None and mean_iou is not None and e3_ref["mean_iou"] is not None) else None,
            "effective_config_sha256": rep["reproducibility"]["effective_pipeline_config_sha256"],
        }

    raw_tb = {a.arm_id: _tb_row(a) for a in sel_b}
    tb_base_row = raw_tb.get(exp_cfg.track_b_baseline_id)
    tb_e3_row = raw_tb.get(exp_cfg.track_b_exp3_reference_id)
    track_b_table = [_tb_row(a, b_ref=tb_base_row, e3_ref=tb_e3_row) for a in sel_b]

    total_bench_wall_s = time.perf_counter() - t_bench0
    summary: dict[str, Any] = {
        "reproducibility": {
            "experiment_id": exp_cfg.experiment_id,
            "objective": exp_cfg.objective,
            "dataset_name": str(manifest.get("dataset_name", "")),
            "dataset_version": str(manifest.get("dataset_version", "")),
            "manifest_sha256": str(manifest.get("manifest_content_sha256", "")),
            "exp5_config_sha256": _canonical_sha256(exp_cfg.to_dict()),
            "controlled_baseline_sha256": _canonical_sha256(base_pipeline_cfg),
            "defer_external_x3": exp_cfg.defer_external_x3,
            "smartdoc_qa_sample_count": smartdoc_processed_count,
            "smartdoc_qa_archive_sha256_verified": bool(pre_sd_sha is not None and pre_sd_sha == post_sd_sha),
            "historical_references": copy.deepcopy(exp_cfg.historical_references),
            "wall_clock_timings_s": {
                "track_a_personal_wall_s": float(track_a_personal_wall_s),
                "track_a_smartdoc_wall_s": float(track_a_smartdoc_wall_s),
                "track_b_personal_wall_s": float(track_b_personal_wall_s),
                "total_benchmark_wall_s": float(total_bench_wall_s),
            },
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_environment": inspect_environment(),
            "metric_definitions": build_metric_definitions(),
            "manifest_verification": verification_result,
        },
        "track_a_personal_continuous_table": ta_cont_table,
        "track_a_personal_binary_table": ta_bin_table,
        "smartdoc_stress_continuous_table": sd_cont_table,
        "smartdoc_stress_binary_table": sd_bin_table,
        "track_b_table": track_b_table,
    }

    output_paths: dict[str, Any] = {}
    if save_outputs:
        tb_csv, tb_paths = _save_track_b_outputs(
            metrics_dir=eff_metrics_dir,
            track_b_table=track_b_table,
            track_b_reports=track_b_reports,
        )
        summary_json_path = eff_metrics_dir / "exp5_summary.json"
        _atomic_write_text(summary_json_path, _json_dumps_strict(summary))
        _render_exp5_plot(summary, eff_plot_path)
        print(
            f"[Exp5][Stage 3/3 Track B Personal] Completed in {track_b_personal_wall_s:.1f}s; "
            f"total={total_bench_wall_s:.1f}s -> saved {summary_json_path.as_posix()}",
            flush=True,
        )
        output_paths = {
            "summary_json": summary_json_path.as_posix(),
            "track_a_continuous_csv": ta_cont_csv,
            "track_a_binary_csv": ta_bin_csv,
            "smartdoc_stress_continuous_csv": sd_cont_csv,
            "smartdoc_stress_binary_csv": sd_bin_csv,
            "track_b_csv": tb_csv,
            "plot_path": eff_plot_path.as_posix(),
            "comparisons_dir": eff_comp_dir.as_posix(),
            "comparison_strips": visual_paths,
            "track_a_per_arm": ta_paths,
            "track_b_per_arm": tb_paths,
        }

    return {
        "summary": summary,
        "track_a_personal_reports": track_a_personal_reports,
        "track_b_reports": track_b_reports,
        "output_paths": output_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Exp5 Enhancement & Thresholding Sensitivity Runner.")
    parser.add_argument("--config", default=str(DEFAULT_EXP5_CONFIG_PATH), help="Path to exp5 YAML config.")
    parser.add_argument("--track-a-arms", nargs="*", default=None, help="Optional subset of Track A arm IDs.")
    parser.add_argument("--track-b-arms", nargs="*", default=None, help="Optional subset of Track B arm IDs.")
    parser.add_argument("--no-smartdoc", action="store_true", help="Skip SmartDoc-QA ZIP stress pass.")
    parser.add_argument("--no-save", action="store_true", help="Run evaluation without writing result files.")
    args = parser.parse_args(argv)

    try:
        res = run_exp5_experiment(
            config_path=args.config,
            track_a_arm_ids=args.track_a_arms,
            track_b_arm_ids=args.track_b_arms,
            include_smartdoc=(not args.no_smartdoc),
            save_outputs=(not args.no_save),
        )
    except (ConfigurationError, ScannerError, GeometryError) as exc:
        print(f"EXP5 FAILED: {exc}")
        return 1

    print("EXP5 COMPLETED:")
    for r in res["summary"]["track_b_table"]:
        print(
            f"  [Track B] {r['arm_id']:24s} valid={r['valid_detection_rate']:.3f} "
            f"mean_iou={r['mean_iou']:.4f} acc85={r['acc_at_0.85']:.3f} ms={r['total_pipeline_mean_ms']:.2f}"
        )
    return 0


__all__ = [
    "APPROVED_TRACK_A_ARM_IDS",
    "APPROVED_TRACK_B_ARM_IDS",
    "DEFAULT_EXP5_CONFIG_PATH",
    "Exp5Config",
    "Exp5TrackAArmConfig",
    "Exp5TrackBArmConfig",
    "TrackAReferenceCache",
    "apply_track_a_arm",
    "compute_reference_document_bg_mask",
    "compute_track_a_sample_metrics",
    "iter_smartdoc_qa_samples",
    "load_exp5_config",
    "main",
    "prepare_track_a_reference_cache",
    "preprocess_frame_with_conditioning",
    "run_exp5_experiment",
    "run_shadow_correction_guarded",
    "run_single_track_b_image",
    "save_exp5_outputs",
    "stream_smartdoc_qa_sample",
]


if __name__ == "__main__":
    raise SystemExit(main())
