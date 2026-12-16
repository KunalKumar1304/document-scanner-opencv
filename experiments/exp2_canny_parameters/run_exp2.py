"""Phase 11 — Exp2 Canny Parameter Sensitivity Runner.

Evaluates 19 Canny parameter configurations natively through
``src.scanner.evaluator.evaluate_manifest_dataset`` (no pipeline modifications
or custom CV adapter needed) across:

- Group A (3): Fixed hysteresis thresholds ``(30,100)``, ``(50,150)``, ``(75,200)``
- Group B (10): Adaptive median ``sigma`` (``0.20..0.55``) x ``multi_channel_fusion``
- Group C (6): Adaptive Otsu + ``multi_channel_fusion=True`` x ``aperture_size``
  (``{3, 5, 7}``) x ``l2_gradient`` (``{False, True}``)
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

from src.edge_detection.canny import detect_canny_edges  # noqa: E402
from src.preprocessing.loader import load_image  # noqa: E402
from src.preprocessing.transform import preprocess_frame  # noqa: E402
from src.scanner.evaluator import (  # noqa: E402
    DEFAULT_CONFIDENCE_BINS,
    DEFAULT_IOU_THRESHOLDS,
    DEFAULT_STRATIFICATION_FIELDS,
    EvaluationConfig,
    ExperimentDefinition,
    build_metric_definitions,
    evaluate_manifest_dataset,
)
from src.utils.config import get_config_value, load_config, validate_config  # noqa: E402
from src.utils.environment import inspect_environment  # noqa: E402
from src.utils.exceptions import ConfigurationError, GeometryError, ScannerError  # noqa: E402
from src.utils.paths import get_project_root  # noqa: E402


DEFAULT_EXP2_CONFIG_PATH = _PROJECT_ROOT / "experiments" / "configs" / "exp2_canny_parameters.yaml"

APPROVED_EXP2_ARM_IDS: tuple[str, ...] = (
    "canny_fixed_sensitive",
    "canny_fixed_default",
    "canny_fixed_strict",
    "canny_median_single_s020",
    "canny_median_single_s025",
    "canny_median_single_s033",
    "canny_median_single_s045",
    "canny_median_single_s055",
    "canny_median_multi_s020",
    "canny_median_multi_s025",
    "canny_median_multi_s033",
    "canny_median_multi_s045",
    "canny_median_multi_s055",
    "canny_otsu_multi_ap3_l1",
    "canny_otsu_multi_ap3_l2",
    "canny_otsu_multi_ap5_l1",
    "canny_otsu_multi_ap5_l2",
    "canny_otsu_multi_ap7_l1",
    "canny_otsu_multi_ap7_l2",
)

_ALLOWED_APERTURES: frozenset[int] = frozenset({3, 5, 7})
_ALLOWED_MODES: frozenset[str] = frozenset({"fixed", "adaptive_median", "adaptive_otsu"})


@dataclass(frozen=True, slots=True)
class Exp2ArmConfig:
    """Validated Canny parameter configuration arm."""

    arm_id: str
    group: str
    label: str
    is_baseline: bool = False
    is_exp1_reference: bool = False
    canny: dict[str, Any] = field(default_factory=dict)

    def effective_signature(self, base_pipeline_cfg: dict[str, Any]) -> tuple[Any, ...]:
        """Return canonical parameter tuple proving every arm has a distinct behavior."""
        merged = copy.deepcopy(base_pipeline_cfg["edge_detection"]["canny"])
        merged.update(self.canny)
        mode = str(merged["mode"])
        fusion = bool(merged["multi_channel_fusion"])
        ap = int(merged["aperture_size"])
        l2 = bool(merged["l2_gradient"])
        if mode == "fixed":
            return (mode, fusion, ap, l2, float(merged["low_threshold"]), float(merged["high_threshold"]))
        if mode == "adaptive_median":
            return (mode, fusion, ap, l2, float(merged["sigma"]))
        return (mode, fusion, ap, l2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "group": self.group,
            "label": self.label,
            "is_baseline": self.is_baseline,
            "is_exp1_reference": self.is_exp1_reference,
            "canny": copy.deepcopy(self.canny),
        }


@dataclass(frozen=True, slots=True)
class Exp2Config:
    """Validated Exp2 Canny parameter sensitivity configuration."""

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
    exp1_reference_arm_id: str
    arms: tuple[Exp2ArmConfig, ...]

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
            "exp1_reference_arm_id": self.exp1_reference_arm_id,
            "arms": [a.to_dict() for a in self.arms],
        }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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


def _validate_exp2_arm(raw_arm: Any, *, base_pipeline_cfg: dict[str, Any]) -> Exp2ArmConfig:
    if not isinstance(raw_arm, Mapping):
        raise ConfigurationError("Each Exp2 arm must be a YAML mapping.")

    arm_id = str(raw_arm.get("arm_id", "")).strip()
    group = str(raw_arm.get("group", "")).strip()
    label = str(raw_arm.get("label", arm_id)).strip()
    if not arm_id:
        raise ConfigurationError("Exp2 arm missing non-empty 'arm_id'.")
    if not group:
        raise ConfigurationError(f"Exp2 arm {arm_id!r} missing non-empty 'group'.")

    for bflag in ("is_baseline", "is_exp1_reference"):
        if bflag in raw_arm and not isinstance(raw_arm[bflag], bool):
            raise ConfigurationError(f"Exp2 arm {arm_id!r} '{bflag}' must be a boolean.")

    canny = raw_arm.get("canny")
    if not isinstance(canny, Mapping) or not canny:
        raise ConfigurationError(f"Exp2 arm {arm_id!r} requires a non-empty 'canny' mapping.")

    # Reject any attempt to vary Gaussian blur, morphology, or Phase 5 scoring weights in Exp2
    forbidden_top_keys = set(raw_arm.keys()) - {
        "arm_id",
        "group",
        "label",
        "is_baseline",
        "is_exp1_reference",
        "canny",
    }
    if forbidden_top_keys:
        raise ConfigurationError(
            f"Exp2 arm {arm_id!r} contains unexpected parameter overrides {sorted(forbidden_top_keys)}; "
            "only edge_detection.canny parameters may vary."
        )

    mode = canny.get("mode")
    if not isinstance(mode, str) or mode not in _ALLOWED_MODES:
        raise ConfigurationError(
            f"Exp2 arm {arm_id!r} canny.mode must be one of {sorted(_ALLOWED_MODES)}, got {mode!r}."
        )
    if "multi_channel_fusion" not in canny or not isinstance(canny["multi_channel_fusion"], bool):
        raise ConfigurationError(
            f"Exp2 arm {arm_id!r} must explicitly specify boolean canny.multi_channel_fusion."
        )
    if "aperture_size" not in canny or not _is_int(canny["aperture_size"]) or canny["aperture_size"] not in _ALLOWED_APERTURES:
        raise ConfigurationError(
            f"Exp2 arm {arm_id!r} canny.aperture_size must be one of {sorted(_ALLOWED_APERTURES)}, "
            f"got {canny.get('aperture_size')!r}."
        )
    if "l2_gradient" not in canny or not isinstance(canny["l2_gradient"], bool):
        raise ConfigurationError(
            f"Exp2 arm {arm_id!r} must explicitly specify boolean canny.l2_gradient."
        )

    if mode == "fixed":
        lo = canny.get("low_threshold")
        hi = canny.get("high_threshold")
        if not _is_real(lo) or not _is_real(hi) or float(lo) < 0.0 or float(hi) <= float(lo):
            raise ConfigurationError(
                f"Exp2 arm {arm_id!r} fixed thresholds must satisfy 0 <= low < high, got ({lo!r}, {hi!r})."
            )
    elif mode == "adaptive_median":
        sig = canny.get("sigma")
        if not _is_real(sig) or not (0.0 < float(sig) < 1.0):
            raise ConfigurationError(
                f"Exp2 arm {arm_id!r} canny.sigma must be in (0, 1), got {sig!r}."
            )

    canny_dict = copy.deepcopy(dict(canny))
    test_cfg = copy.deepcopy(base_pipeline_cfg)
    test_cfg["edge_detection"]["canny"].update(canny_dict)
    validate_config(test_cfg)

    return Exp2ArmConfig(
        arm_id=arm_id,
        group=group,
        label=label,
        is_baseline=bool(raw_arm.get("is_baseline", False)),
        is_exp1_reference=bool(raw_arm.get("is_exp1_reference", False)),
        canny=canny_dict,
    )


def load_exp2_config(config_path: Path | str = DEFAULT_EXP2_CONFIG_PATH) -> Exp2Config:
    """Load and validate the 19-arm Exp2 Canny parameter sensitivity config."""
    path = Path(config_path)
    if not path.exists():
        raise ConfigurationError(f"Exp2 config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in Exp2 config {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"Exp2 config {path} must define a YAML mapping.")

    ds = raw.get("dataset", {})
    out = raw.get("output", {})
    ev = raw.get("evaluator", {})
    if not isinstance(ds, Mapping) or not isinstance(out, Mapping) or not isinstance(ev, Mapping):
        raise ConfigurationError("Exp2 config 'dataset', 'output', and 'evaluator' must be mappings.")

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
        raise ConfigurationError("Exp2 config 'arms' must be a non-empty list.")

    base_pipeline_cfg = load_config(validate=True)
    parsed_arms: list[Exp2ArmConfig] = []
    seen_ids: set[str] = set()
    seen_sigs: dict[tuple[Any, ...], str] = {}

    for entry in raw_arms:
        arm = _validate_exp2_arm(entry, base_pipeline_cfg=base_pipeline_cfg)
        if arm.arm_id in seen_ids:
            raise ConfigurationError(f"Duplicate arm_id in Exp2 config: {arm.arm_id!r}.")
        sig = arm.effective_signature(base_pipeline_cfg)
        if sig in seen_sigs:
            raise ConfigurationError(
                f"Duplicate effective Canny parameter configuration between {seen_sigs[sig]!r} "
                f"and {arm.arm_id!r}: {sig}"
            )
        seen_ids.add(arm.arm_id)
        seen_sigs[sig] = arm.arm_id
        parsed_arms.append(arm)

    baseline_id = str(raw.get("baseline_arm_id", "canny_median_multi_s033")).strip()
    if baseline_id not in seen_ids:
        raise ConfigurationError(f"baseline_arm_id={baseline_id!r} missing from configured arms.")
    exp1_ref_id = str(raw.get("exp1_reference_arm_id", "canny_otsu_multi_ap3_l1")).strip()
    if exp1_ref_id not in seen_ids:
        raise ConfigurationError(f"exp1_reference_arm_id={exp1_ref_id!r} missing from configured arms.")

    return Exp2Config(
        experiment_id=str(raw.get("experiment_id", "exp2_canny_parameters")),
        objective=str(raw.get("objective", "")).strip(),
        independent_variable=str(raw.get("independent_variable", "canny_parameter_arm")).strip(),
        controlled_variables=tuple(str(v) for v in raw.get("controlled_variables", [])),
        manifest_path=str(ds.get("manifest_path", "results/metrics/personal_dataset_manifest.json")),
        verify_manifest=bool(ds.get("verify_manifest", True)),
        expected_dataset_version=str(ds.get("expected_dataset_version", "1.0.0")),
        max_upload_size_mb=float(max_mb),
        coordinate_mode=coord_mode,
        bounds_tolerance_px=float(bounds_tol),
        metrics_dir=str(out.get("metrics_dir", "results/metrics/exp2")),
        plot_path=str(out.get("plot_path", "results/plots/exp2_canny_sensitivity.png")),
        comparisons_dir=str(out.get("comparisons_dir", "results/comparisons/exp2_edge_maps")),
        iou_thresholds=tuple(float(t) for t in thresholds),
        confidence_bins=tuple(float(b) for b in bins),
        stratification_fields=tuple(str(f) for f in strat_fields),
        baseline_arm_id=baseline_id,
        exp1_reference_arm_id=exp1_ref_id,
        arms=tuple(parsed_arms),
    )


def _build_comparison_row(
    arm: Exp2ArmConfig,
    report: dict[str, Any],
    *,
    baseline_row: dict[str, Any] | None = None,
    exp1_ref_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    std = report["standard_metrics"]
    clip = report["clipped_metrics"]
    tm = report["all_timings"]["stages"]
    ce = std["corner_localization_errors"]
    acc = std["accuracy_at_thresholds"]
    eff_canny = report["reproducibility"].get("effective_canny_params", arm.canny)

    row: dict[str, Any] = {
        "arm_id": arm.arm_id,
        "group": arm.group,
        "label": arm.label,
        "is_baseline": arm.is_baseline,
        "is_exp1_reference": arm.is_exp1_reference,
        "mode": eff_canny.get("mode"),
        "multi_channel_fusion": eff_canny.get("multi_channel_fusion"),
        "low_threshold": eff_canny.get("low_threshold"),
        "high_threshold": eff_canny.get("high_threshold"),
        "sigma": eff_canny.get("sigma"),
        "aperture_size": eff_canny.get("aperture_size"),
        "l2_gradient": eff_canny.get("l2_gradient"),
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
        "canny_mean_ms": tm["canny"]["mean_ms"],
        "total_pipeline_mean_ms": tm["total_pipeline"]["mean_ms"],
        "image_loading_mean_ms": tm["image_loading"]["mean_ms"],
        "delta_iou_vs_baseline": None,
        "delta_iou_vs_exp1_ref": None,
        "effective_config_sha256": report["reproducibility"]["effective_pipeline_config_sha256"],
    }
    if baseline_row is not None and row["mean_iou"] is not None and baseline_row["mean_iou"] is not None:
        row["delta_iou_vs_baseline"] = float(row["mean_iou"]) - float(baseline_row["mean_iou"])
    if exp1_ref_row is not None and row["mean_iou"] is not None and exp1_ref_row["mean_iou"] is not None:
        row["delta_iou_vs_exp1_ref"] = float(row["mean_iou"]) - float(exp1_ref_row["mean_iou"])
    return row


def _render_exp2_plot(rows: list[dict[str, Any]], plot_path: Path) -> None:
    """Save grouped Canny sensitivity charts for Groups A, B, and C."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    # Panel 1: Group A fixed thresholds
    grp_a = [r for r in rows if r["group"] == "A_fixed_thresholds"]
    if grp_a:
        labels_a = [f"({r['low_threshold']},{r['high_threshold']})" for r in grp_a]
        ious_a = [float(r["mean_iou"] or 0.0) for r in grp_a]
        acc_a = [float(r["acc_at_0.85"] or 0.0) for r in grp_a]
        xa = np.arange(len(grp_a))
        axes[0].bar(xa - 0.18, ious_a, 0.36, label="Mean IoU")
        axes[0].bar(xa + 0.18, acc_a, 0.36, label="Acc@0.85")
        axes[0].set_xticks(xa)
        axes[0].set_xticklabels(labels_a)
        axes[0].legend(fontsize=8)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Group A: Fixed Thresholds")
    axes[0].set_ylabel("Score")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Group B sigma x fusion
    grp_b = [r for r in rows if r["group"] == "B_sigma_x_fusion"]
    if grp_b:
        for fusion_flag, lbl, marker in ((False, "Single Gray", "o"), (True, "Multi-Channel (5ch)", "s")):
            sub = sorted([r for r in grp_b if r["multi_channel_fusion"] is fusion_flag], key=lambda x: float(x["sigma"] or 0.0))
            if sub:
                axes[1].plot(
                    [float(r["sigma"]) for r in sub],
                    [float(r["mean_iou"] or 0.0) for r in sub],
                    marker=marker,
                    label=lbl,
                )
        axes[1].legend(fontsize=8)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xlabel("Adaptive Median Sigma")
    axes[1].set_title("Group B: Sigma x Fusion")
    axes[1].grid(alpha=0.3)

    # Panel 3: Group C aperture x l2_gradient on adaptive_otsu
    grp_c = [r for r in rows if r["group"] == "C_aperture_x_l2"]
    if grp_c:
        labels_c = [f"ap={r['aperture_size']}\n{'L2' if r['l2_gradient'] else 'L1'}" for r in grp_c]
        ious_c = [float(r["mean_iou"] or 0.0) for r in grp_c]
        acc_c = [float(r["acc_at_0.85"] or 0.0) for r in grp_c]
        xc = np.arange(len(grp_c))
        axes[2].bar(xc - 0.18, ious_c, 0.36, label="Mean IoU")
        axes[2].bar(xc + 0.18, acc_c, 0.36, label="Acc@0.85")
        axes[2].set_xticks(xc)
        axes[2].set_xticklabels(labels_c, fontsize=8)
        axes[2].legend(fontsize=8)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("Group C: Aperture x L2 (Adaptive Otsu)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    tmp_path = plot_path.with_suffix(".tmp.png")
    fig.savefig(tmp_path, dpi=150)
    plt.close(fig)
    os.replace(tmp_path, plot_path)


def _save_visual_comparisons(
    *,
    sample_records: Sequence[Mapping[str, Any]],
    photos_dir: Path,
    selected_arms: Sequence[Exp2ArmConfig],
    base_pipeline_cfg: dict[str, Any],
    comparisons_dir: Path,
    max_upload_size_mb: float,
) -> list[str]:
    """Save Canny edge-map contact strips across representative samples and arms."""
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    # Render a clean 6-arm visual key set (sensitive fixed, single s033, baseline s033, Exp1 ref ap3/L1, ap5/L1, ap7/L2) or all <= 6
    visual_arms = [
        a for a in selected_arms
        if a.arm_id in {
            "canny_fixed_sensitive",
            "canny_fixed_strict",
            "canny_median_single_s033",
            "canny_median_multi_s033",
            "canny_otsu_multi_ap3_l1",
            "canny_otsu_multi_ap5_l1",
            "canny_otsu_multi_ap7_l2",
        }
    ]
    if not visual_arms:
        visual_arms = list(selected_arms)[:6]

    saved_paths: list[str] = []
    for rec in sample_records:
        sid = str(rec["sample_id"])
        img_path = photos_dir / str(rec["filename"])
        full_bgr, meta = load_image(
            img_path,
            config=base_pipeline_cfg,
            max_upload_size_mb=max_upload_size_mb,
            exif_auto_orient=True,
        )
        tiles: list[np.ndarray] = []
        tw, th = 280, 210
        for arm in visual_arms:
            arm_cfg = copy.deepcopy(base_pipeline_cfg)
            arm_cfg["edge_detection"]["canny"].update(arm.canny)
            frame = preprocess_frame(full_bgr, meta, config=arm_cfg)
            canny_res = detect_canny_edges(frame, config=arm_cfg)
            pad_px = frame.padding_px
            edge_2d = canny_res.edges[pad_px:-pad_px, pad_px:-pad_px] if pad_px > 0 else canny_res.edges
            tile = cv2.resize(cv2.cvtColor(edge_2d, cv2.COLOR_GRAY2BGR), (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, arm.arm_id[:26], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 220, 255), 1, cv2.LINE_AA)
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
        out_path = comparisons_dir / f"{sid}_canny_maps.png"
        ok, buf = cv2.imencode(".png", strip)
        if ok:
            tmp = out_path.with_suffix(".tmp.png")
            tmp.write_bytes(buf.tobytes())
            os.replace(tmp, out_path)
            saved_paths.append(out_path.as_posix())
    return saved_paths


def save_exp2_outputs(
    summary: dict[str, Any],
    arm_reports: dict[str, dict[str, Any]],
    *,
    metrics_dir: Path,
    plot_path: Path,
    comparisons_dir: Path,
    visual_paths: list[str],
) -> dict[str, Any]:
    """Persist Exp2 JSON summary, CSV table, per-arm reports, and plot paths."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = metrics_dir / "exp2_summary.json"
    table_csv_path = metrics_dir / "exp2_comparison_table.csv"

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

    _render_exp2_plot(rows, plot_path)
    return {
        "summary_json": summary_json_path.as_posix(),
        "comparison_csv": table_csv_path.as_posix(),
        "plot_path": plot_path.as_posix(),
        "comparisons_dir": comparisons_dir.as_posix(),
        "comparison_strips": visual_paths,
        "per_arm": per_arm_paths,
    }


def run_exp2_experiment(
    *,
    config_path: Path | str = DEFAULT_EXP2_CONFIG_PATH,
    arm_ids: Sequence[str] | None = None,
    photos_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
    metrics_dir: Path | str | None = None,
    plot_path: Path | str | None = None,
    comparisons_dir: Path | str | None = None,
    save_outputs: bool = True,
    max_visual_samples: int = 4,
) -> dict[str, Any]:
    """Execute Exp2 Canny sensitivity configurations via native ``evaluate_manifest_dataset``."""
    exp_cfg = load_exp2_config(config_path)
    base_pipeline_cfg = load_config(validate=True)

    eff_manifest_path = _resolve_path(exp_cfg.manifest_path)
    if not eff_manifest_path.exists():
        raise ScannerError(f"Frozen dataset manifest not found: {eff_manifest_path}")
    manifest = json.loads(eff_manifest_path.read_text(encoding="utf-8"))
    images = manifest.get("images", [])
    if not isinstance(images, list) or not images:
        raise ScannerError("Evaluation dataset manifest contains 0 images.")

    arm_lookup = {a.arm_id: a for a in exp_cfg.arms}
    if arm_ids is not None:
        selected_arms: list[Exp2ArmConfig] = []
        for aid in arm_ids:
            if aid not in arm_lookup:
                raise ConfigurationError(f"Unknown Exp2 arm_id={aid!r}; valid={list(arm_lookup.keys())}.")
            selected_arms.append(arm_lookup[aid])
    else:
        selected_arms = list(exp_cfg.arms)

    eval_cfg = EvaluationConfig(
        manifest_path=eff_manifest_path.as_posix(),
        verify_manifest=exp_cfg.verify_manifest,
        expected_dataset_version=exp_cfg.expected_dataset_version,
        output_dir=exp_cfg.metrics_dir,
        iou_thresholds=exp_cfg.iou_thresholds,
        confidence_bins=exp_cfg.confidence_bins,
        stratification_fields=exp_cfg.stratification_fields,
        max_upload_size_mb=exp_cfg.max_upload_size_mb,
        include_sobel=False,
        run_full_scan=False,
        enhance_on_scan=False,
        coordinate_mode=exp_cfg.coordinate_mode,
        bounds_tolerance_px=exp_cfg.bounds_tolerance_px,
    )

    arm_reports: dict[str, dict[str, Any]] = {}
    for arm in selected_arms:
        exp_def = ExperimentDefinition(
            experiment_id=f"{exp_cfg.experiment_id}:{arm.arm_id}",
            objective=arm.label,
            independent_variable=f"canny.{arm.canny.get('mode')}",
            controlled_variables=exp_cfg.controlled_variables,
            config_overrides={"edge_detection": {"canny": copy.deepcopy(arm.canny)}},
            dataset_manifest_version=exp_cfg.expected_dataset_version,
            result_subdir=arm.arm_id,
            status="ready",
        )
        rep = evaluate_manifest_dataset(
            manifest_path=eff_manifest_path,
            photos_dir=photos_dir,
            annotations_dir=annotations_dir,
            eval_config=eval_cfg,
            pipeline_config=base_pipeline_cfg,
            experiment=exp_def,
        )
        eff_canny = copy.deepcopy(base_pipeline_cfg["edge_detection"]["canny"])
        eff_canny.update(arm.canny)
        rep["reproducibility"]["effective_canny_params"] = eff_canny
        rep["reproducibility"]["arm_definition"] = arm.to_dict()
        arm_reports[arm.arm_id] = rep

    # Compute raw comparison rows, then attach reference deltas against Baseline & Exp1 Winner if run
    raw_rows = {arm.arm_id: _build_comparison_row(arm, arm_reports[arm.arm_id]) for arm in selected_arms}
    base_ref_row = raw_rows.get(exp_cfg.baseline_arm_id)
    exp1_ref_row = raw_rows.get(exp_cfg.exp1_reference_arm_id)
    comparison_rows = [
        _build_comparison_row(
            arm,
            arm_reports[arm.arm_id],
            baseline_row=base_ref_row,
            exp1_ref_row=exp1_ref_row,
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
            "exp2_config_sha256": _canonical_sha256(exp_cfg.to_dict()),
            "controlled_baseline_sha256": _canonical_sha256(base_pipeline_cfg),
            "baseline_arm_id": exp_cfg.baseline_arm_id,
            "exp1_reference_arm_id": exp_cfg.exp1_reference_arm_id,
            "image_count": first_rep["image_count"],
            "arms_executed": [a.arm_id for a in selected_arms],
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_environment": inspect_environment(),
            "metric_definitions": build_metric_definitions(),
            "manifest_verification": first_rep["manifest_verification"],
        },
        "comparison_table": comparison_rows,
    }

    output_paths: dict[str, Any] = {}
    if save_outputs:
        eff_metrics_dir = _resolve_path(metrics_dir) if metrics_dir is not None else _resolve_path(exp_cfg.metrics_dir)
        eff_plot_path = _resolve_path(plot_path) if plot_path is not None else _resolve_path(exp_cfg.plot_path)
        eff_comp_dir = _resolve_path(comparisons_dir) if comparisons_dir is not None else _resolve_path(exp_cfg.comparisons_dir)
        eff_photos_dir = (
            _resolve_path(photos_dir)
            if photos_dir is not None
            else _resolve_path(get_config_value(base_pipeline_cfg, "experiments.dataset_paths.personal_photos", "data/raw/personal_photos"))
        )
        ordered_records = sorted(images, key=lambda r: (str(r.get("sample_id", "")), str(r.get("filename", ""))))
        visual_paths = _save_visual_comparisons(
            sample_records=ordered_records[: max(0, int(max_visual_samples))],
            photos_dir=eff_photos_dir,
            selected_arms=selected_arms,
            base_pipeline_cfg=base_pipeline_cfg,
            comparisons_dir=eff_comp_dir,
            max_upload_size_mb=exp_cfg.max_upload_size_mb,
        )
        output_paths = save_exp2_outputs(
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
    parser = argparse.ArgumentParser(description="Phase 11 Exp2 Canny Parameter Sensitivity Runner.")
    parser.add_argument("--config", default=str(DEFAULT_EXP2_CONFIG_PATH), help="Path to exp2 YAML config.")
    parser.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm IDs to execute.")
    parser.add_argument("--no-save", action="store_true", help="Run evaluation without writing result files.")
    args = parser.parse_args(argv)

    try:
        res = run_exp2_experiment(
            config_path=args.config,
            arm_ids=args.arms,
            save_outputs=(not args.no_save),
        )
    except (ConfigurationError, ScannerError, GeometryError) as exc:
        print(f"EXP2 FAILED: {exc}")
        return 1

    print("EXP2 COMPLETED:")
    for row in res["summary"]["comparison_table"]:
        print(
            f"  {row['arm_id']:28s} valid={row['valid_detection_rate']:.3f} "
            f"mean_iou={row['mean_iou']:.4f} acc85={row['acc_at_0.85']:.3f} "
            f"ms={row['total_pipeline_mean_ms']:.2f}"
        )
    return 0


__all__ = [
    "APPROVED_EXP2_ARM_IDS",
    "DEFAULT_EXP2_CONFIG_PATH",
    "Exp2ArmConfig",
    "Exp2Config",
    "load_exp2_config",
    "main",
    "run_exp2_experiment",
    "save_exp2_outputs",
]


if __name__ == "__main__":
    raise SystemExit(main())
