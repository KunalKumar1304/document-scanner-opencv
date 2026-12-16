"""Dataset-level evaluation runner for the frozen Phase 11 personal baseline.

Verifies the frozen dataset manifest prior to evaluation, runs the unmodified
or experiment-configured ``DocumentScannerPipeline`` via
``src.scanner.evaluator.evaluate_manifest_dataset``, and persists deterministic
JSON, CSV, and Markdown outputs under ``results/metrics/evaluation/``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.scanner.evaluator import (  # noqa: E402
    EvaluationConfig,
    ExperimentDefinition,
    evaluate_manifest_dataset,
    load_evaluation_config,
)
from src.utils.exceptions import ConfigurationError, ScannerError  # noqa: E402
from src.utils.paths import get_project_root  # noqa: E402


DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "experiments" / "configs" / "evaluation_config.yaml"


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _resolve_experiment(eval_cfg: EvaluationConfig, experiment_id: str) -> ExperimentDefinition:
    """Resolve and validate ``experiment_id`` against loaded protocol definitions."""
    if not eval_cfg.experiments:
        if experiment_id == "baseline":
            return ExperimentDefinition(
                experiment_id="baseline",
                objective="Default configuration evaluation",
                independent_variable="none",
                controlled_variables=(),
                config_overrides={},
                dataset_manifest_version=eval_cfg.expected_dataset_version,
                result_subdir="baseline",
                status="ready",
            )
        raise ConfigurationError(f"Unknown experiment_id={experiment_id!r}; no experiments configured.")

    if experiment_id not in eval_cfg.experiments:
        raise ConfigurationError(
            f"Unknown experiment_id={experiment_id!r}; available: {sorted(eval_cfg.experiments.keys())}."
        )
    exp = eval_cfg.experiments[experiment_id]
    if exp.status == "pending_authoritative_definition":
        raise ConfigurationError(
            f"Experiment {experiment_id!r} has status='pending_authoritative_definition' "
            "because authoritative parameter sweeps are not yet defined."
        )
    return exp


def _render_markdown_summary(report: dict[str, Any]) -> str:
    """Render concise human-readable evaluation summary from computed results."""
    repro = report["reproducibility"]
    std = report["standard_metrics"]
    clip = report["clipped_metrics"]
    timings = report["all_timings"]["stages"]
    acc = std["accuracy_at_thresholds"]
    ce = std["corner_localization_errors"]

    def _fmt(val: float | None, decimals: int = 4) -> str:
        return "unavailable" if val is None else f"{val:.{decimals}f}"

    lines = [
        "# Dataset Evaluation Summary",
        "",
        "## 1. Reproducibility Metadata",
        "",
        f"- **Dataset Name:** `{repro['dataset_name']}`",
        f"- **Dataset Version:** `{repro['dataset_version']}`",
        f"- **Manifest SHA-256:** `{repro['manifest_sha256']}`",
        f"- **Experiment ID:** `{repro['experiment_id']}`",
        f"- **Pipeline Config SHA-256:** `{repro['effective_pipeline_config_sha256']}`",
        f"- **Images Evaluated:** `{repro['image_count']['total']}` (`{repro['image_count']['standard']}` standard, `{repro['image_count']['clipped']}` clipped)",
        f"- **Evaluation Date (UTC):** `{repro['evaluation_date_utc']}`",
        "",
        "## 2. Standard Four-Corner Metrics",
        "",
        f"- **Valid Detection Rate:** `{_fmt(std['valid_detection_rate'])}` (`{std['detection_outcomes']['valid_success']}/{std['total_samples']}`)",
        f"- **Mean IoU (all standard):** `{_fmt(std['iou']['all_samples']['mean'])}`",
        f"- **Median IoU (all standard):** `{_fmt(std['iou']['all_samples']['median'])}`",
    ]
    for k, v in sorted(acc.items()):
        lines.append(f"- **{k}:** `{_fmt(v)}`")

    lines.extend(
        [
            f"- **Mean Corner Error (MCE, valid only):** `{_fmt(ce['mce_px']['mean'], 2)} px` (`n={ce['valid_prediction_count']}`, excluded=`{ce['excluded_failed_or_invalid_count']}`)",
            f"- **Normalized MCE (NMCE, valid only):** `{_fmt(ce['nmce']['mean'], 6)}`",
            "",
            "## 3. Clipped Document Summary (Excluded from Standard 4-Corner Metrics)",
            "",
            f"- **Clipped Count:** `{clip['total_clipped']}`",
            f"- **Detection Outcomes:** `{clip['detection_outcomes']}`",
            f"- **Flagged `needs_manual_review`:** `{clip['flagged_needs_manual_review_count']}/{clip['total_clipped']}`",
            "",
            "## 4. Processing Time Summary (ms)",
            "",
            "| Stage | Status | Available | Mean (ms) | Median (ms) | P95 (ms) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stage_name, st_info in timings.items():
        lines.append(
            f"| `{stage_name}` | `{st_info['status']}` | {st_info['available_count']}/{report['reproducibility']['image_count']['total']} | "
            f"{_fmt(st_info['mean_ms'], 2)} | {_fmt(st_info['median_ms'], 2)} | {_fmt(st_info['p95_ms'], 2)} |"
        )
    return "\n".join(lines) + "\n"


def save_evaluation_outputs(report: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write deterministic JSON, CSV, and Markdown evaluation artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = output_dir / "evaluation_report.json"
    samples_csv_path = output_dir / "per_sample_metrics.csv"
    condition_csv_path = output_dir / "condition_summary.csv"
    summary_md_path = output_dir / "evaluation_summary.md"

    _atomic_write_text(report_json_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(summary_md_path, _render_markdown_summary(report))

    sample_fields = [
        "sample_id",
        "filename",
        "is_clipped",
        "outcome",
        "is_valid_prediction",
        "pipeline_success",
        "fallback_used",
        "selected_source",
        "confidence",
        "is_confident",
        "needs_manual_review",
        "iou",
        "mce_px",
        "max_ce_px",
        "rmse_px",
        "nmce",
        "image_loading_ms",
        "preprocessing_ms",
        "canny_ms",
        "morphology_ms",
        "contours_ms",
        "hough_ms",
        "scoring_ms",
        "detection_ms",
        "transformation_ms",
        "enhancement_ms",
        "total_pipeline_ms",
    ]
    samples_buf: list[dict[str, Any]] = []
    for s in report["samples"]:
        ce = s.get("corner_errors") or {}
        tm = s.get("timings_ms") or {}
        samples_buf.append(
            {
                "sample_id": s["sample_id"],
                "filename": s["filename"],
                "is_clipped": s["is_clipped"],
                "outcome": s["outcome"],
                "is_valid_prediction": s["is_valid_prediction"],
                "pipeline_success": s["pipeline_success"],
                "fallback_used": s["fallback_used"],
                "selected_source": s["selected_source"],
                "confidence": s["confidence"],
                "is_confident": s["is_confident"],
                "needs_manual_review": s["needs_manual_review"],
                "iou": s["iou"],
                "mce_px": ce.get("mce_px"),
                "max_ce_px": ce.get("max_ce_px"),
                "rmse_px": ce.get("rmse_px"),
                "nmce": ce.get("nmce"),
                "image_loading_ms": tm.get("image_loading"),
                "preprocessing_ms": tm.get("preprocessing"),
                "canny_ms": tm.get("canny"),
                "morphology_ms": tm.get("morphology"),
                "contours_ms": tm.get("contours"),
                "hough_ms": tm.get("hough"),
                "scoring_ms": tm.get("scoring"),
                "detection_ms": tm.get("detection"),
                "transformation_ms": tm.get("transformation"),
                "enhancement_ms": tm.get("enhancement"),
                "total_pipeline_ms": tm.get("total_pipeline"),
            }
        )

    tmp_samples = samples_csv_path.with_suffix(".csv.tmp")
    with tmp_samples.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=sample_fields)
        writer.writeheader()
        writer.writerows(samples_buf)
    os.replace(tmp_samples, samples_csv_path)

    cond_fields = [
        "condition",
        "stratum",
        "sample_count",
        "valid_detection_rate",
        "fallback_rate",
        "mean_iou",
        "median_iou",
        "mean_mce_px",
        "mean_nmce",
    ]
    cond_rows: list[dict[str, Any]] = []
    for cond_name, strata in sorted(report["condition_wise_metrics"].items()):
        if cond_name == "standard_vs_clipped":
            continue
        for stratum_val, metrics in sorted(strata.items()):
            cond_rows.append(
                {
                    "condition": cond_name,
                    "stratum": stratum_val,
                    "sample_count": metrics["sample_count"],
                    "valid_detection_rate": metrics["valid_detection_rate"],
                    "fallback_rate": metrics["fallback_rate"],
                    "mean_iou": metrics["mean_iou"],
                    "median_iou": metrics["median_iou"],
                    "mean_mce_px": metrics["mean_mce_px"],
                    "mean_nmce": metrics["mean_nmce"],
                }
            )

    tmp_cond = condition_csv_path.with_suffix(".csv.tmp")
    with tmp_cond.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cond_fields)
        writer.writeheader()
        writer.writerows(cond_rows)
    os.replace(tmp_cond, condition_csv_path)

    return {
        "evaluation_report_json": report_json_path,
        "per_sample_metrics_csv": samples_csv_path,
        "condition_summary_csv": condition_csv_path,
        "evaluation_summary_md": summary_md_path,
    }


def run_evaluation(
    *,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    experiment_id: str = "baseline",
    output_dir: Path | str | None = None,
    photos_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
    run_full_scan: bool | None = None,
    include_sobel: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Run reproducible dataset evaluation and persist artifacts under ``results/``."""
    eval_cfg = load_evaluation_config(config_path)
    if run_full_scan is not None:
        eval_cfg = replace(eval_cfg, run_full_scan=bool(run_full_scan))
    if include_sobel is not None:
        eval_cfg = replace(eval_cfg, include_sobel=bool(include_sobel))

    exp = _resolve_experiment(eval_cfg, experiment_id)
    report = evaluate_manifest_dataset(
        manifest_path=eval_cfg.manifest_path,
        photos_dir=photos_dir,
        annotations_dir=annotations_dir,
        eval_config=eval_cfg,
        experiment=exp,
    )

    if output_dir is not None:
        target_dir = Path(output_dir)
    else:
        base_out = Path(eval_cfg.output_dir)
        if not base_out.is_absolute():
            base_out = get_project_root() / base_out
        target_dir = base_out / (exp.result_subdir or exp.experiment_id)

    saved = save_evaluation_outputs(report, target_dir)
    return report, saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Step 6 Reproducible Dataset Evaluation Runner.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to evaluation YAML configuration.",
    )
    parser.add_argument(
        "--experiment-id",
        default="baseline",
        help="Registered experiment ID in evaluation config (default: baseline).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional explicit output directory for evaluation artifacts.",
    )
    parser.add_argument(
        "--run-full-scan",
        action="store_true",
        default=None,
        help="Also execute perspective transformation and enhancement per sample.",
    )
    parser.add_argument(
        "--include-sobel",
        action="store_true",
        default=None,
        help="Also collect Sobel gradient stage timings during detection.",
    )
    args = parser.parse_args(argv)

    try:
        report, saved = run_evaluation(
            config_path=args.config,
            experiment_id=args.experiment_id,
            output_dir=args.output_dir,
            run_full_scan=args.run_full_scan,
            include_sobel=args.include_sobel,
        )
    except (ConfigurationError, ScannerError) as exc:
        print(f"EVALUATION FAILED: {exc}")
        return 1

    std = report["standard_metrics"]
    print("EVALUATION COMPLETED:")
    print(f"  Experiment   : {report['reproducibility']['experiment_id']}")
    print(f"  Manifest SHA : {report['reproducibility']['manifest_sha256']}")
    print(f"  Valid Rate   : {std['valid_detection_rate']:.4f}")
    print(f"  Mean IoU     : {std['iou']['all_samples']['mean']:.4f}")
    print(f"  Report JSON  : {saved['evaluation_report_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
