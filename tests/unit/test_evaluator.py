"""Comprehensive unit tests for Phase 11 Step 6 evaluation engine & protocol."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import pytest
import yaml

from experiments.annotate_personal_dataset import (
    BACKGROUND_TYPES,
    DOCUMENT_ORIENTATIONS,
    LIGHTING_CONDITIONS,
    POSITION_CATEGORIES,
    detect_boundary_edges,
    extract_exif_metadata,
)
from experiments.evaluate_dataset import (
    DEFAULT_CONFIG_PATH,
    main as evaluate_main,
    run_evaluation,
)
from experiments.freeze_personal_dataset import (
    FreezeConfig,
    _compute_image_dhash_hex,
    freeze_personal_dataset,
)
from src.preprocessing.loader import load_image
from src.scanner.evaluator import (
    AUTHORITATIVE_EXPERIMENT_DIRS,
    EvaluationConfig,
    ExperimentDefinition,
    aggregate_by_condition,
    aggregate_clipped_metrics,
    aggregate_standard_metrics,
    aggregate_timings,
    compute_corner_localization_metrics,
    compute_quad_iou_strict,
    evaluate_detection_sample,
    evaluate_manifest_dataset,
    load_evaluation_config,
    validate_convex_quad,
    validate_experiment_definition,
)
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, GeometryError, ScannerError
from src.utils.types import DetectionResult, PipelineArtifacts, QuadCandidate


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _det_ok(
    corners: np.ndarray | None,
    *,
    confidence: float = 0.85,
    is_confident: bool = True,
    needs_manual_review: bool = False,
    source: str = "contour_raw",
    touches_boundary: bool = False,
    is_clipped: bool = False,
    success: bool = True,
    fallback_used: bool = False,
) -> DetectionResult:
    cand = QuadCandidate(corners=corners.copy(), source=source) if corners is not None else None
    return DetectionResult(
        success=success,
        corners_working=corners.copy() if corners is not None else None,
        corners_full_res=corners.copy() if corners is not None else None,
        confidence=confidence,
        is_confident=is_confident,
        needs_manual_review=needs_manual_review,
        touches_boundary=touches_boundary,
        is_clipped=is_clipped,
        selected_candidate=cand,
        fallback_used=fallback_used,
    )


def test_iou_perfect_zero_and_partial_overlap() -> None:
    gt = _rect(100.0, 100.0, 200.0, 200.0)  # 100x100

    # 1. Perfect match (even when cyclically shifted)
    shifted = np.roll(gt, shift=2, axis=0)
    iou_perf, valid_perf, err_perf = compute_quad_iou_strict(
        shifted, gt, image_width=400, image_height=400
    )
    assert valid_perf is True
    assert err_perf is None
    assert iou_perf == pytest.approx(1.0, abs=1e-7)

    # 2. Disjoint zero overlap
    disjoint = _rect(250.0, 250.0, 350.0, 350.0)
    iou_zero, valid_zero, _ = compute_quad_iou_strict(
        disjoint, gt, image_width=400, image_height=400
    )
    assert valid_zero is True
    assert iou_zero == pytest.approx(0.0, abs=1e-9)

    # 3. Exact partial overlap: shifted x by +50 => intersection 50*100 = 5000, union 15000 => 1/3
    partial = _rect(150.0, 100.0, 250.0, 200.0)
    iou_part, valid_part, _ = compute_quad_iou_strict(
        partial, gt, image_width=400, image_height=400
    )
    assert valid_part is True
    assert iou_part == pytest.approx(1.0 / 3.0, abs=1e-5)


def test_invalid_polygons_rejected_with_zero_iou() -> None:
    gt = _rect(50.0, 50.0, 250.0, 250.0)

    # Bowtie self-intersecting quad overlapping GT bounding box
    bowtie = np.array([[50.0, 50.0], [250.0, 250.0], [250.0, 50.0], [50.0, 250.0]])
    iou_b, ok_b, reason_b = compute_quad_iou_strict(bowtie, gt, image_width=400, image_height=400)
    assert ok_b is False and iou_b == 0.0 and "invalid_convex_quad" in str(reason_b)

    # Concave dart quadrilateral
    concave = np.array([[50.0, 50.0], [250.0, 50.0], [150.0, 120.0], [150.0, 250.0]])
    iou_c, ok_c, _ = compute_quad_iou_strict(concave, gt, image_width=400, image_height=400)
    assert ok_c is False and iou_c == 0.0

    # Non-finite and wrong shape and out-of-bounds
    nan_quad = np.array([[50.0, 50.0], [np.nan, 50.0], [250.0, 250.0], [50.0, 250.0]])
    assert compute_quad_iou_strict(nan_quad, gt, image_width=400, image_height=400)[:2] == (0.0, False)
    assert compute_quad_iou_strict([[0, 0], [10, 0], [10, 10]], gt, image_width=400, image_height=400)[:2] == (0.0, False)
    oob = _rect(-25.0, 50.0, 250.0, 250.0)
    assert validate_convex_quad(oob, image_width=400, image_height=400)[1] == "coordinates_out_of_image_bounds"

    # Malformed GT raises GeometryError rather than silently returning 0
    with pytest.raises(GeometryError):
        compute_quad_iou_strict(gt, bowtie, image_width=400, image_height=400)


def test_missing_failed_and_fallback_failures_receive_zero_iou() -> None:
    gt = _rect(80.0, 80.0, 320.0, 320.0)

    # Missing prediction even if success=True
    res_missing = evaluate_detection_sample(
        _det_ok(None, success=True, fallback_used=False),
        sample_id="s1",
        filename="s1.jpg",
        image_width=400,
        image_height=400,
        gt_corners=gt,
    )
    assert res_missing.outcome == "missing_prediction"
    assert res_missing.is_valid_prediction is False
    assert res_missing.iou == 0.0
    assert res_missing.corner_errors is None

    # Failed detection
    res_fail = evaluate_detection_sample(
        _det_ok(gt, success=False, fallback_used=False, confidence=0.1),
        sample_id="s2",
        filename="s2.jpg",
        image_width=400,
        image_height=400,
        gt_corners=gt,
    )
    assert res_fail.outcome == "failed_detection"
    assert res_fail.iou == 0.0
    assert res_fail.corner_errors is None

    # Synthetic 10% inset fallback quad overlapping GT perfectly MUST STILL get IoU = 0.0!
    res_fb = evaluate_detection_sample(
        _det_ok(gt, success=False, fallback_used=True, confidence=0.0),
        sample_id="s3",
        filename="s3.jpg",
        image_width=400,
        image_height=400,
        gt_corners=gt,
    )
    assert res_fb.outcome == "fallback_failure"
    assert res_fb.iou == 0.0
    assert res_fb.corner_errors is None


def test_dihedral_corner_ordering_and_exact_error_metrics() -> None:
    gt = _rect(100.0, 100.0, 400.0, 300.0)

    # Cyclic shift (starting from BR)
    pred_cyclic = np.roll(gt, shift=2, axis=0)
    ce_cyc = compute_corner_localization_metrics(pred_cyclic, gt, image_width=800, image_height=600)
    assert ce_cyc.mce_px == pytest.approx(0.0, abs=1e-9)
    assert ce_cyc.max_ce_px == pytest.approx(0.0, abs=1e-9)
    assert ce_cyc.rmse_px == pytest.approx(0.0, abs=1e-9)
    assert ce_cyc.nmce == pytest.approx(0.0, abs=1e-9)
    assert ce_cyc.alignment_reversed is False
    assert ce_cyc.alignment_shift == 2

    # Reversed ordering (CCW) + cyclic shift
    pred_rev = np.roll(gt[::-1], shift=1, axis=0)
    ce_rev = compute_corner_localization_metrics(pred_rev, gt, image_width=800, image_height=600)
    assert ce_rev.mce_px == pytest.approx(0.0, abs=1e-9)
    assert ce_rev.alignment_reversed is True

    # Non-uniform displacement on corners: [0, 5, 5, 10] distances (e.g. (3,4) gives norm=5, (6,8) gives norm=10)
    pred_shift = gt.copy()
    pred_shift[1] += [3.0, 4.0]   # d=5
    pred_shift[2] += [0.0, 5.0]   # d=5
    pred_shift[3] += [-6.0, 8.0]  # d=10
    ce = compute_corner_localization_metrics(pred_shift, gt, image_width=800, image_height=600)
    expected_mce = (0.0 + 5.0 + 5.0 + 10.0) / 4.0
    expected_rmse = math.sqrt((0.0 + 25.0 + 25.0 + 100.0) / 4.0)
    expected_diag = math.hypot(800.0, 600.0)  # 1000.0
    assert ce.mce_px == pytest.approx(expected_mce, abs=1e-9)
    assert ce.max_ce_px == pytest.approx(10.0, abs=1e-9)
    assert ce.rmse_px == pytest.approx(expected_rmse, abs=1e-9)
    assert ce.nmce == pytest.approx(expected_mce / expected_diag, abs=1e-9)


def test_accuracy_thresholds_denominator_includes_failures() -> None:
    gt = _rect(100.0, 100.0, 200.0, 200.0)  # 100x100 => area 10,000

    # Construct exact IoUs cleanly via horizontal shift:
    # For 100x100 shifted dx: inter = (100-dx)*100, union = 10000 + 100*dx => IoU = (100-dx)/(100+dx)
    # Solve (100-dx)/(100+dx) = tau => dx = 100*(1-tau)/(1+tau)
    def _shifted_iou_quad(target_iou: float) -> np.ndarray:
        dx = 100.0 * (1.0 - target_iou) / (1.0 + target_iou)
        return _rect(100.0 + dx, 100.0, 200.0 + dx, 200.0)

    s1 = evaluate_detection_sample(
        _det_ok(_shifted_iou_quad(0.95), confidence=0.92),
        sample_id="s1", filename="1.jpg", image_width=500, image_height=500, gt_corners=gt,
    )
    s2 = evaluate_detection_sample(
        _det_ok(_shifted_iou_quad(0.87), confidence=0.82),
        sample_id="s2", filename="2.jpg", image_width=500, image_height=500, gt_corners=gt,
    )
    s3 = evaluate_detection_sample(
        _det_ok(_shifted_iou_quad(0.76), confidence=0.65),
        sample_id="s3", filename="3.jpg", image_width=500, image_height=500, gt_corners=gt,
    )
    # Fallback failure remains in denominator (4th sample -> total 4)
    s4 = evaluate_detection_sample(
        _det_ok(gt, success=False, fallback_used=True, confidence=0.0),
        sample_id="s4", filename="4.jpg", image_width=500, image_height=500, gt_corners=gt,
    )

    agg = aggregate_standard_metrics([s1, s2, s3, s4])
    assert agg["total_samples"] == 4
    assert agg["accuracy_at_thresholds"]["acc_at_0.75"] == pytest.approx(3.0 / 4.0)
    assert agg["accuracy_at_thresholds"]["acc_at_0.85"] == pytest.approx(2.0 / 4.0)
    assert agg["accuracy_at_thresholds"]["acc_at_0.90"] == pytest.approx(1.0 / 4.0)
    assert agg["fallback_rate"] == pytest.approx(0.25)
    # Corner errors must ONLY average the 3 valid predictions, excluding s4
    assert agg["corner_localization_errors"]["valid_prediction_count"] == 3
    assert agg["corner_localization_errors"]["excluded_failed_or_invalid_count"] == 1


def test_confidence_vs_iou_and_timing_unavailability() -> None:
    gt = _rect(100.0, 100.0, 200.0, 200.0)
    art_with_stages = PipelineArtifacts(
        stage_timings_ms={
            "preprocessing": 10.0,
            "canny": 5.0,
            "morphology": 3.0,
            "contours": 4.0,
            "scoring": 2.0,
            "detection": 14.0,
            # hough, sobel, transformation, enhancement deliberately absent
        }
    )
    art_with_hough = PipelineArtifacts(
        stage_timings_ms={
            "preprocessing": 12.0,
            "canny": 6.0,
            "morphology": 4.0,
            "contours": 5.0,
            "hough": 8.0,
            "scoring": 3.0,
            "detection": 20.0,
        }
    )

    s_hi = evaluate_detection_sample(
        _det_ok(gt, confidence=0.95, is_confident=True, needs_manual_review=False),
        sample_id="s1", filename="1.jpg", image_width=400, image_height=400, gt_corners=gt,
        artifacts=art_with_stages, image_loading_ms=25.0, total_pipeline_ms=30.0,
    )
    s_lo = evaluate_detection_sample(
        _det_ok(_rect(120.0, 100.0, 220.0, 200.0), confidence=0.35, is_confident=False, needs_manual_review=True, source="hough_lines"),
        sample_id="s2", filename="2.jpg", image_width=400, image_height=400, gt_corners=gt,
        artifacts=art_with_hough, image_loading_ms=35.0, total_pipeline_ms=40.0,
    )

    assert s_hi.timings_ms["hough"] is None
    assert s_hi.timings_ms["transformation"] is None
    assert s_hi.timings_ms["sobel"] is None

    agg = aggregate_standard_metrics([s_hi, s_lo])
    assert agg["detection_outcomes"]["hough_selected_count"] == 1
    conf_iou = agg["confidence_vs_iou"]
    assert conf_iou["pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert conf_iou["spearman_rho"] == pytest.approx(1.0, abs=1e-6)
    assert conf_iou["by_is_confident"]["confident"]["mean_iou"] == pytest.approx(1.0)
    assert conf_iou["by_is_confident"]["not_confident"]["mean_iou"] < 1.0

    tm = aggregate_timings([s_hi, s_lo])["stages"]
    assert tm["image_loading"]["mean_ms"] == pytest.approx(30.0)
    assert tm["total_pipeline"]["mean_ms"] == pytest.approx(35.0)
    assert tm["hough"]["status"] == "partial"
    assert tm["hough"]["available_count"] == 1
    assert tm["hough"]["mean_ms"] == pytest.approx(8.0)  # Must NOT average in 0.0 for s_hi!
    assert tm["transformation"]["status"] == "unavailable"
    assert tm["transformation"]["mean_ms"] is None


def test_clipped_documents_and_condition_stratification() -> None:
    gt_std = _rect(100.0, 100.0, 300.0, 300.0)
    # Clipped 5-vertex GT polygon
    gt_clip = [[0.0, 50.0], [200.0, 50.0], [200.0, 250.0], [0.0, 250.0], [0.0, 150.0]]

    s_std1 = evaluate_detection_sample(
        _det_ok(gt_std, confidence=0.88),
        sample_id="std1", filename="std1.jpg", image_width=500, image_height=500, gt_corners=gt_std,
        attributes={"lighting_condition": "bright_even", "position_category": "center"},
    )
    s_std2 = evaluate_detection_sample(
        _det_ok(None, success=False, fallback_used=True, confidence=0.0),
        sample_id="std2", filename="std2.jpg", image_width=500, image_height=500, gt_corners=gt_std,
        attributes={"lighting_condition": "low_light", "position_category": "left"},
    )
    s_clip = evaluate_detection_sample(
        _det_ok(gt_std, confidence=0.42, is_confident=False, needs_manual_review=True, is_clipped=True),
        sample_id="clip1", filename="clip1.jpg", image_width=500, image_height=500,
        gt_corners=gt_clip, is_clipped=True, gt_clipped_edges=["left"],
    )

    assert s_clip.iou is None
    assert s_clip.acc_at_thresholds is None
    assert s_clip.corner_errors is None
    assert s_clip.gt_vertex_count == 5

    clip_agg = aggregate_clipped_metrics([s_clip])
    assert clip_agg["total_clipped"] == 1
    assert clip_agg["standard_4_corner_metrics_excluded"] is True
    assert clip_agg["flagged_is_clipped_count"] == 1
    assert clip_agg["flagged_needs_manual_review_count"] == 1

    cond = aggregate_by_condition(
        [s_std1, s_std2],
        [s_clip],
        stratification_fields=("lighting_condition", "position_category"),
    )
    assert cond["lighting_condition"]["bright_even"]["mean_iou"] == pytest.approx(1.0)
    assert cond["lighting_condition"]["low_light"]["mean_iou"] == pytest.approx(0.0)
    assert cond["standard_vs_clipped"]["standard"]["four_corner_evaluated"] is True
    assert cond["standard_vs_clipped"]["clipped"]["four_corner_evaluated"] is False


def test_empty_dataset_and_invalid_experiment_configs(tmp_path: Path) -> None:
    # Empty aggregation safe
    empty_agg = aggregate_standard_metrics([])
    assert empty_agg["total_samples"] == 0
    assert empty_agg["valid_detection_rate"] is None

    # Empty manifest dataset aborted cleanly
    empty_manifest = tmp_path / "empty_manifest.json"
    empty_manifest.write_text(json.dumps({"images": []}), encoding="utf-8")
    with pytest.raises(ScannerError, match="empty"):
        evaluate_manifest_dataset(
            manifest_path=empty_manifest,
            eval_config=EvaluationConfig(verify_manifest=False),
        )

    # Invalid YAML / missing config
    with pytest.raises(ConfigurationError):
        load_evaluation_config(tmp_path / "missing.yaml")

    bad_cfg_path = tmp_path / "bad_eval.yaml"
    bad_cfg_path.write_text("iou_thresholds: [0.90, 0.75]\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="increasing"):
        load_evaluation_config(bad_cfg_path)

    bad_bins_path = tmp_path / "bad_bins.yaml"
    bad_bins_path.write_text("confidence_bins: [0.0, 0.5, 0.5, 1.0]\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="increasing"):
        load_evaluation_config(bad_bins_path)

    # Invalid Phase 5 scoring weights override must fail validate_config
    base_cfg = load_config(validate=True)
    with pytest.raises(ConfigurationError):
        validate_experiment_definition(
            "bad_weights",
            {
                "objective": "Bad weight test",
                "independent_variable": "weights",
                "controlled_variables": [],
                "config_overrides": {
                    "detection": {
                        "scoring": {
                            "weights": {
                                "edge_support": 0.90,
                                "rectangularity": 0.90,
                                "contrast": 0.0,
                                "angle_orthogonality": 0.0,
                                "area_prior": 0.0,
                            }
                        }
                    }
                },
            },
            base_config=base_cfg,
        )

    # Authoritative config exists: baseline & Exp1-Exp6 are all ready
    repo_eval_cfg = load_evaluation_config(DEFAULT_CONFIG_PATH)
    assert set(AUTHORITATIVE_EXPERIMENT_DIRS.keys()).issubset(set(repo_eval_cfg.experiments.keys()))
    assert repo_eval_cfg.experiments["baseline"].status == "ready"
    assert repo_eval_cfg.experiments["exp1"].status == "ready"
    assert repo_eval_cfg.experiments["exp2"].status == "ready"
    assert repo_eval_cfg.experiments["exp3"].status == "ready"
    assert repo_eval_cfg.experiments["exp4"].status == "ready"
    assert repo_eval_cfg.experiments["exp5"].status == "ready"
    assert repo_eval_cfg.experiments["exp6"].status == "ready"

    # Synthetic pending experiment rejection check remains preserved
    raw_eval_yaml = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw_eval_yaml["experiments"]["exp6"]["status"] = "pending_authoritative_definition"
    pending_cfg_path = tmp_path / "pending_eval.yaml"
    pending_cfg_path.write_text(yaml.safe_dump(raw_eval_yaml, sort_keys=False), encoding="utf-8")
    assert evaluate_main(["--config", str(pending_cfg_path), "--experiment-id", "exp6"]) == 1


def _build_synthetic_frozen_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create a synthetic 4-image frozen dataset (3 standard + 1 clipped, EXIF 1 & 6)."""
    photos_dir = tmp_path / "data" / "raw" / "personal_photos"
    ann_dir = tmp_path / "data" / "annotations"
    manifest_path = tmp_path / "results" / "metrics" / "personal_dataset_manifest.json"
    report_path = tmp_path / "results" / "metrics" / "personal_dataset_freeze_report.md"
    photos_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    # Place distinct bright documents in varied positions + distinct large-scale background patterns
    raw_rects = [
        (160, 100, 480, 380),  # center
        (40, 80, 320, 390),    # left-shifted
        (300, 70, 600, 400),   # right-shifted
        (0, 90, 420, 390),     # clipped on left edge
    ]
    for idx in range(4):
        sample_id = f"synth_{idx + 1:04d}"
        filename = f"doc_{idx + 1:04d}.jpg"
        exif_tag = 6 if (idx % 2 == 1) else 1

        raw_h, raw_w = 480, 640
        rng = np.random.default_rng(seed=10_000 + idx * 7919)
        bg_grid = rng.integers(10, 75, size=(8, 9, 3), dtype=np.uint8)
        canvas = np.asarray(
            Image.fromarray(bg_grid, mode="RGB").resize((raw_w, raw_h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )[:, :, ::-1].copy()
        x0, y0, x1, y1 = raw_rects[idx]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (242, 242, 242), thickness=-1)
        cv2.putText(canvas, f"DOC {idx + 1}", (x0 + 40, y0 + 120), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3)

        pil_img = Image.fromarray(canvas[:, :, ::-1], mode="RGB")
        exif = pil_img.getexif()
        exif[274] = exif_tag
        img_file = photos_dir / filename
        pil_img.save(img_file, format="JPEG", quality=95, exif=exif)
        raw_bytes = img_file.read_bytes()

        exif_meta = extract_exif_metadata(raw_bytes)
        corr_bgr, _ = load_image(raw_bytes, max_upload_size_mb=100.0, exif_auto_orient=True)
        corr_h, corr_w = int(corr_bgr.shape[0]), int(corr_bgr.shape[1])
        dhash_hex = _compute_image_dhash_hex(corr_bgr)
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

        is_clipped = idx == 3
        if exif_tag == 1:
            gt_rect = [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
        else:
            # EXIF 6 rotates 90 deg CW: stored (x, y) -> (raw_h - 1 - y, x)
            pts_raw = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            gt_rect = [[float(raw_h - 1 - py), float(px)] for px, py in pts_raw]

        if is_clipped:
            # Top/right clipped in EXIF-6 space -> ensure >= 3 visible vertices in frame bounds
            corners = gt_rect
            clipped_edges = detect_boundary_edges(corners, corr_w, corr_h) or ["top"]
            touches_boundary = True
        else:
            corners = gt_rect
            clipped_edges = []
            touches_boundary = False

        aspect = "portrait" if corr_h > corr_w else "landscape"
        records.append(
            {
                "sample_id": sample_id,
                "filename": filename,
                "image_sha256": sha256_hex,
                "dhash_hex": dhash_hex,
                "raw_width": exif_meta["raw_width"],
                "raw_height": exif_meta["raw_height"],
                "corrected_width": corr_w,
                "corrected_height": corr_h,
                "exif_tag": exif_meta["exif_tag"],
                "exif_stratum": exif_meta["exif_stratum"],
                "aspect_category": aspect,
                "corners": corners,
                "document_orientation_deg": DOCUMENT_ORIENTATIONS[idx % len(DOCUMENT_ORIENTATIONS)],
                "position_category": POSITION_CATEGORIES[idx % len(POSITION_CATEGORIES)],
                "lighting_condition": LIGHTING_CONDITIONS[idx % len(LIGHTING_CONDITIONS)],
                "background_type": BACKGROUND_TYPES[idx % len(BACKGROUND_TYPES)],
                "is_clipped": is_clipped,
                "clipped_edges": clipped_edges,
                "touches_boundary": touches_boundary,
                "touching_edges": detect_boundary_edges(corners, corr_w, corr_h),
                "device_model": "SynthCam",
            }
        )

    store = {"schema_version": "1.0", "coordinate_space": "exif_corrected_load_image", "records": records}
    (ann_dir / "personal_annotations.json").write_text(json.dumps(store, indent=2, sort_keys=True), encoding="utf-8")

    fields = [
        "sample_id", "filename", "image_sha256", "dhash_hex", "is_clipped",
        "touches_boundary", "document_orientation_deg", "position_category",
        "lighting_condition", "background_type",
    ]
    with (ann_dir / "personal_annotations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in fields})

    res = freeze_personal_dataset(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        report_path=report_path,
        config=FreezeConfig(expected_total_count=4, expected_standard_count=3, expected_clipped_count=1),
    )
    assert res["frozen"] is True
    return photos_dir, ann_dir, manifest_path, report_path


def test_end_to_end_synthetic_manifest_evaluation_and_tamper_abort(tmp_path: Path) -> None:
    photos_dir, ann_dir, manifest_path, _ = _build_synthetic_frozen_workspace(tmp_path)

    eval_yaml = tmp_path / "eval_cfg.yaml"
    eval_yaml.write_text(
        f"""
manifest_path: "{manifest_path.as_posix()}"
verify_manifest: true
expected_dataset_version: "1.0.0"
output_dir: "{(tmp_path / 'results' / 'eval').as_posix()}"
iou_thresholds: [0.75, 0.85, 0.90]
confidence_bins: [0.0, 0.45, 0.60, 1.0]
experiments:
  baseline:
    status: "ready"
    objective: "Synthetic e2e baseline test"
    independent_variable: "none"
    controlled_variables: ["detection"]
    config_overrides: {{}}
    result_subdir: "baseline"
""",
        encoding="utf-8",
    )

    report, saved = run_evaluation(
        config_path=eval_yaml,
        experiment_id="baseline",
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
    )
    assert report["reproducibility"]["evaluation_status"] == "completed"
    assert report["reproducibility"]["manifest_verification"]["verified"] is True
    assert report["reproducibility"]["image_count"] == {"total": 4, "standard": 3, "clipped": 1}
    assert report["standard_metrics"]["total_samples"] == 3
    assert report["clipped_metrics"]["total_clipped"] == 1
    assert report["clipped_metrics"]["standard_4_corner_metrics_excluded"] is True
    assert report["all_timings"]["stages"]["image_loading"]["mean_ms"] is not None
    assert report["all_timings"]["stages"]["preprocessing"]["mean_ms"] is not None
    assert report["all_timings"]["stages"]["total_pipeline"]["mean_ms"] is not None
    assert report["all_timings"]["stages"]["transformation"]["status"] == "unavailable"
    for p in saved.values():
        assert p.exists()

    # Run twice with identical inputs and verify deterministic accuracy metrics
    report2, _ = run_evaluation(
        config_path=eval_yaml,
        experiment_id="baseline",
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
    )
    assert report2["standard_metrics"]["iou"] == report["standard_metrics"]["iou"]
    assert report2["standard_metrics"]["accuracy_at_thresholds"] == report["standard_metrics"]["accuracy_at_thresholds"]

    # Verify run_full_scan=True populates transformation and enhancement timings cleanly
    report_scan, _ = run_evaluation(
        config_path=eval_yaml,
        experiment_id="baseline",
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        run_full_scan=True,
    )
    assert report_scan["all_timings"]["stages"]["transformation"]["available_count"] >= 1
    assert report_scan["all_timings"]["stages"]["enhancement"]["available_count"] >= 1

    # Tamper manifest digest -> verification must abort before running pipeline!
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["dataset_version"] = "9.9.9"
    manifest_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ScannerError, match="verification failed"):
        run_evaluation(
            config_path=eval_yaml,
            experiment_id="baseline",
            photos_dir=photos_dir,
            annotations_dir=ann_dir,
        )


def test_cv_ui_isolation_no_streamlit_imported() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src, src.scanner, src.scanner.evaluator; "
                "assert 'streamlit' not in sys.modules, 'evaluator imported streamlit!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
