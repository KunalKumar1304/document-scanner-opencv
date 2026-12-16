"""Integration tests for Phase 11 Exp6 Detection Weight Tuning & Nested CV."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import pytest

from experiments.annotate_personal_dataset import (
    BACKGROUND_TYPES,
    DOCUMENT_ORIENTATIONS,
    LIGHTING_CONDITIONS,
    POSITION_CATEGORIES,
    detect_boundary_edges,
    extract_exif_metadata,
)
from experiments.exp6_detection_evaluation.run_exp6 import (
    APPROVED_PIPELINE_ARM_IDS,
    DEFAULT_EXP6_CONFIG_PATH,
    run_exp6_experiment,
)
from experiments.freeze_personal_dataset import (
    FreezeConfig,
    _compute_image_dhash_hex,
    freeze_personal_dataset,
)
from src.preprocessing.loader import load_image
from src.utils.exceptions import ScannerError


def _create_synthetic_exp6_dataset(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create a 14-image frozen dataset (12 standard + 2 clipped across strata)."""
    photos_dir = base_dir / "data" / "raw" / "personal_photos"
    ann_dir = base_dir / "data" / "annotations"
    manifest_path = base_dir / "results" / "metrics" / "personal_dataset_manifest.json"
    report_path = base_dir / "results" / "metrics" / "personal_dataset_freeze_report.md"
    photos_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    std_rects = [
        (140, 90, 500, 390),
        (50, 70, 360, 410),
        (260, 70, 590, 410),
        (110, 60, 530, 420),
    ]
    for idx in range(14):
        sid = f"exp6_synth_{idx + 1:04d}"
        fn = f"img_{idx + 1:04d}.jpg"
        exif_tag = 6 if (idx % 2 == 1) else 1
        raw_h, raw_w = 480, 640

        rng = np.random.default_rng(seed=71_000 + idx * 997)
        bg_low = 15 if idx % 3 != 1 else 160
        bg = rng.integers(bg_low, bg_low + 45, size=(8, 10, 3), dtype=np.uint8)
        canvas = np.asarray(
            Image.fromarray(bg, mode="RGB").resize((raw_w, raw_h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )[:, :, ::-1].copy()

        is_clipped = idx >= 12
        if is_clipped:
            x0, y0, x1, y1 = (0, 80, 420, 390)
        else:
            x0, y0, x1, y1 = std_rects[idx % len(std_rects)]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (242, 242, 240), thickness=-1)
        cv2.putText(canvas, f"DOC {idx + 1}", (x0 + 25, y0 + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)

        pil_img = Image.fromarray(canvas[:, :, ::-1], mode="RGB")
        exif = pil_img.getexif()
        exif[274] = exif_tag
        img_file = photos_dir / fn
        pil_img.save(img_file, format="JPEG", quality=95, exif=exif)
        raw_bytes = img_file.read_bytes()

        exif_meta = extract_exif_metadata(raw_bytes)
        corr_bgr, _ = load_image(raw_bytes, max_upload_size_mb=100.0, exif_auto_orient=True)
        corr_h, corr_w = int(corr_bgr.shape[0]), int(corr_bgr.shape[1])
        dhash_hex = _compute_image_dhash_hex(corr_bgr)
        sha_hex = hashlib.sha256(raw_bytes).hexdigest()

        if exif_tag == 1:
            gt_rect = [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
        else:
            pts_raw = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            gt_rect = [[float(raw_h - 1 - py), float(px)] for px, py in pts_raw]

        clipped_edges = detect_boundary_edges(gt_rect, corr_w, corr_h) or ["top"] if is_clipped else []
        records.append(
            {
                "sample_id": sid,
                "filename": fn,
                "image_sha256": sha_hex,
                "dhash_hex": dhash_hex,
                "raw_width": exif_meta["raw_width"],
                "raw_height": exif_meta["raw_height"],
                "corrected_width": corr_w,
                "corrected_height": corr_h,
                "exif_tag": exif_meta["exif_tag"],
                "exif_stratum": exif_meta["exif_stratum"],
                "aspect_category": "portrait" if corr_h > corr_w else "landscape",
                "corners": gt_rect,
                "document_orientation_deg": DOCUMENT_ORIENTATIONS[idx % len(DOCUMENT_ORIENTATIONS)],
                "position_category": POSITION_CATEGORIES[idx % len(POSITION_CATEGORIES)],
                "lighting_condition": LIGHTING_CONDITIONS[idx % 3],
                "background_type": BACKGROUND_TYPES[idx % len(BACKGROUND_TYPES)],
                "is_clipped": is_clipped,
                "clipped_edges": clipped_edges,
                "touches_boundary": is_clipped,
                "touching_edges": detect_boundary_edges(gt_rect, corr_w, corr_h),
                "device_model": "SynthCam",
            }
        )

    store = {"schema_version": "1.0", "coordinate_space": "exif_corrected_load_image", "records": records}
    (ann_dir / "personal_annotations.json").write_text(json.dumps(store, indent=2, sort_keys=True), encoding="utf-8")
    csv_fields = [
        "sample_id", "filename", "image_sha256", "dhash_hex", "is_clipped",
        "touches_boundary", "document_orientation_deg", "position_category",
        "lighting_condition", "background_type",
    ]
    with (ann_dir / "personal_annotations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in csv_fields})

    res = freeze_personal_dataset(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        report_path=report_path,
        config=FreezeConfig(expected_total_count=14, expected_standard_count=12, expected_clipped_count=2),
    )
    assert res["frozen"] is True
    return photos_dir, ann_dir, manifest_path


@pytest.mark.integration
def test_exp6_end_to_end_synthetic_cv_and_5_pipeline_arms(tmp_path: Path) -> None:
    photos_dir, ann_dir, manifest_path = _create_synthetic_exp6_dataset(tmp_path)
    base_yaml = DEFAULT_EXP6_CONFIG_PATH.read_text(encoding="utf-8")
    test_yaml = tmp_path / "exp6_test.yaml"
    test_yaml.write_text(
        base_yaml
        .replace('manifest_path: "results/metrics/personal_dataset_manifest.json"', f'manifest_path: "{manifest_path.as_posix()}"')
        .replace('metrics_dir: "results/metrics/exp6"', f'metrics_dir: "{(tmp_path / "out" / "metrics").as_posix()}"')
        .replace('plot_path: "results/plots/exp6_weight_tuning_cv.png"', f'plot_path: "{(tmp_path / "out" / "plot.png").as_posix()}"')
        .replace('comparisons_dir: "results/comparisons/exp6_re_rankings"', f'comparisons_dir: "{(tmp_path / "out" / "cmp").as_posix()}"')
        .replace('bootstrap_resamples: 10000', 'bootstrap_resamples: 200')
        .replace('    - 1106\n    - 1107\n    - 1108\n    - 1109\n    - 1110', '    - 1106\n    - 1107'),
        encoding="utf-8",
    )

    res = run_exp6_experiment(
        config_path=test_yaml,
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        save_outputs=True,
        run_loocv=True,
    )
    summary = res["summary"]
    budget = summary["reproducibility"]["execution_budget_report"]
    assert budget["full_pipeline_executions_count"] == 5
    assert budget["cached_weight_vectors_per_frontend"] == 300
    assert budget["full_lattice_vectors"] == 1431

    pipe_rows = summary["pipeline_comparison_table"]
    assert [r["arm_id"] for r in pipe_rows] == list(APPROVED_PIPELINE_ARM_IDS)
    roles = {r["arm_id"]: r["evidence_role"] for r in pipe_rows}
    assert roles["pipe_exp3_otsu_k3_cv_consensus_w"] == "diagnostic_descriptive_only"
    assert roles["pipe_pre_clahe_otsu_k3_cv_consensus_w"] == "diagnostic_descriptive_only"

    for fid in ("exp3_otsu_k3", "pre_clahe_otsu_k3"):
        cv_p = summary["cross_validation_primary"][fid]
        assert cv_p["evidence_role"] == "primary_oof_evidence"
        assert cv_p["consensus_weights_descriptive_only"]["evidence_role"] == "diagnostic_descriptive_only_never_claim_oof"
        assert cv_p["loocv_sensitivity"]["role"] == "sensitivity_analysis_only_not_for_promotion"
        assert cv_p["repeated_nested_cv_summary"]["repeats"] == 2
        assert "cross_validation_dhash10_sensitivity" in summary

    for aid, pinfo in summary["cached_vs_live_parity"].items():
        assert pinfo["parity_ok"] is True, f"Parity failed for {aid}: {pinfo}"

    out = res["output_paths"]
    for key in ("summary_json", "comparison_csv", "cv_fold_results_csv", "threshold_sensitivity_csv", "oracle_diagnostics_csv", "plot_path"):
        assert Path(out[key]).exists()
    json.dumps(summary, allow_nan=False)


@pytest.mark.integration
def test_exp6_aborts_cleanly_on_invalid_manifest(tmp_path: Path) -> None:
    photos_dir, ann_dir, manifest_path = _create_synthetic_exp6_dataset(tmp_path)
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["dataset_version"] = "9.9.9"
    manifest_path.write_text(json.dumps(m), encoding="utf-8")

    out_dir = tmp_path / "should_not_exist"
    test_yaml = tmp_path / "exp6_bad.yaml"
    test_yaml.write_text(
        DEFAULT_EXP6_CONFIG_PATH.read_text(encoding="utf-8")
        .replace('manifest_path: "results/metrics/personal_dataset_manifest.json"', f'manifest_path: "{manifest_path.as_posix()}"')
        .replace('metrics_dir: "results/metrics/exp6"', f'metrics_dir: "{out_dir.as_posix()}"'),
        encoding="utf-8",
    )
    with pytest.raises(Exception):
        run_exp6_experiment(config_path=test_yaml, photos_dir=photos_dir, annotations_dir=ann_dir, save_outputs=True)
    assert not out_dir.exists()
