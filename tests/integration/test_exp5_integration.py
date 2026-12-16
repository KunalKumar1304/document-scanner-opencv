"""Integration tests for Phase 11 Exp5 Enhancement & Thresholding Sensitivity."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any
import zipfile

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
from experiments.exp5_thresholding.run_exp5 import (
    APPROVED_TRACK_A_ARM_IDS,
    APPROVED_TRACK_B_ARM_IDS,
    DEFAULT_EXP5_CONFIG_PATH,
    main as exp5_main,
    run_exp5_experiment,
)
from experiments.freeze_personal_dataset import (
    FreezeConfig,
    _compute_image_dhash_hex,
    freeze_personal_dataset,
)
from src.preprocessing.loader import load_image
from src.utils.exceptions import ScannerError


def _create_synthetic_frozen_dataset(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create a synthetic temp frozen dataset (3 standard + 1 clipped, EXIF 1 & 6)."""
    photos_dir = base_dir / "data" / "raw" / "personal_photos"
    ann_dir = base_dir / "data" / "annotations"
    manifest_path = base_dir / "results" / "metrics" / "personal_dataset_manifest.json"
    report_path = base_dir / "results" / "metrics" / "personal_dataset_freeze_report.md"
    photos_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    rects = [
        (160, 100, 480, 380),
        (50, 80, 330, 390),
        (290, 70, 590, 400),
        (0, 90, 410, 390),
    ]
    records: list[dict[str, Any]] = []
    for idx in range(4):
        sid = f"exp5_synth_{idx + 1:04d}"
        fn = f"img_{idx + 1:04d}.jpg"
        exif_tag = 6 if (idx % 2 == 1) else 1
        raw_h, raw_w = 480, 640

        rng = np.random.default_rng(seed=60_000 + idx * 7919)
        bg = rng.integers(15, 70, size=(8, 10, 3), dtype=np.uint8)
        canvas = np.asarray(
            Image.fromarray(bg, mode="RGB").resize((raw_w, raw_h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )[:, :, ::-1].copy()
        x0, y0, x1, y1 = rects[idx]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (242, 242, 242), thickness=-1)
        cv2.putText(canvas, f"DOC {idx + 1}", (x0 + 30, y0 + 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)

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

        is_clipped = idx == 3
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
                "lighting_condition": LIGHTING_CONDITIONS[idx % len(LIGHTING_CONDITIONS)],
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
        config=FreezeConfig(expected_total_count=4, expected_standard_count=3, expected_clipped_count=1),
    )
    assert res["frozen"] is True
    return photos_dir, ann_dir, manifest_path


def _create_synthetic_smartdoc_zip(zip_path: Path) -> Path:
    """Create a small temp SmartDoc-QA-style ZIP archive with 3 unwarped JPEGs."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for i in range(3):
            img = np.full((320, 240, 3), 210 - i * 20, dtype=np.uint8)
            img[:, :30, :] = 40
            cv2.putText(img, f"SD {i + 1}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
            ok, buf = cv2.imencode(".jpg", img)
            assert ok
            zf.writestr(f"SmartDoc_QA/Sample/frame_{i + 1:02d}.jpg", buf.tobytes())
    return zip_path


@pytest.mark.integration
def test_exp5_all_28_arms_plus_smartdoc_zip_end_to_end_synthetic(tmp_path: Path) -> None:
    photos_dir, ann_dir, manifest_path = _create_synthetic_frozen_dataset(tmp_path)
    sd_zip = _create_synthetic_smartdoc_zip(tmp_path / "Dataset SmartDoc-QA.zip")

    base_yaml = DEFAULT_EXP5_CONFIG_PATH.read_text(encoding="utf-8")
    test_yaml = tmp_path / "exp5_test.yaml"
    test_yaml.write_text(
        base_yaml
        .replace('manifest_path: "results/metrics/personal_dataset_manifest.json"', f'manifest_path: "{manifest_path.as_posix()}"')
        .replace('smartdoc_qa_zip: "archives/Dataset SmartDoc-QA.zip"', f'smartdoc_qa_zip: "{sd_zip.as_posix()}"')
        .replace('smartdoc_qa_sample_count: 60', 'smartdoc_qa_sample_count: 3')
        .replace('metrics_dir: "results/metrics/exp5"', f'metrics_dir: "{(tmp_path / "out" / "metrics").as_posix()}"')
        .replace('plot_path: "results/plots/exp5_enhancement_sensitivity.png"', f'plot_path: "{(tmp_path / "out" / "plot.png").as_posix()}"')
        .replace('comparisons_dir: "results/comparisons/exp5_enhancements"', f'comparisons_dir: "{(tmp_path / "out" / "cmp").as_posix()}"'),
        encoding="utf-8",
    )

    result = run_exp5_experiment(
        config_path=test_yaml,
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        smartdoc_zip_path=sd_zip,
        include_smartdoc=True,
        save_outputs=True,
        max_visual_samples=2,
    )

    summary = result["summary"]
    cont_rows = summary["track_a_personal_continuous_table"]
    bin_rows = summary["track_a_personal_binary_table"]
    sd_cont_rows = summary["smartdoc_stress_continuous_table"]
    sd_bin_rows = summary["smartdoc_stress_binary_table"]
    tb_rows = summary["track_b_table"]

    assert len(cont_rows) + len(bin_rows) == 22
    assert [r["arm_id"] for r in (cont_rows + bin_rows)]  # all present
    assert set(r["arm_id"] for r in cont_rows + bin_rows) == set(APPROVED_TRACK_A_ARM_IDS)
    assert len(sd_cont_rows) + len(sd_bin_rows) == 22
    assert [r["arm_id"] for r in tb_rows] == list(APPROVED_TRACK_B_ARM_IDS)

    # Personal uses GT-document uniformity + warp timing; SmartDoc uses unwarped Q75 proxy + None warp timing
    assert "mean_doc_region_background_uniformity_cv" in cont_rows[0]
    assert cont_rows[0]["warp_mean_ms"] is not None
    assert "mean_smartdoc_q75_uniformity_proxy_cv" in sd_cont_rows[0]
    assert sd_cont_rows[0]["warp_mean_ms"] is None
    assert summary["reproducibility"]["smartdoc_qa_sample_count"] == 3
    assert summary["reproducibility"]["smartdoc_qa_archive_sha256_verified"] is True
    assert summary["reproducibility"]["wall_clock_timings_s"]["total_benchmark_wall_s"] > 0.0

    tb_by_id = {r["arm_id"]: r for r in tb_rows}
    assert tb_by_id["det_native_baseline"]["delta_iou_vs_baseline"] == pytest.approx(0.0)
    assert tb_by_id["det_exp3_otsu_k3_ref"]["delta_iou_vs_exp3_ref"] == pytest.approx(0.0)
    assert tb_by_id["det_native_baseline"]["pre_conditioning_mean_ms"] is None
    assert tb_by_id["det_pre_clahe_native"]["pre_conditioning_mean_ms"] is not None

    out = result["output_paths"]
    assert Path(out["summary_json"]).exists()
    assert Path(out["track_a_continuous_csv"]).exists()
    assert Path(out["track_a_binary_csv"]).exists()
    assert Path(out["smartdoc_stress_continuous_csv"]).exists()
    assert Path(out["smartdoc_stress_binary_csv"]).exists()
    assert Path(out["track_b_csv"]).exists()
    assert Path(out["plot_path"]).exists()
    assert len(out["comparison_strips"]) == 2
    json.dumps(summary, allow_nan=False)

    for aid in APPROVED_TRACK_B_ARM_IDS:
        rep = result["track_b_reports"][aid]
        assert rep["standard_metrics"]["total_samples"] == 3
        assert rep["clipped_metrics"]["total_clipped"] == 1
        assert rep["clipped_metrics"]["standard_4_corner_metrics_excluded"] is True
        clipped = [s for s in rep["samples"] if s["is_clipped"]]
        assert len(clipped) == 1 and clipped[0]["iou"] is None and clipped[0]["corner_errors"] is None
        stages = rep["all_timings"]["stages"]
        assert stages["sobel"]["status"] == "unavailable" and stages["sobel"]["mean_ms"] is None
        assert stages["transformation"]["status"] == "unavailable" and stages["transformation"]["mean_ms"] is None
        assert stages["enhancement"]["status"] == "unavailable" and stages["enhancement"]["mean_ms"] is None


@pytest.mark.integration
def test_exp5_invalid_manifest_aborts_cleanly(tmp_path: Path) -> None:
    photos_dir, ann_dir, manifest_path = _create_synthetic_frozen_dataset(tmp_path)
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["dataset_version"] = "9.9.9"
    manifest_path.write_text(json.dumps(m), encoding="utf-8")

    metrics_out = tmp_path / "should_not_exist"
    test_yaml = tmp_path / "exp5_bad.yaml"
    test_yaml.write_text(
        DEFAULT_EXP5_CONFIG_PATH.read_text(encoding="utf-8")
        .replace('manifest_path: "results/metrics/personal_dataset_manifest.json"', f'manifest_path: "{manifest_path.as_posix()}"')
        .replace('metrics_dir: "results/metrics/exp5"', f'metrics_dir: "{metrics_out.as_posix()}"'),
        encoding="utf-8",
    )

    with pytest.raises(ScannerError, match="verification failed"):
        run_exp5_experiment(
            config_path=test_yaml,
            track_a_arm_ids=["enh_original"],
            track_b_arm_ids=["det_native_baseline"],
            photos_dir=photos_dir,
            annotations_dir=ann_dir,
            include_smartdoc=False,
            save_outputs=True,
        )
    assert not metrics_out.exists()
    assert (
        exp5_main(
            [
                "--config",
                str(test_yaml),
                "--track-a-arms",
                "enh_original",
                "--track-b-arms",
                "det_native_baseline",
                "--no-smartdoc",
                "--no-save",
            ]
        )
        == 1
    )
