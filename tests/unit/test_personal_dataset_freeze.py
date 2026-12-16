"""Unit tests for Phase 11 Step 5 Personal Dataset Freeze & Integrity Manifest."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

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
from experiments.freeze_personal_dataset import (
    FreezeConfig,
    _compute_image_dhash_hex,
    freeze_personal_dataset,
    main as freeze_main,
    run_all_integrity_checks,
    verify_personal_manifest,
)
from src.preprocessing.loader import load_image


def _make_distinct_rgb(idx: int, width: int = 160, height: int = 120) -> np.ndarray:
    """Create a deterministic visually distinct RGB pattern so dHash Hamming distance > 5."""
    rng = np.random.default_rng(seed=10_000 + idx * 7919)
    # Coarsened 16x12 high-contrast random block upsampled so 9x8 dHash sees completely independent bits
    grid = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    img = Image.fromarray(grid, mode="RGB").resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(img, dtype=np.uint8)


def _save_jpeg_with_exif(path: Path, rgb: np.ndarray, orientation_tag: int | None) -> bytes:
    """Save RGB numpy array as JPEG with optional EXIF Orientation tag (274)."""
    pil_img = Image.fromarray(rgb, mode="RGB")
    exif = pil_img.getexif()
    if orientation_tag is not None:
        exif[274] = orientation_tag
        pil_img.save(path, format="JPEG", quality=95, exif=exif)
    else:
        pil_img.save(path, format="JPEG", quality=95)
    return path.read_bytes()


def _write_dataset(
    base_dir: Path,
    *,
    total_count: int = 6,
    clipped_indices: set[int] | None = None,
    include_validation_report: bool = True,
    include_csv: bool = True,
) -> tuple[Path, Path]:
    """Create a clean, fully valid synthetic personal dataset under ``base_dir``."""
    clipped_set = clipped_indices if clipped_indices is not None else {total_count - 1}
    photos_dir = base_dir / "data" / "raw" / "personal_photos"
    ann_dir = base_dir / "data" / "annotations"
    photos_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for idx in range(total_count):
        sample_id = f"personal_{idx + 1:04d}"
        filename = f"photo_{idx + 1:04d}.jpg"
        # Alternate portrait (EXIF 6: stored 160x120 -> corrected 120x160) & landscape (EXIF 1: 160x120)
        exif_tag = 6 if (idx % 2 == 1) else 1
        rgb = _make_distinct_rgb(idx, width=160, height=120)
        raw_bytes = _save_jpeg_with_exif(photos_dir / filename, rgb, exif_tag)

        exif_meta = extract_exif_metadata(raw_bytes)
        corr_bgr, _ = load_image(raw_bytes, max_upload_size_mb=100.0, exif_auto_orient=True)
        corr_h, corr_w = int(corr_bgr.shape[0]), int(corr_bgr.shape[1])
        dhash_hex = _compute_image_dhash_hex(corr_bgr)
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

        is_clipped = idx in clipped_set
        if is_clipped:
            corners = [
                [0.0, 20.0],
                [float(corr_w - 25), 20.0],
                [float(corr_w - 25), float(corr_h - 20)],
                [0.0, float(corr_h - 20)],
            ]
            clipped_edges = ["left"]
            touches_boundary = True
        else:
            corners = [
                [20.0, 15.0],
                [float(corr_w - 20), 15.0],
                [float(corr_w - 20), float(corr_h - 15)],
                [20.0, float(corr_h - 15)],
            ]
            clipped_edges = []
            touches_boundary = False

        touching_edges = detect_boundary_edges(corners, corr_w, corr_h)
        aspect = "portrait" if corr_h > corr_w else ("landscape" if corr_w > corr_h else "square")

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
                "touching_edges": touching_edges,
                "device_model": "SyntheticPhone",
            }
        )

    store = {
        "schema_version": "1.0",
        "coordinate_space": "exif_corrected_load_image",
        "records": records,
    }
    (ann_dir / "personal_annotations.json").write_text(
        json.dumps(store, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if include_csv:
        fieldnames = [
            "sample_id",
            "filename",
            "image_sha256",
            "dhash_hex",
            "is_clipped",
            "touches_boundary",
            "document_orientation_deg",
            "position_category",
            "lighting_condition",
            "background_type",
        ]
        with (ann_dir / "personal_annotations.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow({k: r[k] for k in fieldnames})

    if include_validation_report:
        from collections import Counter

        standard_cnt = sum(1 for r in records if not r["is_clipped"])
        clipped_cnt = sum(1 for r in records if r["is_clipped"])
        report = {
            "valid": True,
            "quota_summary": {
                "valid_standard_count": standard_cnt,
                "valid_clipped_count": clipped_cnt,
                "aspect_counts": dict(sorted(Counter(r["aspect_category"] for r in records).items())),
                "exif_stratum_counts": dict(sorted(Counter(r["exif_stratum"] for r in records).items())),
                "document_orientation_counts": dict(
                    sorted(Counter(str(r["document_orientation_deg"]) for r in records).items())
                ),
                "position_counts": dict(sorted(Counter(r["position_category"] for r in records).items())),
                "lighting_counts": dict(sorted(Counter(r["lighting_condition"] for r in records).items())),
                "background_counts": dict(sorted(Counter(r["background_type"] for r in records).items())),
            },
        }
        (ann_dir / "personal_validation_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return photos_dir, ann_dir


def _freeze_cfg(total: int = 6, clipped: int = 1) -> FreezeConfig:
    return FreezeConfig(
        expected_total_count=total,
        expected_standard_count=total - clipped,
        expected_clipped_count=clipped,
    )


def _check_map(checks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {c["check_id"]: c for c in checks}


def test_freeze_success_and_verify_synthetic(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    manifest_path = tmp_path / "results" / "metrics" / "personal_dataset_manifest.json"
    report_path = tmp_path / "results" / "metrics" / "personal_dataset_freeze_report.md"

    res = freeze_personal_dataset(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        report_path=report_path,
        config=_freeze_cfg(6, 1),
        freeze_date="2026-12-14T12:00:00Z",
    )

    assert res["frozen"] is True
    assert res["integrity_verification_status"] == "frozen"
    assert manifest_path.exists()
    assert report_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_image_count"] == 6
    assert manifest["standard_image_count"] == 5
    assert manifest["clipped_image_count"] == 1
    assert manifest["schema_version"] == "1.0"
    assert manifest["coordinate_space"] == "exif_corrected_load_image"
    assert manifest["integrity_verification_status"] == "frozen"
    assert len(manifest["images"]) == 6
    assert len(manifest["manifest_content_sha256"]) == 64

    report_text = report_path.read_text(encoding="utf-8")
    assert "`6/6` matched" in report_text
    assert "`5` convex standard quads + `1` visible clipped polygons" in report_text

    v_res = verify_personal_manifest(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        config=_freeze_cfg(6, 1),
    )
    assert v_res["verified"] is True
    assert v_res["errors"] == []


def test_freeze_default_60_56_4_counts_synthetic(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=60, clipped_indices={6, 26, 30, 54})
    manifest_path = tmp_path / "results" / "metrics" / "personal_dataset_manifest.json"
    report_path = tmp_path / "results" / "metrics" / "personal_dataset_freeze_report.md"

    res = freeze_personal_dataset(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        report_path=report_path,
        config=FreezeConfig(),  # Exact production defaults: 60 / 56 / 4
    )
    assert res["frozen"] is True
    assert res["manifest"]["total_image_count"] == 60
    assert res["manifest"]["standard_image_count"] == 56
    assert res["manifest"]["clipped_image_count"] == 4

    v_res = verify_personal_manifest(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        config=FreezeConfig(),
    )
    assert v_res["verified"] is True


def test_freeze_fails_missing_image_no_manifest_written(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    (photos_dir / "photo_0001.jpg").unlink()
    manifest_path = tmp_path / "results" / "metrics" / "personal_dataset_manifest.json"
    report_path = tmp_path / "results" / "metrics" / "personal_dataset_freeze_report.md"

    res = freeze_personal_dataset(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        report_path=report_path,
        config=_freeze_cfg(6, 1),
    )
    assert res["frozen"] is False
    assert res["integrity_verification_status"] == "FAILED_UNFROZEN"
    assert not manifest_path.exists()
    assert not report_path.exists()

    cmap = _check_map(res["checks"])
    assert cmap["check_1_image_count"]["passed"] is False
    assert cmap["check_2_annotation_correspondence"]["passed"] is False


def test_freeze_fails_missing_annotation_record(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    store = json.loads((ann_dir / "personal_annotations.json").read_text(encoding="utf-8"))
    store["records"].pop(0)
    (ann_dir / "personal_annotations.json").write_text(json.dumps(store), encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    res = freeze_personal_dataset(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        report_path=tmp_path / "report.md",
        config=_freeze_cfg(6, 1),
    )
    assert res["frozen"] is False
    assert not manifest_path.exists()
    assert _check_map(res["checks"])["check_2_annotation_correspondence"]["passed"] is False


def test_freeze_fails_orphan_annotation(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    store = json.loads((ann_dir / "personal_annotations.json").read_text(encoding="utf-8"))
    store["records"][0]["filename"] = "non_existent_orphan.jpg"
    (ann_dir / "personal_annotations.json").write_text(json.dumps(store), encoding="utf-8")

    audit = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    assert audit["all_passed"] is False
    c2 = _check_map(audit["checks"])["check_2_annotation_correspondence"]
    assert c2["passed"] is False
    assert c2["details"]["orphan_count"] == 1
    assert c2["details"]["unannotated_count"] == 1


def test_freeze_fails_csv_json_mismatch(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    csv_path = ann_dir / "personal_annotations.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace("personal_0001", "personal_9999")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    assert audit["all_passed"] is False
    assert _check_map(audit["checks"])["check_2_annotation_correspondence"]["passed"] is False


def test_freeze_fails_invalid_sha256_and_modified_image_bytes(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})

    # Case A: invalid SHA-256 format in annotation
    store_path = ann_dir / "personal_annotations.json"
    orig_text = store_path.read_text(encoding="utf-8")
    store = json.loads(orig_text)
    store["records"][0]["image_sha256"] = "not-a-valid-sha"
    store_path.write_text(json.dumps(store), encoding="utf-8")

    audit_a = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    assert _check_map(audit_a["checks"])["check_4_sha256_integrity"]["passed"] is False

    # Case B: restore JSON, alter raw image bytes on disk
    store_path.write_text(orig_text, encoding="utf-8")
    (photos_dir / "photo_0001.jpg").write_bytes((photos_dir / "photo_0001.jpg").read_bytes() + b"\x00")

    audit_b = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    assert _check_map(audit_b["checks"])["check_4_sha256_integrity"]["passed"] is False


def test_freeze_fails_exact_duplicate_image(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    dup_bytes = (photos_dir / "photo_0001.jpg").read_bytes()
    (photos_dir / "photo_0003.jpg").write_bytes(dup_bytes)

    store_path = ann_dir / "personal_annotations.json"
    store = json.loads(store_path.read_text(encoding="utf-8"))
    store["records"][2]["image_sha256"] = store["records"][0]["image_sha256"]
    store["records"][2]["dhash_hex"] = store["records"][0]["dhash_hex"]
    store_path.write_text(json.dumps(store), encoding="utf-8")

    audit = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    cmap = _check_map(audit["checks"])
    assert cmap["check_4_sha256_integrity"]["passed"] is False
    assert cmap["check_4_sha256_integrity"]["details"]["exact_duplicate_groups"] == 1
    assert cmap["check_5_near_duplicate_integrity"]["passed"] is False


def test_freeze_fails_near_duplicate_dhash(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    # Copy photo_0001 visual content to photo_0003 with 1-pixel tweak -> different SHA-256, identical dHash
    rgb = _make_distinct_rgb(0, width=160, height=120).copy()
    rgb[0, 0, 0] = (int(rgb[0, 0, 0]) + 17) % 256
    new_bytes = _save_jpeg_with_exif(photos_dir / "photo_0003.jpg", rgb, orientation_tag=1)

    corr_bgr, _ = load_image(new_bytes, max_upload_size_mb=100.0, exif_auto_orient=True)
    new_dhash = _compute_image_dhash_hex(corr_bgr)
    new_sha = hashlib.sha256(new_bytes).hexdigest()

    store_path = ann_dir / "personal_annotations.json"
    store = json.loads(store_path.read_text(encoding="utf-8"))
    store["records"][2]["image_sha256"] = new_sha
    store["records"][2]["dhash_hex"] = new_dhash
    store_path.write_text(json.dumps(store), encoding="utf-8")

    audit = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    cmap = _check_map(audit["checks"])
    assert cmap["check_4_sha256_integrity"]["passed"] is True
    assert cmap["check_5_near_duplicate_integrity"]["passed"] is False
    assert cmap["check_5_near_duplicate_integrity"]["details"]["near_duplicate_pairs"] >= 1


def test_freeze_fails_invalid_standard_quad_and_clipped_polygon(tmp_path: Path) -> None:
    # Case A: self-intersecting / wrong-order standard quad
    p_a, a_a = _write_dataset(tmp_path / "case_a", total_count=6, clipped_indices={5})
    st_a = json.loads((a_a / "personal_annotations.json").read_text(encoding="utf-8"))
    st_a["records"][0]["corners"] = [[20.0, 15.0], [140.0, 105.0], [140.0, 15.0], [20.0, 105.0]]
    (a_a / "personal_annotations.json").write_text(json.dumps(st_a), encoding="utf-8")

    audit_a = run_all_integrity_checks(photos_dir=p_a, annotations_dir=a_a, cfg=_freeze_cfg(6, 1))
    assert _check_map(audit_a["checks"])["check_3_geometry_validation"]["passed"] is False

    # Case B: clipped record with <3 visible vertices fails geometry + clipped count invariance
    p_b, a_b = _write_dataset(tmp_path / "case_b", total_count=6, clipped_indices={5})
    st_b = json.loads((a_b / "personal_annotations.json").read_text(encoding="utf-8"))
    st_b["records"][5]["corners"] = [[0.0, 20.0], [50.0, 20.0]]
    (a_b / "personal_annotations.json").write_text(json.dumps(st_b), encoding="utf-8")

    audit_b = run_all_integrity_checks(photos_dir=p_b, annotations_dir=a_b, cfg=_freeze_cfg(6, 1))
    cmap_b = _check_map(audit_b["checks"])
    assert cmap_b["check_3_geometry_validation"]["passed"] is False
    assert cmap_b["check_8_clipped_sample_integrity"]["passed"] is False

    # Case C: clipped record with non-list clipped_edges fails check 8
    p_c, a_c = _write_dataset(tmp_path / "case_c", total_count=6, clipped_indices={5})
    st_c = json.loads((a_c / "personal_annotations.json").read_text(encoding="utf-8"))
    st_c["records"][5]["clipped_edges"] = None
    (a_c / "personal_annotations.json").write_text(json.dumps(st_c), encoding="utf-8")

    audit_c = run_all_integrity_checks(photos_dir=p_c, annotations_dir=a_c, cfg=_freeze_cfg(6, 1))
    assert _check_map(audit_c["checks"])["check_8_clipped_sample_integrity"]["passed"] is False


def test_freeze_fails_exif_and_dimension_mismatch(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    store_path = ann_dir / "personal_annotations.json"
    store = json.loads(store_path.read_text(encoding="utf-8"))
    store["records"][1]["exif_tag"] = 1  # Actual photo_0002 has exif_tag == 6
    store["records"][1]["corrected_width"] = 160
    store["records"][1]["corrected_height"] = 120
    store_path.write_text(json.dumps(store), encoding="utf-8")

    audit = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    assert _check_map(audit["checks"])["check_6_exif_integrity"]["passed"] is False


def test_freeze_fails_distribution_mismatch_vs_validation_report(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    rep_path = ann_dir / "personal_validation_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["quota_summary"]["aspect_counts"] = {"landscape": 6, "portrait": 0}
    rep_path.write_text(json.dumps(rep), encoding="utf-8")

    audit = run_all_integrity_checks(photos_dir=photos_dir, annotations_dir=ann_dir, cfg=_freeze_cfg(6, 1))
    assert _check_map(audit["checks"])["check_7_distribution_consistency"]["passed"] is False


def test_verify_fails_missing_and_tampered_manifest(tmp_path: Path) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=6, clipped_indices={5})
    manifest_path = tmp_path / "results" / "metrics" / "personal_dataset_manifest.json"
    report_path = tmp_path / "results" / "metrics" / "personal_dataset_freeze_report.md"

    # Missing manifest
    missing_res = verify_personal_manifest(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        config=_freeze_cfg(6, 1),
    )
    assert missing_res["verified"] is False
    assert any("not found" in e for e in missing_res["errors"])

    # Freeze cleanly then tamper manifest digest
    freeze_res = freeze_personal_dataset(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        report_path=report_path,
        config=_freeze_cfg(6, 1),
    )
    assert freeze_res["frozen"] is True

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["dataset_version"] = "9.9.9"
    manifest_path.write_text(json.dumps(m), encoding="utf-8")

    tamper_res = verify_personal_manifest(
        photos_dir=photos_dir,
        annotations_dir=ann_dir,
        manifest_path=manifest_path,
        config=_freeze_cfg(6, 1),
    )
    assert tamper_res["verified"] is False
    assert any("tampering" in e.lower() for e in tamper_res["errors"])


def test_verify_fails_after_image_or_annotation_change(tmp_path: Path) -> None:
    # Subcase A: image changed on disk after freeze
    p_a, a_a = _write_dataset(tmp_path / "img_chg", total_count=6, clipped_indices={5})
    m_a = tmp_path / "img_chg" / "manifest.json"
    r_a = tmp_path / "img_chg" / "report.md"
    assert freeze_personal_dataset(
        photos_dir=p_a, annotations_dir=a_a, manifest_path=m_a, report_path=r_a, config=_freeze_cfg(6, 1)
    )["frozen"]
    (p_a / "photo_0001.jpg").write_bytes((p_a / "photo_0001.jpg").read_bytes() + b"tamper")
    res_a = verify_personal_manifest(photos_dir=p_a, annotations_dir=a_a, manifest_path=m_a, config=_freeze_cfg(6, 1))
    assert res_a["verified"] is False

    # Subcase B: annotation corner modified in JSON after freeze
    p_b, a_b = _write_dataset(tmp_path / "ann_chg", total_count=6, clipped_indices={5})
    m_b = tmp_path / "ann_chg" / "manifest.json"
    r_b = tmp_path / "ann_chg" / "report.md"
    assert freeze_personal_dataset(
        photos_dir=p_b, annotations_dir=a_b, manifest_path=m_b, report_path=r_b, config=_freeze_cfg(6, 1)
    )["frozen"]
    st_b = json.loads((a_b / "personal_annotations.json").read_text(encoding="utf-8"))
    st_b["records"][0]["corners"][0] = [25.0, 20.0]
    (a_b / "personal_annotations.json").write_text(json.dumps(st_b), encoding="utf-8")
    res_b = verify_personal_manifest(photos_dir=p_b, annotations_dir=a_b, manifest_path=m_b, config=_freeze_cfg(6, 1))
    assert res_b["verified"] is False


def test_cli_freeze_and_verify_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos_dir, ann_dir = _write_dataset(tmp_path, total_count=60, clipped_indices={6, 26, 30, 54})
    data_root = photos_dir.parents[1]
    results_root = tmp_path / "results"

    monkeypatch.setattr("experiments.freeze_personal_dataset.get_data_dir", lambda: data_root)
    monkeypatch.setattr("experiments.freeze_personal_dataset.get_results_dir", lambda: results_root)

    assert freeze_main([]) == 0
    assert (results_root / "metrics" / "personal_dataset_manifest.json").exists()
    assert (results_root / "metrics" / "personal_dataset_freeze_report.md").exists()
    assert freeze_main(["--verify"]) == 0
