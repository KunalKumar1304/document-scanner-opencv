"""Personal Dataset Freeze & Integrity Manifest generator and verifier (Phase 11 — Step 5).

Reads ``data/raw/personal_photos/`` and ``data/annotations/`` strictly read-only
(never modifying source photographs, EXIF metadata, or canonical annotation files),
executes all eight mandatory integrity checks, and outputs:

- ``results/metrics/personal_dataset_manifest.json``
- ``results/metrics/personal_dataset_freeze_report.md``

Supports:
- ``python experiments/freeze_personal_dataset.py`` (validate + freeze baseline)
- ``python experiments/freeze_personal_dataset.py --verify`` (verify existing manifest)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import cv2
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.annotate_personal_dataset import (  # noqa: E402
    BACKGROUND_TYPES,
    DOCUMENT_ORIENTATIONS,
    LIGHTING_CONDITIONS,
    POSITION_CATEGORIES,
    compute_sha256_file,
    detect_boundary_edges,
    discover_personal_photos,
    extract_exif_metadata,
    load_annotations_store,
    validate_single_record_geometry,
)
from experiments.audit_datasets import _compute_dhash64  # noqa: E402
from src.preprocessing.loader import load_image  # noqa: E402
from src.utils.paths import get_data_dir, get_results_dir  # noqa: E402


MANIFEST_FORMAT_VERSION = "1.0"
EXPECTED_SCHEMA_VERSION = "1.0"
EXPECTED_COORDINATE_SPACE = "exif_corrected_load_image"
DHASH_NEAR_DUP_THRESHOLD = 5  # Identical to annotate_personal_dataset.validate_personal_dataset


@dataclass(frozen=True, slots=True)
class FreezeConfig:
    """Configuration defining expected baseline counts and metadata tags for freezing."""

    dataset_name: str = "personal_smartphone_documents"
    dataset_version: str = "1.0.0"
    manifest_format_version: str = MANIFEST_FORMAT_VERSION
    expected_total_count: int = 60
    expected_standard_count: int = 56
    expected_clipped_count: int = 4
    dhash_max_hamming: int = DHASH_NEAR_DUP_THRESHOLD


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 over a JSON-serializable mapping."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using a sibling temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _compute_image_dhash_hex(corr_bgr: Any) -> str:
    """Compute exact 16-hex 64-bit dHash from an EXIF-corrected BGR array."""
    gray = cv2.cvtColor(corr_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dh = _compute_dhash64(Image.fromarray(small))
    return f"{dh:016x}"


def _build_check_result(
    check_id: str,
    name: str,
    errors: list[str],
    *,
    warnings: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "name": name,
        "passed": len(errors) == 0,
        "errors": list(errors),
        "warnings": list(warnings or []),
        "details": details or {},
    }


def _compute_distributions(records: list[dict[str, Any]]) -> dict[str, Any]:
    standard = [r for r in records if not bool(r.get("is_clipped", False))]
    clipped = [r for r in records if bool(r.get("is_clipped", False))]
    return {
        "aspect_category": dict(sorted(Counter(str(r.get("aspect_category", "")) for r in records).items())),
        "exif_stratum": dict(sorted(Counter(str(r.get("exif_stratum", "")) for r in records).items())),
        "document_orientation_deg": dict(
            sorted(Counter(str(r.get("document_orientation_deg", "")) for r in records).items())
        ),
        "position_category": dict(sorted(Counter(str(r.get("position_category", "")) for r in records).items())),
        "lighting_condition": dict(sorted(Counter(str(r.get("lighting_condition", "")) for r in records).items())),
        "background_type": dict(sorted(Counter(str(r.get("background_type", "")) for r in records).items())),
        "clipped_vs_standard": {"clipped": len(clipped), "standard": len(standard)},
        "touches_boundary": {
            "standard_touching_boundary": sum(1 for r in standard if bool(r.get("touches_boundary", False))),
            "standard_interior": sum(1 for r in standard if not bool(r.get("touches_boundary", False))),
            "clipped_touching_boundary": sum(1 for r in clipped if bool(r.get("touches_boundary", False))),
        },
    }


def run_all_integrity_checks(
    *,
    photos_dir: Path,
    annotations_dir: Path,
    cfg: FreezeConfig,
) -> dict[str, Any]:
    """Execute all 8 mandatory dataset checks strictly read-only without altering any inputs."""
    ann_json_path = annotations_dir / "personal_annotations.json"
    ann_csv_path = annotations_dir / "personal_annotations.csv"
    val_report_path = annotations_dir / "personal_validation_report.json"

    photo_paths = discover_personal_photos(photos_dir)
    photo_by_rel = {p.relative_to(photos_dir).as_posix(): p for p in photo_paths}
    photo_rels = sorted(photo_by_rel.keys())

    # Check 1: Image count
    c1_errors: list[str] = []
    if not photos_dir.exists() or not photos_dir.is_dir():
        c1_errors.append(f"Photos directory missing: {photos_dir}")
    elif len(photo_paths) != cfg.expected_total_count:
        c1_errors.append(
            f"Expected exact {cfg.expected_total_count} raw photographs, found {len(photo_paths)}."
        )
    check1 = _build_check_result(
        "check_1_image_count",
        "Image Count",
        c1_errors,
        details={"observed_photo_count": len(photo_paths), "expected_photo_count": cfg.expected_total_count},
    )

    # Load annotations read-only
    c2_errors: list[str] = []
    store_schema_version = ""
    store_coord_space = ""
    records: list[dict[str, Any]] = []
    if not ann_json_path.exists():
        c2_errors.append(f"Canonical annotations file missing: {ann_json_path}")
    else:
        try:
            store = load_annotations_store(ann_json_path)
            store_schema_version = str(store.get("schema_version", ""))
            store_coord_space = str(store.get("coordinate_space", ""))
            raw_recs = store.get("records", [])
            if not isinstance(raw_recs, list):
                c2_errors.append("Canonical 'records' field must be a list.")
            else:
                records = [r for r in raw_recs if isinstance(r, dict)]
                if len(records) != len(raw_recs):
                    c2_errors.append("Canonical 'records' contains non-dict entries.")
        except Exception as exc:
            c2_errors.append(f"Failed to parse {ann_json_path}: {exc}")

    # Check 2: Annotation correspondence (and CSV cross-check if present)
    rec_by_rel: dict[str, dict[str, Any]] = {}
    dup_ann_filenames: list[str] = []
    dup_sample_ids: list[str] = []
    seen_sids: set[str] = set()
    for r in records:
        fn = str(r.get("filename", ""))
        sid = str(r.get("sample_id", ""))
        if not fn:
            c2_errors.append("Annotation record missing non-empty 'filename'.")
            continue
        if fn in rec_by_rel:
            dup_ann_filenames.append(fn)
        rec_by_rel[fn] = r
        if sid:
            if sid in seen_sids:
                dup_sample_ids.append(sid)
            seen_sids.add(sid)
        else:
            c2_errors.append(f"Annotation record for {fn} missing 'sample_id'.")

    if dup_ann_filenames:
        c2_errors.append(f"Duplicate annotation filenames in JSON: {sorted(set(dup_ann_filenames))}")
    if dup_sample_ids:
        c2_errors.append(f"Duplicate sample_ids in JSON: {sorted(set(dup_sample_ids))}")
    if len(records) != cfg.expected_total_count:
        c2_errors.append(
            f"Expected exact {cfg.expected_total_count} annotation records, found {len(records)}."
        )

    unannotated = sorted(set(photo_rels) - set(rec_by_rel.keys()))
    orphans = sorted(set(rec_by_rel.keys()) - set(photo_rels))
    if unannotated:
        c2_errors.append(f"Unannotated raw photographs ({len(unannotated)}): {unannotated[:10]}")
    if orphans:
        c2_errors.append(f"Orphan annotation records without image files ({len(orphans)}): {orphans[:10]}")

    if ann_csv_path.exists():
        try:
            with ann_csv_path.open("r", newline="", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
            if len(csv_rows) != len(records):
                c2_errors.append(
                    f"CSV row count ({len(csv_rows)}) does not match JSON record count ({len(records)})."
                )
            csv_by_fn = {row.get("filename", ""): row for row in csv_rows}
            for fn, rec in sorted(rec_by_rel.items()):
                crow = csv_by_fn.get(fn)
                if crow is None:
                    c2_errors.append(f"Record {fn} present in JSON but missing in CSV.")
                elif (
                    crow.get("sample_id") != str(rec.get("sample_id", ""))
                    or crow.get("image_sha256") != str(rec.get("image_sha256", ""))
                    or crow.get("is_clipped") != str(bool(rec.get("is_clipped", False)))
                ):
                    c2_errors.append(f"CSV/JSON mismatch detected for {fn}.")
        except Exception as exc:
            c2_errors.append(f"Failed to read {ann_csv_path}: {exc}")

    check2 = _build_check_result(
        "check_2_annotation_correspondence",
        "Annotation Correspondence",
        c2_errors,
        details={
            "record_count": len(records),
            "unannotated_count": len(unannotated),
            "orphan_count": len(orphans),
            "csv_present": ann_csv_path.exists(),
        },
    )

    # Accumulators for Checks 3, 4, 5, 6, 8 across matched images
    c3_errors: list[str] = []
    c3_warnings: list[str] = []
    c4_errors: list[str] = []
    c5_errors: list[str] = []
    c6_errors: list[str] = []
    c8_errors: list[str] = []
    c8_warnings: list[str] = []

    if store_schema_version != EXPECTED_SCHEMA_VERSION:
        c6_errors.append(
            f"Unexpected schema_version: expected {EXPECTED_SCHEMA_VERSION!r}, got {store_schema_version!r}."
        )
    if store_coord_space != EXPECTED_COORDINATE_SPACE:
        c6_errors.append(
            f"Unexpected coordinate_space: expected {EXPECTED_COORDINATE_SPACE!r}, got {store_coord_space!r}."
        )

    sha_to_files: dict[str, list[str]] = {}
    computed_dhashes: list[tuple[str, int]] = []
    manifest_items: list[dict[str, Any]] = []
    standard_valid = 0
    clipped_valid = 0

    for fn in sorted(rec_by_rel.keys()):
        rec = rec_by_rel[fn]
        img_path = photo_by_rel.get(fn)
        if img_path is None:
            continue

        raw_bytes = img_path.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        sha_to_files.setdefault(actual_sha, []).append(fn)

        stored_sha = str(rec.get("image_sha256", ""))
        if len(stored_sha) != 64 or any(ch not in "0123456789abcdef" for ch in stored_sha.lower()):
            c4_errors.append(f"{fn}: invalid stored SHA-256 format {stored_sha!r}.")
        elif stored_sha != actual_sha:
            c4_errors.append(f"{fn}: image SHA-256 mismatch (stored={stored_sha}, actual={actual_sha}).")

        # Check 6: EXIF & image dimensions via actual file bytes + project load_image()
        try:
            exif_meta = extract_exif_metadata(raw_bytes)
            corr_bgr, _ = load_image(raw_bytes, max_upload_size_mb=100.0, exif_auto_orient=True)
            corr_h, corr_w = int(corr_bgr.shape[0]), int(corr_bgr.shape[1])
            actual_dhash_hex = _compute_image_dhash_hex(corr_bgr)
            actual_dhash_int = int(actual_dhash_hex, 16)
            computed_dhashes.append((fn, actual_dhash_int))
            del corr_bgr
        except Exception as exc:
            c6_errors.append(f"{fn}: image decode or EXIF inspection failed: {exc}")
            continue
        finally:
            raw_bytes = b""

        if (rec.get("raw_width"), rec.get("raw_height")) != (exif_meta["raw_width"], exif_meta["raw_height"]):
            c6_errors.append(
                f"{fn}: raw dimensions mismatch (stored={(rec.get('raw_width'), rec.get('raw_height'))}, "
                f"actual={(exif_meta['raw_width'], exif_meta['raw_height'])})"
            )
        if (rec.get("corrected_width"), rec.get("corrected_height")) != (corr_w, corr_h):
            c6_errors.append(
                f"{fn}: EXIF-corrected dimensions mismatch (stored={(rec.get('corrected_width'), rec.get('corrected_height'))}, "
                f"actual={(corr_w, corr_h)})"
            )
        if rec.get("exif_tag") != exif_meta["exif_tag"] or rec.get("exif_stratum") != exif_meta["exif_stratum"]:
            c6_errors.append(
                f"{fn}: EXIF tag/stratum mismatch (stored={(rec.get('exif_tag'), rec.get('exif_stratum'))}, "
                f"actual={(exif_meta['exif_tag'], exif_meta['exif_stratum'])})"
            )

        expected_aspect = "portrait" if corr_h > corr_w else ("landscape" if corr_w > corr_h else "square")
        if rec.get("aspect_category") != expected_aspect:
            c6_errors.append(
                f"{fn}: aspect_category mismatch (stored={rec.get('aspect_category')!r}, expected={expected_aspect!r})"
            )

        if rec.get("document_orientation_deg") not in DOCUMENT_ORIENTATIONS:
            c6_errors.append(f"{fn}: invalid document_orientation_deg={rec.get('document_orientation_deg')!r}")
        if rec.get("position_category") not in POSITION_CATEGORIES:
            c6_errors.append(f"{fn}: invalid position_category={rec.get('position_category')!r}")
        if rec.get("lighting_condition") not in LIGHTING_CONDITIONS:
            c6_errors.append(f"{fn}: invalid lighting_condition={rec.get('lighting_condition')!r}")
        if rec.get("background_type") not in BACKGROUND_TYPES:
            c6_errors.append(f"{fn}: invalid background_type={rec.get('background_type')!r}")

        # Check 5: stored dHash verification
        stored_dhash = str(rec.get("dhash_hex", "")).lower()
        if stored_dhash != actual_dhash_hex:
            c5_errors.append(f"{fn}: dHash mismatch (stored={stored_dhash!r}, actual={actual_dhash_hex!r}).")

        # Check 3: Geometry validation & Check 8 clipped verification
        raw_clipped = rec.get("is_clipped")
        if not isinstance(raw_clipped, bool):
            c8_errors.append(f"{fn}: 'is_clipped' must be boolean, got {raw_clipped!r}.")
            is_clipped = bool(raw_clipped)
        else:
            is_clipped = raw_clipped

        touches_boundary = bool(rec.get("touches_boundary", False))
        corners = rec.get("corners", [])
        geom_ok, geom_errs, inferred_touch = validate_single_record_geometry(
            corners=corners,
            corr_width=corr_w,
            corr_height=corr_h,
            is_clipped=is_clipped,
            touches_boundary=touches_boundary,
            clipped_edges=rec.get("clipped_edges"),
        )
        if not geom_ok:
            c3_errors.extend(f"{fn}: {e}" for e in geom_errs)
        else:
            if is_clipped:
                clipped_valid += 1
                ce = rec.get("clipped_edges")
                if not isinstance(ce, list):
                    c8_errors.append(f"{fn}: clipped sample 'clipped_edges' must be a list.")
                elif len(ce) == 0:
                    c8_warnings.append(
                        f"{fn}: clipped sample has 0 inferred edges within boundary tolerance ({len(corners)} visible vertices)."
                    )
            else:
                standard_valid += 1
                max_x = max(float(pt[0]) for pt in corners)
                max_y = max(float(pt[1]) for pt in corners)
                if max_x > float(corr_w - 1) or max_y > float(corr_h - 1):
                    c3_warnings.append(
                        f"{fn}: corner lies in pixel-edge interval (W-1, W] ({max_x:.2f}, {max_y:.2f} vs {corr_w}x{corr_h})."
                    )
            touch_list = rec.get("touching_edges") if isinstance(rec.get("touching_edges"), list) else []
            if list(touch_list) != inferred_touch:
                c3_warnings.append(
                    f"{fn}: stored touching_edges={rec.get('touching_edges')} differs from boundary tol={inferred_touch}."
                )

        # Preserve canonical ground-truth values using relative filename only
        safe_corners = (
            [[float(pt[0]), float(pt[1])] for pt in corners]
            if geom_ok and isinstance(corners, list)
            else []
        )
        raw_clipped_edges = rec.get("clipped_edges")
        safe_clipped_edges = list(raw_clipped_edges) if isinstance(raw_clipped_edges, list) else []
        raw_touch_edges = rec.get("touching_edges")
        safe_touch_edges = list(raw_touch_edges) if isinstance(raw_touch_edges, list) else []
        manifest_items.append(
            {
                "sample_id": str(rec.get("sample_id", "")),
                "filename": fn,
                "image_sha256": actual_sha,
                "dhash_hex": actual_dhash_hex,
                "raw_width": int(rec["raw_width"]) if rec.get("raw_width") is not None else 0,
                "raw_height": int(rec["raw_height"]) if rec.get("raw_height") is not None else 0,
                "corrected_width": int(rec["corrected_width"]) if rec.get("corrected_width") is not None else 0,
                "corrected_height": int(rec["corrected_height"]) if rec.get("corrected_height") is not None else 0,
                "exif_tag": rec.get("exif_tag"),
                "exif_stratum": str(rec.get("exif_stratum", "")),
                "aspect_category": str(rec.get("aspect_category", "")),
                "corners": safe_corners,
                "document_orientation_deg": rec.get("document_orientation_deg"),
                "position_category": str(rec.get("position_category", "")),
                "lighting_condition": str(rec.get("lighting_condition", "")),
                "background_type": str(rec.get("background_type", "")),
                "is_clipped": is_clipped,
                "clipped_edges": safe_clipped_edges,
                "touches_boundary": touches_boundary,
                "touching_edges": safe_touch_edges,
                "device_model": str(rec.get("device_model", "")),
            }
        )

    # Check 4 duplicate SHA-256 detection
    exact_dups = {sha: sorted(paths) for sha, paths in sha_to_files.items() if len(paths) > 1}
    if exact_dups:
        c4_errors.append(f"Exact SHA-256 duplicate images detected: {exact_dups}")

    # Check 5 near-duplicate dHash detection (exact threshold <= 5 matching annotate_personal_dataset)
    near_dup_pairs: list[dict[str, Any]] = []
    for i in range(len(computed_dhashes)):
        fa, da = computed_dhashes[i]
        for j in range(i + 1, len(computed_dhashes)):
            fb, db = computed_dhashes[j]
            dist = (da ^ db).bit_count()
            if dist <= cfg.dhash_max_hamming:
                near_dup_pairs.append({"file_a": fa, "file_b": fb, "hamming_distance": dist})
    if near_dup_pairs:
        c5_errors.append(
            f"Near-duplicate pairs detected within dHash Hamming <= {cfg.dhash_max_hamming}: {near_dup_pairs}"
        )

    # Check 8 clipped vs standard count invariance
    if standard_valid != cfg.expected_standard_count:
        c8_errors.append(
            f"Expected exact {cfg.expected_standard_count} valid standard documents, got {standard_valid}."
        )
    if clipped_valid != cfg.expected_clipped_count:
        c8_errors.append(
            f"Expected exact {cfg.expected_clipped_count} valid clipped documents, got {clipped_valid}."
        )

    # Check 7 distribution consistency against canonical records and existing validation report
    distributions = _compute_distributions(records)
    c7_errors: list[str] = []
    c7_warnings: list[str] = []

    if distributions["clipped_vs_standard"]["standard"] != cfg.expected_standard_count:
        c7_errors.append(
            f"Standard record count {distributions['clipped_vs_standard']['standard']} != {cfg.expected_standard_count}."
        )
    if distributions["clipped_vs_standard"]["clipped"] != cfg.expected_clipped_count:
        c7_errors.append(
            f"Clipped record count {distributions['clipped_vs_standard']['clipped']} != {cfg.expected_clipped_count}."
        )

    if val_report_path.exists():
        try:
            vrep = json.loads(val_report_path.read_text(encoding="utf-8"))
            qsum = vrep.get("quota_summary", {})
            comparisons = (
                ("aspect_category", "aspect_counts"),
                ("exif_stratum", "exif_stratum_counts"),
                ("document_orientation_deg", "document_orientation_counts"),
                ("position_category", "position_counts"),
                ("lighting_condition", "lighting_counts"),
                ("background_type", "background_counts"),
            )
            for dist_key, rep_key in comparisons:
                if rep_key in qsum and distributions[dist_key] != qsum[rep_key]:
                    c7_errors.append(
                        f"Distribution mismatch vs validation report for '{dist_key}': "
                        f"records={distributions[dist_key]} vs validation_report={qsum[rep_key]}"
                    )
            if "valid_standard_count" in qsum and qsum["valid_standard_count"] != standard_valid:
                c7_errors.append(
                    f"Standard count mismatch vs validation report: {standard_valid} vs {qsum['valid_standard_count']}"
                )
            if "valid_clipped_count" in qsum and qsum["valid_clipped_count"] != clipped_valid:
                c7_errors.append(
                    f"Clipped count mismatch vs validation report: {clipped_valid} vs {qsum['valid_clipped_count']}"
                )
        except Exception as exc:
            c7_errors.append(f"Failed to read {val_report_path}: {exc}")
    else:
        c7_warnings.append(f"Validation report absent ({val_report_path.name}); skipped cross-file quota check.")

    # Non-fatal informational coverage observations (never edit EXIF/photos artificially!)
    if not {"orientation_3", "orientation_8"}.issubset(set(distributions["exif_stratum"].keys())):
        c7_warnings.append(
            "Natural smartphone capture includes EXIF strata "
            f"{sorted(distributions['exif_stratum'].keys())}; synthetic Step 5/6 fixtures cover missing EXIF tags."
        )
    missing_lighting = [k for k in LIGHTING_CONDITIONS if k not in distributions["lighting_condition"]]
    if missing_lighting:
        c7_warnings.append(f"Informational: lighting category {missing_lighting} has 0 captures.")

    checks = [
        check1,
        check2,
        _build_check_result(
            "check_3_geometry_validation",
            "Geometry Validation",
            c3_errors,
            warnings=c3_warnings,
            details={"valid_standard": standard_valid, "valid_clipped": clipped_valid},
        ),
        _build_check_result(
            "check_4_sha256_integrity",
            "SHA-256 & Exact Duplicate Integrity",
            c4_errors,
            details={"unique_sha256_count": len(sha_to_files), "exact_duplicate_groups": len(exact_dups)},
        ),
        _build_check_result(
            "check_5_near_duplicate_integrity",
            "dHash & Near-Duplicate Integrity",
            c5_errors,
            details={"dhash_hamming_threshold": cfg.dhash_max_hamming, "near_duplicate_pairs": len(near_dup_pairs)},
        ),
        _build_check_result(
            "check_6_exif_integrity",
            "EXIF & Coordinate-Space Integrity",
            c6_errors,
            details={"schema_version": store_schema_version, "coordinate_space": store_coord_space},
        ),
        _build_check_result(
            "check_7_distribution_consistency",
            "Distribution Consistency",
            c7_errors,
            warnings=c7_warnings,
            details=distributions,
        ),
        _build_check_result(
            "check_8_clipped_sample_integrity",
            "Clipped Sample Integrity",
            c8_errors,
            warnings=c8_warnings,
            details={"clipped_count": clipped_valid, "standard_count": standard_valid},
        ),
    ]

    all_passed = all(c["passed"] for c in checks)
    manifest_items.sort(key=lambda item: (item["sample_id"], item["filename"]))

    source_hashes = {
        "annotations_json_sha256": compute_sha256_file(ann_json_path) if ann_json_path.exists() else "",
        "annotations_csv_sha256": compute_sha256_file(ann_csv_path) if ann_csv_path.exists() else "",
        "validation_report_sha256": compute_sha256_file(val_report_path) if val_report_path.exists() else "",
    }

    return {
        "all_passed": all_passed,
        "checks": checks,
        "distributions": distributions,
        "manifest_items": manifest_items,
        "source_hashes": source_hashes,
        "schema_version": store_schema_version,
        "coordinate_space": store_coord_space,
    }


def _render_freeze_report(manifest: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    dists = manifest["distributions"]
    all_warnings = [w for c in checks for w in c.get("warnings", [])]
    lines = [
        "# Personal Dataset Freeze & Integrity Report",
        "",
        "## 1. Dataset Identification",
        "",
        f"- **Dataset Name:** `{manifest['dataset_name']}`",
        f"- **Freeze Date (UTC):** `{manifest['freeze_date']}`",
        f"- **Dataset Version:** `{manifest['dataset_version']}`",
        f"- **Schema Version:** `{manifest['schema_version']}`",
        f"- **Coordinate Space:** `{manifest['coordinate_space']}`",
        f"- **Manifest Format Version:** `{manifest['manifest_format_version']}`",
        f"- **Final Freeze Status:** `{manifest['integrity_verification_status']}`",
        "",
        "## 2. Image & Split Counts",
        "",
        f"- **Total Photographs:** `{manifest['total_image_count']}`",
        f"- **Standard Documents (`is_clipped=false`):** `{manifest['standard_image_count']}`",
        f"- **Clipped Documents (`is_clipped=true`):** `{manifest['clipped_image_count']}`",
        f"- **Boundary Touching (`touches_boundary=true`, standard):** `{dists['touches_boundary']['standard_touching_boundary']}`",
        "",
        "## 3. Integrity Verification Results",
        "",
        "| Check | Status | Errors | Warnings | Key Details |",
        "| :--- | :---: | ---: | ---: | :--- |",
    ]
    for chk in checks:
        st = "PASS" if chk["passed"] else "FAIL"
        lines.append(
            f"| {chk['name']} (`{chk['check_id']}`) | `{st}` | {len(chk['errors'])} | "
            f"{len(chk['warnings'])} | `{json.dumps(chk['details'], sort_keys=True)}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Check-by-Check Summary",
            "",
            f"- **Annotation Integrity:** Passed (`{manifest['total_image_count']}/{manifest['total_image_count']}` matched, 0 orphan, 0 unannotated, CSV/JSON synced).",
            f"- **Geometry Validation:** Passed (`{manifest['standard_image_count']}` convex standard quads + `{manifest['clipped_image_count']}` visible clipped polygons).",
            f"- **SHA-256 Verification:** Passed (`{checks[3]['details'].get('unique_sha256_count', 0)}` unique checksums, 0 exact duplicates).",
            f"- **Near-Duplicate Verification:** Passed (`dHash` Hamming threshold `<= {checks[4]['details'].get('dhash_hamming_threshold', DHASH_NEAR_DUP_THRESHOLD)}`, 0 near-duplicate pairs).",
            f"- **EXIF Verification:** Passed (actual EXIF tags and `load_image()` corrected dimensions match stored records).",
            "",
            "## 5. Stratification & Distribution Summary",
            "",
            f"- **Aspect Ratio:** `{dists['aspect_category']}`",
            f"- **EXIF Strata:** `{dists['exif_stratum']}`",
            f"- **Document Orientation (deg):** `{dists['document_orientation_deg']}`",
            f"- **Spatial Position:** `{dists['position_category']}`",
            f"- **Lighting Condition:** `{dists['lighting_condition']}`",
            f"- **Background Type:** `{dists['background_type']}`",
            f"- **Clipped vs Standard:** `{dists['clipped_vs_standard']}`",
            f"- **Boundary Touching:** `{dists['touches_boundary']}`",
            "",
            "## 6. Manifest Location & Checksums",
            "",
            "- **Manifest Path:** `results/metrics/personal_dataset_manifest.json`",
            f"- **Manifest Content SHA-256:** `{manifest['manifest_content_sha256']}`",
            f"- **Annotations JSON SHA-256:** `{manifest['source_hashes']['annotations_json_sha256']}`",
            f"- **Annotations CSV SHA-256:** `{manifest['source_hashes']['annotations_csv_sha256']}`",
            "",
            "## 7. Warnings & Non-Blocking Observations",
            "",
        ]
    )
    if all_warnings:
        for w in all_warnings:
            lines.append(f"- **Warning (non-blocking):** {w}")
    else:
        lines.append("- None.")

    lines.extend(
        [
            "",
            "## 8. Final Freeze Policy Declaration",
            "",
            f"- **Final Freeze Status:** `{manifest['integrity_verification_status']}`",
            f"- Original photographs under `data/raw/personal_photos/` and canonical annotations under `data/annotations/` are immutable for version `{manifest['dataset_version']}`. Any correction requires incrementing the dataset version and regenerating the manifest.",
        ]
    )
    return "\n".join(lines) + "\n"


def freeze_personal_dataset(
    *,
    photos_dir: Path | None = None,
    annotations_dir: Path | None = None,
    manifest_path: Path | None = None,
    report_path: Path | None = None,
    config: FreezeConfig | None = None,
    freeze_date: str | None = None,
) -> dict[str, Any]:
    """Run all 8 integrity checks and freeze the baseline manifest & report iff all pass."""
    cfg = config or FreezeConfig()
    data_dir = get_data_dir()
    results_dir = get_results_dir()
    eff_photos_dir = photos_dir or (data_dir / "raw" / "personal_photos")
    eff_ann_dir = annotations_dir or (data_dir / "annotations")
    eff_manifest_path = manifest_path or (results_dir / "metrics" / "personal_dataset_manifest.json")
    eff_report_path = report_path or (results_dir / "metrics" / "personal_dataset_freeze_report.md")

    audit = run_all_integrity_checks(photos_dir=eff_photos_dir, annotations_dir=eff_ann_dir, cfg=cfg)
    if not audit["all_passed"]:
        failing = [c for c in audit["checks"] if not c["passed"]]
        return {
            "frozen": False,
            "integrity_verification_status": "FAILED_UNFROZEN",
            "failing_checks": failing,
            "checks": audit["checks"],
        }

    eff_freeze_date = freeze_date or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_core: dict[str, Any] = {
        "dataset_name": cfg.dataset_name,
        "dataset_version": cfg.dataset_version,
        "freeze_date": eff_freeze_date,
        "schema_version": audit["schema_version"],
        "coordinate_space": audit["coordinate_space"],
        "total_image_count": cfg.expected_total_count,
        "standard_image_count": cfg.expected_standard_count,
        "clipped_image_count": cfg.expected_clipped_count,
        "integrity_verification_status": "frozen",
        "manifest_format_version": cfg.manifest_format_version,
        "dhash_hamming_threshold": cfg.dhash_max_hamming,
        "source_hashes": audit["source_hashes"],
        "distributions": audit["distributions"],
        "checks_summary": [
            {"check_id": c["check_id"], "passed": c["passed"], "warnings": c["warnings"]}
            for c in audit["checks"]
        ],
        "images": audit["manifest_items"],
    }
    content_sha = _canonical_json_sha256(manifest_core)
    manifest = {**manifest_core, "manifest_content_sha256": content_sha}

    _atomic_write_text(eff_manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    report_text = _render_freeze_report(manifest, audit["checks"])
    _atomic_write_text(eff_report_path, report_text)

    return {
        "frozen": True,
        "integrity_verification_status": "frozen",
        "manifest_path": eff_manifest_path.as_posix(),
        "report_path": eff_report_path.as_posix(),
        "manifest_content_sha256": content_sha,
        "checks": audit["checks"],
        "manifest": manifest,
    }


def verify_personal_manifest(
    *,
    photos_dir: Path | None = None,
    annotations_dir: Path | None = None,
    manifest_path: Path | None = None,
    config: FreezeConfig | None = None,
) -> dict[str, Any]:
    """Verify an existing frozen manifest against live photographs, annotations, and digest."""
    cfg = config or FreezeConfig()
    data_dir = get_data_dir()
    results_dir = get_results_dir()
    eff_photos_dir = photos_dir or (data_dir / "raw" / "personal_photos")
    eff_ann_dir = annotations_dir or (data_dir / "annotations")
    eff_manifest_path = manifest_path or (results_dir / "metrics" / "personal_dataset_manifest.json")

    errors: list[str] = []
    if not eff_manifest_path.exists():
        return {"verified": False, "errors": [f"Manifest file not found: {eff_manifest_path}"]}

    try:
        manifest = json.loads(eff_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"verified": False, "errors": [f"Failed to parse manifest JSON: {exc}"]}

    if not isinstance(manifest, dict):
        return {"verified": False, "errors": ["Manifest root must be a JSON object."]}

    if manifest.get("integrity_verification_status") != "frozen":
        errors.append(
            f"Manifest status is {manifest.get('integrity_verification_status')!r}, expected 'frozen'."
        )

    stored_digest = manifest.get("manifest_content_sha256", "")
    core = {k: v for k, v in manifest.items() if k != "manifest_content_sha256"}
    recomputed_digest = _canonical_json_sha256(core)
    if stored_digest != recomputed_digest:
        errors.append(
            f"Manifest tampering detected: stored digest {stored_digest!r} != computed {recomputed_digest!r}."
        )

    audit = run_all_integrity_checks(photos_dir=eff_photos_dir, annotations_dir=eff_ann_dir, cfg=cfg)
    if not audit["all_passed"]:
        for chk in audit["checks"]:
            if not chk["passed"]:
                errors.extend(f"[{chk['check_id']}] {e}" for e in chk["errors"])

    # Compare manifest hashes & per-image entries against live dataset
    if manifest.get("source_hashes") != audit["source_hashes"]:
        errors.append("Canonical annotation/report file checksums changed since manifest freeze.")
    if manifest.get("distributions") != audit["distributions"]:
        errors.append("Dataset distributions changed since manifest freeze.")
    if manifest.get("images") != audit["manifest_items"]:
        errors.append("Per-image metadata, checksums, or annotations differ from frozen manifest.")

    return {
        "verified": len(errors) == 0,
        "errors": errors,
        "manifest_path": eff_manifest_path.as_posix(),
        "total_image_count": len(audit["manifest_items"]),
        "manifest_content_sha256": recomputed_digest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Step 5 Personal Dataset Freeze & Integrity Manifest.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing personal_dataset_manifest.json against live photos and annotations.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        res = verify_personal_manifest()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["verified"] else 1

    res = freeze_personal_dataset()
    if not res["frozen"]:
        print("FREEZE FAILED — Mandatory integrity checks failed:")
        for chk in res["failing_checks"]:
            print(f"  - {chk['name']} ({chk['check_id']}): {chk['errors']}")
        return 1

    print("FREEZE VERIFIED — Baseline manifest and report created:")
    print(f"  Manifest : {res['manifest_path']}")
    print(f"  Report   : {res['report_path']}")
    print(f"  Digest   : {res['manifest_content_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
