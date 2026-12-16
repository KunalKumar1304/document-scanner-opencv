"""Unit tests for Phase 11 Step 3 external annotation verification (experiments/verify_external_annotations.py)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps
import pytest

from experiments.verify_external_annotations import (
    Step3Config,
    classify_coordinate_bounds,
    compile_evaluation_manifest,
    compute_streaming_intra_duplicates,
    evaluate_quad_geometry_and_bounds,
    parse_and_validate_csv_annotation,
    run_machine_verification,
    transform_quad_exif,
)
from src.preprocessing.loader import load_image


def _make_marker_image_bytes(
    *,
    width: int = 120,
    height: int = 80,
    exif_tag: int | None = 1,
    markers: list[tuple[int, int, tuple[int, int, int]]] | None = None,
) -> bytes:
    """Create a synthetic raw RGB PNG/JPEG with high-contrast pixel markers at specified raw indices."""
    arr = np.full((height, width, 3), 40, dtype=np.uint8)
    # Use asymmetric gradient background so dHash discriminates rotations cleanly
    yy, xx = np.mgrid[0:height, 0:width]
    arr[..., 0] = np.clip(30 + xx, 0, 255).astype(np.uint8)
    arr[..., 1] = np.clip(50 + yy * 2, 0, 255).astype(np.uint8)
    if markers:
        for mx, my, color in markers:
            # Stamp crisp 3x3 cross/dot centered on exact pixel (mx, my) using lossless PNG or exact JPEG
            y0, y1 = max(0, my - 1), min(height, my + 2)
            x0, x1 = max(0, mx - 1), min(width, mx + 2)
            arr[y0:y1, x0:x1] = color
            arr[my, mx] = color

    pil = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    if markers is not None:
        # Lossless TIFF or PNG preserves exact per-pixel marker intensities cleanly
        exif = Image.Exif()
        if exif_tag is not None:
            exif[274] = exif_tag
        pil.save(buf, format="TIFF", exif=exif.tobytes())
    else:
        if exif_tag is not None:
            exif = Image.Exif()
            exif[274] = exif_tag
            pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
        else:
            pil.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.mark.unit
@pytest.mark.parametrize("exif_tag", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exif_coordinate_transforms_match_pillow_exif_transpose_exact(exif_tag: int):
    """Empirical proof that transform_quad_exif maps raw pixel indices onto ImageOps.exif_transpose pixels (0 px error)."""
    w_raw, h_raw = 120, 80
    # Four asymmetric interior corner markers in raw pixel coordinates
    raw_corners = [(14, 10), (105, 16), (98, 66), (20, 61)]
    marker_colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
    ]
    raw_bytes = _make_marker_image_bytes(
        width=w_raw,
        height=h_raw,
        exif_tag=exif_tag,
        markers=[(x, y, c) for (x, y), c in zip(raw_corners, marker_colors)],
    )

    corr_bgr, _ = load_image(raw_bytes, max_upload_size_mb=10.0, exif_auto_orient=True)
    corr_rgb = cv2.cvtColor(corr_bgr, cv2.COLOR_BGR2RGB)

    trans_coords, w_corr, h_corr = transform_quad_exif(
        raw_corners, w_raw, h_raw, exif_tag, convention="pixel_index"
    )
    assert (corr_rgb.shape[1], corr_rgb.shape[0]) == (w_corr, h_corr)

    for (tx, ty), expected_rgb in zip(trans_coords, marker_colors):
        ix, iy = int(round(tx)), int(round(ty))
        assert abs(tx - ix) == 0.0 and abs(ty - iy) == 0.0
        actual_rgb = tuple(int(v) for v in corr_rgb[iy, ix])
        assert actual_rgb == expected_rgb

    if exif_tag == 3:
        # Bounds alone fit both, yet 180-deg transformed corners differ cleanly from unchanged raw corners
        raw_geom = evaluate_quad_geometry_and_bounds(raw_corners, w_raw, h_raw)
        dir_geom = evaluate_quad_geometry_and_bounds(raw_corners, w_corr, h_corr)
        assert classify_coordinate_bounds(raw_geom=raw_geom, corr_direct_geom=dir_geom) == "both"
        assert max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(trans_coords, raw_corners)) > 20.0


@pytest.mark.unit
def test_csv_schema_validation_edge_cases_and_geometry_bounds():
    """Verify header, 8- vs 9-col, multi-row rejection, NaN rejection, and convex/bowtie checks."""
    cfg = Step3Config()

    # Valid 9-col headerless row with camera string
    ok9 = parse_and_validate_csv_annotation(b'10,10,100,10,100,70,10,70,"Samsung SM-J500F"\n', cfg)
    assert ok9["ok"] is True
    assert ok9["column_count"] == 9
    assert ok9["header_present"] is False
    assert ok9["device_model"] == "Samsung SM-J500F"

    # Valid 8-col with header row
    ok8_hdr = parse_and_validate_csv_annotation(
        b"x1,y1,x2,y2,x3,y3,x4,y4\n10,10,100,10,100,70,10,70\n", cfg
    )
    assert ok8_hdr["ok"] is True
    assert ok8_hdr["header_present"] is True
    assert ok8_hdr["column_count"] == 8

    # Ambiguous multi-row CSV rejected (never silently takes row 0)
    multi = parse_and_validate_csv_annotation(
        b"10,10,100,10,100,70,10,70\n15,15,90,15,90,65,15,65\n", cfg
    )
    assert multi["ok"] is False
    assert multi["error_code"] == "ambiguous_multi_row_csv"

    # NaN coordinate rejected
    bad_nan = parse_and_validate_csv_annotation(b"10,10,nan,10,100,70,10,70\n", cfg)
    assert bad_nan["ok"] is False
    assert bad_nan["error_code"] == "non_numeric_or_nonfinite_coordinate"

    # Self-intersecting bowtie quad rejected
    bowtie = evaluate_quad_geometry_and_bounds([(10, 10), (100, 70), (100, 10), (10, 70)], 120, 80)
    assert bowtie["convex_valid"] is False

    # Pixel-index vs pixel-edge bounds distinction
    edge_fit = evaluate_quad_geometry_and_bounds([(0, 0), (120, 0), (120, 80), (0, 80)], 120, 80)
    assert edge_fit["convex_valid"] is True
    assert edge_fit["in_bounds_pixel_index"] is False
    assert edge_fit["in_bounds_pixel_edge"] is True


@pytest.mark.unit
def test_streaming_union_find_intra_duplicates_and_unknown_cross_archive():
    """Verify O(N) streaming Union-Find clustering without edge lists, plus honest unknown/unverified status."""
    recs = [
        {"member_path": "a.jpg", "sha256": "s1", "dhash_int": 0x0},
        {"member_path": "b.jpg", "sha256": "s1", "dhash_int": 0x0},
        {"member_path": "c.jpg", "sha256": "s2", "dhash_int": 0b111},  # dist 3 from a,b
        {"member_path": "d.jpg", "sha256": "s3", "dhash_int": 0b111111},  # dist 3 from c, 6 from a,b (transitive!)
        {"member_path": "e.jpg", "sha256": "s4", "dhash_int": 0xFFFF0000FFFF0000},
    ]
    cfg = Step3Config(dhash_max_hamming=5)
    by_member, clusters = compute_streaming_intra_duplicates(recs, cfg)

    assert by_member["e.jpg"]["intra_duplicate_cluster_id"] == "singleton"
    assert by_member["a.jpg"]["intra_duplicate_cluster_id"] == by_member["d.jpg"]["intra_duplicate_cluster_id"]
    assert by_member["a.jpg"]["intra_cluster_size"] == 4
    assert by_member["a.jpg"]["intra_cluster_verification_type"] == "transitive_candidate_cluster"
    assert by_member["a.jpg"]["unresolved_intra_transitive_duplicate"] is True
    assert len(clusters) == 1
    assert clusters[0]["max_all_pairs_hamming"] == 6


@pytest.mark.unit
def test_end_to_end_step3_missing_exif_quarantine_sha_staleness_and_determinism(tmp_path: Path):
    """Test two-stage verification, missing_exif strict review gate, 3-panel overlays, SHA staleness, and determinism."""
    arch_dir = tmp_path / "archives"
    arch_dir.mkdir(parents=True)
    results_dir = tmp_path / "results"
    metrics_dir = results_dir / "metrics"
    overlays_dir = results_dir / "comparisons" / "step3"
    report_path = results_dir / "external_annotation_verification_report.md"

    # Provide Step 2 outputs showing pairs_output_truncated=True and 1 confirmed cross-archive match
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "dataset_audit.json").write_text(
        json.dumps({"duplicate_summary": {"pairs_output_truncated": True}}), encoding="utf-8"
    )
    (metrics_dir / "dataset_audit_duplicates_clusters.csv").write_text(
        "cluster_id,member_count,verified_pair_count,total_possible_pairs,max_verified_edge_hamming,"
        "max_all_pairs_hamming,cluster_verification_type,is_cross_archive,archives_involved,sample_members\n"
        "C00001,2,1,1,0,0,fully_pairwise_verified,True,other;x3nm4cxr83-3,x3nm4cxr83-3:All My Dataset/(1).jpg;other:x.jpg\n",
        encoding="utf-8",
    )
    (metrics_dir / "dataset_audit_duplicates_pairs.csv").write_text(
        "archive_a,member_a,archive_b,member_b,match_type,hamming_distance,scope,variant_relation\n"
        "x3nm4cxr83-3,All My Dataset/(1).jpg,other,x.jpg,sha256,0,cross_archive,cross_archive\n",
        encoding="utf-8",
    )

    # Raw 120x80 images:
    # (1) EXIF 1, valid
    # (2) EXIF 6 (raw_only coords inside 120x80 exceeding 80 width -> transformed into 80x120 cleanly!)
    # (3) EXIF 3 (180-deg)
    # (4) missing EXIF tag 274
    # (5) missing EXIF tag 274 (left unreviewed -> must remain quarantined!)
    # (6) EXIF 2 (mirrored -> quarantined_rare_or_mirrored_exif)
    # (7) multi-row CSV -> excluded
    # (99) unmatched .csv + nonstandard .jpg 2
    zpath = arch_dir / "x3nm4cxr83-3.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("All My Dataset/(1).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=1))
        zf.writestr("All My Dataset/(1).csv", '10,10,110,10,110,70,10,70,"CamA"\n')

        zf.writestr("All My Dataset/(2).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=6))
        zf.writestr("All My Dataset/(2).csv", '10,10,110,10,110,70,10,70,"CamA"\n')

        zf.writestr("All My Dataset/(3).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=3))
        zf.writestr("All My Dataset/(3).csv", '15,15,105,15,105,65,15,65,"CamA"\n')
        # Add second EXIF 3 (both) sample left unreviewed to test unanimous stratum promotion
        zf.writestr("All My Dataset/(8).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=3))
        zf.writestr("All My Dataset/(8).csv", '18,18,102,18,102,62,18,62,"CamA"\n')

        zf.writestr("All My Dataset/(4).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=None))
        zf.writestr("All My Dataset/(4).csv", '10,10,110,10,110,70,10,70,"CamA"\n')

        zf.writestr("All My Dataset/(5).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=None))
        zf.writestr("All My Dataset/(5).csv", '12,12,108,12,108,68,12,68,"CamA"\n')

        zf.writestr("All My Dataset/(6).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=2))
        zf.writestr("All My Dataset/(6).csv", '12,12,108,12,108,68,12,68,"CamA"\n')

        zf.writestr("All My Dataset/(7).jpg", _make_marker_image_bytes(width=120, height=80, exif_tag=1))
        zf.writestr("All My Dataset/(7).csv", "10,10,100,10,100,70,10,70\n11,11,99,11,99,69,11,69\n")

        zf.writestr("All My Dataset/(99).csv", "10,10,100,10,100,70,10,70\n")
        zf.writestr("All My Dataset/(1).jpg 2", b"unused")

    cfg = Step3Config(archive_relpath="archives/x3nm4cxr83-3.zip", loader_max_upload_size_mb=100.0)
    machine1 = run_machine_verification(
        project_root=tmp_path,
        archive_path=zpath,
        archives_dir=arch_dir,
        metrics_dir=metrics_dir,
        overlays_dir=overlays_dir,
        config=cfg,
    )
    machine_bytes_before_compile = (metrics_dir / "external_machine_candidates.json").read_bytes()

    assert machine1["archive_integrity"]["verified"] is True
    assert machine1["summary"]["total_paired_candidates"] == 8
    assert machine1["summary"]["unmatched_or_nonstandard_count"] == 2
    assert machine1["summary"]["exif_stratum_counts"]["missing_exif"] == 2
    # Pair (7) failed multi-row CSV before EXIF inspection, so orientation_1 count is 1
    assert machine1["summary"]["exif_stratum_counts"]["orientation_1"] == 1
    assert machine1["summary"]["exif_stratum_counts"]["orientation_3"] == 2
    assert machine1["summary"]["exif_stratum_counts"]["mirrored_or_rare_2"] == 1

    by_id = {c["pair_id"]: c for c in machine1["candidates"]}
    assert by_id["x3nm4cxr83-3::(2)"]["coordinate_bounds_category"] == "raw_only"
    assert by_id["x3nm4cxr83-3::(6)"]["machine_status"] == "quarantined_rare_or_mirrored_exif"
    assert by_id["x3nm4cxr83-3::(7)"]["machine_status"] == "excluded_parse_or_schema_error"
    assert by_id["x3nm4cxr83-3::(1)"]["cross_archive_duplicate_status"] == "confirmed_cross_archive_duplicate"
    assert by_id["x3nm4cxr83-3::(2)"]["cross_archive_duplicate_status"] == "unknown/unverified"

    # Verify 3-panel overlay PNG exists and has expected horizontal 3-panel aspect ratio
    ov_path = tmp_path / by_id["x3nm4cxr83-3::(3)"]["overlay_path"]
    assert ov_path.exists()
    ov_img = cv2.imread(str(ov_path))
    assert ov_img is not None and ov_img.shape[1] > ov_img.shape[0] * 2

    # Populate human review ledger:
    # - Confirm pair (4) [missing_exif] explicitly -> must become verified_individual
    # - Leave pair (5) [missing_exif] unreviewed -> MUST stay quarantined_unresolved_space!
    # - Tamper image_sha256 on pair (1) -> stale review must quarantine pair (1)!
    rev_path = metrics_dir / "external_visual_review_log.json"
    rev_doc = json.loads(rev_path.read_text(encoding="utf-8"))
    for r in rev_doc["reviews"]:
        if r["pair_id"] == "x3nm4cxr83-3::(1)":
            r["reviewer_decision"] = "confirmed_aligned"
            r["coordinate_hypothesis"] = "raw_transformed"
            r["image_sha256"] = "0" * 64  # force stale SHA mismatch!
        elif r["pair_id"] == "x3nm4cxr83-3::(2)":
            r["reviewer_decision"] = "confirmed_aligned"
            r["coordinate_hypothesis"] = "raw_transformed"
            r["review_rationale"] = "R0-R3 align on portrait upright document"
        elif r["pair_id"] == "x3nm4cxr83-3::(3)":
            # Only pair (3) is individually reviewed, while pair (8) is left unreviewed to test EXIF-3 consensus
            r["reviewer_decision"] = "confirmed_aligned"
            r["coordinate_hypothesis"] = "raw_transformed"
            r["review_rationale"] = "EXIF 3: R0-R3 align after 180-deg transform"
        elif r["pair_id"] == "x3nm4cxr83-3::(4)":
            r["reviewer_decision"] = "confirmed_aligned"
            r["coordinate_hypothesis"] = "missing_exif_visual_identity"
            r["review_rationale"] = "Visually verified upright despite missing EXIF"
    # Simulate pair (8) being left unreviewed in ledger (or remove pair (8) from reviewed entries)
    rev_doc["reviews"] = [r for r in rev_doc["reviews"] if r["pair_id"] != "x3nm4cxr83-3::(8)"]
    rev_path.write_text(json.dumps(rev_doc, indent=2), encoding="utf-8")

    manifest = compile_evaluation_manifest(
        project_root=tmp_path,
        archives_dir=arch_dir,
        metrics_dir=metrics_dir,
        report_path=report_path,
        config=cfg,
    )
    # Immutable machine candidates preserved untouched!
    assert (metrics_dir / "external_machine_candidates.json").read_bytes() == machine_bytes_before_compile
    assert manifest["archive_integrity"]["verified"] is True
    assert report_path.exists()

    m_by_id = {s["pair_id"]: s for s in manifest["samples"]}
    assert m_by_id["x3nm4cxr83-3::(1)"]["final_eligibility_status"] == "quarantined_unresolved_space"
    assert m_by_id["x3nm4cxr83-3::(2)"]["final_eligibility_status"] == "verified_individual"
    assert m_by_id["x3nm4cxr83-3::(4)"]["final_eligibility_status"] == "verified_individual"
    assert m_by_id["x3nm4cxr83-3::(4)"]["review_coverage"] == "individually_visually_reviewed"
    # Unreviewed missing_exif NEVER inherits eligibility!
    assert m_by_id["x3nm4cxr83-3::(5)"]["final_eligibility_status"] == "quarantined_unresolved_space"
    assert m_by_id["x3nm4cxr83-3::(5)"]["review_coverage"] == "unreviewed_quarantined"
    # EXIF 3 unanimous stratum promotes unreviewed neighbor (8) cleanly
    assert m_by_id["x3nm4cxr83-3::(3)"]["final_eligibility_status"] == "verified_individual"
    assert m_by_id["x3nm4cxr83-3::(8)"]["final_eligibility_status"] == "verified_stratum_inferred"
    assert m_by_id["x3nm4cxr83-3::(8)"]["review_coverage"] == "stratum_convention_supported"
    # Rare EXIF 2 never promotes!
    assert m_by_id["x3nm4cxr83-3::(6)"]["final_eligibility_status"] == "quarantined_unresolved_space"

    # Now add a conflicting hypothesis on pair (3) vs pair (9) -> must block stratum promotion!
    # Also test ambiguous_needs_followup blocking stratum inference cleanly on a copy of review doc
    rev_conflict = json.loads(rev_path.read_text(encoding="utf-8"))
    rev_conflict["reviews"].append(
        {
            "pair_id": "x3nm4cxr83-3::(8)",
            "image_sha256": by_id["x3nm4cxr83-3::(8)"]["image_sha256"],
            "annotation_sha256": by_id["x3nm4cxr83-3::(8)"]["annotation_sha256"],
            "reviewer_decision": "ambiguous_needs_followup",
            "coordinate_hypothesis": "unresolved",
            "review_rationale": "ambiguous check",
        }
    )
    rev_path.write_text(json.dumps(rev_conflict, indent=2), encoding="utf-8")
    m_conflict = compile_evaluation_manifest(
        project_root=tmp_path,
        archives_dir=arch_dir,
        metrics_dir=metrics_dir,
        report_path=report_path,
        config=cfg,
    )
    mc_by_id = {s["pair_id"]: s for s in m_conflict["samples"]}
    assert mc_by_id["x3nm4cxr83-3::(8)"]["final_eligibility_status"] == "quarantined_unresolved_space"
    assert "orientation_3::both" not in m_conflict["summary"]["resolved_stratum_hypotheses"]

    # Re-run machine verification to confirm deterministic output + review ledger preservation
    rev_doc_orig = json.loads(rev_path.read_text(encoding="utf-8"))
    rev_doc_orig["reviews"] = [r for r in rev_doc_orig["reviews"] if r["pair_id"] != "x3nm4cxr83-3::(8)"]
    rev_path.write_text(json.dumps(rev_doc_orig, indent=2), encoding="utf-8")
    run_machine_verification(
        project_root=tmp_path,
        archive_path=zpath,
        archives_dir=arch_dir,
        metrics_dir=metrics_dir,
        overlays_dir=overlays_dir,
        config=cfg,
    )
    assert (metrics_dir / "external_machine_candidates.json").read_bytes() == machine_bytes_before_compile
