"""Unit tests for Phase 11 Step 2 read-only dataset archive audit (experiments/audit_datasets.py)."""

from __future__ import annotations

import io
import json
import struct
import zlib
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from experiments.audit_datasets import (
    AuditConfig,
    aggregate_family_classifications,
    audit_single_archive,
    classify_file_role,
    compare_archive_snapshots,
    detect_duplicates,
    identify_subsets_and_classify,
    run_dataset_audit,
    scan_json_complexity,
    snapshot_archives_directory,
    _ImageHashRecord,
)


def _make_jpeg_bytes(
    width: int = 120,
    height: int = 90,
    *,
    exif_orientation: int | None = 1,
    pattern_seed: int = 0,
    rotate_before_save: bool = False,
) -> bytes:
    """Create a synthetic textured JPEG image in memory with optional EXIF orientation."""
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = ((xx * (3 + pattern_seed) + yy * 2) % 256).astype(np.uint8)
    arr[..., 1] = ((yy * (5 + pattern_seed) + xx) % 256).astype(np.uint8)
    arr[..., 2] = (((xx + yy) * (2 + pattern_seed)) % 256).astype(np.uint8)
    # Draw distinct asymmetric block so dHash distinguishes rotations/patterns
    arr[10 : height // 2, 10 : width // 3] = [240, 240, 240]

    pil_img = Image.fromarray(arr, mode="RGB")
    if rotate_before_save and exif_orientation == 6:
        pil_img = pil_img.transpose(Image.Transpose.ROTATE_90)
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        pil_img.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    else:
        pil_img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_png_bytes(width: int = 80, height: int = 80, mode: str = "RGB") -> bytes:
    arr = np.full((height, width, 3 if mode == "RGB" else 4), 180, dtype=np.uint8)
    arr[5:25, 5:35, :3] = [30, 60, 210]
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _corrupt_zip_member_crc(zip_bytes: bytes, target_filename: str) -> bytes:
    """Modify the stored CRC-32 in central directory and local header for ``target_filename``."""
    data = bytearray(zip_bytes)
    eocd_off = data.rfind(b"PK\x05\x06")
    assert eocd_off != -1
    cd_offset = struct.unpack_from("<I", data, eocd_off + 16)[0]
    cd_size = struct.unpack_from("<I", data, eocd_off + 12)[0]
    pos = cd_offset
    found = False
    while pos < cd_offset + cd_size:
        assert data[pos : pos + 4] == b"PK\x01\x02"
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", data, pos + 28)
        name_start = pos + 46
        member_name = data[name_start : name_start + name_len].decode("utf-8")
        if member_name == target_filename:
            # Corrupt CRC-32 in central directory (+16) and local header (+14)
            local_hdr_off = struct.unpack_from("<I", data, pos + 42)[0]
            cd_crc = struct.unpack_from("<I", data, pos + 16)[0]
            struct.pack_into("<I", data, pos + 16, cd_crc ^ 0xFFFFFFFF)
            lh_crc = struct.unpack_from("<I", data, local_hdr_off + 14)[0]
            struct.pack_into("<I", data, local_hdr_off + 14, lh_crc ^ 0xFFFFFFFF)
            found = True
            break
        pos = name_start + name_len + extra_len + comment_len
    assert found, f"Member {target_filename} not found in central directory"
    return bytes(data)


def _make_npy_bytes(arr: np.ndarray, *, allow_pickle: bool = False) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=allow_pickle)
    return buf.getvalue()


@pytest.mark.unit
def test_archive_integrity_snapshot_and_tamper_detection(tmp_path: Path):
    """Verify pre/post snapshot compares dirs, files, sizes, mtimes, and SHA-256s."""
    arch_dir = tmp_path / "archives"
    arch_dir.mkdir()
    zpath = arch_dir / "sample.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("a.txt", "hello")

    pre = snapshot_archives_directory(arch_dir, compute_sha256=True)
    post = snapshot_archives_directory(arch_dir, compute_sha256=True)
    cmp_ok = compare_archive_snapshots(pre, post)
    assert cmp_ok["verified"] is True
    assert cmp_ok["sha256_verified"] is True
    assert cmp_ok["differences"] == []

    # Simulate unexpected output file written inside archives/
    (arch_dir / "stray.txt").write_text("bad", encoding="utf-8")
    post_bad = snapshot_archives_directory(arch_dir, compute_sha256=True)
    cmp_bad = compare_archive_snapshots(pre, post_bad)
    assert cmp_bad["verified"] is False
    assert any("stray.txt" in d for d in cmp_bad["differences"])


@pytest.mark.unit
def test_file_role_and_processing_status_with_crc_precedence(tmp_path: Path):
    """Verify orthogonal file_role, member_integrity_status, inspection_status, and CRC precedence."""
    assert classify_file_role("labels/data.csv") == "annotation"
    assert classify_file_role("labels/data.json") == "annotation"
    assert classify_file_role("Ground_truth/page_1.txt") == "annotation"
    assert classify_file_role("README.txt") == "metadata"
    assert classify_file_role("doc/manual.pdf") == "document"
    assert classify_file_role("clip.mp4") == "video"
    assert classify_file_role("run.py") == "executable"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ann_valid.json", json.dumps({"corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}))
        zf.writestr("ann_broken.json", '{"bad": [1, 2,')
        zf.writestr("bad_img.jpg", b"not-actually-a-jpeg")
        zf.writestr("oversized_ok.jpg", b"A" * 500)
        zf.writestr("oversized_bad_crc.jpg", b"B" * 500)
        zf.writestr("ok_small.jpg", _make_jpeg_bytes())

    corrupted = _corrupt_zip_member_crc(buf.getvalue(), "oversized_bad_crc.jpg")
    zpath = tmp_path / "roles.zip"
    zpath.write_bytes(corrupted)

    cfg = AuditConfig(max_member_bytes=300, max_annotation_bytes=300, probe_samples_per_archive=0)
    summary, members, _, errors, _ = audit_single_archive("roles", "fam_roles", zpath, cfg)
    by_path = {m["member_path"]: m for m in members}

    # Valid JSON annotation is NOT unsupported_format
    assert by_path["ann_valid.json"]["file_role"] == "annotation"
    assert by_path["ann_valid.json"]["member_integrity_status"] == "verified"
    assert by_path["ann_valid.json"]["processing_status"] == "processed"

    # Malformed annotation with valid ZIP CRC -> invalid_annotation (not corrupt_member)
    assert by_path["ann_broken.json"]["file_role"] == "annotation"
    assert by_path["ann_broken.json"]["member_integrity_status"] == "verified"
    assert by_path["ann_broken.json"]["inspection_status"] == "invalid_annotation"
    assert by_path["ann_broken.json"]["processing_status"] == "invalid_annotation"

    # Invalid image bytes with valid ZIP CRC -> invalid_image (not corrupt_member)
    assert by_path["bad_img.jpg"]["file_role"] == "image"
    assert by_path["bad_img.jpg"]["member_integrity_status"] == "verified"
    assert by_path["bad_img.jpg"]["inspection_status"] == "invalid_image"
    assert by_path["bad_img.jpg"]["processing_status"] == "invalid_image"

    # Oversized member passing CRC -> skipped_oversized_bytes
    assert by_path["oversized_ok.jpg"]["member_integrity_status"] == "verified"
    assert by_path["oversized_ok.jpg"]["inspection_status"] == "skipped_oversized_bytes"
    assert by_path["oversized_ok.jpg"]["processing_status"] == "skipped_oversized_bytes"

    # Oversized member failing CRC -> processing_status=corrupt_member, inspection_status preserved!
    assert by_path["oversized_bad_crc.jpg"]["member_integrity_status"] == "crc_failed"
    assert by_path["oversized_bad_crc.jpg"]["inspection_status"] == "skipped_oversized_bytes"
    assert by_path["oversized_bad_crc.jpg"]["processing_status"] == "corrupt_member"
    assert summary["total_members"] == 6
    assert len(errors) >= 4


@pytest.mark.unit
def test_stream_spoofed_uncompressed_header_caught_mid_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """If actual streamed bytes exceed max_member_bytes despite small header, stop buffering and drain to EOF."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.jpg", b"X" * 100)

    zpath = tmp_path / "spoof.zip"
    zpath.write_bytes(buf.getvalue())

    orig_open = zipfile.ZipFile.open

    def _spoofed_open(self: zipfile.ZipFile, name, mode="r", pwd=None, *, force_zip64=False):
        if Path(self.filename or "") == zpath and getattr(name, "filename", name) == "big.jpg":
            return io.BytesIO(b"X" * 200_000)
        return orig_open(self, name, mode=mode, pwd=pwd, force_zip64=force_zip64)

    monkeypatch.setattr(zipfile.ZipFile, "open", _spoofed_open)

    cfg = AuditConfig(max_member_bytes=1024, probe_samples_per_archive=0)
    _, members, _, _, _ = audit_single_archive("spoof", "fam", zpath, cfg)
    assert len(members) == 1
    assert members[0]["declared_file_size"] == 100
    assert members[0]["member_integrity_status"] == "verified"
    assert members[0]["inspection_status"] == "skipped_oversized_bytes"
    assert members[0]["processing_status"] == "skipped_oversized_bytes"
    assert members[0]["actual_uncompressed_bytes"] == 200_000


@pytest.mark.unit
def test_memory_admission_gates_and_3x_probe_budget(tmp_path: Path):
    """Verify pixel/dimension/total-budget skips and 3x loader-probe memory accounting."""
    zpath = tmp_path / "mem.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("ok.jpg", _make_jpeg_bytes(width=100, height=80))
        zf.writestr("too_many_pixels.png", _make_png_bytes(width=200, height=200))

    # 1. Pixel limit triggers skipped_pixel_limit (NOT corrupt_member)
    cfg_pix = AuditConfig(
        max_decoded_pixels=10_000,
        max_total_image_budget_bytes=512 * 1024 * 1024,
        probe_samples_per_archive=1,
    )
    summary, members, _, _, _ = audit_single_archive("mem", "fam", zpath, cfg_pix)
    by_path = {m["member_path"]: m for m in members}
    assert by_path["ok.jpg"]["processing_status"] == "processed"
    assert by_path["too_many_pixels.png"]["member_integrity_status"] == "verified"
    assert by_path["too_many_pixels.png"]["processing_status"] == "skipped_pixel_limit"
    assert summary["loader_probes"][0]["probe_status"] == "passed"

    # 2. Tight total budget admits primary thumbnail decode (1.5x) but rejects 3x + BGR probe
    ok_jpg = _make_jpeg_bytes(width=100, height=80)
    est_dec = 100 * 80 * 3
    primary_est = len(ok_jpg) + int(math_ceil := (est_dec * 3 + 1) // 2) + 1024
    # Budget enough for primary, strictly below 3*len + 100*80*3 + 1.5*est_dec + 1024
    tight_budget = primary_est + 500
    zpath2 = tmp_path / "mem_probe.zip"
    with zipfile.ZipFile(zpath2, "w") as zf:
        zf.writestr("ok.jpg", ok_jpg)

    cfg_probe = AuditConfig(
        fixed_safety_overhead=1024,
        max_total_image_budget_bytes=tight_budget,
        probe_samples_per_archive=1,
    )
    summary2, members2, _, _, _ = audit_single_archive("mem2", "fam", zpath2, cfg_probe)
    assert members2[0]["processing_status"] == "processed"
    assert summary2["loader_probes"][0]["probe_status"] == "skipped_memory_budget"

    # 3. Verify 20 MB default vs raised limit probe distinction using small configurable limit
    cfg_20 = AuditConfig(
        default_loader_limit_mb=0.0005,  # ~524 bytes to exercise cap-rejection cleanly
        raised_loader_limit_mb=5.0,
        probe_samples_per_archive=1,
    )
    summary3, _, _, _, _ = audit_single_archive("mem3", "fam", zpath2, cfg_20)
    pr = summary3["loader_probes"][0]
    assert pr["default_20mb_outcome"] == "rejected_expected_20mb_cap"
    assert pr["raised_100mb_outcome"] == "passed"
    assert pr["probe_status"] == "passed_with_raised_limit"


@pytest.mark.unit
def test_json_and_jsonl_exact_value_token_scanner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Object keys are NOT counted; RFC 8259 numbers & escaped strings handled; limits block json.loads()."""
    sample = json.dumps(
        {
            "key_one": 1,
            "key_two": -3.14e+2,
            "key_three": True,
            "key_four": None,
            "key_five": [False, '{[1,2]} "quoted"'],
        }
    )
    ok, depth, nodes, reason = scan_json_complexity(sample, max_depth=32, max_nodes=250_000)
    assert ok is True
    assert reason is None
    assert depth == 2
    # 1 root object + 1 (1) + 1 (-3.14e+2) + 1 (true) + 1 (null) + 1 array + 1 (false) + 1 (string) = 8
    assert nodes == 8

    # Verify depth > 32 and value_node_count > 250,000 abort BEFORE json.loads()
    deep_json = "[" * 33 + "1" + "]" * 33
    many_vals_json = json.dumps({f"k{i}": i for i in range(12)})

    zpath = tmp_path / "json_limits.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("deep.json", deep_json)
        zf.writestr("many_vals.json", many_vals_json)
        zf.writestr("malformed.json", '{"a": [1, ')
        zf.writestr("jsonl_cum.jsonl", '{"k": 1}\n{"k": [2, 3, 4]}\n{"k": 5}\n')

    # Ensure json.loads is NEVER invoked on deep.json or many_vals.json when limits are tight
    real_loads = json.loads
    loads_inputs: list[str] = []

    def _spy_loads(s: str, *args, **kwargs):
        loads_inputs.append(s)
        return real_loads(s, *args, **kwargs)

    monkeypatch.setattr(json, "loads", _spy_loads)

    cfg = AuditConfig(max_nesting_depth=5, max_parsed_nodes=6, probe_samples_per_archive=0)
    _, members, _, _, _ = audit_single_archive("jl", "fam", zpath, cfg)
    by_path = {m["member_path"]: m for m in members}

    assert by_path["deep.json"]["processing_status"] == "skipped_complexity_limit"
    assert by_path["many_vals.json"]["processing_status"] == "skipped_complexity_limit"
    assert by_path["malformed.json"]["processing_status"] == "invalid_annotation"
    assert by_path["jsonl_cum.jsonl"]["processing_status"] == "skipped_complexity_limit"
    assert deep_json not in loads_inputs
    assert many_vals_json not in loads_inputs
    assert '{"a": [1, ' in loads_inputs


@pytest.mark.unit
def test_yaml_csv_xml_npz_and_forbidden_pickle_guards(tmp_path: Path):
    """Verify streaming YAML alias cap, CSV bounds, XML DTD rejection, NPZ header/CRC/object guards, and pickle safety."""
    # Valid non-object NPZ
    npz_ok_buf = io.BytesIO()
    with zipfile.ZipFile(npz_ok_buf, "w") as nzf:
        nzf.writestr("pts.npy", _make_npy_bytes(np.zeros((4, 2), dtype=np.float32)))

    # Object-dtype NPZ (pickle risk)
    npz_obj_buf = io.BytesIO()
    with zipfile.ZipFile(npz_obj_buf, "w") as nzf:
        nzf.writestr("obj.npy", _make_npy_bytes(np.array([{"a": 1}], dtype=object), allow_pickle=True))

    # Malformed .npy header inside valid NPZ
    npz_bad_hdr_buf = io.BytesIO()
    with zipfile.ZipFile(npz_bad_hdr_buf, "w") as nzf:
        nzf.writestr("bad.npy", b"NOT_A_VALID_NPY_HEADER")

    # Corrupted CRC inside NPZ
    npz_bad_crc_buf = io.BytesIO()
    with zipfile.ZipFile(npz_bad_crc_buf, "w", compression=zipfile.ZIP_DEFLATED) as nzf:
        nzf.writestr("pts.npy", _make_npy_bytes(np.arange(100, dtype=np.float64)))
    npz_bad_crc = _corrupt_zip_member_crc(npz_bad_crc_buf.getvalue(), "pts.npy")

    # YAML alias bomb
    yaml_bomb = "a: &a [1, 2]\nb: [*a, *a, *a, *a, *a]\n"
    xml_dtd = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "bar">]><root>&xxe;</root>'
    csv_many = "\n".join(f"{i},{i+1}" for i in range(25))

    zpath = tmp_path / "security.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("ok.npz", npz_ok_buf.getvalue())
        zf.writestr("obj.npz", npz_obj_buf.getvalue())
        zf.writestr("bad_hdr.npz", npz_bad_hdr_buf.getvalue())
        zf.writestr("bad_crc.npz", npz_bad_crc)
        zf.writestr("bomb.yaml", yaml_bomb)
        zf.writestr("dtd.xml", xml_dtd)
        zf.writestr("many.csv", csv_many)
        zf.writestr("poison.pkl", b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00cos\nsystem\n.")
        zf.writestr("script.py", "print('never run')")

    cfg = AuditConfig(
        max_yaml_aliases=3,
        max_annotation_records=10,
        probe_samples_per_archive=0,
    )
    _, members, _, _, _ = audit_single_archive("sec", "fam", zpath, cfg)
    by_path = {m["member_path"]: m for m in members}

    assert by_path["ok.npz"]["processing_status"] == "header_only"
    assert by_path["obj.npz"]["processing_status"] == "forbidden_or_untrusted_binary"
    assert by_path["bad_hdr.npz"]["member_integrity_status"] == "verified"
    assert by_path["bad_hdr.npz"]["processing_status"] == "invalid_annotation"
    assert by_path["bad_crc.npz"]["member_integrity_status"] == "crc_failed"
    assert by_path["bad_crc.npz"]["processing_status"] == "corrupt_member"
    assert by_path["bomb.yaml"]["processing_status"] == "skipped_complexity_limit"
    assert by_path["dtd.xml"]["processing_status"] == "forbidden_or_untrusted_binary"
    assert by_path["many.csv"]["processing_status"] == "skipped_complexity_limit"
    assert by_path["poison.pkl"]["processing_status"] == "forbidden_or_untrusted_binary"
    assert by_path["script.py"]["file_role"] == "executable"
    assert by_path["script.py"]["processing_status"] == "forbidden_or_untrusted_binary"


@pytest.mark.unit
def test_duplicates_pairwise_and_transitive_cluster_reporting(tmp_path: Path):
    """Verify SHA-256, EXIF-normalized dHash, cross-archive duplicates, and transitive vs clique reporting."""
    img_upright = _make_jpeg_bytes(width=120, height=90, exif_orientation=1, pattern_seed=1)
    img_exif6 = _make_jpeg_bytes(
        width=120, height=90, exif_orientation=6, pattern_seed=1, rotate_before_save=True
    )

    z1 = tmp_path / "a1.zip"
    z2 = tmp_path / "a2.zip"
    with zipfile.ZipFile(z1, "w") as zf:
        zf.writestr("dup1.jpg", img_upright)
        zf.writestr("dup2.jpg", img_upright)  # exact SHA-256 duplicate
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("exif6_copy.jpg", img_exif6)  # cross-archive EXIF-normalized dHash duplicate

    cfg = AuditConfig(probe_samples_per_archive=0)
    _, _, h1, _, _ = audit_single_archive("a1", "f1", z1, cfg)
    _, _, h2, _, _ = audit_single_archive("a2", "f2", z2, cfg)
    all_recs = sorted(h1 + h2, key=lambda r: (r.archive_id, r.member_path))
    for i, r in enumerate(all_recs):
        r.index = i

    pairs, clusters, summary = detect_duplicates(all_recs, cfg)
    assert summary["exact_sha256_pairs"] == 1
    assert summary["cross_archive_pairs"] >= 2
    assert any(p["scope"] == "cross_archive" for p in pairs)
    assert len(clusters) == 1
    assert clusters[0]["cluster_verification_type"] == "fully_pairwise_verified"

    # Synthetic transitive chain A <-> B <-> C where d(A,B)=3, d(B,C)=3, d(A,C)=6 (> 5)
    h_a = 0
    h_b = 0b111  # distance 3 from A
    h_c = 0b111111  # distance 3 from B, distance 6 from A
    chain = [
        _ImageHashRecord(0, "x", "fx", "a.jpg", "sa", h_a, "verified", "a"),
        _ImageHashRecord(1, "x", "fx", "b.jpg", "sb", h_b, "verified", "b"),
        _ImageHashRecord(2, "x", "fx", "c.jpg", "sc", h_c, "verified", "c"),
    ]
    c_pairs, c_clusters, c_summary = detect_duplicates(chain, cfg)
    assert len(c_pairs) == 2
    assert c_summary["transitive_candidate_clusters"] == 1
    assert c_clusters[0]["cluster_verification_type"] == "transitive_candidate_cluster"
    assert c_clusters[0]["verified_pair_count"] == 2
    assert c_clusters[0]["total_possible_pairs"] == 3
    assert c_clusters[0]["max_all_pairs_hamming"] == 6

    # Bounded emission on large identical cluster preserves exact counts without O(k^2) memory
    large_recs = [
        _ImageHashRecord(i, "a1" if i < 150 else "a2", "f", f"m_{i:04d}.jpg", "same_sha", 0xABCD, "verified", f"g{i}")
        for i in range(200)
    ]
    bounded_cfg = AuditConfig(max_duplicate_pairs_per_bucket=25, max_duplicate_pairs_output=100)
    l_pairs, l_clusters, l_summary = detect_duplicates(large_recs, bounded_cfg)
    assert l_summary["exact_sha256_pairs"] == 200 * 199 // 2
    assert l_summary["cross_archive_pairs"] == 150 * 50
    assert l_summary["pairs_output_truncated"] is True
    assert len(l_pairs) == 25
    assert any(p["scope"] == "cross_archive" for p in l_pairs)
    assert len(l_clusters) == 1
    assert l_clusters[0]["cluster_verification_type"] == "fully_pairwise_verified"
    assert l_clusters[0]["verified_pair_count"] == 200 * 199 // 2


@pytest.mark.unit
def test_exif_subsets_exhaustive_family_aggregation_and_reproducibility(tmp_path: Path):
    """Verify EXIF tags 1/3/6/8/invalid/missing, DIR300 cross-ZIP, all 7 family states, and determinism."""
    arch_dir = tmp_path / "archives"
    (arch_dir / "DIR300").mkdir(parents=True)

    # Archive 1: candidate 4-corner dataset with EXIF 1, 3, 6, 8, invalid, missing
    z_eval = arch_dir / "eval.zip"
    with zipfile.ZipFile(z_eval, "w") as zf:
        for idx, tag in enumerate((1, 3, 6, 8, 99, None), start=1):
            zf.writestr(f"All My Dataset/({idx}).jpg", _make_jpeg_bytes(exif_orientation=tag))
            zf.writestr(f"All My Dataset/({idx}).csv", "10,10,100,10,100,80,10,80\n")

    # Archive 2: SmartDoc-like resolved subsets (Nokia + Samsung) with OCR txt (enhancement_stress_only)
    z_stress = arch_dir / "stress.zip"
    with zipfile.ZipFile(z_stress, "w") as zf:
        for i in range(6):
            zf.writestr(f"RootWrap/Nokia/img_{i}.jpg", _make_jpeg_bytes(pattern_seed=i))
            # Mixed OCR prose containing an isolated 8-number receipt line must stay enhancement_stress_only
            zf.writestr(
                f"RootWrap/Nokia/img_{i}.txt",
                "Receipt Header\n2.05 18 13 38 0045 08 0131 106\nFooter Text\n",
            )
            zf.writestr(f"RootWrap/Samsung/img_{i}.jpg", _make_jpeg_bytes(pattern_seed=i + 10))
            zf.writestr(f"RootWrap/Samsung/img_{i}.txt", "OCR text only\n")

    # DIR300 Part 001 (images) & Part 002 (annotations) tested independently and combined
    z_d1 = arch_dir / "DIR300" / "001.zip"
    z_d2 = arch_dir / "DIR300" / "002.zip"
    with zipfile.ZipFile(z_d1, "w") as zf:
        for i in range(5):
            zf.writestr(f"d_{i}.png", _make_png_bytes())
    with zipfile.ZipFile(z_d2, "w") as zf:
        for i in range(5):
            zf.writestr(f"d_{i}.csv", "5,5,70,5,70,70,5,70\n")

    specs = (
        ("eval", "eval_fam", "archives/eval.zip"),
        ("stress", "stress_fam", "archives/stress.zip"),
        ("DIR300_part1", "DIR300", "archives/DIR300/001.zip"),
        ("DIR300_part2", "DIR300", "archives/DIR300/002.zip"),
    )
    metrics_dir = tmp_path / "results" / "metrics"
    report_path = tmp_path / "results" / "dataset_audit_report.md"
    cfg = AuditConfig(probe_samples_per_archive=1)

    res1 = run_dataset_audit(
        project_root=tmp_path,
        archives_specs=specs,
        archives_dir=arch_dir,
        metrics_dir=metrics_dir,
        report_path=report_path,
        config=cfg,
    )
    snap1 = {
        p.name: p.read_bytes()
        for p in sorted(metrics_dir.glob("*")) + [report_path]
    }

    res2 = run_dataset_audit(
        project_root=tmp_path,
        archives_specs=specs,
        archives_dir=arch_dir,
        metrics_dir=metrics_dir,
        report_path=report_path,
        config=cfg,
    )
    snap2 = {
        p.name: p.read_bytes()
        for p in sorted(metrics_dir.glob("*")) + [report_path]
    }

    # Byte-identical deterministic outputs
    assert snap1 == snap2
    assert res1["archive_integrity"]["verified"] is True
    assert res2["archive_integrity"]["verified"] is True

    by_id = {ar["archive_id"]: ar for ar in res1["archives"]}
    assert by_id["eval"]["archive_classification"] == "4_corner_flat_eval"
    assert by_id["eval"]["subset_identification_status"] == "archive_level_fallback"
    assert by_id["eval"]["exif_orientation_counts"]["orientation_1"] == 1
    assert by_id["eval"]["exif_orientation_counts"]["orientation_3"] == 1
    assert by_id["eval"]["exif_orientation_counts"]["orientation_6"] == 1
    assert by_id["eval"]["exif_orientation_counts"]["orientation_8"] == 1
    assert by_id["eval"]["exif_orientation_counts"]["invalid_or_corrupt"] == 1
    assert by_id["eval"]["exif_orientation_counts"]["missing_default_1"] == 1

    assert by_id["stress"]["subset_identification_status"] == "resolved_subsets"
    assert by_id["stress"]["archive_classification"] == "enhancement_stress_only"
    assert res1["families"]["DIR300"]["family_classification"] == "mixed_subset_eval_and_incompatible"

    # Exhaustive 7-state family aggregation mapping check
    def _mock_ar(fam: str, aid: str, classes: list[str]) -> dict:
        return {
            "archive_id": aid,
            "family_id": fam,
            "archive_classification": classes[0],
            "subset_identification_status": "resolved_subsets",
            "subsets": [{"subset_id": f"s{i}", "classification": c} for i, c in enumerate(classes)],
        }

    agg = aggregate_family_classifications(
        [
            _mock_ar("f1", "a", ["4_corner_flat_eval"]),
            _mock_ar("f2", "a", ["enhancement_stress_only"]),
            _mock_ar("f3", "a", ["incompatible_or_no_quad_gt"]),
            _mock_ar("f4", "a", ["4_corner_flat_eval", "enhancement_stress_only"]),
            _mock_ar("f5", "a", ["4_corner_flat_eval", "incompatible_or_no_quad_gt"]),
            _mock_ar("f6", "a", ["enhancement_stress_only", "incompatible_or_no_quad_gt"]),
            _mock_ar(
                "f7",
                "a",
                ["4_corner_flat_eval", "enhancement_stress_only", "incompatible_or_no_quad_gt"],
            ),
        ]
    )
    assert agg["f1"]["family_classification"] == "4_corner_flat_eval"
    assert agg["f2"]["family_classification"] == "enhancement_stress_only"
    assert agg["f3"]["family_classification"] == "incompatible_or_no_quad_gt"
    assert agg["f4"]["family_classification"] == "mixed_subset_eval_and_stress"
    assert agg["f5"]["family_classification"] == "mixed_subset_eval_and_incompatible"
    assert agg["f6"]["family_classification"] == "mixed_subset_stress_and_incompatible"
    assert agg["f7"]["family_classification"] == "mixed_subset_all_categories"
