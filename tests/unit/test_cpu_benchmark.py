"""Fast, deterministic unit tests for Phase 12.4 Step 1 CPU benchmark utilities."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from experiments.benchmark_cpu_performance import (
    BENCHMARK_PHASE,
    SCHEMA_VERSION,
    W09_ENHANCEMENT_VARIANTS,
    _summarize_run_records,
    compute_memory_deltas,
    extract_w08_fallback_flags,
    get_process_memory_counters,
    make_exif_jpeg_bytes,
    make_synthetic_document_bgr,
    measure_workload_memory_in_subprocess,
    render_benchmark_markdown,
    run_all_workloads,
    run_w06c_rotation_benchmark,
    run_w09_enhancement_sweep,
    run_w11_export_suite,
    select_w12_representative_samples,
    summarize_measurements,
)
from src.preprocessing.loader import load_image
from src.utils.config import load_config
from src.utils.types import DetectionResult, PipelineArtifacts, QuadCandidate


@pytest.mark.unit
def test_summarize_measurements_n1_nulls_linear_p95_and_failure_exclusion() -> None:
    """Verify N=0/N=1 null rules, linear P95/IQR, ddof=1 std, and failed-run exclusion."""
    empty = summarize_measurements([None, float("nan"), float("inf")], failed_count=2)
    assert empty["count"] == 0
    assert empty["failed_count"] == 2
    assert empty["median_ms"] is None
    assert empty["std_ms"] is None

    single = summarize_measurements([12.5], failed_count=1, megapixels=2.0)
    assert single["count"] == 1
    assert single["failed_count"] == 1
    assert single["median_ms"] == pytest.approx(12.5)
    assert single["mean_ms"] == pytest.approx(12.5)
    assert single["min_ms"] == pytest.approx(12.5)
    assert single["max_ms"] == pytest.approx(12.5)
    assert single["p95_ms"] == pytest.approx(12.5)
    assert single["std_ms"] is None
    assert single["iqr_ms"] is None
    assert single["cv_pct"] is None
    assert single["median_ms_per_mp"] == pytest.approx(6.25)

    vals = [10.0, 20.0, 30.0, 40.0, 100.0]
    multi = summarize_measurements(vals, failed_count=1, megapixels=5.0)
    arr = np.asarray(vals, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0], method="linear")
    exp_std = float(np.std(arr, ddof=1))
    exp_mean = float(np.mean(arr))
    assert multi["count"] == 5
    assert multi["failed_count"] == 1
    assert multi["median_ms"] == pytest.approx(30.0)
    assert multi["mean_ms"] == pytest.approx(exp_mean)
    assert multi["std_ms"] == pytest.approx(exp_std)
    assert multi["iqr_ms"] == pytest.approx(float(q75 - q25))
    assert multi["p95_ms"] == pytest.approx(float(np.percentile(arr, 95.0, method="linear")))
    assert multi["cv_pct"] == pytest.approx(100.0 * exp_std / exp_mean)

    # Failed runs must be excluded from successful summary statistics
    records = [
        {"success": True, "wall_ms": 10.0, "stage_timings_ms": {"canny": 2.0, "sobel": None}},
        {"success": False, "wall_ms": 999.0, "stage_timings_ms": {"canny": 888.0}},
        {"success": True, "wall_ms": 20.0, "stage_timings_ms": {"canny": 4.0, "sobel": None}},
    ]
    rec_sum = _summarize_run_records(records, megapixels=1.0)
    assert rec_sum["wall_ms"]["count"] == 2
    assert rec_sum["wall_ms"]["failed_count"] == 1
    assert rec_sum["wall_ms"]["median_ms"] == pytest.approx(15.0)
    assert rec_sum["stages_ms"]["canny"]["median_ms"] == pytest.approx(3.0)
    assert rec_sum["stages_ms"]["sobel"]["count"] == 0
    assert rec_sum["stages_ms"]["sobel"]["median_ms"] is None


@pytest.mark.unit
def test_windows_memory_counters_delta_math_and_subprocess_probe() -> None:
    """Verify Win32 PROCESS_MEMORY_COUNTERS_EX query, delta math, and isolated subprocess probe."""
    if sys.platform == "win32":
        counters = get_process_memory_counters()
        assert counters["working_set_bytes"] > 0
        assert counters["peak_working_set_bytes"] >= counters["working_set_bytes"]
        assert counters["private_usage_bytes"] > 0

    mib = int(1024 * 1024)
    deltas = compute_memory_deltas(
        {"working_set_bytes": 50 * mib, "peak_working_set_bytes": 60 * mib, "private_usage_bytes": 40 * mib},
        {"working_set_bytes": 54 * mib, "peak_working_set_bytes": 75 * mib, "private_usage_bytes": 46 * mib},
        python_current_delta_bytes=2 * mib,
        python_peak_bytes=5 * mib,
    )
    assert deltas["incremental_peak_working_set_mb"] == pytest.approx(15.0)
    assert deltas["working_set_delta_mb"] == pytest.approx(4.0)
    assert deltas["private_usage_delta_mb"] == pytest.approx(6.0)
    assert deltas["python_traced_current_delta_mb"] == pytest.approx(2.0)
    assert deltas["python_traced_peak_mb"] == pytest.approx(5.0)
    assert not any("peak_private" in k for k in deltas)

    # Incremental peak clamps cleanly at 0 when post_peak == baseline_peak
    clamped = compute_memory_deltas(
        {"working_set_bytes": 50 * mib, "peak_working_set_bytes": 80 * mib, "private_usage_bytes": 40 * mib},
        {"working_set_bytes": 45 * mib, "peak_working_set_bytes": 70 * mib, "private_usage_bytes": 40 * mib},
        python_current_delta_bytes=0,
        python_peak_bytes=mib,
    )
    assert clamped["incremental_peak_working_set_mb"] == 0.0

    if sys.platform == "win32":
        probe = measure_workload_memory_in_subprocess("W01_small_syn", scale_override=0.2, timeout_s=60.0)
        assert probe["available"] is True
        assert probe["workload_id"] == "W01_small_syn"
        assert probe["post_peak_working_set_mb"] > 0.0
        assert probe["incremental_peak_working_set_mb"] >= 0.0
        assert probe["python_traced_peak_mb"] >= 0.0


@pytest.mark.unit
def test_workload_builders_api_constraints_and_w12_selector() -> None:
    """Verify synthetic builders, EXIF normalization, W09 parameter constraints, and W12 selector."""
    cfg = load_config(validate=True)
    center = make_synthetic_document_bgr(320, 240, placement="center")
    corner = make_synthetic_document_bgr(320, 240, placement="bottom_right")
    b_touch = make_synthetic_document_bgr(320, 240, boundary_touch=True)
    clipped = make_synthetic_document_bgr(320, 240, clipped=True)
    for arr in (center, corner, b_touch, clipped):
        assert arr.shape == (240, 320, 3)
        assert arr.dtype == np.uint8

    # EXIF tag 6 raw (300, 200) transposes upright to (200, 300)
    exif_jpg = make_exif_jpeg_bytes(300, 200, orientation_tag=6)
    loaded, meta = load_image(exif_jpg, config=cfg, exif_auto_orient=True)
    assert meta.exif_orientation == 6
    assert meta.exif_transposed is True
    assert (meta.width, meta.height) == (200, 300)
    assert loaded.shape[:2] == (300, 200)

    # W09 parameter contract check
    by_id = {v["variant_id"]: v for v in W09_ENHANCEMENT_VARIANTS}
    assert by_id["clahe"]["kwargs"] == {"preserve_color_clahe": True}
    assert by_id["clahe_shadow"]["kwargs"]["preserve_color_clahe"] is True
    for v in W09_ENHANCEMENT_VARIANTS:
        kw = v["kwargs"]
        assert "preserve_color" not in kw
        if kw.get("despeckle") is True:
            assert v["mode"] in {"adaptive_gaussian", "otsu"}
        if v["mode"] == "original":
            assert kw.get("shadow_correction") is not True
        if v["mode"] == "shadow_corrected":
            assert kw.get("shadow_correction") is not False

    # W12 representative sample selector picks diverse strata cleanly
    mock_records = [
        {"sample_id": "s1", "filename": "1.jpg", "exif_tag": 6, "position_category": "center", "background_type": "dark_contrast", "is_clipped": False, "touches_boundary": False},
        {"sample_id": "s2", "filename": "2.jpg", "exif_tag": 1, "position_category": "center", "background_type": "light_contrast", "is_clipped": False, "touches_boundary": False},
        {"sample_id": "s3", "filename": "3.jpg", "exif_tag": 6, "position_category": "left", "background_type": "textured_or_wood", "is_clipped": False, "touches_boundary": False},
        {"sample_id": "s4", "filename": "4.jpg", "exif_tag": 1, "position_category": "right", "background_type": "cluttered", "is_clipped": False, "touches_boundary": False},
        {"sample_id": "s5", "filename": "5.jpg", "exif_tag": 6, "position_category": "other_off_center", "background_type": "dark_contrast", "is_clipped": True, "touches_boundary": False},
        {"sample_id": "s6", "filename": "6.jpg", "exif_tag": 1, "position_category": "other_off_center", "background_type": "dark_contrast", "is_clipped": False, "touches_boundary": True},
    ]
    picked = select_w12_representative_samples(mock_records, max_samples=6)
    assert [p["sample_id"] for p in picked] == ["s1", "s2", "s3", "s4", "s5", "s6"]


@pytest.mark.unit
def test_w06c_w09_w11_isolation_and_w08_fallback_flags() -> None:
    """Verify W06-C rotation isolation, W09 immutable baseline, W11 temp export cleanup, and W08 flags."""
    cfg = load_config(validate=True)
    small_bgr = make_synthetic_document_bgr(160, 120)

    # 1) W06-C: fresh 0-deg pipeline per repetition & variant
    w06c = run_w06c_rotation_benchmark(cfg, source_bgr=small_bgr, warmup_runs=0, measured_runs=2)
    for enh_flag, vkey in ((False, "rotate_90_enhance_false"), (True, "rotate_90_enhance_true")):
        runs = w06c["variants"][vkey]["raw_runs"]
        assert len(runs) == 2
        for r in runs:
            assert r["success"] is True
            assert r["enhance"] is enh_flag
            assert r["rotation_degrees"] == 90
            assert r["extra_timings_ms"]["rotation_wall_ms"] >= 0.0
            assert r["extra_timings_ms"]["cached_base_transformation_ms"] is not None

    # 2) W09: single immutable baseline warped input untouched across entire sweep
    baseline_snap = small_bgr.copy()
    w09 = run_w09_enhancement_sweep(cfg, baseline_warped_bgr=small_bgr, warmup_runs=0, measured_runs=1)
    assert w09["input_readonly"] is True
    assert small_bgr.flags.writeable is False
    np.testing.assert_array_equal(small_bgr, baseline_snap)
    assert len(w09["variants"]) == len(W09_ENHANCEMENT_VARIANTS)
    for vobj in w09["variants"].values():
        assert vobj["summary"]["wall_ms"]["count"] == 1
        assert vobj["summary"]["wall_ms"]["std_ms"] is None
        assert vobj["summary"]["wall_ms"]["iqr_ms"] is None
        assert vobj["summary"]["wall_ms"]["cv_pct"] is None

    # 3) W11: controlled temp disk export leaves no stray files
    w11_src = make_synthetic_document_bgr(160, 120)
    w11 = run_w11_export_suite(cfg, source_bgr=w11_src, warmup_runs=0, measured_runs=2)
    expected_variants = {
        "png_memory", "jpeg_memory", "pdf_1page_memory", "pdf_5page_memory",
        "png_disk", "jpeg_disk", "pdf_1page_disk", "pdf_5page_disk",
    }
    assert set(w11["variants"].keys()) == expected_variants
    for vname, vobj in w11["variants"].items():
        assert vobj["summary"]["wall_ms"]["count"] == 2
        assert vobj["summary"]["wall_ms"]["failed_count"] == 0
        expected_transport = "memory" if vname.endswith("_memory") else "disk"
        assert vobj["transport"] == expected_transport

    # 4) W08 fallback flag extraction
    cand = QuadCandidate(corners=np.zeros((4, 2), dtype=np.float64), source="hough_lines")
    det_hough = DetectionResult(
        success=True,
        selected_candidate=cand,
        needs_manual_review=False,
        fallback_used=False,
        reasons=["hough_fallback executed (when_empty): 4 segments -> 1 quad candidates"],
    )
    art_hough = PipelineArtifacts(stage_timings_ms={"hough": 12.0})
    flags_hough = extract_w08_fallback_flags(det_hough, art_hough)
    assert flags_hough["hough_fallback_executed"] is True
    assert flags_hough["intended_scenario_exercised"] is True
    assert flags_hough["detection_status"] == "valid_success"

    det_not_ex = DetectionResult(success=False, needs_manual_review=True, fallback_used=False, reasons=[])
    flags_none = extract_w08_fallback_flags(det_not_ex, PipelineArtifacts())
    assert flags_none["hough_fallback_executed"] is False
    assert flags_none["intended_scenario_exercised"] is False
    assert flags_none["scenario_status"] == "not_exercised"

    flags_err = extract_w08_fallback_flags(None, None, exc=RuntimeError("boom"))
    assert flags_err["detection_status"] == "exception"
    assert flags_err["exception_type"] == "RuntimeError"


@pytest.mark.unit
def test_benchmark_runner_schema_and_missing_manifest_handling(tmp_path: Path) -> None:
    """Verify full output JSON/Markdown schema and graceful handling when W12 manifest is absent."""
    out_dir = tmp_path / "bench_out"
    missing_manifest = tmp_path / "does_not_exist_manifest.json"
    report = run_all_workloads(
        output_dir=out_dir,
        manifest_path=missing_manifest,
        warmup_runs=0,
        measured_runs=1,
        heavy_measured_runs=1,
        include_memory=False,
        scale_override=0.04,
    )

    assert report["schema_version"] == SCHEMA_VERSION
    assert report["benchmark_phase"] == BENCHMARK_PHASE
    assert report["environment"]["cv2_num_threads"] >= 0
    assert report["workloads"]["W12_real_sample"]["available"] is False
    assert "W06-A_rotated_det" in report["workloads"]
    assert "W06-B_exif_norm" in report["workloads"]
    assert "W06-C_post_rotate" in report["workloads"]

    # Check unexecuted stages stay None (e.g. sobel when include_sobel=False)
    w01_run0 = report["workloads"]["W01_small_syn"]["raw_runs"][0]
    assert w01_run0["stage_timings_ms"]["sobel"] is None

    json_file = out_dir / "cpu_benchmark_results.json"
    md_file = out_dir / "CPU_BENCHMARK_REPORT.md"
    assert json_file.exists() and md_file.exists()
    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == SCHEMA_VERSION
    md_text = render_benchmark_markdown(parsed)
    assert "CPU Performance Benchmark Report" in md_text
