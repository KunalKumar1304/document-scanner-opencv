"""Unit tests for Phase 11 Exp5 Enhancement & Thresholding Sensitivity."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.exp3_blur_parameters.run_exp3 import DEFAULT_EXP3_CONFIG_PATH, load_exp3_config
from experiments.exp5_thresholding.run_exp5 import (
    APPROVED_TRACK_A_ARM_IDS,
    APPROVED_TRACK_B_ARM_IDS,
    DEFAULT_EXP5_CONFIG_PATH,
    apply_track_a_arm,
    compute_reference_document_bg_mask,
    compute_track_a_sample_metrics,
    iter_smartdoc_qa_samples,
    load_exp5_config,
    prepare_track_a_reference_cache,
    preprocess_frame_with_conditioning,
    run_exp5_experiment,
    run_shadow_correction_guarded,
    run_single_track_b_image,
    stream_smartdoc_qa_sample,
)
from src.preprocessing.transform import preprocess_frame
from src.scanner.pipeline import DocumentScannerPipeline
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, ScannerError
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_synthetic_doc_bgr(width: int = 1280, height: int = 960) -> tuple[np.ndarray, ImageMetadata]:
    rng = np.random.default_rng(seed=105)
    bgr = rng.integers(20, 65, size=(height, width, 3), dtype=np.uint8)
    quad = np.array([[210, 140], [1060, 180], [990, 810], [170, 760]], dtype=np.int32)
    cv2.fillConvexPoly(bgr, quad, (240, 238, 232))
    cv2.putText(bgr, "EXP5 TEST", (360, 480), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (25, 25, 25), 4)
    meta = ImageMetadata(
        source_name="synth_exp5.png",
        raw_width=width,
        raw_height=height,
        width=width,
        height=height,
        channels=3,
        exif_orientation=1,
        color_mode="BGR",
    )
    return bgr, meta


def test_exp5_config_validates_all_28_unique_arms_and_references() -> None:
    cfg = load_exp5_config(DEFAULT_EXP5_CONFIG_PATH)
    assert tuple(a.arm_id for a in cfg.track_a_arms) == APPROVED_TRACK_A_ARM_IDS
    assert tuple(b.arm_id for b in cfg.track_b_arms) == APPROVED_TRACK_B_ARM_IDS
    assert len(cfg.track_a_arms) == 22
    assert len(cfg.track_b_arms) == 6
    assert cfg.defer_external_x3 is True
    assert cfg.smartdoc_qa_sample_count == 60

    sigs_a = [a.effective_signature() for a in cfg.track_a_arms]
    assert len(set(sigs_a)) == 22
    base_cfg = load_config(validate=True)
    sigs_b = [b.effective_signature(base_cfg) for b in cfg.track_b_arms]
    assert len(set(sigs_b)) == 6

    assert sum(1 for a in cfg.track_a_arms if a.group == "A1_controls") == 2
    assert sum(1 for a in cfg.track_a_arms if a.group == "A2_clahe") == 4
    assert sum(1 for a in cfg.track_a_arms if a.group == "A3_adaptive_gaussian") == 5
    assert sum(1 for a in cfg.track_a_arms if a.group == "A4_otsu") == 3
    assert sum(1 for a in cfg.track_a_arms if a.group == "A5_shadow_correction") == 3
    assert sum(1 for a in cfg.track_a_arms if a.group == "A6_combined") == 5
    assert "exp3_blur_otsu_k3_auto" in cfg.historical_references
    assert "exp4_morph_otsu_k3_close_rect_5_i2" in cfg.historical_references


def test_exp5_validation_rejects_excluded_invalid_and_duplicate_configs(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_exp5_config(tmp_path / "missing.yaml")

    minimal_b = """
track_b_baseline_id: "b0"
track_b_exp3_reference_id: "b0"
track_b_arms:
  - arm_id: "b0"
    group: "B"
    conditioning: {type: "none"}
"""
    minimal_a = """
track_a_continuous_baseline_id: "a0"
track_a_binary_baseline_id: "a1"
track_a_arms:
  - arm_id: "a0"
    group: "A"
    mode: "original"
    is_binary: false
    steps: [{op: "original"}]
  - arm_id: "a1"
    group: "A"
    mode: "otsu"
    is_binary: true
    steps: [{op: "otsu", thresh_type: "THRESH_BINARY"}]
"""

    bad_cases = [
        (
            "excluded_brightness_contrast.yaml",
            minimal_b
            + """
track_a_continuous_baseline_id: "a0"
track_a_binary_baseline_id: "a0"
track_a_arms:
  - arm_id: "a0"
    group: "A"
    mode: "brightness_contrast"
    is_binary: false
    steps: [{op: "brightness_contrast"}]
""",
        ),
        (
            "inverted_binary_polarity.yaml",
            minimal_b
            + """
track_a_continuous_baseline_id: "a0"
track_a_binary_baseline_id: "a0"
track_a_arms:
  - arm_id: "a0"
    group: "A"
    mode: "otsu"
    is_binary: true
    steps: [{op: "otsu", thresh_type: "THRESH_BINARY_INV"}]
""",
        ),
        (
            "bad_median_ksize.yaml",
            minimal_b
            + """
track_a_continuous_baseline_id: "a0"
track_a_binary_baseline_id: "a0"
track_a_arms:
  - arm_id: "a0"
    group: "A"
    mode: "shadow_corrected"
    is_binary: false
    steps: [{op: "shadow_correction", dilation_kernel_size: 7, median_blur_ksize: 1}]
""",
        ),
        (
            "even_block_size.yaml",
            minimal_b
            + """
track_a_continuous_baseline_id: "a0"
track_a_binary_baseline_id: "a0"
track_a_arms:
  - arm_id: "a0"
    group: "A"
    mode: "adaptive_gaussian"
    is_binary: true
    steps: [{op: "adaptive_gaussian", block_size_mode: "fixed", block_size: 16, c_constant: 10.0, adaptive_method: "ADAPTIVE_THRESH_GAUSSIAN_C", threshold_type: "THRESH_BINARY"}]
""",
        ),
        (
            "track_b_binary_cond.yaml",
            minimal_a
            + """
track_b_baseline_id: "b0"
track_b_exp3_reference_id: "b0"
track_b_arms:
  - arm_id: "b0"
    group: "B"
    conditioning: {type: "otsu"}
""",
        ),
        (
            "track_b_canny_sigma.yaml",
            minimal_a
            + """
track_b_baseline_id: "b0"
track_b_exp3_reference_id: "b0"
track_b_arms:
  - arm_id: "b0"
    group: "B"
    conditioning: {type: "none"}
    canny: {mode: "adaptive_otsu", sigma: 0.4}
""",
        ),
    ]
    for fn, content in bad_cases:
        p = tmp_path / fn
        p.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigurationError):
            load_exp5_config(p)


def test_exp5_shadow_correction_small_image_and_non_clamping() -> None:
    def _synth(h: int, w: int) -> np.ndarray:
        rng = np.random.default_rng(seed=h * 100 + w)
        return rng.integers(30, 230, size=(h, w, 3), dtype=np.uint8)

    cases = [
        (16, 16, 7, 21, "skipped_unsupported_kernel_for_image_dims", None, None),
        (24, 24, 7, 21, "executed", 7, 21),
        (30, 30, 15, 31, "skipped_unsupported_kernel_for_image_dims", None, None),
        (30, 30, 7, 21, "executed", 7, 21),
        (32, 32, 15, 31, "executed", 15, 31),
        (2, 2, 7, 21, "skipped_unsupported_kernel_for_image_dims", None, None),
    ]
    for h, w, req_d, req_m, exp_status, exp_eff_d, exp_eff_m in cases:
        res, diag = run_shadow_correction_guarded(
            _synth(h, w), dilation_kernel_size=req_d, median_blur_ksize=req_m
        )
        assert diag["status"] == exp_status
        assert diag["requested_dilation_kernel_size"] == req_d
        assert diag["requested_median_blur_ksize"] == req_m
        assert diag["effective_dilation_kernel_size"] == exp_eff_d
        assert diag["effective_median_blur_ksize"] == exp_eff_m
        assert diag["image_shape"] == [h, w]
        if exp_status == "executed":
            assert res is not None and res.image.shape == (h, w, 3) and res.image.dtype == np.uint8
        else:
            assert res is None

    # Combined arm (shadow_adap) on 16x16 must also cleanly skip without clamping
    exp5_cfg = load_exp5_config(DEFAULT_EXP5_CONFIG_PATH)
    shadow_adap = next(a for a in exp5_cfg.track_a_arms if a.arm_id == "enh_shadow_adap")
    out_small, _, exec_diag = apply_track_a_arm(
        _synth(16, 16), arm=shadow_adap, pipeline_config=load_config(validate=True)
    )
    assert out_small is None
    assert exec_diag["status"] == "skipped_unsupported_kernel_for_image_dims"
    assert len(exec_diag["steps"]) == 1


def test_exp5_reference_bg_mask_reuse_precedence_and_uniformity_separation() -> None:
    # 1. Flat source precedence
    flat = np.full((64, 64, 3), 140, dtype=np.uint8)
    m_flat, d_flat, _ = compute_reference_document_bg_mask(flat)
    assert m_flat is None and d_flat == "ref_bg_mask_flat_source"
    m_flat_metrics = compute_track_a_sample_metrics(
        orig_image=flat,
        enh_image=flat,
        is_binary=False,
        ref_doc_bg_mask=m_flat,
        ref_bg_mask_diag=d_flat,
        uniformity_mode="gt_document_ref_mask",
    )
    assert m_flat_metrics["doc_region_background_uniformity_cv"] is None
    assert m_flat_metrics["uniformity_diagnostic"] == "ref_bg_mask_flat_source"
    assert m_flat_metrics["gradient_corr_vs_original"] is None
    assert m_flat_metrics["gradient_diagnostic"] == "degenerate_constant_gradient"
    json.dumps(m_flat_metrics, allow_nan=False)

    # 2. Too small mask (< 16 bg pixels -> precedence ref_bg_mask_too_small)
    tiny_fg = np.full((64, 64, 3), 10, dtype=np.uint8)
    tiny_fg[0:2, 0:4, :] = 240  # 8 bright pixels < 16
    m_small, d_small, _ = compute_reference_document_bg_mask(tiny_fg)
    assert m_small is None and d_small == "ref_bg_mask_too_small"

    # 3. Empty mask fallback & degenerate_dark_background precedence
    empty_mask = np.zeros((64, 64), dtype=bool)
    m_empty = compute_track_a_sample_metrics(
        orig_image=tiny_fg,
        enh_image=tiny_fg,
        is_binary=False,
        ref_doc_bg_mask=empty_mask,
        ref_bg_mask_diag=None,
        uniformity_mode="gt_document_ref_mask",
    )
    assert m_empty["uniformity_diagnostic"] == "ref_bg_mask_empty"
    assert m_empty["doc_region_background_uniformity_cv"] is None

    valid_src = np.full((64, 64, 3), 210, dtype=np.uint8)
    valid_src[10:25, 10:25, :] = 25
    ref_mask, ref_diag, _ = compute_reference_document_bg_mask(valid_src)
    assert ref_mask is not None and ref_diag is None
    all_black = np.zeros((64, 64, 3), dtype=np.uint8)
    m_dark = compute_track_a_sample_metrics(
        orig_image=valid_src,
        enh_image=all_black,
        is_binary=False,
        ref_doc_bg_mask=ref_mask,
        ref_bg_mask_diag=ref_diag,
        uniformity_mode="gt_document_ref_mask",
    )
    assert m_dark["uniformity_diagnostic"] == "degenerate_dark_background"
    assert m_dark["doc_region_background_uniformity_cv"] is None

    # 4. Separate SmartDoc proxy vs GT-document uniformity & binary degenerate checks
    sd_metrics = compute_track_a_sample_metrics(
        orig_image=valid_src,
        enh_image=valid_src,
        is_binary=False,
        ref_doc_bg_mask=None,
        ref_bg_mask_diag=None,
        uniformity_mode="smartdoc_q75_proxy",
    )
    assert "smartdoc_q75_uniformity_proxy_cv" in sd_metrics
    assert "doc_region_background_uniformity_cv" not in sd_metrics

    bin_blank = np.full((64, 64), 255, dtype=np.uint8)
    b_blank_m = compute_track_a_sample_metrics(
        orig_image=valid_src,
        enh_image=bin_blank,
        is_binary=True,
        ref_doc_bg_mask=None,
        ref_bg_mask_diag=None,
        uniformity_mode="gt_document_ref_mask",
    )
    assert b_blank_m["degenerate_blank"] is True and b_blank_m["speckle_component_count_lt4px"] == 0
    json.dumps(b_blank_m, allow_nan=False)


def test_exp5_track_b_unconditioned_adapter_and_historical_parity() -> None:
    base_cfg = load_config(validate=True)
    bgr, meta = _make_synthetic_doc_bgr()

    # Exact preprocessing adapter parity when unconditioned
    ref_frame = preprocess_frame(bgr, meta, config=base_cfg)
    adp_frame, cond_ms, cdiag = preprocess_frame_with_conditioning(
        bgr, meta, config=base_cfg, conditioning={"type": "none"}
    )
    assert cond_ms is None and cdiag["status"] == "none"
    assert np.array_equal(adp_frame.full_res_bgr, ref_frame.full_res_bgr)
    assert np.array_equal(adp_frame.working_bgr, ref_frame.working_bgr)
    assert np.array_equal(adp_frame.padded_bgr, ref_frame.padded_bgr)
    assert np.array_equal(adp_frame.gray, ref_frame.gray)
    assert np.array_equal(adp_frame.blurred, ref_frame.blurred)
    assert (adp_frame.scale_x, adp_frame.scale_y, adp_frame.padding_px) == (
        ref_frame.scale_x,
        ref_frame.scale_y,
        ref_frame.padding_px,
    )

    exp5_cfg = load_exp5_config(DEFAULT_EXP5_CONFIG_PATH)
    tb_map = {b.arm_id: b for b in exp5_cfg.track_b_arms}

    # Native baseline pipeline parity
    arm_base = tb_map["det_native_baseline"]
    pipe_base = DocumentScannerPipeline(config=base_cfg)
    art_nat = PipelineArtifacts()
    pipe_base.prepare(bgr, metadata=meta, artifacts=art_nat)
    det_nat = pipe_base.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_nat)

    det_b, art_b, _, b_cond_ms, _ = run_single_track_b_image(
        bgr, meta, arm=arm_base, arm_pipeline_cfg=arm_base.build_pipeline_config(base_cfg)
    )
    assert b_cond_ms is None
    assert np.array_equal(art_nat.canny_edges, art_b.canny_edges)
    assert np.array_equal(art_nat.morphology_edges, art_b.morphology_edges)
    assert det_nat.confidence == pytest.approx(det_b.confidence)
    assert np.array_equal(det_nat.corners_full_res, det_b.corners_full_res)

    # Exp3/Exp4 winner reference parity
    exp3_cfg = load_exp3_config(DEFAULT_EXP3_CONFIG_PATH)
    exp3_arm = next(a for a in exp3_cfg.arms if a.arm_id == "blur_otsu_k3_auto")
    cfg_exp3 = copy.deepcopy(base_cfg)
    cfg_exp3["preprocessing"]["gaussian_blur"].update(exp3_arm.gaussian_blur)
    cfg_exp3["edge_detection"]["canny"].update(exp3_arm.canny)
    art_e3 = PipelineArtifacts()
    pipe_e3 = DocumentScannerPipeline(config=cfg_exp3)
    pipe_e3.prepare(bgr, metadata=meta, artifacts=art_e3)
    det_e3 = pipe_e3.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_e3)

    arm_ref = tb_map["det_exp3_otsu_k3_ref"]
    det_r, art_r, _, r_cond_ms, _ = run_single_track_b_image(
        bgr, meta, arm=arm_ref, arm_pipeline_cfg=arm_ref.build_pipeline_config(base_cfg)
    )
    assert r_cond_ms is None
    assert np.array_equal(art_e3.canny_edges, art_r.canny_edges)
    assert np.array_equal(art_e3.morphology_edges, art_r.morphology_edges)
    assert det_e3.confidence == pytest.approx(det_r.confidence)
    assert np.array_equal(det_e3.corners_full_res, det_r.corners_full_res)

    # Conditioned Track B modifies working_bgr <= 1080px, keeps full_res_bgr intact
    clahe_arm = tb_map["det_pre_clahe_native"]
    cond_frame, clahe_ms, clahe_diag = preprocess_frame_with_conditioning(
        bgr, meta, config=base_cfg, conditioning=clahe_arm.conditioning
    )
    assert clahe_ms is not None and clahe_ms >= 0.0 and clahe_diag["status"] == "executed"
    assert max(cond_frame.working_bgr.shape[:2]) <= 1080
    assert np.array_equal(cond_frame.full_res_bgr, bgr)
    assert not np.array_equal(cond_frame.working_bgr, ref_frame.working_bgr)
    assert not np.array_equal(cond_frame.blurred, ref_frame.blurred)


def test_exp5_aborts_on_missing_or_corrupt_manifest(tmp_path: Path) -> None:
    missing_manifest = tmp_path / "missing_manifest.json"
    cfg_path = tmp_path / "exp5_missing.yaml"
    cfg_path.write_text(
        DEFAULT_EXP5_CONFIG_PATH.read_text(encoding="utf-8").replace(
            'manifest_path: "results/metrics/personal_dataset_manifest.json"',
            f'manifest_path: "{missing_manifest.as_posix()}"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ScannerError, match="not found"):
        run_exp5_experiment(
            config_path=cfg_path,
            track_a_arm_ids=["enh_original"],
            track_b_arm_ids=["det_native_baseline"],
            include_smartdoc=False,
            save_outputs=False,
        )


def _reference_float64_track_a_metrics(
    *,
    orig_image: np.ndarray,
    enh_image: np.ndarray,
    is_binary: bool,
    ref_doc_bg_mask: np.ndarray | None,
    ref_bg_mask_diag: str | None,
    uniformity_mode: str,
) -> dict[str, object]:
    """Reference float64 implementation matching original Rank 2/3 semantics."""
    orig_gray = cv2.cvtColor(orig_image, cv2.COLOR_BGR2GRAY) if orig_image.ndim == 3 else orig_image
    enh_gray = cv2.cvtColor(enh_image, cv2.COLOR_BGR2GRAY) if enh_image.ndim == 3 else enh_image

    gx0 = cv2.Sobel(orig_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy0 = cv2.Sobel(orig_gray, cv2.CV_64F, 0, 1, ksize=3)
    g0 = np.sqrt(gx0 * gx0 + gy0 * gy0).ravel()
    gx1 = cv2.Sobel(enh_gray, cv2.CV_64F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(enh_gray, cv2.CV_64F, 0, 1, ksize=3)
    g1 = np.sqrt(gx1 * gx1 + gy1 * gy1).ravel()
    d0 = g0 - float(np.mean(g0))
    d1 = g1 - float(np.mean(g1))
    norm0 = float(np.sum(d0 * d0))
    norm1 = float(np.sum(d1 * d1))
    grad_corr = None if (norm0 <= 1e-12 or norm1 <= 1e-12) else float(max(-1.0, min(1.0, np.sum(d0 * d1) / np.sqrt(norm0 * norm1))))

    if is_binary:
        ink_px = int(np.count_nonzero(enh_gray == 0))
        return {
            "foreground_ink_ratio": float(ink_px / float(enh_gray.size)),
            "binary_gradient_corr_vs_original": grad_corr,
        }

    enh_f = enh_gray.astype(np.float64)
    orig_f = orig_gray.astype(np.float64)
    p05 = float(np.percentile(enh_f, 5))
    p95 = float(np.percentile(enh_f, 95))
    dyn = p95 - p05
    mich = None if (p95 + p05) <= 1e-9 else float(dyn / (p95 + p05))
    if uniformity_mode == "gt_document_ref_mask":
        bg_vals = enh_f[ref_doc_bg_mask]
        mu_bg = float(np.mean(bg_vals))
        unif = float(np.std(bg_vals) / mu_bg) if mu_bg > 1e-9 else None
        ukey = "doc_region_background_uniformity_cv"
    else:
        q75 = float(np.percentile(enh_f, 75))
        bg_vals = enh_f[enh_f >= q75]
        mu_bg = float(np.mean(bg_vals))
        unif = float(np.std(bg_vals) / mu_bg) if mu_bg > 1e-9 else None
        ukey = "smartdoc_q75_uniformity_proxy_cv"
    lap_orig = float(np.var(cv2.Laplacian(orig_f, cv2.CV_64F)))
    lap_enh = float(np.var(cv2.Laplacian(enh_f, cv2.CV_64F)))
    return {
        "luminance_mean": float(np.mean(enh_f)),
        "luminance_std": float(np.std(enh_f)),
        "dynamic_range_p95_p05": dyn,
        "michelson_contrast": mich,
        ukey: unif,
        "gradient_corr_vs_original": grad_corr,
        "laplacian_variance_ratio": float(lap_enh / lap_orig) if lap_orig > 1e-9 else None,
    }


def test_exp5_rank2_cache_and_rank3_histogram_numerical_equivalence() -> None:
    rng = np.random.default_rng(seed=2026)
    for h, w in [(111, 97), (240, 320)]:
        orig_bgr = rng.integers(35, 245, size=(h, w, 3), dtype=np.uint8)
        orig_bgr[:30, :40, :] = 15
        enh_bgr = np.clip(orig_bgr.astype(np.int16) + rng.integers(-25, 26, size=orig_bgr.shape), 0, 255).astype(np.uint8)
        ref_mask, ref_diag, _ = compute_reference_document_bg_mask(orig_bgr)
        assert ref_mask is not None and ref_diag is None

        ref_cache = prepare_track_a_reference_cache(orig_bgr)
        for mode in ("gt_document_ref_mask", "smartdoc_q75_proxy"):
            uncached = compute_track_a_sample_metrics(
                orig_image=orig_bgr,
                enh_image=enh_bgr,
                is_binary=False,
                ref_doc_bg_mask=ref_mask,
                ref_bg_mask_diag=ref_diag,
                uniformity_mode=mode,
            )
            cached = compute_track_a_sample_metrics(
                orig_image=orig_bgr,
                enh_image=enh_bgr,
                is_binary=False,
                ref_doc_bg_mask=ref_mask,
                ref_bg_mask_diag=ref_diag,
                uniformity_mode=mode,
                ref_cache=ref_cache,
            )
            ref_f64 = _reference_float64_track_a_metrics(
                orig_image=orig_bgr,
                enh_image=enh_bgr,
                is_binary=False,
                ref_doc_bg_mask=ref_mask,
                ref_bg_mask_diag=ref_diag,
                uniformity_mode=mode,
            )
            assert uncached.keys() == cached.keys()
            for key, ref_val in ref_f64.items():
                assert cached[key] == pytest.approx(ref_val, abs=1e-12, rel=1e-12)
                assert uncached[key] == pytest.approx(ref_val, abs=1e-12, rel=1e-12)

        # Binary equivalence (uncached vs cached vs reference)
        bin_img = np.where(cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2GRAY) > 128, np.uint8(255), np.uint8(0))
        bin_uncached = compute_track_a_sample_metrics(
            orig_image=orig_bgr,
            enh_image=bin_img,
            is_binary=True,
            ref_doc_bg_mask=ref_mask,
            ref_bg_mask_diag=ref_diag,
            uniformity_mode="gt_document_ref_mask",
        )
        bin_cached = compute_track_a_sample_metrics(
            orig_image=orig_bgr,
            enh_image=bin_img,
            is_binary=True,
            ref_doc_bg_mask=ref_mask,
            ref_bg_mask_diag=ref_diag,
            uniformity_mode="gt_document_ref_mask",
            ref_cache=ref_cache,
        )
        bin_ref = _reference_float64_track_a_metrics(
            orig_image=orig_bgr,
            enh_image=bin_img,
            is_binary=True,
            ref_doc_bg_mask=ref_mask,
            ref_bg_mask_diag=ref_diag,
            uniformity_mode="gt_document_ref_mask",
        )
        assert bin_uncached["speckle_component_count_lt4px"] == bin_cached["speckle_component_count_lt4px"]
        assert bin_cached["foreground_ink_ratio"] == pytest.approx(bin_ref["foreground_ink_ratio"], abs=1e-12)
        assert bin_cached["binary_gradient_corr_vs_original"] == pytest.approx(
            bin_ref["binary_gradient_corr_vs_original"], abs=1e-12
        )


def test_exp5_smartdoc_streaming_generator_and_incremental_persistence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.integration.test_exp5_integration import (
        _create_synthetic_frozen_dataset,
        _create_synthetic_smartdoc_zip,
    )

    # 1. Verify lazy SmartDoc generator parity with list API
    sd_zip = _create_synthetic_smartdoc_zip(tmp_path / "Dataset SmartDoc-QA.zip")
    cfg = load_config(validate=True)
    listed = stream_smartdoc_qa_sample(
        sd_zip,
        sample_count=3,
        max_member_bytes=33_554_432,
        max_pixels=80_000_000,
        max_upload_size_mb=100.0,
        base_pipeline_cfg=cfg,
    )
    it = iter_smartdoc_qa_samples(
        sd_zip,
        sample_count=3,
        max_member_bytes=33_554_432,
        max_pixels=80_000_000,
        max_upload_size_mb=100.0,
        base_pipeline_cfg=cfg,
    )
    streamed = list(it)
    assert len(streamed) == len(listed) == 3
    for a, b in zip(listed, streamed):
        assert a["sample_id"] == b["sample_id"]
        assert a["member_name"] == b["member_name"]
        assert a["filename"] == b["filename"]
        assert np.array_equal(a["image"], b["image"])

    # 2. Verify incremental Stage 1 persistence without misleading final summary on Stage 2 failure
    photos_dir, ann_dir, manifest_path = _create_synthetic_frozen_dataset(tmp_path)
    out_metrics = tmp_path / "out_interrupted" / "metrics"
    out_plot = tmp_path / "out_interrupted" / "plot.png"
    out_cmp = tmp_path / "out_interrupted" / "cmp"
    missing_zip = tmp_path / "missing_smartdoc.zip"
    cfg_yaml = tmp_path / "exp5_interrupt.yaml"
    cfg_yaml.write_text(
        DEFAULT_EXP5_CONFIG_PATH.read_text(encoding="utf-8")
        .replace('manifest_path: "results/metrics/personal_dataset_manifest.json"', f'manifest_path: "{manifest_path.as_posix()}"')
        .replace('smartdoc_qa_zip: "archives/Dataset SmartDoc-QA.zip"', f'smartdoc_qa_zip: "{missing_zip.as_posix()}"')
        .replace('metrics_dir: "results/metrics/exp5"', f'metrics_dir: "{out_metrics.as_posix()}"')
        .replace('plot_path: "results/plots/exp5_enhancement_sensitivity.png"', f'plot_path: "{out_plot.as_posix()}"')
        .replace('comparisons_dir: "results/comparisons/exp5_enhancements"', f'comparisons_dir: "{out_cmp.as_posix()}"'),
        encoding="utf-8",
    )

    with pytest.raises(ScannerError, match="SmartDoc-QA archive not found"):
        run_exp5_experiment(
            config_path=cfg_yaml,
            track_a_arm_ids=["enh_original", "enh_adap_dyn_c10"],
            track_b_arm_ids=["det_native_baseline"],
            photos_dir=photos_dir,
            annotations_dir=ann_dir,
            smartdoc_zip_path=missing_zip,
            include_smartdoc=True,
            save_outputs=True,
            max_visual_samples=2,
        )

    captured = capsys.readouterr().out
    assert "[Exp5][Stage 1/3 Track A Personal]" in captured
    assert "Completed & saved" in captured

    # Stage 1 artifacts exist cleanly & atomically; final summary/plot and Stage 2/3 outputs do NOT
    assert (out_metrics / "exp5_track_a_continuous.csv").exists()
    assert (out_metrics / "exp5_track_a_binary.csv").exists()
    assert (out_metrics / "track_a" / "enh_original" / "arm_report.json").exists()
    assert (out_metrics / "track_a" / "enh_adap_dyn_c10" / "arm_report.json").exists()
    assert len(list(out_cmp.glob("*_enhancements.png"))) == 2
    assert not (out_metrics / "exp5_summary.json").exists()
    assert not out_plot.exists()
    assert not (out_metrics / "exp5_smartdoc_stress_continuous.csv").exists()
    assert not (out_metrics / "exp5_track_b_table.csv").exists()
