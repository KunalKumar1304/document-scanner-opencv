"""Unit tests for Phase 11 Exp1 Edge Detection configurations & adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from experiments.exp1_edge_detection.run_exp1 import (
    APPROVED_ARM_IDS,
    DEFAULT_EXP1_CONFIG_PATH,
    binarize_sobel_otsu,
    binarize_sobel_percentile,
    combine_canny_and_sobel_or,
    extract_exp1_edge_map,
    load_exp1_config,
    run_exp1_experiment,
    run_single_image_with_adapter,
)
from src.edge_detection.canny import detect_canny_edges
from src.preprocessing.transform import preprocess_frame
from src.scanner.pipeline import DocumentScannerPipeline
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError, ScannerError
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_synthetic_doc_bgr(width: int = 800, height: int = 600) -> tuple[np.ndarray, ImageMetadata]:
    rng = np.random.default_rng(seed=42)
    bgr = rng.integers(20, 60, size=(height, width, 3), dtype=np.uint8)
    quad = np.array([[140, 90], [650, 120], [610, 500], [110, 470]], dtype=np.int32)
    cv2.fillConvexPoly(bgr, quad, (240, 238, 230))
    cv2.putText(bgr, "EXP1 TEST", (240, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 3)
    meta = ImageMetadata(
        source_name="synth_exp1.png",
        raw_width=width,
        raw_height=height,
        width=width,
        height=height,
        channels=3,
        exif_orientation=1,
        color_mode="BGR",
    )
    return bgr, meta


def test_config_loads_all_eight_approved_arms() -> None:
    cfg = load_exp1_config(DEFAULT_EXP1_CONFIG_PATH)
    assert tuple(a.arm_id for a in cfg.arms) == APPROVED_ARM_IDS
    assert len(cfg.arms) == 8
    assert cfg.baseline_arm_id == "canny_multi_adaptive_median"


def test_sobel_otsu_and_percentile_binary_outputs() -> None:
    # Bimodal synthetic magnitude map: mostly zeros + non-zero distribution across [10..200]
    mag = np.zeros((64, 64), dtype=np.uint8)
    mag[10:20, 10:60] = 40
    mag[30:35, 10:60] = 200  # High peak > Otsu & > 90th percentile of non-zero pixels

    otsu_bin, otsu_meta = binarize_sobel_otsu(mag)
    assert otsu_bin.dtype == np.uint8
    assert otsu_bin.shape == mag.shape
    assert set(np.unique(otsu_bin).tolist()).issubset({0, 255})
    assert otsu_meta["constant_or_empty"] is False
    assert np.all(otsu_bin[30:35, 10:60] == 255)
    assert np.all(otsu_bin[10:20, 10:60] == 0)

    # Percentile must compute 90th percentile of NON-ZERO values (40 and 200; 250 high pixels vs 500 low -> >=200 only!)
    pct_bin, pct_meta = binarize_sobel_percentile(mag, percentile=90.0, nonzero_only=True)
    assert pct_bin.dtype == np.uint8
    assert pct_bin.shape == mag.shape
    assert set(np.unique(pct_bin).tolist()).issubset({0, 255})
    assert pct_meta["constant_or_empty"] is False
    assert pct_meta["threshold"] == pytest.approx(200.0)
    assert np.all(pct_bin[30:35, 10:60] == 255)
    assert np.all(pct_bin[10:20, 10:60] == 0)


def test_sobel_empty_and_constant_magnitude_maps() -> None:
    empty_mag = np.zeros((48, 64), dtype=np.uint8)
    const_mag = np.full((48, 64), 128, dtype=np.uint8)

    o_empty, o_empty_meta = binarize_sobel_otsu(empty_mag)
    assert np.count_nonzero(o_empty) == 0
    assert o_empty_meta["constant_or_empty"] is True

    o_const, o_const_meta = binarize_sobel_otsu(const_mag)
    assert np.count_nonzero(o_const) == 0
    assert o_const_meta["constant_or_empty"] is True

    p_empty, p_empty_meta = binarize_sobel_percentile(empty_mag, percentile=90.0)
    assert np.count_nonzero(p_empty) == 0
    assert p_empty_meta["constant_or_empty"] is True

    p_const, p_const_meta = binarize_sobel_percentile(const_mag, percentile=90.0)
    assert np.count_nonzero(p_const) == 0
    assert p_const_meta["constant_or_empty"] is True


def test_edge_map_shape_and_binary_validation() -> None:
    a = np.zeros((32, 32), dtype=np.uint8)
    b = np.zeros((32, 40), dtype=np.uint8)
    with pytest.raises(InvalidImageError, match="dimensions"):
        combine_canny_and_sobel_or(a, b)

    non_binary = np.full((32, 32), 127, dtype=np.uint8)
    with pytest.raises(InvalidImageError):
        combine_canny_and_sobel_or(a, non_binary)


def test_canny_single_channel_isolation_and_multichannel_fusion() -> None:
    exp_cfg = load_exp1_config(DEFAULT_EXP1_CONFIG_PATH)
    arm_map = {a.arm_id: a for a in exp_cfg.arms}
    base_cfg = load_config(validate=True)
    bgr, meta = _make_synthetic_doc_bgr(640, 480)
    frame = preprocess_frame(bgr, meta, config=base_cfg)

    for single_id, expected_mode in (
        ("canny_fixed_single", "fixed"),
        ("canny_adaptive_median_single", "adaptive_median"),
        ("canny_adaptive_otsu_single", "adaptive_otsu"),
    ):
        arm = arm_map[single_id]
        cfg = load_config(validate=True)
        cfg["edge_detection"]["canny"].update(arm.canny)
        art = PipelineArtifacts()
        edge_map, diag = extract_exp1_edge_map(frame, arm=arm, arm_pipeline_cfg=cfg, artifacts=art)
        assert edge_map.shape == frame.padded_shape
        assert diag["canny"]["fusion_enabled"] is False
        assert diag["canny"]["channels_used"] == ["gray"]
        assert diag["canny"]["base_mode"] == expected_mode

    for multi_id, expected_mode in (
        ("canny_multi_adaptive_median", "adaptive_median"),
        ("canny_multi_adaptive_otsu", "adaptive_otsu"),
    ):
        arm = arm_map[multi_id]
        cfg = load_config(validate=True)
        cfg["edge_detection"]["canny"].update(arm.canny)
        art = PipelineArtifacts()
        edge_map, diag = extract_exp1_edge_map(frame, arm=arm, arm_pipeline_cfg=cfg, artifacts=art)
        assert edge_map.shape == frame.padded_shape
        assert diag["canny"]["fusion_enabled"] is True
        assert len(diag["canny"]["channels_used"]) == 5
        assert diag["canny"]["base_mode"] == expected_mode


def test_canny_plus_sobel_or_correctness() -> None:
    exp_cfg = load_exp1_config(DEFAULT_EXP1_CONFIG_PATH)
    arm_map = {a.arm_id: a for a in exp_cfg.arms}
    bgr, meta = _make_synthetic_doc_bgr(640, 480)
    base_cfg = load_config(validate=True)
    frame = preprocess_frame(bgr, meta, config=base_cfg)

    art_c = PipelineArtifacts()
    edge_c, _ = extract_exp1_edge_map(frame, arm=arm_map["canny_multi_adaptive_median"], arm_pipeline_cfg=base_cfg, artifacts=art_c)
    art_s = PipelineArtifacts()
    edge_s, _ = extract_exp1_edge_map(frame, arm=arm_map["sobel_binary_otsu"], arm_pipeline_cfg=base_cfg, artifacts=art_s)
    art_or = PipelineArtifacts()
    edge_or, _ = extract_exp1_edge_map(frame, arm=arm_map["canny_or_sobel"], arm_pipeline_cfg=base_cfg, artifacts=art_or)

    expected = combine_canny_and_sobel_or(edge_c, edge_s)
    assert np.array_equal(edge_or, expected)
    assert set(np.unique(edge_or).tolist()).issubset({0, 255})


def test_invalid_configurations_and_manifest_failure_abort(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_exp1_config(tmp_path / "does_not_exist.yaml")

    bad_type = tmp_path / "bad_type.yaml"
    bad_type.write_text(
        """
arms:
  - arm_id: "bad"
    extractor_type: "deep_net"
baseline_arm_id: "bad"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="extractor_type"):
        load_exp1_config(bad_type)

    bad_pct = tmp_path / "bad_pct.yaml"
    bad_pct.write_text(
        """
arms:
  - arm_id: "sobel_p"
    extractor_type: "sobel_percentile"
    binarization:
      percentile: 120.0
baseline_arm_id: "sobel_p"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="percentile"):
        load_exp1_config(bad_pct)

    missing_fusion = tmp_path / "no_fusion.yaml"
    missing_fusion.write_text(
        """
arms:
  - arm_id: "canny_nofusion"
    extractor_type: "canny"
    canny:
      mode: "fixed"
baseline_arm_id: "canny_nofusion"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="multi_channel_fusion"):
        load_exp1_config(missing_fusion)

    # Manifest verification failure must abort BEFORE loading any image
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "dataset_version": "1.0.0",
                "integrity_verification_status": "corrupted",
                "manifest_content_sha256": "0" * 64,
                "images": [{"sample_id": "s1", "filename": "missing.jpg", "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}],
            }
        ),
        encoding="utf-8",
    )
    exp_yaml = tmp_path / "exp1_fail.yaml"
    exp_yaml.write_text(
        f"""
dataset:
  manifest_path: "{bad_manifest.as_posix()}"
  verify_manifest: true
baseline_arm_id: "canny_multi_adaptive_median"
arms:
  - arm_id: "canny_multi_adaptive_median"
    extractor_type: "canny"
    is_baseline: true
    canny:
      mode: "adaptive_median"
      multi_channel_fusion: true
""",
        encoding="utf-8",
    )
    with pytest.raises(ScannerError, match="verification failed"):
        run_exp1_experiment(
            config_path=exp_yaml,
            photos_dir=tmp_path / "photos",
            annotations_dir=tmp_path / "ann",
            save_outputs=False,
        )


def test_mandatory_baseline_adapter_equivalence_with_pipeline() -> None:
    """Mandatory: verify baseline adapter yields identical detections to DocumentScannerPipeline."""
    exp_cfg = load_exp1_config(DEFAULT_EXP1_CONFIG_PATH)
    baseline_arm = next(a for a in exp_cfg.arms if a.arm_id == exp_cfg.baseline_arm_id)
    base_cfg = load_config(validate=True)

    bgr, meta = _make_synthetic_doc_bgr(960, 720)

    # 1. Authoritative DocumentScannerPipeline execution
    pipeline = DocumentScannerPipeline(config=base_cfg)
    art_pipe = PipelineArtifacts()
    pipeline.prepare(bgr, metadata=meta, artifacts=art_pipe)
    det_pipe = pipeline.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_pipe)

    # 2. Experiment-local adapter execution
    det_adapter, art_adapter, edge_adapter, _, _ = run_single_image_with_adapter(
        bgr,
        meta,
        arm=baseline_arm,
        arm_pipeline_cfg=base_cfg,
        coordinate_mode="origin",
    )

    assert det_adapter.success == det_pipe.success
    assert det_adapter.fallback_used == det_pipe.fallback_used
    assert det_adapter.is_confident == det_pipe.is_confident
    assert det_adapter.needs_manual_review == det_pipe.needs_manual_review
    assert det_adapter.touches_boundary == det_pipe.touches_boundary
    assert det_adapter.is_clipped == det_pipe.is_clipped
    assert det_adapter.confidence == pytest.approx(det_pipe.confidence, abs=1e-12)
    assert len(det_adapter.candidates) == len(det_pipe.candidates)
    if det_pipe.selected_candidate is not None and det_adapter.selected_candidate is not None:
        assert det_adapter.selected_candidate.source == det_pipe.selected_candidate.source
        assert det_adapter.selected_candidate.total_score == pytest.approx(
            det_pipe.selected_candidate.total_score, abs=1e-12
        )
    assert det_pipe.corners_working is not None and det_adapter.corners_working is not None
    assert det_pipe.corners_full_res is not None and det_adapter.corners_full_res is not None
    assert np.allclose(det_adapter.corners_working, det_pipe.corners_working, atol=1e-12)
    assert np.allclose(det_adapter.corners_full_res, det_pipe.corners_full_res, atol=1e-12)
    assert np.array_equal(edge_adapter, art_pipe.canny_edges)
    assert np.array_equal(art_adapter.morphology_edges, art_pipe.morphology_edges)
