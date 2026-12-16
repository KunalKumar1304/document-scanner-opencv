"""Unit tests for Phase 11 Exp2 Canny Parameter Sensitivity configuration & safeguards."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.exp1_edge_detection.run_exp1 import (
    DEFAULT_EXP1_CONFIG_PATH,
    load_exp1_config,
    run_single_image_with_adapter,
)
from experiments.exp2_canny_parameters.run_exp2 import (
    APPROVED_EXP2_ARM_IDS,
    DEFAULT_EXP2_CONFIG_PATH,
    load_exp2_config,
    run_exp2_experiment,
)
from src.edge_detection.canny import detect_canny_edges
from src.preprocessing.transform import preprocess_frame
from src.scanner.pipeline import DocumentScannerPipeline
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, ScannerError
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_synthetic_doc_bgr(width: int = 800, height: int = 600) -> tuple[np.ndarray, ImageMetadata]:
    rng = np.random.default_rng(seed=77)
    bgr = rng.integers(20, 65, size=(height, width, 3), dtype=np.uint8)
    quad = np.array([[130, 85], [660, 115], [620, 505], [105, 475]], dtype=np.int32)
    cv2.fillConvexPoly(bgr, quad, (240, 238, 232))
    cv2.putText(bgr, "EXP2 TEST", (230, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (25, 25, 25), 3)
    meta = ImageMetadata(
        source_name="synth_exp2.png",
        raw_width=width,
        raw_height=height,
        width=width,
        height=height,
        channels=3,
        exif_orientation=1,
        color_mode="BGR",
    )
    return bgr, meta


def test_exp2_config_validates_all_19_unique_arms_and_references() -> None:
    cfg = load_exp2_config(DEFAULT_EXP2_CONFIG_PATH)
    assert tuple(a.arm_id for a in cfg.arms) == APPROVED_EXP2_ARM_IDS
    assert len(cfg.arms) == 19
    assert cfg.baseline_arm_id == "canny_median_multi_s033"
    assert cfg.exp1_reference_arm_id == "canny_otsu_multi_ap3_l1"

    base_cfg = load_config(validate=True)
    sigs = [a.effective_signature(base_cfg) for a in cfg.arms]
    assert len(set(sigs)) == 19

    # Group counts: 3 fixed + 10 sigma x fusion + 6 aperture x L2
    assert sum(1 for a in cfg.arms if a.group == "A_fixed_thresholds") == 3
    assert sum(1 for a in cfg.arms if a.group == "B_sigma_x_fusion") == 10
    assert sum(1 for a in cfg.arms if a.group == "C_aperture_x_l2") == 6


def test_exp2_validation_rejects_invalid_and_duplicate_configs(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_exp2_config(tmp_path / "missing.yaml")

    cases = [
        (
            "bad_thresholds.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A"
    canny: {mode: "fixed", multi_channel_fusion: false, low_threshold: 150, high_threshold: 50, aperture_size: 3, l2_gradient: false}
""",
        ),
        (
            "bad_sigma.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "B"
    canny: {mode: "adaptive_median", multi_channel_fusion: true, sigma: 1.2, aperture_size: 3, l2_gradient: false}
""",
        ),
        (
            "bad_aperture.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "C"
    canny: {mode: "adaptive_otsu", multi_channel_fusion: true, aperture_size: 9, l2_gradient: false}
""",
        ),
        (
            "bad_l2.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "C"
    canny: {mode: "adaptive_otsu", multi_channel_fusion: true, aperture_size: 3, l2_gradient: "yes"}
""",
        ),
        (
            "missing_fusion.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "C"
    canny: {mode: "adaptive_otsu", aperture_size: 3, l2_gradient: false}
""",
        ),
        (
            "forbidden_blur_override.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "B"
    gaussian_blur: {sigma_x: 2.0}
    canny: {mode: "adaptive_median", multi_channel_fusion: true, sigma: 0.33, aperture_size: 3, l2_gradient: false}
""",
        ),
        (
            "duplicate_effective.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a2"
arms:
  - arm_id: "a1"
    group: "C"
    canny: {mode: "adaptive_otsu", multi_channel_fusion: true, aperture_size: 3, l2_gradient: false}
  - arm_id: "a2"
    group: "C"
    canny: {mode: "adaptive_otsu", multi_channel_fusion: true, aperture_size: 3, l2_gradient: false}
""",
        ),
    ]
    for fname, body in cases:
        p = tmp_path / fname
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ConfigurationError):
            load_exp2_config(p)


def test_baseline_parity_with_default_config_and_pipeline() -> None:
    """Safeguard 4.B: canny_median_multi_s033 matches config.yaml & DocumentScannerPipeline."""
    exp2_cfg = load_exp2_config(DEFAULT_EXP2_CONFIG_PATH)
    base_arm = next(a for a in exp2_cfg.arms if a.arm_id == exp2_cfg.baseline_arm_id)
    default_cfg = load_config(validate=True)

    merged_cfg = copy.deepcopy(default_cfg)
    merged_cfg["edge_detection"]["canny"].update(base_arm.canny)
    assert merged_cfg == default_cfg

    bgr, meta = _make_synthetic_doc_bgr(900, 680)
    p1 = DocumentScannerPipeline(config=default_cfg)
    a1 = PipelineArtifacts()
    p1.prepare(bgr, metadata=meta, artifacts=a1)
    d1 = p1.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=a1)

    p2 = DocumentScannerPipeline(config=merged_cfg)
    a2 = PipelineArtifacts()
    p2.prepare(bgr, metadata=meta, artifacts=a2)
    d2 = p2.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=a2)

    assert d1.success == d2.success
    assert d1.confidence == pytest.approx(d2.confidence, abs=1e-12)
    assert d1.corners_full_res is not None and d2.corners_full_res is not None
    assert np.allclose(d1.corners_full_res, d2.corners_full_res, atol=1e-12)
    assert np.array_equal(a1.canny_edges, a2.canny_edges)


def test_exp1_winner_native_pipeline_equivalence() -> None:
    """Safeguard 4.A: verify native DocumentScannerPipeline matches Exp1 winner adapter."""
    exp1_cfg = load_exp1_config(DEFAULT_EXP1_CONFIG_PATH)
    exp2_cfg = load_exp2_config(DEFAULT_EXP2_CONFIG_PATH)
    exp1_arm = next(a for a in exp1_cfg.arms if a.arm_id == "canny_multi_adaptive_otsu")
    exp2_arm = next(a for a in exp2_cfg.arms if a.arm_id == exp2_cfg.exp1_reference_arm_id)

    base_cfg = load_config(validate=True)
    cfg_exp1 = copy.deepcopy(base_cfg)
    cfg_exp1["edge_detection"]["canny"].update(exp1_arm.canny)

    cfg_exp2 = copy.deepcopy(base_cfg)
    cfg_exp2["edge_detection"]["canny"].update(exp2_arm.canny)
    assert cfg_exp1 == cfg_exp2

    bgr, meta = _make_synthetic_doc_bgr(900, 680)
    det_adapter, art_adapter, edge_adapter, _, _ = run_single_image_with_adapter(
        bgr, meta, arm=exp1_arm, arm_pipeline_cfg=cfg_exp1, coordinate_mode="origin"
    )

    pipe = DocumentScannerPipeline(config=cfg_exp2)
    art_native = PipelineArtifacts()
    pipe.prepare(bgr, metadata=meta, artifacts=art_native)
    det_native = pipe.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_native)

    assert det_native.success == det_adapter.success
    assert det_native.fallback_used == det_adapter.fallback_used
    assert det_native.confidence == pytest.approx(det_adapter.confidence, abs=1e-12)
    assert np.array_equal(art_native.canny_edges, edge_adapter)
    assert np.array_equal(art_native.morphology_edges, art_adapter.morphology_edges)
    assert det_native.corners_full_res is not None and det_adapter.corners_full_res is not None
    assert np.allclose(det_native.corners_full_res, det_adapter.corners_full_res, atol=1e-12)


def test_group_b_and_c_canny_channel_and_gradient_dispatch() -> None:
    exp2_cfg = load_exp2_config(DEFAULT_EXP2_CONFIG_PATH)
    arm_map = {a.arm_id: a for a in exp2_cfg.arms}
    base_cfg = load_config(validate=True)
    bgr, meta = _make_synthetic_doc_bgr(640, 480)
    frame = preprocess_frame(bgr, meta, config=base_cfg)

    single_cfg = copy.deepcopy(base_cfg)
    single_cfg["edge_detection"]["canny"].update(arm_map["canny_median_single_s025"].canny)
    c_single = detect_canny_edges(frame, config=single_cfg)
    assert c_single.fusion_enabled is False
    assert c_single.channels_used == ("gray",)

    multi_cfg = copy.deepcopy(base_cfg)
    multi_cfg["edge_detection"]["canny"].update(arm_map["canny_median_multi_s025"].canny)
    c_multi = detect_canny_edges(frame, config=multi_cfg)
    assert c_multi.fusion_enabled is True
    assert len(c_multi.channels_used) == 5

    ap7_cfg = copy.deepcopy(base_cfg)
    ap7_cfg["edge_detection"]["canny"].update(arm_map["canny_otsu_multi_ap7_l2"].canny)
    c_ap7 = detect_canny_edges(frame, config=ap7_cfg)
    assert c_ap7.base_mode == "adaptive_otsu"
    assert c_ap7.fusion_enabled is True
    assert c_ap7.edges.shape == frame.padded_shape


def test_exp2_manifest_verification_failure_aborts(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "dataset_version": "1.0.0",
                "integrity_verification_status": "corrupted",
                "manifest_content_sha256": "0" * 64,
                "images": [{"sample_id": "s1", "filename": "x.jpg", "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}],
            }
        ),
        encoding="utf-8",
    )
    yaml_text = DEFAULT_EXP2_CONFIG_PATH.read_text(encoding="utf-8").replace(
        'manifest_path: "results/metrics/personal_dataset_manifest.json"',
        f'manifest_path: "{bad_manifest.as_posix()}"',
    )
    p = tmp_path / "exp2_bad.yaml"
    p.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ScannerError, match="verification failed"):
        run_exp2_experiment(
            config_path=p,
            arm_ids=["canny_median_multi_s033"],
            photos_dir=tmp_path / "photos",
            annotations_dir=tmp_path / "ann",
            save_outputs=False,
        )
