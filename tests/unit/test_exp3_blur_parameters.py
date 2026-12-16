"""Unit tests for Phase 11 Exp3 Gaussian Blur Parameter & Kernel Size Sensitivity."""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.exp1_edge_detection.run_exp1 import (
    DEFAULT_EXP1_CONFIG_PATH,
    load_exp1_config,
    run_single_image_with_adapter,
)
from experiments.exp3_blur_parameters.run_exp3 import (
    APPROVED_EXP3_ARM_IDS,
    DEFAULT_EXP3_CONFIG_PATH,
    load_exp3_config,
    run_exp3_experiment,
)
from src.edge_detection.canny import detect_canny_edges
from src.preprocessing.transform import preprocess_frame
from src.scanner.pipeline import DocumentScannerPipeline
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, ScannerError
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_synthetic_doc_bgr(width: int = 800, height: int = 600) -> tuple[np.ndarray, ImageMetadata]:
    rng = np.random.default_rng(seed=91)
    bgr = rng.integers(20, 65, size=(height, width, 3), dtype=np.uint8)
    quad = np.array([[130, 85], [660, 115], [620, 505], [105, 475]], dtype=np.int32)
    cv2.fillConvexPoly(bgr, quad, (240, 238, 232))
    cv2.putText(bgr, "EXP3 TEST", (230, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (25, 25, 25), 3)
    meta = ImageMetadata(
        source_name="synth_exp3.png",
        raw_width=width,
        raw_height=height,
        width=width,
        height=height,
        channels=3,
        exif_orientation=1,
        color_mode="BGR",
    )
    return bgr, meta


def test_exp3_config_validates_all_16_unique_arms_and_references() -> None:
    cfg = load_exp3_config(DEFAULT_EXP3_CONFIG_PATH)
    assert tuple(a.arm_id for a in cfg.arms) == APPROVED_EXP3_ARM_IDS
    assert len(cfg.arms) == 16
    assert cfg.baseline_arm_id == "blur_k5_auto"
    assert cfg.exp1_reference_arm_id == "blur_otsu_k5_auto"

    base_cfg = load_config(validate=True)
    sigs = [a.effective_signature(base_cfg) for a in cfg.arms]
    assert len(set(sigs)) == 16

    assert sum(1 for a in cfg.arms if a.group == "A_kernel_size_auto") == 6
    assert sum(1 for a in cfg.arms if a.group == "B_isotropic_sigma") == 5
    assert sum(1 for a in cfg.arms if a.group == "C_anisotropic") == 2
    assert sum(1 for a in cfg.arms if a.group == "D_otsu_kernel_check") == 3

    for arm in cfg.arms:
        if arm.group != "D_otsu_kernel_check":
            assert arm.canny == {}
        else:
            assert "sigma" not in arm.canny

    assert "exp1_canny_multi_adaptive_otsu" in cfg.historical_references
    assert "exp2_canny_fixed_sensitive" in cfg.historical_references
    assert "exp2_canny_median_multi_s055" in cfg.historical_references


def test_exp3_validation_rejects_invalid_and_duplicate_configs(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_exp3_config(tmp_path / "missing.yaml")

    cases = [
        (
            "even_ksize.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_kernel_size_auto"
    gaussian_blur: {ksize: [4, 4], sigma_x: 0.0, sigma_y: 0.0}
""",
        ),
        (
            "zero_ksize.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_kernel_size_auto"
    gaussian_blur: {ksize: [0, 3], sigma_x: 0.0, sigma_y: 0.0}
""",
        ),
        (
            "negative_sigma.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "B_isotropic_sigma"
    gaussian_blur: {ksize: [5, 5], sigma_x: -0.5, sigma_y: 1.0}
""",
        ),
        (
            "anisotropic_equal_sigma.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "C_anisotropic"
    gaussian_blur: {ksize: [7, 7], sigma_x: 1.5, sigma_y: 1.5}
""",
        ),
        (
            "anisotropic_zero_sigma_y.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "C_anisotropic"
    gaussian_blur: {ksize: [7, 7], sigma_x: 2.0, sigma_y: 0.0}
""",
        ),
        (
            "disallowed_canny_sigma.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "D_otsu_kernel_check"
    gaussian_blur: {ksize: [5, 5], sigma_x: 0.0, sigma_y: 0.0}
    canny: {mode: "adaptive_otsu", sigma: 0.45}
""",
        ),
        (
            "disallowed_extra_arm_key.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_kernel_size_auto"
    gaussian_blur: {ksize: [5, 5], sigma_x: 0.0, sigma_y: 0.0}
    morphology: {dilate_iterations: 2}
""",
        ),
        (
            "duplicate_arm_id.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_kernel_size_auto"
    gaussian_blur: {ksize: [3, 3], sigma_x: 0.0, sigma_y: 0.0}
  - arm_id: "a1"
    group: "A_kernel_size_auto"
    gaussian_blur: {ksize: [5, 5], sigma_x: 0.0, sigma_y: 0.0}
""",
        ),
        (
            "duplicate_effective_config.yaml",
            """
baseline_arm_id: "a1"
exp1_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_kernel_size_auto"
    gaussian_blur: {ksize: [5, 5], sigma_x: 0.0, sigma_y: 0.0}
  - arm_id: "a2"
    group: "B_isotropic_sigma"
    gaussian_blur: {ksize: [5, 5], sigma_x: 0.0, sigma_y: 0.0}
""",
        ),
    ]
    for name, body in cases:
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ConfigurationError):
            load_exp3_config(p)


def test_exp3_native_baseline_parity_with_default_config() -> None:
    cfg = load_exp3_config(DEFAULT_EXP3_CONFIG_PATH)
    base_cfg = load_config(validate=True)
    baseline = next(a for a in cfg.arms if a.arm_id == cfg.baseline_arm_id)

    merged = copy.deepcopy(base_cfg)
    merged["preprocessing"]["gaussian_blur"].update(baseline.gaussian_blur)
    assert merged == base_cfg

    bgr, meta = _make_synthetic_doc_bgr()
    art_base = PipelineArtifacts()
    pipe_base = DocumentScannerPipeline(config=base_cfg)
    pipe_base.prepare(bgr, metadata=meta, artifacts=art_base)
    res_base = pipe_base.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_base)

    art_exp3 = PipelineArtifacts()
    pipe_exp3 = DocumentScannerPipeline(config=merged)
    pipe_exp3.prepare(bgr, metadata=meta, artifacts=art_exp3)
    res_exp3 = pipe_exp3.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_exp3)

    assert np.array_equal(art_base.canny_edges, art_exp3.canny_edges)
    assert np.array_equal(art_base.morphology_edges, art_exp3.morphology_edges)
    assert res_base.success == res_exp3.success
    assert res_base.confidence == pytest.approx(res_exp3.confidence)
    assert np.array_equal(res_base.corners_full_res, res_exp3.corners_full_res)


def test_exp3_exp1_reference_parity_against_exp1_winner() -> None:
    exp1_cfg = load_exp1_config(DEFAULT_EXP1_CONFIG_PATH)
    exp1_arm = next(a for a in exp1_cfg.arms if a.arm_id == "canny_multi_adaptive_otsu")

    exp3_cfg = load_exp3_config(DEFAULT_EXP3_CONFIG_PATH)
    exp3_ref = next(a for a in exp3_cfg.arms if a.arm_id == exp3_cfg.exp1_reference_arm_id)

    base_cfg = load_config(validate=True)
    cfg_exp1 = copy.deepcopy(base_cfg)
    cfg_exp1["edge_detection"]["canny"].update(exp1_arm.canny)

    bgr, meta = _make_synthetic_doc_bgr()

    det_exp1, art_exp1, edge_exp1, _, _ = run_single_image_with_adapter(
        bgr, meta, arm=exp1_arm, arm_pipeline_cfg=cfg_exp1, coordinate_mode="origin"
    )

    native_cfg = copy.deepcopy(base_cfg)
    native_cfg["preprocessing"]["gaussian_blur"].update(exp3_ref.gaussian_blur)
    native_cfg["edge_detection"]["canny"].update(exp3_ref.canny)
    art_exp3 = PipelineArtifacts()
    pipe_exp3 = DocumentScannerPipeline(config=native_cfg)
    pipe_exp3.prepare(bgr, metadata=meta, artifacts=art_exp3)
    det_exp3 = pipe_exp3.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_exp3)

    assert np.array_equal(edge_exp1, art_exp3.canny_edges)
    assert np.array_equal(art_exp1.morphology_edges, art_exp3.morphology_edges)
    assert det_exp1.success == det_exp3.success
    assert det_exp1.confidence == pytest.approx(det_exp3.confidence)
    assert np.array_equal(det_exp1.corners_full_res, det_exp3.corners_full_res)


def test_exp3_blur_ksize_and_anisotropic_sensitivity_produce_distinct_outputs() -> None:
    base_cfg = load_config(validate=True)
    bgr, meta = _make_synthetic_doc_bgr()

    def _run_blur(blur_dict: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = copy.deepcopy(base_cfg)
        cfg["preprocessing"]["gaussian_blur"].update(blur_dict)
        frame = preprocess_frame(bgr, meta, config=cfg)
        canny = detect_canny_edges(frame, config=cfg)
        return frame.gray, frame.blurred, canny.edges

    g1, b1, e1 = _run_blur({"ksize": [1, 1], "sigma_x": 0.0, "sigma_y": 0.0})
    _, b5, e5 = _run_blur({"ksize": [5, 5], "sigma_x": 0.0, "sigma_y": 0.0})
    _, b9, e9 = _run_blur({"ksize": [9, 9], "sigma_x": 0.0, "sigma_y": 0.0})

    assert np.array_equal(b1, g1)
    assert not np.array_equal(b1, b5)
    assert not np.array_equal(b5, b9)
    assert not np.array_equal(e1, e5)

    lap_var_1 = float(cv2.Laplacian(b1, cv2.CV_64F).var())
    lap_var_5 = float(cv2.Laplacian(b5, cv2.CV_64F).var())
    lap_var_9 = float(cv2.Laplacian(b9, cv2.CV_64F).var())
    assert lap_var_1 > lap_var_5 > lap_var_9

    # Directional anisotropic check on a deterministic checkerboard pattern
    grid_bgr = np.zeros((320, 320, 3), dtype=np.uint8)
    grid_bgr[:, ::4, :] = 220
    grid_bgr[::4, :, :] = 180
    grid_meta = ImageMetadata(
        source_name="grid.png",
        raw_width=320,
        raw_height=320,
        width=320,
        height=320,
        channels=3,
        exif_orientation=1,
        color_mode="BGR",
    )
    cfg_x = copy.deepcopy(base_cfg)
    cfg_x["preprocessing"]["gaussian_blur"].update({"ksize": [7, 7], "sigma_x": 2.0, "sigma_y": 0.5})
    cfg_y = copy.deepcopy(base_cfg)
    cfg_y["preprocessing"]["gaussian_blur"].update({"ksize": [7, 7], "sigma_x": 0.5, "sigma_y": 2.0})
    bx = preprocess_frame(grid_bgr, grid_meta, config=cfg_x).blurred
    by = preprocess_frame(grid_bgr, grid_meta, config=cfg_y).blurred
    assert not np.array_equal(bx, by)

    dx_bx = float(np.mean(np.abs(np.diff(bx.astype(np.float64), axis=1))))
    dy_bx = float(np.mean(np.abs(np.diff(bx.astype(np.float64), axis=0))))
    dx_by = float(np.mean(np.abs(np.diff(by.astype(np.float64), axis=1))))
    dy_by = float(np.mean(np.abs(np.diff(by.astype(np.float64), axis=0))))
    assert dx_bx < dy_bx
    assert dy_by < dx_by


def test_exp3_aborts_on_missing_or_corrupt_manifest(tmp_path: Path) -> None:
    missing_manifest = tmp_path / "does_not_exist_manifest.json"
    cfg_path = tmp_path / "exp3_missing_manifest.yaml"
    cfg_path.write_text(
        DEFAULT_EXP3_CONFIG_PATH.read_text(encoding="utf-8").replace(
            'manifest_path: "results/metrics/personal_dataset_manifest.json"',
            f'manifest_path: "{missing_manifest.as_posix()}"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ScannerError, match="not found"):
        run_exp3_experiment(config_path=cfg_path, arm_ids=["blur_k5_auto"], save_outputs=False)
