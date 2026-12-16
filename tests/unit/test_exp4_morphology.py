"""Unit tests for Phase 11 Exp4 Morphological Kernel Shape, Size & Iteration Sensitivity."""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.exp3_blur_parameters.run_exp3 import DEFAULT_EXP3_CONFIG_PATH, load_exp3_config
from experiments.exp4_morphology.run_exp4 import (
    APPROVED_EXP4_ARM_IDS,
    DEFAULT_EXP4_CONFIG_PATH,
    apply_exp4_morphology,
    load_exp4_config,
    run_exp4_experiment,
    run_single_image_with_adapter,
)
from src.scanner.pipeline import DocumentScannerPipeline
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, ScannerError
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_synthetic_doc_bgr(width: int = 800, height: int = 600) -> tuple[np.ndarray, ImageMetadata]:
    rng = np.random.default_rng(seed=104)
    bgr = rng.integers(20, 65, size=(height, width, 3), dtype=np.uint8)
    quad = np.array([[130, 85], [660, 115], [620, 505], [105, 475]], dtype=np.int32)
    cv2.fillConvexPoly(bgr, quad, (240, 238, 232))
    cv2.putText(bgr, "EXP4 TEST", (230, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (25, 25, 25), 3)
    meta = ImageMetadata(
        source_name="synth_exp4.png",
        raw_width=width,
        raw_height=height,
        width=width,
        height=height,
        channels=3,
        exif_orientation=1,
        color_mode="BGR",
    )
    return bgr, meta


def test_exp4_config_validates_all_21_unique_arms_and_references() -> None:
    cfg = load_exp4_config(DEFAULT_EXP4_CONFIG_PATH)
    assert tuple(a.arm_id for a in cfg.arms) == APPROVED_EXP4_ARM_IDS
    assert len(cfg.arms) == 21
    assert cfg.baseline_arm_id == "morph_close_rect_5_i2"
    assert cfg.exp3_reference_arm_id == "morph_otsu_k3_close_rect_5_i2"

    base_cfg = load_config(validate=True)
    sigs = [a.effective_signature(base_cfg) for a in cfg.arms]
    assert len(set(sigs)) == 21

    assert sum(1 for a in cfg.arms if a.group == "A_closing_iterations") == 4
    assert sum(1 for a in cfg.arms if a.group == "B_kernel_size") == 4
    assert sum(1 for a in cfg.arms if a.group == "C_kernel_shape") == 4
    assert sum(1 for a in cfg.arms if a.group == "D_operations") == 6
    assert sum(1 for a in cfg.arms if a.group == "E_exp3_ref_check") == 3

    for arm in cfg.arms:
        if arm.group != "E_exp3_ref_check":
            assert arm.gaussian_blur == {}
            assert arm.canny == {}
        else:
            assert "sigma" not in arm.canny

    assert "exp1_canny_multi_adaptive_otsu" in cfg.historical_references
    assert "exp2_canny_median_multi_s055" in cfg.historical_references
    assert "exp3_blur_otsu_k3_auto" in cfg.historical_references


def test_exp4_validation_rejects_invalid_and_duplicate_configs(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_exp4_config(tmp_path / "missing.yaml")

    cases = [
        (
            "bad_shape.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "C_kernel_shape"
    morphology: {kernel_shape: "DIAMOND", kernel_size: [5, 5], operations: ["close"], iterations: {closing: 2}}
""",
        ),
        (
            "even_ksize.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "B_kernel_size"
    morphology: {kernel_shape: "RECT", kernel_size: [4, 4], operations: ["close"], iterations: {closing: 2}}
""",
        ),
        (
            "zero_ksize.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "B_kernel_size"
    morphology: {kernel_shape: "RECT", kernel_size: [0, 3], operations: ["close"], iterations: {closing: 2}}
""",
        ),
        (
            "negative_iter.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_closing_iterations"
    morphology: {kernel_shape: "RECT", kernel_size: [5, 5], operations: ["close"], iterations: {closing: -1}}
""",
        ),
        (
            "unsupported_op.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "D_operations"
    morphology: {kernel_shape: "RECT", kernel_size: [3, 3], operations: ["gradient"], iterations: {closing: 1}}
""",
        ),
        (
            "empty_ops_nonzero_iter.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_closing_iterations"
    morphology: {kernel_shape: "RECT", kernel_size: [5, 5], operations: [], iterations: {closing: 1}}
""",
        ),
        (
            "active_op_zero_iter.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "D_operations"
    morphology: {kernel_shape: "RECT", kernel_size: [3, 3], operations: ["open"], iterations: {opening: 0}}
""",
        ),
        (
            "group_d_blur_override.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "D_operations"
    gaussian_blur: {ksize: [3, 3], sigma_x: 0.0, sigma_y: 0.0}
    morphology: {kernel_shape: "RECT", kernel_size: [3, 3], operations: ["dilate"], iterations: {dilation: 1}}
""",
        ),
        (
            "group_e_canny_sigma.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "E_exp3_ref_check"
    canny: {mode: "adaptive_otsu", sigma: 0.45}
    morphology: {kernel_shape: "RECT", kernel_size: [3, 3], operations: ["close"], iterations: {closing: 1}}
""",
        ),
        (
            "disallowed_top_key.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_closing_iterations"
    detection: {target_corners: 4}
    morphology: {kernel_shape: "RECT", kernel_size: [5, 5], operations: ["close"], iterations: {closing: 2}}
""",
        ),
        (
            "duplicate_arm_id.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_closing_iterations"
    morphology: {kernel_shape: "RECT", kernel_size: [5, 5], operations: ["close"], iterations: {closing: 1}}
  - arm_id: "a1"
    group: "A_closing_iterations"
    morphology: {kernel_shape: "RECT", kernel_size: [5, 5], operations: ["close"], iterations: {closing: 2}}
""",
        ),
        (
            "duplicate_effective_config.yaml",
            """
baseline_arm_id: "a1"
exp3_reference_arm_id: "a1"
arms:
  - arm_id: "a1"
    group: "A_closing_iterations"
    morphology: {kernel_shape: "RECT", kernel_size: [3, 3], operations: [], iterations: {closing: 0}}
  - arm_id: "a2"
    group: "A_closing_iterations"
    morphology: {kernel_shape: "CROSS", kernel_size: [7, 7], operations: [], iterations: {closing: 0}}
""",
        ),
    ]
    for name, body in cases:
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ConfigurationError):
            load_exp4_config(p)


def test_exp4_native_baseline_parity_with_document_scanner_pipeline() -> None:
    cfg = load_exp4_config(DEFAULT_EXP4_CONFIG_PATH)
    base_cfg = load_config(validate=True)
    baseline = next(a for a in cfg.arms if a.arm_id == cfg.baseline_arm_id)
    arm_cfg = baseline.build_pipeline_config(base_cfg)

    assert arm_cfg["preprocessing"] == base_cfg["preprocessing"]
    assert arm_cfg["edge_detection"] == base_cfg["edge_detection"]
    assert arm_cfg["morphology"]["kernel_shape"] == base_cfg["morphology"]["kernel_shape"]
    assert arm_cfg["morphology"]["kernel_size"] == base_cfg["morphology"]["kernel_size"]
    assert arm_cfg["morphology"]["iterations"]["closing"] == base_cfg["morphology"]["iterations"]["closing"]

    bgr, meta = _make_synthetic_doc_bgr()
    art_native = PipelineArtifacts()
    pipe = DocumentScannerPipeline(config=base_cfg)
    pipe.prepare(bgr, metadata=meta, artifacts=art_native)
    det_native = pipe.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_native)

    det_adapter, art_adapter, morph_adapter, _ = run_single_image_with_adapter(
        bgr, meta, arm=baseline, arm_pipeline_cfg=arm_cfg, coordinate_mode="origin"
    )
    assert np.array_equal(art_native.canny_edges, art_adapter.canny_edges)
    assert np.array_equal(art_native.morphology_edges, morph_adapter.image)
    assert det_native.success == det_adapter.success
    assert det_native.confidence == pytest.approx(det_adapter.confidence)
    assert np.array_equal(det_native.corners_full_res, det_adapter.corners_full_res)


def test_exp4_exp3_reference_parity_against_native_exp3_winner() -> None:
    exp3_cfg = load_exp3_config(DEFAULT_EXP3_CONFIG_PATH)
    exp3_best = next(a for a in exp3_cfg.arms if a.arm_id == "blur_otsu_k3_auto")

    exp4_cfg = load_exp4_config(DEFAULT_EXP4_CONFIG_PATH)
    exp4_ref = next(a for a in exp4_cfg.arms if a.arm_id == exp4_cfg.exp3_reference_arm_id)

    base_cfg = load_config(validate=True)
    cfg_exp3 = copy.deepcopy(base_cfg)
    cfg_exp3["preprocessing"]["gaussian_blur"].update(exp3_best.gaussian_blur)
    cfg_exp3["edge_detection"]["canny"].update(exp3_best.canny)

    cfg_exp4 = exp4_ref.build_pipeline_config(base_cfg)
    bgr, meta = _make_synthetic_doc_bgr()

    art_exp3 = PipelineArtifacts()
    pipe = DocumentScannerPipeline(config=cfg_exp3)
    pipe.prepare(bgr, metadata=meta, artifacts=art_exp3)
    det_exp3 = pipe.detect_document(include_sobel=False, coordinate_mode="origin", artifacts=art_exp3)

    det_exp4, art_exp4, morph_exp4, _ = run_single_image_with_adapter(
        bgr, meta, arm=exp4_ref, arm_pipeline_cfg=cfg_exp4, coordinate_mode="origin"
    )
    assert np.array_equal(art_exp3.canny_edges, art_exp4.canny_edges)
    assert np.array_equal(art_exp3.morphology_edges, morph_exp4.image)
    assert det_exp3.success == det_exp4.success
    assert det_exp3.confidence == pytest.approx(det_exp4.confidence)
    assert np.array_equal(det_exp3.corners_full_res, det_exp4.corners_full_res)


def test_exp4_morphology_adapter_operations_and_shape_dispatch() -> None:
    exp4_cfg = load_exp4_config(DEFAULT_EXP4_CONFIG_PATH)
    arm_map = {a.arm_id: a for a in exp4_cfg.arms}
    base_cfg = load_config(validate=True)

    # Synthetic binary map with a 1-px line, isolated 1-px dot, a 3x3 block, and diagonal pixels
    edge_map = np.zeros((48, 48), dtype=np.uint8)
    edge_map[8, 6:18] = 255          # 1-px horizontal stroke
    edge_map[8, 19:28] = 255         # 1-px gap at col 18
    edge_map[22:25, 10:13] = 255     # 3x3 block (survives 3x3 open/erode center)
    edge_map[35, 35] = 255           # isolated 1-px noise dot
    cv2.line(edge_map, (30, 30), (42, 42), 255, 1)
    edge_map[36, 36] = 0             # 1-px diagonal break (shape-sensitive across RECT/ELLIPSE/CROSS)

    def _run(aid: str) -> np.ndarray:
        arm = arm_map[aid]
        cfg = arm.build_pipeline_config(base_cfg)
        res = apply_exp4_morphology(edge_map, arm=arm, arm_pipeline_cfg=cfg)
        assert set(np.unique(res.image).tolist()).issubset({0, 255})
        return res.image

    ident = _run("morph_identity_none")
    assert np.array_equal(ident, edge_map)

    c_rect5 = _run("morph_close_rect_5_i2")
    c_ell5 = _run("morph_close_ellipse_5_i2")
    c_cross5 = _run("morph_close_cross_5_i2")
    assert c_rect5[8, 18] == 255
    assert c_ell5[8, 18] == 0
    assert c_cross5[36, 36] == 255
    assert not np.array_equal(c_rect5, c_ell5)
    assert not np.array_equal(c_rect5, c_cross5)
    assert not np.array_equal(c_ell5, c_cross5)

    dil1 = _run("morph_dilate_rect_3_i1")
    dil2 = _run("morph_dilate_rect_3_i2")
    assert int(np.count_nonzero(dil2)) > int(np.count_nonzero(dil1)) > int(np.count_nonzero(edge_map))

    opn = _run("morph_open_rect_3_i1")
    assert opn[35, 35] == 0
    assert opn[8, 10] == 0
    assert int(np.count_nonzero(opn[22:25, 10:13])) == 9

    ero = _run("morph_erode_rect_3_i1")
    assert int(np.count_nonzero(ero[8, :])) == 0
    assert ero[23, 11] == 255

    clo_opn = _run("morph_close_open_rect_3_i2_1")
    assert clo_opn[35, 35] == 0
    assert int(np.count_nonzero(clo_opn[22:25, 10:13])) == 9


def test_exp4_aborts_on_missing_or_corrupt_manifest(tmp_path: Path) -> None:
    missing_manifest = tmp_path / "does_not_exist_manifest.json"
    cfg_path = tmp_path / "exp4_missing_manifest.yaml"
    cfg_path.write_text(
        DEFAULT_EXP4_CONFIG_PATH.read_text(encoding="utf-8").replace(
            'manifest_path: "results/metrics/personal_dataset_manifest.json"',
            f'manifest_path: "{missing_manifest.as_posix()}"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ScannerError, match="not found"):
        run_exp4_experiment(config_path=cfg_path, arm_ids=["morph_close_rect_5_i2"], save_outputs=False)

    corrupt_manifest = tmp_path / "corrupt_manifest.json"
    corrupt_manifest.write_text("{not-json", encoding="utf-8")
    cfg_bad = tmp_path / "exp4_corrupt_manifest.yaml"
    cfg_bad.write_text(
        DEFAULT_EXP4_CONFIG_PATH.read_text(encoding="utf-8").replace(
            'manifest_path: "results/metrics/personal_dataset_manifest.json"',
            f'manifest_path: "{corrupt_manifest.as_posix()}"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ScannerError, match="Failed to parse"):
        run_exp4_experiment(config_path=cfg_bad, arm_ids=["morph_close_rect_5_i2"], save_outputs=False)
