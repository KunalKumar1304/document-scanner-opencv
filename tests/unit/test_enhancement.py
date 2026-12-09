"""Unit tests for Phase 7 classical image enhancement (filters & postprocess)."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.enhancement import (
    VALID_ENHANCEMENT_MODES,
    apply_adaptive_gaussian,
    apply_brightness_contrast,
    apply_clahe,
    apply_grayscale,
    apply_original,
    apply_otsu_threshold,
    apply_shadow_correction,
    compute_adaptive_block_size,
    despeckle_binary,
    enhance_document,
)
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import EnhancementResult, PipelineArtifacts


def _make_synthetic_doc_bgr(width: int = 320, height: int = 240) -> np.ndarray:
    """Create a synthetic off-white document BGR image with dark text lines and a colored stamp."""
    img = np.full((height, width, 3), (236, 238, 240), dtype=np.uint8)
    for y in range(30, height - 30, 28):
        cv2.line(img, (24, y), (width - 24, y), (25, 25, 25), thickness=3)
    # Colored stamp (red in BGR)
    cv2.rectangle(img, (width - 90, height - 70), (width - 30, height - 30), (35, 35, 210), thickness=-1)
    return img


def _make_shadowed_doc_with_stamps(
    width: int = 400,
    height: int = 280,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a document with strong left-to-right shadow gradient, dark text, and RGB stamps."""
    reflectance = np.full((height, width, 3), (0.94, 0.94, 0.94), dtype=np.float32)
    # Dark text bands across both lit (left) and shadowed (right) halves
    for y in range(36, 170, 32):
        cv2.line(reflectance, (24, y), (width - 24, y), (0.12, 0.12, 0.12), thickness=3)
    # Colored signature/stamps in shadowed & transition regions (BGR)
    cv2.rectangle(reflectance, (250, 185), (295, 235), (0.12, 0.12, 0.86), thickness=-1)  # Red block
    cv2.rectangle(reflectance, (305, 185), (350, 235), (0.85, 0.18, 0.12), thickness=-1)  # Blue block
    cv2.rectangle(reflectance, (195, 185), (240, 235), (0.15, 0.78, 0.15), thickness=-1)  # Green block
    # Thin blue ink signature stroke in shadowed zone
    cv2.line(reflectance, (240, 255), (365, 255), (0.85, 0.18, 0.12), thickness=3)

    # Smooth illumination gradient: 1.0 on left down to 0.32 on right
    x_grad = np.linspace(245.0, 80.0, width, dtype=np.float32)[None, :, None]
    observed = np.clip(np.round(reflectance * x_grad), 0.0, 255.0).astype(np.uint8)
    return observed, x_grad[:, :, 0]


@pytest.mark.unit
@pytest.mark.parametrize("mode", VALID_ENHANCEMENT_MODES)
@pytest.mark.parametrize("as_gray", [False, True])
def test_all_seven_modes_bgr_and_grayscale_contracts(mode: str, as_gray: bool):
    """Verify all 7 enhancement modes return valid C-contiguous uint8 EnhancementResult contracts."""
    doc = _make_synthetic_doc_bgr()
    src = cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY) if as_gray else doc
    snapshot = src.copy()
    artifacts = PipelineArtifacts()

    res = enhance_document(src, mode=mode, artifacts=artifacts)
    assert isinstance(res, EnhancementResult)
    assert res.mode == mode
    assert res.image.dtype == np.uint8
    assert res.image.flags["C_CONTIGUOUS"]
    assert res.image.shape[:2] == src.shape[:2]
    assert res.timing_ms >= 0.0
    assert "enhancement" in artifacts.stage_timings_ms
    assert artifacts.stage_timings_ms["enhancement"] == pytest.approx(res.timing_ms)
    assert np.array_equal(src, snapshot)  # Input never mutated

    # Verify mode-specific channel, binary, and shadow flags
    if mode in {"grayscale", "adaptive_gaussian", "otsu"}:
        assert res.image.ndim == 2
    elif as_gray:
        assert res.image.ndim == 2
    else:
        assert res.image.ndim == 3 and res.image.shape[2] == 3

    expected_binary = mode in {"adaptive_gaussian", "otsu"}
    assert res.is_binary is expected_binary
    if expected_binary:
        unique_vals = set(np.unique(res.image).tolist())
        assert unique_vals.issubset({0, 255})

    assert res.shadow_corrected is (mode == "shadow_corrected")
    assert isinstance(res.parameters, dict)
    assert all(v is not None for v in res.parameters.values())
    assert "despeckle" in res.parameters
    if mode != "shadow_corrected":
        assert res.parameters["shadow_correction"] == {"enabled": False}


@pytest.mark.unit
@pytest.mark.parametrize("thresh_type", ["THRESH_BINARY", "THRESH_BINARY_INV"])
def test_binary_modes_strict_0_255_invariant(thresh_type: str):
    """Verify adaptive_gaussian and otsu strictly output {0, 255} values for both polarities."""
    doc = _make_synthetic_doc_bgr()
    adap = apply_adaptive_gaussian(doc, threshold_type=thresh_type)
    otsu = apply_otsu_threshold(doc, thresh_type=thresh_type)

    assert adap.is_binary is True
    assert otsu.is_binary is True
    assert set(np.unique(adap.image).tolist()).issubset({0, 255})
    assert set(np.unique(otsu.image).tolist()).issubset({0, 255})
    assert adap.parameters["threshold_type"] == thresh_type
    assert otsu.parameters["thresh_type"] == thresh_type
    assert isinstance(otsu.parameters["computed_threshold"], float)


@pytest.mark.unit
def test_dynamic_and_fixed_adaptive_block_size_scaling():
    """Verify dynamic block sizing scales with resolution, stays odd, and respects bounds."""
    assert compute_adaptive_block_size((32, 32)) == 11  # Clamped up to min_block_size
    assert compute_adaptive_block_size((1400, 1000)) == 25  # 0.025 * 1000 = 25
    assert compute_adaptive_block_size((3508, 2480)) == 63  # 0.025 * 2480 = 62 -> forced odd 63
    assert compute_adaptive_block_size((8000, 6000)) == 101  # Clamped down to max_block_size
    assert compute_adaptive_block_size((3508, 2480), block_size_mode="fixed", block_size=15) == 15

    # Explicit block_size override in apply_adaptive_gaussian implies fixed mode
    doc = _make_synthetic_doc_bgr(200, 160)
    res = apply_adaptive_gaussian(doc, block_size=21)
    assert res.parameters["block_size_mode"] == "fixed"
    assert res.parameters["block_size"] == 21
    assert res.parameters["block_size_exceeds_image"] is False


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(1, 1), (2, 2), (5, 5)])
@pytest.mark.parametrize("block_size", [11, 101])
@pytest.mark.parametrize("method", ["ADAPTIVE_THRESH_GAUSSIAN_C", "ADAPTIVE_THRESH_MEAN_C"])
def test_adaptive_threshold_oversized_block_compatibility(
    shape: tuple[int, int], block_size: int, method: str
):
    """Verify adaptive_gaussian handles block_size > min(H, W) cleanly on tiny images."""
    tiny = np.full(shape, 128, dtype=np.uint8)
    tiny[0, 0] = 40
    res = apply_adaptive_gaussian(
        tiny,
        block_size=block_size,
        adaptive_method=method,
    )
    assert res.image.shape == shape
    assert res.image.dtype == np.uint8
    assert set(np.unique(res.image).tolist()).issubset({0, 255})
    assert res.parameters["block_size"] == block_size
    assert res.parameters["block_size_exceeds_image"] is True


@pytest.mark.unit
def test_despeckle_binary_polarity_for_both_threshold_modes():
    """Verify despeckle_binary respects THRESH_BINARY and THRESH_BINARY_INV without touching background."""
    # THRESH_BINARY: white background (255), black foreground (0)
    binary = np.full((60, 80), 255, dtype=np.uint8)
    # Large text block with a 2-pixel white hole inside (must remain white!)
    binary[15:35, 15:40] = 0
    binary[24:25, 26:28] = 255
    # Isolated 2-pixel black noise speck (must be removed -> 255)
    binary[50, 60:62] = 0

    cleaned_bin = despeckle_binary(binary, min_speckle_area=4, threshold_type="THRESH_BINARY")
    assert np.all(cleaned_bin[50, 60:62] == 255)
    assert np.all(cleaned_bin[24:25, 26:28] == 255)
    assert np.all(cleaned_bin[15:20, 15:40] == 0)

    # THRESH_BINARY_INV: black background (0), white foreground (255)
    inv_binary = 255 - binary
    cleaned_inv = despeckle_binary(
        inv_binary, min_speckle_area=4, threshold_type="THRESH_BINARY_INV"
    )
    assert np.all(cleaned_inv[50, 60:62] == 0)  # Isolated white speck removed -> 0
    assert np.all(cleaned_inv[24:25, 26:28] == 0)  # Dark hole inside white letter untouched
    assert np.all(cleaned_inv[15:20, 15:40] == 255)

    # Conflicting polarity arguments fail loudly
    with pytest.raises(ConfigurationError, match="Conflicting"):
        despeckle_binary(binary, foreground_value=255, threshold_type="THRESH_BINARY")

    # Non-binary inputs fail loudly
    with pytest.raises(InvalidImageError, match="binary"):
        despeckle_binary(np.full((20, 20), 128, dtype=np.uint8))


@pytest.mark.unit
def test_shadow_correction_uniformity_and_colored_stamp_preservation():
    """Verify shadow correction flattens illumination gradients while preserving colored stamps."""
    shadowed, _ = _make_shadowed_doc_with_stamps()
    res = apply_shadow_correction(shadowed)

    assert res.mode == "shadow_corrected"
    assert res.shadow_corrected is True
    assert res.is_binary is False
    assert res.image.shape == shadowed.shape
    assert res.parameters == {
        "dilation_kernel_size": 7,
        "median_blur_ksize": 21,
        "channels_processed": 3,
        "color_space": "HSV_V",
    }

    # 1. Illumination uniformity on clean paper strip (rows 5..25)
    orig_lit = float(np.mean(shadowed[5:25, 20:60]))
    orig_dark = float(np.mean(shadowed[5:25, 340:380]))
    corr_lit = float(np.mean(res.image[5:25, 20:60]))
    corr_dark = float(np.mean(res.image[5:25, 340:380]))
    assert (orig_lit - orig_dark) > 120.0
    assert abs(corr_lit - corr_dark) < 12.0
    assert corr_dark > 235.0
    assert np.std(res.image[5:25, 20:380]) < 0.25 * np.std(shadowed[5:25, 20:380])

    # 2. Colored stamps in shadowed half preserve dominant channel & color identity
    red_patch = np.mean(res.image[195:225, 260:285], axis=(0, 1))    # BGR
    blue_patch = np.mean(res.image[195:225, 315:340], axis=(0, 1))   # BGR
    green_patch = np.mean(res.image[195:225, 205:230], axis=(0, 1))  # BGR
    assert red_patch[2] > max(red_patch[0], red_patch[1]) + 80.0
    assert blue_patch[0] > max(blue_patch[1], blue_patch[2]) + 80.0
    assert green_patch[1] > max(green_patch[0], green_patch[2]) + 80.0
    sig_line = np.mean(res.image[254:257, 250:355], axis=(0, 1))
    assert sig_line[0] > max(sig_line[1], sig_line[2]) + 80.0


@pytest.mark.unit
@pytest.mark.parametrize("fill_val", [0, 1, 128, 255])
def test_shadow_correction_numerical_stability_on_constant_and_extreme_images(fill_val: int):
    """Verify shadow correction handles zero, near-zero, constant, and extreme step inputs stably."""
    const_gray = np.full((64, 64), fill_val, dtype=np.uint8)
    res_gray = apply_shadow_correction(const_gray)
    assert res_gray.image.dtype == np.uint8
    assert res_gray.image.shape == (64, 64)
    if fill_val == 0:
        assert np.all(res_gray.image == 0)
    else:
        assert np.all(res_gray.image == 255)

    const_bgr = np.full((64, 64, 3), fill_val, dtype=np.uint8)
    res_bgr = apply_shadow_correction(const_bgr)
    assert res_bgr.image.dtype == np.uint8
    assert res_bgr.image.shape == (64, 64, 3)
    if fill_val == 0:
        assert np.all(res_bgr.image == 0)
    else:
        assert np.all(res_bgr.image == 255)

    # Extreme 0/255 sharp edge transition
    step = np.zeros((64, 64), dtype=np.uint8)
    step[:, 32:] = 255
    step_res = apply_shadow_correction(step)
    assert step_res.image.dtype == np.uint8
    assert int(step_res.image.min()) >= 0
    assert int(step_res.image.max()) <= 255


@pytest.mark.unit
def test_composable_shadow_correction_improves_otsu_and_records_parameters():
    """Verify composable shadow_correction rescues shadowed Otsu text and records all parameters."""
    shadowed, _ = _make_shadowed_doc_with_stamps()
    raw_otsu = enhance_document(shadowed, mode="otsu", shadow_correction=False)
    corr_otsu = enhance_document(
        shadowed,
        mode="otsu",
        shadow_correction=True,
        dilation_kernel_size=9,
        median_blur_ksize=25,
        despeckle=True,
        min_speckle_area=3,
    )

    # Without shadow correction, dark right paper margin collapses to black (0)
    assert np.mean(raw_otsu.image[5:25, 340:380]) < 20.0
    # With shadow correction, right paper margin stays white (255) while text stays black (0)
    assert np.mean(corr_otsu.image[5:25, 340:380]) > 245.0
    assert np.mean(corr_otsu.image[35:38, 300:360]) < 80.0

    assert corr_otsu.shadow_corrected is True
    assert corr_otsu.is_binary is True
    assert corr_otsu.parameters["shadow_correction"] == {
        "enabled": True,
        "dilation_kernel_size": 9,
        "median_blur_ksize": 25,
        "channels_processed": 3,
        "color_space": "HSV_V",
    }
    assert corr_otsu.parameters["despeckle"]["enabled"] is True
    assert corr_otsu.parameters["despeckle"]["foreground_value"] == 0
    assert corr_otsu.parameters["despeckle"]["min_speckle_area"] == 3


@pytest.mark.unit
def test_clahe_and_brightness_contrast_behavior():
    """Verify LAB CLAHE color preservation, tiny-tile clamping, and negative-beta clamping."""
    doc = _make_synthetic_doc_bgr()
    clahe_color = apply_clahe(doc, clip_limit=3.0, tile_grid_size=[8, 8], preserve_color=True)
    assert clahe_color.image.shape == doc.shape
    assert clahe_color.parameters["color_space"] == "LAB_L"
    assert clahe_color.parameters["tile_grid_clamped"] is False

    clahe_gray = apply_clahe(doc, preserve_color=False)
    assert clahe_gray.image.ndim == 2
    assert clahe_gray.parameters["color_space"] == "GRAY"

    tiny = np.full((4, 5, 3), 120, dtype=np.uint8)
    clahe_tiny = apply_clahe(tiny, tile_grid_size=[8, 8])
    assert clahe_tiny.parameters["tile_grid_clamped"] is True
    assert clahe_tiny.parameters["effective_tile_grid_size"] == [5, 4]

    # Asymmetric [columns, rows] grid: first value=tilesX (width), second value=tilesY (height)
    asym_tiny = np.full((5, 3, 3), 120, dtype=np.uint8)
    clahe_asym_tiny = apply_clahe(asym_tiny, tile_grid_size=[4, 8])
    assert clahe_asym_tiny.parameters["requested_tile_grid_size"] == [4, 8]
    assert clahe_asym_tiny.parameters["effective_tile_grid_size"] == [3, 5]
    assert clahe_asym_tiny.parameters["tile_grid_clamped"] is True

    clahe_asym_half = apply_clahe(asym_tiny, tile_grid_size=[2, 8])
    assert clahe_asym_half.parameters["effective_tile_grid_size"] == [2, 5]
    assert clahe_asym_half.parameters["tile_grid_clamped"] is True

    rng = np.random.default_rng(7)
    asym_gray = rng.integers(30, 220, size=(64, 96), dtype=np.uint8)
    clahe_asym = apply_clahe(asym_gray, clip_limit=2.0, tile_grid_size=[4, 8])
    expected_xy = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8)).apply(asym_gray)
    swapped_yx = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4)).apply(asym_gray)
    assert np.array_equal(clahe_asym.image, expected_xy)
    assert not np.array_equal(clahe_asym.image, swapped_yx)

    # Negative beta must clamp dark pixels to 0 rather than wrapping via abs()
    dark = np.array([[10, 40], [100, 240]], dtype=np.uint8)
    bc_neg = apply_brightness_contrast(dark, alpha=1.0, beta=-60)
    assert np.array_equal(bc_neg.image, np.array([[0, 0], [40, 180]], dtype=np.uint8))

    bc_boost = apply_brightness_contrast(dark, alpha=1.5, beta=10)
    assert np.array_equal(bc_boost.image, np.array([[25, 70], [160, 255]], dtype=np.uint8))


@pytest.mark.unit
def test_enhancement_validation_errors_and_atomic_artifacts():
    """Verify InvalidImageError, ConfigurationError, and atomic PipelineArtifacts behavior."""
    doc = _make_synthetic_doc_bgr(80, 60)

    for bad_img in (
        None,
        "not_an_array",
        np.empty((0, 10), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10,), dtype=np.uint8),
    ):
        with pytest.raises(InvalidImageError):
            enhance_document(bad_img, mode="grayscale")  # type: ignore[arg-type]

    artifacts = PipelineArtifacts()
    with pytest.raises(ConfigurationError):
        enhance_document(doc, mode="unknown_mode", artifacts=artifacts)
    assert "enhancement" not in artifacts.stage_timings_ms

    with pytest.raises(ConfigurationError, match="Contradictory"):
        enhance_document(doc, mode="original", shadow_correction=True)
    with pytest.raises(ConfigurationError, match="Contradictory"):
        enhance_document(doc, mode="shadow_corrected", shadow_correction=False)
    with pytest.raises(ConfigurationError, match="despeckle=True"):
        enhance_document(doc, mode="grayscale", despeckle=True)
    with pytest.raises(InvalidImageError, match="PipelineArtifacts"):
        apply_original(doc, artifacts="invalid")  # type: ignore[arg-type]

    # Verify mode="original" ignores enabled_by_default=True so original stays untouched
    cfg = deepcopy(load_config(validate=True))
    cfg["enhancement"]["shadow_correction"]["enabled_by_default"] = True
    orig_res = enhance_document(doc, mode="original", config=cfg)
    assert orig_res.shadow_corrected is False
    assert np.array_equal(orig_res.image, doc)
