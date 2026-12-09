"""Unit tests for Phase 3 Sobel and Canny edge detection."""

from __future__ import annotations

from copy import deepcopy
import logging

import cv2
import numpy as np
import pytest

from src.edge_detection import (
    CannyResult,
    SobelResult,
    compute_adaptive_median_thresholds,
    compute_adaptive_otsu_thresholds,
    compute_gradient_magnitude,
    compute_gradient_orientation,
    compute_sobel_gradients,
    detect_canny_adaptive_median,
    detect_canny_adaptive_otsu,
    detect_canny_edges,
    detect_canny_fixed,
    detect_canny_multi_channel,
    detect_sobel_edges,
)
from src.preprocessing import preprocess_frame
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import ImageMetadata, PipelineArtifacts


def _make_isoluminant_bgr(height: int = 160, width: int = 200) -> np.ndarray:
    """Create a BGR image where doc & background share grayscale luminance (~128)
    but differ strongly in LAB a/b and HSV saturation."""
    # Choose two BGR colors with identical Rec.601 luminance Y = 0.114*B + 0.587*G + 0.299*R ~= 128
    # Background: muted gray-green (B=128, G=128, R=128) -> Y = 128.0
    # Document: saturated magenta/orange-ish or blue-red (B=255, G=90, R=154) -> 0.114*255 + 0.587*90 + 0.299*154 = 29.07 + 52.83 + 46.046 = 127.95
    img = np.full((height, width, 3), (128, 128, 128), dtype=np.uint8)
    # Place document off-center near top-left corner
    img[20:100, 18:110] = (255, 90, 154)
    return img


def _make_offcenter_doc_bgr(
    height: int = 180,
    width: int = 240,
    *,
    corner: str = "top_left",
    bg_val: int = 40,
    doc_val: int = 220,
) -> np.ndarray:
    """Create a synthetic document positioned strictly off-center in a chosen corner."""
    img = np.full((height, width, 3), bg_val, dtype=np.uint8)
    if corner == "top_left":
        img[10:85, 12:105] = doc_val
    elif corner == "bottom_right":
        img[height - 85 : height - 10, width - 105 : width - 12] = doc_val
    else:
        raise ValueError(f"Unsupported corner {corner!r}")
    return img


@pytest.mark.unit
def test_sobel_directional_step_edges_and_independent_derivatives():
    """Verify independent Gx/Gy detect axis-aligned edges and compute accurate orientations."""
    # Vertical step edge: left=0, right=200
    vert = np.zeros((64, 64), dtype=np.uint8)
    vert[:, 32:] = 200
    gx_v, gy_v = compute_sobel_gradients(vert, ksize=3, dx_order=1, dy_order=1)
    assert gx_v.dtype == np.float64 and gy_v.dtype == np.float64
    assert gx_v.shape == (64, 64) and gy_v.shape == (64, 64)
    assert np.max(np.abs(gx_v[:, 31:33])) > 0.0
    assert np.allclose(gy_v, 0.0)

    # Confirm mixed derivative Sobel(dx=1, dy=1) misses pure vertical edge while independent Gx succeeds
    mixed_bug = cv2.Sobel(vert, cv2.CV_64F, 1, 1, ksize=3)
    assert np.allclose(mixed_bug, 0.0)

    ori_v = compute_gradient_orientation(gx_v, gy_v)
    assert ori_v.dtype == np.float32
    assert np.allclose(ori_v[32, 31:33], 0.0, atol=1e-5)

    # Horizontal step edge: top=0, bottom=200
    horiz = np.zeros((64, 64), dtype=np.uint8)
    horiz[32:, :] = 200
    gx_h, gy_h = compute_sobel_gradients(horiz, ksize=3, dx_order=1, dy_order=1)
    assert np.allclose(gx_h, 0.0)
    assert np.max(np.abs(gy_h[31:33, :])) > 0.0

    ori_h = compute_gradient_orientation(gx_h, gy_h)
    assert np.allclose(ori_h[31:33, 32], np.pi / 2.0, atol=1e-5)


@pytest.mark.unit
def test_sobel_combine_modes_and_normalization():
    """Verify Euclidean magnitude vs weighted L1 combine modes and unnormalized clipping."""
    gx = np.array([[0.0, 30.0], [0.0, -60.0]], dtype=np.float64)
    gy = np.array([[40.0, 40.0], [0.0, 80.0]], dtype=np.float64)

    mag_norm = compute_gradient_magnitude(gx, gy, combine_mode="magnitude", normalize=True)
    assert mag_norm.dtype == np.uint8
    assert mag_norm.flags.c_contiguous
    # hypot(30,40)=50, hypot(60,80)=100 -> normalized max=255, (50/100)*255=128
    assert int(mag_norm[1, 1]) == 255
    assert int(mag_norm[0, 1]) == 128

    mag_raw_clip = compute_gradient_magnitude(
        gx, gy, combine_mode="weighted", normalize=False, weight_x=0.5, weight_y=0.5
    )
    assert int(mag_raw_clip[0, 1]) == 35  # 0.5*30 + 0.5*40
    assert int(mag_raw_clip[1, 1]) == 70  # 0.5*60 + 0.5*80

    # Zero gradients produce zero magnitude and zero orientation cleanly
    zeros = np.zeros((16, 16), dtype=np.float64)
    assert np.array_equal(compute_gradient_magnitude(zeros, zeros), np.zeros((16, 16), dtype=np.uint8))
    assert np.array_equal(compute_gradient_orientation(zeros, zeros), np.zeros((16, 16), dtype=np.float32))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ksize", "order"),
    [(1, 1), (1, 2), (3, 1), (3, 2), (5, 3), (5, 4), (7, 5), (7, 6)],
)
def test_sobel_valid_ksize_and_derivative_orders(ksize: int, order: int):
    """Verify valid (ksize, derivative_order) combinations succeed against OpenCV 5.0.0."""
    img = np.zeros((48, 48), dtype=np.uint8)
    img[:, 24:] = 255
    gx, gy = compute_sobel_gradients(img, ksize=ksize, dx_order=order, dy_order=order)
    assert gx.shape == (48, 48) and gy.shape == (48, 48)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ksize", "dx_order", "dy_order"),
    [(1, 3, 1), (3, 3, 1), (3, 1, 3), (5, 5, 1), (7, 1, 7), (3, 0, 1), (2, 1, 1)],
)
def test_sobel_invalid_ksize_or_order_raises_configuration_error(
    ksize: int, dx_order: int, dy_order: int
):
    """Verify incompatible ksize/order pairs raise ConfigurationError instead of cv2.error."""
    img = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ConfigurationError):
        compute_sobel_gradients(img, ksize=ksize, dx_order=dx_order, dy_order=dy_order)


@pytest.mark.unit
def test_sobel_input_validation_and_artifacts():
    """Verify Sobel rejects invalid inputs/params and populates PipelineArtifacts."""
    with pytest.raises(InvalidImageError):
        compute_sobel_gradients(np.zeros((32, 32), dtype=np.float32))
    with pytest.raises(InvalidImageError):
        compute_sobel_gradients(np.zeros((0, 0), dtype=np.uint8))
    with pytest.raises(ConfigurationError):
        compute_sobel_gradients(np.zeros((32, 32), dtype=np.uint8), scale=0.0)
    with pytest.raises(ConfigurationError):
        compute_sobel_gradients(np.zeros((32, 32), dtype=np.uint8), ksize=True)  # type: ignore[arg-type]

    bgr = _make_offcenter_doc_bgr()
    meta = ImageMetadata(source_name="doc.png", width=240, height=180)
    frame = preprocess_frame(bgr, meta)
    artifacts = PipelineArtifacts()
    res = detect_sobel_edges(frame, artifacts=artifacts)

    assert isinstance(res, SobelResult)
    assert res.magnitude.shape == frame.padded_shape
    assert res.magnitude.dtype == np.uint8
    assert artifacts.sobel_gx is res.gx
    assert artifacts.sobel_gy is res.gy
    assert artifacts.sobel_magnitude is res.magnitude
    assert artifacts.sobel_orientation is res.orientation
    assert artifacts.stage_timings_ms["sobel"] >= 0.0


@pytest.mark.unit
def test_canny_fixed_adaptive_median_and_otsu_modes():
    """Verify fixed, adaptive median, and adaptive Otsu Canny across lighting conditions."""
    for base_bg, base_doc in ((10, 65), (90, 175), (185, 245)):
        doc = _make_offcenter_doc_bgr(160, 200, corner="bottom_right", bg_val=base_bg, doc_val=base_doc)
        gray = cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY)

        e_fixed = detect_canny_fixed(gray, low_threshold=20, high_threshold=60)
        assert e_fixed.dtype == np.uint8 and e_fixed.shape == gray.shape
        assert set(np.unique(e_fixed)).issubset({0, 255})
        assert int(e_fixed.sum()) > 0

        e_med, lo_m, hi_m = detect_canny_adaptive_median(gray, sigma=0.33)
        assert 0.0 <= lo_m < hi_m <= 255.0
        assert set(np.unique(e_med)).issubset({0, 255})
        assert int(e_med.sum()) > 0

        e_otsu, lo_o, hi_o = detect_canny_adaptive_otsu(gray)
        assert 0.0 <= lo_o < hi_o <= 255.0
        assert set(np.unique(e_otsu)).issubset({0, 255})
        assert int(e_otsu.sum()) > 0


@pytest.mark.unit
@pytest.mark.parametrize("fill_val", [0, 128, 255])
def test_canny_constant_intensity_images_return_zeros(fill_val: int):
    """Verify completely black, constant gray, and completely white images return all-zero edges."""
    const_img = np.full((64, 64), fill_val, dtype=np.uint8)
    for mode in ("fixed", "adaptive_median", "adaptive_otsu", "multi_channel"):
        res = detect_canny_edges(const_img, mode=mode, multi_channel_fusion=False)
        assert res.edges.shape == (64, 64)
        assert res.edges.dtype == np.uint8
        assert np.array_equal(res.edges, np.zeros((64, 64), dtype=np.uint8))


@pytest.mark.unit
def test_canny_degenerate_and_equal_threshold_guards():
    """Verify very dark, very bright, and equal-after-rounding thresholds maintain low < high."""
    # Very dark image (median == 0, non-constant)
    dark = np.zeros((64, 64), dtype=np.uint8)
    dark[10:20, 10:20] = 30
    lo_d, hi_d = compute_adaptive_median_thresholds(dark, sigma=0.33)
    assert 0.0 <= lo_d < hi_d <= 255.0
    e_d, lo_d2, hi_d2 = detect_canny_adaptive_median(dark, sigma=0.33)
    assert lo_d2 < hi_d2
    assert set(np.unique(e_d)).issubset({0, 255})

    # Very bright image with tiny sigma where rounded (1 +/- sigma)*255 both round to 255
    bright = np.full((64, 64), 255, dtype=np.uint8)
    bright[16:40, 16:40] = 40
    lo_b, hi_b = compute_adaptive_median_thresholds(bright, sigma=0.001)
    assert lo_b == 254.0 and hi_b == 255.0
    assert 0.0 <= lo_b < hi_b <= 255.0

    # Otsu on mostly-zero image with tiny bright region still keeps low < high
    lo_o, hi_o = compute_adaptive_otsu_thresholds(dark)
    assert 0.0 <= lo_o < hi_o <= 255.0


@pytest.mark.unit
def test_canny_multi_channel_fusion_recovers_isoluminant_document():
    """Verify multi-channel fusion detects isoluminant borders missed by grayscale Canny."""
    iso_bgr = _make_isoluminant_bgr()
    meta = ImageMetadata(source_name="iso.png", width=200, height=160)
    frame = preprocess_frame(iso_bgr, meta)

    single_res = detect_canny_edges(
        frame,
        mode="adaptive_median",
        multi_channel_fusion=False,
    )
    fused_res = detect_canny_edges(
        frame,
        mode="adaptive_median",
        multi_channel_fusion=True,
    )

    assert single_res.fusion_enabled is False
    assert single_res.channels_used == ("gray",)
    assert fused_res.fusion_enabled is True
    assert fused_res.channels_used == ("gray", "lab_l", "lab_a", "lab_b", "hsv_s")
    assert set(np.unique(fused_res.edges)).issubset({0, 255})

    # Verify interior isoluminant boundary (excluding constant border padding edge)
    pad = frame.padding_px
    inner_single = single_res.edges[pad + 5 : -pad - 5, pad + 5 : -pad - 5]
    inner_fused = fused_res.edges[pad + 5 : -pad - 5, pad + 5 : -pad - 5]
    assert int(np.count_nonzero(inner_single)) < 20
    assert int(np.count_nonzero(inner_fused)) > 200


@pytest.mark.unit
def test_canny_config_decision_table_and_gray_fallback(caplog):
    """Verify mode x multi_channel_fusion decision table and 2D grayscale fallback."""
    bgr = _make_offcenter_doc_bgr(120, 160, corner="top_left")
    cfg = deepcopy(load_config(validate=True))

    # Default config.yaml: mode='adaptive_median' + multi_channel_fusion=True -> fused adaptive_median
    res_default = detect_canny_edges(bgr, config=cfg)
    assert isinstance(res_default, CannyResult)
    assert res_default.mode == "adaptive_median"
    assert res_default.base_mode == "adaptive_median"
    assert res_default.fusion_enabled is True
    assert len(res_default.channels_used) == 5

    # Disable fusion in config -> single-channel adaptive_median
    cfg_no_fusion = deepcopy(cfg)
    cfg_no_fusion["edge_detection"]["canny"]["multi_channel_fusion"] = False
    res_single = detect_canny_edges(bgr, config=cfg_no_fusion)
    assert res_single.mode == "adaptive_median"
    assert res_single.base_mode == "adaptive_median"
    assert res_single.fusion_enabled is False
    assert res_single.channels_used == ("gray",)

    # mode='multi_channel' uses base_mode='adaptive_median' by default and supports base_mode='adaptive_otsu'
    res_mc = detect_canny_edges(bgr, config=cfg_no_fusion, mode="multi_channel", base_mode="adaptive_otsu")
    assert res_mc.mode == "multi_channel"
    assert res_mc.base_mode == "adaptive_otsu"
    assert res_mc.fusion_enabled is True

    # Explicit multi_channel_fusion=False overrides mode='multi_channel'
    res_mc_off = detect_canny_edges(
        bgr, config=cfg, mode="multi_channel", multi_channel_fusion=False
    )
    assert res_mc_off.fusion_enabled is False
    assert res_mc_off.channels_used == ("gray",)

    # 2D grayscale input with fusion enabled warns and falls back cleanly
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    with caplog.at_level(logging.WARNING):
        res_gray_fb = detect_canny_multi_channel(gray, config=cfg)
    assert res_gray_fb.fusion_enabled is False
    assert res_gray_fb.channels_used == ("gray",)
    assert any("falling back" in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_edge_detection_readonly_non_contiguous_and_immutability():
    """Verify read-only and non-contiguous inputs work without mutating input arrays."""
    base = _make_offcenter_doc_bgr(140, 180, corner="bottom_right")
    snapshot = base.copy()

    # Non-contiguous + read-only view
    rotated_view = np.rot90(base)
    assert not rotated_view.flags.c_contiguous
    rotated_view.setflags(write=False)

    sobel_res = detect_sobel_edges(rotated_view)
    canny_res = detect_canny_edges(rotated_view)

    assert sobel_res.magnitude.shape == rotated_view.shape[:2]
    assert canny_res.edges.shape == rotated_view.shape[:2]
    assert sobel_res.magnitude.flags.c_contiguous
    assert canny_res.edges.flags.c_contiguous
    assert np.array_equal(base, snapshot)

    # PipelineArtifacts recording for Canny
    artifacts = PipelineArtifacts()
    res_art = detect_canny_edges(base, artifacts=artifacts)
    assert artifacts.canny_edges is res_art.edges
    assert artifacts.stage_timings_ms["canny"] >= 0.0

    # Invalid threshold/mode checks
    with pytest.raises(ConfigurationError):
        detect_canny_fixed(base, low_threshold=150, high_threshold=100)
    with pytest.raises(ConfigurationError):
        detect_canny_edges(base, mode="invalid_mode")
    with pytest.raises(ConfigurationError):
        detect_canny_edges(base, mode="fixed", base_mode="adaptive_otsu")
