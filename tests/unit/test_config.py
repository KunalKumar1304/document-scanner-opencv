"""Unit tests for src.utils.config module."""

from copy import deepcopy
from pathlib import Path
import pytest
import yaml

from src.utils.config import (
    REQUIRED_TOP_LEVEL_SECTIONS,
    get_config_value,
    load_config,
    validate_config,
)
from src.utils.exceptions import ConfigurationError, ScannerError


@pytest.mark.unit
def test_load_default_config():
    """Verify loading default config.yaml returns expected dictionary structure."""
    config = load_config()
    assert isinstance(config, dict)
    assert config["project"]["name"] == "Document Scanner App"
    assert config["project"]["version"] == "0.1.0"


@pytest.mark.unit
def test_load_and_validate_default_config():
    """Verify default config.yaml passes full Phase 1 schema validation."""
    config = load_config(validate=True)
    for section in REQUIRED_TOP_LEVEL_SECTIONS:
        assert section in config

    # Preprocessing longest-edge, EXIF, and border padding
    prep = config["preprocessing"]
    assert prep["resize_mode"] == "longest_edge"
    assert prep["max_dimension"] == 1080
    assert prep["exif_auto_orient"] is True
    assert prep["border_padding_px"] >= 0

    # Independent Sobel Gx / Gy configuration
    sobel = config["edge_detection"]["sobel"]
    assert sobel["dx_order"] == 1
    assert sobel["dy_order"] == 1
    assert "dx" not in sobel
    assert "dy" not in sobel

    # Position-invariant detection & scoring configuration
    det = config["detection"]
    assert det["min_contour_area_ratio"] == pytest.approx(0.03)
    weights = det["scoring"]["weights"]
    assert sum(weights.values()) == pytest.approx(1.0)
    assert det["confidence"]["review_threshold"] <= det["confidence"]["confident_threshold"]

    # Dynamic adaptive thresholding configuration
    adap = config["enhancement"]["adaptive_threshold"]
    assert adap["block_size_mode"] == "dynamic"
    assert adap["min_block_size"] % 2 == 1
    assert adap["max_block_size"] % 2 == 1

    # Export configuration
    exp = config["export"]
    assert exp["default_format"] in {"png", "jpeg", "pdf"}
    assert exp["dpi"] == 300
    assert exp["pdf"]["resolution_dpi"] == 200


@pytest.mark.unit
def test_validate_config_rejects_missing_section():
    """Verify missing top-level sections raise ConfigurationError."""
    config = deepcopy(load_config())
    del config["export"]
    with pytest.raises(ConfigurationError, match="export"):
        validate_config(config)


@pytest.mark.unit
@pytest.mark.parametrize(
    "section_path",
    [
        ("preprocessing", "gaussian_blur"),
        ("preprocessing", "bilateral_filter"),
        ("edge_detection", "canny"),
        ("edge_detection", "sobel"),
        ("detection", "hough_fallback"),
        ("detection", "scoring"),
        ("detection", "scoring", "weights"),
        ("detection", "confidence"),
        ("transformation", "standard_dimensions"),
        ("enhancement", "adaptive_threshold"),
        ("enhancement", "shadow_correction"),
        ("enhancement", "otsu_threshold"),
        ("enhancement", "clahe"),
        ("enhancement", "brightness_contrast"),
        ("export", "png"),
        ("export", "jpeg"),
        ("export", "pdf"),
        ("experiments", "dataset_paths"),
    ],
)
@pytest.mark.parametrize("bad_value", [None, "invalid", [1, 2], 123])
def test_validate_config_rejects_malformed_nested_sections(section_path, bad_value):
    """Verify non-dict nested sections raise ConfigurationError rather than AttributeError."""
    config = deepcopy(load_config())
    parent = config
    for key in section_path[:-1]:
        parent = parent[key]
    parent[section_path[-1]] = bad_value

    with pytest.raises(ConfigurationError):
        validate_config(config)


@pytest.mark.unit
def test_validate_config_preserves_absent_optional_sections_and_scalar_iterations():
    """Verify absent optional nested sections and scalar morphology.iterations remain valid."""
    config = deepcopy(load_config())
    config["preprocessing"].pop("bilateral_filter", None)
    config["detection"].pop("hough_fallback", None)
    config["transformation"].pop("standard_dimensions", None)
    config["enhancement"].pop("otsu_threshold", None)
    config["enhancement"].pop("clahe", None)
    config["enhancement"].pop("brightness_contrast", None)
    config["experiments"].pop("dataset_paths", None)
    config["morphology"]["iterations"] = 2

    validated = validate_config(config)
    assert validated is config

    config["morphology"].pop("iterations", None)
    assert validate_config(config) is config

    config["morphology"]["iterations"] = "invalid"
    with pytest.raises(ConfigurationError, match="morphology.iterations"):
        validate_config(config)


@pytest.mark.unit
@pytest.mark.parametrize(
    "field_path",
    [
        ("preprocessing", "resize_mode"),
        ("preprocessing", "border_padding_mode"),
        ("edge_detection", "canny", "mode"),
        ("edge_detection", "canny", "aperture_size"),
        ("edge_detection", "sobel", "ksize"),
        ("edge_detection", "sobel", "combine_mode"),
        ("morphology", "kernel_shape"),
        ("transformation", "output_aspect_ratio"),
        ("transformation", "interpolation"),
        ("transformation", "border_mode"),
        ("enhancement", "adaptive_threshold", "block_size_mode"),
        ("export", "default_format"),
        ("export", "pdf", "page_layout"),
    ],
)
@pytest.mark.parametrize("bad_value", [["bad_list"], {"bad": "dict"}])
def test_validate_config_rejects_unhashable_enum_values(field_path, bad_value):
    """Verify unhashable list/dict enum-like values raise ConfigurationError, not TypeError."""
    config = deepcopy(load_config())
    parent = config
    for key in field_path[:-1]:
        parent = parent[key]
    parent[field_path[-1]] = bad_value

    with pytest.raises(ConfigurationError):
        validate_config(config)


@pytest.mark.unit
def test_validate_config_rejects_invalid_sobel_and_kernels():
    """Verify invalid Sobel orders and even kernel sizes are rejected."""
    config = deepcopy(load_config())
    config["edge_detection"]["sobel"]["dx_order"] = 0
    with pytest.raises(ConfigurationError, match="dx_order"):
        validate_config(config)

    config = deepcopy(load_config())
    config["preprocessing"]["gaussian_blur"]["ksize"] = [4, 4]
    with pytest.raises(ConfigurationError, match="odd integers"):
        validate_config(config)


@pytest.mark.unit
def test_validate_config_rejects_bad_weights_and_thresholds():
    """Verify invalid detection weights and adaptive block sizes raise ConfigurationError."""
    config = deepcopy(load_config())
    config["detection"]["scoring"]["weights"]["edge_support"] = 0.99
    with pytest.raises(ConfigurationError, match="sum to 1.0"):
        validate_config(config)

    config = deepcopy(load_config())
    config["enhancement"]["adaptive_threshold"]["block_size"] = 12
    with pytest.raises(ConfigurationError, match="odd integer"):
        validate_config(config)


@pytest.mark.unit
@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_validate_config_rejects_non_finite_and_overflow_numbers(bad_num):
    """Verify NaN, infinity, and overflowing integers raise ConfigurationError."""
    # Canny low_threshold
    config = deepcopy(load_config())
    config["edge_detection"]["canny"]["low_threshold"] = bad_num
    with pytest.raises(ConfigurationError):
        validate_config(config)

    # Canny high_threshold
    config = deepcopy(load_config())
    config["edge_detection"]["canny"]["high_threshold"] = bad_num
    with pytest.raises(ConfigurationError):
        validate_config(config)

    # Scoring weight
    config = deepcopy(load_config())
    config["detection"]["scoring"]["weights"]["edge_support"] = bad_num
    with pytest.raises(ConfigurationError):
        validate_config(config)

    # Area ratio
    config = deepcopy(load_config())
    config["detection"]["min_contour_area_ratio"] = bad_num
    with pytest.raises(ConfigurationError):
        validate_config(config)

    # Confidence threshold
    config = deepcopy(load_config())
    config["detection"]["confidence"]["confident_threshold"] = bad_num
    with pytest.raises(ConfigurationError):
        validate_config(config)

    # Adaptive block_size_ratio
    config = deepcopy(load_config())
    config["enhancement"]["adaptive_threshold"]["block_size_ratio"] = bad_num
    with pytest.raises(ConfigurationError):
        validate_config(config)


@pytest.mark.unit
def test_load_config_validate_rejects_yaml_nan_and_inf(tmp_path: Path):
    """Verify load_config(..., validate=True) rejects .nan and .inf from YAML files."""
    config = deepcopy(load_config())
    config["edge_detection"]["canny"]["high_threshold"] = float("inf")
    yaml_path = tmp_path / "inf_config.yaml"
    yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="canny thresholds"):
        load_config(yaml_path, validate=True)

    config = deepcopy(load_config())
    config["detection"]["scoring"]["weights"]["edge_support"] = float("nan")
    nan_path = tmp_path / "nan_config.yaml"
    nan_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="weights"):
        load_config(nan_path, validate=True)


@pytest.mark.unit
def test_configuration_error_is_scanner_and_value_error():
    """Verify ConfigurationError preserves compatibility with ValueError and ScannerError."""
    err = ConfigurationError("bad config")
    assert isinstance(err, ScannerError)
    assert isinstance(err, ValueError)


@pytest.mark.unit
def test_load_config_nonexistent(tmp_path: Path):
    """Verify loading from non-existent path raises FileNotFoundError."""
    missing_file = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(missing_file)


@pytest.mark.unit
def test_load_config_empty(tmp_path: Path):
    """Verify loading an empty YAML file raises ValueError."""
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="is empty"):
        load_config(empty_file)


@pytest.mark.unit
def test_load_config_malformed(tmp_path: Path):
    """Verify loading a malformed YAML file raises ValueError."""
    malformed_file = tmp_path / "malformed.yaml"
    malformed_file.write_text("key: [unclosed list", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse configuration YAML"):
        load_config(malformed_file)


@pytest.mark.unit
def test_load_config_not_a_dict(tmp_path: Path):
    """Verify loading a YAML file with a non-dictionary root raises ValueError."""
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected dictionary at root"):
        load_config(list_file)


@pytest.mark.unit
def test_get_config_value():
    """Verify nested key path retrieval with get_config_value."""
    data = {
        "logging": {"level": "DEBUG"},
        "edge_detection": {"canny": {"low_threshold": 50}},
    }
    assert get_config_value(data, "logging.level") == "DEBUG"
    assert get_config_value(data, "edge_detection.canny.low_threshold") == 50
    assert get_config_value(data, "missing.key", default=100) == 100
    assert get_config_value(data, "edge_detection.sobel.ksize") is None


@pytest.mark.unit
def test_validate_config_detection_scoring_and_fallback_bounds():
    """Verify Phase 5 scoring and manual fallback config validation bounds."""
    config = deepcopy(load_config())
    config["detection"]["scoring"]["ideal_area_ratio_range"] = [0.85, 0.08]
    with pytest.raises(ConfigurationError, match="ideal_area_ratio_range"):
        validate_config(config)

    config = deepcopy(load_config())
    config["detection"]["scoring"]["edge_support_band_px"] = 0.0
    with pytest.raises(ConfigurationError, match="edge_support_band_px"):
        validate_config(config)

    config = deepcopy(load_config())
    config["detection"]["scoring"]["edge_samples_per_edge"] = 2
    with pytest.raises(ConfigurationError, match="edge_samples_per_edge"):
        validate_config(config)

    config = deepcopy(load_config())
    config["detection"]["fallback_to_manual"] = "yes"
    with pytest.raises(ConfigurationError, match="fallback_to_manual"):
        validate_config(config)

    config = deepcopy(load_config())
    config["detection"]["manual_default_inset_ratio"] = 0.5
    with pytest.raises(ConfigurationError, match="manual_default_inset_ratio"):
        validate_config(config)

    # Absent optional Phase 5 keys remain backward compatible
    config = deepcopy(load_config())
    for key in (
        "ideal_area_ratio_range",
        "edge_support_band_px",
        "edge_samples_per_edge",
        "contrast_strip_offset_px",
        "contrast_strip_width_px",
        "contrast_saturation_norm",
    ):
        config["detection"]["scoring"].pop(key, None)
    config["detection"].pop("fallback_to_manual", None)
    config["detection"].pop("manual_default_inset_ratio", None)
    assert validate_config(config) is config


@pytest.mark.unit
def test_validate_config_transformation_bounds_and_partial_compat():
    """Verify Phase 6 transformation config bounds, strict int rules, and partial compatibility."""
    base = load_config(validate=True)
    assert base["transformation"]["border_mode"] == "BORDER_REPLICATE"
    assert base["transformation"]["min_output_dimension"] == 32
    assert base["transformation"]["max_output_dimension"] == 8192

    # Absent optional transformation keys remain valid
    partial = deepcopy(base)
    for key in ("border_mode", "min_output_dimension", "max_output_dimension", "standard_dimensions"):
        partial["transformation"].pop(key, None)
    assert validate_config(partial) is partial

    # Reject bool, float, and non-positive values for min/max output dimensions
    for key in ("min_output_dimension", "max_output_dimension"):
        for bad_val in (True, False, 32.0, 100.5, 0, -5):
            cfg = deepcopy(base)
            cfg["transformation"][key] = bad_val
            with pytest.raises(ConfigurationError, match=key):
                validate_config(cfg)

    # Effective bounds: min=9000 with omitted max (default 8192) must fail
    cfg_min_only = deepcopy(base)
    cfg_min_only["transformation"].pop("max_output_dimension", None)
    cfg_min_only["transformation"]["min_output_dimension"] = 9000
    with pytest.raises(ConfigurationError, match="max_output_dimension"):
        validate_config(cfg_min_only)

    # Effective bounds: max=16 with omitted min (default 32) must fail
    cfg_max_only = deepcopy(base)
    cfg_max_only["transformation"].pop("min_output_dimension", None)
    cfg_max_only["transformation"]["max_output_dimension"] = 16
    with pytest.raises(ConfigurationError, match="max_output_dimension"):
        validate_config(cfg_max_only)

    # Both explicitly set and consistent (9000 <= 10000) passes
    cfg_both_ok = deepcopy(base)
    cfg_both_ok["transformation"]["min_output_dimension"] = 9000
    cfg_both_ok["transformation"]["max_output_dimension"] = 10000
    assert validate_config(cfg_both_ok) is cfg_both_ok

    # Invalid interpolation and border_mode rejected
    for field, bad_mode in (("interpolation", "INTER_LANCZOS4"), ("border_mode", "BORDER_WRAP")):
        cfg_mode = deepcopy(base)
        cfg_mode["transformation"][field] = bad_mode
        with pytest.raises(ConfigurationError, match=field):
            validate_config(cfg_mode)


@pytest.mark.unit
def test_validate_config_enhancement_bounds_and_partial_compat():
    """Verify Phase 7 enhancement parameter validation bounds and absent-key compatibility."""
    base = load_config(validate=True)

    # Absent optional enhancement keys remain backward compatible
    partial = deepcopy(base)
    partial["enhancement"].pop("default_mode", None)
    for key in ("c_constant", "max_value", "adaptive_method", "threshold_type"):
        partial["enhancement"]["adaptive_threshold"].pop(key, None)
    partial["enhancement"]["otsu_threshold"].pop("thresh_type", None)
    partial["enhancement"]["clahe"].pop("clip_limit", None)
    partial["enhancement"]["clahe"].pop("tile_grid_size", None)
    partial["enhancement"]["brightness_contrast"].pop("alpha", None)
    partial["enhancement"]["brightness_contrast"].pop("beta", None)
    partial["enhancement"]["shadow_correction"].pop("enabled_by_default", None)
    partial["enhancement"]["shadow_correction"].pop("dilation_kernel_size", None)
    assert validate_config(partial) is partial

    # Invalid default_mode
    cfg = deepcopy(base)
    cfg["enhancement"]["default_mode"] = "deep_denoise"
    with pytest.raises(ConfigurationError, match="default_mode"):
        validate_config(cfg)

    # Adaptive threshold bounds
    for bad_c in (-256.0, 256.0, float("nan"), float("inf"), True):
        cfg = deepcopy(base)
        cfg["enhancement"]["adaptive_threshold"]["c_constant"] = bad_c
        with pytest.raises(ConfigurationError, match="c_constant"):
            validate_config(cfg)

    for bad_max in (0, -1, 256, 255.0, True):
        cfg = deepcopy(base)
        cfg["enhancement"]["adaptive_threshold"]["max_value"] = bad_max
        with pytest.raises(ConfigurationError, match="max_value"):
            validate_config(cfg)

    cfg = deepcopy(base)
    cfg["enhancement"]["adaptive_threshold"]["adaptive_method"] = "ADAPTIVE_THRESH_INVALID"
    with pytest.raises(ConfigurationError, match="adaptive_method"):
        validate_config(cfg)

    cfg = deepcopy(base)
    cfg["enhancement"]["adaptive_threshold"]["threshold_type"] = "THRESH_OTSU"
    with pytest.raises(ConfigurationError, match="threshold_type"):
        validate_config(cfg)

    # Otsu threshold bounds (including optional max_value)
    cfg = deepcopy(base)
    cfg["enhancement"]["otsu_threshold"]["thresh_type"] = "THRESH_TOZERO"
    with pytest.raises(ConfigurationError, match="otsu_threshold.thresh_type"):
        validate_config(cfg)

    for bad_otsu_max in (0, 256, True, 128.5):
        cfg = deepcopy(base)
        cfg["enhancement"]["otsu_threshold"]["max_value"] = bad_otsu_max
        with pytest.raises(ConfigurationError, match="otsu_threshold.max_value"):
            validate_config(cfg)

    cfg_otsu_ok = deepcopy(base)
    cfg_otsu_ok["enhancement"]["otsu_threshold"]["max_value"] = 255
    assert validate_config(cfg_otsu_ok) is cfg_otsu_ok

    # CLAHE bounds
    for bad_clip in (0.0, -1.0, 100.5, float("nan"), True):
        cfg = deepcopy(base)
        cfg["enhancement"]["clahe"]["clip_limit"] = bad_clip
        with pytest.raises(ConfigurationError, match="clip_limit"):
            validate_config(cfg)

    for bad_grid in ([8], [0, 8], [8, -1], [8.0, 8], [True, 8], "8x8"):
        cfg = deepcopy(base)
        cfg["enhancement"]["clahe"]["tile_grid_size"] = bad_grid
        with pytest.raises(ConfigurationError, match="tile_grid_size"):
            validate_config(cfg)

    cfg_grid_msg = deepcopy(base)
    cfg_grid_msg["enhancement"]["clahe"]["tile_grid_size"] = [8]
    with pytest.raises(ConfigurationError, match=r"\[columns, rows\]"):
        validate_config(cfg_grid_msg)

    cfg_asym_grid = deepcopy(base)
    cfg_asym_grid["enhancement"]["clahe"]["tile_grid_size"] = [4, 8]
    assert validate_config(cfg_asym_grid) is cfg_asym_grid

    # Brightness / contrast bounds
    for bad_alpha in (0.0, -0.5, 10.1, float("inf"), True):
        cfg = deepcopy(base)
        cfg["enhancement"]["brightness_contrast"]["alpha"] = bad_alpha
        with pytest.raises(ConfigurationError, match="alpha"):
            validate_config(cfg)

    for bad_beta in (-256.0, 256.0, float("nan"), True):
        cfg = deepcopy(base)
        cfg["enhancement"]["brightness_contrast"]["beta"] = bad_beta
        with pytest.raises(ConfigurationError, match="beta"):
            validate_config(cfg)

    # Shadow correction bounds
    cfg = deepcopy(base)
    cfg["enhancement"]["shadow_correction"]["enabled_by_default"] = "no"
    with pytest.raises(ConfigurationError, match="enabled_by_default"):
        validate_config(cfg)

    for bad_dil in (0, -3, 4, 7.0, True):
        cfg = deepcopy(base)
        cfg["enhancement"]["shadow_correction"]["dilation_kernel_size"] = bad_dil
        with pytest.raises(ConfigurationError, match="dilation_kernel_size"):
            validate_config(cfg)

    for bad_med in (1, -5, 4, 21.0, True):
        cfg = deepcopy(base)
        cfg["enhancement"]["shadow_correction"]["median_blur_ksize"] = bad_med
        with pytest.raises(ConfigurationError, match="median_blur_ksize"):
            validate_config(cfg)


@pytest.mark.unit
def test_validate_config_export_bounds_and_partial_compat():
    """Verify Phase 10 export parameter validation bounds and absent-key compatibility."""
    base = load_config(validate=True)

    # Absent optional export keys remain backward compatible
    partial = deepcopy(base)
    partial["export"].pop("output_dir", None)
    partial["export"].pop("default_filename_prefix", None)
    partial["export"]["png"].pop("optimize", None)
    partial["export"]["jpeg"].pop("optimize", None)
    partial["export"]["jpeg"].pop("subsampling", None)
    partial["export"]["pdf"].pop("fit_mode", None)
    partial["export"]["pdf"].pop("jpeg_quality", None)
    partial["export"]["pdf"].pop("max_pages", None)
    assert validate_config(partial) is partial

    # Invalid output_dir
    for bad_dir in ("", "   ", "exports\x00bad", 123):
        cfg = deepcopy(base)
        cfg["export"]["output_dir"] = bad_dir
        with pytest.raises(ConfigurationError, match="output_dir"):
            validate_config(cfg)

    # Invalid default_filename_prefix
    for bad_prefix in ("", "   ", " scan", "sub/scan", "sub\\scan", "scan:1", "scan*", ".", "..", "scan.", 42):
        cfg = deepcopy(base)
        cfg["export"]["default_filename_prefix"] = bad_prefix
        with pytest.raises(ConfigurationError, match="default_filename_prefix"):
            validate_config(cfg)

    # Invalid PNG/JPEG optimize booleans
    cfg = deepcopy(base)
    cfg["export"]["png"]["optimize"] = "yes"
    with pytest.raises(ConfigurationError, match=r"export\.png\.optimize"):
        validate_config(cfg)

    cfg = deepcopy(base)
    cfg["export"]["jpeg"]["optimize"] = 1
    with pytest.raises(ConfigurationError, match=r"export\.jpeg\.optimize"):
        validate_config(cfg)

    # Invalid JPEG subsampling (including bool and out-of-range)
    for bad_sub in (-1, 3, True, False, "4:4:4", [0]):
        cfg = deepcopy(base)
        cfg["export"]["jpeg"]["subsampling"] = bad_sub
        with pytest.raises(ConfigurationError, match=r"export\.jpeg\.subsampling"):
            validate_config(cfg)

    for valid_sub in (0, 1, 2):
        cfg = deepcopy(base)
        cfg["export"]["jpeg"]["subsampling"] = valid_sub
        assert validate_config(cfg) is cfg

    # Invalid PDF fit_mode
    for bad_fit in ("fill", "crop", 1, ["contain"]):
        cfg = deepcopy(base)
        cfg["export"]["pdf"]["fit_mode"] = bad_fit
        with pytest.raises(ConfigurationError, match=r"export\.pdf\.fit_mode"):
            validate_config(cfg)

    for valid_fit in ("contain", "cover", "stretch"):
        cfg = deepcopy(base)
        cfg["export"]["pdf"]["fit_mode"] = valid_fit
        assert validate_config(cfg) is cfg
