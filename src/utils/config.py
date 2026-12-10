"""Configuration management utility.

Loads, queries, and validates the project configuration from YAML files.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from src.utils.exceptions import ConfigurationError
from src.utils.paths import get_config_path

REQUIRED_TOP_LEVEL_SECTIONS = (
    "project",
    "logging",
    "preprocessing",
    "edge_detection",
    "morphology",
    "detection",
    "transformation",
    "enhancement",
    "export",
    "application",
    "experiments",
)

_VALID_KERNEL_SHAPES = {"RECT", "CROSS", "ELLIPSE"}
_VALID_RESIZE_MODES = {"longest_edge"}
_VALID_PADDING_MODES = {"constant", "replicate"}
_VALID_CANNY_MODES = {"fixed", "adaptive_median", "adaptive_otsu", "multi_channel"}
_VALID_SOBEL_COMBINE_MODES = {"magnitude", "weighted"}
_VALID_ASPECT_RATIOS = {"auto", "A4", "letter"}
_VALID_INTERPOLATIONS = {"INTER_LINEAR", "INTER_CUBIC", "INTER_AREA", "INTER_NEAREST"}
_VALID_BORDER_MODES = {"BORDER_REPLICATE", "BORDER_CONSTANT", "BORDER_REFLECT", "BORDER_REFLECT_101"}
_DEFAULT_MIN_OUTPUT_DIMENSION = 32
_DEFAULT_MAX_OUTPUT_DIMENSION = 8192
_VALID_BLOCK_MODES = {"dynamic", "fixed"}
_VALID_ENHANCEMENT_MODES = {
    "original",
    "grayscale",
    "clahe",
    "adaptive_gaussian",
    "otsu",
    "brightness_contrast",
    "shadow_corrected",
}
_VALID_ADAPTIVE_METHODS = {"ADAPTIVE_THRESH_GAUSSIAN_C", "ADAPTIVE_THRESH_MEAN_C"}
_VALID_THRESHOLD_TYPES = {"THRESH_BINARY", "THRESH_BINARY_INV"}
_VALID_EXPORT_FORMATS = {"png", "jpeg", "pdf"}
_VALID_PDF_FIT_MODES = {"contain", "cover", "stretch"}
_VALID_JPEG_SUBSAMPLING = {0, 1, 2}
_FORBIDDEN_FILENAME_CHARS = frozenset('<>:"/\\|?*')


def _is_int(value: Any) -> bool:
    """Return True if value is an int (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _require_dict(parent: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    """Return a required nested dictionary or raise ConfigurationError."""
    if key not in parent:
        raise ConfigurationError(f"Missing required config section: '{path}'.")
    val = parent[key]
    if not isinstance(val, dict):
        raise ConfigurationError(
            f"Invalid config section '{path}': expected mapping, got {type(val).__name__}."
        )
    return val


def _optional_dict(
    parent: dict[str, Any], key: str, path: str
) -> dict[str, Any] | None:
    """Return an optional nested dictionary when present, or None if absent."""
    if key not in parent:
        return None
    val = parent[key]
    if not isinstance(val, dict):
        raise ConfigurationError(
            f"Invalid config section '{path}': expected mapping, got {type(val).__name__}."
        )
    return val


def _validate_choice(
    value: Any,
    allowed: set[str] | set[int],
    field_name: str,
    *,
    message: str | None = None,
) -> None:
    """Ensure value is in allowed without raising TypeError on unhashable inputs."""
    is_valid = False
    if not isinstance(value, bool):
        try:
            is_valid = value in allowed
        except TypeError:
            is_valid = False
    if not is_valid:
        raise ConfigurationError(
            message if message is not None else f"{field_name} must be one of {sorted(allowed)}."
        )


def _validate_odd_pair(pair: Any, field_name: str) -> None:
    """Ensure a 2-element kernel size contains positive odd integers."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ConfigurationError(f"{field_name} must be a 2-element [height, width] list.")
    for item in pair:
        if not _is_int(item) or item < 1 or item % 2 == 0:
            raise ConfigurationError(
                f"{field_name} entries must be positive odd integers, got {pair}."
            )


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate structural and algorithmic invariants of the scanner config.

    Args:
        config: Parsed configuration dictionary.

    Returns:
        The validated configuration dictionary.

    Raises:
        ConfigurationError: If required sections, types, or parameter bounds
            are invalid.
    """
    if not isinstance(config, dict):
        raise ConfigurationError(f"Config must be a dictionary, got {type(config).__name__}.")

    for section in REQUIRED_TOP_LEVEL_SECTIONS:
        if section not in config or not isinstance(config[section], dict):
            raise ConfigurationError(f"Missing or invalid required config section: '{section}'.")

    # Preprocessing checks
    prep = config["preprocessing"]
    _validate_choice(
        prep.get("resize_mode"),
        _VALID_RESIZE_MODES,
        "preprocessing.resize_mode",
    )
    max_dim = prep.get("max_dimension")
    min_dim = prep.get("min_image_dimension")
    if not _is_int(min_dim) or min_dim < 16:
        raise ConfigurationError("preprocessing.min_image_dimension must be an integer >= 16.")
    if not _is_int(max_dim) or max_dim < min_dim:
        raise ConfigurationError(
            "preprocessing.max_dimension must be an integer >= preprocessing.min_image_dimension."
        )
    if not isinstance(prep.get("exif_auto_orient"), bool):
        raise ConfigurationError("preprocessing.exif_auto_orient must be a boolean.")
    padding_px = prep.get("border_padding_px")
    if not _is_int(padding_px) or padding_px < 0:
        raise ConfigurationError("preprocessing.border_padding_px must be a non-negative integer.")
    _validate_choice(
        prep.get("border_padding_mode"),
        _VALID_PADDING_MODES,
        "preprocessing.border_padding_mode",
    )
    blur = _require_dict(prep, "gaussian_blur", "preprocessing.gaussian_blur")
    _validate_odd_pair(blur.get("ksize"), "preprocessing.gaussian_blur.ksize")
    if "sigma_x" in blur and (not _is_number(blur["sigma_x"]) or float(blur["sigma_x"]) < 0.0):
        raise ConfigurationError("preprocessing.gaussian_blur.sigma_x must be a finite number >= 0.")
    if "sigma_y" in blur and (not _is_number(blur["sigma_y"]) or float(blur["sigma_y"]) < 0.0):
        raise ConfigurationError("preprocessing.gaussian_blur.sigma_y must be a finite number >= 0.")

    bilateral = _optional_dict(prep, "bilateral_filter", "preprocessing.bilateral_filter")
    if bilateral is not None:
        if "enabled" in bilateral and not isinstance(bilateral["enabled"], bool):
            raise ConfigurationError("preprocessing.bilateral_filter.enabled must be a boolean.")
        if "d" in bilateral and (not _is_int(bilateral["d"]) or bilateral["d"] <= 0):
            raise ConfigurationError("preprocessing.bilateral_filter.d must be a positive integer.")
        for key in ("sigma_color", "sigma_space"):
            if key in bilateral and (
                not _is_number(bilateral[key]) or float(bilateral[key]) <= 0.0
            ):
                raise ConfigurationError(
                    f"preprocessing.bilateral_filter.{key} must be a finite number > 0."
                )

    # Edge detection checks
    edge = config["edge_detection"]
    canny = _require_dict(edge, "canny", "edge_detection.canny")
    _validate_choice(canny.get("mode"), _VALID_CANNY_MODES, "edge_detection.canny.mode")
    low_t = canny.get("low_threshold")
    high_t = canny.get("high_threshold")
    if (
        not _is_number(low_t)
        or not _is_number(high_t)
        or float(low_t) < 0.0
        or float(high_t) <= float(low_t)
    ):
        raise ConfigurationError(
            "edge_detection.canny thresholds must satisfy 0 <= low_threshold < high_threshold."
        )
    _validate_choice(
        canny.get("aperture_size"),
        {3, 5, 7},
        "edge_detection.canny.aperture_size",
        message="edge_detection.canny.aperture_size must be 3, 5, or 7.",
    )
    if "sigma" in canny and (
        not _is_number(canny["sigma"]) or not (0.0 < float(canny["sigma"]) < 1.0)
    ):
        raise ConfigurationError("edge_detection.canny.sigma must be a finite number in (0, 1).")

    sobel = _require_dict(edge, "sobel", "edge_detection.sobel")
    _validate_choice(
        sobel.get("ksize"),
        {1, 3, 5, 7},
        "edge_detection.sobel.ksize",
        message="edge_detection.sobel.ksize must be 1, 3, 5, or 7.",
    )
    dx_order = sobel.get("dx_order")
    dy_order = sobel.get("dy_order")
    if not _is_int(dx_order) or dx_order < 1 or not _is_int(dy_order) or dy_order < 1:
        raise ConfigurationError(
            "edge_detection.sobel.dx_order and dy_order must be integers >= 1 for independent Gx/Gy."
        )
    _validate_choice(
        sobel.get("combine_mode"),
        _VALID_SOBEL_COMBINE_MODES,
        "edge_detection.sobel.combine_mode",
    )
    if "scale" in sobel and (not _is_number(sobel["scale"]) or float(sobel["scale"]) <= 0.0):
        raise ConfigurationError("edge_detection.sobel.scale must be a finite number > 0.")
    if "delta" in sobel and not _is_number(sobel["delta"]):
        raise ConfigurationError("edge_detection.sobel.delta must be a finite number.")

    # Morphology checks
    morph = config["morphology"]
    _validate_choice(morph.get("kernel_shape"), _VALID_KERNEL_SHAPES, "morphology.kernel_shape")
    _validate_odd_pair(morph.get("kernel_size"), "morphology.kernel_size")
    if "iterations" in morph:
        iters = morph["iterations"]
        if isinstance(iters, dict):
            for op_name, op_count in iters.items():
                if not _is_int(op_count) or op_count < 0:
                    raise ConfigurationError(
                        f"morphology.iterations.{op_name} must be a non-negative integer."
                    )
        elif not (_is_int(iters) and iters >= 0):
            raise ConfigurationError(
                "morphology.iterations must be a non-negative integer or mapping of non-negative integers."
            )

    # Detection checks
    det = config["detection"]
    min_ratio = det.get("min_contour_area_ratio")
    max_ratio = det.get("max_contour_area_ratio")
    if (
        not _is_number(min_ratio)
        or not _is_number(max_ratio)
        or not (0.0 < float(min_ratio) < float(max_ratio) <= 1.0)
    ):
        raise ConfigurationError(
            "detection contour area ratios must satisfy 0 < min_contour_area_ratio < max_contour_area_ratio <= 1."
        )
    if det.get("target_corners") != 4:
        raise ConfigurationError("detection.target_corners must be 4.")
    if "polygon_epsilon_factor" in det and (
        not _is_number(det["polygon_epsilon_factor"])
        or not (0.0 < float(det["polygon_epsilon_factor"]) < 1.0)
    ):
        raise ConfigurationError(
            "detection.polygon_epsilon_factor must be a finite number in (0, 1)."
        )

    hough = _optional_dict(det, "hough_fallback", "detection.hough_fallback")
    if hough is not None:
        if "enabled" in hough and not isinstance(hough["enabled"], bool):
            raise ConfigurationError("detection.hough_fallback.enabled must be a boolean.")
        for key in ("rho", "theta_deg", "threshold", "min_line_length_ratio", "max_line_gap_px"):
            if key in hough and (not _is_number(hough[key]) or float(hough[key]) <= 0.0):
                raise ConfigurationError(
                    f"detection.hough_fallback.{key} must be a finite number > 0."
                )

    scoring = _require_dict(det, "scoring", "detection.scoring")
    weights = _require_dict(scoring, "weights", "detection.scoring.weights")
    if not weights:
        raise ConfigurationError("detection.scoring.weights must be a non-empty mapping.")
    if any(not _is_number(v) or float(v) < 0.0 for v in weights.values()):
        raise ConfigurationError("detection.scoring.weights values must be finite non-negative numbers.")
    if abs(sum(float(v) for v in weights.values()) - 1.0) > 1e-6:
        raise ConfigurationError("detection.scoring.weights must sum to 1.0.")

    if "ideal_area_ratio_range" in scoring:
        rng = scoring["ideal_area_ratio_range"]
        if (
            not isinstance(rng, (list, tuple))
            or len(rng) != 2
            or not _is_number(rng[0])
            or not _is_number(rng[1])
            or not (0.0 < float(rng[0]) < float(rng[1]) <= 1.0)
        ):
            raise ConfigurationError(
                "detection.scoring.ideal_area_ratio_range must be a 2-element [low, high] sequence "
                "satisfying 0 < low < high <= 1."
            )

    for key in (
        "edge_support_band_px",
        "contrast_strip_offset_px",
        "contrast_strip_width_px",
        "contrast_saturation_norm",
    ):
        if key in scoring and (not _is_number(scoring[key]) or float(scoring[key]) <= 0.0):
            raise ConfigurationError(
                f"detection.scoring.{key} must be a finite number > 0."
            )
    if "edge_samples_per_edge" in scoring and (
        not _is_int(scoring["edge_samples_per_edge"]) or scoring["edge_samples_per_edge"] < 4
    ):
        raise ConfigurationError(
            "detection.scoring.edge_samples_per_edge must be an integer >= 4."
        )

    conf = _require_dict(det, "confidence", "detection.confidence")
    conf_th = conf.get("confident_threshold")
    rev_th = conf.get("review_threshold")
    if (
        not _is_number(conf_th)
        or not _is_number(rev_th)
        or not (0.0 < float(rev_th) <= float(conf_th) <= 1.0)
    ):
        raise ConfigurationError(
            "detection.confidence thresholds must satisfy 0 < review_threshold <= confident_threshold <= 1."
        )
    if "min_margin_over_runner_up" in conf and (
        not _is_number(conf["min_margin_over_runner_up"])
        or not (0.0 <= float(conf["min_margin_over_runner_up"]) <= 1.0)
    ):
        raise ConfigurationError(
            "detection.confidence.min_margin_over_runner_up must be a finite number in [0, 1]."
        )
    if "fallback_to_manual" in det and not isinstance(det["fallback_to_manual"], bool):
        raise ConfigurationError("detection.fallback_to_manual must be a boolean.")
    if "manual_default_inset_ratio" in det and (
        not _is_number(det["manual_default_inset_ratio"])
        or not (0.0 < float(det["manual_default_inset_ratio"]) < 0.5)
    ):
        raise ConfigurationError(
            "detection.manual_default_inset_ratio must be a finite number in (0, 0.5)."
        )

    # Transformation checks
    trans = config["transformation"]
    _validate_choice(
        trans.get("output_aspect_ratio"),
        _VALID_ASPECT_RATIOS,
        "transformation.output_aspect_ratio",
    )
    _validate_choice(
        trans.get("interpolation"),
        _VALID_INTERPOLATIONS,
        "transformation.interpolation",
    )
    if "border_mode" in trans:
        _validate_choice(
            trans.get("border_mode"),
            _VALID_BORDER_MODES,
            "transformation.border_mode",
        )

    if "min_output_dimension" in trans:
        min_out_dim = trans["min_output_dimension"]
        if not _is_int(min_out_dim) or min_out_dim < 1:
            raise ConfigurationError(
                "transformation.min_output_dimension must be a positive integer."
            )
        eff_min_out = min_out_dim
    else:
        eff_min_out = _DEFAULT_MIN_OUTPUT_DIMENSION

    if "max_output_dimension" in trans:
        max_out_dim = trans["max_output_dimension"]
        if not _is_int(max_out_dim) or max_out_dim < 1:
            raise ConfigurationError(
                "transformation.max_output_dimension must be a positive integer."
            )
        eff_max_out = max_out_dim
    else:
        eff_max_out = _DEFAULT_MAX_OUTPUT_DIMENSION

    if eff_max_out < eff_min_out:
        raise ConfigurationError(
            f"transformation.max_output_dimension ({eff_max_out}) must be >= "
            f"transformation.min_output_dimension ({eff_min_out})."
        )
    std_dims = _optional_dict(
        trans, "standard_dimensions", "transformation.standard_dimensions"
    )
    if std_dims is not None:
        for preset in std_dims:
            preset_cfg = _optional_dict(
                std_dims, preset, f"transformation.standard_dimensions.{preset}"
            )
            if preset_cfg is not None:
                for dim_key in ("width", "height"):
                    if dim_key in preset_cfg and (
                        not _is_int(preset_cfg[dim_key]) or preset_cfg[dim_key] <= 0
                    ):
                        raise ConfigurationError(
                            f"transformation.standard_dimensions.{preset}.{dim_key} must be a positive integer."
                        )

    # Enhancement checks
    enh = config["enhancement"]
    if "default_mode" in enh:
        _validate_choice(
            enh["default_mode"],
            _VALID_ENHANCEMENT_MODES,
            "enhancement.default_mode",
        )

    adap = _require_dict(enh, "adaptive_threshold", "enhancement.adaptive_threshold")
    _validate_choice(
        adap.get("block_size_mode"),
        _VALID_BLOCK_MODES,
        "enhancement.adaptive_threshold.block_size_mode",
    )
    for key in ("block_size", "min_block_size", "max_block_size"):
        val = adap.get(key)
        if not _is_int(val) or val < 3 or val % 2 == 0:
            raise ConfigurationError(
                f"enhancement.adaptive_threshold.{key} must be an odd integer >= 3."
            )
    if adap["min_block_size"] > adap["max_block_size"]:
        raise ConfigurationError(
            "enhancement.adaptive_threshold.min_block_size must be <= max_block_size."
        )
    ratio = adap.get("block_size_ratio")
    if not _is_number(ratio) or not (0.0 < float(ratio) < 1.0):
        raise ConfigurationError(
            "enhancement.adaptive_threshold.block_size_ratio must be a finite number in (0, 1)."
        )
    if "c_constant" in adap and (
        not _is_number(adap["c_constant"])
        or not (-255.0 <= float(adap["c_constant"]) <= 255.0)
    ):
        raise ConfigurationError(
            "enhancement.adaptive_threshold.c_constant must be a finite number in [-255, 255]."
        )
    if "max_value" in adap:
        adap_max = adap["max_value"]
        if not _is_int(adap_max) or not (1 <= adap_max <= 255):
            raise ConfigurationError(
                "enhancement.adaptive_threshold.max_value must be an integer in [1, 255]."
            )
    if "adaptive_method" in adap:
        _validate_choice(
            adap["adaptive_method"],
            _VALID_ADAPTIVE_METHODS,
            "enhancement.adaptive_threshold.adaptive_method",
        )
    if "threshold_type" in adap:
        _validate_choice(
            adap["threshold_type"],
            _VALID_THRESHOLD_TYPES,
            "enhancement.adaptive_threshold.threshold_type",
        )

    shadow = _require_dict(enh, "shadow_correction", "enhancement.shadow_correction")
    if "enabled_by_default" in shadow and not isinstance(shadow["enabled_by_default"], bool):
        raise ConfigurationError(
            "enhancement.shadow_correction.enabled_by_default must be a boolean."
        )
    if "dilation_kernel_size" in shadow:
        dil_k = shadow["dilation_kernel_size"]
        if not _is_int(dil_k) or dil_k < 1 or dil_k % 2 == 0:
            raise ConfigurationError(
                "enhancement.shadow_correction.dilation_kernel_size must be a positive odd integer >= 1."
            )
    shadow_k = shadow.get("median_blur_ksize")
    if not _is_int(shadow_k) or shadow_k < 3 or shadow_k % 2 == 0:
        raise ConfigurationError(
            "enhancement.shadow_correction.median_blur_ksize must be an odd integer >= 3."
        )

    otsu = _optional_dict(enh, "otsu_threshold", "enhancement.otsu_threshold")
    if otsu is not None:
        if "thresh_type" in otsu:
            _validate_choice(
                otsu["thresh_type"],
                _VALID_THRESHOLD_TYPES,
                "enhancement.otsu_threshold.thresh_type",
            )
        if "max_value" in otsu:
            otsu_max = otsu["max_value"]
            if not _is_int(otsu_max) or not (1 <= otsu_max <= 255):
                raise ConfigurationError(
                    "enhancement.otsu_threshold.max_value must be an integer in [1, 255]."
                )

    clahe = _optional_dict(enh, "clahe", "enhancement.clahe")
    if clahe is not None:
        if "clip_limit" in clahe and (
            not _is_number(clahe["clip_limit"])
            or not (0.0 < float(clahe["clip_limit"]) <= 100.0)
        ):
            raise ConfigurationError(
                "enhancement.clahe.clip_limit must be a finite number in (0, 100]."
            )
        if "tile_grid_size" in clahe:
            grid = clahe["tile_grid_size"]
            if not isinstance(grid, (list, tuple)) or len(grid) != 2:
                raise ConfigurationError(
                    "enhancement.clahe.tile_grid_size must be a 2-element [columns, rows] sequence."
                )
            for item in grid:
                if not _is_int(item) or item < 1:
                    raise ConfigurationError(
                        "enhancement.clahe.tile_grid_size entries must be integers >= 1."
                    )

    bc = _optional_dict(enh, "brightness_contrast", "enhancement.brightness_contrast")
    if bc is not None:
        if "alpha" in bc and (
            not _is_number(bc["alpha"])
            or not (0.0 < float(bc["alpha"]) <= 10.0)
        ):
            raise ConfigurationError(
                "enhancement.brightness_contrast.alpha must be a finite number in (0, 10]."
            )
        if "beta" in bc and (
            not _is_number(bc["beta"])
            or not (-255.0 <= float(bc["beta"]) <= 255.0)
        ):
            raise ConfigurationError(
                "enhancement.brightness_contrast.beta must be a finite number in [-255, 255]."
            )

    # Export checks
    exp = config["export"]
    _validate_choice(exp.get("default_format"), _VALID_EXPORT_FORMATS, "export.default_format")
    if "output_dir" in exp:
        out_dir = exp["output_dir"]
        if not isinstance(out_dir, str) or not out_dir.strip() or "\x00" in out_dir:
            raise ConfigurationError("export.output_dir must be a non-empty string.")
    if "default_filename_prefix" in exp:
        prefix = exp["default_filename_prefix"]
        if (
            not isinstance(prefix, str)
            or not prefix.strip()
            or prefix != prefix.strip()
            or prefix in {".", ".."}
            or prefix.endswith(".")
            or any(ord(ch) < 32 or ch in _FORBIDDEN_FILENAME_CHARS for ch in prefix)
        ):
            raise ConfigurationError(
                "export.default_filename_prefix must be a valid non-empty filename prefix "
                "without path separators or forbidden characters."
            )
    if not _is_int(exp.get("dpi")) or exp["dpi"] <= 0:
        raise ConfigurationError("export.dpi must be a positive integer.")

    png = _require_dict(exp, "png", "export.png")
    png_lvl = png.get("compression_level")
    if not _is_int(png_lvl) or not (0 <= png_lvl <= 9):
        raise ConfigurationError("export.png.compression_level must be an integer in [0, 9].")
    if "optimize" in png and not isinstance(png["optimize"], bool):
        raise ConfigurationError("export.png.optimize must be a boolean.")

    jpeg = _require_dict(exp, "jpeg", "export.jpeg")
    jpg_q = jpeg.get("quality")
    if not _is_int(jpg_q) or not (1 <= jpg_q <= 100):
        raise ConfigurationError("export.jpeg.quality must be an integer in [1, 100].")
    if "optimize" in jpeg and not isinstance(jpeg["optimize"], bool):
        raise ConfigurationError("export.jpeg.optimize must be a boolean.")
    if "subsampling" in jpeg:
        _validate_choice(
            jpeg["subsampling"],
            _VALID_JPEG_SUBSAMPLING,
            "export.jpeg.subsampling",
            message="export.jpeg.subsampling must be 0, 1, or 2.",
        )

    pdf = _require_dict(exp, "pdf", "export.pdf")
    _validate_choice(pdf.get("page_layout"), _VALID_ASPECT_RATIOS, "export.pdf.page_layout")
    if "fit_mode" in pdf:
        _validate_choice(pdf["fit_mode"], _VALID_PDF_FIT_MODES, "export.pdf.fit_mode")
    if not _is_int(pdf.get("resolution_dpi")) or pdf["resolution_dpi"] <= 0:
        raise ConfigurationError("export.pdf.resolution_dpi must be a positive integer.")
    if "jpeg_quality" in pdf and (not _is_int(pdf["jpeg_quality"]) or not (1 <= pdf["jpeg_quality"] <= 100)):
        raise ConfigurationError("export.pdf.jpeg_quality must be an integer in [1, 100].")
    if "max_pages" in pdf and (not _is_int(pdf["max_pages"]) or pdf["max_pages"] <= 0):
        raise ConfigurationError("export.pdf.max_pages must be a positive integer.")

    # Experiments optional nested checks
    exps = config["experiments"]
    _optional_dict(exps, "dataset_paths", "experiments.dataset_paths")

    return config


def load_config(
    config_path: Path | str | None = None, *, validate: bool = False
) -> dict[str, Any]:
    """Load and parse the project configuration YAML file.

    Args:
        config_path: Optional explicit path to the configuration file.
            If None, resolves using get_config_path().
        validate: When True, validates the loaded configuration schema and bounds.

    Returns:
        dict[str, Any]: Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file cannot be found.
        ValueError: If the configuration file is empty, malformed, or fails validation.
    """
    if config_path is None:
        target_path = get_config_path("config.yaml")
    else:
        target_path = Path(config_path).resolve()

    if not target_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at: {target_path}"
        )

    if not target_path.is_file():
        raise ValueError(
            f"Configuration path is not a regular file: {target_path}"
        )

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Failed to parse configuration YAML at {target_path}: {exc}"
        ) from exc

    if data is None:
        raise ValueError(
            f"Configuration file at {target_path} is empty."
        )

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected dictionary at root of configuration, got {type(data).__name__}."
        )

    if validate:
        validate_config(data)

    return data


def get_config_value(config: dict[str, Any], key_path: str, default: Any = None) -> Any:
    """Retrieve a nested configuration value using a dot-separated key path.

    Args:
        config: Configuration dictionary.
        key_path: Dot-separated path string (e.g., 'logging.level', 'edge_detection.canny.low_threshold').
        default: Fallback value if key is not found.

    Returns:
        Value at key_path or default if not found.
    """
    keys = key_path.split(".")
    current: Any = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current
