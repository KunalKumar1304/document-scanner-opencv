"""Enhancement section view for the Document Scanner (Phase 9, Step 4)."""

from __future__ import annotations

from collections.abc import MutableMapping
import copy
from pathlib import Path
from typing import Any

import streamlit as st

from app.components import (
    render_add_to_queue_button,
    render_image_comparison,
    render_missing_prerequisite_guard,
    render_single_export_controls,
    resolve_registered_page,
)
from app.components.export_controls import _SINGLE_EXPORT_CACHE_SUFFIX
from app.state import (
    SessionKeys,
    default_enhancement_options,
    ensure_session_state,
    format_scanner_error,
    get_config,
    get_pipeline,
    has_pending_enhancement_changes,
)
from src.enhancement import VALID_ENHANCEMENT_MODES
from src.utils.exceptions import ScannerError

_BLOCK_SIZE_MODES: tuple[str, ...] = ("dynamic", "fixed")
_ADAPTIVE_METHODS: tuple[str, ...] = (
    "ADAPTIVE_THRESH_GAUSSIAN_C",
    "ADAPTIVE_THRESH_MEAN_C",
)
_THRESHOLD_TYPES: tuple[str, ...] = ("THRESH_BINARY", "THRESH_BINARY_INV")
_BINARY_MODES: frozenset[str] = frozenset({"adaptive_gaussian", "otsu"})

_ENH_WIDGET_PREFIX = "enh_widget_"
_PREV_MODE_STATE_KEY = "_enh_last_synced_mode"
_ENH_EXPORT_PREFIX = "enh_single_export"
_SCAN_EXPORT_PREFIX = "scan_single_export"


def _select_index(options: tuple[str, ...], value: str, default: int = 0) -> int:
    """Return index of value in options, falling back safely to default."""
    return options.index(value) if value in options else default


def _sync_mode_dependent_state(
    st_map: MutableMapping[str, Any],
    pending_enh: dict[str, Any],
    mode_val: str,
) -> None:
    """Synchronize dependent enhancement options and widget state on mode change."""
    prev_mode = st_map.get(_PREV_MODE_STATE_KEY)
    mode_changed = prev_mode != mode_val
    st_map[_PREV_MODE_STATE_KEY] = mode_val

    if mode_val == "original":
        pending_enh["shadow_correction"] = False
        pending_enh["despeckle"] = False
        if mode_changed or "enh_widget_shadow_correction" in st_map:
            st_map["enh_widget_shadow_correction"] = False
        if mode_changed or "enh_widget_despeckle" in st_map:
            st_map["enh_widget_despeckle"] = False
        return

    if mode_val == "shadow_corrected":
        pending_enh["shadow_correction"] = True
        pending_enh["despeckle"] = False
        if mode_changed or "enh_widget_shadow_correction" in st_map:
            st_map["enh_widget_shadow_correction"] = True
        if mode_changed or "enh_widget_despeckle" in st_map:
            st_map["enh_widget_despeckle"] = False
        return

    if mode_val not in _BINARY_MODES:
        pending_enh["despeckle"] = False
        if mode_changed or "enh_widget_despeckle" in st_map:
            st_map["enh_widget_despeckle"] = False


def _render_synced_checkbox(
    st_map: MutableMapping[str, Any],
    *,
    label: str,
    key: str,
    default_value: bool,
    disabled: bool = False,
    help_text: str | None = None,
) -> bool:
    """Render a checkbox safely whether its widget key is already in session_state or not."""
    if key in st_map:
        return bool(st.checkbox(label, key=key, disabled=disabled, help=help_text))
    return bool(
        st.checkbox(
            label,
            value=bool(default_value),
            key=key,
            disabled=disabled,
            help=help_text,
        )
    )


def _clear_enhancement_widget_keys(st_map: MutableMapping[str, Any]) -> None:
    """Remove Enhancement page widget keys so defaults re-bind cleanly on rerun."""
    for key in [k for k in list(st_map.keys()) if isinstance(k, str) and k.startswith(_ENH_WIDGET_PREFIX)]:
        st_map.pop(key, None)
    st_map.pop(_PREV_MODE_STATE_KEY, None)


def _invalidate_single_export_caches(st_map: MutableMapping[str, Any]) -> None:
    """Clear prepared download caches in Enhancement, Scan, and Export sections."""
    st_map.pop(f"{_ENH_EXPORT_PREFIX}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)
    st_map.pop(f"{_SCAN_EXPORT_PREFIX}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)
    st_map.pop(f"export_single{_SINGLE_EXPORT_CACHE_SUFFIX}", None)


def _build_re_enhance_kwargs(
    config: dict[str, Any],
    pending_enh: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Merge UI updates over complete default enhancement options without dropping keys."""
    merged = default_enhancement_options(config)
    merged.update(copy.deepcopy(pending_enh))
    mode_val = str(merged.get("mode", "adaptive_gaussian"))
    kwargs = {k: v for k, v in merged.items() if k != "mode"}
    return mode_val, kwargs, merged


def render() -> None:
    """Render Section 5 (Enhancement): classical filter controls, comparison, and apply."""
    st_map = ensure_session_state()
    cfg = get_config(st_map)
    pipeline = get_pipeline(st_map)

    st.title("Enhancement")
    st.caption(
        "Apply classical tonal, contrast, thresholding, shadow-correction, and despeckle filters "
        "to the rectified document scan."
    )

    if pipeline.frame is None:
        render_missing_prerequisite_guard(
            message="Upload a document image first before adjusting enhancement settings.",
            target_page_key="upload",
            button_label="Go to Upload Document",
            button_key="enh_guard_upload",
            state=st_map,
        )
        return

    if (
        pipeline.last_transformation is None
        or pipeline.last_scan_result is None
        or pipeline.last_scan_result.warped_image is None
    ):
        render_missing_prerequisite_guard(
            message=(
                "No rectified scan is available yet. Run Scan Document (or Manual Adjustment) "
                "before tuning enhancement."
            ),
            target_page_key="scan",
            button_label="Go to Scan Document",
            button_key="enh_guard_scan",
            state=st_map,
        )
        manual_page = resolve_registered_page("manual_adjustment", state=st_map)
        if manual_page is not None and st.button(
            "Open Manual Adjustment",
            key="enh_guard_manual",
        ):
            st.switch_page(manual_page)
        return

    # Preserve full default dictionary schema while retaining user-edited pending values
    defaults = default_enhancement_options(cfg)
    pending_enh = st_map[SessionKeys.PENDING_ENHANCEMENT_OPTIONS]
    for key, val in defaults.items():
        pending_enh.setdefault(key, copy.deepcopy(val) if isinstance(val, list) else val)

    c_mode, c_shadow, c_despeckle = st.columns(3)
    with c_mode:
        curr_mode = str(pending_enh.get("mode", defaults["mode"]))
        mode_val = str(
            st.selectbox(
                "Enhancement Mode",
                options=list(VALID_ENHANCEMENT_MODES),
                index=_select_index(VALID_ENHANCEMENT_MODES, curr_mode),
                key="enh_widget_mode",
            )
        )
    pending_enh["mode"] = mode_val
    _sync_mode_dependent_state(st_map, pending_enh, mode_val)

    shadow_disabled = mode_val in ("original", "shadow_corrected")
    despeckle_disabled = mode_val not in _BINARY_MODES

    with c_shadow:
        st.write("")
        shadow_val = _render_synced_checkbox(
            st_map,
            label="Shadow Correction",
            key="enh_widget_shadow_correction",
            default_value=bool(pending_enh.get("shadow_correction", False)),
            disabled=shadow_disabled,
            help_text=(
                "Forced on for shadow_corrected mode and disabled for original mode."
                if shadow_disabled
                else "Normalize uneven illumination via classical morphological background division."
            ),
        )
    with c_despeckle:
        st.write("")
        despeckle_val = _render_synced_checkbox(
            st_map,
            label="Despeckle Binary Output",
            key="enh_widget_despeckle",
            default_value=bool(pending_enh.get("despeckle", False)),
            disabled=despeckle_disabled,
            help_text=(
                "Available only for binary modes (adaptive_gaussian, otsu)."
                if despeckle_disabled
                else "Remove isolated foreground specks smaller than the area threshold."
            ),
        )

    pending_enh["shadow_correction"] = (
        False if mode_val == "original" else (True if mode_val == "shadow_corrected" else bool(shadow_val))
    )
    pending_enh["despeckle"] = False if despeckle_disabled else bool(despeckle_val)

    # Mode-specific parameters
    if mode_val == "clahe":
        k1, k2, k3, k4 = st.columns(4)
        curr_grid = pending_enh.get("clahe_tile_grid_size", defaults["clahe_tile_grid_size"])
        curr_gx = int(curr_grid[0]) if isinstance(curr_grid, (list, tuple)) and len(curr_grid) == 2 else 8
        curr_gy = int(curr_grid[1]) if isinstance(curr_grid, (list, tuple)) and len(curr_grid) == 2 else 8
        with k1:
            pending_enh["clahe_clip_limit"] = float(
                st.number_input(
                    "CLAHE Clip Limit",
                    min_value=0.1,
                    max_value=100.0,
                    value=float(pending_enh.get("clahe_clip_limit", defaults["clahe_clip_limit"])),
                    step=0.5,
                    key="enh_widget_clahe_clip_limit",
                )
            )
        with k2:
            gx = int(
                st.number_input(
                    "Tile Grid Columns",
                    min_value=1,
                    max_value=64,
                    value=curr_gx,
                    step=1,
                    key="enh_widget_clahe_grid_x",
                )
            )
        with k3:
            gy = int(
                st.number_input(
                    "Tile Grid Rows",
                    min_value=1,
                    max_value=64,
                    value=curr_gy,
                    step=1,
                    key="enh_widget_clahe_grid_y",
                )
            )
        with k4:
            st.write("")
            pending_enh["preserve_color_clahe"] = bool(
                st.checkbox(
                    "Preserve Color (LAB)",
                    value=bool(pending_enh.get("preserve_color_clahe", True)),
                    key="enh_widget_preserve_color_clahe",
                )
            )
        pending_enh["clahe_tile_grid_size"] = [gx, gy]

    elif mode_val == "adaptive_gaussian":
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            bs_mode = str(
                st.selectbox(
                    "Block Size Mode",
                    options=list(_BLOCK_SIZE_MODES),
                    index=_select_index(
                        _BLOCK_SIZE_MODES,
                        str(pending_enh.get("adaptive_block_size_mode", "dynamic")),
                    ),
                    key="enh_widget_adaptive_block_size_mode",
                )
            )
            pending_enh["adaptive_block_size_mode"] = bs_mode
        with a2:
            pending_enh["adaptive_c_constant"] = float(
                st.number_input(
                    "Adaptive C Constant",
                    min_value=-255.0,
                    max_value=255.0,
                    value=float(pending_enh.get("adaptive_c_constant", defaults["adaptive_c_constant"])),
                    step=1.0,
                    key="enh_widget_adaptive_c_constant",
                )
            )
        with a3:
            pending_enh["adaptive_method"] = str(
                st.selectbox(
                    "Adaptive Method",
                    options=list(_ADAPTIVE_METHODS),
                    index=_select_index(
                        _ADAPTIVE_METHODS,
                        str(pending_enh.get("adaptive_method", defaults["adaptive_method"])),
                    ),
                    key="enh_widget_adaptive_method",
                )
            )
        with a4:
            pending_enh["adaptive_threshold_type"] = str(
                st.selectbox(
                    "Threshold Polarity",
                    options=list(_THRESHOLD_TYPES),
                    index=_select_index(
                        _THRESHOLD_TYPES,
                        str(
                            pending_enh.get(
                                "adaptive_threshold_type", defaults["adaptive_threshold_type"]
                            )
                        ),
                    ),
                    key="enh_widget_adaptive_threshold_type",
                )
            )

        if bs_mode == "fixed":
            pending_enh["adaptive_block_size"] = int(
                st.number_input(
                    "Fixed Block Size (odd ≥ 3)",
                    min_value=3,
                    max_value=201,
                    value=int(pending_enh.get("adaptive_block_size", defaults["adaptive_block_size"])),
                    step=2,
                    key="enh_widget_adaptive_block_size",
                )
            )
        else:
            d1, d2, d3 = st.columns(3)
            with d1:
                pending_enh["adaptive_block_size_ratio"] = float(
                    st.number_input(
                        "Dynamic Block Ratio",
                        min_value=0.005,
                        max_value=0.500,
                        value=float(
                            pending_enh.get(
                                "adaptive_block_size_ratio",
                                defaults["adaptive_block_size_ratio"],
                            )
                        ),
                        step=0.005,
                        format="%.3f",
                        key="enh_widget_adaptive_block_size_ratio",
                    )
                )
            with d2:
                pending_enh["adaptive_min_block_size"] = int(
                    st.number_input(
                        "Min Block Size (odd ≥ 3)",
                        min_value=3,
                        max_value=199,
                        value=int(
                            pending_enh.get(
                                "adaptive_min_block_size", defaults["adaptive_min_block_size"]
                            )
                        ),
                        step=2,
                        key="enh_widget_adaptive_min_block_size",
                    )
                )
            with d3:
                pending_enh["adaptive_max_block_size"] = int(
                    st.number_input(
                        "Max Block Size (odd ≥ 3)",
                        min_value=3,
                        max_value=301,
                        value=int(
                            pending_enh.get(
                                "adaptive_max_block_size", defaults["adaptive_max_block_size"]
                            )
                        ),
                        step=2,
                        key="enh_widget_adaptive_max_block_size",
                    )
                )

    elif mode_val == "otsu":
        pending_enh["otsu_thresh_type"] = str(
            st.selectbox(
                "Otsu Threshold Polarity",
                options=list(_THRESHOLD_TYPES),
                index=_select_index(
                    _THRESHOLD_TYPES,
                    str(pending_enh.get("otsu_thresh_type", defaults["otsu_thresh_type"])),
                ),
                key="enh_widget_otsu_thresh_type",
            )
        )

    elif mode_val == "brightness_contrast":
        b1, b2 = st.columns(2)
        with b1:
            pending_enh["brightness_alpha"] = float(
                st.slider(
                    "Contrast Multiplier (Alpha)",
                    min_value=0.1,
                    max_value=5.0,
                    value=float(pending_enh.get("brightness_alpha", defaults["brightness_alpha"])),
                    step=0.05,
                    key="enh_widget_brightness_alpha",
                )
            )
        with b2:
            pending_enh["brightness_beta"] = float(
                st.slider(
                    "Brightness Offset (Beta)",
                    min_value=-255.0,
                    max_value=255.0,
                    value=float(pending_enh.get("brightness_beta", defaults["brightness_beta"])),
                    step=1.0,
                    key="enh_widget_brightness_beta",
                )
            )

    if pending_enh["shadow_correction"]:
        s1, s2 = st.columns(2)
        with s1:
            pending_enh["dilation_kernel_size"] = int(
                st.number_input(
                    "Shadow Dilation Kernel (odd ≥ 1)",
                    min_value=1,
                    max_value=51,
                    value=int(pending_enh.get("dilation_kernel_size", defaults["dilation_kernel_size"])),
                    step=2,
                    key="enh_widget_dilation_kernel_size",
                )
            )
        with s2:
            pending_enh["median_blur_ksize"] = int(
                st.number_input(
                    "Background Median Kernel (odd ≥ 3)",
                    min_value=3,
                    max_value=101,
                    value=int(pending_enh.get("median_blur_ksize", defaults["median_blur_ksize"])),
                    step=2,
                    key="enh_widget_median_blur_ksize",
                )
            )

    if pending_enh["despeckle"]:
        pending_enh["min_speckle_area"] = int(
            st.number_input(
                "Minimum Speckle Area (px)",
                min_value=1,
                max_value=500,
                value=int(pending_enh.get("min_speckle_area", defaults["min_speckle_area"])),
                step=1,
                key="enh_widget_min_speckle_area",
            )
        )

    if has_pending_enhancement_changes(st_map):
        st.info("Enhancement settings changed — click 'Apply Enhancement' to re-process.")

    act1, act2 = st.columns([2, 1])
    with act1:
        apply_clicked = st.button(
            "Apply Enhancement",
            key="enh_apply_btn",
            type="primary",
            width="stretch",
        )
    with act2:
        reset_clicked = st.button(
            "Reset to Defaults",
            key="enh_reset_defaults_btn",
            width="stretch",
        )

    if reset_clicked:
        st_map[SessionKeys.PENDING_ENHANCEMENT_OPTIONS] = default_enhancement_options(cfg)
        _clear_enhancement_widget_keys(st_map)
        st.rerun()

    if apply_clicked:
        mode_arg, enh_kwargs, merged_pending = _build_re_enhance_kwargs(cfg, pending_enh)
        try:
            pipeline.re_enhance(mode=mode_arg, **enh_kwargs)
            st_map[SessionKeys.PENDING_ENHANCEMENT_OPTIONS] = merged_pending
            st_map[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] = copy.deepcopy(merged_pending)
            _invalidate_single_export_caches(st_map)
            st.success(f"Applied enhancement mode '{mode_arg}'.")
        except ScannerError as exc:
            st.error(format_scanner_error(exc))

    # Always read latest pipeline state after actions
    latest_scan = pipeline.last_scan_result
    latest_transform = pipeline.last_transformation
    latest_enh = pipeline.last_enhancement

    st.divider()
    if latest_transform is None or latest_scan is None:
        st.info("No rectified scan is available.")
        return

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Applied Mode", latest_enh.mode if latest_enh is not None else "None")
    with m2:
        st.metric("Rotation", f"{latest_scan.rotation_degrees}°")
    with m3:
        st.metric("Corner State", "Manual Override" if latest_scan.manual_override else "Automatic")
    with m4:
        timing_str = f"{latest_enh.timing_ms:.1f} ms" if latest_enh is not None else "—"
        st.metric("Enhancement Time", timing_str)

    if latest_enh is not None and latest_enh.parameters:
        summary_parts = [f"binary={latest_enh.is_binary}", f"shadow_corrected={latest_enh.shadow_corrected}"]
        for param_key in ("block_size", "computed_threshold", "effective_tile_grid_size", "alpha", "beta"):
            if param_key in latest_enh.parameters:
                summary_parts.append(f"{param_key}={latest_enh.parameters[param_key]}")
        despeckle_info = latest_enh.parameters.get("despeckle")
        if isinstance(despeckle_info, dict) and despeckle_info.get("enabled"):
            summary_parts.append(f"removed_specks={despeckle_info.get('removed_components', 0)}")
        st.caption("Effective parameters: " + " | ".join(summary_parts))

    right_caption = (
        f"Enhanced ({latest_enh.mode}, {latest_scan.rotation_degrees}°)"
        if latest_enh is not None
        else f"Warped Output ({latest_scan.rotation_degrees}°)"
    )
    render_image_comparison(
        latest_transform.image,
        latest_scan.final_image,
        left_caption=f"Warped Baseline ({latest_scan.rotation_degrees}°)",
        right_caption=right_caption,
    )

    exportable_scan = latest_scan if latest_scan.final_image is not None else None
    if exportable_scan is None:
        st_map.pop("_enh_last_scan_sig", None)
        st_map.pop(f"{_ENH_EXPORT_PREFIX}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)
    else:
        curr_sig = (id(exportable_scan), id(exportable_scan.final_image))
        if st_map.get("_enh_last_scan_sig") != curr_sig:
            st_map["_enh_last_scan_sig"] = curr_sig
            st_map.pop(f"{_ENH_EXPORT_PREFIX}{_SINGLE_EXPORT_CACHE_SUFFIX}", None)
    source_stem = Path(pipeline.frame.metadata.source_name).stem or "scan"

    st.subheader("Export & Queue Handoff")
    render_add_to_queue_button(
        exportable_scan,
        default_title=pipeline.frame.metadata.source_name,
        key_prefix="enh_queue",
        state=st_map,
    )
    render_single_export_controls(
        exportable_scan,
        default_stem=source_stem,
        key_prefix=_ENH_EXPORT_PREFIX,
        state=st_map,
    )

    st.divider()
    n1, n2, n3 = st.columns(3)
    scan_page = resolve_registered_page("scan", state=st_map)
    manual_page = resolve_registered_page("manual_adjustment", state=st_map)
    export_page = resolve_registered_page("export", state=st_map)
    with n1:
        if scan_page is not None and st.button(
            "Back to Scan Document", key="enh_go_scan", width="stretch"
        ):
            st.switch_page(scan_page)
    with n2:
        if manual_page is not None and st.button(
            "Manual Corner Adjustment", key="enh_go_manual", width="stretch"
        ):
            st.switch_page(manual_page)
    with n3:
        if export_page is not None and st.button(
            "Open Export & Batch Queue", key="enh_go_export", width="stretch"
        ):
            st.switch_page(export_page)


__all__ = ["render"]
