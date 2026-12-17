"""Evaluation section view for the Document Scanner (Phase 9, Step 5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from app.components import (
    render_detection_diagnostics,
    render_missing_prerequisite_guard,
    render_stage_gallery,
)
from app.state import ensure_session_state, get_config, get_pipeline
from src.utils.config import get_config_value
from src.utils.environment import inspect_environment
from src.utils.types import EnhancementResult


_ENHANCEMENT_MODE_LABELS: dict[str, str] = {
    "original": "Original (Unmodified)",
    "adaptive_gaussian": "Adaptive Gaussian Threshold",
    "otsu": "Otsu Binary Threshold",
    "clahe": "CLAHE (Local Contrast)",
    "grayscale": "Grayscale",
    "brightness_contrast": "Brightness & Contrast",
    "shadow_corrected": "Shadow Correction",
}


def _describe_threshold_polarity(thresh_name: Any) -> str:
    """Return user-readable polarity label for OpenCV binary threshold constants."""
    if thresh_name == "THRESH_BINARY":
        return "Dark foreground on light background"
    if thresh_name == "THRESH_BINARY_INV":
        return "Inverted (light foreground on dark background)"
    return str(thresh_name)


def build_enhancement_diagnostic_summary(
    enh: EnhancementResult,
    config: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Format EnhancementResult and active parameters into read-only user diagnostics."""
    params = enh.parameters if isinstance(enh.parameters, dict) else {}
    mode_key = str(enh.mode)
    mode_label = _ENHANCEMENT_MODE_LABELS.get(
        mode_key, mode_key.replace("_", " ").title()
    )

    color_space = params.get("color_space")
    out_channels = params.get("output_channels")
    if enh.is_binary:
        output_type = "Black & White (Binary)"
    elif color_space in {"LAB_L", "HSV_V"} or out_channels == 3 or (
        color_space != "GRAY"
        and out_channels != 1
        and isinstance(enh.image, np.ndarray)
        and enh.image.ndim == 3
        and enh.image.shape[2] == 3
    ):
        output_type = "Color (3-Channel)"
    else:
        output_type = "Grayscale"

    shadow_status = "Enabled" if bool(enh.shadow_corrected) else "Disabled"
    timing_text = f"{float(enh.timing_ms):.2f} ms"

    metrics: list[tuple[str, str]] = [
        ("Enhancement Method", mode_label),
        ("Output Type", output_type),
        ("Shadow Correction", shadow_status),
        ("Processing Time", timing_text),
    ]

    rows: list[dict[str, str]] = []

    if mode_key == "clahe":
        if "clip_limit" in params:
            rows.append(
                {
                    "Setting": "Contrast Clip Limit",
                    "Value": f"{float(params['clip_limit']):.1f}",
                }
            )
        grid = params.get("effective_tile_grid_size") or params.get("tile_grid_size")
        if isinstance(grid, (list, tuple)) and len(grid) == 2:
            clamped_note = " (adjusted to image size)" if params.get("tile_grid_clamped") is True else ""
            rows.append(
                {
                    "Setting": "Local Tile Grid",
                    "Value": f"{int(grid[0])} x {int(grid[1])}{clamped_note}",
                }
            )
        if "preserve_color" in params or "color_space" in params:
            if params.get("preserve_color") is True and color_space == "LAB_L":
                preserve_txt = "Enabled (CIE LAB Luminance)"
            elif params.get("preserve_color") is True:
                preserve_txt = "Enabled"
            else:
                preserve_txt = "Disabled (Grayscale)"
            rows.append({"Setting": "Colour Preservation", "Value": preserve_txt})
        if config is not None and "clip_limit" in params and isinstance(grid, (list, tuple)) and len(grid) == 2:
            cfg_clip = float(get_config_value(config, "enhancement.clahe.clip_limit", 2.0))
            cfg_grid = get_config_value(config, "enhancement.clahe.tile_grid_size", [8, 8])
            is_default = (
                abs(float(params["clip_limit"]) - cfg_clip) <= 1e-6
                and [int(grid[0]), int(grid[1])] == [int(cfg_grid[0]), int(cfg_grid[1])]
            )
            rows.append(
                {
                    "Setting": "Configuration",
                    "Value": "Default CLAHE settings" if is_default else "Custom CLAHE settings",
                }
            )

    elif mode_key == "adaptive_gaussian":
        if "adaptive_method" in params:
            method_name = (
                "Gaussian Weighted"
                if params["adaptive_method"] == "ADAPTIVE_THRESH_GAUSSIAN_C"
                else "Mean Weighted"
                if params["adaptive_method"] == "ADAPTIVE_THRESH_MEAN_C"
                else str(params["adaptive_method"])
            )
            rows.append({"Setting": "Threshold Method", "Value": method_name})
        if "block_size" in params:
            bs_mode = params.get("block_size_mode")
            mode_suffix = f" ({str(bs_mode).capitalize()})" if bs_mode is not None else ""
            rows.append({"Setting": "Block Size", "Value": f"{int(params['block_size'])} px{mode_suffix}"})
        if "c_constant" in params:
            rows.append({"Setting": "Threshold Offset", "Value": f"{float(params['c_constant']):g}"})
        if "threshold_type" in params:
            rows.append(
                {
                    "Setting": "Polarity",
                    "Value": _describe_threshold_polarity(params["threshold_type"]),
                }
            )

    elif mode_key == "otsu":
        if "computed_threshold" in params:
            rows.append(
                {
                    "Setting": "Computed Threshold",
                    "Value": f"{float(params['computed_threshold']):.1f}",
                }
            )
        if "thresh_type" in params:
            rows.append(
                {
                    "Setting": "Polarity",
                    "Value": _describe_threshold_polarity(params["thresh_type"]),
                }
            )

    elif mode_key == "brightness_contrast":
        if "alpha" in params:
            alpha_val = float(params["alpha"])
            note = " (Neutral)" if abs(alpha_val - 1.0) <= 1e-6 else ""
            rows.append({"Setting": "Contrast Multiplier", "Value": f"{alpha_val:.2f}{note}"})
        if "beta" in params:
            beta_val = float(params["beta"])
            note = " (Neutral)" if abs(beta_val) <= 1e-6 else ""
            rows.append({"Setting": "Brightness Offset", "Value": f"{beta_val:+.1f}{note}"})

    elif mode_key in {"original", "grayscale"}:
        if "input_channels" in params and "output_channels" in params:
            rows.append(
                {
                    "Setting": "Channel Mapping",
                    "Value": f"{int(params['input_channels'])} -> {int(params['output_channels'])} channel(s)",
                }
            )

    shadow_source: dict[str, Any] | None = None
    if mode_key == "shadow_corrected":
        shadow_source = params
    elif isinstance(params.get("shadow_correction"), dict) and params["shadow_correction"].get("enabled") is True:
        shadow_source = params["shadow_correction"]

    if shadow_source is not None:
        if "dilation_kernel_size" in shadow_source:
            rows.append(
                {
                    "Setting": "Background Kernel Size",
                    "Value": f"{int(shadow_source['dilation_kernel_size'])} px",
                }
            )
        if "median_blur_ksize" in shadow_source:
            rows.append(
                {
                    "Setting": "Illumination Smoothing",
                    "Value": f"{int(shadow_source['median_blur_ksize'])} px",
                }
            )
        if "color_space" in shadow_source:
            sc_cs = (
                "HSV Value (Colour Preserved)"
                if shadow_source["color_space"] == "HSV_V"
                else "Grayscale"
                if shadow_source["color_space"] == "GRAY"
                else str(shadow_source["color_space"])
            )
            rows.append({"Setting": "Shadow Colour Handling", "Value": sc_cs})

    desp = params.get("despeckle")
    if isinstance(desp, dict) and "enabled" in desp:
        if desp.get("enabled") is True:
            min_area = desp.get("min_speckle_area")
            removed = desp.get("removed_components")
            if min_area is not None and removed is not None:
                desp_txt = f"Enabled (removed {int(removed)} speckles < {int(min_area)} px)"
            elif removed is not None:
                desp_txt = f"Enabled (removed {int(removed)} speckles)"
            else:
                desp_txt = "Enabled"
        else:
            desp_txt = "Disabled"
        rows.append({"Setting": "Noise Cleanup (Despeckle)", "Value": desp_txt})

    return metrics, rows


def _render_environment_and_config_section(config: dict) -> None:
    """Render read-only runtime dependency status and key configured CV thresholds."""
    st.subheader("Environment & Configured Thresholds")
    env = inspect_environment()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Python", str(env.get("python_version", "unknown")))
    with c2:
        st.metric("Max Dimension", f"{get_config_value(config, 'preprocessing.max_dimension', 1080)} px")
    with c3:
        st.metric(
            "Confidence Threshold",
            f"{float(get_config_value(config, 'detection.confidence.confident_threshold', 0.60)):.2f}",
        )
    with c4:
        st.metric(
            "Default Enhancement",
            str(get_config_value(config, "enhancement.default_mode", "adaptive_gaussian")),
        )

    pkg_rows = [
        {
            "Package": info.get("distribution", name),
            "Installed": "Yes" if info.get("installed") else "No",
            "Version": info.get("version") or "—",
        }
        for name, info in env.get("packages", {}).items()
    ]
    if pkg_rows:
        st.dataframe(pkg_rows, width="stretch", hide_index=True)


def render() -> None:
    """Render Section 8 (Evaluation): read-only pipeline timings, geometry, and visual diagnostics."""
    st_map = ensure_session_state()
    cfg = get_config(st_map)
    pipeline = get_pipeline(st_map)

    st.title("Evaluation")
    st.caption(
        "Read-only diagnostics over pipeline stage timings, candidate scoring, "
        "homography accuracy, enhancement parameters, and environment readiness."
    )

    frame = pipeline.frame
    if frame is None:
        render_missing_prerequisite_guard(
            message="Upload and process a document image to inspect per-stage evaluation metrics.",
            target_page_key="upload",
            button_label="Go to Upload Document",
            button_key="eval_guard_upload",
            state=st_map,
        )
        st.divider()
        _render_environment_and_config_section(cfg)
        return

    det = pipeline.current_detection
    init_det = pipeline.initial_detection
    transform = pipeline.last_transformation
    enh = pipeline.last_enhancement
    scan_res = pipeline.last_scan_result
    artifacts = pipeline.last_artifacts

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Detection Confidence",
            f"{det.confidence:.3f}" if det is not None else "Not run",
        )
    with k2:
        st.metric(
            "Reprojection Error",
            f"{transform.reprojection_error_px:.4f} px" if transform is not None else "Not warped",
        )
    with k3:
        st.metric(
            "Total Scan Time",
            f"{scan_res.total_timing_ms:.1f} ms" if scan_res is not None else "—",
        )
    with k4:
        st.metric(
            "Enhancement Mode",
            enh.mode if enh is not None else "None",
        )

    # 1. Stage timing breakdown
    st.divider()
    st.subheader("Stage Timing Breakdown")
    timings_map: dict[str, float] = {}
    if artifacts is not None and artifacts.stage_timings_ms:
        timings_map.update(
            {str(k): float(v) for k, v in artifacts.stage_timings_ms.items()}
        )
    elif det is not None and det.timing_ms:
        timings_map.update({str(k): float(v) for k, v in det.timing_ms.items()})

    if timings_map:
        timing_rows = [
            {"Stage": stage, "Duration (ms)": round(ms, 2)}
            for stage, ms in timings_map.items()
        ]
        t_left, t_right = st.columns(2)
        with t_left:
            st.dataframe(timing_rows, width="stretch", hide_index=True)
        with t_right:
            chart_data = {
                stage: ms
                for stage, ms in timings_map.items()
                if stage != "scanner_total"
            } or timings_map
            st.bar_chart(chart_data)
    else:
        st.info("No stage timing metrics recorded yet.")

    # 2. Detection quality & manual corner delta
    st.divider()
    st.subheader("Detection & Candidate Scoring Diagnostics")
    render_detection_diagnostics(
        det,
        working_bgr=frame.working_bgr,
        manual_override=pipeline.manual_override,
    )

    if (
        pipeline.manual_override
        and init_det is not None
        and init_det.corners_working is not None
        and det is not None
        and det.corners_working is not None
    ):
        st.markdown("**Manual vs. Initial Automatic Corner Displacement**")
        init_work = np.asarray(init_det.corners_working, dtype=np.float64)
        curr_work = np.asarray(det.corners_working, dtype=np.float64)
        work_deltas = np.linalg.norm(curr_work - init_work, axis=1)

        has_full = (
            init_det.corners_full_res is not None and det.corners_full_res is not None
        )
        full_deltas = (
            np.linalg.norm(
                np.asarray(det.corners_full_res, dtype=np.float64)
                - np.asarray(init_det.corners_full_res, dtype=np.float64),
                axis=1,
            )
            if has_full
            else None
        )

        st.caption(
            f"Mean working displacement: {float(np.mean(work_deltas)):.2f} px | "
            f"Max working displacement: {float(np.max(work_deltas)):.2f} px"
            + (
                f" | Max full-res displacement: {float(np.max(full_deltas)):.2f} px"
                if full_deltas is not None
                else ""
            )
        )
        delta_rows = []
        for idx in range(4):
            row = {
                "Point": f"P{idx}",
                "Working Shift (px)": round(float(work_deltas[idx]), 2),
            }
            if full_deltas is not None:
                row["Full-Res Shift (px)"] = round(float(full_deltas[idx]), 2)
            delta_rows.append(row)
        st.dataframe(delta_rows, width="stretch", hide_index=True)

    # 3. Homography & output geometry quality
    st.divider()
    st.subheader("Homography & Output Geometry")
    if transform is None:
        st.info("Perspective rectification has not been executed yet; run Scan or Manual Adjustment.")
    else:
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.metric("Output Size", f"{transform.output_size[0]} x {transform.output_size[1]} px")
        with g2:
            st.metric("Cond. Number (Norm.)", f"{transform.normalized_condition_number:.2f}")
        with g3:
            st.metric("Min Denom. Ratio", f"{transform.min_denominator_ratio:.4f}")
        with g4:
            st.metric("Transform Time", f"{transform.timing_ms:.2f} ms")

        st.caption(
            f"Pre-rotation size: {transform.pre_rotation_size[0]} x {transform.pre_rotation_size[1]} px | "
            f"Rotation: {transform.rotation_degrees}° | Orientation: {transform.output_orientation} "
            f"(policy={transform.orientation_policy}, coord_mode={transform.coordinate_mode})"
        )
        if transform.notes:
            for note in transform.notes:
                st.write(f"- {note}")

    # 4. Enhancement diagnostics
    st.divider()
    st.subheader("Enhancement Diagnostics")
    if enh is None:
        st.info("No enhancement result recorded for the current scan.")
    else:
        enh_metrics, enh_rows = build_enhancement_diagnostic_summary(enh, cfg)
        e_cols = st.columns(len(enh_metrics))
        for col, (label, val) in zip(e_cols, enh_metrics):
            with col:
                st.metric(label, val)

        if enh_rows:
            st.dataframe(enh_rows, width="stretch", hide_index=True)

        if enh.parameters:
            with st.expander("Technical Enhancement Parameters (JSON)", expanded=False):
                st.json(enh.parameters)

    # 5. Stage visual gallery
    st.divider()
    st.subheader("Intermediate CV Stage Gallery")
    render_stage_gallery(artifacts)

    # 6. Environment & threshold config
    st.divider()
    _render_environment_and_config_section(cfg)


__all__ = ["build_enhancement_diagnostic_summary", "render"]
