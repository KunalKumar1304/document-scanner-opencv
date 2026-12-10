"""Evaluation section view for the Document Scanner (Phase 9, Step 5)."""

from __future__ import annotations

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
        st.caption(
            f"Mode: `{enh.mode}` | Binary: `{enh.is_binary}` | "
            f"Shadow corrected: `{enh.shadow_corrected}` | Timing: `{enh.timing_ms:.2f} ms`"
        )
        if enh.parameters:
            st.json(enh.parameters)

    # 5. Stage visual gallery
    st.divider()
    st.subheader("Intermediate CV Stage Gallery")
    render_stage_gallery(artifacts)

    # 6. Environment & threshold config
    st.divider()
    _render_environment_and_config_section(cfg)


__all__ = ["render"]
