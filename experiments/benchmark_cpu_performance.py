"""Reproducible CPU performance & memory benchmarking suite (Phase 12.4 — Step 1).

Measures wall-clock latency (``time.perf_counter()``), internal pipeline stage
timings (``PipelineArtifacts.stage_timings_ms``), and Windows process memory
(``PROCESS_MEMORY_COUNTERS_EX`` via stdlib ``ctypes`` plus ``tracemalloc``)
across representative classical computer-vision workloads ``W01-W12`` without
modifying production source code or frozen Phase 11 artifacts.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import gc
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.enhancement.postprocess import enhance_document  # noqa: E402
from src.export.image_export import export_image, export_image_bytes  # noqa: E402
from src.export.manager import DocumentExportManager  # noqa: E402
from src.export.pdf_export import export_pdf, export_pdf_bytes  # noqa: E402
from src.preprocessing.loader import load_image  # noqa: E402
from src.scanner.pipeline import (  # noqa: E402
    DocumentScannerPipeline,
    validate_manual_corners,
)
from src.transformation.perspective import warp_from_detection, warp_perspective  # noqa: E402
from src.utils.config import get_config_value, load_config  # noqa: E402
from src.utils.environment import inspect_environment  # noqa: E402
from src.utils.types import DetectionResult, PipelineArtifacts  # noqa: E402

SCHEMA_VERSION: str = "1.0.0"
BENCHMARK_PHASE: str = "12.4-step1"
DEFAULT_OUTPUT_DIR: Path = _PROJECT_ROOT / "results" / "benchmarks" / "phase12_4"
DEFAULT_MANIFEST_PATH: Path = _PROJECT_ROOT / "results" / "metrics" / "personal_dataset_manifest.json"
DEFAULT_PHOTOS_DIR: Path = _PROJECT_ROOT / "data" / "raw" / "personal_photos"

DEFAULT_WARMUP_RUNS: int = 2
DEFAULT_MEASURED_RUNS: int = 10
DEFAULT_HEAVY_MEASURED_RUNS: int = 5
BYTES_PER_MIB: float = 1024.0 * 1024.0

W09_ENHANCEMENT_VARIANTS: tuple[dict[str, Any], ...] = (
    {"variant_id": "original", "mode": "original", "kwargs": {}},
    {"variant_id": "grayscale", "mode": "grayscale", "kwargs": {}},
    {"variant_id": "clahe", "mode": "clahe", "kwargs": {"preserve_color_clahe": True}},
    {"variant_id": "adaptive_gaussian", "mode": "adaptive_gaussian", "kwargs": {"despeckle": False}},
    {"variant_id": "otsu", "mode": "otsu", "kwargs": {"despeckle": False}},
    {
        "variant_id": "brightness_contrast",
        "mode": "brightness_contrast",
        "kwargs": {"brightness_alpha": 1.15, "brightness_beta": 10.0},
    },
    {"variant_id": "shadow_corrected", "mode": "shadow_corrected", "kwargs": {}},
    {
        "variant_id": "adaptive_gaussian_despeckle",
        "mode": "adaptive_gaussian",
        "kwargs": {"despeckle": True},
    },
    {"variant_id": "otsu_despeckle", "mode": "otsu", "kwargs": {"despeckle": True}},
    {
        "variant_id": "adaptive_gaussian_shadow",
        "mode": "adaptive_gaussian",
        "kwargs": {"shadow_correction": True, "despeckle": False},
    },
    {
        "variant_id": "otsu_shadow",
        "mode": "otsu",
        "kwargs": {"shadow_correction": True, "despeckle": False},
    },
    {
        "variant_id": "clahe_shadow",
        "mode": "clahe",
        "kwargs": {"preserve_color_clahe": True, "shadow_correction": True},
    },
)


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    """Win32 ``PROCESS_MEMORY_COUNTERS_EX`` struct for ``GetProcessMemoryInfo``."""

    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_process_memory_counters() -> dict[str, int]:
    """Query current process WorkingSetSize, PeakWorkingSetSize, and PrivateUsage (bytes)."""
    if sys.platform != "win32":
        raise RuntimeError(
            f"Windows PROCESS_MEMORY_COUNTERS_EX requires win32, got {sys.platform!r}."
        )
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    proc_handle = kernel32.GetCurrentProcess()

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_mem_info = psapi.GetProcessMemoryInfo
    get_mem_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    get_mem_info.restype = wintypes.BOOL

    ok = get_mem_info(proc_handle, ctypes.byref(counters), counters.cb)
    if not ok:
        err = ctypes.get_last_error()
        raise OSError(err, f"GetProcessMemoryInfo failed with Win32 error {err}.")

    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
        "private_usage_bytes": int(counters.PrivateUsage),
    }


def compute_memory_deltas(
    baseline: Mapping[str, int],
    post: Mapping[str, int],
    *,
    python_current_delta_bytes: int,
    python_peak_bytes: int,
) -> dict[str, float]:
    """Compute clearly separated resident working-set, current private-usage, and tracemalloc metrics."""
    inc_peak_ws = max(0, int(post["peak_working_set_bytes"]) - int(baseline["peak_working_set_bytes"]))
    ws_delta = int(post["working_set_bytes"]) - int(baseline["working_set_bytes"])
    priv_delta = int(post["private_usage_bytes"]) - int(baseline["private_usage_bytes"])
    return {
        "incremental_peak_working_set_mb": float(inc_peak_ws) / BYTES_PER_MIB,
        "working_set_delta_mb": float(ws_delta) / BYTES_PER_MIB,
        "private_usage_delta_mb": float(priv_delta) / BYTES_PER_MIB,
        "baseline_working_set_mb": float(baseline["working_set_bytes"]) / BYTES_PER_MIB,
        "baseline_peak_working_set_mb": float(baseline["peak_working_set_bytes"]) / BYTES_PER_MIB,
        "baseline_private_usage_mb": float(baseline["private_usage_bytes"]) / BYTES_PER_MIB,
        "post_working_set_mb": float(post["working_set_bytes"]) / BYTES_PER_MIB,
        "post_peak_working_set_mb": float(post["peak_working_set_bytes"]) / BYTES_PER_MIB,
        "post_private_usage_mb": float(post["private_usage_bytes"]) / BYTES_PER_MIB,
        "python_traced_current_delta_mb": float(python_current_delta_bytes) / BYTES_PER_MIB,
        "python_traced_peak_mb": float(python_peak_bytes) / BYTES_PER_MIB,
    }


def summarize_measurements(
    values: Sequence[float | None],
    *,
    failed_count: int = 0,
    megapixels: float | None = None,
) -> dict[str, float | int | None]:
    """Summarize successful numeric timings using linear percentiles and strict N=1 null rules."""
    valid = [
        float(v)
        for v in values
        if v is not None and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    n = len(valid)
    if n == 0:
        return {
            "count": 0,
            "failed_count": int(failed_count),
            "median_ms": None,
            "mean_ms": None,
            "std_ms": None,
            "iqr_ms": None,
            "cv_pct": None,
            "min_ms": None,
            "max_ms": None,
            "p95_ms": None,
            "median_ms_per_mp": None,
        }

    arr = np.asarray(valid, dtype=np.float64)
    median_ms = float(np.median(arr))
    mean_ms = float(np.mean(arr))
    min_ms = float(np.min(arr))
    max_ms = float(np.max(arr))
    p95_ms = float(np.percentile(arr, 95.0, method="linear"))

    if n == 1:
        std_ms: float | None = None
        iqr_ms: float | None = None
        cv_pct: float | None = None
    else:
        std_ms = float(np.std(arr, ddof=1))
        q25, q75 = np.percentile(arr, [25.0, 75.0], method="linear")
        iqr_ms = float(q75 - q25)
        cv_pct = (100.0 * std_ms / mean_ms) if mean_ms > 0.0 else None

    median_ms_per_mp = (
        float(median_ms / float(megapixels))
        if (megapixels is not None and float(megapixels) > 0.0)
        else None
    )

    return {
        "count": n,
        "failed_count": int(failed_count),
        "median_ms": median_ms,
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "iqr_ms": iqr_ms,
        "cv_pct": cv_pct,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "p95_ms": p95_ms,
        "median_ms_per_mp": median_ms_per_mp,
    }


def _scale_dim(dim: int, scale: float) -> int:
    """Scale synthetic image dimension safely above min_image_dimension=64 when requested."""
    return max(64, int(round(float(dim) * float(scale))))


def make_synthetic_document_bgr(
    width: int,
    height: int,
    *,
    placement: str = "center",
    tilt_deg: float = 0.0,
    boundary_touch: bool = False,
    clipped: bool = False,
) -> np.ndarray:
    """Generate a deterministic synthetic uint8 BGR document scene on a dark background."""
    w, h = int(width), int(height)
    img = np.full((h, w, 3), 24, dtype=np.uint8)

    # Deterministic subtle background texture
    xs = np.linspace(0, 12, w, dtype=np.uint8)[None, :]
    img[:, :, 0] = np.clip(22 + (xs % 7), 0, 255).astype(np.uint8)

    if clipped:
        # Low-contrast, edge-clipped noisy band designed to challenge contour extraction
        cv2.rectangle(img, (-int(0.08 * w), int(0.18 * h)), (int(0.65 * w), h + int(0.05 * h)), (58, 58, 60), -1)
        return np.ascontiguousarray(img, dtype=np.uint8)

    if placement == "bottom_right":
        cx, cy = 0.72 * w, 0.70 * h
        doc_w, doc_h = 0.42 * w, 0.46 * h
    elif boundary_touch:
        cx, cy = 0.56 * w, 0.49 * h
        doc_w, doc_h = 0.875 * w, 0.78 * h
    else:
        cx, cy = 0.50 * w, 0.50 * h
        doc_w, doc_h = 0.66 * w, 0.72 * h

    half_w, half_h = 0.5 * doc_w, 0.5 * doc_h
    base_pts = np.array(
        [
            [-half_w * 0.96, -half_h],
            [half_w * 0.98, -half_h * 0.94],
            [half_w, half_h],
            [-half_w, half_h * 0.97],
        ],
        dtype=np.float64,
    )
    rad = math.radians(tilt_deg)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float64)
    poly = base_pts @ rot.T + np.array([cx, cy], dtype=np.float64)
    if boundary_touch:
        poly[:, 0] = np.clip(poly[:, 0], 0.0, float(w - 1))
        poly[:, 1] = np.clip(poly[:, 1], 1.0, float(h - 2))
        poly[1, 0] = float(w - 1)
        poly[2, 0] = float(w - 1)
        poly[0, 1] = 1.0
        poly[1, 1] = 1.0
    else:
        poly[:, 0] = np.clip(poly[:, 0], 8.0, float(w - 9))
        poly[:, 1] = np.clip(poly[:, 1], 8.0, float(h - 9))

    pts_i32 = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(img, [pts_i32], (238, 236, 232))

    # Draw simulated dark text lines inside the paper quadrilateral
    min_x, min_y = int(np.min(poly[:, 0])) + max(10, w // 40), int(np.min(poly[:, 1])) + max(12, h // 30)
    max_x, max_y = int(np.max(poly[:, 0])) - max(10, w // 40), int(np.max(poly[:, 1])) - max(12, h // 30)
    step_y = max(14, h // 22)
    thickness = max(2, min(w, h) // 260)
    if max_x > min_x + 10 and max_y > min_y + 10:
        for y_line in range(min_y, max_y, step_y):
            cv2.line(img, (min_x, y_line), (max_x, y_line), (35, 38, 42), thickness=thickness)

    return np.ascontiguousarray(img, dtype=np.uint8)


def make_exif_jpeg_bytes(width: int = 3000, height: int = 2000, *, orientation_tag: int = 6) -> bytes:
    """Create a deterministic JPEG payload carrying an EXIF Orientation tag (default 6)."""
    bgr = make_synthetic_document_bgr(width, height, tilt_deg=4.0)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb, mode="RGB")
    try:
        exif = pil_img.getexif()
        exif[274] = int(orientation_tag)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90, exif=exif.tobytes())
        return buf.getvalue()
    finally:
        pil_img.close()


def extract_w08_fallback_flags(
    det_res: DetectionResult | None,
    artifacts: PipelineArtifacts | None,
    *,
    exc: Exception | None = None,
) -> dict[str, Any]:
    """Observe W08 fallback execution status from DetectionResult and PipelineArtifacts."""
    if exc is not None:
        return {
            "hough_fallback_executed": False,
            "detection_succeeded": False,
            "manual_review_requested": True,
            "fallback_quad_used": False,
            "detection_status": "exception",
            "selected_source": None,
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "intended_scenario_exercised": False,
            "scenario_status": "not_exercised",
        }

    stage_map = artifacts.stage_timings_ms if artifacts is not None else {}
    reasons = list(det_res.reasons) if det_res is not None else []
    hough_exec = bool(
        ("hough" in stage_map and stage_map["hough"] is not None)
        or any(str(r).startswith("hough_fallback executed") for r in reasons)
    )
    det_success = bool(det_res.success) if det_res is not None else False
    manual_review = bool(det_res.needs_manual_review) if det_res is not None else True
    fallback_used = bool(det_res.fallback_used) if det_res is not None else False
    selected_source = (
        str(det_res.selected_candidate.source)
        if (det_res is not None and det_res.selected_candidate is not None)
        else None
    )

    if det_success:
        status = "valid_success"
    elif fallback_used:
        status = "fallback_inset"
    else:
        status = "failed_no_fallback"

    exercised = bool(hough_exec or fallback_used)
    return {
        "hough_fallback_executed": hough_exec,
        "detection_succeeded": det_success,
        "manual_review_requested": manual_review,
        "fallback_quad_used": fallback_used,
        "detection_status": status,
        "selected_source": selected_source,
        "exception_type": None,
        "exception_message": None,
        "intended_scenario_exercised": exercised,
        "scenario_status": "exercised" if exercised else "not_exercised",
    }


def select_w12_representative_samples(
    records: Sequence[Mapping[str, Any]],
    *,
    max_samples: int = 6,
) -> list[dict[str, Any]]:
    """Deterministically select up to 6 diverse samples from the frozen manifest."""
    ordered = sorted(records, key=lambda rec: str(rec.get("sample_id", "")))
    if not ordered:
        return []

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _pick(predicate: Callable[[Mapping[str, Any]], bool]) -> None:
        if len(selected) >= max_samples:
            return
        for rec in ordered:
            sid = str(rec.get("sample_id", ""))
            if sid and sid not in seen_ids and predicate(rec):
                seen_ids.add(sid)
                selected.append(dict(rec))
                return

    # Cover EXIF=6, EXIF=1, center, off-center, cluttered, boundary-touching, and clipped
    _pick(lambda r: int(r.get("exif_tag", 1)) == 6 and r.get("position_category") == "center" and not r.get("is_clipped"))
    _pick(lambda r: int(r.get("exif_tag", 1)) == 1 and r.get("position_category") == "center" and not r.get("is_clipped"))
    _pick(lambda r: r.get("position_category") in {"left", "right", "other_off_center"} and not r.get("is_clipped"))
    _pick(lambda r: r.get("background_type") == "cluttered" and not r.get("is_clipped"))
    _pick(lambda r: bool(r.get("is_clipped")))
    _pick(lambda r: bool(r.get("touches_boundary")) and not r.get("is_clipped"))
    _pick(lambda r: int(r.get("exif_tag", 1)) == 1 and not r.get("is_clipped"))

    for rec in ordered:
        if len(selected) >= max_samples:
            break
        sid = str(rec.get("sample_id", ""))
        if sid and sid not in seen_ids:
            seen_ids.add(sid)
            selected.append(dict(rec))

    return selected[:max_samples]


def _extract_stage_map(artifacts: PipelineArtifacts) -> dict[str, float | None]:
    """Extract stage timings preserving unexecuted stages as None."""
    keys = (
        "preprocessing",
        "sobel",
        "canny",
        "morphology",
        "contours",
        "hough",
        "detection_candidates",
        "scoring",
        "detection",
        "transformation",
        "enhancement",
        "scanner_total",
        "export",
    )
    out: dict[str, float | None] = {}
    for k in keys:
        val = artifacts.stage_timings_ms.get(k)
        out[k] = float(val) if (val is not None and math.isfinite(float(val))) else None
    return out


def _run_repeated(
    fn: Callable[[int], dict[str, Any]],
    *,
    warmup_runs: int,
    measured_runs: int,
) -> list[dict[str, Any]]:
    """Execute warm-up + measured iterations with GC collected outside timed brackets."""
    for w_idx in range(max(0, int(warmup_runs))):
        try:
            fn(-(w_idx + 1))
        except Exception:
            pass
        gc.collect()

    records: list[dict[str, Any]] = []
    for run_idx in range(max(1, int(measured_runs))):
        gc.collect()
        rec = fn(run_idx)
        rec["run_index"] = run_idx
        records.append(rec)
    return records


def _summarize_run_records(
    runs: Sequence[Mapping[str, Any]],
    *,
    megapixels: float | None = None,
) -> dict[str, Any]:
    """Aggregate wall_ms and stage_timings_ms over successful runs only."""
    ok_runs = [r for r in runs if r.get("success", False)]
    failed_count = len(runs) - len(ok_runs)

    wall_summary = summarize_measurements(
        [r.get("wall_ms") for r in ok_runs],
        failed_count=failed_count,
        megapixels=megapixels,
    )
    stage_summaries: dict[str, Any] = {}
    all_stage_keys: set[str] = set()
    for r in ok_runs:
        all_stage_keys.update((r.get("stage_timings_ms") or {}).keys())
    for sk in sorted(all_stage_keys):
        stage_summaries[sk] = summarize_measurements(
            [(r.get("stage_timings_ms") or {}).get(sk) for r in ok_runs],
            failed_count=failed_count,
            megapixels=megapixels,
        )

    extra_numeric_keys: set[str] = set()
    for r in ok_runs:
        for k, v in (r.get("extra_timings_ms") or {}).items():
            if v is not None:
                extra_numeric_keys.add(k)
    extra_summaries = {
        ek: summarize_measurements(
            [(r.get("extra_timings_ms") or {}).get(ek) for r in ok_runs],
            failed_count=failed_count,
            megapixels=megapixels,
        )
        for ek in sorted(extra_numeric_keys)
    }

    return {
        "wall_ms": wall_summary,
        "stages_ms": stage_summaries,
        "extra_ms": extra_summaries,
    }


def run_w06c_rotation_benchmark(
    cfg: dict[str, Any],
    *,
    source_bgr: np.ndarray,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    """Run W06-C with a fresh 0-degree prepared+scanned pipeline before EVERY repetition & variant."""
    variants_out: dict[str, Any] = {}
    h, w = int(source_bgr.shape[0]), int(source_bgr.shape[1])
    mp = (w * h) / 1e6

    for enhance_flag in (False, True):
        variant_key = f"rotate_90_enhance_{str(enhance_flag).lower()}"

        def _one_rot(_idx: int, *, eff_enh: bool = enhance_flag) -> dict[str, Any]:
            # Setup outside timed interval: fresh 0-deg scanned pipeline every time
            pipe = DocumentScannerPipeline(cfg)
            pipe.prepare(source_bgr)
            pipe.scan(enhance=True, allow_fallback_quad=True)
            assert pipe.rotation_degrees == 0
            rot_art = PipelineArtifacts()
            try:
                t0 = time.perf_counter()
                res = pipe.rotate(90, relative=False, enhance=eff_enh, artifacts=rot_art)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "success": True,
                    "enhance": eff_enh,
                    "rotation_degrees": int(res.rotation_degrees),
                    "wall_ms": wall_ms,
                    "stage_timings_ms": _extract_stage_map(rot_art),
                    "extra_timings_ms": {
                        "rotation_wall_ms": wall_ms,
                        "cached_base_transformation_ms": (
                            float(pipe.last_transformation.timing_ms)
                            if pipe.last_transformation is not None
                            else None
                        ),
                    },
                }
            except Exception as exc:
                return {
                    "success": False,
                    "enhance": eff_enh,
                    "wall_ms": None,
                    "stage_timings_ms": {},
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }

        runs = _run_repeated(_one_rot, warmup_runs=warmup_runs, measured_runs=measured_runs)
        variants_out[variant_key] = {
            "enhance": enhance_flag,
            "raw_runs": runs,
            "summary": _summarize_run_records(runs, megapixels=mp),
        }

    return {
        "workload_id": "W06-C_post_rotate",
        "dimensions": [w, h],
        "megapixels": mp,
        "variants": variants_out,
    }


def run_w09_enhancement_sweep(
    cfg: dict[str, Any],
    *,
    baseline_warped_bgr: np.ndarray,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    """Benchmark all enhancement variants starting from ONE immutable baseline warped image."""
    baseline_warped_bgr.setflags(write=False)
    h, w = int(baseline_warped_bgr.shape[0]), int(baseline_warped_bgr.shape[1])
    mp = (w * h) / 1e6
    variants_out: dict[str, Any] = {}

    for spec in W09_ENHANCEMENT_VARIANTS:
        vid = str(spec["variant_id"])
        mode = str(spec["mode"])
        kwargs = dict(spec["kwargs"])

        def _one_enh(_idx: int, *, m: str = mode, kw: dict[str, Any] = kwargs) -> dict[str, Any]:
            art = PipelineArtifacts()
            try:
                t0 = time.perf_counter()
                enh_res = enhance_document(baseline_warped_bgr, mode=m, config=cfg, artifacts=art, **kw)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "success": True,
                    "mode": enh_res.mode,
                    "parameters": dict(enh_res.parameters),
                    "is_binary": bool(enh_res.is_binary),
                    "shadow_corrected": bool(enh_res.shadow_corrected),
                    "wall_ms": wall_ms,
                    "stage_timings_ms": _extract_stage_map(art),
                    "extra_timings_ms": {"enhancement_result_ms": float(enh_res.timing_ms)},
                }
            except Exception as exc:
                return {
                    "success": False,
                    "mode": m,
                    "parameters": dict(kw),
                    "wall_ms": None,
                    "stage_timings_ms": {},
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }

        runs = _run_repeated(_one_enh, warmup_runs=warmup_runs, measured_runs=measured_runs)
        variants_out[vid] = {
            "mode": mode,
            "requested_kwargs": dict(kwargs),
            "raw_runs": runs,
            "summary": _summarize_run_records(runs, megapixels=mp),
        }

    return {
        "workload_id": "W09_enhancement_sweep",
        "dimensions": [w, h],
        "megapixels": mp,
        "input_readonly": not baseline_warped_bgr.flags.writeable,
        "variants": variants_out,
    }


def run_w11_export_suite(
    cfg: dict[str, Any],
    *,
    source_bgr: np.ndarray,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    """Benchmark in-memory export encoding vs. controlled temporary disk-export publishing."""
    source_bgr.setflags(write=False)
    h, w = int(source_bgr.shape[0]), int(source_bgr.shape[1])
    mp = (w * h) / 1e6

    mgr = DocumentExportManager(config=cfg)
    for page_i in range(5):
        mgr.add_page(source_bgr, title=f"Page {page_i + 1}")
    batch_pages = [p.image for p in mgr.list_pages()]

    variants_out: dict[str, Any] = {}

    # 1) In-memory encoding variants
    mem_specs: list[tuple[str, Callable[[], tuple[float, PipelineArtifacts, int]]]] = [
        (
            "png_memory",
            lambda: _timed_export_call(
                lambda art: export_image_bytes(source_bgr, fmt="png", config=cfg, artifacts=art)
            ),
        ),
        (
            "jpeg_memory",
            lambda: _timed_export_call(
                lambda art: export_image_bytes(source_bgr, fmt="jpeg", config=cfg, artifacts=art)
            ),
        ),
        (
            "pdf_1page_memory",
            lambda: _timed_export_call(
                lambda art: export_pdf_bytes(source_bgr, page_layout="A4", config=cfg, artifacts=art)
            ),
        ),
        (
            "pdf_5page_memory",
            lambda: _timed_export_call(
                lambda art: export_pdf_bytes(batch_pages, page_layout="A4", config=cfg, artifacts=art)
            ),
        ),
    ]

    for vid, call_fn in mem_specs:
        def _one_mem(_idx: int, *, fn: Callable[[], tuple[float, PipelineArtifacts, int]] = call_fn) -> dict[str, Any]:
            try:
                wall_ms, art, n_bytes = fn()
                return {
                    "success": True,
                    "transport": "memory",
                    "payload_bytes": n_bytes,
                    "wall_ms": wall_ms,
                    "stage_timings_ms": _extract_stage_map(art),
                }
            except Exception as exc:
                return {
                    "success": False,
                    "transport": "memory",
                    "wall_ms": None,
                    "stage_timings_ms": {},
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }

        runs = _run_repeated(_one_mem, warmup_runs=warmup_runs, measured_runs=measured_runs)
        variants_out[vid] = {
            "transport": "memory",
            "raw_runs": runs,
            "summary": _summarize_run_records(runs, megapixels=mp),
        }

    # 2) Controlled temporary disk-export variants (fresh non-existent path per repetition; cleanup outside t0..t1)
    with tempfile.TemporaryDirectory(prefix="ds_bench_w11_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        disk_specs: list[tuple[str, str, Callable[[Path, PipelineArtifacts], Any]]] = [
            (
                "png_disk",
                ".png",
                lambda out_p, art: export_image(source_bgr, out_p, fmt="png", overwrite=True, config=cfg, artifacts=art),
            ),
            (
                "jpeg_disk",
                ".jpg",
                lambda out_p, art: export_image(source_bgr, out_p, fmt="jpeg", overwrite=True, config=cfg, artifacts=art),
            ),
            (
                "pdf_1page_disk",
                ".pdf",
                lambda out_p, art: export_pdf(source_bgr, out_p, page_layout="A4", overwrite=True, config=cfg, artifacts=art),
            ),
            (
                "pdf_5page_disk",
                ".pdf",
                lambda out_p, art: export_pdf(batch_pages, out_p, page_layout="A4", overwrite=True, config=cfg, artifacts=art),
            ),
        ]

        for vid, ext, disk_fn in disk_specs:
            counter = {"n": 0}

            def _one_disk(
                _idx: int,
                *,
                vname: str = vid,
                suffix: str = ext,
                fn: Callable[[Path, PipelineArtifacts], Any] = disk_fn,
                ctr: dict[str, int] = counter,
            ) -> dict[str, Any]:
                ctr["n"] += 1
                target = tmp_dir / f"{vname}_{ctr['n']}{suffix}"
                if target.exists():
                    target.unlink()
                art = PipelineArtifacts()
                try:
                    t0 = time.perf_counter()
                    res = fn(target, art)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    size_b = int(res.size_bytes)
                    return {
                        "success": True,
                        "transport": "disk",
                        "payload_bytes": size_b,
                        "wall_ms": wall_ms,
                        "stage_timings_ms": _extract_stage_map(art),
                    }
                except Exception as exc:
                    return {
                        "success": False,
                        "transport": "disk",
                        "wall_ms": None,
                        "stage_timings_ms": {},
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                finally:
                    # Cleanup outside timed bracket
                    if target.exists():
                        try:
                            target.unlink()
                        except OSError:
                            pass

            runs = _run_repeated(_one_disk, warmup_runs=warmup_runs, measured_runs=measured_runs)
            variants_out[vid] = {
                "transport": "disk",
                "raw_runs": runs,
                "summary": _summarize_run_records(runs, megapixels=mp),
            }

    return {
        "workload_id": "W11_export_suite",
        "dimensions": [w, h],
        "megapixels": mp,
        "variants": variants_out,
    }


def _timed_export_call(fn: Callable[[PipelineArtifacts], Any]) -> tuple[float, PipelineArtifacts, int]:
    """Execute an export call under time.perf_counter() and return (wall_ms, artifacts, size_bytes)."""
    art = PipelineArtifacts()
    t0 = time.perf_counter()
    res = fn(art)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return wall_ms, art, int(res.size_bytes)


def _execute_memory_probe_target(
    workload_id: str,
    cfg: dict[str, Any],
    *,
    manifest_path: Path,
    photos_dir: Path,
    scale_override: float | None = None,
) -> dict[str, Any]:
    """Execute ONE uncached workload in a clean process and measure Win32 + tracemalloc deltas."""
    import tracemalloc

    s = float(scale_override) if scale_override is not None else 1.0
    max_mb = max(float(get_config_value(cfg, "application.max_upload_size_mb", 20)), 100.0)

    # Pre-construct input BEFORE taking baseline counters
    pre_input: Any = None
    run_op: Callable[[], Any]

    if workload_id in {"W01_small_syn", "W02_medium_syn", "W03_large_syn", "W04_xlarge_syn", "W05_off_center", "W07_boundary_touch", "W08_clipped_fallback"}:
        dims_map = {
            "W01_small_syn": (_scale_dim(640, s), _scale_dim(480, s), {"placement": "center"}),
            "W02_medium_syn": (_scale_dim(1600, s), _scale_dim(1200, s), {"placement": "center"}),
            "W03_large_syn": (_scale_dim(4000, s), _scale_dim(3000, s), {"placement": "center"}),
            "W04_xlarge_syn": (_scale_dim(6000, s), _scale_dim(4000, s), {"placement": "center"}),
            "W05_off_center": (_scale_dim(3000, s), _scale_dim(2000, s), {"placement": "bottom_right"}),
            "W07_boundary_touch": (_scale_dim(2400, s), _scale_dim(1800, s), {"boundary_touch": True}),
            "W08_clipped_fallback": (_scale_dim(2400, s), _scale_dim(1800, s), {"clipped": True}),
        }
        w, h, kw = dims_map[workload_id]
        pre_input = make_synthetic_document_bgr(w, h, **kw)
        allow_fb = workload_id == "W08_clipped_fallback"

        def _scan_op() -> Any:
            p = DocumentScannerPipeline(cfg)
            art = PipelineArtifacts()
            p.prepare(pre_input, artifacts=art)
            return p.scan(enhance=True, allow_fallback_quad=allow_fb, artifacts=art)

        run_op = _scan_op
    elif workload_id == "W06-A_rotated_det":
        pre_input = make_synthetic_document_bgr(_scale_dim(3000, s), _scale_dim(4000, s), tilt_deg=12.0)

        def _w06a_op() -> Any:
            p = DocumentScannerPipeline(cfg)
            art = PipelineArtifacts()
            p.prepare(pre_input, artifacts=art)
            det = p.detect_document(artifacts=art)
            return warp_from_detection(p.frame, det, config=cfg, allow_fallback_quad=True, artifacts=art)  # type: ignore[arg-type]

        run_op = _w06a_op
    elif workload_id == "W06-B_exif_norm":
        pre_input = make_exif_jpeg_bytes(_scale_dim(3000, s), _scale_dim(2000, s), orientation_tag=6)
        run_op = lambda: load_image(pre_input, config=cfg, max_upload_size_mb=max_mb, exif_auto_orient=True)
    elif workload_id == "W06-C_post_rotate":
        bgr = make_synthetic_document_bgr(_scale_dim(3000, s), _scale_dim(4000, s))
        pipe = DocumentScannerPipeline(cfg)
        pipe.prepare(bgr)
        pipe.scan(enhance=True, allow_fallback_quad=True)
        run_op = lambda: pipe.rotate(90, enhance=True)
    elif workload_id == "W09_enhancement_sweep":
        pre_input = make_synthetic_document_bgr(_scale_dim(2000, s), _scale_dim(2800, s))
        pre_input.setflags(write=False)
        run_op = lambda: enhance_document(pre_input, mode="adaptive_gaussian", shadow_correction=True, despeckle=False, config=cfg)
    elif workload_id == "W10_manual_recalc":
        w, h = _scale_dim(4000, s), _scale_dim(3000, s)
        bgr = make_synthetic_document_bgr(w, h)
        pipe = DocumentScannerPipeline(cfg)
        frame = pipe.prepare(bgr)
        hw, ww = frame.working_shape
        corners_w = np.array([[0.15 * ww, 0.12 * hw], [0.85 * ww, 0.12 * hw], [0.85 * ww, 0.88 * hw], [0.15 * ww, 0.88 * hw]], dtype=np.float64)
        run_op = lambda: pipe.recalculate_from_corners(corners_w, coordinate_space="working", orientation_policy="preserve")
    elif workload_id == "W11_export_suite":
        pre_input = make_synthetic_document_bgr(_scale_dim(2480, s), _scale_dim(3508, s))
        pre_input.setflags(write=False)
        run_op = lambda: export_pdf_bytes(pre_input, page_layout="A4", config=cfg)
    elif workload_id == "W12_real_sample":
        if not manifest_path.exists():
            return {"workload_id": workload_id, "available": False, "reason": f"Manifest missing: {manifest_path}"}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        samples = select_w12_representative_samples(manifest.get("images", []), max_samples=1)
        if not samples:
            return {"workload_id": workload_id, "available": False, "reason": "No W12 samples in manifest."}
        img_path = photos_dir / str(samples[0]["filename"])
        if not img_path.exists():
            return {"workload_id": workload_id, "available": False, "reason": f"Sample image missing: {img_path}"}

        def _w12_op() -> Any:
            bgr, meta = load_image(img_path, config=cfg, max_upload_size_mb=max_mb, exif_auto_orient=True)
            p = DocumentScannerPipeline(cfg)
            p.prepare(bgr, metadata=meta)
            return p.scan(enhance=True, allow_fallback_quad=True)

        run_op = _w12_op
    else:
        raise ValueError(f"Unknown workload_id for memory probe: {workload_id!r}")

    gc.collect()
    tracemalloc.start()
    cur_before, _ = tracemalloc.get_traced_memory()
    base_counters = get_process_memory_counters()

    result_holder: list[Any] = []
    t0 = time.perf_counter()
    result_holder.append(run_op())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    post_counters = get_process_memory_counters()
    cur_after, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics = compute_memory_deltas(
        base_counters,
        post_counters,
        python_current_delta_bytes=(cur_after - cur_before),
        python_peak_bytes=peak_traced,
    )
    return {
        "workload_id": workload_id,
        "available": True,
        "probe_wall_ms": elapsed_ms,
        **metrics,
    }


def measure_workload_memory_in_subprocess(
    workload_id: str,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    photos_dir: Path = DEFAULT_PHOTOS_DIR,
    scale_override: float | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Measure one workload's memory counters in a completely fresh isolated subprocess."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--memory-probe-worker",
        workload_id,
        "--manifest-path",
        str(manifest_path),
        "--photos-dir",
        str(photos_dir),
    ]
    if scale_override is not None:
        cmd.extend(["--scale-override", str(scale_override)])

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        cmd,
        cwd=str(_PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "workload_id": workload_id,
            "available": False,
            "error": proc.stderr.strip() or proc.stdout.strip() or f"Exited {proc.returncode}",
        }
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _benchmark_standard_scan_workload(
    workload_id: str,
    cfg: dict[str, Any],
    *,
    source_bgr: np.ndarray,
    warmup_runs: int,
    measured_runs: int,
    allow_fallback_quad: bool = False,
) -> dict[str, Any]:
    """Benchmark prepare + scan for a deterministic BGR fixture."""
    h, w = int(source_bgr.shape[0]), int(source_bgr.shape[1])
    mp = (w * h) / 1e6

    def _one(_idx: int) -> dict[str, Any]:
        pipe = DocumentScannerPipeline(cfg)
        art = PipelineArtifacts()
        try:
            t_prep0 = time.perf_counter()
            pipe.prepare(source_bgr, artifacts=art)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0

            t_scan0 = time.perf_counter()
            scan_res = pipe.scan(
                enhance=True,
                allow_fallback_quad=allow_fallback_quad,
                artifacts=art,
            )
            scan_wall_ms = (time.perf_counter() - t_scan0) * 1000.0
            end_to_end_ms = prep_ms + scan_wall_ms

            out: dict[str, Any] = {
                "success": True,
                "detection_succeeded": bool(scan_res.detection.success),
                "fallback_used": bool(scan_res.detection.fallback_used),
                "wall_ms": end_to_end_ms,
                "stage_timings_ms": _extract_stage_map(art),
                "extra_timings_ms": {
                    "prepare_wall_ms": prep_ms,
                    "scan_wall_ms": scan_wall_ms,
                },
            }
            if workload_id == "W08_clipped_fallback":
                out["fallback_observation"] = extract_w08_fallback_flags(scan_res.detection, art)
            return out
        except Exception as exc:
            out = {
                "success": False,
                "wall_ms": None,
                "stage_timings_ms": _extract_stage_map(art),
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
            if workload_id == "W08_clipped_fallback":
                out["fallback_observation"] = extract_w08_fallback_flags(None, art, exc=exc)
            return out

    runs = _run_repeated(_one, warmup_runs=warmup_runs, measured_runs=measured_runs)
    result: dict[str, Any] = {
        "workload_id": workload_id,
        "dimensions": [w, h],
        "megapixels": mp,
        "raw_runs": runs,
        "summary": _summarize_run_records(runs, megapixels=mp),
    }
    if workload_id == "W08_clipped_fallback":
        result["fallback_observations"] = [
            r.get("fallback_observation") for r in runs if "fallback_observation" in r
        ]
    return result


def run_all_workloads(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    photos_dir: Path = DEFAULT_PHOTOS_DIR,
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    measured_runs: int = DEFAULT_MEASURED_RUNS,
    heavy_measured_runs: int = DEFAULT_HEAVY_MEASURED_RUNS,
    include_memory: bool = True,
    scale_override: float | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 12.4 Step 1 benchmark suite and persist JSON + Markdown outputs."""
    cfg = load_config(validate=True)
    max_mb = max(float(get_config_value(cfg, "application.max_upload_size_mb", 20)), 100.0)
    s = float(scale_override) if scale_override is not None else 1.0

    workloads: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []

    # W01-W05, W07, W08 standard/stress synthetic scans
    syn_specs = [
        ("W01_small_syn", _scale_dim(640, s), _scale_dim(480, s), {"placement": "center"}, False, measured_runs),
        ("W02_medium_syn", _scale_dim(1600, s), _scale_dim(1200, s), {"placement": "center"}, False, measured_runs),
        ("W03_large_syn", _scale_dim(4000, s), _scale_dim(3000, s), {"placement": "center"}, False, measured_runs),
        ("W04_xlarge_syn", _scale_dim(6000, s), _scale_dim(4000, s), {"placement": "center"}, False, heavy_measured_runs),
        ("W05_off_center", _scale_dim(3000, s), _scale_dim(2000, s), {"placement": "bottom_right"}, False, measured_runs),
        ("W07_boundary_touch", _scale_dim(2400, s), _scale_dim(1800, s), {"boundary_touch": True}, False, measured_runs),
        ("W08_clipped_fallback", _scale_dim(2400, s), _scale_dim(1800, s), {"clipped": True}, True, measured_runs),
    ]
    for wid, w, h, kw, allow_fb, n_runs in syn_specs:
        bgr = make_synthetic_document_bgr(w, h, **kw)
        workloads[wid] = _benchmark_standard_scan_workload(
            wid,
            cfg,
            source_bgr=bgr,
            warmup_runs=warmup_runs,
            measured_runs=n_runs,
            allow_fallback_quad=allow_fb,
        )

    # W06-A: Rotated document detection + transform separated
    bgr_rot = make_synthetic_document_bgr(_scale_dim(3000, s), _scale_dim(4000, s), tilt_deg=12.0)
    mp_rot = (bgr_rot.shape[0] * bgr_rot.shape[1]) / 1e6

    def _one_w06a(_idx: int) -> dict[str, Any]:
        pipe = DocumentScannerPipeline(cfg)
        art = PipelineArtifacts()
        try:
            frame = pipe.prepare(bgr_rot, artifacts=art)
            t_det0 = time.perf_counter()
            det = pipe.detect_document(artifacts=art)
            det_wall_ms = (time.perf_counter() - t_det0) * 1000.0
            t_warp0 = time.perf_counter()
            warp_from_detection(frame, det, config=cfg, allow_fallback_quad=True, artifacts=art)
            warp_wall_ms = (time.perf_counter() - t_warp0) * 1000.0
            return {
                "success": True,
                "wall_ms": det_wall_ms + warp_wall_ms,
                "stage_timings_ms": _extract_stage_map(art),
                "extra_timings_ms": {"detect_wall_ms": det_wall_ms, "warp_wall_ms": warp_wall_ms},
            }
        except Exception as exc:
            return {"success": False, "wall_ms": None, "stage_timings_ms": {}, "error": {"type": type(exc).__name__, "message": str(exc)}}

    w06a_runs = _run_repeated(_one_w06a, warmup_runs=warmup_runs, measured_runs=measured_runs)
    workloads["W06-A_rotated_det"] = {
        "workload_id": "W06-A_rotated_det",
        "dimensions": [int(bgr_rot.shape[1]), int(bgr_rot.shape[0])],
        "megapixels": mp_rot,
        "raw_runs": w06a_runs,
        "summary": _summarize_run_records(w06a_runs, megapixels=mp_rot),
    }

    # W06-B: EXIF Orientation normalization separated from subsequent CV processing
    exif_bytes = make_exif_jpeg_bytes(_scale_dim(3000, s), _scale_dim(2000, s), orientation_tag=6)
    mp_exif = (_scale_dim(3000, s) * _scale_dim(2000, s)) / 1e6

    def _one_w06b(_idx: int) -> dict[str, Any]:
        art = PipelineArtifacts()
        pipe = DocumentScannerPipeline(cfg)
        try:
            t_load0 = time.perf_counter()
            bgr_upright, meta = load_image(exif_bytes, config=cfg, max_upload_size_mb=max_mb, exif_auto_orient=True)
            load_exif_ms = (time.perf_counter() - t_load0) * 1000.0
            t_cv0 = time.perf_counter()
            pipe.prepare(bgr_upright, metadata=meta, artifacts=art)
            pipe.detect_document(artifacts=art)
            cv_after_load_ms = (time.perf_counter() - t_cv0) * 1000.0
            return {
                "success": True,
                "exif_orientation": int(meta.exif_orientation),
                "exif_transposed": bool(meta.exif_transposed),
                "upright_dimensions": [int(meta.width), int(meta.height)],
                "wall_ms": load_exif_ms,
                "stage_timings_ms": _extract_stage_map(art),
                "extra_timings_ms": {
                    "load_and_exif_ms": load_exif_ms,
                    "cv_after_load_ms": cv_after_load_ms,
                },
            }
        except Exception as exc:
            return {"success": False, "wall_ms": None, "stage_timings_ms": {}, "error": {"type": type(exc).__name__, "message": str(exc)}}

    w06b_runs = _run_repeated(_one_w06b, warmup_runs=warmup_runs, measured_runs=measured_runs)
    workloads["W06-B_exif_norm"] = {
        "workload_id": "W06-B_exif_norm",
        "dimensions": [_scale_dim(2000, s), _scale_dim(3000, s)],
        "megapixels": mp_exif,
        "raw_runs": w06b_runs,
        "summary": _summarize_run_records(w06b_runs, megapixels=mp_exif),
    }

    # W06-C: Post-scan rotation (isolated clean 0-deg pipeline per repetition & variant)
    bgr_w06c = make_synthetic_document_bgr(_scale_dim(3000, s), _scale_dim(4000, s))
    workloads["W06-C_post_rotate"] = run_w06c_rotation_benchmark(
        cfg, source_bgr=bgr_w06c, warmup_runs=warmup_runs, measured_runs=measured_runs
    )

    # W09: Enhancement sweep (single immutable baseline warped image)
    baseline_warped = make_synthetic_document_bgr(_scale_dim(2000, s), _scale_dim(2800, s))
    workloads["W09_enhancement_sweep"] = run_w09_enhancement_sweep(
        cfg, baseline_warped_bgr=baseline_warped, warmup_runs=warmup_runs, measured_runs=measured_runs
    )

    # W10: Manual corner recalculation
    w10_bgr = make_synthetic_document_bgr(_scale_dim(4000, s), _scale_dim(3000, s))
    w10_pipe = DocumentScannerPipeline(cfg)
    w10_frame = w10_pipe.prepare(w10_bgr)
    hw10, ww10 = w10_frame.working_shape
    w10_corners = np.array(
        [[0.15 * ww10, 0.12 * hw10], [0.85 * ww10, 0.12 * hw10], [0.85 * ww10, 0.88 * hw10], [0.15 * ww10, 0.88 * hw10]],
        dtype=np.float64,
    )
    w10_mp = (w10_bgr.shape[0] * w10_bgr.shape[1]) / 1e6
    w10_variants: dict[str, Any] = {}
    for policy, interp in (("preserve", "INTER_LINEAR"), ("auto", "INTER_LINEAR"), ("preserve", "INTER_CUBIC")):
        vname = f"{policy}_{interp.lower()}"

        def _one_w10(_idx: int, *, pol: str = policy, itp: str = interp) -> dict[str, Any]:
            art = PipelineArtifacts()
            try:
                t_val0 = time.perf_counter()
                validate_manual_corners(w10_corners, frame=w10_frame, coordinate_space="working", orientation_policy=pol, config=cfg)
                val_ms = (time.perf_counter() - t_val0) * 1000.0
                t_rec0 = time.perf_counter()
                w10_pipe.recalculate_from_corners(
                    w10_corners,
                    coordinate_space="working",
                    orientation_policy=pol,
                    interpolation=itp,
                    enhance=True,
                    artifacts=art,
                )
                recalc_ms = (time.perf_counter() - t_rec0) * 1000.0
                return {
                    "success": True,
                    "wall_ms": recalc_ms,
                    "stage_timings_ms": _extract_stage_map(art),
                    "extra_timings_ms": {"validate_manual_corners_ms": val_ms, "recalculate_wall_ms": recalc_ms},
                }
            except Exception as exc:
                return {"success": False, "wall_ms": None, "stage_timings_ms": {}, "error": {"type": type(exc).__name__, "message": str(exc)}}

        w10_runs = _run_repeated(_one_w10, warmup_runs=warmup_runs, measured_runs=measured_runs)
        w10_variants[vname] = {"raw_runs": w10_runs, "summary": _summarize_run_records(w10_runs, megapixels=w10_mp)}
    workloads["W10_manual_recalc"] = {
        "workload_id": "W10_manual_recalc",
        "dimensions": [int(w10_bgr.shape[1]), int(w10_bgr.shape[0])],
        "megapixels": w10_mp,
        "variants": w10_variants,
    }

    # W11: Export suite
    w11_bgr = make_synthetic_document_bgr(_scale_dim(2480, s), _scale_dim(3508, s))
    workloads["W11_export_suite"] = run_w11_export_suite(
        cfg, source_bgr=w11_bgr, warmup_runs=warmup_runs, measured_runs=measured_runs
    )

    # W12: Representative read-only real-photo sample (separate from Phase 11 56-image average)
    w12_entry: dict[str, Any] = {"workload_id": "W12_real_sample", "available": False, "samples": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        selected = select_w12_representative_samples(manifest.get("images", []), max_samples=6)
        w12_entry["available"] = True
        for rec in selected:
            sid = str(rec["sample_id"])
            fname = str(rec["filename"])
            img_path = photos_dir / fname
            if not img_path.exists():
                w12_entry["samples"][sid] = {"sample_id": sid, "filename": fname, "available": False, "reason": "file_missing"}
                continue
            w_img = int(rec.get("corrected_width", 0))
            h_img = int(rec.get("corrected_height", 0))
            mp_img = (w_img * h_img) / 1e6 if (w_img > 0 and h_img > 0) else None

            def _one_w12(_idx: int, *, p: Path = img_path) -> dict[str, Any]:
                pipe = DocumentScannerPipeline(cfg)
                art = PipelineArtifacts()
                try:
                    t_ld0 = time.perf_counter()
                    bgr_real, meta = load_image(p, config=cfg, max_upload_size_mb=max_mb, exif_auto_orient=True)
                    load_ms = (time.perf_counter() - t_ld0) * 1000.0
                    t_pp0 = time.perf_counter()
                    pipe.prepare(bgr_real, metadata=meta, artifacts=art)
                    prep_ms = (time.perf_counter() - t_pp0) * 1000.0
                    t_sc0 = time.perf_counter()
                    scan_res = pipe.scan(enhance=True, allow_fallback_quad=True, artifacts=art)
                    scan_ms = (time.perf_counter() - t_sc0) * 1000.0
                    return {
                        "success": True,
                        "detection_succeeded": bool(scan_res.detection.success),
                        "fallback_used": bool(scan_res.detection.fallback_used),
                        "wall_ms": load_ms + prep_ms + scan_ms,
                        "stage_timings_ms": _extract_stage_map(art),
                        "extra_timings_ms": {"image_loading_ms": load_ms, "prepare_wall_ms": prep_ms, "scan_wall_ms": scan_ms},
                    }
                except Exception as exc:
                    return {"success": False, "wall_ms": None, "stage_timings_ms": {}, "error": {"type": type(exc).__name__, "message": str(exc)}}

            s_runs = _run_repeated(_one_w12, warmup_runs=warmup_runs, measured_runs=heavy_measured_runs)
            w12_entry["samples"][sid] = {
                "available": True,
                "metadata": {
                    "sample_id": sid,
                    "filename": fname,
                    "corrected_width": w_img,
                    "corrected_height": h_img,
                    "exif_tag": rec.get("exif_tag"),
                    "aspect_category": rec.get("aspect_category"),
                    "position_category": rec.get("position_category"),
                    "background_type": rec.get("background_type"),
                    "lighting_condition": rec.get("lighting_condition"),
                    "is_clipped": bool(rec.get("is_clipped", False)),
                    "touches_boundary": bool(rec.get("touches_boundary", False)),
                },
                "raw_runs": s_runs,
                "summary": _summarize_run_records(s_runs, megapixels=mp_img),
            }
    else:
        w12_entry["reason"] = f"Manifest not found: {manifest_path}"
    workloads["W12_real_sample"] = w12_entry

    # Collect structured failures across all runs
    for wid, wobj in workloads.items():
        for r in wobj.get("raw_runs", []):
            if not r.get("success", False):
                failures.append({"workload_id": wid, "run_index": r.get("run_index"), "error": r.get("error")})
        for vname, vobj in (wobj.get("variants") or {}).items():
            for r in vobj.get("raw_runs", []):
                if not r.get("success", False):
                    failures.append({"workload_id": f"{wid}:{vname}", "run_index": r.get("run_index"), "error": r.get("error")})

    # Memory profiles via isolated fresh subprocesses (no warm-up before baseline snapshot)
    memory_profiles: dict[str, Any] = {}
    if include_memory:
        for wid in (
            "W01_small_syn",
            "W02_medium_syn",
            "W03_large_syn",
            "W04_xlarge_syn",
            "W05_off_center",
            "W06-A_rotated_det",
            "W06-B_exif_norm",
            "W06-C_post_rotate",
            "W07_boundary_touch",
            "W08_clipped_fallback",
            "W09_enhancement_sweep",
            "W10_manual_recalc",
            "W11_export_suite",
            "W12_real_sample",
        ):
            memory_profiles[wid] = measure_workload_memory_in_subprocess(
                wid,
                manifest_path=manifest_path,
                photos_dir=photos_dir,
                scale_override=scale_override,
            )

    env_info = inspect_environment()
    env_info["cpu_count_logical"] = os.cpu_count()
    env_info["processor"] = platform.processor()
    env_info["cv2_num_threads"] = int(cv2.getNumThreads())

    git_commit: str | None = None
    try:
        git_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if git_proc.returncode == 0:
            git_commit = git_proc.stdout.strip()
    except Exception:
        git_commit = None

    report_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_phase": BENCHMARK_PHASE,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "environment": env_info,
        "config_snapshot": {
            "preprocessing.max_dimension": get_config_value(cfg, "preprocessing.max_dimension"),
            "edge_detection.canny.mode": get_config_value(cfg, "edge_detection.canny.mode"),
            "morphology.kernel_size": get_config_value(cfg, "morphology.kernel_size"),
            "transformation.interpolation": get_config_value(cfg, "transformation.interpolation"),
            "enhancement.default_mode": get_config_value(cfg, "enhancement.default_mode"),
            "export.default_format": get_config_value(cfg, "export.default_format"),
        },
        "repetition_policy": {
            "warmup_runs": int(warmup_runs),
            "measured_runs": int(measured_runs),
            "heavy_measured_runs": int(heavy_measured_runs),
            "percentile_method": "linear",
        },
        "workloads": workloads,
        "memory_profiles": memory_profiles,
        "failures": failures,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "cpu_benchmark_results.json"
    md_path = output_dir / "CPU_BENCHMARK_REPORT.md"
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    md_path.write_text(render_benchmark_markdown(report_payload), encoding="utf-8")

    return report_payload


def render_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Render human-readable Markdown report from benchmark JSON payload."""
    env = report["environment"]
    rep = report["repetition_policy"]
    lines = [
        "# Phase 12.4 — Step 1: CPU Performance Benchmark Report",
        "",
        f"- **Phase:** `{report['benchmark_phase']}`",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Git Commit:** `{report.get('git_commit') or 'unavailable'}`",
        f"- **Platform:** `{env.get('platform')}` | CPU logical cores: `{env.get('cpu_count_logical')}`",
        f"- **Python:** `{env.get('python_version')}` | OpenCV threads: `{env.get('cv2_num_threads')}`",
        f"- **Policy:** warm-up `{rep['warmup_runs']}`, measured `{rep['measured_runs']}` (heavy `{rep['heavy_measured_runs']}`), percentiles `{rep['percentile_method']}`",
        "",
        "## 1. Workload Timing Summary (ms)",
        "",
        "| Workload / Variant | N (Fail) | Median (ms) | Mean (ms) | Std (ms) | IQR (ms) | P95 (ms) | Min–Max (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(v: float | None) -> str:
        return "null" if v is None else f"{v:.2f}"

    def _add_row(label: str, s: Mapping[str, Any]) -> None:
        w = s.get("wall_ms", {})
        lines.append(
            f"| `{label}` | {w.get('count', 0)} ({w.get('failed_count', 0)}) | "
            f"{_fmt(w.get('median_ms'))} | {_fmt(w.get('mean_ms'))} | {_fmt(w.get('std_ms'))} | "
            f"{_fmt(w.get('iqr_ms'))} | {_fmt(w.get('p95_ms'))} | "
            f"{_fmt(w.get('min_ms'))}–{_fmt(w.get('max_ms'))} |"
        )

    for wid, wobj in report.get("workloads", {}).items():
        if "summary" in wobj:
            _add_row(wid, wobj["summary"])
        for vname, vobj in (wobj.get("variants") or {}).items():
            _add_row(f"{wid}:{vname}", vobj["summary"])
        for sid, sobj in (wobj.get("samples") or {}).items():
            if sobj.get("available") and "summary" in sobj:
                _add_row(f"{wid}:{sid}", sobj["summary"])

    lines.extend([
        "",
        "## 2. Windows Process Memory Profiles (Isolated Fresh Subprocesses)",
        "",
        "*Note: `PrivateUsage` delta measures current committed private memory change (not peak private memory).* ",
        "",
        "| Workload | Inc. Peak WS (MB) | Current WS Delta (MB) | Current Private Delta (MB) | Python Traced Peak (MB) |",
        "|---|---:|---:|---:|---:|",
    ])
    for wid, mem in report.get("memory_profiles", {}).items():
        if not mem.get("available"):
            lines.append(f"| `{wid}` | unavailable | — | — | — |")
            continue
        lines.append(
            f"| `{wid}` | {mem['incremental_peak_working_set_mb']:.2f} | "
            f"{mem['working_set_delta_mb']:.2f} | {mem['private_usage_delta_mb']:.2f} | "
            f"{mem['python_traced_peak_mb']:.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 12.4 CPU performance benchmark runner.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--photos-dir", type=Path, default=DEFAULT_PHOTOS_DIR)
    parser.add_argument("--warmup-runs", type=int, default=DEFAULT_WARMUP_RUNS)
    parser.add_argument("--measured-runs", type=int, default=DEFAULT_MEASURED_RUNS)
    parser.add_argument("--heavy-measured-runs", type=int, default=DEFAULT_HEAVY_MEASURED_RUNS)
    parser.add_argument("--skip-memory", action="store_true")
    parser.add_argument("--scale-override", type=float, default=None)
    parser.add_argument("--memory-probe-worker", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.memory_probe_worker:
        cfg = load_config(validate=True)
        out = _execute_memory_probe_target(
            args.memory_probe_worker,
            cfg,
            manifest_path=args.manifest_path,
            photos_dir=args.photos_dir,
            scale_override=args.scale_override,
        )
        print(json.dumps(out))
        return 0

    run_all_workloads(
        output_dir=args.output_dir,
        manifest_path=args.manifest_path,
        photos_dir=args.photos_dir,
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
        heavy_measured_runs=args.heavy_measured_runs,
        include_memory=not args.skip_memory,
        scale_override=args.scale_override,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
