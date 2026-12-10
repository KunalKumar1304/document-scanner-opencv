"""Pure OpenCV/NumPy corner overlay and pipeline stage preview rendering (Phase 8).

Provides headless visualization helpers for numbered quadrilateral corners
(``1: TL``, ``2: TR``, ``3: BR``, ``4: BL``), candidate ranking overlays, and
display-ready ``PipelineArtifacts`` previews without any Streamlit dependency.
"""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from src.detection.corners import CORNER_LABELS
from src.detection.geometry import is_int
from src.utils.exceptions import ConfigurationError, GeometryError, InvalidImageError
from src.utils.types import DetectionResult, PipelineArtifacts


def _ensure_bgr_uint8_copy(image: Any, *, name: str = "image") -> np.ndarray:
    """Validate a 2D grayscale or (H, W, 3) uint8 image and return an owned BGR copy."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Expected {name} to be numpy.ndarray, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError(f"Array '{name}' is empty.")
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 array for '{name}', got dtype={image.dtype}."
        )
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return np.ascontiguousarray(bgr, dtype=np.uint8)
    if image.ndim == 3 and image.shape[2] == 3:
        return np.array(image, dtype=np.uint8, copy=True, order="C")
    raise InvalidImageError(
        f"Expected 2D grayscale or (H, W, 3) BGR array for '{name}', got shape {image.shape}."
    )


def _validate_bgr_color(color: Any, *, name: str) -> tuple[int, int, int]:
    """Validate a 3-channel uint8 BGR color tuple."""
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        raise ConfigurationError(f"{name} must be a 3-element (B, G, R) color, got {color!r}.")
    channels: list[int] = []
    for ch in color:
        if not is_int(ch) or not (0 <= ch <= 255):
            raise ConfigurationError(
                f"{name} entries must be integers in [0, 255], got {color!r}."
            )
        channels.append(int(ch))
    return (channels[0], channels[1], channels[2])


def _coerce_quad_points(corners: Any) -> np.ndarray:
    """Validate and copy (4, 2) finite float64 corner coordinates."""
    try:
        pts = np.array(corners, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(f"Invalid corners array: {exc}") from exc
    if pts.shape != (4, 2):
        raise GeometryError(f"Expected (4, 2) corners array, got shape {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise GeometryError("Corner coordinates contain non-finite values (NaN or Inf).")
    return pts


def _draw_clamped_label(
    canvas: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    *,
    font_scale: float,
    text_color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Render readable text clamped inside canvas bounds with a dark backing halo."""
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    margin = 4
    tx = min(max(margin, anchor_x), max(margin, w - tw - margin))
    ty = min(max(th + margin, anchor_y), max(th + margin, h - baseline - margin))
    cv2.putText(
        canvas,
        text,
        (tx, ty),
        font,
        font_scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        text,
        (tx, ty),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def render_corner_overlay(
    image: np.ndarray,
    corners: Any,
    *,
    labels: Sequence[str] = CORNER_LABELS,
    indexed: bool = True,
    show_polygon: bool = True,
    show_labels: bool = True,
    polygon_color: tuple[int, int, int] = (0, 220, 0),
    marker_color: tuple[int, int, int] = (0, 140, 255),
    text_color: tuple[int, int, int] = (255, 255, 255),
    radius: int = 8,
    thickness: int = 2,
) -> np.ndarray:
    """Render closed quadrilateral outline and numbered corner markers without mutating input."""
    canvas = _ensure_bgr_uint8_copy(image, name="image")
    pts = _coerce_quad_points(corners)

    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence) or len(labels) != 4:
        raise ConfigurationError("labels must be a sequence of exactly 4 strings.")
    label_strs = [str(lbl) for lbl in labels]

    for flag_name, flag_val in (
        ("indexed", indexed),
        ("show_polygon", show_polygon),
        ("show_labels", show_labels),
    ):
        if not isinstance(flag_val, bool):
            raise ConfigurationError(f"{flag_name} must be a boolean, got {flag_val!r}.")

    poly_bgr = _validate_bgr_color(polygon_color, name="polygon_color")
    mark_bgr = _validate_bgr_color(marker_color, name="marker_color")
    txt_bgr = _validate_bgr_color(text_color, name="text_color")

    if not is_int(radius) or radius < 1:
        raise ConfigurationError(f"radius must be an integer >= 1, got {radius!r}.")
    if not is_int(thickness) or thickness < 1:
        raise ConfigurationError(f"thickness must be an integer >= 1, got {thickness!r}.")

    pts_i = np.rint(pts).astype(np.int32)
    if show_polygon:
        cv2.polylines(
            canvas,
            [pts_i.reshape(-1, 1, 2)],
            isClosed=True,
            color=poly_bgr,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )

    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    font_scale = max(0.45, min(0.9, min(h, w) / 900.0))
    text_thickness = max(1, min(2, thickness))

    for idx in range(4):
        cx = int(np.clip(pts_i[idx, 0], 0, max(0, w - 1)))
        cy = int(np.clip(pts_i[idx, 1], 0, max(0, h - 1)))
        cv2.circle(canvas, (cx, cy), radius + 2, (0, 0, 0), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), radius, mark_bgr, -1, lineType=cv2.LINE_AA)

        if show_labels:
            tag = f"{idx + 1}: {label_strs[idx]}" if indexed else label_strs[idx]
            offset_x = cx + radius + 4 if cx < w - 80 else cx - radius - 64
            offset_y = cy - radius - 2 if cy > 28 else cy + radius + 18
            _draw_clamped_label(
                canvas,
                tag,
                offset_x,
                offset_y,
                font_scale=font_scale,
                text_color=txt_bgr,
                thickness=text_thickness,
            )

    return canvas


def render_candidate_overlay(
    image: np.ndarray,
    detection: DetectionResult,
    *,
    max_runners_up: int = 3,
) -> np.ndarray:
    """Render candidate polygons, selected/active corners, and confidence banner."""
    canvas = _ensure_bgr_uint8_copy(image, name="image")
    if not isinstance(detection, DetectionResult):
        raise GeometryError(
            f"Expected DetectionResult instance, got {type(detection).__name__}."
        )
    if not is_int(max_runners_up) or max_runners_up < 0:
        raise ConfigurationError(
            f"max_runners_up must be a non-negative integer, got {max_runners_up!r}."
        )

    runner_ups = [
        cand
        for cand in detection.candidates
        if cand is not detection.selected_candidate
    ][:max_runners_up]
    for cand in runner_ups:
        cand_pts = np.rint(cand.corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas,
            [cand_pts],
            isClosed=True,
            color=(0, 165, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    active_corners = (
        detection.corners_working
        if detection.corners_working is not None
        else (
            detection.selected_candidate.corners
            if detection.selected_candidate is not None
            else None
        )
    )
    if active_corners is not None:
        if detection.fallback_used:
            poly_color = (255, 190, 0)
        elif detection.is_confident and not detection.needs_manual_review:
            poly_color = (0, 220, 0)
        else:
            poly_color = (0, 220, 220)
        canvas = render_corner_overlay(canvas, active_corners, polygon_color=poly_color)

    if detection.fallback_used:
        status = "FALLBACK"
    elif detection.is_confident and not detection.needs_manual_review:
        status = "CONFIDENT"
    else:
        status = "REVIEW"
    banner = f"{status} | conf={detection.confidence:.2f}"
    _draw_clamped_label(
        canvas,
        banner,
        10,
        24,
        font_scale=0.6,
        text_color=(255, 255, 255),
        thickness=1,
    )
    return canvas


def _normalize_preview_array(
    arr: np.ndarray,
    *,
    max_edge: int | None,
    to_rgb: bool,
) -> np.ndarray:
    """Convert a 2D/3D numeric stage array into a contiguous uint8 3-channel preview."""
    if arr.dtype == np.uint8:
        u8 = np.array(arr, dtype=np.uint8, copy=True, order="C")
    else:
        arr_f = np.asarray(arr, dtype=np.float64)
        finite_mask = np.isfinite(arr_f)
        if not np.any(finite_mask):
            u8 = np.zeros(arr_f.shape, dtype=np.uint8)
        else:
            lo = float(np.min(arr_f[finite_mask]))
            hi = float(np.max(arr_f[finite_mask]))
            if hi <= lo:
                u8 = np.zeros(arr_f.shape, dtype=np.uint8)
            else:
                scaled = np.zeros_like(arr_f, dtype=np.float64)
                scaled[finite_mask] = ((arr_f[finite_mask] - lo) / (hi - lo)) * 255.0
                u8 = np.clip(np.round(scaled), 0.0, 255.0).astype(np.uint8)

    if u8.ndim == 2:
        bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    elif u8.ndim == 3 and u8.shape[2] == 3:
        bgr = u8
    else:
        raise InvalidImageError(
            f"Unsupported preview array shape {u8.shape}; expected 2D or (H, W, 3)."
        )

    if max_edge is not None:
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        longest = max(h, w)
        if longest > max_edge:
            ratio = float(max_edge) / float(longest)
            new_w = max(1, int(round(w * ratio)))
            new_h = max(1, int(round(h * ratio)))
            bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if to_rgb:
        out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(out, dtype=np.uint8)
    return np.ascontiguousarray(bgr, dtype=np.uint8)


def render_stage_previews(
    artifacts: PipelineArtifacts,
    *,
    max_edge: int | None = None,
    to_rgb: bool = False,
) -> dict[str, np.ndarray]:
    """Normalize populated PipelineArtifacts buffers into uint8 3-channel previews."""
    if not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"Expected PipelineArtifacts instance, got {type(artifacts).__name__}."
        )
    if max_edge is not None and (not is_int(max_edge) or max_edge < 16):
        raise ConfigurationError(f"max_edge must be an integer >= 16 or None, got {max_edge!r}.")
    if not isinstance(to_rgb, bool):
        raise ConfigurationError(f"to_rgb must be a boolean, got {to_rgb!r}.")

    candidates: list[tuple[str, np.ndarray | None]] = []
    if artifacts.preprocessed is not None:
        candidates.append(("working", artifacts.preprocessed.working_bgr))
        candidates.append(("blurred", artifacts.preprocessed.blurred))
    candidates.extend(
        [
            ("sobel_magnitude", artifacts.sobel_magnitude),
            ("canny_edges", artifacts.canny_edges),
            ("morphology_edges", artifacts.morphology_edges),
            ("contour_overlay", artifacts.contour_overlay),
            ("corner_overlay", artifacts.corner_overlay),
            ("warped_raw", artifacts.warped_raw),
        ]
    )

    previews: dict[str, np.ndarray] = {}
    for key, buf in candidates:
        if isinstance(buf, np.ndarray) and buf.size > 0:
            previews[key] = _normalize_preview_array(buf, max_edge=max_edge, to_rgb=to_rgb)
    return previews


__all__ = [
    "render_corner_overlay",
    "render_candidate_overlay",
    "render_stage_previews",
]
