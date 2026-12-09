"""Perspective matrix computation, stability validation, and warping (Phase 6).

Implements full ``float64`` RMS-based Hartley-style coordinate normalization,
4-point DLT/SVD homography solving, normalized-space rank/condition/denominator
validation, ``float64`` denormalization, ``cv2.warpPerspective`` execution,
explicit orthogonal post-warp rotation, atomic ``PipelineArtifacts`` updates,
and strict Phase 5 fallback-state handling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import cv2
import numpy as np

from src.detection.corners import (
    _min_pairwise_corner_distance,
    assign_document_orientation,
    order_corners_cyclic,
    resolve_full_res_corners,
)
from src.detection.geometry import (
    compute_interior_angles_deg,
    is_int,
    is_real_number,
    polygon_signed_area,
)
from src.transformation.geometry import (
    OutputDimensionsResult,
    _resolve_config_dict,
    _validate_ordered_convex_quad,
    analyze_output_dimensions,
    compute_edge_lengths,
    compute_opposing_edge_taper_ratio,
)
from src.utils.config import get_config_value
from src.utils.exceptions import (
    ConfigurationError,
    GeometryError,
    InvalidImageError,
)
from src.utils.types import (
    DetectionResult,
    PipelineArtifacts,
    PreprocessedFrame,
)

_INTERPOLATION_MAP: dict[str, int] = {
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_NEAREST": cv2.INTER_NEAREST,
}

_BORDER_MODE_MAP: dict[str, int] = {
    "BORDER_REPLICATE": cv2.BORDER_REPLICATE,
    "BORDER_CONSTANT": cv2.BORDER_CONSTANT,
    "BORDER_REFLECT": cv2.BORDER_REFLECT,
    "BORDER_REFLECT_101": cv2.BORDER_REFLECT_101,
}

_ROTATE_CODE_MAP: dict[int, int] = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


@dataclass(slots=True)
class TransformationResult:
    """Result of full-resolution perspective transformation and optional rotation.

    Coordinate-contract notes:
      - ``src_corners``: ``(4, 2)`` ``float64`` ``[TL, TR, BR, BL]`` in source image pixels.
      - ``pre_rotation_size``: ``(width, height)`` passed to ``cv2.warpPerspective``.
      - ``dst_corners``: ``(4, 2)`` ``float64`` pre-rotation destination rectangle
        ``[0, 0], [W_pre - 1, 0], [W_pre - 1, H_pre - 1], [0, H_pre - 1]``.
      - ``homography``: ``(3, 3)`` ``float64`` matrix mapping ``src_corners -> dst_corners``
        in ``pre_rotation_size`` space (post-warp ``rotation_degrees`` is applied afterward).
      - ``output_size``: final ``(width, height)`` of ``image`` after ``rotation_degrees``,
        always equal to ``(image.shape[1], image.shape[0])``.
    """

    image: np.ndarray
    homography: np.ndarray
    src_corners: np.ndarray
    dst_corners: np.ndarray
    pre_rotation_size: tuple[int, int]
    output_size: tuple[int, int]
    rotation_degrees: int
    is_landscape: bool
    output_orientation: str
    orientation_policy: str
    coordinate_mode: str
    detection_succeeded: bool
    used_fallback_quad: bool
    reprojection_error_px: float
    normalized_condition_number: float
    min_denominator_ratio: float
    timing_ms: float
    notes: tuple[str, ...] = ()


def _validate_warp_image(image: Any, *, name: str = "image") -> np.ndarray:
    """Validate an input uint8 2D grayscale or 3-channel BGR image without mutating it."""
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(f"Expected {name} to be numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0:
        raise InvalidImageError(f"{name} array is empty.")
    if image.dtype != np.uint8:
        raise InvalidImageError(f"Expected uint8 {name} array, got dtype={image.dtype}.")
    if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise InvalidImageError(
            f"Expected 2D grayscale or (H, W, 3) BGR {name}, got shape {image.shape}."
        )
    if int(image.shape[0]) < 1 or int(image.shape[1]) < 1:
        raise InvalidImageError(f"{name} has invalid dimensions {image.shape}.")
    return image


def build_destination_rectangle(width: int, height: int) -> np.ndarray:
    """Return ``(4, 2)`` ``float64`` OpenCV pixel-index destination rectangle ``[0..W-1] x [0..H-1]``."""
    if not is_int(width) or width < 1 or not is_int(height) or height < 1:
        raise GeometryError(
            f"Destination width and height must be positive integers, got ({width!r}, {height!r})."
        )
    w_max = float(width - 1)
    h_max = float(height - 1)
    return np.array(
        [
            [0.0, 0.0],
            [w_max, 0.0],
            [w_max, h_max],
            [0.0, h_max],
        ],
        dtype=np.float64,
    )


def _hartley_normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply RMS-based Hartley-style similarity normalization yielding RMS radius sqrt(2).

    For 4 points with centroid ``c``, ``scale = sqrt(sum(||p_i - c||^2) / 8)`` gives
    mean squared normalized distance ``(sum(||p_i - c||^2) / 4) / scale^2 = 2``,
    corresponding to normalized RMS radius ``sqrt(2)``.
    """
    pts_f64 = np.asarray(pts, dtype=np.float64)
    centroid = np.mean(pts_f64, axis=0)
    shifted = pts_f64 - centroid
    sum_sq = float(np.sum(shifted * shifted))
    if not math.isfinite(sum_sq):
        raise GeometryError("Non-finite point coordinates during Hartley normalization.")
    scale = math.sqrt(sum_sq / 8.0)
    if not math.isfinite(scale) or scale <= 1e-6:
        raise GeometryError(
            f"Degenerate point spread during Hartley normalization (scale={scale!r})."
        )

    inv_s = 1.0 / scale
    cx, cy = float(centroid[0]), float(centroid[1])
    t_mat = np.array(
        [
            [inv_s, 0.0, -cx * inv_s],
            [0.0, inv_s, -cy * inv_s],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_inv = np.array(
        [
            [scale, 0.0, cx],
            [0.0, scale, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_norm = np.ascontiguousarray(shifted * inv_s, dtype=np.float64)
    return pts_norm, t_mat, t_inv


def compute_perspective_matrix(
    src_corners: Any,
    output_size: tuple[int, int],
    *,
    max_condition_number: float = 1e3,
    min_w_ratio: float = 0.05,
    max_reprojection_error_px: float = 1.0,
    min_corner_distance_px: float = 1.0,
    min_edge_length_px: float = 4.0,
    min_area_px2: float = 16.0,
    min_angle_deg: float = 5.0,
    max_angle_deg: float = 175.0,
    max_aspect_ratio: float = 12.0,
    min_opposing_edge_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compute and validate a ``float64`` 3x3 homography via pre-normalized DLT/SVD.

    Returns:
        Tuple ``(homography, dst_corners, reprojection_error_px, normalized_cond, min_w_ratio)``
        where ``homography`` is ``(3, 3)`` ``np.float64`` mapping ``src_corners -> dst_corners``.
    """
    if not isinstance(output_size, (tuple, list)) or len(output_size) != 2:
        raise GeometryError(f"Expected (width, height) output_size, got {output_size!r}.")
    out_w, out_h = output_size[0], output_size[1]
    if not is_int(out_w) or out_w < 1 or not is_int(out_h) or out_h < 1:
        raise GeometryError(f"output_size dimensions must be positive ints, got {output_size!r}.")
    if not is_real_number(max_condition_number) or float(max_condition_number) < 1.0:
        raise ConfigurationError(f"max_condition_number must be >= 1.0, got {max_condition_number!r}.")
    if not is_real_number(min_w_ratio) or not (0.0 < float(min_w_ratio) <= 1.0):
        raise ConfigurationError(f"min_w_ratio must be in (0, 1], got {min_w_ratio!r}.")
    if not is_real_number(max_reprojection_error_px) or float(max_reprojection_error_px) <= 0.0:
        raise ConfigurationError(
            f"max_reprojection_error_px must be > 0, got {max_reprojection_error_px!r}."
        )

    src = _validate_ordered_convex_quad(src_corners)
    min_dist = _min_pairwise_corner_distance(src)
    if min_dist < float(min_corner_distance_px):
        raise GeometryError(
            f"Source corners contain collapsed vertices ({min_dist:.4f} < {float(min_corner_distance_px):.4f})."
        )
    edge_lengths = compute_edge_lengths(src)
    if min(edge_lengths) < float(min_edge_length_px):
        raise GeometryError(
            f"Source quadrilateral edge too short ({min(edge_lengths):.4f} < {float(min_edge_length_px):.4f})."
        )
    area = abs(polygon_signed_area(src))
    if area < float(min_area_px2):
        raise GeometryError(f"Source quadrilateral area too small ({area:.4f} < {float(min_area_px2):.4f}).")
    angles = compute_interior_angles_deg(src)
    if any(a < float(min_angle_deg) or a > float(max_angle_deg) for a in angles):
        raise GeometryError(
            f"Source quadrilateral angles {angles} outside [{min_angle_deg}, {max_angle_deg}] deg."
        )

    top, right, bottom, left = edge_lengths
    w_rep = 0.5 * (top + bottom)
    h_rep = 0.5 * (left + right)
    geom_aspect = max(w_rep, h_rep) / max(1e-9, min(w_rep, h_rep))
    if geom_aspect > float(max_aspect_ratio):
        raise GeometryError(
            f"Source quadrilateral aspect ratio ({geom_aspect:.3f}) exceeds {float(max_aspect_ratio):.3f}."
        )
    taper = compute_opposing_edge_taper_ratio(src)
    if taper < float(min_opposing_edge_ratio):
        raise GeometryError(
            f"Source quadrilateral taper ratio ({taper:.4f}) below {float(min_opposing_edge_ratio):.4f}."
        )

    dst = build_destination_rectangle(int(out_w), int(out_h))

    src_norm, t_src, _ = _hartley_normalize_points(src)
    dst_norm, _, t_dst_inv = _hartley_normalize_points(dst)

    # Full float64 4-point DLT assembly (8x9)
    dlt_a = np.zeros((8, 9), dtype=np.float64)
    for idx in range(4):
        x = float(src_norm[idx, 0])
        y = float(src_norm[idx, 1])
        u = float(dst_norm[idx, 0])
        v = float(dst_norm[idx, 1])
        dlt_a[2 * idx] = (-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u)
        dlt_a[2 * idx + 1] = (0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v)

    _, dlt_s, dlt_vt = np.linalg.svd(dlt_a, full_matrices=True)
    if (
        len(dlt_s) != 8
        or not np.all(np.isfinite(dlt_s))
        or dlt_s[0] <= 0.0
        or dlt_s[7] <= 1e-10 * dlt_s[0]
    ):
        raise GeometryError(
            "DLT linear system is rank-deficient or ill-conditioned for given 4 correspondences."
        )

    # Unit-norm right singular vector yields ||M_norm||_F == 1.0 automatically.
    m_norm = np.ascontiguousarray(dlt_vt[-1].reshape(3, 3), dtype=np.float64)
    if not np.all(np.isfinite(m_norm)):
        raise GeometryError("Normalized homography matrix contains non-finite entries.")

    mat_s = np.linalg.svd(m_norm, compute_uv=False)
    if len(mat_s) != 3 or not np.all(np.isfinite(mat_s)) or mat_s[2] <= 1e-10:
        raise GeometryError("Normalized homography matrix is singular or rank-deficient.")

    cond_norm = float(mat_s[0] / mat_s[2])
    if cond_norm > float(max_condition_number):
        raise GeometryError(
            f"Normalized homography condition number ({cond_norm:.2f}) exceeds "
            f"max_condition_number ({float(max_condition_number):.2f})."
        )

    # Evaluate projective denominator in normalized coordinates (M_norm and src_norm).
    w_vals = m_norm[2, 0] * src_norm[:, 0] + m_norm[2, 1] * src_norm[:, 1] + m_norm[2, 2]
    if not np.all(np.isfinite(w_vals)):
        raise GeometryError("Normalized projective denominator values are non-finite.")

    all_pos = bool(np.all(w_vals > 0.0))
    all_neg = bool(np.all(w_vals < 0.0))
    if not (all_pos or all_neg):
        raise GeometryError(
            "Projective horizon crosses convex source quadrilateral (mixed/zero w signs)."
        )

    abs_w = np.abs(w_vals)
    w_max = float(np.max(abs_w))
    w_min = float(np.min(abs_w))
    w_ratio = w_min / w_max if w_max > 0.0 else 0.0
    if w_ratio < float(min_w_ratio):
        raise GeometryError(
            f"Projective denominator ratio ({w_ratio:.4f}) below safety margin "
            f"min_w_ratio ({float(min_w_ratio):.4f})."
        )

    # Denormalize to pixel-space float64 homography.
    homography = np.ascontiguousarray(t_dst_inv @ m_norm @ t_src, dtype=np.float64)
    if not np.all(np.isfinite(homography)):
        raise GeometryError("Denormalized homography matrix contains non-finite entries.")

    try:
        homography_inv = np.linalg.inv(homography)
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Denormalized homography matrix is singular.") from exc
    if not np.all(np.isfinite(homography_inv)):
        raise GeometryError("Inverse homography matrix contains non-finite entries.")

    proj_dst = cv2.perspectiveTransform(src.reshape(1, 4, 2), homography).reshape(4, 2)
    fwd_err = float(np.max(np.linalg.norm(proj_dst - dst, axis=1)))
    proj_src = cv2.perspectiveTransform(dst.reshape(1, 4, 2), homography_inv).reshape(4, 2)
    inv_err = float(np.max(np.linalg.norm(proj_src - src, axis=1)))
    s_src = 1.0 / float(t_src[0, 0])
    s_dst = float(t_dst_inv[0, 0])
    src_scale_tol = float(max_reprojection_error_px) * max(1.0, s_src / max(1e-9, s_dst))
    if (
        not math.isfinite(fwd_err)
        or not math.isfinite(inv_err)
        or fwd_err > float(max_reprojection_error_px)
        or inv_err > src_scale_tol
    ):
        raise GeometryError(
            f"Homography solver sanity check failed (fwd_err={fwd_err:.4e} px, inv_err={inv_err:.4e} px)."
        )

    return homography, dst, fwd_err, cond_norm, w_ratio


def rotate_warped_image(image: np.ndarray, rotation_degrees: int = 0) -> np.ndarray:
    """Apply lossless orthogonal rotation (0, 90, 180, or 270 deg CW) without mutating input."""
    _validate_warp_image(image, name="warped_image")
    if not is_int(rotation_degrees) or rotation_degrees not in {0, 90, 180, 270}:
        raise ConfigurationError(
            f"rotation_degrees must be one of [0, 90, 180, 270], got {rotation_degrees!r}."
        )
    if rotation_degrees == 0:
        return np.array(image, dtype=np.uint8, copy=True, order="C")
    rotated = cv2.rotate(image, _ROTATE_CODE_MAP[rotation_degrees])
    return np.ascontiguousarray(rotated, dtype=np.uint8)


def _warp_ordered_impl(
    image: np.ndarray,
    corners: Any,
    *,
    output_size: tuple[int, int] | None = None,
    config: dict[str, Any] | None = None,
    output_aspect_ratio: str | None = None,
    orientation_policy: str = "auto",
    interpolation: str | None = None,
    border_mode: str | None = None,
    rotation_degrees: int = 0,
    validate_input_order: bool = False,
    coordinate_mode: str = "origin",
    detection_succeeded: bool = True,
    used_fallback_quad: bool = False,
    extra_notes: tuple[str, ...] = (),
    artifacts: PipelineArtifacts | None = None,
) -> TransformationResult:
    """Shared internal perspective-warping implementation preserving artifact atomicity."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )

    t0 = time.perf_counter()
    _validate_warp_image(image, name="image")
    cfg = _resolve_config_dict(config)

    eff_interp = (
        interpolation
        if interpolation is not None
        else get_config_value(cfg, "transformation.interpolation", "INTER_LINEAR")
    )
    if not isinstance(eff_interp, str) or eff_interp not in _INTERPOLATION_MAP:
        raise ConfigurationError(
            f"transformation.interpolation must be one of {sorted(_INTERPOLATION_MAP)}, "
            f"got {eff_interp!r}."
        )

    eff_border = (
        border_mode
        if border_mode is not None
        else get_config_value(cfg, "transformation.border_mode", "BORDER_REPLICATE")
    )
    if not isinstance(eff_border, str) or eff_border not in _BORDER_MODE_MAP:
        raise ConfigurationError(
            f"transformation.border_mode must be one of {sorted(_BORDER_MODE_MAP)}, "
            f"got {eff_border!r}."
        )

    if not is_int(rotation_degrees) or rotation_degrees not in {0, 90, 180, 270}:
        raise ConfigurationError(
            f"rotation_degrees must be one of [0, 90, 180, 270], got {rotation_degrees!r}."
        )

    cyclic = order_corners_cyclic(corners, validate_input_order=validate_input_order)
    orient_res = assign_document_orientation(cyclic, orientation_policy=orientation_policy)
    ordered_corners = orient_res.corners

    notes: list[str] = [*extra_notes, *orient_res.notes]
    if output_size is not None:
        if not isinstance(output_size, (tuple, list)) or len(output_size) != 2:
            raise GeometryError(f"Expected (width, height) output_size, got {output_size!r}.")
        req_w, req_h = output_size[0], output_size[1]
        if not is_int(req_w) or req_w < 1 or not is_int(req_h) or req_h < 1:
            raise GeometryError(f"output_size dimensions must be positive ints, got {output_size!r}.")
        pre_size = (int(req_w), int(req_h))
        pre_orientation = "landscape" if pre_size[0] > pre_size[1] else "portrait"
        if rotation_degrees in {90, 270}:
            final_size = (pre_size[1], pre_size[0])
            final_orientation = "portrait" if pre_orientation == "landscape" else "landscape"
        else:
            final_size = pre_size
            final_orientation = pre_orientation
    else:
        dim_res: OutputDimensionsResult = analyze_output_dimensions(
            ordered_corners,
            config=cfg,
            output_aspect_ratio=output_aspect_ratio,
            orientation_policy=orientation_policy,
            rotation_degrees=rotation_degrees,
        )
        pre_size = dim_res.pre_rotation_size
        final_size = (dim_res.width, dim_res.height)
        final_orientation = dim_res.output_orientation
        notes.extend(dim_res.notes)

    homography, dst_corners, reproj_err, cond_norm, w_ratio = compute_perspective_matrix(
        ordered_corners,
        pre_size,
    )

    warped_pre = cv2.warpPerspective(
        image,
        homography,
        pre_size,
        flags=_INTERPOLATION_MAP[eff_interp],
        borderMode=_BORDER_MODE_MAP[eff_border],
    )
    final_image = rotate_warped_image(warped_pre, rotation_degrees=rotation_degrees)

    expected_shape_2d = (final_size[1], final_size[0])
    if final_image.dtype != np.uint8 or final_image.shape[:2] != expected_shape_2d:
        raise GeometryError(
            f"Warped output shape/dtype mismatch: expected {expected_shape_2d} uint8, "
            f"got {final_image.shape} {final_image.dtype}."
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if artifacts is not None:
        artifacts.warped_raw = np.array(final_image, dtype=np.uint8, copy=True, order="C")
        artifacts.stage_timings_ms["transformation"] = elapsed_ms

    return TransformationResult(
        image=np.ascontiguousarray(final_image, dtype=np.uint8),
        homography=homography,
        src_corners=ordered_corners,
        dst_corners=dst_corners,
        pre_rotation_size=pre_size,
        output_size=final_size,
        rotation_degrees=int(rotation_degrees),
        is_landscape=(final_orientation == "landscape"),
        output_orientation=final_orientation,
        orientation_policy=orientation_policy,
        coordinate_mode=coordinate_mode,
        detection_succeeded=bool(detection_succeeded),
        used_fallback_quad=bool(used_fallback_quad),
        reprojection_error_px=float(reproj_err),
        normalized_condition_number=float(cond_norm),
        min_denominator_ratio=float(w_ratio),
        timing_ms=float(elapsed_ms),
        notes=tuple(notes),
    )


def warp_perspective(
    image: np.ndarray,
    corners: Any,
    *,
    output_size: tuple[int, int] | None = None,
    config: dict[str, Any] | None = None,
    output_aspect_ratio: str | None = None,
    orientation_policy: str = "auto",
    interpolation: str | None = None,
    border_mode: str | None = None,
    rotation_degrees: int = 0,
    validate_input_order: bool = False,
    artifacts: PipelineArtifacts | None = None,
) -> TransformationResult:
    """Order 4 corners in ``image`` pixel space and warp ``image`` via 4-point homography.

    Corner validation thresholds operate strictly in ``image`` pixel space.
    ``image`` and ``corners`` are never mutated, and ``artifacts.warped_raw`` is
    updated only if the entire transformation succeeds.
    """
    return _warp_ordered_impl(
        image,
        corners,
        output_size=output_size,
        config=config,
        output_aspect_ratio=output_aspect_ratio,
        orientation_policy=orientation_policy,
        interpolation=interpolation,
        border_mode=border_mode,
        rotation_degrees=rotation_degrees,
        validate_input_order=validate_input_order,
        coordinate_mode="origin",
        detection_succeeded=True,
        used_fallback_quad=False,
        artifacts=artifacts,
    )


def warp_from_detection(
    frame: PreprocessedFrame,
    detection: DetectionResult,
    *,
    config: dict[str, Any] | None = None,
    output_aspect_ratio: str | None = None,
    orientation_policy: str = "auto",
    interpolation: str | None = None,
    border_mode: str | None = None,
    rotation_degrees: int = 0,
    coordinate_mode: str = "origin",
    allow_fallback_quad: bool = False,
    artifacts: PipelineArtifacts | None = None,
) -> TransformationResult:
    """Map detected working-frame corners to full resolution and warp ``frame.full_res_bgr``.

    Always maps ``corners_working`` to full-resolution coordinates *before* applying
    corner ordering and full-resolution validation thresholds. Uses ``'origin'``
    mapping by default, validates Phase 5 detection/fallback state consistency, and
    leaves ``detection``, ``frame``, and failed ``artifacts.warped_raw`` untouched.
    """
    if not isinstance(frame, PreprocessedFrame):
        raise GeometryError(
            f"Expected PreprocessedFrame instance, got {type(frame).__name__}."
        )
    if not isinstance(detection, DetectionResult):
        raise GeometryError(
            f"Expected DetectionResult instance, got {type(detection).__name__}."
        )
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, got {type(artifacts).__name__}."
        )
    _validate_warp_image(frame.full_res_bgr, name="frame.full_res_bgr")

    full_res_corners, det_succeeded, used_fallback = resolve_full_res_corners(
        detection,
        frame=frame,
        coordinate_mode=coordinate_mode,
        allow_fallback_quad=allow_fallback_quad,
    )

    extra_notes: tuple[str, ...] = ()
    if used_fallback:
        extra_notes = (
            "fallback_quad_used: detection failed (success=False); warped manual inset fallback quad",
        )

    return _warp_ordered_impl(
        frame.full_res_bgr,
        full_res_corners,
        output_size=None,
        config=config,
        output_aspect_ratio=output_aspect_ratio,
        orientation_policy=orientation_policy,
        interpolation=interpolation,
        border_mode=border_mode,
        rotation_degrees=rotation_degrees,
        validate_input_order=False,
        coordinate_mode=coordinate_mode,
        detection_succeeded=det_succeeded,
        used_fallback_quad=used_fallback,
        extra_notes=extra_notes,
        artifacts=artifacts,
    )


__all__ = [
    "TransformationResult",
    "build_destination_rectangle",
    "compute_perspective_matrix",
    "rotate_warped_image",
    "warp_perspective",
    "warp_from_detection",
]
