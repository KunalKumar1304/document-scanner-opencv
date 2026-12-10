"""Streamlit session-state management for the Document Scanner application.

Centralizes ``st.session_state`` keys, configuration defaults, cached
``DocumentScannerPipeline`` and ``DocumentExportManager`` lifecycles,
cursor-safe upload fingerprinting, atomic temporary-pipeline upload replacement,
pending-vs-applied option tracking, draft working-space corner coordinates,
two-scope resets, and scanner exception formatting.

This module intentionally avoids importing ``cv2`` or executing Streamlit UI
elements at import time so package imports remain safe and side-effect free.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
import copy
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from src.export import DocumentExportManager
from src.scanner import DocumentScannerPipeline
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    ExportError,
    GeometryError,
    ImageLoadError,
    InvalidImageError,
    ScannerError,
)
from src.utils.logger import get_logger
from src.utils.types import ImageMetadata

logger = get_logger(__name__)


class SessionKeys:
    """Canonical ``st.session_state`` keys used across all application views."""

    APP_CONFIG = "app_config"
    SCANNER_PIPELINE = "scanner_pipeline"
    EXPORT_MANAGER = "export_manager"
    UPLOAD_SIGNATURE = "upload_signature"
    LAST_UPLOAD_ERROR = "last_upload_error"
    PENDING_DETECTION_OPTIONS = "pending_detection_options"
    APPLIED_DETECTION_OPTIONS = "applied_detection_options"
    PENDING_WARP_OPTIONS = "pending_warp_options"
    APPLIED_WARP_OPTIONS = "applied_warp_options"
    PENDING_ENHANCEMENT_OPTIONS = "pending_enhancement_options"
    APPLIED_ENHANCEMENT_OPTIONS = "applied_enhancement_options"
    DRAFT_CORNERS_WORKING = "draft_corners_working"
    DRAFT_CORNERS_VERSION = "draft_corners_version"
    PAGE_OBJECTS = "page_objects"


UploadSignature = tuple[str, int, str]


@dataclass(slots=True)
class UploadPreparationResult:
    """Structured outcome returned by :func:`try_prepare_upload_atomically`."""

    prepared: bool
    skipped_duplicate: bool
    error_message: str | None = None
    metadata: ImageMetadata | None = None
    signature: UploadSignature | None = None


class _NamedBytesIO(io.BytesIO):
    """In-memory binary stream carrying a filename for backend extension checks."""

    def __init__(self, data: bytes, *, name: str) -> None:
        super().__init__(data)
        self.name = name


def _resolve_state(
    state: MutableMapping[str, Any] | None = None,
) -> MutableMapping[str, Any]:
    """Return the caller-supplied state mapping or Streamlit's ``session_state``."""
    return state if state is not None else st.session_state


def default_detection_options(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return default detection UI options aligned with ``DocumentScannerPipeline``."""
    _ = config
    return {
        "include_sobel": False,
        "coordinate_mode": "origin",
    }


def default_warp_options(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return default perspective-scan UI options derived from ``config.yaml``."""
    cfg = config or {}
    return {
        "output_aspect_ratio": str(
            get_config_value(cfg, "transformation.output_aspect_ratio", "auto")
        ),
        "orientation_policy": "auto",
        "interpolation": str(
            get_config_value(cfg, "transformation.interpolation", "INTER_LINEAR")
        ),
        "border_mode": str(
            get_config_value(cfg, "transformation.border_mode", "BORDER_REPLICATE")
        ),
        "coordinate_mode": "origin",
        "allow_fallback_quad": False,
    }


def default_enhancement_options(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return default classical enhancement UI options derived from ``config.yaml``."""
    cfg = config or {}
    raw_grid = get_config_value(cfg, "enhancement.clahe.tile_grid_size", [8, 8])
    tile_grid = [int(raw_grid[0]), int(raw_grid[1])] if len(raw_grid) == 2 else [8, 8]
    return {
        "mode": str(get_config_value(cfg, "enhancement.default_mode", "adaptive_gaussian")),
        "shadow_correction": bool(
            get_config_value(cfg, "enhancement.shadow_correction.enabled_by_default", False)
        ),
        "despeckle": False,
        "min_speckle_area": 4,
        "preserve_color_clahe": True,
        "clahe_clip_limit": float(get_config_value(cfg, "enhancement.clahe.clip_limit", 2.0)),
        "clahe_tile_grid_size": tile_grid,
        "adaptive_block_size_mode": str(
            get_config_value(cfg, "enhancement.adaptive_threshold.block_size_mode", "dynamic")
        ),
        "adaptive_block_size": int(
            get_config_value(cfg, "enhancement.adaptive_threshold.block_size", 11)
        ),
        "adaptive_block_size_ratio": float(
            get_config_value(cfg, "enhancement.adaptive_threshold.block_size_ratio", 0.025)
        ),
        "adaptive_min_block_size": int(
            get_config_value(cfg, "enhancement.adaptive_threshold.min_block_size", 11)
        ),
        "adaptive_max_block_size": int(
            get_config_value(cfg, "enhancement.adaptive_threshold.max_block_size", 101)
        ),
        "adaptive_c_constant": float(
            get_config_value(cfg, "enhancement.adaptive_threshold.c_constant", 10)
        ),
        "adaptive_method": str(
            get_config_value(
                cfg,
                "enhancement.adaptive_threshold.adaptive_method",
                "ADAPTIVE_THRESH_GAUSSIAN_C",
            )
        ),
        "adaptive_threshold_type": str(
            get_config_value(
                cfg, "enhancement.adaptive_threshold.threshold_type", "THRESH_BINARY"
            )
        ),
        "otsu_thresh_type": str(
            get_config_value(cfg, "enhancement.otsu_threshold.thresh_type", "THRESH_BINARY")
        ),
        "brightness_alpha": float(
            get_config_value(cfg, "enhancement.brightness_contrast.alpha", 1.0)
        ),
        "brightness_beta": float(
            get_config_value(cfg, "enhancement.brightness_contrast.beta", 0)
        ),
        "dilation_kernel_size": int(
            get_config_value(cfg, "enhancement.shadow_correction.dilation_kernel_size", 7)
        ),
        "median_blur_ksize": int(
            get_config_value(cfg, "enhancement.shadow_correction.median_blur_ksize", 21)
        ),
    }


def ensure_session_state(
    config: dict[str, Any] | None = None,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> MutableMapping[str, Any]:
    """Initialize all required session-state entries idempotently."""
    st_map = _resolve_state(state)

    if SessionKeys.APP_CONFIG not in st_map or st_map[SessionKeys.APP_CONFIG] is None:
        resolved_cfg = copy.deepcopy(config) if config is not None else load_config(validate=True)
        st_map[SessionKeys.APP_CONFIG] = resolved_cfg

    cfg: dict[str, Any] = st_map[SessionKeys.APP_CONFIG]

    if (
        SessionKeys.SCANNER_PIPELINE not in st_map
        or not isinstance(st_map[SessionKeys.SCANNER_PIPELINE], DocumentScannerPipeline)
    ):
        st_map[SessionKeys.SCANNER_PIPELINE] = DocumentScannerPipeline(cfg)

    if (
        SessionKeys.EXPORT_MANAGER not in st_map
        or not isinstance(st_map[SessionKeys.EXPORT_MANAGER], DocumentExportManager)
    ):
        st_map[SessionKeys.EXPORT_MANAGER] = DocumentExportManager(config=cfg)

    if SessionKeys.UPLOAD_SIGNATURE not in st_map:
        st_map[SessionKeys.UPLOAD_SIGNATURE] = None
    if SessionKeys.LAST_UPLOAD_ERROR not in st_map:
        st_map[SessionKeys.LAST_UPLOAD_ERROR] = None

    if SessionKeys.PENDING_DETECTION_OPTIONS not in st_map:
        st_map[SessionKeys.PENDING_DETECTION_OPTIONS] = default_detection_options(cfg)
    if SessionKeys.APPLIED_DETECTION_OPTIONS not in st_map:
        st_map[SessionKeys.APPLIED_DETECTION_OPTIONS] = None

    if SessionKeys.PENDING_WARP_OPTIONS not in st_map:
        st_map[SessionKeys.PENDING_WARP_OPTIONS] = default_warp_options(cfg)
    if SessionKeys.APPLIED_WARP_OPTIONS not in st_map:
        st_map[SessionKeys.APPLIED_WARP_OPTIONS] = None

    if SessionKeys.PENDING_ENHANCEMENT_OPTIONS not in st_map:
        st_map[SessionKeys.PENDING_ENHANCEMENT_OPTIONS] = default_enhancement_options(cfg)
    if SessionKeys.APPLIED_ENHANCEMENT_OPTIONS not in st_map:
        st_map[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] = None

    if SessionKeys.DRAFT_CORNERS_WORKING not in st_map:
        st_map[SessionKeys.DRAFT_CORNERS_WORKING] = None
    if SessionKeys.DRAFT_CORNERS_VERSION not in st_map:
        st_map[SessionKeys.DRAFT_CORNERS_VERSION] = 0
    if SessionKeys.PAGE_OBJECTS not in st_map:
        st_map[SessionKeys.PAGE_OBJECTS] = {}

    return st_map


def get_config(state: MutableMapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the validated application configuration stored in session state."""
    st_map = ensure_session_state(state=state)
    return st_map[SessionKeys.APP_CONFIG]


def get_pipeline(state: MutableMapping[str, Any] | None = None) -> DocumentScannerPipeline:
    """Return the active :class:`DocumentScannerPipeline` from session state."""
    st_map = ensure_session_state(state=state)
    return st_map[SessionKeys.SCANNER_PIPELINE]


def get_export_manager(state: MutableMapping[str, Any] | None = None) -> DocumentExportManager:
    """Return the persistent :class:`DocumentExportManager` from session state."""
    st_map = ensure_session_state(state=state)
    return st_map[SessionKeys.EXPORT_MANAGER]


def format_scanner_error(exc: ScannerError) -> str:
    """Format a :class:`ScannerError` into a concise, user-facing message."""
    if isinstance(exc, ConfigurationError):
        prefix = "Configuration error"
    elif isinstance(exc, ImageLoadError):
        prefix = "Image load error"
    elif isinstance(exc, InvalidImageError):
        prefix = "Invalid image"
    elif isinstance(exc, DetectionFailedError):
        prefix = "Document detection failed"
    elif isinstance(exc, GeometryError):
        prefix = "Corner or perspective geometry error"
    elif isinstance(exc, ExportError):
        prefix = "Export error"
    else:
        prefix = "Scanner error"

    detail = exc.message.strip() if getattr(exc, "message", "").strip() else str(exc).strip()
    return f"{prefix}: {detail}" if detail else prefix


def _read_upload_bytes_without_advancing(uploaded_file: Any) -> tuple[bytes, str]:
    """Read uploaded bytes and filename without altering the source stream position."""
    raw_name = getattr(uploaded_file, "name", None)
    source_name = Path(str(raw_name)).name if raw_name else "<upload>"

    getvalue_fn = getattr(uploaded_file, "getvalue", None)
    if callable(getvalue_fn):
        data = getvalue_fn()
        if not isinstance(data, (bytes, bytearray)):
            raise ImageLoadError(
                f"Uploaded file '{source_name}' returned non-bytes buffer ({type(data).__name__})."
            )
        return bytes(data), source_name

    read_fn = getattr(uploaded_file, "read", None)
    if not callable(read_fn):
        raise ImageLoadError(
            f"Unsupported upload object of type {type(uploaded_file).__name__}."
        )

    is_seekable = False
    seekable_fn = getattr(uploaded_file, "seekable", None)
    if callable(seekable_fn):
        try:
            is_seekable = bool(seekable_fn())
        except (OSError, ValueError):
            is_seekable = False

    orig_pos: int | None = None
    if is_seekable:
        try:
            orig_pos = int(uploaded_file.tell())
            uploaded_file.seek(0)
        except (OSError, ValueError, AttributeError) as exc:
            raise ImageLoadError(
                f"Failed to position upload stream '{source_name}': {exc}"
            ) from exc

    try:
        data = read_fn()
        if not isinstance(data, (bytes, bytearray)):
            raise ImageLoadError(
                f"Upload stream '{source_name}' returned {type(data).__name__} instead of bytes."
            )
        return bytes(data), source_name
    finally:
        if is_seekable and orig_pos is not None:
            try:
                uploaded_file.seek(orig_pos)
            except (OSError, ValueError):
                pass


def compute_upload_fingerprint(
    uploaded_file: Any,
) -> tuple[UploadSignature, bytes, str]:
    """Return ``((filename, size_bytes, sha256_hex), raw_bytes, filename)`` cursor-safely."""
    raw_bytes, source_name = _read_upload_bytes_without_advancing(uploaded_file)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    signature: UploadSignature = (source_name, len(raw_bytes), digest)
    return signature, raw_bytes, source_name


def try_prepare_upload_atomically(
    uploaded_file: Any,
    *,
    state: MutableMapping[str, Any] | None = None,
    force: bool = False,
) -> UploadPreparationResult:
    """Prepare a newly uploaded file in a temporary pipeline before replacing state.

    If ``temp_pipeline.prepare()`` succeeds, the active pipeline and upload signature
    in ``state`` are replaced atomically while preserving ``export_manager``.
    If preparation fails with a ``ScannerError``, the previous valid pipeline and
    its cached results remain untouched.
    """
    st_map = ensure_session_state(state=state)
    cfg = st_map[SessionKeys.APP_CONFIG]

    try:
        signature, raw_bytes, source_name = compute_upload_fingerprint(uploaded_file)
    except ScannerError as exc:
        msg = format_scanner_error(exc)
        logger.warning("Upload fingerprint failed: %s", msg)
        st_map[SessionKeys.LAST_UPLOAD_ERROR] = msg
        return UploadPreparationResult(prepared=False, skipped_duplicate=False, error_message=msg)

    if not force and st_map.get(SessionKeys.UPLOAD_SIGNATURE) == signature:
        return UploadPreparationResult(
            prepared=False,
            skipped_duplicate=True,
            error_message=None,
            metadata=st_map[SessionKeys.SCANNER_PIPELINE].frame.metadata
            if st_map[SessionKeys.SCANNER_PIPELINE].frame is not None
            else None,
            signature=signature,
        )

    temp_pipeline = DocumentScannerPipeline(cfg)
    named_stream = _NamedBytesIO(raw_bytes, name=source_name)
    try:
        frame = temp_pipeline.prepare(named_stream)
    except ScannerError as exc:
        msg = format_scanner_error(exc)
        logger.warning("Atomic upload preparation failed for '%s': %s", source_name, msg)
        st_map[SessionKeys.LAST_UPLOAD_ERROR] = msg
        return UploadPreparationResult(
            prepared=False,
            skipped_duplicate=False,
            error_message=msg,
            signature=signature,
        )

    # Atomic state commit: only reached once temp_pipeline.prepare() succeeds.
    st_map[SessionKeys.SCANNER_PIPELINE] = temp_pipeline
    st_map[SessionKeys.UPLOAD_SIGNATURE] = signature
    st_map[SessionKeys.LAST_UPLOAD_ERROR] = None
    st_map[SessionKeys.APPLIED_DETECTION_OPTIONS] = None
    st_map[SessionKeys.APPLIED_WARP_OPTIONS] = None
    st_map[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] = None
    st_map[SessionKeys.DRAFT_CORNERS_WORKING] = None
    st_map[SessionKeys.DRAFT_CORNERS_VERSION] = int(st_map.get(SessionKeys.DRAFT_CORNERS_VERSION, 0)) + 1

    return UploadPreparationResult(
        prepared=True,
        skipped_duplicate=False,
        error_message=None,
        metadata=frame.metadata,
        signature=signature,
    )


def sync_draft_corners_from_pipeline(
    *,
    state: MutableMapping[str, Any] | None = None,
    bump_version: bool = True,
) -> np.ndarray | None:
    """Copy active ``current_detection.corners_working`` into draft corner state."""
    st_map = ensure_session_state(state=state)
    pipeline: DocumentScannerPipeline = st_map[SessionKeys.SCANNER_PIPELINE]
    det = pipeline.current_detection
    if det is None or det.corners_working is None:
        st_map[SessionKeys.DRAFT_CORNERS_WORKING] = None
    else:
        st_map[SessionKeys.DRAFT_CORNERS_WORKING] = np.array(
            det.corners_working, dtype=np.float64, copy=True
        )
    if bump_version:
        st_map[SessionKeys.DRAFT_CORNERS_VERSION] = (
            int(st_map.get(SessionKeys.DRAFT_CORNERS_VERSION, 0)) + 1
        )
    return st_map[SessionKeys.DRAFT_CORNERS_WORKING]


def set_draft_corners(
    corners: Any,
    *,
    state: MutableMapping[str, Any] | None = None,
    bump_version: bool = False,
) -> np.ndarray:
    """Update working-space draft corners in session state without mutating backend."""
    st_map = ensure_session_state(state=state)
    pts = np.array(corners, dtype=np.float64, copy=True)
    if pts.shape != (4, 2):
        raise GeometryError(f"Expected (4, 2) draft corners array, got shape {pts.shape}.")
    st_map[SessionKeys.DRAFT_CORNERS_WORKING] = pts
    if bump_version:
        st_map[SessionKeys.DRAFT_CORNERS_VERSION] = (
            int(st_map.get(SessionKeys.DRAFT_CORNERS_VERSION, 0)) + 1
        )
    return pts


def _has_pending_option_changes(
    *,
    st_map: MutableMapping[str, Any],
    prerequisite_ready: bool,
    pending_key: str,
    applied_key: str,
    has_applied_result: bool,
    default_factory: Callable[[dict[str, Any] | None], dict[str, Any]],
) -> bool:
    """Compare pending options against applied options, or config defaults if unapplied."""
    if not prerequisite_ready:
        return False
    cfg = st_map[SessionKeys.APP_CONFIG]
    pending = st_map.get(pending_key)
    applied = st_map.get(applied_key)
    baseline = applied if (applied is not None and has_applied_result) else default_factory(cfg)
    return bool(pending != baseline)


def has_pending_detection_changes(state: MutableMapping[str, Any] | None = None) -> bool:
    """Return True when detection options differ from applied options or defaults."""
    st_map = ensure_session_state(state=state)
    pipeline: DocumentScannerPipeline = st_map[SessionKeys.SCANNER_PIPELINE]
    return _has_pending_option_changes(
        st_map=st_map,
        prerequisite_ready=pipeline.frame is not None,
        pending_key=SessionKeys.PENDING_DETECTION_OPTIONS,
        applied_key=SessionKeys.APPLIED_DETECTION_OPTIONS,
        has_applied_result=pipeline.initial_detection is not None,
        default_factory=default_detection_options,
    )


def has_pending_warp_changes(state: MutableMapping[str, Any] | None = None) -> bool:
    """Return True when pending warp options differ from applied options or defaults."""
    st_map = ensure_session_state(state=state)
    pipeline: DocumentScannerPipeline = st_map[SessionKeys.SCANNER_PIPELINE]
    return _has_pending_option_changes(
        st_map=st_map,
        prerequisite_ready=pipeline.frame is not None,
        pending_key=SessionKeys.PENDING_WARP_OPTIONS,
        applied_key=SessionKeys.APPLIED_WARP_OPTIONS,
        has_applied_result=pipeline.last_transformation is not None,
        default_factory=default_warp_options,
    )


def has_pending_enhancement_changes(state: MutableMapping[str, Any] | None = None) -> bool:
    """Return True when pending enhancement controls differ from applied options or defaults."""
    st_map = ensure_session_state(state=state)
    pipeline: DocumentScannerPipeline = st_map[SessionKeys.SCANNER_PIPELINE]
    return _has_pending_option_changes(
        st_map=st_map,
        prerequisite_ready=pipeline.last_transformation is not None,
        pending_key=SessionKeys.PENDING_ENHANCEMENT_OPTIONS,
        applied_key=SessionKeys.APPLIED_ENHANCEMENT_OPTIONS,
        has_applied_result=pipeline.last_enhancement is not None,
        default_factory=default_enhancement_options,
    )


def has_pending_corner_changes(state: MutableMapping[str, Any] | None = None) -> bool:
    """Return True when draft working corners differ from the pipeline's current corners."""
    st_map = ensure_session_state(state=state)
    pipeline: DocumentScannerPipeline = st_map[SessionKeys.SCANNER_PIPELINE]
    draft = st_map.get(SessionKeys.DRAFT_CORNERS_WORKING)
    det = pipeline.current_detection
    if draft is None or det is None or det.corners_working is None:
        return False
    try:
        draft_arr = np.asarray(draft, dtype=np.float64)
        curr_arr = np.asarray(det.corners_working, dtype=np.float64)
    except (TypeError, ValueError):
        return True
    if draft_arr.shape != (4, 2) or curr_arr.shape != (4, 2):
        return True
    return not bool(np.allclose(draft_arr, curr_arr, atol=1e-6, rtol=0.0))


def get_pending_status_summary(
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, bool]:
    """Return per-stage pending-change indicators for UI status banners."""
    return {
        "detection": has_pending_detection_changes(state),
        "warp": has_pending_warp_changes(state),
        "enhancement": has_pending_enhancement_changes(state),
        "corners": has_pending_corner_changes(state),
    }


def reset_active_document(
    *,
    state: MutableMapping[str, Any] | None = None,
) -> DocumentScannerPipeline:
    """Clear active uploaded image and scan state while keeping the export queue."""
    st_map = ensure_session_state(state=state)
    cfg = st_map[SessionKeys.APP_CONFIG]
    fresh_pipeline = DocumentScannerPipeline(cfg)

    st_map[SessionKeys.SCANNER_PIPELINE] = fresh_pipeline
    st_map[SessionKeys.UPLOAD_SIGNATURE] = None
    st_map[SessionKeys.LAST_UPLOAD_ERROR] = None
    st_map[SessionKeys.APPLIED_DETECTION_OPTIONS] = None
    st_map[SessionKeys.APPLIED_WARP_OPTIONS] = None
    st_map[SessionKeys.APPLIED_ENHANCEMENT_OPTIONS] = None
    st_map[SessionKeys.DRAFT_CORNERS_WORKING] = None
    st_map[SessionKeys.DRAFT_CORNERS_VERSION] = (
        int(st_map.get(SessionKeys.DRAFT_CORNERS_VERSION, 0)) + 1
    )
    return fresh_pipeline


def reset_entire_session(
    *,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Clear active document, clear multi-page export queue, and restore defaults."""
    st_map = ensure_session_state(state=state)
    cfg = st_map[SessionKeys.APP_CONFIG]

    reset_active_document(state=st_map)
    export_mgr: DocumentExportManager = st_map[SessionKeys.EXPORT_MANAGER]
    export_mgr.clear()

    st_map[SessionKeys.PENDING_DETECTION_OPTIONS] = default_detection_options(cfg)
    st_map[SessionKeys.PENDING_WARP_OPTIONS] = default_warp_options(cfg)
    st_map[SessionKeys.PENDING_ENHANCEMENT_OPTIONS] = default_enhancement_options(cfg)


__all__ = [
    "SessionKeys",
    "UploadSignature",
    "UploadPreparationResult",
    "default_detection_options",
    "default_warp_options",
    "default_enhancement_options",
    "ensure_session_state",
    "get_config",
    "get_pipeline",
    "get_export_manager",
    "format_scanner_error",
    "compute_upload_fingerprint",
    "try_prepare_upload_atomically",
    "sync_draft_corners_from_pipeline",
    "set_draft_corners",
    "has_pending_detection_changes",
    "has_pending_warp_changes",
    "has_pending_enhancement_changes",
    "has_pending_corner_changes",
    "get_pending_status_summary",
    "reset_active_document",
    "reset_entire_session",
]
