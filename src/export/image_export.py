"""PNG and JPEG document image export and atomic file publication (Phase 10).

Converts validated OpenCV/NumPy document images (or ``TransformationResult``,
``EnhancementResult``, and ``ScanResult`` objects) into Pillow images without
mutating inputs, encodes PNG and JPEG payloads with print DPI metadata, and
publishes files atomically to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import io
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.transformation.perspective import TransformationResult
from src.utils.config import get_config_value, load_config
from src.utils.exceptions import (
    ConfigurationError,
    ExportError,
    InvalidImageError,
)
from src.utils.logger import get_logger
from src.utils.paths import get_project_root
from src.utils.types import (
    EnhancementResult,
    PipelineArtifacts,
    ScanResult,
)

logger = get_logger(__name__)

ExportSource = np.ndarray | TransformationResult | EnhancementResult | ScanResult

DEFAULT_IMAGE_FORMAT: str = "png"
SUPPORTED_IMAGE_FORMATS: tuple[str, ...] = ("png", "jpeg")

_IMAGE_FORMAT_ALIASES: dict[str, str] = {
    "png": "png",
    "jpeg": "jpeg",
    "jpg": "jpeg",
}
_IMAGE_EXTENSION_MAP: dict[str, str] = {
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
}
_DEFAULT_EXTENSION_FOR_FORMAT: dict[str, str] = {
    "png": ".png",
    "jpeg": ".jpg",
    "pdf": ".pdf",
}
_VALID_JPEG_SUBSAMPLING: frozenset[int] = frozenset({0, 1, 2})
_FORBIDDEN_FILENAME_CHARS: frozenset[str] = frozenset('<>:"/\\|?*')


@dataclass(slots=True)
class ImageExportResult:
    """Result returned by single-image PNG or JPEG export operations."""

    format: str
    data: bytes
    output_path: Path | None
    size_bytes: int
    dpi: int
    dimensions: tuple[int, int]
    color_mode: str
    timing_ms: float
    parameters: dict[str, Any]


def _is_int(value: Any) -> bool:
    """Return True if value is an integer (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller configuration dictionary or load the validated default config."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _validate_artifacts(artifacts: PipelineArtifacts | None) -> None:
    """Validate optional PipelineArtifacts container before export."""
    if artifacts is not None and not isinstance(artifacts, PipelineArtifacts):
        raise InvalidImageError(
            f"artifacts must be a PipelineArtifacts instance or None, "
            f"got {type(artifacts).__name__}."
        )


def _record_export_timing(artifacts: PipelineArtifacts | None, elapsed_ms: float) -> None:
    """Atomically record export stage timing in PipelineArtifacts upon success."""
    if artifacts is not None:
        artifacts.stage_timings_ms["export"] = float(elapsed_ms)


def _validate_positive_int(value: Any, *, field_name: str) -> int:
    """Validate a strict positive integer (excluding bool)."""
    if not _is_int(value) or value <= 0:
        raise ConfigurationError(f"{field_name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_int_range(
    value: Any,
    *,
    field_name: str,
    minimum: int,
    maximum: int,
) -> int:
    """Validate a strict integer in [minimum, maximum] (excluding bool)."""
    if not _is_int(value) or not (minimum <= value <= maximum):
        raise ConfigurationError(
            f"{field_name} must be an integer in [{minimum}, {maximum}], got {value!r}."
        )
    return int(value)


def _validate_bool(value: Any, *, field_name: str) -> bool:
    """Validate a strict boolean parameter."""
    if not isinstance(value, bool):
        raise ConfigurationError(f"{field_name} must be a boolean, got {value!r}.")
    return value


def _validate_filename_prefix(prefix: Any) -> str:
    """Validate default filename prefix has no separators or forbidden characters."""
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
    return prefix


def _validate_output_dir(output_dir: Any) -> str:
    """Validate configured export.output_dir string."""
    if not isinstance(output_dir, str) or not output_dir.strip() or "\x00" in output_dir:
        raise ConfigurationError(
            f"export.output_dir must be a non-empty string, got {output_dir!r}."
        )
    return output_dir


def resolve_export_image(source: ExportSource) -> np.ndarray:
    """Extract and validate a uint8 2D grayscale or (H, W, 3) BGR array from source.

    Accepts a raw ``numpy.ndarray``, ``TransformationResult``, ``EnhancementResult``,
    or ``ScanResult`` (using ``ScanResult.final_image``) without mutating inputs.
    """
    if source is None:
        raise InvalidImageError("Export image source cannot be None.")

    if isinstance(source, ScanResult):
        raw = source.final_image
        if raw is None:
            raise InvalidImageError(
                "ScanResult has no final_image (neither enhancement nor warped_image is set)."
            )
        name = "ScanResult.final_image"
    elif isinstance(source, EnhancementResult):
        raw = source.image
        name = "EnhancementResult.image"
    elif isinstance(source, TransformationResult):
        raw = source.image
        name = "TransformationResult.image"
    else:
        raw = source
        name = "image"

    if not isinstance(raw, np.ndarray):
        raise InvalidImageError(
            f"Expected {name} to be numpy.ndarray, got {type(raw).__name__}."
        )
    if raw.size == 0:
        raise InvalidImageError(f"Export image '{name}' is empty.")
    if raw.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 {name} array, got dtype={raw.dtype}."
        )
    if not (raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] == 3)):
        raise InvalidImageError(
            f"Expected 2D grayscale or (H, W, 3) BGR {name}, got shape {raw.shape}."
        )
    if int(raw.shape[0]) < 1 or int(raw.shape[1]) < 1:
        raise InvalidImageError(f"Export image '{name}' has invalid dimensions {raw.shape}.")
    return raw


def numpy_to_pil_image(image: np.ndarray) -> Image.Image:
    """Convert a validated uint8 2D grayscale or (H, W, 3) BGR array to Pillow Image."""
    arr = resolve_export_image(image)
    if arr.ndim == 2:
        contig = np.ascontiguousarray(arr, dtype=np.uint8)
        return Image.fromarray(contig, mode="L")
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB")


def _validate_raw_output_path(output_path: Path | str) -> tuple[Path, bool]:
    """Validate output_path type/content and detect explicit directory intent."""
    if not isinstance(output_path, (Path, str)):
        raise ExportError(
            f"output_path must be a Path, str, or None, got {type(output_path).__name__}."
        )
    raw_str = str(output_path)
    if not raw_str.strip() or "\x00" in raw_str:
        raise ExportError(f"Invalid output_path: {output_path!r}.")

    is_trailing_dir = isinstance(output_path, str) and output_path.endswith(("/", "\\"))
    path_obj = Path(output_path)
    is_existing_dir = path_obj.exists() and path_obj.is_dir()
    return path_obj, (is_trailing_dir or is_existing_dir)


def resolve_image_export_format(
    fmt: str | None,
    output_path: Path | str | None = None,
) -> str:
    """Resolve image export format ('png' or 'jpeg') without defaulting to 'pdf'.

    Rules:
      - Explicit ``fmt`` accepts 'png', 'jpeg', or 'jpg' (normalized to 'jpeg').
        Unsupported formats (including 'pdf') raise ``ExportError``.
      - When ``fmt is None`` and ``output_path`` is a file path with an extension,
        infers format from '.png', '.jpg', or '.jpeg'. Unsupported extensions raise
        ``ExportError``.
      - Explicit ``fmt`` conflicting with the file extension raises ``ExportError``.
      - When neither ``fmt`` nor an extension is available, falls back to 'png'.
    """
    norm_fmt: str | None = None
    if fmt is not None:
        if not isinstance(fmt, str):
            raise ExportError(
                f"Image export format must be a string ('png' or 'jpeg'), got {type(fmt).__name__}."
            )
        cleaned = fmt.strip().lower()
        if cleaned not in _IMAGE_FORMAT_ALIASES:
            raise ExportError(
                f"Unsupported image export format {fmt!r}; supported formats are 'png' and 'jpeg'."
            )
        norm_fmt = _IMAGE_FORMAT_ALIASES[cleaned]

    if output_path is not None:
        path_obj, is_dir_target = _validate_raw_output_path(output_path)
        if not is_dir_target:
            ext = path_obj.suffix.lower()
            if ext:
                if ext not in _IMAGE_EXTENSION_MAP:
                    raise ExportError(
                        f"Unsupported image file extension '{ext}' for '{path_obj}'; "
                        "supported extensions are '.png', '.jpg', and '.jpeg'.",
                        context={"output_path": str(path_obj), "extension": ext},
                    )
                ext_fmt = _IMAGE_EXTENSION_MAP[ext]
                if norm_fmt is not None and norm_fmt != ext_fmt:
                    raise ExportError(
                        f"Explicit format '{norm_fmt}' conflicts with output file extension '{ext}'.",
                        context={
                            "format": norm_fmt,
                            "output_path": str(path_obj),
                            "extension": ext,
                        },
                    )
                return ext_fmt

    return norm_fmt if norm_fmt is not None else DEFAULT_IMAGE_FORMAT


def _generate_unique_filename(directory: Path, prefix: str, extension: str) -> Path:
    """Generate a non-colliding timestamped output filename inside directory."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = directory / f"{prefix}_{stamp}{extension}"
    counter = 1
    while candidate.exists():
        candidate = directory / f"{prefix}_{stamp}_{counter}{extension}"
        counter += 1
    return candidate


def resolve_output_file_path(
    output_path: Path | str | None,
    *,
    default_ext: str,
    allowed_extensions: frozenset[str],
    config: dict[str, Any],
) -> Path:
    """Resolve destination file path, auto-generating filenames for None/directories."""
    prefix = _validate_filename_prefix(
        get_config_value(config, "export.default_filename_prefix", "scan")
    )

    if output_path is None:
        raw_out_dir = _validate_output_dir(
            get_config_value(config, "export.output_dir", "exports")
        )
        out_dir = Path(raw_out_dir)
        if not out_dir.is_absolute():
            out_dir = get_project_root() / out_dir
        if out_dir.exists() and not out_dir.is_dir():
            raise ExportError(
                f"Configured export.output_dir is not a directory: {out_dir}",
                context={"output_dir": str(out_dir)},
            )
        return _generate_unique_filename(out_dir, prefix, default_ext)

    path_obj, is_dir_target = _validate_raw_output_path(output_path)
    if is_dir_target:
        if path_obj.exists() and not path_obj.is_dir():
            raise ExportError(
                f"Destination directory path is not a directory: {path_obj}",
                context={"output_path": str(path_obj)},
            )
        return _generate_unique_filename(path_obj, prefix, default_ext)

    ext = path_obj.suffix.lower()
    if not ext:
        target = path_obj.with_name(f"{path_obj.name}{default_ext}")
    elif ext not in allowed_extensions:
        raise ExportError(
            f"Unsupported output extension '{ext}' for '{path_obj}'; "
            f"allowed: {sorted(allowed_extensions)}.",
            context={"output_path": str(path_obj), "extension": ext},
        )
    else:
        target = path_obj

    if target.parent.exists() and not target.parent.is_dir():
        raise ExportError(
            f"Parent path is not a directory: {target.parent}",
            context={"output_path": str(target)},
        )
    return target


def write_bytes_atomically(
    data: bytes,
    target_path: Path,
    *,
    overwrite: bool = True,
) -> Path:
    """Atomically write encoded bytes to target_path via a same-directory temporary file.

    - ``overwrite=True`` publishes via ``os.replace(tmp_path, target)``.
    - ``overwrite=False`` publishes via ``os.link(tmp_path, target)`` only (never
      falling back to ``O_EXCL`` direct writing or ``os.replace``). If hard-link
      creation fails or the destination exists, ``ExportError`` is raised with the
      original exception chained and the temporary file is removed.
    """
    _validate_bool(overwrite, field_name="overwrite")
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise ExportError("Cannot write empty export payload to disk.")

    target = Path(target_path)
    if target.exists():
        if target.is_dir():
            raise ExportError(
                f"Destination path is an existing directory, not a file: {target}",
                context={"output_path": str(target)},
            )
        if not overwrite:
            raise ExportError(
                f"Destination file already exists and overwrite=False: {target}",
                context={"output_path": str(target)},
            )

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(
            f"Failed to create output directory '{target.parent}': {exc}",
            context={"output_path": str(target)},
        ) from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        if overwrite:
            os.replace(tmp_path, target)
            tmp_path = None
        else:
            try:
                os.link(tmp_path, target)
            except FileExistsError as exc:
                raise ExportError(
                    f"Destination file already exists and overwrite=False: {target}",
                    context={"output_path": str(target)},
                ) from exc
            except (OSError, NotImplementedError) as exc:
                raise ExportError(
                    f"Atomic no-clobber publication failed via hard link for '{target}': {exc}",
                    context={"output_path": str(target)},
                ) from exc
    except ExportError:
        raise
    except OSError as exc:
        raise ExportError(
            f"Failed to publish export file '{target}': {exc}",
            context={"output_path": str(target)},
        ) from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return target


def _encode_image_payload(
    pil_img: Image.Image,
    *,
    fmt: str,
    dpi: int,
    compression_level: int,
    png_optimize: bool,
    jpeg_quality: int,
    jpeg_optimize: bool,
    jpeg_subsampling: int,
) -> tuple[bytes, dict[str, Any]]:
    """Encode a Pillow Image ('L' or 'RGB') to PNG or JPEG bytes."""
    buf = io.BytesIO()
    if fmt == "png":
        params: dict[str, Any] = {
            "dpi": (dpi, dpi),
            "compress_level": compression_level,
            "optimize": png_optimize,
        }
        try:
            pil_img.save(
                buf,
                format="PNG",
                dpi=(dpi, dpi),
                compress_level=compression_level,
                optimize=png_optimize,
            )
        except (OSError, ValueError) as exc:
            raise ExportError(f"Failed to encode PNG image: {exc}") from exc
    else:
        params = {
            "dpi": (dpi, dpi),
            "quality": jpeg_quality,
            "optimize": jpeg_optimize,
            "subsampling": jpeg_subsampling,
        }
        try:
            pil_img.save(
                buf,
                format="JPEG",
                dpi=(dpi, dpi),
                quality=jpeg_quality,
                optimize=jpeg_optimize,
                subsampling=jpeg_subsampling,
            )
        except (OSError, ValueError) as exc:
            raise ExportError(f"Failed to encode JPEG image: {exc}") from exc

    payload = buf.getvalue()
    if not payload:
        raise ExportError(f"Encoded {fmt.upper()} payload is unexpectedly empty.")
    return payload, params


def _resolve_image_codec_options(
    cfg: dict[str, Any],
    *,
    dpi: int | None,
    compression_level: int | None,
    optimize: bool | None,
    quality: int | None,
    subsampling: int | None,
) -> tuple[int, int, bool, int, bool, int]:
    """Resolve and validate PNG/JPEG codec options from overrides and config."""
    eff_dpi = _validate_positive_int(
        dpi if dpi is not None else get_config_value(cfg, "export.dpi", 300),
        field_name="export.dpi",
    )
    eff_comp = _validate_int_range(
        compression_level
        if compression_level is not None
        else get_config_value(cfg, "export.png.compression_level", 6),
        field_name="export.png.compression_level",
        minimum=0,
        maximum=9,
    )
    eff_png_opt = _validate_bool(
        optimize
        if optimize is not None
        else get_config_value(cfg, "export.png.optimize", True),
        field_name="export.png.optimize",
    )
    eff_quality = _validate_int_range(
        quality
        if quality is not None
        else get_config_value(cfg, "export.jpeg.quality", 92),
        field_name="export.jpeg.quality",
        minimum=1,
        maximum=100,
    )
    eff_jpg_opt = _validate_bool(
        optimize
        if optimize is not None
        else get_config_value(cfg, "export.jpeg.optimize", True),
        field_name="export.jpeg.optimize",
    )
    eff_sub = (
        subsampling
        if subsampling is not None
        else get_config_value(cfg, "export.jpeg.subsampling", 0)
    )
    if not _is_int(eff_sub) or eff_sub not in _VALID_JPEG_SUBSAMPLING:
        raise ConfigurationError(
            f"export.jpeg.subsampling must be 0, 1, or 2, got {eff_sub!r}."
        )
    return eff_dpi, eff_comp, eff_png_opt, eff_quality, eff_jpg_opt, int(eff_sub)


def export_image_bytes(
    source: ExportSource,
    *,
    fmt: str | None = None,
    dpi: int | None = None,
    compression_level: int | None = None,
    optimize: bool | None = None,
    quality: int | None = None,
    subsampling: int | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> ImageExportResult:
    """Encode an image source into PNG or JPEG bytes with DPI metadata."""
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    eff_fmt = resolve_image_export_format(fmt, output_path=None)
    eff_dpi, eff_comp, eff_png_opt, eff_quality, eff_jpg_opt, eff_sub = (
        _resolve_image_codec_options(
            cfg,
            dpi=dpi,
            compression_level=compression_level,
            optimize=optimize,
            quality=quality,
            subsampling=subsampling,
        )
    )

    pil_img = numpy_to_pil_image(resolve_export_image(source))
    try:
        payload, params = _encode_image_payload(
            pil_img,
            fmt=eff_fmt,
            dpi=eff_dpi,
            compression_level=eff_comp,
            png_optimize=eff_png_opt,
            jpeg_quality=eff_quality,
            jpeg_optimize=eff_jpg_opt,
            jpeg_subsampling=eff_sub,
        )
        width, height = int(pil_img.size[0]), int(pil_img.size[1])
        color_mode = str(pil_img.mode)
    finally:
        pil_img.close()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_export_timing(artifacts, elapsed_ms)
    return ImageExportResult(
        format=eff_fmt,
        data=payload,
        output_path=None,
        size_bytes=len(payload),
        dpi=eff_dpi,
        dimensions=(width, height),
        color_mode=color_mode,
        timing_ms=float(elapsed_ms),
        parameters=params,
    )


def export_image(
    source: ExportSource,
    output_path: Path | str | None = None,
    *,
    fmt: str | None = None,
    overwrite: bool = True,
    dpi: int | None = None,
    compression_level: int | None = None,
    optimize: bool | None = None,
    quality: int | None = None,
    subsampling: int | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> ImageExportResult:
    """Export an image source as PNG or JPEG and publish it atomically to disk."""
    _validate_artifacts(artifacts)
    _validate_bool(overwrite, field_name="overwrite")
    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    eff_fmt = resolve_image_export_format(fmt, output_path=output_path)
    eff_dpi, eff_comp, eff_png_opt, eff_quality, eff_jpg_opt, eff_sub = (
        _resolve_image_codec_options(
            cfg,
            dpi=dpi,
            compression_level=compression_level,
            optimize=optimize,
            quality=quality,
            subsampling=subsampling,
        )
    )

    allowed_exts = frozenset(
        ext for ext, mapped_fmt in _IMAGE_EXTENSION_MAP.items() if mapped_fmt == eff_fmt
    )
    target = resolve_output_file_path(
        output_path,
        default_ext=_DEFAULT_EXTENSION_FOR_FORMAT[eff_fmt],
        allowed_extensions=allowed_exts,
        config=cfg,
    )

    pil_img = numpy_to_pil_image(resolve_export_image(source))
    try:
        payload, params = _encode_image_payload(
            pil_img,
            fmt=eff_fmt,
            dpi=eff_dpi,
            compression_level=eff_comp,
            png_optimize=eff_png_opt,
            jpeg_quality=eff_quality,
            jpeg_optimize=eff_jpg_opt,
            jpeg_subsampling=eff_sub,
        )
        width, height = int(pil_img.size[0]), int(pil_img.size[1])
        color_mode = str(pil_img.mode)
    finally:
        pil_img.close()

    published_path = write_bytes_atomically(payload, target, overwrite=overwrite)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_export_timing(artifacts, elapsed_ms)
    return ImageExportResult(
        format=eff_fmt,
        data=payload,
        output_path=published_path,
        size_bytes=len(payload),
        dpi=eff_dpi,
        dimensions=(width, height),
        color_mode=color_mode,
        timing_ms=float(elapsed_ms),
        parameters=params,
    )


def export_png(
    source: ExportSource,
    output_path: Path | str | None = None,
    *,
    overwrite: bool = True,
    dpi: int | None = None,
    compression_level: int | None = None,
    optimize: bool | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> ImageExportResult:
    """Convenience wrapper exporting a document image strictly as PNG."""
    return export_image(
        source,
        output_path,
        fmt="png",
        overwrite=overwrite,
        dpi=dpi,
        compression_level=compression_level,
        optimize=optimize,
        config=config,
        artifacts=artifacts,
    )


def export_jpeg(
    source: ExportSource,
    output_path: Path | str | None = None,
    *,
    overwrite: bool = True,
    dpi: int | None = None,
    quality: int | None = None,
    optimize: bool | None = None,
    subsampling: int | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> ImageExportResult:
    """Convenience wrapper exporting a document image strictly as JPEG."""
    return export_image(
        source,
        output_path,
        fmt="jpeg",
        overwrite=overwrite,
        dpi=dpi,
        quality=quality,
        optimize=optimize,
        subsampling=subsampling,
        config=config,
        artifacts=artifacts,
    )


__all__ = [
    "DEFAULT_IMAGE_FORMAT",
    "SUPPORTED_IMAGE_FORMATS",
    "ExportSource",
    "ImageExportResult",
    "resolve_export_image",
    "numpy_to_pil_image",
    "resolve_image_export_format",
    "resolve_output_file_path",
    "write_bytes_atomically",
    "export_image_bytes",
    "export_image",
    "export_png",
    "export_jpeg",
]
