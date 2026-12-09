"""Safe, EXIF-aware image ingestion and validation for the Document Scanner.

Loads images from filesystem paths or binary buffers/streams using bounded
incremental reads, validates format/size/dimensions and Pillow decompression
bombs, normalizes EXIF orientations (tags 1-8) once at ingestion, and converts
supported 8-bit and 16-bit modes into contiguous uint8 BGR NumPy arrays.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, BinaryIO, Iterable
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, TiffImagePlugin

from src.utils.config import get_config_value, load_config
from src.utils.exceptions import (
    ConfigurationError,
    ImageLoadError,
    InvalidImageError,
)
from src.utils.logger import get_logger
from src.utils.types import ImageMetadata

logger = get_logger(__name__)

ImageSource = Path | str | bytes | bytearray | BinaryIO

_DEFAULT_ALLOWED_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
)
_DEFAULT_MAX_UPLOAD_SIZE_MB: float = 20.0
_DEFAULT_MIN_IMAGE_DIMENSION: int = 64
_DEFAULT_EXIF_AUTO_ORIENT: bool = True

_KNOWN_EXT_TO_PIL_FORMAT: dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
    ".gif": "GIF",
}

_EXIF_ORIENTATION_TAG = 274
_16BIT_UINT_MODES = {"I;16", "I;16L", "I;16B", "I;16N"}
_ALPHA_MODES = {"RGBA", "LA", "PA"}


def _is_real_number(value: Any) -> bool:
    """Return True if value is a finite int/float (excluding bool)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _resolve_config_dict(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return caller config or load validated default configuration."""
    if config is not None:
        if not isinstance(config, dict):
            raise ConfigurationError(
                f"config must be a dictionary, got {type(config).__name__}."
            )
        return config
    return load_config(validate=True)


def _resolve_loader_settings(
    config: dict[str, Any] | None,
    *,
    allowed_extensions: Iterable[str] | None,
    max_upload_size_mb: float | int | None,
    min_image_dimension: int | None,
    exif_auto_orient: bool | None,
) -> tuple[set[str], set[str], int, int, bool]:
    """Resolve and validate effective ingestion parameters from overrides/config."""
    cfg = _resolve_config_dict(config)

    raw_exts = (
        allowed_extensions
        if allowed_extensions is not None
        else get_config_value(cfg, "application.allowed_extensions", _DEFAULT_ALLOWED_EXTENSIONS)
    )
    if isinstance(raw_exts, (str, bytes)) or not isinstance(raw_exts, Iterable):
        raise ConfigurationError("application.allowed_extensions must be an iterable of extensions.")
    normalized_exts: set[str] = set()
    for ext in raw_exts:
        if not isinstance(ext, str) or not ext.strip():
            raise ConfigurationError(f"Invalid allowed extension entry: {ext!r}.")
        cleaned = ext.strip().lower()
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        normalized_exts.add(cleaned)
    if not normalized_exts:
        raise ConfigurationError("application.allowed_extensions must not be empty.")

    allowed_formats = {
        _KNOWN_EXT_TO_PIL_FORMAT[ext]
        for ext in normalized_exts
        if ext in _KNOWN_EXT_TO_PIL_FORMAT
    }
    if not allowed_formats:
        raise ConfigurationError(
            f"None of allowed_extensions {sorted(normalized_exts)} map to supported image formats."
        )

    raw_max_mb = (
        max_upload_size_mb
        if max_upload_size_mb is not None
        else get_config_value(cfg, "application.max_upload_size_mb", _DEFAULT_MAX_UPLOAD_SIZE_MB)
    )
    if not _is_real_number(raw_max_mb) or float(raw_max_mb) <= 0.0:
        raise ConfigurationError(
            f"application.max_upload_size_mb must be a finite number > 0, got {raw_max_mb!r}."
        )
    max_bytes = int(float(raw_max_mb) * 1024.0 * 1024.0)
    if max_bytes < 1:
        raise ConfigurationError(
            f"application.max_upload_size_mb ({raw_max_mb!r}) resolves to < 1 byte."
        )

    raw_min_dim = (
        min_image_dimension
        if min_image_dimension is not None
        else get_config_value(cfg, "preprocessing.min_image_dimension", _DEFAULT_MIN_IMAGE_DIMENSION)
    )
    if not isinstance(raw_min_dim, int) or isinstance(raw_min_dim, bool) or raw_min_dim < 16:
        raise ConfigurationError(
            f"preprocessing.min_image_dimension must be an integer >= 16, got {raw_min_dim!r}."
        )

    raw_auto_orient = (
        exif_auto_orient
        if exif_auto_orient is not None
        else get_config_value(cfg, "preprocessing.exif_auto_orient", _DEFAULT_EXIF_AUTO_ORIENT)
    )
    if not isinstance(raw_auto_orient, bool):
        raise ConfigurationError(
            f"preprocessing.exif_auto_orient must be a boolean, got {raw_auto_orient!r}."
        )

    return normalized_exts, allowed_formats, max_bytes, raw_min_dim, raw_auto_orient


def _read_bounded_stream(
    stream: BinaryIO,
    *,
    max_bytes: int,
    source_name: str,
) -> bytes:
    """Read incrementally up to max_bytes + 1 bytes, safely handling partial reads."""
    limit = max_bytes + 1
    chunks: list[bytes] = []
    total_read = 0

    try:
        while total_read < limit:
            remaining = limit - total_read
            chunk = stream.read(remaining)
            if chunk is None:
                raise ImageLoadError(
                    f"Binary stream '{source_name}' returned None during read.",
                    context={"source_name": source_name},
                )
            if not isinstance(chunk, (bytes, bytearray)):
                raise ImageLoadError(
                    f"Expected bytes from stream '{source_name}', got {type(chunk).__name__}.",
                    context={"source_name": source_name},
                )
            if len(chunk) == 0:
                break
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            chunks.append(bytes(chunk))
            total_read += len(chunk)
    except (ImageLoadError, InvalidImageError):
        raise
    except (OSError, ValueError) as exc:
        raise ImageLoadError(
            f"Failed to read bytes from '{source_name}': {exc}",
            context={"source_name": source_name},
        ) from exc

    if total_read == 0:
        raise ImageLoadError(
            f"Image source '{source_name}' is empty (0 bytes).",
            context={"source_name": source_name, "size_bytes": 0},
        )

    if total_read > max_bytes:
        raise InvalidImageError(
            f"Image source '{source_name}' exceeds maximum allowed size of {max_bytes} bytes.",
            context={"source_name": source_name, "max_bytes": max_bytes},
        )

    return b"".join(chunks)


def _read_source_bytes(
    source: ImageSource,
    *,
    allowed_exts: set[str],
    max_bytes: int,
) -> tuple[bytes, str, Path | None, str | None]:
    """Read raw image bytes from a path, buffer, or stream with bounded size enforcement."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        source_name = path.name or str(path)
        if not path.exists():
            raise ImageLoadError(
                f"Image file does not exist: {path}",
                context={"source_path": str(path)},
            )
        if not path.is_file():
            raise ImageLoadError(
                f"Image path is not a regular file: {path}",
                context={"source_path": str(path)},
            )
        ext = path.suffix.lower()
        if ext not in allowed_exts:
            raise InvalidImageError(
                f"Unsupported image extension '{ext or '<none>'}' for '{source_name}'. "
                f"Allowed extensions: {sorted(allowed_exts)}.",
                context={"source_name": source_name, "extension": ext},
            )
        try:
            with path.open("rb") as fh:
                raw_bytes = _read_bounded_stream(fh, max_bytes=max_bytes, source_name=source_name)
        except OSError as exc:
            raise ImageLoadError(
                f"Failed to open image file '{path}': {exc}",
                context={"source_path": str(path)},
            ) from exc
        return raw_bytes, source_name, path.resolve(), ext

    if isinstance(source, (bytes, bytearray)):
        size = len(source)
        if size == 0:
            raise ImageLoadError(
                "Image byte buffer is empty (0 bytes).",
                context={"source_name": "<bytes>", "size_bytes": 0},
            )
        if size > max_bytes:
            raise InvalidImageError(
                f"Image byte buffer exceeds maximum allowed size of {max_bytes} bytes.",
                context={"source_name": "<bytes>", "size_bytes": size, "max_bytes": max_bytes},
            )
        return bytes(source), "<bytes>", None, None

    if callable(getattr(source, "read", None)):
        raw_name = getattr(source, "name", None)
        ext: str | None = None
        if isinstance(raw_name, (str, Path)) and str(raw_name):
            name_path = Path(raw_name)
            source_name = name_path.name or str(raw_name)
            ext = name_path.suffix.lower() or None
            if ext is not None and ext not in allowed_exts:
                raise InvalidImageError(
                    f"Unsupported image extension '{ext}' for stream '{source_name}'. "
                    f"Allowed extensions: {sorted(allowed_exts)}.",
                    context={"source_name": source_name, "extension": ext},
                )
        else:
            source_name = "<stream>"

        is_seekable = False
        seekable_fn = getattr(source, "seekable", None)
        if callable(seekable_fn):
            try:
                is_seekable = bool(seekable_fn())
            except (OSError, ValueError):
                is_seekable = False

        orig_pos: int | None = None
        if is_seekable:
            try:
                orig_pos = source.tell()
                source.seek(0)
            except (OSError, ValueError, AttributeError) as exc:
                raise ImageLoadError(
                    f"Failed to position seekable stream '{source_name}': {exc}",
                    context={"source_name": source_name},
                ) from exc

        try:
            raw_bytes = _read_bounded_stream(source, max_bytes=max_bytes, source_name=source_name)
        finally:
            if is_seekable and orig_pos is not None:
                try:
                    source.seek(orig_pos)
                except (OSError, ValueError):
                    pass

        return raw_bytes, source_name, None, ext

    raise ImageLoadError(
        f"Unsupported image source type: {type(source).__name__}.",
        context={"source_type": type(source).__name__},
    )


def _extract_exif_orientation(pil_img: Image.Image, source_name: str) -> tuple[int, bool]:
    """Read EXIF tag 274 safely, returning (orientation_1_to_8, malformed_flag)."""
    try:
        exif_data = pil_img.getexif()
        raw_tag = exif_data.get(_EXIF_ORIENTATION_TAG, 1) if exif_data is not None else 1
    except Exception as exc:
        logger.warning(
            "Malformed EXIF metadata in '%s' (%s); defaulting orientation to 1.",
            source_name,
            exc,
        )
        return 1, True

    if isinstance(raw_tag, int) and not isinstance(raw_tag, bool) and 1 <= raw_tag <= 8:
        return raw_tag, False

    logger.warning(
        "Invalid EXIF Orientation value %r in '%s'; defaulting orientation to 1.",
        raw_tag,
        source_name,
    )
    return 1, True


def _suppress_tiff_auto_orient(
    pil_img: Image.Image,
    raw_width: int,
    raw_height: int,
) -> None:
    """Prevent Pillow's TiffImageFile.load_end() from applying tag 274 in-place."""
    if not isinstance(pil_img, TiffImagePlugin.TiffImageFile):
        return
    exif_data = pil_img.getexif()
    if _EXIF_ORIENTATION_TAG in exif_data:
        exif_data.pop(_EXIF_ORIENTATION_TAG, None)
    if hasattr(pil_img, "_size"):
        pil_img._size = (raw_width, raw_height)


def _pil_to_bgr_uint8(pil_img: Image.Image, source_name: str) -> np.ndarray:
    """Normalize a decoded Pillow Image (8-bit or 16-bit) to contiguous uint8 BGR."""
    mode = pil_img.mode

    if mode in _16BIT_UINT_MODES:
        arr_u16 = np.asarray(pil_img, dtype=np.uint16)
        gray_u8 = (arr_u16 >> 8).astype(np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    if mode == "I":
        arr_i32 = np.asarray(pil_img)
        if arr_i32.size == 0:
            raise InvalidImageError(
                f"Decoded 16-bit image '{source_name}' is empty.",
                context={"source_name": source_name, "mode": mode},
            )
        min_val = int(arr_i32.min())
        max_val = int(arr_i32.max())
        if min_val < 0 or max_val > 65535:
            raise InvalidImageError(
                f"Mode 'I' image '{source_name}' has values [{min_val}, {max_val}] outside "
                "the supported 16-bit unsigned range [0, 65535].",
                context={
                    "source_name": source_name,
                    "mode": mode,
                    "min_value": min_val,
                    "max_value": max_val,
                },
            )
        gray_u8 = (arr_i32.astype(np.uint16) >> 8).astype(np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    if mode in _ALPHA_MODES or (mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited_rgb = Image.alpha_composite(background, rgba).convert("RGB")
        rgb_arr = np.asarray(composited_rgb, dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR), dtype=np.uint8)

    if mode == "L":
        gray_u8 = np.asarray(pil_img, dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR), dtype=np.uint8)

    if mode == "RGB":
        rgb_arr = np.asarray(pil_img, dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR), dtype=np.uint8)

    try:
        rgb_converted = pil_img.convert("RGB")
    except (OSError, ValueError) as exc:
        raise InvalidImageError(
            f"Unsupported Pillow image mode '{mode}' for '{source_name}': {exc}",
            context={"source_name": source_name, "mode": mode},
        ) from exc

    rgb_arr = np.asarray(rgb_converted, dtype=np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR), dtype=np.uint8)


def validate_image_array(
    image: np.ndarray,
    *,
    min_image_dimension: int = _DEFAULT_MIN_IMAGE_DIMENSION,
    require_color: bool = False,
) -> np.ndarray:
    """Validate an image array for uint8 dtype, shape, and minimum dimensions.

    Args:
        image: Input NumPy image array.
        min_image_dimension: Minimum accepted width and height in pixels.
        require_color: When True, requires a 3-channel (H, W, 3) BGR array.

    Returns:
        A C-contiguous uint8 view or copy of the validated array.

    Raises:
        ConfigurationError: If min_image_dimension is invalid.
        InvalidImageError: If the array fails type, dtype, channel, or size checks.
    """
    if (
        not isinstance(min_image_dimension, int)
        or isinstance(min_image_dimension, bool)
        or min_image_dimension < 16
    ):
        raise ConfigurationError(
            f"min_image_dimension must be an integer >= 16, got {min_image_dimension!r}."
        )

    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Expected numpy.ndarray image, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError("Image array is empty.")
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"Expected uint8 image array, got dtype={image.dtype}."
        )

    if require_color:
        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidImageError(
                f"Expected 3-channel (H, W, 3) BGR image, got shape {image.shape}."
            )
    else:
        if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
            raise InvalidImageError(
                f"Expected 2D grayscale or 3-channel (H, W, 3) image, got shape {image.shape}."
            )

    height, width = int(image.shape[0]), int(image.shape[1])
    if height < min_image_dimension or width < min_image_dimension:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) are below minimum {min_image_dimension}px."
        )

    return np.ascontiguousarray(image, dtype=np.uint8)


def load_image(
    source: ImageSource,
    *,
    config: dict[str, Any] | None = None,
    allowed_extensions: Iterable[str] | None = None,
    max_upload_size_mb: float | int | None = None,
    min_image_dimension: int | None = None,
    exif_auto_orient: bool | None = None,
) -> tuple[np.ndarray, ImageMetadata]:
    """Load, validate, EXIF-normalize, and convert an image to uint8 BGR.

    Args:
        source: Filesystem path, raw bytes/bytearray, or binary stream.
        config: Optional configuration dictionary overriding config.yaml defaults.
        allowed_extensions: Optional override for application.allowed_extensions.
        max_upload_size_mb: Optional override for application.max_upload_size_mb.
        min_image_dimension: Optional override for preprocessing.min_image_dimension.
        exif_auto_orient: Optional override for preprocessing.exif_auto_orient.

    Returns:
        Tuple of ``(full_res_bgr, metadata)`` where ``full_res_bgr`` is a
        C-contiguous ``uint8`` ``(H, W, 3)`` BGR array.
    """
    (
        allowed_exts,
        allowed_formats,
        max_bytes,
        min_dim,
        auto_orient,
    ) = _resolve_loader_settings(
        config,
        allowed_extensions=allowed_extensions,
        max_upload_size_mb=max_upload_size_mb,
        min_image_dimension=min_image_dimension,
        exif_auto_orient=exif_auto_orient,
    )

    raw_bytes, source_name, source_path, source_ext = _read_source_bytes(
        source,
        allowed_exts=allowed_exts,
        max_bytes=max_bytes,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                decoded_format = (pil_img.format or "").upper()
                if not decoded_format:
                    raise ImageLoadError(
                        f"Could not determine decoded image format for '{source_name}'.",
                        context={"source_name": source_name},
                    )
                if decoded_format not in allowed_formats:
                    raise InvalidImageError(
                        f"Decoded image format '{decoded_format}' for '{source_name}' is not supported. "
                        f"Allowed formats: {sorted(allowed_formats)}.",
                        context={
                            "source_name": source_name,
                            "decoded_format": decoded_format,
                        },
                    )

                if source_ext is not None:
                    expected_format = _KNOWN_EXT_TO_PIL_FORMAT.get(source_ext)
                    if expected_format is not None and expected_format != decoded_format:
                        logger.warning(
                            "Extension '%s' does not match decoded format '%s' for '%s'; "
                            "proceeding with decoded format '%s'.",
                            source_ext,
                            decoded_format,
                            source_name,
                            decoded_format,
                        )

                if getattr(pil_img, "n_frames", 1) > 1:
                    pil_img.seek(0)

                raw_width, raw_height = int(pil_img.size[0]), int(pil_img.size[1])
                if isinstance(pil_img, TiffImagePlugin.TiffImageFile):
                    tile_size = getattr(pil_img, "_tile_size", None)
                    if (
                        isinstance(tile_size, tuple)
                        and len(tile_size) == 2
                        and int(tile_size[0]) > 0
                        and int(tile_size[1]) > 0
                    ):
                        raw_width, raw_height = int(tile_size[0]), int(tile_size[1])
                    elif hasattr(pil_img, "tag_v2"):
                        t_w = pil_img.tag_v2.get(256)
                        t_h = pil_img.tag_v2.get(257)
                        if isinstance(t_w, int) and isinstance(t_h, int) and t_w > 0 and t_h > 0:
                            raw_width, raw_height = int(t_w), int(t_h)
                exif_orientation, exif_malformed = _extract_exif_orientation(pil_img, source_name)
                if not auto_orient and not exif_malformed and exif_orientation != 1:
                    _suppress_tiff_auto_orient(pil_img, raw_width, raw_height)
                pil_img.load()

                working_pil: Image.Image = pil_img
                exif_transposed = False
                if auto_orient and not exif_malformed and exif_orientation != 1:
                    try:
                        working_pil = ImageOps.exif_transpose(pil_img)
                        exif_transposed = True
                    except Exception as exc:
                        logger.warning(
                            "Failed to apply EXIF orientation %d for '%s' (%s); "
                            "retaining raw pixel orientation.",
                            exif_orientation,
                            source_name,
                            exc,
                        )
                        working_pil = pil_img
                        exif_transposed = False

                try:
                    width, height = int(working_pil.size[0]), int(working_pil.size[1])
                    if min(width, height) < min_dim:
                        raise InvalidImageError(
                            f"Image '{source_name}' dimensions ({width}x{height}) are below "
                            f"minimum {min_dim}px.",
                            context={
                                "source_name": source_name,
                                "width": width,
                                "height": height,
                                "min_image_dimension": min_dim,
                            },
                        )

                    full_res_bgr = _pil_to_bgr_uint8(working_pil, source_name)
                finally:
                    if working_pil is not pil_img:
                        working_pil.close()
    except (ImageLoadError, InvalidImageError):
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise InvalidImageError(
            f"Image '{source_name}' rejected as a potential decompression bomb: {exc}",
            context={"source_name": source_name},
        ) from exc
    except (Image.UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise ImageLoadError(
            f"Failed to decode image '{source_name}': {exc}",
            context={"source_name": source_name},
        ) from exc

    full_res_bgr = validate_image_array(
        full_res_bgr,
        min_image_dimension=min_dim,
        require_color=True,
    )

    metadata = ImageMetadata(
        source_name=source_name,
        source_path=source_path,
        original_format=decoded_format,
        raw_width=raw_width,
        raw_height=raw_height,
        width=int(full_res_bgr.shape[1]),
        height=int(full_res_bgr.shape[0]),
        channels=3,
        exif_orientation=exif_orientation,
        exif_transposed=exif_transposed,
        color_mode="BGR",
        file_size_bytes=len(raw_bytes),
    )

    return full_res_bgr, metadata


__all__ = [
    "ImageSource",
    "load_image",
    "validate_image_array",
]
