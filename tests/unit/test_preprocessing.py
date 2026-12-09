"""Unit tests for Phase 2 image ingestion and preprocessing."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
import pytest

from src.preprocessing import (
    apply_bilateral_filter,
    apply_border_padding,
    apply_gaussian_blur,
    convert_color_spaces,
    load_and_preprocess,
    load_image,
    preprocess_frame,
    resize_to_longest_edge,
    to_grayscale,
    validate_image_array,
)
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, ImageLoadError, InvalidImageError
from src.utils.types import ImageMetadata, PreprocessedFrame


def _make_quadrant_rgb(width: int = 160, height: int = 120) -> np.ndarray:
    """Create an asymmetric colored-quadrant RGB test image."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    mid_y, mid_x = height // 2, width // 2
    img[:mid_y, :mid_x] = (220, 40, 40)       # Top-left: red
    img[:mid_y, mid_x:] = (40, 200, 40)       # Top-right: green
    img[mid_y:, mid_x:] = (40, 60, 220)       # Bottom-right: blue
    img[mid_y:, :mid_x] = (230, 210, 40)      # Bottom-left: yellow
    # Asymmetric white marker near top-left inside red quadrant
    img[10:25, 15:35] = (255, 255, 255)
    return img


def _encode_pil_bytes(pil_img: Image.Image, fmt: str = "PNG", **save_kwargs: Any) -> bytes:
    """Encode a Pillow Image into in-memory bytes."""
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _apply_inverse_exif_orientation(pil_img: Image.Image, orientation: int) -> Image.Image:
    """Transform an upright image into the raw pre-EXIF layout for orientation 1..8."""
    if orientation == 1:
        return pil_img.copy()
    if orientation == 2:
        return pil_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if orientation == 3:
        return pil_img.transpose(Image.Transpose.ROTATE_180)
    if orientation == 4:
        return pil_img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if orientation == 5:
        return pil_img.transpose(Image.Transpose.TRANSPOSE)
    if orientation == 6:
        # Display expects 90 CW (ROTATE_270); raw must be 90 CCW (ROTATE_90)
        return pil_img.transpose(Image.Transpose.ROTATE_90)
    if orientation == 7:
        return pil_img.transpose(Image.Transpose.TRANSVERSE)
    if orientation == 8:
        # Display expects 90 CCW (ROTATE_90); raw must be 90 CW (ROTATE_270)
        return pil_img.transpose(Image.Transpose.ROTATE_270)
    raise ValueError(f"Unexpected orientation {orientation}")


class _PartialNonSeekableStream(io.RawIOBase):
    """Non-seekable binary stream returning small bounded chunks per read()."""

    def __init__(self, payload: bytes, max_chunk_size: int = 7) -> None:
        self._payload = payload
        self._offset = 0
        self._max_chunk_size = max_chunk_size
        self.read_requests: list[int] = []

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        self.read_requests.append(size)
        if self._offset >= len(self._payload):
            return b""
        if size is None or size < 0:
            take = self._max_chunk_size
        else:
            take = min(size, self._max_chunk_size)
        end = min(len(self._payload), self._offset + take)
        chunk = self._payload[self._offset : end]
        self._offset = end
        return chunk


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ext", "pil_fmt"),
    [
        (".jpg", "JPEG"),
        (".jpeg", "JPEG"),
        (".png", "PNG"),
        (".bmp", "BMP"),
        (".tif", "TIFF"),
        (".tiff", "TIFF"),
        (".JPG", "JPEG"),
        (".PNG", "PNG"),
        (".TIFF", "TIFF"),
    ],
)
def test_load_image_supported_formats_and_uppercase_extensions(
    tmp_path: Path, ext: str, pil_fmt: str
):
    """Verify Path, str, bytes, and BytesIO loading across lowercase and uppercase formats."""
    rgb = _make_quadrant_rgb(160, 120)
    pil_img = Image.fromarray(rgb, mode="RGB")
    raw_bytes = _encode_pil_bytes(pil_img, fmt=pil_fmt)

    file_dir = tmp_path / "scan folder üñî"
    file_dir.mkdir(parents=True, exist_ok=True)
    img_path = file_dir / f"sample{ext}"
    img_path.write_bytes(raw_bytes)

    for source in (img_path, str(img_path), raw_bytes, io.BytesIO(raw_bytes)):
        bgr, meta = load_image(source)
        assert bgr.dtype == np.uint8
        assert bgr.shape == (120, 160, 3)
        assert bgr.flags.c_contiguous
        assert meta.width == 160
        assert meta.height == 120
        assert meta.raw_width == 160
        assert meta.raw_height == 120
        assert meta.channels == 3
        assert meta.color_mode == "BGR"
        assert meta.original_format == pil_fmt
        assert meta.file_size_bytes == len(raw_bytes)
        assert meta.exif_orientation == 1
        assert meta.exif_transposed is False


@pytest.mark.unit
def test_load_image_rgb_to_bgr_channel_order():
    """Verify RGB source pixels convert accurately to OpenCV BGR channel order."""
    rgb = np.zeros((80, 100, 3), dtype=np.uint8)
    rgb[:, :] = (255, 10, 20)  # R=255, G=10, B=20
    png_bytes = _encode_pil_bytes(Image.fromarray(rgb, mode="RGB"), fmt="PNG")

    bgr, _ = load_image(png_bytes)
    assert tuple(int(c) for c in bgr[10, 10]) == (20, 10, 255)


@pytest.mark.unit
def test_load_image_extension_format_mismatch_policies(tmp_path: Path, caplog):
    """Verify supported mismatches warn and record true format; unsupported formats fail."""
    rgb = _make_quadrant_rgb(120, 100)
    png_bytes = _encode_pil_bytes(Image.fromarray(rgb, mode="RGB"), fmt="PNG")
    misnamed_jpg = tmp_path / "misnamed.jpg"
    misnamed_jpg.write_bytes(png_bytes)

    with caplog.at_level(logging.WARNING):
        bgr, meta = load_image(misnamed_jpg)
    assert bgr.shape == (100, 120, 3)
    assert meta.original_format == "PNG"
    assert any("does not match decoded format" in rec.message for rec in caplog.records)

    # Disallowed decoded format (GIF disguised with .jpg extension) must be rejected
    gif_bytes = _encode_pil_bytes(Image.fromarray(rgb, mode="RGB"), fmt="GIF")
    disguised_gif = tmp_path / "disguised.jpg"
    disguised_gif.write_bytes(gif_bytes)
    with pytest.raises(InvalidImageError, match="not supported"):
        load_image(disguised_gif)

    # Disallowed extension
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_bytes(png_bytes)
    with pytest.raises(InvalidImageError, match="Unsupported image extension"):
        load_image(bad_ext)


@pytest.mark.unit
def test_load_image_bounded_reading_and_partial_streams(tmp_path: Path, monkeypatch):
    """Verify bounded reading (<= max_bytes + 1), partial reads, and stream cursor restoration."""
    rgb = _make_quadrant_rgb(140, 100)
    png_bytes = _encode_pil_bytes(Image.fromarray(rgb, mode="RGB"), fmt="PNG")
    assert len(png_bytes) > 300

    # Small file limit (~1 KB) rejects a ~2 KB file without reading whole multi-MB files
    big_limit_bytes = b"0" * 2048
    over_file = tmp_path / "oversize.png"
    over_file.write_bytes(big_limit_bytes)

    read_args: list[int] = []
    orig_open = Path.open

    def _spy_open(self: Path, *args: Any, **kwargs: Any):
        fh = orig_open(self, *args, **kwargs)
        orig_read = fh.read

        def _wrapped_read(n: int = -1) -> bytes:
            read_args.append(n)
            return orig_read(n)

        fh.read = _wrapped_read  # type: ignore[method-assign]
        return fh

    monkeypatch.setattr(Path, "open", _spy_open)
    with pytest.raises(InvalidImageError, match="exceeds maximum allowed size"):
        load_image(over_file, max_upload_size_mb=1 / 1024)  # 1024 bytes
    assert read_args == [1025]
    monkeypatch.undo()

    # Partial-read non-seekable stream: succeeds when within limit
    partial_ok = _PartialNonSeekableStream(png_bytes, max_chunk_size=7)
    bgr, meta = load_image(partial_ok, max_upload_size_mb=1.0)
    assert bgr.shape == (100, 140, 3)
    assert meta.file_size_bytes == len(png_bytes)
    assert all(0 < req <= (1024 * 1024 + 1) for req in partial_ok.read_requests)

    # Partial-read non-seekable stream: rejects oversize without reading beyond max_bytes + 1
    oversized_stream = _PartialNonSeekableStream(b"x" * 5000, max_chunk_size=13)
    with pytest.raises(InvalidImageError, match="exceeds maximum allowed size"):
        load_image(oversized_stream, max_upload_size_mb=1 / 1024)
    assert oversized_stream._offset <= 1025
    assert all(0 < req <= 1025 for req in oversized_stream.read_requests)

    # Partial-read empty stream -> ImageLoadError
    with pytest.raises(ImageLoadError, match="empty"):
        load_image(_PartialNonSeekableStream(b""))

    # Seekable stream at non-zero cursor restores original position on success and failure
    bio = io.BytesIO(png_bytes)
    bio.seek(17)
    bgr_stream, _ = load_image(bio)
    assert bgr_stream.shape == (100, 140, 3)
    assert bio.tell() == 17

    bad_bio = io.BytesIO(b"not-an-image-payload")
    bad_bio.seek(5)
    with pytest.raises(ImageLoadError):
        load_image(bad_bio)
    assert bad_bio.tell() == 5


@pytest.mark.unit
def test_load_image_invalid_sources_and_decompression_bomb(tmp_path: Path, monkeypatch):
    """Verify error handling for missing, empty, corrupt, undersized, and bomb images."""
    with pytest.raises(ImageLoadError, match="does not exist"):
        load_image(tmp_path / "missing.jpg")

    with pytest.raises(ImageLoadError, match="not a regular file"):
        load_image(tmp_path)

    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")
    with pytest.raises(ImageLoadError, match="empty"):
        load_image(empty_file)

    with pytest.raises(ImageLoadError, match="empty"):
        load_image(b"")

    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"\x89PNG\r\n\x1a\ncorrupt-payload")
    with pytest.raises(ImageLoadError):
        load_image(corrupt_file)

    tiny_png = _encode_pil_bytes(Image.new("RGB", (63, 100), color="white"), fmt="PNG")
    with pytest.raises(InvalidImageError, match="below minimum"):
        load_image(tiny_png)

    # Trigger Pillow DecompressionBombWarning without creating huge files
    normal_png = _encode_pil_bytes(Image.new("RGB", (100, 100), color="white"), fmt="PNG")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 5000)
    with pytest.raises(InvalidImageError, match="decompression bomb"):
        load_image(normal_png)


@pytest.mark.unit
@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_load_image_exif_orientations_1_to_8(orientation: int):
    """Verify all EXIF orientation tags 1..8 normalize to identical upright BGR pixels."""
    upright_rgb = _make_quadrant_rgb(160, 120)
    upright_pil = Image.fromarray(upright_rgb, mode="RGB")
    expected_bgr = cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2BGR)

    raw_pil = _apply_inverse_exif_orientation(upright_pil, orientation)
    exif = Image.Exif()
    exif[274] = orientation
    jpeg_bytes = _encode_pil_bytes(
        raw_pil, fmt="JPEG", exif=exif, quality=100, subsampling=0
    )

    bgr, meta = load_image(jpeg_bytes)
    assert bgr.shape == expected_bgr.shape
    mean_diff = float(np.mean(np.abs(bgr.astype(np.float64) - expected_bgr.astype(np.float64))))
    assert mean_diff < 2.0
    assert np.allclose(bgr, expected_bgr, atol=12)
    assert meta.exif_orientation == orientation
    assert meta.exif_transposed is (orientation != 1)
    assert meta.width == 160
    assert meta.height == 120
    assert meta.raw_width == raw_pil.size[0]
    assert meta.raw_height == raw_pil.size[1]


@pytest.mark.unit
def test_load_image_exif_disabled_and_malformed(caplog, monkeypatch):
    """Verify exif_auto_orient=False bypasses transpose and malformed EXIF falls back safely."""
    upright_rgb = _make_quadrant_rgb(160, 120)
    raw_pil = _apply_inverse_exif_orientation(Image.fromarray(upright_rgb, mode="RGB"), 6)
    exif = Image.Exif()
    exif[274] = 6
    jpeg_bytes = _encode_pil_bytes(raw_pil, fmt="JPEG", exif=exif, quality=95)

    bgr_raw, meta_raw = load_image(jpeg_bytes, exif_auto_orient=False)
    assert bgr_raw.shape == (160, 120, 3)  # Un-transposed (120x160 raw size)
    assert meta_raw.exif_orientation == 6
    assert meta_raw.exif_transposed is False
    assert meta_raw.width == 120
    assert meta_raw.height == 160

    # Verify JPEG EXIF orientation=6 also transposes properly when enabled
    bgr_jpeg_rot, meta_jpeg_rot = load_image(jpeg_bytes, exif_auto_orient=True)
    assert bgr_jpeg_rot.shape == (120, 160, 3)
    assert meta_jpeg_rot.exif_orientation == 6
    assert meta_jpeg_rot.exif_transposed is True

    # Malformed EXIF metadata should log warning and decode cleanly as orientation 1
    def _broken_getexif(self: Image.Image) -> Image.Exif:
        raise ValueError("corrupt EXIF IFD")

    monkeypatch.setattr(Image.Image, "getexif", _broken_getexif)
    with caplog.at_level(logging.WARNING):
        bgr_ok, meta_ok = load_image(jpeg_bytes)
    assert bgr_ok.shape == (160, 120, 3)
    assert meta_ok.exif_orientation == 1
    assert meta_ok.exif_transposed is False
    assert any("Malformed EXIF" in rec.message for rec in caplog.records)


@pytest.mark.unit
@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("auto_orient", [True, False])
def test_load_image_tiff_exif_orientations_true_and_false(
    orientation: int, auto_orient: bool
):
    """Verify TIFF EXIF orientations 1..8 respect exif_auto_orient=True and False at pixel level."""
    upright_rgb = _make_quadrant_rgb(160, 120)
    upright_pil = Image.fromarray(upright_rgb, mode="RGB")
    expected_upright_bgr = cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2BGR)

    raw_pil = _apply_inverse_exif_orientation(upright_pil, orientation)
    # Derive expected raw pixels strictly from the in-memory image before TIFF serialization
    expected_raw_bgr = cv2.cvtColor(np.asarray(raw_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    raw_w, raw_h = raw_pil.size

    tiff_bytes = _encode_pil_bytes(raw_pil, fmt="TIFF", tiffinfo={274: orientation})
    bgr, meta = load_image(tiff_bytes, exif_auto_orient=auto_orient)

    assert meta.original_format == "TIFF"
    assert meta.exif_orientation == orientation
    assert meta.raw_width == raw_w
    assert meta.raw_height == raw_h

    if auto_orient:
        assert np.array_equal(bgr, expected_upright_bgr)
        assert meta.width == 160
        assert meta.height == 120
        assert meta.exif_transposed is (orientation != 1)
    else:
        assert np.array_equal(bgr, expected_raw_bgr)
        assert meta.width == raw_w
        assert meta.height == raw_h
        assert meta.exif_transposed is False


@pytest.mark.unit
@pytest.mark.parametrize("auto_orient", [True, False])
def test_load_image_compressed_tiff_exif_orientation(auto_orient: bool):
    """Verify compressed TIFF (_load_libtiff path) preserves raw pixels when exif_auto_orient=False."""
    upright_rgb = _make_quadrant_rgb(160, 120)
    expected_upright_bgr = cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2BGR)
    raw_pil = _apply_inverse_exif_orientation(Image.fromarray(upright_rgb, mode="RGB"), 6)
    expected_raw_bgr = cv2.cvtColor(np.asarray(raw_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    raw_w, raw_h = raw_pil.size

    tiff_bytes = _encode_pil_bytes(
        raw_pil,
        fmt="TIFF",
        compression="tiff_deflate",
        tiffinfo={274: 6},
    )
    bgr, meta = load_image(tiff_bytes, exif_auto_orient=auto_orient)

    assert meta.exif_orientation == 6
    assert meta.raw_width == raw_w
    assert meta.raw_height == raw_h
    if auto_orient:
        assert np.array_equal(bgr, expected_upright_bgr)
        assert meta.width == 160
        assert meta.height == 120
        assert meta.exif_transposed is True
    else:
        assert np.array_equal(bgr, expected_raw_bgr)
        assert meta.width == raw_w
        assert meta.height == raw_h
        assert meta.exif_transposed is False


@pytest.mark.unit
def test_load_image_color_and_16bit_pillow_modes(tmp_path: Path):
    """Verify RGBA/LA/P white compositing, L/CMYK, and genuine 16-bit PNG fixed-range scaling."""
    # RGBA with transparent border must composite onto white (255, 255, 255), not black
    rgba = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    for y in range(20, 60):
        for x in range(20, 80):
            rgba.putpixel((x, y), (10, 20, 30, 255))
    bgr_rgba, _ = load_image(_encode_pil_bytes(rgba, fmt="PNG"))
    assert tuple(int(c) for c in bgr_rgba[0, 0]) == (255, 255, 255)
    assert tuple(int(c) for c in bgr_rgba[30, 30]) == (30, 20, 10)

    # Grayscale L -> 3-channel BGR
    l_img = Image.new("L", (100, 80), color=123)
    bgr_l, _ = load_image(_encode_pil_bytes(l_img, fmt="PNG"))
    assert bgr_l.shape == (80, 100, 3)
    assert tuple(int(c) for c in bgr_l[10, 10]) == (123, 123, 123)

    # Palette P with transparency -> white compositing
    p_rgba = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    p_img = p_rgba.convert("P")
    p_bytes = _encode_pil_bytes(p_img, fmt="PNG", transparency=0)
    bgr_p, _ = load_image(p_bytes)
    assert tuple(int(c) for c in bgr_p[0, 0]) == (255, 255, 255)

    # Genuine 16-bit grayscale PNG encoded in memory (decoded by Pillow as I;16 or I)
    arr_u16 = np.full((80, 100), 32768, dtype=np.uint16)
    arr_u16[:20, :] = 0
    arr_u16[60:, :] = 65535
    ok, encoded = cv2.imencode(".png", arr_u16)
    assert ok
    png_16_bytes = bytes(encoded)

    with Image.open(io.BytesIO(png_16_bytes)) as decoded_check:
        assert decoded_check.mode in {"I;16", "I"}

    bgr_16, meta_16 = load_image(png_16_bytes)
    assert meta_16.original_format == "PNG"
    assert bgr_16.dtype == np.uint8
    assert tuple(int(c) for c in bgr_16[5, 5]) == (0, 0, 0)
    assert tuple(int(c) for c in bgr_16[30, 5]) == (128, 128, 128)
    assert tuple(int(c) for c in bgr_16[70, 5]) == (255, 255, 255)

    # Dark 16-bit PNG must use fixed-range >> 8 scaling (NO image-specific min-max stretch)
    dark_u16 = np.full((80, 100), 2048, dtype=np.uint16)
    dark_u16[:20, :] = 0
    ok_dark, encoded_dark = cv2.imencode(".png", dark_u16)
    assert ok_dark
    bgr_dark, _ = load_image(bytes(encoded_dark))
    assert tuple(int(c) for c in bgr_dark[40, 40]) == (8, 8, 8)

    # Mode 'I' (int32) within [0, 65535] scales identically; out-of-range 'I' fails
    valid_i32_arr = arr_u16.astype(np.int32)
    valid_i32_path = tmp_path / "valid_i32.tif"
    Image.fromarray(valid_i32_arr, mode="I").save(valid_i32_path, format="TIFF")
    bgr_i32, _ = load_image(valid_i32_path)
    assert tuple(int(c) for c in bgr_i32[30, 5]) == (128, 128, 128)

    for bad_val in (-1, 70000):
        i32_arr = np.full((80, 100), bad_val, dtype=np.int32)
        bad_i32_path = tmp_path / f"hdr_i32_{bad_val}.tif"
        Image.fromarray(i32_arr, mode="I").save(bad_i32_path, format="TIFF")
        with pytest.raises(InvalidImageError, match="outside the supported 16-bit unsigned range"):
            load_image(bad_i32_path)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["I;16", "I;16L", "I;16B"])
def test_load_image_16bit_uint_tiff_modes(mode: str, monkeypatch):
    """Verify I;16, I;16L, and I;16B Pillow modes normalize deterministically to uint8 BGR."""
    arr_u16 = np.full((80, 100), 65535, dtype=np.uint16)
    arr_u16[:40, :] = 32768
    raw = arr_u16.astype(">u2" if mode == "I;16B" else "<u2").tobytes()
    if mode == "I;16B":
        pil_16 = Image.frombytes("I;16", (100, 80), raw, "raw", "I;16B")
    else:
        pil_16 = Image.frombytes(mode, (100, 80), raw)
    # Save a valid PNG byte stream to satisfy Image.open, then return pil_16 from Image.open
    placeholder = _encode_pil_bytes(Image.new("L", (100, 80), 0), fmt="PNG")

    class _ModeWrapper:
        def __init__(self, inner: Image.Image) -> None:
            self._inner = inner
            self.format = "TIFF"
            self.mode = mode
            self.size = inner.size
            self.info = inner.info
            self.n_frames = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self._inner.close()

        def load(self):
            return self._inner.load()

        def getexif(self):
            return Image.Exif()

        def __array__(self, dtype=None):
            return np.asarray(self._inner, dtype=dtype)

    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: _ModeWrapper(pil_16))
    bgr, _ = load_image(placeholder)
    assert tuple(int(c) for c in bgr[10, 10]) == (128, 128, 128)
    assert tuple(int(c) for c in bgr[60, 10]) == (255, 255, 255)


@pytest.mark.unit
def test_preprocess_frame_input_validation_and_config_rules():
    """Verify preprocess_frame input array/metadata checks, non-contiguous handling, and config rules."""
    valid_bgr = np.zeros((120, 160, 3), dtype=np.uint8)
    valid_meta = ImageMetadata(source_name="doc.png", width=160, height=120)

    # Non-uint8 array
    with pytest.raises(InvalidImageError, match="uint8"):
        preprocess_frame(valid_bgr.astype(np.float32), valid_meta)

    # Grayscale array instead of 3-channel BGR
    gray_2d = np.zeros((120, 160), dtype=np.uint8)
    with pytest.raises(InvalidImageError, match="3-channel"):
        preprocess_frame(gray_2d, valid_meta)

    # 4-channel array
    bgra = np.zeros((120, 160, 4), dtype=np.uint8)
    with pytest.raises(InvalidImageError, match="3-channel"):
        preprocess_frame(bgra, valid_meta)

    # Undersized array
    small = np.zeros((40, 80, 3), dtype=np.uint8)
    small_meta = ImageMetadata(source_name="small.png", width=80, height=40)
    with pytest.raises(InvalidImageError, match="below minimum"):
        preprocess_frame(small, small_meta)

    # Metadata dimension mismatch
    bad_meta = ImageMetadata(source_name="doc.png", width=200, height=120)
    with pytest.raises(InvalidImageError, match="Metadata dimensions"):
        preprocess_frame(valid_bgr, bad_meta)

    # Metadata color mismatch
    bad_color_meta = ImageMetadata(source_name="doc.png", width=160, height=120, color_mode="RGB")
    with pytest.raises(InvalidImageError, match="Metadata color contract"):
        preprocess_frame(valid_bgr, bad_color_meta)

    # Non-contiguous valid uint8 array is normalized to C-contiguous
    non_contig = np.rot90(np.zeros((160, 120, 3), dtype=np.uint8))
    assert not non_contig.flags.c_contiguous
    assert non_contig.shape == (120, 160, 3)
    frame_nc = preprocess_frame(non_contig, valid_meta)
    assert frame_nc.full_res_bgr.flags.c_contiguous

    # preserve_aspect_ratio=False raises ConfigurationError
    cfg = deepcopy(load_config(validate=True))
    cfg["preprocessing"]["preserve_aspect_ratio"] = False
    with pytest.raises(ConfigurationError, match="preserve_aspect_ratio=False"):
        preprocess_frame(valid_bgr, valid_meta, config=cfg)


@pytest.mark.unit
def test_preprocess_frame_retained_immutability_and_isolation(tmp_path: Path):
    """Verify retained full_res_bgr is owned, isolated from caller mutation, and read-only."""
    caller_img = np.full((120, 160, 3), 200, dtype=np.uint8)
    caller_img[20:40, 30:50] = (10, 20, 30)
    snapshot = caller_img.copy()
    meta = ImageMetadata(source_name="doc.png", width=160, height=120)

    # No-resize and no-padding path shares views backed by the isolated retained buffer
    frame = preprocess_frame(
        caller_img,
        meta,
        max_dimension=1080,
        border_padding_px=0,
    )

    # Mutate caller-owned array AFTER preprocess_frame()
    caller_img[:, :] = 0
    assert np.array_equal(frame.full_res_bgr, snapshot)
    assert np.array_equal(frame.working_bgr, snapshot)
    assert np.array_equal(frame.padded_bgr, snapshot)

    # Read-only flags prevent accidental in-place corruption
    assert frame.full_res_bgr.flags.writeable is False
    assert frame.working_bgr.flags.writeable is False
    assert frame.padded_bgr.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        frame.full_res_bgr[0, 0, 0] = 1

    # Source file on disk remains byte-identical after load_and_preprocess
    raw_bytes = _encode_pil_bytes(Image.fromarray(_make_quadrant_rgb(200, 140), "RGB"), fmt="PNG")
    img_path = tmp_path / "immutable_source.png"
    img_path.write_bytes(raw_bytes)
    before_hash = hashlib.sha256(img_path.read_bytes()).hexdigest()
    frame_file = load_and_preprocess(img_path)
    after_hash = hashlib.sha256(img_path.read_bytes()).hexdigest()
    assert before_hash == after_hash
    assert frame_file.full_res_bgr.flags.writeable is False


@pytest.mark.unit
def test_transform_resizing_padding_filtering_and_color_spaces():
    """Verify longest-edge resizing, border padding, bilateral vs Gaussian, and LAB/HSV helpers."""
    # Portrait 2400x3600 -> 720x1080; Landscape 3600x2400 -> 1080x720; Small 600x400 -> unchanged
    portrait = np.zeros((3600, 2400, 3), dtype=np.uint8)
    p_res, p_sx, p_sy = resize_to_longest_edge(portrait, max_dimension=1080)
    assert p_res.shape == (1080, 720, 3)
    assert p_sx == pytest.approx(720 / 2400)
    assert p_sy == pytest.approx(1080 / 3600)

    landscape = np.zeros((2400, 3600, 3), dtype=np.uint8)
    l_res, l_sx, l_sy = resize_to_longest_edge(landscape, max_dimension=1080)
    assert l_res.shape == (720, 1080, 3)
    assert l_sx == pytest.approx(1080 / 3600)
    assert l_sy == pytest.approx(720 / 2400)

    small = np.zeros((400, 600, 3), dtype=np.uint8)
    s_res, s_sx, s_sy = resize_to_longest_edge(small, max_dimension=1080)
    assert s_res.shape == (400, 600, 3)
    assert s_sx == 1.0 and s_sy == 1.0

    # Border padding constant vs replicate
    inner = np.full((100, 120, 3), 210, dtype=np.uint8)
    padded_const = apply_border_padding(inner, padding_px=16, mode="constant", value=0)
    assert padded_const.shape == (132, 152, 3)
    assert tuple(int(c) for c in padded_const[0, 0]) == (0, 0, 0)
    assert tuple(int(c) for c in padded_const[16, 16]) == (210, 210, 210)

    padded_rep = apply_border_padding(inner, padding_px=16, mode="replicate")
    assert tuple(int(c) for c in padded_rep[0, 0]) == (210, 210, 210)

    # Bilateral vs Gaussian smoothing exclusivity on a sharp step edge
    step_bgr = np.zeros((160, 160, 3), dtype=np.uint8)
    step_bgr[:, 80:] = 255
    meta = ImageMetadata(source_name="step.png", width=160, height=160)

    cfg_gauss = deepcopy(load_config(validate=True))
    cfg_gauss["preprocessing"]["bilateral_filter"]["enabled"] = False
    frame_gauss = preprocess_frame(step_bgr, meta, config=cfg_gauss)

    cfg_bilat = deepcopy(load_config(validate=True))
    cfg_bilat["preprocessing"]["bilateral_filter"]["enabled"] = True
    frame_bilat = preprocess_frame(step_bgr, meta, config=cfg_bilat)

    expected_bilat = apply_bilateral_filter(
        frame_bilat.gray,
        d=cfg_bilat["preprocessing"]["bilateral_filter"]["d"],
        sigma_color=cfg_bilat["preprocessing"]["bilateral_filter"]["sigma_color"],
        sigma_space=cfg_bilat["preprocessing"]["bilateral_filter"]["sigma_space"],
    )
    assert frame_bilat.blurred is not None and frame_gauss.blurred is not None
    assert np.array_equal(frame_bilat.blurred, expected_bilat)
    assert not np.array_equal(frame_bilat.blurred, frame_gauss.blurred)
    # Bilateral preserves edge gradient better across the step boundary than Gaussian
    assert frame_bilat.blurred[80, 16 + 79] < frame_gauss.blurred[80, 16 + 79]

    # On-demand color spaces
    spaces = convert_color_spaces(padded_const, spaces=("gray", "lab", "hsv"))
    assert set(spaces.keys()) == {"gray", "lab", "hsv"}
    assert spaces["gray"].shape == (132, 152) and spaces["gray"].dtype == np.uint8
    assert spaces["lab"].shape == (132, 152, 3) and spaces["lab"].dtype == np.uint8
    assert spaces["hsv"].shape == (132, 152, 3) and spaces["hsv"].dtype == np.uint8

    with pytest.raises(ConfigurationError, match="Unsupported color space"):
        convert_color_spaces(padded_const, spaces=("yuv",))


@pytest.mark.unit
def test_coordinate_analytical_round_trip_and_raster_discrepancy():
    """Verify exact analytical round-trips and quantify OpenCV pixel-center raster offset."""
    # Analytical round-trip across portrait and landscape frames
    for full_h, full_w in ((3601, 2403), (3000, 4000)):
        img = np.zeros((full_h, full_w, 3), dtype=np.uint8)
        meta = ImageMetadata(source_name="geo.png", width=full_w, height=full_h)
        frame = preprocess_frame(img, meta)
        assert isinstance(frame, PreprocessedFrame)

        pts_full = np.array(
            [
                [12.5, 18.25],
                [full_w - 25.5, 42.0],
                [full_w - 15.0, full_h - 19.75],
                [33.25, full_h - 30.5],
            ],
            dtype=np.float64,
        )
        pts_working = pts_full * np.array([frame.scale_x, frame.scale_y], dtype=np.float64)
        pts_padded = pts_working + float(frame.padding_px)

        recovered = frame.map_padded_to_full_res(pts_padded, clip=False)
        max_err = float(np.max(np.linalg.norm(recovered - pts_full, axis=1)))
        assert max_err < 1e-9

    # Quantitative assessment of OpenCV pixel-center convention vs PreprocessedFrame inverse
    for full_w, full_h, expected_axis_offset in (
        (2160, 1440, 0.5 * (1.0 / 0.5 - 1.0)),     # scale=0.50 -> 0.50 px/axis
        (4000, 3000, 0.5 * (1.0 / 0.27 - 1.0)),    # scale=0.27 -> ~1.3519 px/axis
    ):
        img = np.zeros((full_h, full_w, 3), dtype=np.uint8)
        meta = ImageMetadata(source_name="raster.png", width=full_w, height=full_h)
        frame = preprocess_frame(img, meta, max_dimension=1080, border_padding_px=0)

        sample_pt = np.array([[500.0, 400.0]], dtype=np.float64)
        cv_pixel_center_working = np.array(
            [
                [
                    (sample_pt[0, 0] + 0.5) * frame.scale_x - 0.5,
                    (sample_pt[0, 1] + 0.5) * frame.scale_y - 0.5,
                ]
            ],
            dtype=np.float64,
        )
        mapped_back = frame.map_working_to_full_res(cv_pixel_center_working, clip=False)
        axis_discrepancy = np.abs(mapped_back[0] - sample_pt[0])
        assert axis_discrepancy[0] == pytest.approx(expected_axis_offset, abs=1e-6)
        assert axis_discrepancy[1] == pytest.approx(expected_axis_offset, abs=1e-6)
        if frame.scale_x < 0.3:
            # Confirm discrepancy exceeds 1.0 px for 4000px -> 1080px downscaling
            assert float(np.linalg.norm(axis_discrepancy)) > 1.0
