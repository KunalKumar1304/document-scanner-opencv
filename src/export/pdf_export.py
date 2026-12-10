"""Single-page and multi-page PDF generation using Pillow (Phase 10).

Renders validated OpenCV/NumPy, ``TransformationResult``, ``EnhancementResult``,
or ``ScanResult`` pages into PDF documents supporting native aspect (``auto``),
``A4``, and ``letter`` layouts, ``contain``/``cover``/``stretch`` fit modes, and
mixed portrait/landscape page handling without external PDF dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import io
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from src.export.image_export import (
    ExportSource,
    _is_int,
    _record_export_timing,
    _resolve_config_dict,
    _validate_artifacts,
    _validate_bool,
    _validate_int_range,
    _validate_positive_int,
    numpy_to_pil_image,
    resolve_export_image,
    resolve_output_file_path,
    write_bytes_atomically,
)
from src.transformation.perspective import TransformationResult
from src.utils.config import get_config_value
from src.utils.exceptions import (
    ConfigurationError,
    ExportError,
    InvalidImageError,
)
from src.utils.types import (
    EnhancementResult,
    PipelineArtifacts,
    ScanResult,
)

VALID_PDF_LAYOUTS: frozenset[str] = frozenset({"auto", "A4", "letter"})
VALID_PDF_FIT_MODES: frozenset[str] = frozenset({"contain", "cover", "stretch"})
VALID_PAGE_ORIENTATIONS: frozenset[str] = frozenset({"auto", "portrait", "landscape"})

_BASE_STANDARD_300DPI: dict[str, tuple[int, int]] = {
    "A4": (2480, 3508),
    "letter": (2550, 3300),
}


@dataclass(slots=True)
class PdfExportResult:
    """Result returned by single-page or multi-page PDF export operations."""

    data: bytes
    output_path: Path | None
    size_bytes: int
    page_count: int
    page_layout: str
    fit_mode: str
    page_orientation: str
    resolution_dpi: int
    jpeg_quality: int
    page_sizes_px: tuple[tuple[int, int], ...]
    page_sizes_pt: tuple[tuple[float, float], ...]
    timing_ms: float


def _normalize_pdf_pages_input(pages: ExportSource | Sequence[ExportSource]) -> list[ExportSource]:
    """Normalize single page or sequence of pages into a non-empty list."""
    if pages is None:
        raise InvalidImageError("PDF export input cannot be None.")

    if isinstance(pages, (np.ndarray, TransformationResult, EnhancementResult, ScanResult)):
        return [pages]

    if isinstance(pages, (str, bytes, bytearray)):
        raise InvalidImageError(
            f"Expected image/result or sequence of pages for PDF export, got {type(pages).__name__}."
        )

    if isinstance(pages, Iterable):
        page_list = list(pages)
        if not page_list:
            raise ExportError("Cannot export PDF from an empty page sequence.")
        return page_list

    raise InvalidImageError(
        f"Expected image/result or sequence of pages for PDF export, got {type(pages).__name__}."
    )


def _resolve_pdf_options(
    cfg: dict[str, Any],
    *,
    page_layout: str | None,
    fit_mode: str | None,
    resolution_dpi: int | None,
    jpeg_quality: int | None,
    page_orientation: str,
    max_pages: int | None,
    title: str | None,
) -> tuple[str, str, int, int, str, int, str | None]:
    """Resolve and validate PDF rendering parameters from overrides and config."""
    eff_layout = (
        page_layout
        if page_layout is not None
        else get_config_value(cfg, "export.pdf.page_layout", "auto")
    )
    if not isinstance(eff_layout, str) or eff_layout not in VALID_PDF_LAYOUTS:
        raise ConfigurationError(
            f"export.pdf.page_layout must be one of {sorted(VALID_PDF_LAYOUTS)}, "
            f"got {eff_layout!r}."
        )

    eff_fit = (
        fit_mode
        if fit_mode is not None
        else get_config_value(cfg, "export.pdf.fit_mode", "contain")
    )
    if not isinstance(eff_fit, str) or eff_fit not in VALID_PDF_FIT_MODES:
        raise ConfigurationError(
            f"export.pdf.fit_mode must be one of {sorted(VALID_PDF_FIT_MODES)}, "
            f"got {eff_fit!r}."
        )

    eff_dpi = _validate_positive_int(
        resolution_dpi
        if resolution_dpi is not None
        else get_config_value(cfg, "export.pdf.resolution_dpi", 200),
        field_name="export.pdf.resolution_dpi",
    )
    eff_quality = _validate_int_range(
        jpeg_quality
        if jpeg_quality is not None
        else get_config_value(cfg, "export.pdf.jpeg_quality", 85),
        field_name="export.pdf.jpeg_quality",
        minimum=1,
        maximum=100,
    )
    if not isinstance(page_orientation, str) or page_orientation not in VALID_PAGE_ORIENTATIONS:
        raise ConfigurationError(
            f"page_orientation must be one of {sorted(VALID_PAGE_ORIENTATIONS)}, "
            f"got {page_orientation!r}."
        )

    eff_max_pages = _validate_positive_int(
        max_pages
        if max_pages is not None
        else get_config_value(cfg, "export.pdf.max_pages", 100),
        field_name="export.pdf.max_pages",
    )

    if title is not None and not isinstance(title, str):
        raise ConfigurationError(f"PDF title must be a string or None, got {type(title).__name__}.")

    return eff_layout, eff_fit, eff_dpi, eff_quality, page_orientation, eff_max_pages, title


def compute_pdf_page_size_px(
    image_size: tuple[int, int],
    *,
    page_layout: str = "auto",
    resolution_dpi: int = 200,
    page_orientation: str = "auto",
    config: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Compute target PDF page pixel dimensions ``(width, height)`` at ``resolution_dpi``."""
    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise ConfigurationError(f"image_size must be (width, height), got {image_size!r}.")
    src_w, src_h = image_size[0], image_size[1]
    if not _is_int(src_w) or src_w <= 0 or not _is_int(src_h) or src_h <= 0:
        raise InvalidImageError(f"Image dimensions must be positive integers, got {image_size!r}.")

    if not isinstance(page_layout, str) or page_layout not in VALID_PDF_LAYOUTS:
        raise ConfigurationError(
            f"page_layout must be one of {sorted(VALID_PDF_LAYOUTS)}, got {page_layout!r}."
        )
    _validate_positive_int(resolution_dpi, field_name="resolution_dpi")
    if not isinstance(page_orientation, str) or page_orientation not in VALID_PAGE_ORIENTATIONS:
        raise ConfigurationError(
            f"page_orientation must be one of {sorted(VALID_PAGE_ORIENTATIONS)}, "
            f"got {page_orientation!r}."
        )

    if page_layout == "auto":
        return int(src_w), int(src_h)

    cfg = _resolve_config_dict(config)
    base_w, base_h = _BASE_STANDARD_300DPI[page_layout]
    cfg_w = get_config_value(cfg, f"transformation.standard_dimensions.{page_layout}.width", base_w)
    cfg_h = get_config_value(cfg, f"transformation.standard_dimensions.{page_layout}.height", base_h)
    _validate_positive_int(cfg_w, field_name=f"transformation.standard_dimensions.{page_layout}.width")
    _validate_positive_int(cfg_h, field_name=f"transformation.standard_dimensions.{page_layout}.height")

    scale = float(resolution_dpi) / 300.0
    short_px = max(1, int(round(min(cfg_w, cfg_h) * scale)))
    long_px = max(1, int(round(max(cfg_w, cfg_h) * scale)))

    if page_orientation == "portrait":
        return short_px, long_px
    if page_orientation == "landscape":
        return long_px, short_px
    # "auto": adapt each page independently to its own natural portrait/landscape orientation
    return (long_px, short_px) if src_w > src_h else (short_px, long_px)


def fit_image_to_pdf_page(
    pil_image: Image.Image,
    target_size: tuple[int, int],
    *,
    fit_mode: str = "contain",
) -> Image.Image:
    """Render a Pillow Image ('L' or 'RGB') onto a PDF page canvas of ``target_size``."""
    if not isinstance(pil_image, Image.Image):
        raise InvalidImageError(f"Expected PIL.Image.Image, got {type(pil_image).__name__}.")
    if pil_image.mode not in {"L", "RGB"}:
        raise InvalidImageError(f"Expected 'L' or 'RGB' Pillow image, got mode {pil_image.mode!r}.")
    if not isinstance(fit_mode, str) or fit_mode not in VALID_PDF_FIT_MODES:
        raise ConfigurationError(
            f"fit_mode must be one of {sorted(VALID_PDF_FIT_MODES)}, got {fit_mode!r}."
        )
    if not isinstance(target_size, (tuple, list)) or len(target_size) != 2:
        raise ConfigurationError(f"target_size must be (width, height), got {target_size!r}.")
    target_w, target_h = target_size[0], target_size[1]
    if not _is_int(target_w) or target_w <= 0 or not _is_int(target_h) or target_h <= 0:
        raise ConfigurationError(f"target_size values must be positive ints, got {target_size!r}.")

    src_w, src_h = int(pil_image.size[0]), int(pil_image.size[1])
    if (src_w, src_h) == (target_w, target_h):
        return pil_image.copy()

    resampling = (
        Image.Resampling.LANCZOS
        if target_w < src_w or target_h < src_h
        else Image.Resampling.BICUBIC
    )

    if fit_mode == "stretch":
        return pil_image.resize((target_w, target_h), resample=resampling)

    bg_color: int | tuple[int, int, int] = 255 if pil_image.mode == "L" else (255, 255, 255)
    if fit_mode == "contain":
        scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
        new_w = max(1, min(target_w, int(round(src_w * scale))))
        new_h = max(1, min(target_h, int(round(src_h * scale))))
        resized = pil_image.resize((new_w, new_h), resample=resampling)
        try:
            canvas = Image.new(pil_image.mode, (target_w, target_h), color=bg_color)
            offset_x = (target_w - new_w) // 2
            offset_y = (target_h - new_h) // 2
            canvas.paste(resized, (offset_x, offset_y))
            return canvas
        finally:
            resized.close()

    # fit_mode == "cover"
    scale = max(float(target_w) / float(src_w), float(target_h) / float(src_h))
    new_w = max(target_w, int(round(src_w * scale)))
    new_h = max(target_h, int(round(src_h * scale)))
    resized = pil_image.resize((new_w, new_h), resample=resampling)
    try:
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        return resized.crop((left, top, left + target_w, top + target_h))
    finally:
        resized.close()


def _render_pdf_payload(
    page_sources: list[ExportSource],
    *,
    cfg: dict[str, Any],
    page_layout: str,
    fit_mode: str,
    resolution_dpi: int,
    jpeg_quality: int,
    page_orientation: str,
    max_pages: int,
    title: str | None,
) -> tuple[bytes, tuple[tuple[int, int], ...], tuple[tuple[float, float], ...]]:
    """Render validated pages into an in-memory PDF byte payload."""
    if len(page_sources) > max_pages:
        raise ExportError(
            f"PDF page count ({len(page_sources)}) exceeds maximum allowed ({max_pages}).",
            context={"page_count": len(page_sources), "max_pages": max_pages},
        )

    rendered_pages: list[Image.Image] = []
    page_sizes_px: list[tuple[int, int]] = []
    page_sizes_pt: list[tuple[float, float]] = []

    try:
        for src in page_sources:
            arr = resolve_export_image(src)
            pil_src = numpy_to_pil_image(arr)
            try:
                target_px = compute_pdf_page_size_px(
                    pil_src.size,
                    page_layout=page_layout,
                    resolution_dpi=resolution_dpi,
                    page_orientation=page_orientation,
                    config=cfg,
                )
                fitted = fit_image_to_pdf_page(pil_src, target_px, fit_mode=fit_mode)
            finally:
                pil_src.close()

            rendered_pages.append(fitted)
            w_px, h_px = int(fitted.size[0]), int(fitted.size[1])
            page_sizes_px.append((w_px, h_px))
            page_sizes_pt.append(
                (
                    float(w_px) * 72.0 / float(resolution_dpi),
                    float(h_px) * 72.0 / float(resolution_dpi),
                )
            )

        save_kwargs: dict[str, Any] = {
            "format": "PDF",
            "save_all": True,
            "append_images": rendered_pages[1:],
            "resolution": float(resolution_dpi),
            "quality": jpeg_quality,
        }
        if title is not None:
            save_kwargs["title"] = title

        buf = io.BytesIO()
        try:
            rendered_pages[0].save(buf, **save_kwargs)
        except (OSError, ValueError) as exc:
            raise ExportError(f"Failed to generate PDF document: {exc}") from exc

        payload = buf.getvalue()
        if not payload.startswith(b"%PDF-"):
            raise ExportError("Generated PDF output failed header validation.")
        return payload, tuple(page_sizes_px), tuple(page_sizes_pt)
    finally:
        for im in rendered_pages:
            try:
                im.close()
            except Exception:
                pass


def export_pdf_bytes(
    pages: ExportSource | Sequence[ExportSource],
    *,
    page_layout: str | None = None,
    fit_mode: str | None = None,
    resolution_dpi: int | None = None,
    jpeg_quality: int | None = None,
    page_orientation: str = "auto",
    max_pages: int | None = None,
    title: str | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> PdfExportResult:
    """Render one or more scanned pages into an in-memory PDF document."""
    _validate_artifacts(artifacts)
    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    page_list = _normalize_pdf_pages_input(pages)
    (
        eff_layout,
        eff_fit,
        eff_dpi,
        eff_quality,
        eff_orient,
        eff_max_pages,
        eff_title,
    ) = _resolve_pdf_options(
        cfg,
        page_layout=page_layout,
        fit_mode=fit_mode,
        resolution_dpi=resolution_dpi,
        jpeg_quality=jpeg_quality,
        page_orientation=page_orientation,
        max_pages=max_pages,
        title=title,
    )

    payload, sizes_px, sizes_pt = _render_pdf_payload(
        page_list,
        cfg=cfg,
        page_layout=eff_layout,
        fit_mode=eff_fit,
        resolution_dpi=eff_dpi,
        jpeg_quality=eff_quality,
        page_orientation=eff_orient,
        max_pages=eff_max_pages,
        title=eff_title,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_export_timing(artifacts, elapsed_ms)
    return PdfExportResult(
        data=payload,
        output_path=None,
        size_bytes=len(payload),
        page_count=len(page_list),
        page_layout=eff_layout,
        fit_mode=eff_fit,
        page_orientation=eff_orient,
        resolution_dpi=eff_dpi,
        jpeg_quality=eff_quality,
        page_sizes_px=sizes_px,
        page_sizes_pt=sizes_pt,
        timing_ms=float(elapsed_ms),
    )


def export_pdf(
    pages: ExportSource | Sequence[ExportSource],
    output_path: Path | str | None = None,
    *,
    overwrite: bool = True,
    page_layout: str | None = None,
    fit_mode: str | None = None,
    resolution_dpi: int | None = None,
    jpeg_quality: int | None = None,
    page_orientation: str = "auto",
    max_pages: int | None = None,
    title: str | None = None,
    config: dict[str, Any] | None = None,
    artifacts: PipelineArtifacts | None = None,
) -> PdfExportResult:
    """Render one or more scanned pages to PDF and publish atomically to disk."""
    _validate_artifacts(artifacts)
    _validate_bool(overwrite, field_name="overwrite")
    t0 = time.perf_counter()
    cfg = _resolve_config_dict(config)
    page_list = _normalize_pdf_pages_input(pages)
    (
        eff_layout,
        eff_fit,
        eff_dpi,
        eff_quality,
        eff_orient,
        eff_max_pages,
        eff_title,
    ) = _resolve_pdf_options(
        cfg,
        page_layout=page_layout,
        fit_mode=fit_mode,
        resolution_dpi=resolution_dpi,
        jpeg_quality=jpeg_quality,
        page_orientation=page_orientation,
        max_pages=max_pages,
        title=title,
    )

    target = resolve_output_file_path(
        output_path,
        default_ext=".pdf",
        allowed_extensions=frozenset({".pdf"}),
        config=cfg,
    )

    payload, sizes_px, sizes_pt = _render_pdf_payload(
        page_list,
        cfg=cfg,
        page_layout=eff_layout,
        fit_mode=eff_fit,
        resolution_dpi=eff_dpi,
        jpeg_quality=eff_quality,
        page_orientation=eff_orient,
        max_pages=eff_max_pages,
        title=eff_title,
    )

    published_path = write_bytes_atomically(payload, target, overwrite=overwrite)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_export_timing(artifacts, elapsed_ms)
    return PdfExportResult(
        data=payload,
        output_path=published_path,
        size_bytes=len(payload),
        page_count=len(page_list),
        page_layout=eff_layout,
        fit_mode=eff_fit,
        page_orientation=eff_orient,
        resolution_dpi=eff_dpi,
        jpeg_quality=eff_quality,
        page_sizes_px=sizes_px,
        page_sizes_pt=sizes_pt,
        timing_ms=float(elapsed_ms),
    )


__all__ = [
    "VALID_PDF_LAYOUTS",
    "VALID_PDF_FIT_MODES",
    "VALID_PAGE_ORIENTATIONS",
    "PdfExportResult",
    "compute_pdf_page_size_px",
    "fit_image_to_pdf_page",
    "export_pdf_bytes",
    "export_pdf",
]
