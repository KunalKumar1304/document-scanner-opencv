"""Multi-page document session queue management (Phase 10).

Provides :class:`QueuedPage` and :class:`DocumentExportManager` for managing
multi-page scanned documents (add, inspect, replace, rotate, reorder, delete,
and export combined PDFs) with strict copy isolation so caller mutations never
corrupt internal queue state.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from src.export.image_export import (
    ExportSource,
    ImageExportResult,
    _is_int,
    _resolve_config_dict,
    _validate_positive_int,
    export_image,
    export_image_bytes,
    resolve_export_image,
)
from src.export.pdf_export import (
    PdfExportResult,
    export_pdf,
    export_pdf_bytes,
)
from src.transformation.perspective import TransformationResult, rotate_warped_image
from src.utils.config import get_config_value
from src.utils.exceptions import ConfigurationError, ExportError
from src.utils.types import (
    EnhancementResult,
    PipelineArtifacts,
    ScanResult,
)


@dataclass(slots=True)
class QueuedPage:
    """Snapshot representation of a single queued scanned page."""

    page_id: str
    image: np.ndarray
    title: str
    source_name: str
    rotation_degrees: int = 0
    enhancement_mode: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _clone_queued_page(page: QueuedPage) -> QueuedPage:
    """Return an isolated snapshot copy of a QueuedPage."""
    return QueuedPage(
        page_id=page.page_id,
        image=np.array(page.image, dtype=np.uint8, copy=True, order="C"),
        title=page.title,
        source_name=page.source_name,
        rotation_degrees=int(page.rotation_degrees),
        enhancement_mode=page.enhancement_mode,
        metadata=copy.deepcopy(page.metadata),
    )


def _extract_source_details(
    source: ExportSource,
    *,
    default_title: str,
    title: str | None,
    rotation_degrees: int,
    metadata: dict[str, Any] | None,
) -> tuple[np.ndarray, str, str, str | None, dict[str, Any]]:
    """Validate source, apply optional rotation via rotate_warped_image, and copy metadata."""
    if title is not None and not isinstance(title, str):
        raise ConfigurationError(f"Page title must be a string or None, got {type(title).__name__}.")
    if metadata is not None and not isinstance(metadata, dict):
        raise ConfigurationError(
            f"Page metadata must be a dictionary or None, got {type(metadata).__name__}."
        )

    raw_img = resolve_export_image(source)
    owned_img = rotate_warped_image(raw_img, rotation_degrees)

    source_name = ""
    enhancement_mode: str | None = None
    derived_meta: dict[str, Any] = {}

    if isinstance(source, ScanResult):
        source_name = source.metadata.source_name or ""
        if source.enhancement is not None:
            enhancement_mode = source.enhancement.mode
            derived_meta["is_binary"] = bool(source.enhancement.is_binary)
            derived_meta["shadow_corrected"] = bool(source.enhancement.shadow_corrected)
        derived_meta["manual_override"] = bool(source.manual_override)
    elif isinstance(source, EnhancementResult):
        enhancement_mode = source.mode
        derived_meta["is_binary"] = bool(source.is_binary)
        derived_meta["shadow_corrected"] = bool(source.shadow_corrected)
    elif isinstance(source, TransformationResult):
        derived_meta["output_orientation"] = source.output_orientation
        derived_meta["detection_succeeded"] = bool(source.detection_succeeded)

    if metadata is not None:
        derived_meta.update(copy.deepcopy(metadata))

    eff_title = title if title is not None else (source_name or default_title)
    return owned_img, eff_title, source_name, enhancement_mode, derived_meta


class DocumentExportManager:
    """In-memory multi-page document scan queue with copy isolation and PDF export."""

    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        max_pages: int | None = None,
    ) -> None:
        self._config: dict[str, Any] = copy.deepcopy(_resolve_config_dict(config))
        eff_max = (
            max_pages
            if max_pages is not None
            else get_config_value(self._config, "export.pdf.max_pages", 100)
        )
        self._max_pages: int = _validate_positive_int(
            eff_max, field_name="export.pdf.max_pages"
        )
        self._pages: list[QueuedPage] = []
        self._sequence_counter: int = 0

    @property
    def page_count(self) -> int:
        """Return the number of pages currently in the queue."""
        return len(self._pages)

    @property
    def is_empty(self) -> bool:
        """Return True when no pages are queued."""
        return len(self._pages) == 0

    @property
    def max_pages(self) -> int:
        """Return the maximum number of pages permitted in the queue."""
        return self._max_pages

    def _resolve_index(self, selector: int | str) -> int:
        """Resolve a 0-based integer index or string page_id to a list index."""
        if _is_int(selector):
            if selector < 0 or selector >= len(self._pages):
                raise ExportError(
                    f"Page index {selector} out of bounds for queue of size {len(self._pages)}.",
                    context={"selector": selector, "page_count": len(self._pages)},
                )
            return int(selector)

        if isinstance(selector, str):
            for idx, page in enumerate(self._pages):
                if page.page_id == selector:
                    return idx
            raise ExportError(
                f"No queued page found with page_id={selector!r}.",
                context={"selector": selector},
            )

        raise ExportError(
            f"Page selector must be a 0-based int index or string page_id, got {type(selector).__name__}."
        )

    def add_page(
        self,
        source: ExportSource,
        *,
        title: str | None = None,
        rotation_degrees: int = 0,
        index: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> QueuedPage:
        """Validate, clone, optionally rotate, and append/insert a page into the queue."""
        if len(self._pages) >= self._max_pages:
            raise ExportError(
                f"Cannot add page: queue already reached max_pages={self._max_pages}.",
                context={"max_pages": self._max_pages},
            )

        insert_at: int
        if index is None:
            insert_at = len(self._pages)
        else:
            if not _is_int(index) or index < 0 or index > len(self._pages):
                raise ExportError(
                    f"Insert index {index!r} out of bounds for queue of size {len(self._pages)}."
                )
            insert_at = int(index)

        next_num = self._sequence_counter + 1
        owned_img, eff_title, source_name, enh_mode, copied_meta = _extract_source_details(
            source,
            default_title=f"Page {next_num}",
            title=title,
            rotation_degrees=rotation_degrees,
            metadata=metadata,
        )

        self._sequence_counter = next_num
        entry = QueuedPage(
            page_id=uuid.uuid4().hex[:12],
            image=owned_img,
            title=eff_title,
            source_name=source_name,
            rotation_degrees=int(rotation_degrees) % 360,
            enhancement_mode=enh_mode,
            metadata=copied_meta,
        )
        self._pages.insert(insert_at, entry)
        return _clone_queued_page(entry)

    def get_page(self, selector: int | str) -> QueuedPage:
        """Return an isolated snapshot copy of the selected queued page."""
        idx = self._resolve_index(selector)
        return _clone_queued_page(self._pages[idx])

    def list_pages(self) -> list[QueuedPage]:
        """Return a new list of isolated snapshot copies for all queued pages in order."""
        return [_clone_queued_page(page) for page in self._pages]

    def replace_page(
        self,
        selector: int | str,
        source: ExportSource,
        *,
        title: str | None = None,
        rotation_degrees: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> QueuedPage:
        """Replace the image (and optional title/metadata) of an existing queued page."""
        idx = self._resolve_index(selector)
        existing = self._pages[idx]
        owned_img, eff_title, source_name, enh_mode, copied_meta = _extract_source_details(
            source,
            default_title=existing.title,
            title=title if title is not None else existing.title,
            rotation_degrees=rotation_degrees,
            metadata=metadata,
        )
        updated = QueuedPage(
            page_id=existing.page_id,
            image=owned_img,
            title=eff_title,
            source_name=source_name or existing.source_name,
            rotation_degrees=int(rotation_degrees) % 360,
            enhancement_mode=enh_mode,
            metadata=copied_meta,
        )
        self._pages[idx] = updated
        return _clone_queued_page(updated)

    def rotate_page(self, selector: int | str, degrees: int = 90) -> QueuedPage:
        """Rotate a queued page clockwise by 0, 90, 180, or 270 deg via rotate_warped_image."""
        idx = self._resolve_index(selector)
        existing = self._pages[idx]
        rotated_img = rotate_warped_image(existing.image, degrees)
        existing.image = rotated_img
        existing.rotation_degrees = (existing.rotation_degrees + int(degrees)) % 360
        return _clone_queued_page(existing)

    def move_page(self, selector: int | str, target_index: int) -> None:
        """Move the selected page to ``target_index`` (0-based)."""
        src_idx = self._resolve_index(selector)
        if not _is_int(target_index) or target_index < 0 or target_index >= len(self._pages):
            raise ExportError(
                f"target_index {target_index!r} out of bounds for queue of size {len(self._pages)}."
            )
        if src_idx == target_index:
            return
        entry = self._pages.pop(src_idx)
        self._pages.insert(int(target_index), entry)

    def reorder_pages(self, order: Sequence[int | str]) -> None:
        """Atomically reorder all queued pages according to a complete permutation."""
        if isinstance(order, (str, bytes, bytearray)) or not isinstance(order, Sequence):
            raise ExportError(
                f"order must be a sequence of indices or page_ids, got {type(order).__name__}."
            )
        resolved = [self._resolve_index(item) for item in order]
        expected_count = len(self._pages)
        if len(resolved) != expected_count or len(set(resolved)) != expected_count:
            raise ExportError(
                "reorder_pages requires an exact permutation covering every queued page once.",
                context={"expected_count": expected_count, "provided_count": len(resolved)},
            )
        self._pages = [self._pages[idx] for idx in resolved]

    def remove_page(self, selector: int | str) -> QueuedPage:
        """Delete a page from the queue and return an isolated copy of the removed page."""
        idx = self._resolve_index(selector)
        removed = self._pages.pop(idx)
        return _clone_queued_page(removed)

    def clear(self) -> int:
        """Remove all queued pages and return the count cleared."""
        count = len(self._pages)
        self._pages.clear()
        return count

    def export_page_bytes(
        self,
        selector: int | str,
        *,
        fmt: str | None = None,
        dpi: int | None = None,
        compression_level: int | None = None,
        optimize: bool | None = None,
        quality: int | None = None,
        subsampling: int | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> ImageExportResult:
        """Encode a single queued page as PNG or JPEG bytes."""
        idx = self._resolve_index(selector)
        return export_image_bytes(
            self._pages[idx].image,
            fmt=fmt,
            dpi=dpi,
            compression_level=compression_level,
            optimize=optimize,
            quality=quality,
            subsampling=subsampling,
            config=self._config,
            artifacts=artifacts,
        )

    def export_page(
        self,
        selector: int | str,
        output_path: Path | str | None = None,
        *,
        fmt: str | None = None,
        overwrite: bool = True,
        dpi: int | None = None,
        compression_level: int | None = None,
        optimize: bool | None = None,
        quality: int | None = None,
        subsampling: int | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> ImageExportResult:
        """Export a single queued page as PNG or JPEG to disk."""
        idx = self._resolve_index(selector)
        return export_image(
            self._pages[idx].image,
            output_path,
            fmt=fmt,
            overwrite=overwrite,
            dpi=dpi,
            compression_level=compression_level,
            optimize=optimize,
            quality=quality,
            subsampling=subsampling,
            config=self._config,
            artifacts=artifacts,
        )

    def export_pdf_bytes(
        self,
        *,
        page_layout: str | None = None,
        fit_mode: str | None = None,
        resolution_dpi: int | None = None,
        jpeg_quality: int | None = None,
        page_orientation: str = "auto",
        title: str | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> PdfExportResult:
        """Export all queued pages in order as an in-memory combined PDF."""
        if self.is_empty:
            raise ExportError("Cannot export PDF from an empty document queue.")
        return export_pdf_bytes(
            [page.image for page in self._pages],
            page_layout=page_layout,
            fit_mode=fit_mode,
            resolution_dpi=resolution_dpi,
            jpeg_quality=jpeg_quality,
            page_orientation=page_orientation,
            max_pages=self._max_pages,
            title=title,
            config=self._config,
            artifacts=artifacts,
        )

    def export_pdf(
        self,
        output_path: Path | str | None = None,
        *,
        overwrite: bool = True,
        page_layout: str | None = None,
        fit_mode: str | None = None,
        resolution_dpi: int | None = None,
        jpeg_quality: int | None = None,
        page_orientation: str = "auto",
        title: str | None = None,
        artifacts: PipelineArtifacts | None = None,
    ) -> PdfExportResult:
        """Export all queued pages in order to a combined PDF file."""
        if self.is_empty:
            raise ExportError("Cannot export PDF from an empty document queue.")
        return export_pdf(
            [page.image for page in self._pages],
            output_path,
            overwrite=overwrite,
            page_layout=page_layout,
            fit_mode=fit_mode,
            resolution_dpi=resolution_dpi,
            jpeg_quality=jpeg_quality,
            page_orientation=page_orientation,
            max_pages=self._max_pages,
            title=title,
            config=self._config,
            artifacts=artifacts,
        )


__all__ = [
    "QueuedPage",
    "DocumentExportManager",
]
