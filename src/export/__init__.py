"""Image and PDF document export module (Phase 10)."""

from src.export.image_export import (
    DEFAULT_IMAGE_FORMAT,
    SUPPORTED_IMAGE_FORMATS,
    ExportSource,
    ImageExportResult,
    export_image,
    export_image_bytes,
    export_jpeg,
    export_png,
    numpy_to_pil_image,
    resolve_export_image,
    resolve_image_export_format,
    resolve_output_file_path,
    write_bytes_atomically,
)
from src.export.manager import (
    DocumentExportManager,
    QueuedPage,
)
from src.export.pdf_export import (
    VALID_PAGE_ORIENTATIONS,
    VALID_PDF_FIT_MODES,
    VALID_PDF_LAYOUTS,
    PdfExportResult,
    compute_pdf_page_size_px,
    export_pdf,
    export_pdf_bytes,
    fit_image_to_pdf_page,
)

__all__ = [
    "DEFAULT_IMAGE_FORMAT",
    "SUPPORTED_IMAGE_FORMATS",
    "VALID_PDF_LAYOUTS",
    "VALID_PDF_FIT_MODES",
    "VALID_PAGE_ORIENTATIONS",
    "ExportSource",
    "ImageExportResult",
    "PdfExportResult",
    "QueuedPage",
    "DocumentExportManager",
    "resolve_export_image",
    "numpy_to_pil_image",
    "resolve_image_export_format",
    "resolve_output_file_path",
    "write_bytes_atomically",
    "export_image_bytes",
    "export_image",
    "export_png",
    "export_jpeg",
    "compute_pdf_page_size_px",
    "fit_image_to_pdf_page",
    "export_pdf_bytes",
    "export_pdf",
]
