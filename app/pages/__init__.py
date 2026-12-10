"""Multi-page section views for the Streamlit Document Scanner application."""

from __future__ import annotations

from app.pages import (
    detection,
    enhancement,
    evaluation,
    export,
    home,
    manual_adjustment,
    scan,
    upload,
)

__all__ = [
    "home",
    "upload",
    "detection",
    "scan",
    "enhancement",
    "manual_adjustment",
    "export",
    "evaluation",
]
