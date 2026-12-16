"""Interactive 4-corner personal dataset annotation, validation, and overlay tool
(Phase 11 — Step 4).

Supports three CLI modes:
- ``--annotate``: OpenCV GUI four-corner collector operating strictly in
  EXIF-corrected runtime display space (``load_image(..., exif_auto_orient=True)``).
- ``--validate``: Headless schema, geometry, SHA-256, EXIF, clipping vs.
  boundary-touching, duplicate, and quota-coverage validator.
- ``--render-overlays``: Generates verification overlay PNGs and stratified
  contact sheets under ``results/comparisons/step4_personal_verification/``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import ctypes
import ctypes.wintypes as wintypes
from dataclasses import dataclass, field
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.audit_datasets import _compute_dhash64  # noqa: E402
from experiments.verify_external_annotations import render_contact_sheet  # noqa: E402
from src.detection.geometry import (  # noqa: E402
    GeometryError,
    order_quad_cyclic,
    polygon_signed_area,
)
from src.preprocessing.loader import load_image  # noqa: E402
from src.utils.paths import get_data_dir, get_results_dir  # noqa: E402


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"})
DOCUMENT_ORIENTATIONS = (0, 90, 180, 270)
POSITION_CATEGORIES = ("center", "left", "right", "other_off_center")
LIGHTING_CONDITIONS = ("bright_even", "uneven_shadow", "low_light", "warm_or_overhead")
BACKGROUND_TYPES = ("dark_contrast", "light_contrast", "textured_or_wood", "cluttered")
EDGE_NAMES = ("top", "right", "bottom", "left")

# Strictly unique single-character key bindings (plus alias Enter=13/10 for save, Esc=27 for quit).
KEY_ACTIONS: dict[str, str] = {
    "z": "undo_vertex",
    "r": "reset_vertices",
    "c": "toggle_clipped",
    "b": "toggle_touches_boundary",
    "o": "cycle_document_orientation",
    "p": "cycle_position_category",
    "l": "cycle_lighting_condition",
    "k": "cycle_background_type",
    "s": "save_annotation",
    "[": "prev_image",
    "]": "next_image",
    "q": "quit_session",
}

BOUNDARY_TOUCH_TOL_PX = 4.0
MIN_AREA_RATIO = 0.01
TARGET_TOTAL_PHOTOS = 60
MIN_TOTAL_PHOTOS = 50
TARGET_FULLY_VISIBLE = 56
TARGET_CLIPPED = 4

DEFAULT_WORKAREA = (1280, 720)
MIN_VALID_WORKAREA_DIM = 200
RESERVED_DECORATION_W = 24
RESERVED_DECORATION_H = 52
RESIZE_HYSTERESIS_PX = 4
MIN_RESIZABLE_CANVAS_W = 520
MIN_RESIZABLE_CANVAS_H = 380

# Ordered display legend matching exact KEY_ACTIONS (unique controls, no conflicts).
SHORTCUT_LEGEND_LINES: tuple[str, ...] = (
    "L-Click : Place corner (TL->TR->BR->BL)",
    "L-Drag  : Refine nearest corner",
    "Z / R-Clk: Undo last corner",
    "R       : Reset all corners",
    "C       : Toggle is_clipped",
    "B       : Toggle touches_boundary",
    "O       : Cycle orientation (0/90/180/270)",
    "P       : Cycle position",
    "L       : Cycle lighting",
    "K       : Cycle background",
    "S/Enter : Validate & save",
    "[ / ]   : Prev / Next image",
    "Q / Esc : Save progress & quit",
)


def verify_unique_key_bindings() -> None:
    """Assert every interactive action and alias maps cleanly with zero collisions."""
    actions = list(KEY_ACTIONS.values())
    if len(KEY_ACTIONS) != len(set(KEY_ACTIONS.keys())):
        raise ValueError("Duplicate keys detected in KEY_ACTIONS.")
    if len(actions) != len(set(actions)):
        raise ValueError("Duplicate actions assigned in KEY_ACTIONS.")
    reserved_ords = {ord(k) for k in KEY_ACTIONS}
    for alias in (13, 10, 27):
        if alias in reserved_ords:
            raise ValueError(f"Alias key code {alias} collides with KEY_ACTIONS.")


def compute_sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file sequentially."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_exif_metadata(image_bytes: bytes) -> dict[str, Any]:
    """Read raw stored dimensions, EXIF tag 274 stratum, and optional camera model without modifying bytes."""
    bio = io.BytesIO(image_bytes)
    img: Image.Image | None = None
    try:
        img = Image.open(bio)
        raw_w, raw_h = int(img.size[0]), int(img.size[1])
        exif_data = img.getexif()
        raw_tag = exif_data.get(274) if exif_data is not None and 274 in exif_data else None
        model_raw = exif_data.get(272) if exif_data is not None and 272 in exif_data else ""
        device_model = str(model_raw).strip() if model_raw else ""

        if raw_tag is None:
            exif_tag: int | None = None
            exif_stratum = "missing_exif"
        elif isinstance(raw_tag, int) and not isinstance(raw_tag, bool) and 1 <= raw_tag <= 8:
            exif_tag = int(raw_tag)
            exif_stratum = f"orientation_{exif_tag}" if exif_tag in {1, 3, 6, 8} else f"mirrored_or_rare_{exif_tag}"
        else:
            exif_tag = None
            exif_stratum = "invalid_exif_tag"

        return {
            "raw_width": raw_w,
            "raw_height": raw_h,
            "exif_tag": exif_tag,
            "exif_stratum": exif_stratum,
            "device_model": device_model,
        }
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass
        bio.close()


def detect_boundary_edges(
    corners: list[list[float]] | list[tuple[float, float]],
    width: int,
    height: int,
    *,
    tolerance_px: float = BOUNDARY_TOUCH_TOL_PX,
) -> list[str]:
    """Return sorted boundary edge names touched by any vertex within ``tolerance_px``."""
    touched: set[str] = set()
    max_x = float(max(0, width - 1))
    max_y = float(max(0, height - 1))
    for pt in corners:
        x, y = float(pt[0]), float(pt[1])
        if y <= tolerance_px:
            touched.add("top")
        if y >= max_y - tolerance_px:
            touched.add("bottom")
        if x <= tolerance_px:
            touched.add("left")
        if x >= max_x - tolerance_px:
            touched.add("right")
    return [e for e in EDGE_NAMES if e in touched]


def screen_to_image_coords(
    sx: float,
    sy: float,
    scale: float,
    *,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> tuple[float, float]:
    """Convert display canvas pixel coordinates back to EXIF-corrected image space."""
    if scale <= 0.0:
        raise ValueError(f"Display scale must be positive, got {scale}")
    return (float(sx) - float(offset_x)) / scale, (float(sy) - float(offset_y)) / scale


def image_to_screen_coords(
    ix: float,
    iy: float,
    scale: float,
    *,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> tuple[int, int]:
    """Convert EXIF-corrected image coordinates to display canvas pixels."""
    if scale <= 0.0:
        raise ValueError(f"Display scale must be positive, got {scale}")
    return (
        int(round(float(offset_x) + float(ix) * scale)),
        int(round(float(offset_y) + float(iy) * scale)),
    )


def get_usable_screen_workarea() -> tuple[int, int]:
    """Detect usable desktop workarea excluding taskbar safely across Win32, Tk, or headless."""
    # 1. Windows desktop work area via SPI_GETWORKAREA (0x0030)
    try:
        if sys.platform.startswith("win") and hasattr(ctypes, "windll"):
            rect = wintypes.RECT()
            ok = ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
            if ok:
                w = int(rect.right) - int(rect.left)
                h = int(rect.bottom) - int(rect.top)
                if w >= MIN_VALID_WORKAREA_DIM and h >= MIN_VALID_WORKAREA_DIM:
                    return w, h
    except Exception:
        pass

    # 2. Cross-platform exception-safe Tkinter screen query
    root = None
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        sw = int(root.winfo_screenwidth())
        sh = int(root.winfo_screenheight()) - 64
        if sw >= MIN_VALID_WORKAREA_DIM and sh >= MIN_VALID_WORKAREA_DIM:
            return sw, sh
    except Exception:
        pass
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass

    return DEFAULT_WORKAREA


@dataclass(frozen=True, slots=True)
class GuiLayoutGeometry:
    """Explicit immutable geometry linking canvas space, viewport letterboxing, and image space."""

    canvas_w: int
    canvas_h: int
    sidebar_x: int
    sidebar_w: int
    bottom_y: int
    bottom_h: int
    viewport_w: int
    viewport_h: int
    img_x0: int
    img_y0: int
    disp_w: int
    disp_h: int
    scale: float
    corr_w: int
    corr_h: int
    inner_pad: int

    def contains_screen_point(self, sx: float, sy: float) -> bool:
        """Return True iff canvas coordinate ``(sx, sy)`` lies strictly inside the displayed photo."""
        if not (math.isfinite(sx) and math.isfinite(sy)):
            return False
        return (
            self.img_x0 <= sx < (self.img_x0 + self.disp_w)
            and self.img_y0 <= sy < (self.img_y0 + self.disp_h)
        )

    def screen_to_image(self, sx: float, sy: float) -> tuple[float, float]:
        """Map a validated inside-photo canvas coordinate cleanly to EXIF-corrected image space."""
        ix, iy = screen_to_image_coords(
            sx, sy, self.scale, offset_x=float(self.img_x0), offset_y=float(self.img_y0)
        )
        cx = max(0.0, min(float(self.corr_w - 1), ix))
        cy = max(0.0, min(float(self.corr_h - 1), iy))
        return cx, cy

    def image_to_screen(self, ix: float, iy: float) -> tuple[int, int]:
        """Project an EXIF-corrected image coordinate onto the rendered canvas."""
        return image_to_screen_coords(
            ix, iy, self.scale, offset_x=float(self.img_x0), offset_y=float(self.img_y0)
        )


def compute_gui_layout(
    corr_w: int,
    corr_h: int,
    target_w: int,
    target_h: int,
) -> GuiLayoutGeometry:
    """Compute non-overlapping two-panel + bottom-bar layout with aspect-locked photo fitting."""
    if corr_w <= 0 or corr_h <= 0:
        raise ValueError(f"Non-positive source image dims: {(corr_w, corr_h)}")
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Non-positive target canvas dims: {(target_w, target_h)}")

    canvas_w = int(target_w)
    canvas_h = int(target_h)

    # Reserve responsive sidebar and bottom status bar while respecting tight screens
    max_sidebar = max(1, canvas_w - 40)
    desired_sidebar = max(240, min(400, int(round(canvas_w * 0.28))))
    sidebar_w = min(max_sidebar, desired_sidebar)
    if canvas_w < 500:
        sidebar_w = min(max_sidebar, max(80, int(round(canvas_w * 0.36))))
    sidebar_x = canvas_w - sidebar_w

    max_bottom = max(1, canvas_h - 40)
    desired_bottom = 44 if canvas_h >= 420 else max(22, int(round(canvas_h * 0.10)))
    bottom_h = min(max_bottom, desired_bottom)
    bottom_y = canvas_h - bottom_h

    viewport_w = sidebar_x
    viewport_h = bottom_y
    inner_pad = 10 if (viewport_w >= 120 and viewport_h >= 120) else 2

    avail_w = max(1, viewport_w - 2 * inner_pad)
    avail_h = max(1, viewport_h - 2 * inner_pad)

    scale = min(float(avail_w) / float(corr_w), float(avail_h) / float(corr_h))
    disp_w = max(1, min(avail_w, int(math.floor(corr_w * scale))))
    disp_h = max(1, min(avail_h, int(math.floor(corr_h * scale))))

    img_x0 = inner_pad + (avail_w - disp_w) // 2
    img_y0 = inner_pad + (avail_h - disp_h) // 2

    return GuiLayoutGeometry(
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        sidebar_x=sidebar_x,
        sidebar_w=sidebar_w,
        bottom_y=bottom_y,
        bottom_h=bottom_h,
        viewport_w=viewport_w,
        viewport_h=viewport_h,
        img_x0=img_x0,
        img_y0=img_y0,
        disp_w=disp_w,
        disp_h=disp_h,
        scale=scale,
        corr_w=int(corr_w),
        corr_h=int(corr_h),
        inner_pad=inner_pad,
    )


def compute_initial_window_layout(
    corr_w: int,
    corr_h: int,
    *,
    workarea: tuple[int, int] | None = None,
) -> GuiLayoutGeometry:
    """Execute unambiguous 6-step taskbar-safe window sizing and full layout recalculation."""
    # Step 1: Detect usable screen work area
    usable_w, usable_h = workarea if workarea is not None else get_usable_screen_workarea()
    # Step 2: Calculate maximum permitted canvas dimensions within work area + decorations
    max_canvas_w = max(1, int(usable_w) - RESERVED_DECORATION_W)
    max_canvas_h = max(1, int(usable_h) - RESERVED_DECORATION_H)
    # Step 3: Preliminary layout inside permitted screen bounds
    prelim = compute_gui_layout(corr_w, corr_h, max_canvas_w, max_canvas_h)
    # Step 4: Optionally compact window cleanly (still strictly <= max_canvas_w/h)
    compact_w = min(max_canvas_w, prelim.disp_w + 2 * prelim.inner_pad + prelim.sidebar_w)
    preferred_min_h = min(max_canvas_h, 640)
    compact_h = min(
        max_canvas_h,
        max(prelim.disp_h + 2 * prelim.inner_pad + prelim.bottom_h, preferred_min_h),
    )
    # Step 5: Discard prelim and recalculate full layout from final compacted dimensions
    layout = compute_gui_layout(corr_w, corr_h, compact_w, compact_h)
    # Step 6: Assert panel & screen boundary invariants
    if (
        layout.canvas_w > max_canvas_w
        or layout.canvas_h > max_canvas_h
        or layout.img_x0 < 0
        or layout.img_x0 + layout.disp_w > layout.sidebar_x
        or layout.sidebar_x + layout.sidebar_w > layout.canvas_w
        or layout.img_y0 < 0
        or layout.img_y0 + layout.disp_h > layout.bottom_y
        or layout.bottom_y + layout.bottom_h > layout.canvas_h
    ):
        raise AssertionError(f"Layout invariant violated: {layout}")
    return layout


def validate_single_record_geometry(
    *,
    corners: list[Any],
    corr_width: int,
    corr_height: int,
    is_clipped: bool,
    touches_boundary: bool,
    clipped_edges: list[str] | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Validate annotation geometry in EXIF-corrected ``(corr_width, corr_height)`` space.

    Returns ``(is_valid, error_reasons, inferred_touching_edges)``.
    """
    errors: list[str] = []
    if corr_width <= 0 or corr_height <= 0:
        return False, ["non_positive_corrected_dimensions"], []

    if not isinstance(corners, list):
        return False, ["corners_not_a_list"], []

    min_verts = 3 if is_clipped else 4
    if not is_clipped and len(corners) != 4:
        errors.append(f"expected_exact_4_corners_for_non_clipped_got_{len(corners)}")
        return False, errors, []
    if is_clipped and len(corners) < min_verts:
        errors.append(f"clipped_polygon_requires_at_least_3_visible_vertices_got_{len(corners)}")
        return False, errors, []

    try:
        pts = np.asarray(corners, dtype=np.float64)
    except (TypeError, ValueError):
        return False, ["non_numeric_coordinates"], []

    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        return False, ["non_finite_or_bad_shape"], []

    min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    # Never invent coordinates outside frame bounds (especially for clipped docs)
    if min_x < 0.0 or min_y < 0.0 or max_x > float(corr_width) or max_y > float(corr_height):
        errors.append(
            f"coordinates_out_of_bounds:[{min_x:.1f},{max_x:.1f}]x[{min_y:.1f},{max_y:.1f}]_vs_{corr_width}x{corr_height}"
        )

    area = abs(float(polygon_signed_area(pts)))
    area_ratio = area / float(corr_width * corr_height)
    if area_ratio < MIN_AREA_RATIO:
        errors.append(f"area_ratio_below_{MIN_AREA_RATIO}:{area_ratio:.6f}")

    if not is_clipped:
        try:
            order_quad_cyclic(pts, validate_input_order=True)
        except GeometryError as exc:
            errors.append(f"invalid_convex_quad:{exc}")
    else:
        if clipped_edges is not None:
            invalid_edges = [e for e in clipped_edges if e not in EDGE_NAMES]
            if invalid_edges:
                errors.append(f"invalid_clipped_edge_names:{invalid_edges}")

    inferred_touch = detect_boundary_edges(
        [[float(x), float(y)] for x, y in pts], corr_width, corr_height
    )
    if touches_boundary and not inferred_touch:
        errors.append("touches_boundary_true_but_no_vertex_within_boundary_tolerance")

    return len(errors) == 0, errors, inferred_touch


@dataclass
class AnnotationSampleState:
    """Headless interactive state for a single photograph during annotation."""

    sample_id: str
    filename: str
    corr_width: int
    corr_height: int
    image_sha256: str
    exif_tag: int | None
    exif_stratum: str
    raw_width: int
    raw_height: int
    device_model: str = ""
    corners: list[list[float]] = field(default_factory=list)
    is_clipped: bool = False
    clipped_edges: list[str] = field(default_factory=list)
    touches_boundary: bool = False
    document_orientation_deg: int = 0
    position_category: str = "center"
    lighting_condition: str = "bright_even"
    background_type: str = "dark_contrast"

    def add_point(self, x: float, y: float) -> bool:
        """Append a clicked vertex in EXIF-corrected coordinates."""
        if not self.is_clipped and len(self.corners) >= 4:
            return False
        cx = max(0.0, min(float(self.corr_width - 1), float(x)))
        cy = max(0.0, min(float(self.corr_height - 1), float(y)))
        self.corners.append([round(cx, 2), round(cy, 2)])
        return True

    def move_nearest_point(self, x: float, y: float, *, max_dist_px: float = 40.0) -> int | None:
        """Move closest existing vertex within ``max_dist_px`` and return its index."""
        if not self.corners:
            return None
        dists = [math.hypot(pt[0] - x, pt[1] - y) for pt in self.corners]
        best_idx = int(np.argmin(dists))
        if dists[best_idx] > max_dist_px:
            return None
        cx = max(0.0, min(float(self.corr_width - 1), float(x)))
        cy = max(0.0, min(float(self.corr_height - 1), float(y)))
        self.corners[best_idx] = [round(cx, 2), round(cy, 2)]
        return best_idx

    def apply_key(self, key_char: str) -> str:
        """Apply a registered unique single-key action and return the action name."""
        verify_unique_key_bindings()
        action = KEY_ACTIONS.get(key_char)
        if action is None:
            return "noop"
        if action == "undo_vertex":
            if self.corners:
                self.corners.pop()
        elif action == "reset_vertices":
            self.corners.clear()
        elif action == "toggle_clipped":
            self.is_clipped = not self.is_clipped
        elif action == "toggle_touches_boundary":
            self.touches_boundary = not self.touches_boundary
        elif action == "cycle_document_orientation":
            idx = DOCUMENT_ORIENTATIONS.index(self.document_orientation_deg)
            self.document_orientation_deg = DOCUMENT_ORIENTATIONS[(idx + 1) % len(DOCUMENT_ORIENTATIONS)]
        elif action == "cycle_position_category":
            idx = POSITION_CATEGORIES.index(self.position_category)
            self.position_category = POSITION_CATEGORIES[(idx + 1) % len(POSITION_CATEGORIES)]
        elif action == "cycle_lighting_condition":
            idx = LIGHTING_CONDITIONS.index(self.lighting_condition)
            self.lighting_condition = LIGHTING_CONDITIONS[(idx + 1) % len(LIGHTING_CONDITIONS)]
        elif action == "cycle_background_type":
            idx = BACKGROUND_TYPES.index(self.background_type)
            self.background_type = BACKGROUND_TYPES[(idx + 1) % len(BACKGROUND_TYPES)]
        return action

    def to_record(self, *, dhash_hex: str) -> dict[str, Any]:
        """Serialize to canonical ``personal_annotations.json`` record format."""
        touch_edges = detect_boundary_edges(self.corners, self.corr_width, self.corr_height)
        if not self.touches_boundary and touch_edges and not self.is_clipped:
            effective_touch = True
        else:
            effective_touch = bool(self.touches_boundary)

        inferred_clipped = detect_boundary_edges(self.corners, self.corr_width, self.corr_height) if self.is_clipped else []
        eff_clipped_edges = self.clipped_edges if self.clipped_edges else inferred_clipped

        aspect = (
            "portrait"
            if self.corr_height > self.corr_width
            else ("landscape" if self.corr_width > self.corr_height else "square")
        )
        return {
            "sample_id": self.sample_id,
            "filename": self.filename,
            "image_sha256": self.image_sha256,
            "dhash_hex": dhash_hex,
            "raw_width": int(self.raw_width),
            "raw_height": int(self.raw_height),
            "corrected_width": int(self.corr_width),
            "corrected_height": int(self.corr_height),
            "aspect_category": aspect,
            "exif_tag": self.exif_tag,
            "exif_stratum": self.exif_stratum,
            "corners": [[float(x), float(y)] for x, y in self.corners],
            "is_clipped": bool(self.is_clipped),
            "clipped_edges": eff_clipped_edges,
            "touches_boundary": effective_touch,
            "touching_edges": touch_edges,
            "document_orientation_deg": int(self.document_orientation_deg),
            "position_category": self.position_category,
            "lighting_condition": self.lighting_condition,
            "background_type": self.background_type,
            "device_model": self.device_model,
        }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + ``os.replace`` without clobbering on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """Write tabular summary CSV cleanly from annotation records."""
    fields = [
        "sample_id",
        "filename",
        "image_sha256",
        "corrected_width",
        "corrected_height",
        "aspect_category",
        "exif_tag",
        "exif_stratum",
        "is_clipped",
        "touches_boundary",
        "document_orientation_deg",
        "position_category",
        "lighting_condition",
        "background_type",
        "corners",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for rec in sorted(records, key=lambda r: r["sample_id"]):
            row = {k: rec.get(k, "") for k in fields}
            row["corners"] = json.dumps(rec.get("corners", []))
            w.writerow(row)
    os.replace(tmp, path)


def discover_personal_photos(photos_dir: Path) -> list[Path]:
    """Return deterministically sorted supported image paths under ``photos_dir``."""
    if not photos_dir.exists():
        return []
    return sorted(
        (
            p
            for p in photos_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda p: p.relative_to(photos_dir).as_posix().lower(),
    )


def load_annotations_store(json_path: Path) -> dict[str, Any]:
    """Load existing ``personal_annotations.json`` or initialize empty schema envelope."""
    if not json_path.exists():
        return {
            "schema_version": "1.0",
            "coordinate_space": "exif_corrected_load_image",
            "records": [],
        }
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "records" not in data:
        raise ValueError(f"Malformed annotation store schema: {json_path}")
    return data


def save_annotations_store(json_path: Path, csv_path: Path, records: list[dict[str, Any]]) -> None:
    """Persist sorted annotation records atomically to JSON and CSV."""
    ordered = sorted(records, key=lambda r: (r["filename"], r["sample_id"]))
    payload = {
        "schema_version": "1.0",
        "coordinate_space": "exif_corrected_load_image",
        "records": ordered,
    }
    atomic_write_json(json_path, payload)
    atomic_write_csv(csv_path, ordered)


def validate_personal_dataset(
    *,
    photos_dir: Path | None = None,
    annotations_dir: Path | None = None,
) -> dict[str, Any]:
    """Headless validation of personal photos, annotations, SHA-256, duplicates, and quotas."""
    data_dir = get_data_dir()
    eff_photos_dir = photos_dir or (data_dir / "raw" / "personal_photos")
    eff_ann_dir = annotations_dir or (data_dir / "annotations")
    ann_json = eff_ann_dir / "personal_annotations.json"

    photo_paths = discover_personal_photos(eff_photos_dir)
    store = load_annotations_store(ann_json)
    records: list[dict[str, Any]] = list(store.get("records", []))
    by_relpath = {r["filename"]: r for r in records if isinstance(r, dict) and "filename" in r}

    record_issues: list[dict[str, Any]] = []
    valid_standard: list[dict[str, Any]] = []
    valid_clipped: list[dict[str, Any]] = []
    seen_sha: dict[str, list[str]] = {}
    dhash_pairs: list[tuple[str, int]] = []

    photo_rels = {p.relative_to(eff_photos_dir).as_posix() for p in photo_paths}
    unannotated = sorted(photo_rels - set(by_relpath.keys()))
    orphan_records = sorted(set(by_relpath.keys()) - photo_rels)

    for rel in orphan_records:
        record_issues.append({"filename": rel, "errors": ["annotation_missing_raw_image_file"]})

    for p in photo_paths:
        rel = p.relative_to(eff_photos_dir).as_posix()
        rec = by_relpath.get(rel)
        if rec is None:
            continue

        raw_bytes = p.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        seen_sha.setdefault(sha, []).append(rel)

        errs: list[str] = []
        if rec.get("image_sha256") != sha:
            errs.append("image_sha256_mismatch")

        try:
            exif_info = extract_exif_metadata(raw_bytes)
            corr_bgr, _ = load_image(raw_bytes, max_upload_size_mb=100.0, exif_auto_orient=True)
            corr_h, corr_w = int(corr_bgr.shape[0]), int(corr_bgr.shape[1])
            gray = cv2.cvtColor(corr_bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
            dh = _compute_dhash64(Image.fromarray(small))
            dhash_pairs.append((rel, dh))
            del gray, small, corr_bgr
        except Exception as exc:
            record_issues.append({"filename": rel, "errors": [f"image_decode_failed:{exc}"]})
            continue
        finally:
            raw_bytes = b""

        if (rec.get("corrected_width"), rec.get("corrected_height")) != (corr_w, corr_h):
            errs.append(
                f"corrected_dims_mismatch:expected={(corr_w, corr_h)}_got={(rec.get('corrected_width'), rec.get('corrected_height'))}"
            )
        if rec.get("exif_stratum") != exif_info["exif_stratum"]:
            errs.append(f"exif_stratum_mismatch:expected={exif_info['exif_stratum']}_got={rec.get('exif_stratum')}")
        if rec.get("document_orientation_deg") not in DOCUMENT_ORIENTATIONS:
            errs.append(f"invalid_document_orientation:{rec.get('document_orientation_deg')!r}")
        if rec.get("position_category") not in POSITION_CATEGORIES:
            errs.append(f"invalid_position_category:{rec.get('position_category')!r}")
        if rec.get("lighting_condition") not in LIGHTING_CONDITIONS:
            errs.append(f"invalid_lighting_condition:{rec.get('lighting_condition')!r}")
        if rec.get("background_type") not in BACKGROUND_TYPES:
            errs.append(f"invalid_background_type:{rec.get('background_type')!r}")

        is_clipped = bool(rec.get("is_clipped", False))
        geom_ok, geom_errs, _ = validate_single_record_geometry(
            corners=rec.get("corners", []),
            corr_width=corr_w,
            corr_height=corr_h,
            is_clipped=is_clipped,
            touches_boundary=bool(rec.get("touches_boundary", False)),
            clipped_edges=rec.get("clipped_edges"),
        )
        if not geom_ok:
            errs.extend(geom_errs)

        if errs:
            record_issues.append({"filename": rel, "errors": errs})
        elif is_clipped:
            valid_clipped.append(rec)
        else:
            valid_standard.append(rec)

    exact_dups = {sha: paths for sha, paths in seen_sha.items() if len(paths) > 1}
    near_dups: list[dict[str, Any]] = []
    for i in range(len(dhash_pairs)):
        fa, da = dhash_pairs[i]
        for j in range(i + 1, len(dhash_pairs)):
            fb, db = dhash_pairs[j]
            dist = (da ^ db).bit_count()
            if dist <= 5:
                near_dups.append({"file_a": fa, "file_b": fb, "hamming_distance": dist})

    all_valid = valid_standard + valid_clipped
    quota_summary = {
        "raw_photo_count": len(photo_paths),
        "annotated_record_count": len(records),
        "valid_standard_count": len(valid_standard),
        "valid_clipped_count": len(valid_clipped),
        "total_valid_count": len(all_valid),
        "unannotated_files": unannotated,
        "orphan_annotation_files": orphan_records,
        "meets_minimum_50": len(all_valid) >= MIN_TOTAL_PHOTOS and not record_issues and not exact_dups,
        "meets_target_60": len(valid_standard) >= TARGET_FULLY_VISIBLE and len(valid_clipped) >= TARGET_CLIPPED and not record_issues and not exact_dups,
        "position_counts": dict(sorted(Counter(r["position_category"] for r in all_valid).items())),
        "aspect_counts": dict(sorted(Counter(r["aspect_category"] for r in all_valid).items())),
        "document_orientation_counts": dict(sorted(Counter(str(r["document_orientation_deg"]) for r in all_valid).items())),
        "exif_stratum_counts": dict(sorted(Counter(r["exif_stratum"] for r in all_valid).items())),
        "lighting_counts": dict(sorted(Counter(r["lighting_condition"] for r in all_valid).items())),
        "background_counts": dict(sorted(Counter(r["background_type"] for r in all_valid).items())),
        "touches_boundary_standard_count": sum(1 for r in valid_standard if r.get("touches_boundary")),
    }

    report = {
        "schema_version": "1.0",
        "photos_dir": eff_photos_dir.as_posix(),
        "annotations_json": ann_json.as_posix(),
        "valid": bool(len(record_issues) == 0 and len(exact_dups) == 0 and len(unannotated) == 0 and len(all_valid) > 0),
        "record_issues": record_issues,
        "exact_sha256_duplicates": exact_dups,
        "near_dhash_duplicates": near_dups,
        "quota_summary": quota_summary,
    }
    atomic_write_json(eff_ann_dir / "personal_validation_report.json", report)
    return report


def render_personal_overlays(
    *,
    photos_dir: Path | None = None,
    annotations_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Render annotated polygons onto EXIF-corrected photos for visual verification."""
    data_dir = get_data_dir()
    eff_photos_dir = photos_dir or (data_dir / "raw" / "personal_photos")
    eff_ann_dir = annotations_dir or (data_dir / "annotations")
    eff_out_dir = output_dir or (get_results_dir() / "comparisons" / "step4_personal_verification")

    store = load_annotations_store(eff_ann_dir / "personal_annotations.json")
    standard_paths: list[Path] = []
    clipped_paths: list[Path] = []

    for rec in sorted(store.get("records", []), key=lambda r: r["sample_id"]):
        img_path = eff_photos_dir / rec["filename"]
        if not img_path.exists():
            continue
        bgr, _ = load_image(img_path, max_upload_size_mb=100.0, exif_auto_orient=True)
        overlay = draw_annotation_overlay(
            bgr=bgr,
            corners=rec.get("corners", []),
            is_clipped=bool(rec.get("is_clipped", False)),
            touches_boundary=bool(rec.get("touches_boundary", False)),
            sample_id=rec["sample_id"],
            exif_stratum=rec.get("exif_stratum", ""),
            doc_orient=int(rec.get("document_orientation_deg", 0)),
            position_cat=rec.get("position_category", ""),
            lighting_condition=str(rec.get("lighting_condition", "")),
            background_type=str(rec.get("background_type", "")),
            filename=str(rec.get("filename", "")),
        )
        del bgr
        subdir = "clipped" if rec.get("is_clipped") else "standard"
        out_png = eff_out_dir / subdir / f"{rec['sample_id']}.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        ok, enc = cv2.imencode(".png", overlay)
        if not ok:
            raise RuntimeError(f"Failed to encode overlay PNG: {out_png}")
        out_png.write_bytes(enc.tobytes())
        del overlay
        gc.collect()
        if rec.get("is_clipped"):
            clipped_paths.append(out_png)
        else:
            standard_paths.append(out_png)

    sheets: list[str] = []
    for name, paths in (("standard", standard_paths), ("clipped", clipped_paths)):
        if paths:
            cs = render_contact_sheet(
                paths,
                eff_out_dir / f"contact_sheet_{name}.png",
                title=f"Personal Dataset ({name}, n={len(paths)})",
                columns=3 if name == "standard" else 2,
                tile_max_width=640,
            )
            if cs is not None:
                sheets.append(cs.as_posix())

    return {
        "rendered_standard": len(standard_paths),
        "rendered_clipped": len(clipped_paths),
        "contact_sheets": sheets,
    }


def draw_annotation_overlay(
    *,
    bgr: np.ndarray,
    corners: list[list[float]],
    is_clipped: bool,
    touches_boundary: bool,
    sample_id: str,
    exif_stratum: str,
    doc_orient: int,
    position_cat: str,
    lighting_condition: str = "",
    background_type: str = "",
    filename: str = "",
    target_height: int = 720,
) -> np.ndarray:
    """Draw polygon and metadata banner on a scaled EXIF-corrected image for export verification."""
    h, w = bgr.shape[:2]
    scale = float(target_height) / float(max(1, h))
    dst_w = max(200, int(round(w * scale)))
    dst_h = max(200, int(round(h * scale)))
    resized = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)

    banner_h = 46
    canvas = np.full((dst_h + banner_h, dst_w, 3), 24, dtype=np.uint8)
    canvas[banner_h:, :, :] = resized

    color = (0, 140, 255) if is_clipped else ((0, 220, 255) if touches_boundary else (60, 235, 60))
    prefix = "V" if is_clipped else "C"
    extra = f" | {lighting_condition}/{background_type}" if (lighting_condition or background_type) else ""
    name_tok = f" ({filename})" if filename else ""
    banner = (
        f"{sample_id}{name_tok} | EXIF={exif_stratum} | doc={doc_orient}deg | pos={position_cat}"
        f"{extra} | clipped={is_clipped} | touch={touches_boundary}"
    )
    cv2.putText(canvas, banner, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

    if corners:
        s_pts = [(int(round(pt[0] * scale)), int(round(pt[1] * scale)) + banner_h) for pt in corners]
        if len(s_pts) >= 2:
            arr = np.array(s_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [arr], isClosed=(len(s_pts) >= 3), color=color, thickness=2, lineType=cv2.LINE_AA)
        for idx, (px, py) in enumerate(s_pts):
            cx = max(5, min(dst_w - 6, px))
            cy = max(banner_h + 5, min(dst_h + banner_h - 6, py))
            cv2.circle(canvas, (cx, cy), 6, color, -1, lineType=cv2.LINE_AA)
            cv2.putText(canvas, f"{prefix}{idx}", (cx + 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    return canvas


@dataclass
class ScaledPhotoCache:
    """Cached scaled photo and static two-panel GUI canvas avoiding idle full-res resizing."""

    layout_key: tuple[int, int, int, int, int, int]
    scaled_photo_bgr: np.ndarray
    static_base_canvas_bgr: np.ndarray


def build_scaled_photo_cache(corr_bgr: np.ndarray, layout: GuiLayoutGeometry) -> ScaledPhotoCache:
    """Resize EXIF-corrected photo once for ``layout`` and draw static sidebar/status frame."""
    interp = cv2.INTER_AREA if (layout.disp_w < layout.corr_w or layout.disp_h < layout.corr_h) else cv2.INTER_LINEAR
    scaled_photo = cv2.resize(corr_bgr, (layout.disp_w, layout.disp_h), interpolation=interp)

    base = np.full((layout.canvas_h, layout.canvas_w, 3), 26, dtype=np.uint8)
    # Left photo viewport + subtle border around displayed photo
    base[
        layout.img_y0 : layout.img_y0 + layout.disp_h,
        layout.img_x0 : layout.img_x0 + layout.disp_w,
        :,
    ] = scaled_photo
    cv2.rectangle(
        base,
        (max(0, layout.img_x0 - 1), max(0, layout.img_y0 - 1)),
        (min(layout.sidebar_x - 1, layout.img_x0 + layout.disp_w), min(layout.bottom_y - 1, layout.img_y0 + layout.disp_h)),
        (70, 70, 70),
        1,
    )

    # Right sidebar background + divider
    base[: layout.bottom_y, layout.sidebar_x :, :] = (34, 34, 40)
    cv2.line(base, (layout.sidebar_x, 0), (layout.sidebar_x, layout.bottom_y), (85, 85, 95), 1)

    # Bottom bar background + divider
    base[layout.bottom_y :, :, :] = (20, 22, 26)
    cv2.line(base, (0, layout.bottom_y), (layout.canvas_w, layout.bottom_y), (85, 85, 95), 1)

    # Static keyboard shortcut legend in lower half of right sidebar
    sx = layout.sidebar_x + 12
    legend_start_y = max(255, int(layout.bottom_y * 0.50))
    if legend_start_y + 24 < layout.bottom_y:
        cv2.line(
            base,
            (layout.sidebar_x + 8, legend_start_y - 14),
            (layout.canvas_w - 8, legend_start_y - 14),
            (75, 75, 85),
            1,
        )
        cv2.putText(
            base,
            "KEYBOARD & MOUSE CONTROLS",
            (sx, legend_start_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )
        line_step = 19 if (layout.bottom_y - legend_start_y) >= 275 else 15
        font_sz = 0.40 if line_step >= 18 else 0.35
        for i, line_txt in enumerate(SHORTCUT_LEGEND_LINES):
            ly = legend_start_y + 22 + i * line_step
            if ly + 6 >= layout.bottom_y:
                break
            cv2.putText(
                base,
                line_txt,
                (sx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_sz,
                (205, 205, 210),
                1,
                cv2.LINE_AA,
            )

    key = (layout.canvas_w, layout.canvas_h, layout.disp_w, layout.disp_h, layout.img_x0, layout.img_y0)
    return ScaledPhotoCache(layout_key=key, scaled_photo_bgr=scaled_photo, static_base_canvas_bgr=base)


def _safe_get_window_image_rect(win_name: str) -> tuple[int, int, int, int] | None:
    """Query ``cv2.getWindowImageRect`` safely; return ``None`` if unavailable or non-positive."""
    try:
        rect = cv2.getWindowImageRect(win_name)
    except Exception:
        return None
    if not isinstance(rect, tuple) or len(rect) != 4:
        return None
    try:
        rx, ry, rw, rh = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    except (TypeError, ValueError):
        return None
    if rw <= 0 or rh <= 0:
        return None
    return rx, ry, rw, rh


def _truncate_middle(text: str, max_chars: int = 30) -> str:
    if len(text) <= max_chars:
        return text
    keep = max(4, (max_chars - 3) // 2)
    return f"{text[:keep]}...{text[-keep:]}"


class GuiSessionController:
    """Testable, fail-closed mouse/keyboard/resize controller for interactive annotation."""

    def __init__(
        self,
        *,
        state: AnnotationSampleState,
        layout: GuiLayoutGeometry,
        max_canvas_w: int,
        max_canvas_h: int,
        get_image_rect_fn: Callable[[], tuple[int, int, int, int] | None],
    ) -> None:
        self.state = state
        self.layout = layout
        self.max_canvas_w = int(max_canvas_w)
        self.max_canvas_h = int(max_canvas_h)
        self.get_image_rect_fn = get_image_rect_fn
        self.cache: ScaledPhotoCache | None = None
        self.drag_idx: int | None = None
        self.needs_redraw: bool = True
        self.status_text: str = "Ready - click TL->TR->BR->BL corners"
        self.status_is_error: bool = False

    def ensure_cache(self, corr_bgr: np.ndarray) -> ScaledPhotoCache:
        """Return cached resized photo and static canvas, rebuilding only on layout change."""
        cur_key = (
            self.layout.canvas_w,
            self.layout.canvas_h,
            self.layout.disp_w,
            self.layout.disp_h,
            self.layout.img_x0,
            self.layout.img_y0,
        )
        if self.cache is None or self.cache.layout_key != cur_key:
            self.cache = build_scaled_photo_cache(corr_bgr, self.layout)
        return self.cache

    def is_coordinate_mapping_synchronized(self) -> tuple[bool, str, tuple[int, int, int, int] | None]:
        """Validate Win32 HighGUI rendering rect matches canvas before accepting pointer input."""
        rect = self.get_image_rect_fn()
        if rect is None:
            return False, "Coordinate mapping unavailable (image rect invalid) - input disabled", None
        _, _, rw, rh = rect
        if rw <= 0 or rh <= 0:
            return False, "Coordinate mapping unavailable (non-positive rendering rect)", rect
        if (
            abs(rw - self.layout.canvas_w) > RESIZE_HYSTERESIS_PX
            or abs(rh - self.layout.canvas_h) > RESIZE_HYSTERESIS_PX
        ):
            return (
                False,
                f"Window/canvas out of sync ({rw}x{rh} vs {self.layout.canvas_w}x{self.layout.canvas_h}) - resyncing",
                rect,
            )
        return True, "", rect

    def handle_resize_if_needed(self, corr_bgr: np.ndarray | None = None) -> bool:
        """Recalculate layout and invalidate cache only on genuine client resize above hysteresis."""
        rect = self.get_image_rect_fn()
        if rect is None:
            return False
        _, _, rw, rh = rect
        if (
            abs(rw - self.layout.canvas_w) <= RESIZE_HYSTERESIS_PX
            and abs(rh - self.layout.canvas_h) <= RESIZE_HYSTERESIS_PX
        ):
            return False
        if rw < MIN_RESIZABLE_CANVAS_W or rh < MIN_RESIZABLE_CANVAS_H:
            return False
        target_w = min(self.max_canvas_w, rw)
        target_h = min(self.max_canvas_h, rh)
        if (
            abs(target_w - self.layout.canvas_w) <= RESIZE_HYSTERESIS_PX
            and abs(target_h - self.layout.canvas_h) <= RESIZE_HYSTERESIS_PX
        ):
            return False
        self.layout = compute_gui_layout(self.state.corr_width, self.state.corr_height, target_w, target_h)
        self.cache = None
        if corr_bgr is not None:
            self.ensure_cache(corr_bgr)
        self.needs_redraw = True
        return True

    def handle_mouse_event(
        self,
        event: int,
        x: int,
        y: int,
        flags: int,
        *,
        corr_bgr: np.ndarray | None = None,
    ) -> None:
        """Process OpenCV HighGUI mouse callback under strict fail-closed validation."""
        if event == cv2.EVENT_LBUTTONUP:
            if self.drag_idx is not None:
                self.status_text = f"Finished moving C{self.drag_idx}"
                self.status_is_error = False
                self.drag_idx = None
                self.needs_redraw = True
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            self.drag_idx = None
            self.state.apply_key("z")
            self.status_text = "Undo last corner"
            self.status_is_error = False
            self.needs_redraw = True
            return

        if event == cv2.EVENT_MOUSEMOVE:
            if self.drag_idx is None:
                return
            if not (flags & cv2.EVENT_FLAG_LBUTTON):
                # Left button released outside window; terminate drag safely
                self.drag_idx = None
                self.status_text = "Drag ended outside window"
                self.status_is_error = False
                self.needs_redraw = True
                return
        elif event != cv2.EVENT_LBUTTONDOWN:
            return

        # Mandatory fail-closed coordinate synchronization check
        sync_ok, sync_msg, rect = self.is_coordinate_mapping_synchronized()
        if not sync_ok:
            self.drag_idx = None
            self.status_text = sync_msg
            self.status_is_error = True
            if rect is not None:
                self.handle_resize_if_needed(corr_bgr=corr_bgr)
            self.needs_redraw = True
            return

        if not (math.isfinite(x) and math.isfinite(y)) or not (
            0 <= x < self.layout.canvas_w and 0 <= y < self.layout.canvas_h
        ):
            self.status_text = "Click ignored: outside canvas bounds"
            self.status_is_error = True
            self.needs_redraw = True
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.layout.contains_screen_point(x, y):
                self.status_text = "Click ignored: outside displayed photograph"
                self.status_is_error = True
                self.needs_redraw = True
                return
            ix, iy = self.layout.screen_to_image(x, y)
            grab_radius_img = max(18.0, 18.0 / self.layout.scale)
            moved = self.state.move_nearest_point(ix, iy, max_dist_px=grab_radius_img)
            if moved is not None:
                self.drag_idx = moved
                self.status_text = f"Dragging C{moved}"
                self.status_is_error = False
            else:
                added = self.state.add_point(ix, iy)
                if added:
                    c_idx = len(self.state.corners) - 1
                    self.status_text = f"Placed C{c_idx} at ({ix:.0f}, {iy:.0f})"
                    self.status_is_error = False
                else:
                    self.status_text = "Already 4 corners (drag vertex, Z=undo, R=reset, or C=clipped)"
                    self.status_is_error = True
            self.needs_redraw = True
            return

        # Active drag inside synchronized window -> clamp strictly inside photograph viewport
        assert self.drag_idx is not None
        cx = max(self.layout.img_x0, min(self.layout.img_x0 + self.layout.disp_w - 1, int(x)))
        cy = max(self.layout.img_y0, min(self.layout.img_y0 + self.layout.disp_h - 1, int(y)))
        ix, iy = self.layout.screen_to_image(cx, cy)
        self.state.corners[self.drag_idx] = [round(ix, 2), round(iy, 2)]
        self.status_text = f"Moving C{self.drag_idx} -> ({ix:.0f}, {iy:.0f})"
        self.status_is_error = False
        self.needs_redraw = True


def render_gui_frame(
    controller: GuiSessionController,
    *,
    corr_bgr: np.ndarray,
    index_in_queue: int,
    queue_len: int,
    saved_count: int,
    total_photos: int,
) -> np.ndarray:
    """Render live polygon, dynamic sidebar attributes, and status bar onto cached static canvas."""
    cache = controller.ensure_cache(corr_bgr)
    canvas = cache.static_base_canvas_bgr.copy()
    layout = controller.layout
    st = controller.state

    # 1. Draw polygon and vertices onto left viewport using layout.image_to_screen
    color = (0, 140, 255) if st.is_clipped else ((0, 220, 255) if st.touches_boundary else (60, 235, 60))
    prefix = "V" if st.is_clipped else "C"
    if st.corners:
        s_pts = [layout.image_to_screen(pt[0], pt[1]) for pt in st.corners]
        if len(s_pts) >= 2:
            arr = np.array(s_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [arr], isClosed=(len(s_pts) >= 3), color=color, thickness=2, lineType=cv2.LINE_AA)
        for c_i, (px, py) in enumerate(s_pts):
            cv2.circle(canvas, (px, py), 6, color, -1, lineType=cv2.LINE_AA)
            tx = min(layout.sidebar_x - 32, px + 8)
            ty = max(16, min(layout.bottom_y - 8, py + 4))
            cv2.putText(canvas, f"{prefix}{c_i}", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, f"{prefix}{c_i}", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    # 2. Draw live metadata attributes in right sidebar
    sx = layout.sidebar_x + 12
    corner_target = ">=3 (clipped)" if st.is_clipped else "4"
    rows: list[tuple[str, str, tuple[int, int, int]]] = [
        ("ANNOTATION METADATA", "", (180, 220, 255)),
        ("File:", _truncate_middle(st.filename, 26), (240, 240, 240)),
        ("Queue #:", f"{index_in_queue + 1} / {queue_len}", (220, 220, 220)),
        ("EXIF:", f"{st.exif_stratum} (tag={st.exif_tag})", (210, 230, 210)),
        ("Dims:", f"{st.corr_width}x{st.corr_height}", (210, 210, 210)),
        ("Corners:", f"{len(st.corners)} / {corner_target}", (120, 245, 120) if len(st.corners) >= 3 else (240, 220, 120)),
        ("Doc Orient [O]:", f"{st.document_orientation_deg} deg", (255, 220, 130)),
        ("Position [P]:", st.position_category, (255, 220, 130)),
        ("Lighting [L]:", st.lighting_condition, (140, 235, 255)),
        ("Background [K]:", st.background_type, (140, 235, 255)),
        ("Clipped [C]:", str(st.is_clipped), (0, 165, 255) if st.is_clipped else (200, 200, 200)),
        ("Boundary [B]:", str(st.touches_boundary), (0, 230, 255) if st.touches_boundary else (200, 200, 200)),
    ]
    y_cursor = 24
    for label, val, col in rows:
        if y_cursor >= layout.bottom_y - 10:
            break
        txt = f"{label} {val}".strip()
        cv2.putText(canvas, txt, (sx, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
        y_cursor += 20

    # 3. Bottom bar status
    by = layout.bottom_y + 28
    left_info = f"Img {index_in_queue + 1}/{queue_len} | Saved: {saved_count}/{total_photos}"
    cv2.putText(canvas, left_info, (12, by), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 225), 1, cv2.LINE_AA)
    status_x = min(max(220, layout.canvas_w // 3), max(220, layout.canvas_w - 200))
    max_status_chars = max(24, (layout.canvas_w - status_x - 12) // 8)
    status_disp = _truncate_middle(controller.status_text, max_status_chars)
    status_col = (90, 110, 255) if controller.status_is_error else (120, 235, 140)
    cv2.putText(canvas, status_disp, (status_x, by), cv2.FONT_HERSHEY_SIMPLEX, 0.44, status_col, 1, cv2.LINE_AA)
    return canvas


def run_interactive_annotator(
    *,
    photos_dir: Path | None = None,
    annotations_dir: Path | None = None,
    reannotate: bool = False,
) -> int:
    """Launch resizable screen-aware OpenCV two-panel GUI annotator in EXIF-corrected space."""
    verify_unique_key_bindings()
    data_dir = get_data_dir()
    eff_photos_dir = photos_dir or (data_dir / "raw" / "personal_photos")
    eff_ann_dir = annotations_dir or (data_dir / "annotations")
    ann_json = eff_ann_dir / "personal_annotations.json"
    ann_csv = eff_ann_dir / "personal_annotations.csv"

    photo_paths = discover_personal_photos(eff_photos_dir)
    if not photo_paths:
        print(f"No images found under {eff_photos_dir}. Add your captured smartphone photos first.")
        return 1

    store = load_annotations_store(ann_json)
    records_by_rel: dict[str, dict[str, Any]] = {
        r["filename"]: r for r in store.get("records", []) if isinstance(r, dict) and "filename" in r
    }

    if reannotate:
        queue = list(photo_paths)
    else:
        queue = []
        for p in photo_paths:
            rel = p.relative_to(eff_photos_dir).as_posix()
            existing = records_by_rel.get(rel)
            if existing is None or existing.get("image_sha256") != compute_sha256_file(p):
                queue.append(p)
        if not queue:
            print("All images already annotated cleanly with matching SHA-256. Use --reannotate to edit.")
            return 0

    usable_w, usable_h = get_usable_screen_workarea()
    max_canvas_w = max(1, usable_w - RESERVED_DECORATION_W)
    max_canvas_h = max(1, usable_h - RESERVED_DECORATION_H)

    win_name = "Document Scanner - Personal Dataset Annotator"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    idx = 0
    try:
        while 0 <= idx < len(queue):
            p = queue[idx]
            rel = p.relative_to(eff_photos_dir).as_posix()
            raw_bytes = p.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            exif_info = extract_exif_metadata(raw_bytes)
            corr_bgr, _ = load_image(raw_bytes, max_upload_size_mb=100.0, exif_auto_orient=True)
            corr_h, corr_w = int(corr_bgr.shape[0]), int(corr_bgr.shape[1])

            gray = cv2.cvtColor(corr_bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
            dhash_hex = f"{_compute_dhash64(Image.fromarray(small)):016x}"
            del gray, small

            existing = records_by_rel.get(rel)
            state = AnnotationSampleState(
                sample_id=f"personal_{photo_paths.index(p) + 1:04d}",
                filename=rel,
                corr_width=corr_w,
                corr_height=corr_h,
                image_sha256=sha,
                exif_tag=exif_info["exif_tag"],
                exif_stratum=exif_info["exif_stratum"],
                raw_width=exif_info["raw_width"],
                raw_height=exif_info["raw_height"],
                device_model=exif_info["device_model"],
                corners=list(existing.get("corners", [])) if existing and existing.get("image_sha256") == sha else [],
                is_clipped=bool(existing.get("is_clipped", False)) if existing else False,
                touches_boundary=bool(existing.get("touches_boundary", False)) if existing else False,
                document_orientation_deg=int(existing.get("document_orientation_deg", 0)) if existing else 0,
                position_category=str(existing.get("position_category", "center")) if existing else "center",
                lighting_condition=str(existing.get("lighting_condition", "bright_even")) if existing else "bright_even",
                background_type=str(existing.get("background_type", "dark_contrast")) if existing else "dark_contrast",
            )

            init_layout = compute_initial_window_layout(corr_w, corr_h, workarea=(usable_w, usable_h))
            controller = GuiSessionController(
                state=state,
                layout=init_layout,
                max_canvas_w=max_canvas_w,
                max_canvas_h=max_canvas_h,
                get_image_rect_fn=lambda: _safe_get_window_image_rect(win_name),
            )
            controller.ensure_cache(corr_bgr)
            cv2.resizeWindow(win_name, init_layout.canvas_w, init_layout.canvas_h)
            cv2.setMouseCallback(
                win_name,
                lambda ev, x, y, fl, prm: controller.handle_mouse_event(ev, x, y, fl, corr_bgr=corr_bgr),
            )

            while True:
                if controller.needs_redraw:
                    frame = render_gui_frame(
                        controller,
                        corr_bgr=corr_bgr,
                        index_in_queue=idx,
                        queue_len=len(queue),
                        saved_count=len(records_by_rel),
                        total_photos=len(photo_paths),
                    )
                    cv2.imshow(win_name, frame)
                    controller.needs_redraw = False

                code = cv2.waitKey(30) & 0xFF
                if code == 255:
                    try:
                        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                            return 0
                    except Exception:
                        return 0
                    controller.handle_resize_if_needed(corr_bgr=corr_bgr)
                    continue

                key_char = "s" if code in {10, 13} else ("q" if code == 27 else chr(code).lower())
                action = state.apply_key(key_char)
                if action == "noop":
                    continue

                if action == "save_annotation":
                    rec = state.to_record(dhash_hex=dhash_hex)
                    ok, errs, _ = validate_single_record_geometry(
                        corners=rec["corners"],
                        corr_width=corr_w,
                        corr_height=corr_h,
                        is_clipped=rec["is_clipped"],
                        touches_boundary=rec["touches_boundary"],
                        clipped_edges=rec["clipped_edges"],
                    )
                    if not ok:
                        controller.status_text = f"Invalid: {errs[0]}"
                        controller.status_is_error = True
                        controller.needs_redraw = True
                        print(f"[Invalid] {rel}: {errs}")
                        continue
                    records_by_rel[rel] = rec
                    save_annotations_store(ann_json, ann_csv, list(records_by_rel.values()))
                    print(f"[Saved] {rel} ({len(records_by_rel)} total)")
                    idx += 1
                    break
                elif action == "next_image":
                    idx = min(len(queue), idx + 1)
                    break
                elif action == "prev_image":
                    idx = max(0, idx - 1)
                    break
                elif action == "quit_session":
                    return 0
                else:
                    controller.drag_idx = None
                    controller.status_text = f"Action: {action}"
                    controller.status_is_error = False
                    controller.needs_redraw = True
    finally:
        cv2.destroyAllWindows()

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Step 4 personal dataset annotation and validation.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--annotate", action="store_true", help="Launch interactive 4-corner annotation GUI.")
    mode.add_argument("--validate", action="store_true", help="Run headless geometry, SHA-256, duplicate & quota checks.")
    mode.add_argument("--render-overlays", action="store_true", help="Render visual verification overlays and contact sheets.")
    parser.add_argument("--reannotate", action="store_true", help="Include already-annotated photos during --annotate.")
    args = parser.parse_args(argv)

    if args.annotate:
        return run_interactive_annotator(reannotate=bool(args.reannotate))
    if args.validate:
        report = validate_personal_dataset()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["valid"] else 1

    res = render_personal_overlays()
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
