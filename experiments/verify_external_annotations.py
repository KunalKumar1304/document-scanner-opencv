"""Read-only Phase 11 Step 3 external annotation verification, 3-panel overlay renderer,
and two-stage evaluation manifest compiler.

Safely streams ``archives/x3nm4cxr83-3.zip`` without extracting or modifying
``archives/``, validates CSV schema and convex quad geometry under explicit
EXIF coordinate transformations, performs streaming O(N) intra-archive
duplicate clustering via Union-Find, preserves honest Step 2 cross-archive
``unknown/unverified`` provenance, and cleanly separates machine candidates
from human visual-review records.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import dataclasses
from dataclasses import dataclass
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import zipfile
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.audit_datasets import (  # noqa: E402
    AuditConfig,
    _DHASH_BAND_SHIFTS_WIDTHS,
    _compute_dhash64,
    _dhash_bands,
    _stream_member_to_eof,
    compare_archive_snapshots,
    snapshot_archives_directory,
)
from src.detection.geometry import (  # noqa: E402
    GeometryError,
    order_quad_cyclic,
    polygon_signed_area,
)
from src.preprocessing.loader import load_image  # noqa: E402
from src.utils.paths import get_project_root, get_results_dir  # noqa: E402


_ACTIVE_EXIF_STRATA = frozenset({"orientation_1", "orientation_3", "orientation_6", "orientation_8"})
_MIRROR_OR_RARE_EXIF_TAGS = frozenset({2, 4, 5, 7})
_ACTIVE_EXIF_TAGS = frozenset({1, 3, 6, 8})
_X3NM_ID_RE = re.compile(r"^\((\d+)\)\.(jpg|csv)$", re.IGNORECASE)
_OVERLAY_MAX_SAMPLES_ALL = 30
_OVERLAY_LARGE_STRATUM_CAP = 10
_MIN_AREA_RATIO = 0.01


@dataclass(frozen=True, slots=True)
class Step3Config:
    """Configuration for read-only Step 3 external annotation verification."""

    archive_id: str = "x3nm4cxr83-3"
    archive_relpath: str = "archives/x3nm4cxr83-3.zip"
    max_member_bytes: int = 100 * 1024 * 1024
    max_annotation_bytes: int = 16 * 1024 * 1024
    max_decoded_pixels: int = 64_000_000
    max_image_dimension: int = 20_000
    max_estimated_decoded_bytes: int = 256 * 1024 * 1024
    max_total_image_budget_bytes: int = 512 * 1024 * 1024
    fixed_safety_overhead: int = 16 * 1024 * 1024
    loader_max_upload_size_mb: float = 100.0
    max_line_bytes: int = 1 * 1024 * 1024
    dhash_max_hamming: int = 5
    max_clique_verify_unique_dhashes: int = 100
    min_area_ratio: float = _MIN_AREA_RATIO
    overlay_large_stratum_cap: int = _OVERLAY_LARGE_STRATUM_CAP
    overlay_small_stratum_full_limit: int = _OVERLAY_MAX_SAMPLES_ALL
    panel_target_height: int = 540
    verify_archive_sha256: bool = True

    def to_audit_config(self) -> AuditConfig:
        """Build compatible Step 2 ``AuditConfig`` bounds."""
        return AuditConfig(
            max_member_bytes=self.max_member_bytes,
            max_annotation_bytes=self.max_annotation_bytes,
            max_decoded_pixels=self.max_decoded_pixels,
            max_image_dimension=self.max_image_dimension,
            max_estimated_decoded_bytes=self.max_estimated_decoded_bytes,
            max_total_image_budget_bytes=self.max_total_image_budget_bytes,
            fixed_safety_overhead=self.fixed_safety_overhead,
            raised_loader_limit_mb=self.loader_max_upload_size_mb,
            dhash_max_hamming=self.dhash_max_hamming,
            verify_archive_sha256=self.verify_archive_sha256,
        )


class _UnionFind:
    """Deterministic path-compressed O(N) disjoint-set structure."""

    __slots__ = ("parent", "rank")

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def transform_quad_exif(
    coords: list[tuple[float, float]] | np.ndarray,
    w_raw: int,
    h_raw: int,
    exif_tag: int | None,
    *,
    convention: str = "pixel_index",
) -> tuple[list[tuple[float, float]], int, int]:
    """Transform stored-image coordinates into EXIF-corrected space for tags 1..8.

    For ``exif_tag is None`` (``missing_exif``), returns identity coordinates strictly
    for diagnostic preview/overlay generation; callers must not treat absent tag 274
    as verified explicit orientation 1.
    """
    if w_raw <= 0 or h_raw <= 0:
        raise ValueError(f"Invalid raw dimensions {(w_raw, h_raw)}")
    if convention not in {"pixel_index", "pixel_edge"}:
        raise ValueError(f"Unsupported coordinate convention: {convention!r}")

    if exif_tag is None:
        eff_tag = 1
    elif isinstance(exif_tag, int) and not isinstance(exif_tag, bool) and 1 <= exif_tag <= 8:
        eff_tag = exif_tag
    else:
        raise ValueError(f"Invalid EXIF orientation tag: {exif_tag!r}")

    pts = np.asarray(coords, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(f"Expected (4, 2) quad coords, got {pts.shape}")

    span_w = float(w_raw - 1) if convention == "pixel_index" else float(w_raw)
    span_h = float(h_raw - 1) if convention == "pixel_index" else float(h_raw)

    if eff_tag in {5, 6, 7, 8}:
        w_corr, h_corr = int(h_raw), int(w_raw)
    else:
        w_corr, h_corr = int(w_raw), int(h_raw)

    out: list[tuple[float, float]] = []
    for x_val, y_val in pts:
        x = float(x_val)
        y = float(y_val)
        if eff_tag == 1:
            nx, ny = x, y
        elif eff_tag == 2:
            nx, ny = span_w - x, y
        elif eff_tag == 3:
            nx, ny = span_w - x, span_h - y
        elif eff_tag == 4:
            nx, ny = x, span_h - y
        elif eff_tag == 5:
            nx, ny = y, x
        elif eff_tag == 6:
            nx, ny = span_h - y, x
        elif eff_tag == 7:
            nx, ny = span_h - y, span_w - x
        else:  # eff_tag == 8
            nx, ny = y, span_w - x
        out.append((nx, ny))

    return out, w_corr, h_corr


def inspect_exif_tag_and_raw_dims(raw_bytes: bytes, cfg: Step3Config) -> dict[str, Any]:
    """Read raw stored dimensions, PIL mode, EXIF tag 274 stratum, and pre-decode budget."""
    buffered_bytes = len(raw_bytes)
    bio: io.BytesIO | None = io.BytesIO(raw_bytes)
    img: Image.Image | None = None
    try:
        img = Image.open(bio)
        raw_w, raw_h = int(img.size[0]), int(img.size[1])
        mode = str(img.mode)
        pil_format = (img.format or "").upper() or "UNKNOWN"
        if raw_w <= 0 or raw_h <= 0:
            return {"ok": False, "reason": f"non_positive_dims:{raw_w}x{raw_h}"}

        pixels = raw_w * raw_h
        if pixels > cfg.max_decoded_pixels or max(raw_w, raw_h) > cfg.max_image_dimension:
            return {"ok": False, "reason": "skipped_pixel_or_dimension_limit"}

        bpp = {"1": 1, "L": 1, "P": 1, "LA": 2, "RGB": 3, "YCbCr": 3, "RGBA": 4, "CMYK": 4}.get(mode)
        if bpp is None:
            return {"ok": False, "reason": f"unsupported_pil_mode:{mode}"}
        est_dec = pixels * bpp
        if est_dec > cfg.max_estimated_decoded_bytes:
            return {"ok": False, "reason": "exceeded_decoded_allocation_cap"}

        # 3x load_image allocation model (raw_bytes + BytesIO + internal copy) + BGR array + PIL work
        est_probe = (
            3 * buffered_bytes
            + (raw_w * raw_h * 3)
            + math.ceil(est_dec * 1.5)
            + cfg.fixed_safety_overhead
        )
        if est_probe > cfg.max_total_image_budget_bytes:
            return {"ok": False, "reason": f"exceeded_total_memory_budget:{est_probe}"}

        raw_tag_val: Any = None
        has_tag = False
        exif_error = False
        try:
            exif_data = img.getexif()
            if exif_data is not None and 274 in exif_data:
                has_tag = True
                raw_tag_val = exif_data.get(274)
        except Exception:
            exif_error = True

        if exif_error:
            exif_tag: int | None = None
            exif_stratum = "invalid_exif_tag"
            raw_tag_repr = "exif_read_error"
        elif not has_tag or raw_tag_val is None:
            exif_tag = None
            exif_stratum = "missing_exif"
            raw_tag_repr = "missing"
        elif isinstance(raw_tag_val, int) and not isinstance(raw_tag_val, bool) and 1 <= raw_tag_val <= 8:
            exif_tag = int(raw_tag_val)
            raw_tag_repr = str(exif_tag)
            if exif_tag in _ACTIVE_EXIF_TAGS:
                exif_stratum = f"orientation_{exif_tag}"
            else:
                exif_stratum = f"mirrored_or_rare_{exif_tag}"
        else:
            exif_tag = None
            exif_stratum = "invalid_exif_tag"
            raw_tag_repr = repr(raw_tag_val)

        return {
            "ok": True,
            "raw_width": raw_w,
            "raw_height": raw_h,
            "mode": mode,
            "pil_format": pil_format,
            "exif_tag": exif_tag,
            "exif_stratum": exif_stratum,
            "raw_tag_repr": raw_tag_repr,
        }
    except Exception as exc:
        return {"ok": False, "reason": f"pil_open_error:{exc}"}
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass
        if bio is not None:
            try:
                bio.close()
            except Exception:
                pass


def parse_and_validate_csv_annotation(raw_bytes: bytes, cfg: Step3Config) -> dict[str, Any]:
    """Explicitly validate CSV encoding, headers, row count, column count, and finite quad floats."""
    if len(raw_bytes) > cfg.max_annotation_bytes:
        return {"ok": False, "error_code": "skipped_oversized_csv", "reason": "exceeded_16mb_limit"}

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return {"ok": False, "error_code": "csv_decode_error", "reason": f"utf8_error:{exc}"}

    for ln in text.splitlines():
        if len(ln.encode("utf-8", errors="replace")) > cfg.max_line_bytes:
            return {"ok": False, "error_code": "csv_line_too_long", "reason": "exceeded_max_line_bytes"}

    try:
        rows = [
            [cell.strip() for cell in row]
            for row in csv.reader(io.StringIO(text))
            if any(cell.strip() for cell in row)
        ]
    except csv.Error as exc:
        return {"ok": False, "error_code": "csv_syntax_error", "reason": str(exc)}

    if not rows:
        return {"ok": False, "error_code": "empty_csv", "reason": "zero_non_empty_rows"}

    header_present = False
    first_row = rows[0]
    if len(first_row) >= 8:
        first_all_float = all(_is_finite_float(tok) for tok in first_row[:8])
        if not first_all_float and len(rows) >= 2 and all(_is_finite_float(tok) for tok in rows[1][:8]):
            header_present = True
            header_cols = first_row
            data_rows = rows[1:]
        else:
            header_cols = []
            data_rows = rows
    else:
        return {
            "ok": False,
            "error_code": "invalid_column_count",
            "reason": f"expected_at_least_8_columns_got_{len(first_row)}",
            "column_count": len(first_row),
            "row_count": len(rows),
            "header_present": False,
        }

    if len(data_rows) == 0:
        return {"ok": False, "error_code": "empty_csv", "reason": "header_only_zero_data_rows"}
    if len(data_rows) > 1:
        return {
            "ok": False,
            "error_code": "ambiguous_multi_row_csv",
            "reason": f"expected_1_data_row_got_{len(data_rows)}",
            "row_count": len(data_rows),
            "header_present": header_present,
        }

    row = data_rows[0]
    col_count = len(row)
    if col_count < 8:
        return {
            "ok": False,
            "error_code": "invalid_column_count",
            "reason": f"expected_at_least_8_columns_got_{col_count}",
            "column_count": col_count,
            "row_count": 1,
            "header_present": header_present,
        }

    coords_flat: list[float] = []
    for idx in range(8):
        val_f = _try_parse_finite_float(row[idx])
        if val_f is None:
            return {
                "ok": False,
                "error_code": "non_numeric_or_nonfinite_coordinate",
                "reason": f"col_{idx}_invalid:{row[idx]!r}",
                "column_count": col_count,
                "row_count": 1,
                "header_present": header_present,
            }
        coords_flat.append(val_f)

    coords = [
        (coords_flat[0], coords_flat[1]),
        (coords_flat[2], coords_flat[3]),
        (coords_flat[4], coords_flat[5]),
        (coords_flat[6], coords_flat[7]),
    ]
    device_model = row[8] if col_count >= 9 and row[8] else ""
    extra_cols = row[9:] if col_count > 9 else []

    return {
        "ok": True,
        "header_present": header_present,
        "header_cols": header_cols,
        "row_count": 1,
        "column_count": col_count,
        "coords": coords,
        "device_model": device_model,
        "extra_columns": extra_cols,
    }


def _try_parse_finite_float(token: str) -> float | None:
    try:
        val = float(token)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _is_finite_float(token: str) -> bool:
    return _try_parse_finite_float(token) is not None


def evaluate_quad_geometry_and_bounds(
    coords: list[tuple[float, float]],
    width: int,
    height: int,
    *,
    min_area_ratio: float = _MIN_AREA_RATIO,
) -> dict[str, Any]:
    """Validate convex polygon properties and strict pixel-index vs pixel-edge bounds."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return {"convex_valid": False, "reason": "non_finite_or_bad_shape", "in_bounds_edge": False}

    try:
        canonical = order_quad_cyclic(pts, validate_input_order=True)
    except GeometryError as exc:
        return {"convex_valid": False, "reason": str(exc), "in_bounds_edge": False}

    area = abs(float(polygon_signed_area(canonical)))
    area_ratio = area / float(width * height) if (width > 0 and height > 0) else 0.0
    if area_ratio < min_area_ratio:
        return {
            "convex_valid": False,
            "reason": f"area_ratio_too_small:{area_ratio:.6f}",
            "area": area,
            "area_ratio": area_ratio,
            "in_bounds_edge": False,
        }

    xs = pts[:, 0]
    ys = pts[:, 1]
    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    min_y, max_y = float(np.min(ys)), float(np.max(ys))

    in_bounds_pixel_index = (min_x >= 0.0 and min_y >= 0.0 and max_x <= float(width - 1) and max_y <= float(height - 1))
    in_bounds_pixel_edge = (min_x >= 0.0 and min_y >= 0.0 and max_x <= float(width) and max_y <= float(height))
    max_overshoot = max(
        0.0,
        -min_x,
        -min_y,
        max_x - float(width - 1),
        max_y - float(height - 1),
    )

    return {
        "convex_valid": True,
        "reason": "",
        "area": area,
        "area_ratio": round(area_ratio, 6),
        "in_bounds_pixel_index": in_bounds_pixel_index,
        "in_bounds_pixel_edge": in_bounds_pixel_edge,
        "max_overshoot_vs_w_minus_1_px": round(max_overshoot, 3),
        "min_xy": [round(min_x, 3), round(min_y, 3)],
        "max_xy": [round(max_x, 3), round(max_y, 3)],
    }


def classify_coordinate_bounds(
    *,
    raw_geom: dict[str, Any],
    corr_direct_geom: dict[str, Any],
) -> str:
    """Compute machine bounds diagnostic category (distinct from verification eligibility)."""
    raw_ok = bool(raw_geom.get("convex_valid") and raw_geom.get("in_bounds_pixel_edge"))
    corr_ok = bool(corr_direct_geom.get("convex_valid") and corr_direct_geom.get("in_bounds_pixel_edge"))
    if raw_ok and corr_ok:
        return "both"
    if corr_ok and not raw_ok:
        return "corrected_only"
    if raw_ok and not corr_ok:
        return "raw_only"
    return "neither"


def render_three_panel_overlay(
    *,
    raw_bgr: np.ndarray,
    corr_bgr: np.ndarray,
    raw_coords: list[tuple[float, float]],
    raw_transformed_coords: list[tuple[float, float]],
    corrected_direct_coords: list[tuple[float, float]],
    pair_id: str,
    exif_stratum: str,
    raw_tag_repr: str,
    device_model: str,
    bounds_category: str,
    intra_cluster_id: str,
    output_path: Path,
    target_height: int = 540,
) -> Path:
    """Render 3-panel visual comparison PNG with distinct markers for each coordinate hypothesis."""
    p1 = _draw_single_panel(
        bgr=raw_bgr,
        coords=raw_coords,
        title="Panel 1: Stored Raw + Unchanged CSV",
        prefix="C",
        color_bgr=(0, 215, 255),  # Amber/yellow
        marker_shape="square",
        target_height=target_height,
    )
    panel2_title = (
        "Panel 2: EXIF-Corr + Preview Identity (missing EXIF)"
        if exif_stratum == "missing_exif"
        else "Panel 2: EXIF-Corr + Raw-Transformed Hypothesis"
    )
    p2 = _draw_single_panel(
        bgr=corr_bgr,
        coords=raw_transformed_coords,
        title=panel2_title,
        prefix="R",
        color_bgr=(255, 255, 0),  # Cyan
        marker_shape="circle",
        target_height=target_height,
    )
    p3 = _draw_single_panel(
        bgr=corr_bgr,
        coords=corrected_direct_coords,
        title="Panel 3: EXIF-Corr + Direct Corrected Hypothesis",
        prefix="D",
        color_bgr=(50, 240, 50),  # Lime green
        marker_shape="diamond",
        target_height=target_height,
    )

    gap = np.full((p1.shape[0], 8, 3), 36, dtype=np.uint8)
    body = np.hstack([p1, gap, p2, gap, p3])
    banner_h = 56
    banner = np.full((banner_h, body.shape[1], 3), 24, dtype=np.uint8)

    h_raw, w_raw = raw_bgr.shape[:2]
    h_corr, w_corr = corr_bgr.shape[:2]
    line1 = (
        f"pair={pair_id} | stratum={exif_stratum} (tag={raw_tag_repr}) | "
        f"raw={w_raw}x{h_raw} -> corr={w_corr}x{h_corr} | bounds={bounds_category}"
    )
    line2 = f"device={device_model or 'unknown'} | intra_cluster={intra_cluster_id}"
    cv2.putText(banner, line1, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(banner, line2, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 220, 255), 1, cv2.LINE_AA)

    canvas = np.vstack([banner, body])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError(f"Failed to encode overlay PNG: {output_path}")
    output_path.write_bytes(encoded.tobytes())
    return output_path


def _draw_single_panel(
    *,
    bgr: np.ndarray,
    coords: list[tuple[float, float]],
    title: str,
    prefix: str,
    color_bgr: tuple[int, int, int],
    marker_shape: str,
    target_height: int,
) -> np.ndarray:
    src_h, src_w = bgr.shape[:2]
    scale = float(target_height) / float(max(1, src_h))
    dst_w = max(160, int(round(src_w * scale)))
    dst_h = max(160, int(target_height))
    resized = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)

    header_h = 30
    panel = np.full((dst_h + header_h, dst_w, 3), 40, dtype=np.uint8)
    panel[header_h:, :, :] = resized
    cv2.putText(panel, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_bgr, 1, cv2.LINE_AA)

    scaled_pts: list[tuple[int, int]] = []
    any_oob = False
    for x, y in coords:
        oob = x < 0.0 or y < 0.0 or x > float(src_w) or y > float(src_h)
        if oob:
            any_oob = True
        sx = int(round(x * scale))
        sy = int(round(y * scale)) + header_h
        scaled_pts.append((sx, sy))

    pts_arr = np.array(scaled_pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(panel, [pts_arr], isClosed=True, color=color_bgr, thickness=2, lineType=cv2.LINE_AA)

    for idx, (sx, sy) in enumerate(scaled_pts):
        cx = max(6, min(dst_w - 7, sx))
        cy = max(header_h + 6, min(dst_h + header_h - 7, sy))
        if marker_shape == "square":
            cv2.rectangle(panel, (cx - 5, cy - 5), (cx + 5, cy + 5), color_bgr, -1)
        elif marker_shape == "diamond":
            d_pts = np.array([[cx, cy - 6], [cx + 6, cy], [cx, cy + 6], [cx - 6, cy]], dtype=np.int32)
            cv2.fillConvexPoly(panel, d_pts, color_bgr)
        else:
            cv2.circle(panel, (cx, cy), 6, color_bgr, -1, lineType=cv2.LINE_AA)
        label = f"{prefix}{idx}"
        tx = max(4, min(dst_w - 30, cx + 8))
        ty = max(header_h + 15, min(dst_h + header_h - 6, cy + 4))
        cv2.putText(panel, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 1, cv2.LINE_AA)

    if any_oob:
        cv2.putText(
            panel,
            "OUT OF BOUNDS",
            (8, dst_h + header_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (60, 60, 255),
            2,
            cv2.LINE_AA,
        )
    return panel


def render_contact_sheet(
    overlay_paths: list[Path],
    output_path: Path,
    *,
    title: str,
    columns: int = 2,
    tile_max_width: int = 900,
) -> Path | None:
    """Assemble stratified 3-panel overlays cleanly into a single PNG contact sheet."""
    if not overlay_paths:
        return None
    tiles: list[np.ndarray] = []
    for path in overlay_paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w > tile_max_width:
            scale = tile_max_width / float(w)
            img = cv2.resize(img, (tile_max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        tiles.append(img)
    if not tiles:
        return None

    cell_h = max(t.shape[0] for t in tiles)
    cell_w = max(t.shape[1] for t in tiles)
    rows = math.ceil(len(tiles) / columns)
    header_h = 44
    sheet = np.full((header_h + rows * cell_h, columns * cell_w, 3), 20, dtype=np.uint8)
    cv2.putText(sheet, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2, cv2.LINE_AA)

    for idx, tile in enumerate(tiles):
        r = idx // columns
        c = idx % columns
        y0 = header_h + r * cell_h
        x0 = c * cell_w
        sheet[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1], :] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", sheet)
    if not ok:
        raise RuntimeError(f"Failed to encode contact sheet: {output_path}")
    output_path.write_bytes(enc.tobytes())
    return output_path


def compute_streaming_intra_duplicates(
    member_hashes: list[dict[str, Any]],
    cfg: Step3Config,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Streaming O(N) intra-archive duplicate clustering using Union-Find.

    Never materializes candidate pairs or a global graph edge list in memory;
    retains only O(N) per-member hash records, disjoint-set arrays, unique
    dHash bucket offsets, and bounded per-cluster summary metadata.
    """
    ordered = sorted(member_hashes, key=lambda r: r["member_path"])
    n = len(ordered)
    uf = _UnionFind(n)

    # 1. Exact SHA-256 streaming unions
    sha_first_idx: dict[str, int] = {}
    for pos, rec in enumerate(ordered):
        sha = rec.get("sha256", "")
        if not sha:
            continue
        prev = sha_first_idx.get(sha)
        if prev is None:
            sha_first_idx[sha] = pos
        else:
            uf.union(prev, pos)

    # 2. Group member indices by unique non-None EXIF-corrected dHash
    dh_buckets: dict[int, list[int]] = {}
    for pos, rec in enumerate(ordered):
        dh = rec.get("dhash_int")
        if dh is not None:
            dh_buckets.setdefault(int(dh), []).append(pos)

    for dh_val in sorted(dh_buckets):
        idxs = dh_buckets[dh_val]
        head = idxs[0]
        for nxt in idxs[1:]:
            uf.union(head, nxt)

    unique_dhashes = sorted(dh_buckets.keys())
    band_tables: list[dict[int, list[int]]] = [{} for _ in _DHASH_BAND_SHIFTS_WIDTHS]
    for u_idx, dh in enumerate(unique_dhashes):
        for b_idx, b_val in enumerate(_dhash_bands(dh)):
            band_tables[b_idx].setdefault(b_val, []).append(u_idx)

    # 3. Streaming 6-band Pigeonhole near-duplicate comparisons -> direct Union-Find merges
    for u_idx, dh_a in enumerate(unique_dhashes):
        cand_u: set[int] = set()
        for b_idx, b_val in enumerate(_dhash_bands(dh_a)):
            for other_u in band_tables[b_idx].get(b_val, ()):
                if other_u > u_idx:
                    cand_u.add(other_u)
        if not cand_u:
            continue
        rep_a = dh_buckets[dh_a][0]
        for v_idx in sorted(cand_u):
            dh_b = unique_dhashes[v_idx]
            if (dh_a ^ dh_b).bit_count() <= cfg.dhash_max_hamming:
                uf.union(rep_a, dh_buckets[dh_b][0])

    # Clear band_tables before building component summaries
    band_tables.clear()

    # 4. Collect Union-Find components (single O(N) pass)
    comp_members: dict[int, list[int]] = {}
    for pos in range(n):
        comp_members.setdefault(uf.find(pos), []).append(pos)

    multi_comps = sorted(
        (sorted(idxs) for idxs in comp_members.values() if len(idxs) >= 2),
        key=lambda idxs: ordered[idxs[0]]["member_path"],
    )

    per_member: dict[str, dict[str, Any]] = {}
    clusters_summary: list[dict[str, Any]] = []

    for c_idx, idxs in enumerate(multi_comps, start=1):
        cluster_id = f"INTRA_C{c_idx:05d}"
        k = len(idxs)
        possible_pairs = k * (k - 1) // 2

        comp_dh_weights: dict[int, int] = Counter(
            int(ordered[i]["dhash_int"]) for i in idxs if ordered[i].get("dhash_int") is not None
        )
        unique_comp_dhs = sorted(comp_dh_weights.keys())
        none_sha_cnt = Counter(
            ordered[i]["sha256"] for i in idxs if ordered[i].get("dhash_int") is None and ordered[i].get("sha256")
        )

        if len(unique_comp_dhs) <= 1 and not none_sha_cnt:
            verified_pairs = possible_pairs
            max_verified_h = 0
            max_all_h: int | str = 0
            is_clique = True
        elif not comp_dh_weights and len(none_sha_cnt) == 1:
            verified_pairs = possible_pairs
            max_verified_h = 0
            max_all_h = 0
            is_clique = True
        else:
            intra_same_dh_pairs = sum(w * (w - 1) // 2 for w in comp_dh_weights.values()) + sum(
                w * (w - 1) // 2 for w in none_sha_cnt.values()
            )
            verified_pairs = intra_same_dh_pairs
            max_verified_h = 0
            if len(unique_comp_dhs) <= cfg.max_clique_verify_unique_dhashes:
                max_all_int = 0
                all_within = True
                for i in range(len(unique_comp_dhs)):
                    da = unique_comp_dhs[i]
                    wa = comp_dh_weights[da]
                    for j in range(i + 1, len(unique_comp_dhs)):
                        db = unique_comp_dhs[j]
                        wb = comp_dh_weights[db]
                        dist = (da ^ db).bit_count()
                        if dist > max_all_int:
                            max_all_int = dist
                        if dist <= cfg.dhash_max_hamming:
                            verified_pairs += wa * wb
                            if dist > max_verified_h:
                                max_verified_h = dist
                        else:
                            all_within = False
                max_all_h = max_all_int
                is_clique = (verified_pairs == possible_pairs) and all_within and not none_sha_cnt
            else:
                max_all_h = f"not_evaluated_unique_dhashes_gt_{cfg.max_clique_verify_unique_dhashes}"
                is_clique = False

        ver_type = "fully_pairwise_verified" if is_clique else "transitive_candidate_cluster"
        unresolved_trans = ver_type == "transitive_candidate_cluster"

        clusters_summary.append(
            {
                "intra_duplicate_cluster_id": cluster_id,
                "member_count": k,
                "verified_pair_count": verified_pairs,
                "total_possible_pairs": possible_pairs,
                "max_verified_edge_hamming": max_verified_h,
                "max_all_pairs_hamming": max_all_h,
                "cluster_verification_type": ver_type,
                "sample_members": [ordered[i]["member_path"] for i in idxs[:6]],
            }
        )
        for pos in idxs:
            m_path = ordered[pos]["member_path"]
            per_member[m_path] = {
                "intra_duplicate_cluster_id": cluster_id,
                "intra_cluster_size": k,
                "intra_cluster_verification_type": ver_type,
                "unresolved_intra_transitive_duplicate": unresolved_trans,
                "intra_duplicate_coverage": "exhaustive_within_x3nm4cxr83-3",
            }

    for rec in ordered:
        m_path = rec["member_path"]
        if m_path not in per_member:
            per_member[m_path] = {
                "intra_duplicate_cluster_id": "singleton",
                "intra_cluster_size": 1,
                "intra_cluster_verification_type": "singleton",
                "unresolved_intra_transitive_duplicate": False,
                "intra_duplicate_coverage": "exhaustive_within_x3nm4cxr83-3",
            }

    return per_member, clusters_summary


def load_step2_cross_archive_evidence(
    *,
    archive_id: str,
    audit_json_path: Path,
    pairs_csv_path: Path,
    clusters_csv_path: Path,
) -> dict[str, Any]:
    """Read Step 2 duplicate outputs cleanly without claiming an exhaustive per-member index."""
    pairs_truncated = True
    if audit_json_path.exists():
        try:
            audit_data = json.loads(audit_json_path.read_text(encoding="utf-8"))
            pairs_truncated = bool(
                audit_data.get("duplicate_summary", {}).get("pairs_output_truncated", True)
            )
        except Exception:
            pairs_truncated = True

    confirmed_matches: dict[str, set[str]] = {}
    x3nm_cross_clusters_total = 0

    if clusters_csv_path.exists():
        with clusters_csv_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                is_cross = str(row.get("is_cross_archive", "")).strip().lower() == "true"
                archives = [a.strip() for a in row.get("archives_involved", "").split(";") if a.strip()]
                if is_cross and archive_id in archives:
                    x3nm_cross_clusters_total += 1
                    cid = row.get("cluster_id", "")
                    ext_others = sorted(a for a in archives if a != archive_id)
                    for item in row.get("sample_members", "").split(";"):
                        item = item.strip()
                        if item.startswith(f"{archive_id}:"):
                            m_path = item[len(archive_id) + 1 :]
                            confirmed_matches.setdefault(m_path, set()).update(
                                f"{cid}:{','.join(ext_others)}" if cid else ext_others
                            )

    if pairs_csv_path.exists():
        with pairs_csv_path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("scope") != "cross_archive":
                    continue
                aa, ma = row.get("archive_a", ""), row.get("member_a", "")
                ab, mb = row.get("archive_b", ""), row.get("member_b", "")
                if aa == archive_id and ab != archive_id:
                    confirmed_matches.setdefault(ma, set()).add(f"{ab}:{mb}")
                elif ab == archive_id and aa != archive_id:
                    confirmed_matches.setdefault(mb, set()).add(f"{aa}:{ma}")

    return {
        "global_member_index_available": False,
        "step2_pairs_output_truncated": pairs_truncated,
        "step2_clusters_involving_target_cross_archive": x3nm_cross_clusters_total,
        "confirmed_member_matches": {k: sorted(v) for k, v in confirmed_matches.items()},
    }


def run_machine_verification(
    *,
    project_root: Path | None = None,
    archive_path: Path | None = None,
    archives_dir: Path | None = None,
    metrics_dir: Path | None = None,
    overlays_dir: Path | None = None,
    config: Step3Config | None = None,
) -> dict[str, Any]:
    """Stage 1: Read-only machine validation, 3-panel overlays & review ledger init."""
    root = project_root or get_project_root()
    cfg = config or Step3Config()
    eff_archives_dir = archives_dir or (root / "archives")
    eff_zip_path = archive_path or (root / cfg.archive_relpath)
    eff_results_dir = get_results_dir() if project_root is None else (root / "results")
    eff_metrics_dir = metrics_dir or (eff_results_dir / "metrics")
    eff_overlays_dir = overlays_dir or (eff_results_dir / "comparisons" / "step3_external_verification")

    pre_snapshot = snapshot_archives_directory(eff_archives_dir, compute_sha256=cfg.verify_archive_sha256)
    audit_cfg = cfg.to_audit_config()

    step2_cross = load_step2_cross_archive_evidence(
        archive_id=cfg.archive_id,
        audit_json_path=eff_metrics_dir / "dataset_audit.json",
        pairs_csv_path=eff_metrics_dir / "dataset_audit_duplicates_pairs.csv",
        clusters_csv_path=eff_metrics_dir / "dataset_audit_duplicates_clusters.csv",
    )

    candidates: list[dict[str, Any]] = []
    unmatched_or_nonstandard: list[dict[str, Any]] = []
    member_hash_records: list[dict[str, Any]] = []
    schema_counter: Counter[str] = Counter()
    stratum_candidates_for_overlay: dict[tuple[str, str], list[dict[str, Any]]] = {}
    exif_stratum_counts: Counter[str] = Counter()
    bounds_counts: Counter[str] = Counter()
    machine_status_counts: Counter[str] = Counter()

    with zipfile.ZipFile(eff_zip_path, "r") as zf:
        infos = sorted((m for m in zf.infolist() if not m.is_dir()), key=lambda m: m.filename)
        paired_by_id: dict[str, dict[str, zipfile.ZipInfo]] = {}

        for info in infos:
            m_path = info.filename
            name = Path(m_path).name
            m = _X3NM_ID_RE.match(name)
            if not m:
                ext_lower = Path(name).suffix.lower() or Path(name).name
                unmatched_or_nonstandard.append(
                    {
                        "pair_id": f"nonstandard::{m_path}",
                        "member_path": m_path,
                        "category": "nonstandard_filename_extension",
                        "extension_hint": ext_lower,
                        "machine_status": "excluded_unmatched_or_nonstandard",
                    }
                )
                continue
            ident = m.group(1)
            kind = m.group(2).lower()
            paired_by_id.setdefault(ident, {})[kind] = info

        sorted_ids = sorted(paired_by_id.keys(), key=lambda s: (int(s), s))
        for ident in sorted_ids:
            slot = paired_by_id[ident]
            if "jpg" not in slot or "csv" not in slot:
                missing_side = "jpg" if "jpg" not in slot else "csv"
                present_info = slot.get("csv") or slot.get("jpg")
                assert present_info is not None
                unmatched_or_nonstandard.append(
                    {
                        "pair_id": f"{cfg.archive_id}::({ident})",
                        "member_path": present_info.filename,
                        "category": f"unmatched_missing_{missing_side}",
                        "extension_hint": Path(present_info.filename).suffix.lower(),
                        "machine_status": "excluded_unmatched_or_nonstandard",
                    }
                )
                continue

            jpg_info = slot["jpg"]
            csv_info = slot["csv"]
            pair_id = f"{cfg.archive_id}::({ident})"

            j_int, j_bytes, j_sha, j_len, j_exc, j_reason = _stream_member_to_eof(
                zf, jpg_info, buffer_limit_bytes=cfg.max_member_bytes
            )
            c_int, c_bytes, c_sha, c_len, c_exc, c_reason = _stream_member_to_eof(
                zf, csv_info, buffer_limit_bytes=cfg.max_annotation_bytes
            )

            base_rec: dict[str, Any] = {
                "pair_id": pair_id,
                "sample_num_id": int(ident),
                "image_member": jpg_info.filename,
                "annotation_member": csv_info.filename,
                "image_sha256": j_sha,
                "annotation_sha256": c_sha,
                "image_bytes": j_len,
                "annotation_bytes": c_len,
                "exif_tag": None,
                "exif_stratum": "unknown",
                "raw_width": 0,
                "raw_height": 0,
                "corrected_width": 0,
                "corrected_height": 0,
                "device_model": "",
                "csv_schema": {},
                "raw_coords": [],
                "raw_transformed_coords": [],
                "corrected_direct_coords": [],
                "raw_geometry": {},
                "raw_transformed_geometry": {},
                "corrected_direct_geometry": {},
                "coordinate_bounds_category": "parse_or_missing_error",
                "machine_status": "excluded_parse_or_schema_error",
                "machine_reason": "",
                "overlay_path": "",
            }

            if j_int != "verified" or j_exc or j_bytes is None:
                base_rec["machine_reason"] = f"image_stream_failure:{j_int}:{j_reason}"
                candidates.append(base_rec)
                machine_status_counts[base_rec["machine_status"]] += 1
                bounds_counts[base_rec["coordinate_bounds_category"]] += 1
                continue

            if c_int != "verified" or c_exc or c_bytes is None:
                base_rec["machine_reason"] = f"csv_stream_failure:{c_int}:{c_reason}"
                candidates.append(base_rec)
                machine_status_counts[base_rec["machine_status"]] += 1
                bounds_counts[base_rec["coordinate_bounds_category"]] += 1
                continue

            csv_res = parse_and_validate_csv_annotation(c_bytes, cfg)
            c_bytes = None
            if not csv_res["ok"]:
                schema_counter[f"error:{csv_res['error_code']}"] += 1
                base_rec["csv_schema"] = {
                    k: csv_res[k] for k in ("error_code", "reason", "column_count", "row_count", "header_present") if k in csv_res
                }
                base_rec["machine_reason"] = f"csv_invalid:{csv_res['error_code']}:{csv_res['reason']}"
                candidates.append(base_rec)
                machine_status_counts[base_rec["machine_status"]] += 1
                bounds_counts[base_rec["coordinate_bounds_category"]] += 1
                continue

            schema_sig = f"cols={csv_res['column_count']},header={csv_res['header_present']},rows=1"
            schema_counter[schema_sig] += 1
            base_rec["csv_schema"] = {
                "column_count": csv_res["column_count"],
                "header_present": csv_res["header_present"],
                "row_count": csv_res["row_count"],
                "schema_signature": schema_sig,
            }
            base_rec["device_model"] = csv_res["device_model"]
            base_rec["raw_coords"] = [[x, y] for x, y in csv_res["coords"]]

            exif_meta = inspect_exif_tag_and_raw_dims(j_bytes, cfg)
            if not exif_meta["ok"]:
                base_rec["machine_reason"] = f"image_admission_or_header_error:{exif_meta['reason']}"
                j_bytes = None
                candidates.append(base_rec)
                machine_status_counts[base_rec["machine_status"]] += 1
                bounds_counts[base_rec["coordinate_bounds_category"]] += 1
                continue

            exif_tag = exif_meta["exif_tag"]
            exif_stratum = exif_meta["exif_stratum"]
            raw_w, raw_h = exif_meta["raw_width"], exif_meta["raw_height"]
            base_rec["exif_tag"] = exif_tag
            base_rec["exif_stratum"] = exif_stratum
            base_rec["raw_tag_repr"] = exif_meta["raw_tag_repr"]
            exif_stratum_counts[exif_stratum] += 1

            # Sequential load_image() verification (raw vs EXIF-corrected)
            dhash_val: int | None = None
            try:
                img_raw_bgr, _ = load_image(
                    j_bytes,
                    max_upload_size_mb=cfg.loader_max_upload_size_mb,
                    exif_auto_orient=False,
                )
                loaded_raw_h, loaded_raw_w = int(img_raw_bgr.shape[0]), int(img_raw_bgr.shape[1])
                del img_raw_bgr

                img_corr_bgr, meta_corr = load_image(
                    j_bytes,
                    max_upload_size_mb=cfg.loader_max_upload_size_mb,
                    exif_auto_orient=True,
                )
                corr_h, corr_w = int(img_corr_bgr.shape[0]), int(img_corr_bgr.shape[1])

                # Compute EXIF-corrected 64-bit dHash directly from upright BGR image
                gray = cv2.cvtColor(img_corr_bgr, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
                dhash_val = _compute_dhash64(Image.fromarray(small))
                del gray, small, img_corr_bgr
            except Exception as exc:
                base_rec["machine_reason"] = f"load_image_failed:{exc}"
                j_bytes = None
                candidates.append(base_rec)
                machine_status_counts[base_rec["machine_status"]] += 1
                bounds_counts[base_rec["coordinate_bounds_category"]] += 1
                continue
            finally:
                j_bytes = None

            base_rec["raw_width"] = loaded_raw_w
            base_rec["raw_height"] = loaded_raw_h
            base_rec["corrected_width"] = corr_w
            base_rec["corrected_height"] = corr_h

            member_hash_records.append(
                {
                    "member_path": jpg_info.filename,
                    "sha256": j_sha,
                    "dhash_int": dhash_val,
                    "dhash_hex": f"{dhash_val:016x}" if dhash_val is not None else "",
                }
            )

            raw_coords = csv_res["coords"]
            raw_geom = evaluate_quad_geometry_and_bounds(
                raw_coords, loaded_raw_w, loaded_raw_h, min_area_ratio=cfg.min_area_ratio
            )
            corr_direct_geom = evaluate_quad_geometry_and_bounds(
                raw_coords, corr_w, corr_h, min_area_ratio=cfg.min_area_ratio
            )

            if exif_stratum == "invalid_exif_tag":
                raw_trans_coords = list(raw_coords)
                raw_trans_geom = {"convex_valid": False, "reason": "invalid_exif_tag", "in_bounds_edge": False}
                bounds_cat = classify_coordinate_bounds(raw_geom=raw_geom, corr_direct_geom=corr_direct_geom)
                m_status = "quarantined_rare_or_mirrored_exif"
                m_reason = f"invalid_exif_orientation_tag:{exif_meta['raw_tag_repr']}"
            else:
                raw_trans_coords, exp_cw, exp_ch = transform_quad_exif(
                    raw_coords, loaded_raw_w, loaded_raw_h, exif_tag, convention="pixel_index"
                )
                raw_trans_geom = evaluate_quad_geometry_and_bounds(
                    raw_trans_coords, exp_cw, exp_ch, min_area_ratio=cfg.min_area_ratio
                )
                bounds_cat = classify_coordinate_bounds(raw_geom=raw_geom, corr_direct_geom=corr_direct_geom)
                any_valid_hyp = bool(
                    (raw_trans_geom.get("convex_valid") and raw_trans_geom.get("in_bounds_pixel_edge"))
                    or (corr_direct_geom.get("convex_valid") and corr_direct_geom.get("in_bounds_pixel_edge"))
                )
                if exif_tag in _MIRROR_OR_RARE_EXIF_TAGS:
                    m_status = "quarantined_rare_or_mirrored_exif"
                    m_reason = f"rare_or_mirrored_exif_tag_{exif_tag}"
                elif any_valid_hyp:
                    m_status = "valid_geometry_unresolved_space"
                    m_reason = "awaiting_visual_coordinate_hypothesis_confirmation"
                else:
                    m_status = "excluded_invalid_geometry"
                    m_reason = (
                        f"raw_trans={raw_trans_geom.get('reason') or raw_trans_geom.get('max_overshoot_vs_w_minus_1_px')}; "
                        f"corr_direct={corr_direct_geom.get('reason') or corr_direct_geom.get('max_overshoot_vs_w_minus_1_px')}"
                    )

            base_rec["raw_transformed_coords"] = [[round(x, 3), round(y, 3)] for x, y in raw_trans_coords]
            base_rec["corrected_direct_coords"] = [[round(x, 3), round(y, 3)] for x, y in raw_coords]
            base_rec["raw_geometry"] = raw_geom
            base_rec["raw_transformed_geometry"] = raw_trans_geom
            base_rec["corrected_direct_geometry"] = corr_direct_geom
            base_rec["coordinate_bounds_category"] = bounds_cat
            base_rec["machine_status"] = m_status
            base_rec["machine_reason"] = m_reason

            candidates.append(base_rec)
            machine_status_counts[m_status] += 1
            bounds_counts[bounds_cat] += 1
            stratum_candidates_for_overlay.setdefault((bounds_cat, exif_stratum), []).append(base_rec)

        # Streaming O(N) Union-Find intra-archive duplicate clustering
        intra_by_member, intra_clusters = compute_streaming_intra_duplicates(member_hash_records, cfg)
        hash_hex_by_member = {r["member_path"]: r["dhash_hex"] for r in member_hash_records}

        confirmed_cross_map = step2_cross["confirmed_member_matches"]
        for rec in candidates:
            m_path = rec["image_member"]
            intra = intra_by_member.get(
                m_path,
                {
                    "intra_duplicate_cluster_id": "not_hashed",
                    "intra_cluster_size": 0,
                    "intra_cluster_verification_type": "not_hashed",
                    "unresolved_intra_transitive_duplicate": False,
                    "intra_duplicate_coverage": "exhaustive_within_x3nm4cxr83-3",
                },
            )
            rec["dhash_hex"] = hash_hex_by_member.get(m_path, "")
            rec.update(intra)
            if m_path in confirmed_cross_map:
                rec["cross_archive_duplicate_status"] = "confirmed_cross_archive_duplicate"
                rec["cross_archive_evidence"] = confirmed_cross_map[m_path]
            else:
                rec["cross_archive_duplicate_status"] = "unknown/unverified"
                rec["cross_archive_evidence"] = []

        # Deterministic stratified selection for 3-panel visual overlays
        selected_overlays: dict[tuple[str, str], list[dict[str, Any]]] = {}
        selected_by_pair: dict[str, dict[str, Any]] = {}
        for key in sorted(stratum_candidates_for_overlay.keys()):
            items = stratum_candidates_for_overlay[key]
            if len(items) <= cfg.overlay_small_stratum_full_limit:
                picks = list(items)
            else:
                cap = cfg.overlay_large_stratum_cap
                pick_indices = sorted(
                    {
                        min(len(items) - 1, round(i * (len(items) - 1) / max(1, cap - 1)))
                        for i in range(cap)
                    }
                )
                picks = [items[p] for p in pick_indices]
            selected_overlays[key] = picks
            for rec in picks:
                selected_by_pair[rec["pair_id"]] = rec

        # Render 3-panel PNGs sequentially by streaming only selected image bytes
        info_by_path = {m.filename: m for m in infos}
        contact_sheets: list[str] = []
        for (bounds_cat, exif_strat), picks in sorted(selected_overlays.items()):
            strat_paths: list[Path] = []
            safe_strat = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{exif_strat}_{bounds_cat}")
            for rec in picks:
                j_info = info_by_path.get(rec["image_member"])
                if j_info is None:
                    continue
                j_int, raw_b, _, _, j_exc, _ = _stream_member_to_eof(
                    zf, j_info, buffer_limit_bytes=cfg.max_member_bytes
                )
                if j_int != "verified" or j_exc or raw_b is None:
                    continue
                try:
                    raw_bgr, _ = load_image(
                        raw_b, max_upload_size_mb=cfg.loader_max_upload_size_mb, exif_auto_orient=False
                    )
                    corr_bgr, _ = load_image(
                        raw_b, max_upload_size_mb=cfg.loader_max_upload_size_mb, exif_auto_orient=True
                    )
                except Exception:
                    raw_b = None
                    continue
                raw_b = None

                out_png = eff_overlays_dir / safe_strat / f"id_{rec['sample_num_id']:04d}.png"
                render_three_panel_overlay(
                    raw_bgr=raw_bgr,
                    corr_bgr=corr_bgr,
                    raw_coords=[tuple(pt) for pt in rec["raw_coords"]],
                    raw_transformed_coords=[tuple(pt) for pt in rec["raw_transformed_coords"]],
                    corrected_direct_coords=[tuple(pt) for pt in rec["corrected_direct_coords"]],
                    pair_id=rec["pair_id"],
                    exif_stratum=rec["exif_stratum"],
                    raw_tag_repr=rec.get("raw_tag_repr", "unknown"),
                    device_model=rec["device_model"],
                    bounds_category=rec["coordinate_bounds_category"],
                    intra_cluster_id=rec["intra_duplicate_cluster_id"],
                    output_path=out_png,
                    target_height=cfg.panel_target_height,
                )
                del raw_bgr, corr_bgr
                gc.collect()

                try:
                    rel_overlay = out_png.relative_to(root).as_posix()
                except ValueError:
                    rel_overlay = out_png.as_posix()
                rec["overlay_path"] = rel_overlay
                strat_paths.append(out_png)

            if strat_paths:
                cs_path = eff_overlays_dir / f"contact_sheet_{safe_strat}.png"
                rendered_cs = render_contact_sheet(
                    strat_paths,
                    cs_path,
                    title=f"Stratum: {exif_strat} | bounds={bounds_cat} (n_overlays={len(strat_paths)})",
                )
                if rendered_cs is not None:
                    try:
                        contact_sheets.append(rendered_cs.relative_to(root).as_posix())
                    except ValueError:
                        contact_sheets.append(rendered_cs.as_posix())

    post_snapshot = snapshot_archives_directory(eff_archives_dir, compute_sha256=cfg.verify_archive_sha256)
    integrity_comparison = compare_archive_snapshots(pre_snapshot, post_snapshot)

    machine_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "machine_candidates_immutable",
        "archive_id": cfg.archive_id,
        "archive_relpath": cfg.archive_relpath,
        "config": dataclasses.asdict(cfg),
        "archive_integrity": integrity_comparison,
        "summary": {
            "total_paired_candidates": len(candidates),
            "unmatched_or_nonstandard_count": len(unmatched_or_nonstandard),
            "csv_schema_counts": dict(sorted(schema_counter.items())),
            "exif_stratum_counts": dict(sorted(exif_stratum_counts.items())),
            "coordinate_bounds_counts": dict(sorted(bounds_counts.items())),
            "machine_status_counts": dict(sorted(machine_status_counts.items())),
            "intra_duplicate_clusters_count": len(intra_clusters),
            "step2_cross_archive_provenance": {
                "global_member_index_available": step2_cross["global_member_index_available"],
                "step2_pairs_output_truncated": step2_cross["step2_pairs_output_truncated"],
                "step2_clusters_involving_x3nm_cross_archive": step2_cross[
                    "step2_clusters_involving_target_cross_archive"
                ],
                "confirmed_matches_count": len(step2_cross["confirmed_member_matches"]),
                "unmatched_cross_archive_status": "unknown/unverified",
            },
            "generated_overlay_count": sum(1 for c in candidates if c["overlay_path"]),
            "contact_sheets": sorted(contact_sheets),
        },
        "intra_duplicate_clusters": intra_clusters,
        "candidates": candidates,
        "unmatched_or_nonstandard": unmatched_or_nonstandard,
    }

    eff_metrics_dir.mkdir(parents=True, exist_ok=True)
    machine_json_path = eff_metrics_dir / "external_machine_candidates.json"
    machine_json_path.write_text(
        json.dumps(machine_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_machine_candidates_csv(eff_metrics_dir / "external_machine_candidates.csv", candidates)

    review_log_path = eff_metrics_dir / "external_visual_review_log.json"
    _sync_review_log_template(
        candidates=candidates,
        review_log_json_path=review_log_path,
        review_log_csv_path=eff_metrics_dir / "external_visual_review_log.csv",
    )
    return machine_payload


def _write_machine_candidates_csv(path: Path, candidates: list[dict[str, Any]]) -> None:
    fields = [
        "pair_id",
        "sample_num_id",
        "image_member",
        "annotation_member",
        "image_sha256",
        "annotation_sha256",
        "exif_tag",
        "exif_stratum",
        "raw_width",
        "raw_height",
        "corrected_width",
        "corrected_height",
        "device_model",
        "coordinate_bounds_category",
        "machine_status",
        "intra_duplicate_cluster_id",
        "intra_cluster_size",
        "cross_archive_duplicate_status",
        "overlay_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for rec in candidates:
            w.writerow({k: rec.get(k, "") for k in fields})


def _sync_review_log_template(
    *,
    candidates: list[dict[str, Any]],
    review_log_json_path: Path,
    review_log_csv_path: Path,
) -> list[dict[str, Any]]:
    """Initialize or preserve human visual-review entries matching generated overlays."""
    existing_by_pair: dict[str, dict[str, Any]] = {}
    if review_log_json_path.exists():
        try:
            prev = json.loads(review_log_json_path.read_text(encoding="utf-8"))
            for row in prev.get("reviews", []):
                if isinstance(row, dict) and "pair_id" in row:
                    existing_by_pair[row["pair_id"]] = row
        except Exception:
            existing_by_pair = {}

    reviews: list[dict[str, Any]] = []
    for rec in candidates:
        if not rec["overlay_path"]:
            continue
        pid = rec["pair_id"]
        prev_entry = existing_by_pair.get(pid)
        if (
            prev_entry is not None
            and prev_entry.get("image_sha256") == rec["image_sha256"]
            and prev_entry.get("annotation_sha256") == rec["annotation_sha256"]
        ):
            reviews.append(prev_entry)
        else:
            reviews.append(
                {
                    "pair_id": pid,
                    "image_member": rec["image_member"],
                    "annotation_member": rec["annotation_member"],
                    "image_sha256": rec["image_sha256"],
                    "annotation_sha256": rec["annotation_sha256"],
                    "exif_orientation": rec["exif_stratum"],
                    "coordinate_hypothesis": "unresolved",
                    "bounds_classification": rec["coordinate_bounds_category"],
                    "overlay_path": rec["overlay_path"],
                    "reviewer_decision": "unreviewed",
                    "review_rationale": "",
                    "final_eligibility_status": "quarantined_unresolved_space",
                }
            )

    payload = {"schema_version": "1.0", "reviews": reviews}
    review_log_json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    csv_fields = [
        "pair_id",
        "image_member",
        "annotation_member",
        "image_sha256",
        "annotation_sha256",
        "exif_orientation",
        "coordinate_hypothesis",
        "bounds_classification",
        "overlay_path",
        "reviewer_decision",
        "review_rationale",
        "final_eligibility_status",
    ]
    with review_log_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for row in reviews:
            w.writerow({k: row.get(k, "") for k in csv_fields})
    return reviews


def compile_evaluation_manifest(
    *,
    project_root: Path | None = None,
    archives_dir: Path | None = None,
    metrics_dir: Path | None = None,
    report_path: Path | None = None,
    config: Step3Config | None = None,
) -> dict[str, Any]:
    """Stage 2: Compile immutable machine records + SHA-256-verified human review decisions."""
    root = project_root or get_project_root()
    cfg = config or Step3Config()
    eff_archives_dir = archives_dir or (root / "archives")
    eff_results_dir = get_results_dir() if project_root is None else (root / "results")
    eff_metrics_dir = metrics_dir or (eff_results_dir / "metrics")
    eff_report_path = report_path or (eff_results_dir / "external_annotation_verification_report.md")

    pre_snapshot = snapshot_archives_directory(eff_archives_dir, compute_sha256=cfg.verify_archive_sha256)

    machine_path = eff_metrics_dir / "external_machine_candidates.json"
    review_path = eff_metrics_dir / "external_visual_review_log.json"
    machine_data = json.loads(machine_path.read_text(encoding="utf-8"))
    review_data = json.loads(review_path.read_text(encoding="utf-8"))

    reviews_by_pair: dict[str, dict[str, Any]] = {
        r["pair_id"]: r for r in review_data.get("reviews", []) if isinstance(r, dict) and "pair_id" in r
    }

    # Evaluate stratum-level consensus across active EXIF strata ONLY (1, 3, 6, 8)
    # Never allow missing_exif or rare/mirrored/invalid EXIF to participate in stratum inference.
    stratum_reviews: dict[tuple[str, str], list[dict[str, str]]] = {}
    for rec in machine_data["candidates"]:
        pid = rec["pair_id"]
        rev = reviews_by_pair.get(pid)
        if rev is None:
            continue
        if (
            rev.get("image_sha256") != rec.get("image_sha256")
            or rev.get("annotation_sha256") != rec.get("annotation_sha256")
        ):
            continue
        dec = rev.get("reviewer_decision", "unreviewed")
        hyp = rev.get("coordinate_hypothesis", "unresolved")
        if dec in {"confirmed_aligned", "rejected_mismatch", "ambiguous_needs_followup"}:
            key = (rec["exif_stratum"], rec["coordinate_bounds_category"])
            stratum_reviews.setdefault(key, []).append({"decision": dec, "hypothesis": hyp})

    resolved_stratum_hyp: dict[tuple[str, str], str] = {}
    for key, obs in sorted(stratum_reviews.items()):
        exif_s, _ = key
        if exif_s not in _ACTIVE_EXIF_STRATA:
            continue
        valid_hyps = {o["hypothesis"] for o in obs if o["decision"] == "confirmed_aligned"}
        has_conflict = any(o["decision"] == "ambiguous_needs_followup" for o in obs)
        if not has_conflict and len(valid_hyps) == 1:
            winning_hyp = next(iter(valid_hyps))
            if winning_hyp in {"raw_transformed", "corrected_direct"}:
                resolved_stratum_hyp[key] = winning_hyp

    manifest_entries: list[dict[str, Any]] = []
    eligibility_counts: Counter[str] = Counter()
    coverage_counts: Counter[str] = Counter()
    chosen_hyp_counts: Counter[str] = Counter()
    pixel_index_fit_count = 0
    pixel_edge_only_count = 0

    for rec in machine_data["candidates"]:
        pid = rec["pair_id"]
        m_status = rec["machine_status"]
        exif_s = rec["exif_stratum"]
        bounds_cat = rec["coordinate_bounds_category"]
        rev = reviews_by_pair.get(pid)

        sha_valid_review: dict[str, Any] | None = None
        stale_review = False
        if rev is not None:
            if (
                rev.get("image_sha256") == rec.get("image_sha256")
                and rev.get("annotation_sha256") == rec.get("annotation_sha256")
            ):
                sha_valid_review = rev
            else:
                stale_review = True

        resolved_hyp = "unresolved"
        review_cov = "unreviewed_quarantined"
        final_elig = "quarantined_unresolved_space"
        review_note = ""

        if m_status == "excluded_parse_or_schema_error":
            final_elig = "excluded_invalid_geometry"
            review_note = rec.get("machine_reason", "")
        elif m_status == "excluded_invalid_geometry":
            final_elig = "excluded_invalid_geometry"
            review_note = rec.get("machine_reason", "")
        elif stale_review:
            final_elig = "quarantined_unresolved_space"
            review_note = "stale_review_sha256_mismatch"
        elif sha_valid_review is not None and sha_valid_review.get("reviewer_decision") != "unreviewed":
            dec = sha_valid_review.get("reviewer_decision", "")
            hyp = sha_valid_review.get("coordinate_hypothesis", "unresolved")
            review_note = sha_valid_review.get("review_rationale", "")
            review_cov = "individually_visually_reviewed"

            if dec == "rejected_mismatch":
                final_elig = "excluded_visual_mismatch"
                resolved_hyp = hyp
            elif dec == "confirmed_aligned" and hyp in {
                "raw_transformed",
                "corrected_direct",
                "missing_exif_visual_identity",
            }:
                if exif_s == "missing_exif" and hyp not in {"missing_exif_visual_identity", "raw_transformed", "corrected_direct"}:
                    final_elig = "quarantined_unresolved_space"
                else:
                    geom_key = (
                        "corrected_direct_geometry"
                        if hyp == "corrected_direct"
                        else "raw_transformed_geometry"
                    )
                    chosen_g = rec.get(geom_key, {})
                    if chosen_g.get("convex_valid") and chosen_g.get("in_bounds_pixel_edge"):
                        final_elig = "verified_individual"
                        resolved_hyp = hyp
                    else:
                        final_elig = "excluded_invalid_geometry"
                        resolved_hyp = hyp
            else:
                final_elig = "quarantined_unresolved_space"
                resolved_hyp = "unresolved"
        else:
            # No individual human visual review recorded
            if m_status == "quarantined_rare_or_mirrored_exif" or exif_s == "missing_exif":
                # Strict rule: missing_exif and rare/invalid EXIF NEVER auto-promote via stratum inference
                review_cov = "unreviewed_quarantined"
                final_elig = "quarantined_unresolved_space"
                review_note = (
                    "missing_exif_requires_individual_visual_review"
                    if exif_s == "missing_exif"
                    else "rare_or_invalid_exif_quarantined"
                )
            elif (exif_s, bounds_cat) in resolved_stratum_hyp:
                win_hyp = resolved_stratum_hyp[(exif_s, bounds_cat)]
                geom_key = (
                    "corrected_direct_geometry"
                    if win_hyp == "corrected_direct"
                    else "raw_transformed_geometry"
                )
                chosen_g = rec.get(geom_key, {})
                if chosen_g.get("convex_valid") and chosen_g.get("in_bounds_pixel_edge"):
                    review_cov = "stratum_convention_supported"
                    final_elig = "verified_stratum_inferred"
                    resolved_hyp = win_hyp
                    review_note = f"stratum_consensus_{exif_s}_{bounds_cat}"
                else:
                    review_cov = "unreviewed_quarantined"
                    final_elig = "excluded_invalid_geometry"
                    resolved_hyp = win_hyp
                    review_note = "failed_geometry_or_bounds_under_stratum_hypothesis"
            else:
                review_cov = "unreviewed_quarantined"
                final_elig = "quarantined_unresolved_space"
                review_note = "no_uncontradicted_stratum_consensus"

        # Determine resolved coordinates and boundary fit telemetry for verified samples
        resolved_coords: list[list[float]] = []
        if final_elig in {"verified_individual", "verified_stratum_inferred"}:
            if resolved_hyp == "corrected_direct":
                resolved_coords = rec["corrected_direct_coords"]
                chosen_g = rec["corrected_direct_geometry"]
            else:
                resolved_coords = rec["raw_transformed_coords"]
                chosen_g = rec["raw_transformed_geometry"]
            if chosen_g.get("in_bounds_pixel_index"):
                pixel_index_fit_count += 1
            elif chosen_g.get("in_bounds_pixel_edge"):
                pixel_edge_only_count += 1

        entry = {
            "pair_id": pid,
            "sample_num_id": rec["sample_num_id"],
            "image_member": rec["image_member"],
            "annotation_member": rec["annotation_member"],
            "image_sha256": rec["image_sha256"],
            "annotation_sha256": rec["annotation_sha256"],
            "exif_tag": rec["exif_tag"],
            "exif_stratum": exif_s,
            "raw_width": rec["raw_width"],
            "raw_height": rec["raw_height"],
            "corrected_width": rec["corrected_width"],
            "corrected_height": rec["corrected_height"],
            "device_model": rec["device_model"],
            "coordinate_bounds_category": bounds_cat,
            "machine_status": m_status,
            "review_coverage": review_cov,
            "resolved_coordinate_hypothesis": resolved_hyp,
            "final_eligibility_status": final_elig,
            "resolved_corners_corrected_space": resolved_coords,
            "intra_duplicate_cluster_id": rec.get("intra_duplicate_cluster_id", "singleton"),
            "intra_cluster_size": rec.get("intra_cluster_size", 1),
            "intra_cluster_verification_type": rec.get("intra_cluster_verification_type", "singleton"),
            "unresolved_intra_transitive_duplicate": rec.get("unresolved_intra_transitive_duplicate", False),
            "intra_duplicate_coverage": rec.get("intra_duplicate_coverage", "exhaustive_within_x3nm4cxr83-3"),
            "cross_archive_duplicate_status": rec.get("cross_archive_duplicate_status", "unknown/unverified"),
            "overlay_path": rec.get("overlay_path", ""),
            "review_rationale": review_note,
        }
        manifest_entries.append(entry)
        eligibility_counts[final_elig] += 1
        coverage_counts[review_cov] += 1
        chosen_hyp_counts[resolved_hyp] += 1

        if pid in reviews_by_pair and not stale_review:
            reviews_by_pair[pid]["final_eligibility_status"] = final_elig

    # Persist updated final_eligibility_status back into review ledger ONLY (never overwrite machine JSON!)
    updated_reviews = [reviews_by_pair[k] for k in sorted(reviews_by_pair.keys(), key=lambda x: manifest_order_key(x))]
    review_path.write_text(
        json.dumps({"schema_version": "1.0", "reviews": updated_reviews}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    post_snapshot = snapshot_archives_directory(eff_archives_dir, compute_sha256=cfg.verify_archive_sha256)
    integrity_comparison = compare_archive_snapshots(pre_snapshot, post_snapshot)

    manifest_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "compiled_external_evaluation_manifest",
        "archive_id": cfg.archive_id,
        "archive_integrity": integrity_comparison,
        "duplicate_provenance": {
            "intra_archive_coverage": "exhaustive_within_x3nm4cxr83-3",
            "global_member_index_available": machine_data["summary"]["step2_cross_archive_provenance"][
                "global_member_index_available"
            ],
            "step2_pairs_output_truncated": machine_data["summary"]["step2_cross_archive_provenance"][
                "step2_pairs_output_truncated"
            ],
            "step2_clusters_involving_x3nm_cross_archive": machine_data["summary"][
                "step2_cross_archive_provenance"
            ]["step2_clusters_involving_x3nm_cross_archive"],
            "unmatched_cross_archive_status": "unknown/unverified",
        },
        "summary": {
            "total_paired_candidates": len(manifest_entries),
            "unmatched_or_nonstandard_count": machine_data["summary"]["unmatched_or_nonstandard_count"],
            "final_eligibility_counts": dict(sorted(eligibility_counts.items())),
            "review_coverage_counts": dict(sorted(coverage_counts.items())),
            "resolved_hypothesis_counts": dict(sorted(chosen_hyp_counts.items())),
            "verified_bounds_fit": {
                "fits_pixel_index_0_to_w_minus_1": pixel_index_fit_count,
                "fits_pixel_edge_only_w_minus_1_to_w": pixel_edge_only_count,
            },
            "resolved_stratum_hypotheses": {
                f"{k[0]}::{k[1]}": v for k, v in sorted(resolved_stratum_hyp.items())
            },
        },
        "samples": manifest_entries,
        "unmatched_or_nonstandard": machine_data.get("unmatched_or_nonstandard", []),
    }

    eff_metrics_dir.mkdir(parents=True, exist_ok=True)
    (eff_metrics_dir / "external_eval_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_manifest_csv(eff_metrics_dir / "external_eval_manifest.csv", manifest_entries)

    eff_report_path.parent.mkdir(parents=True, exist_ok=True)
    eff_report_path.write_text(
        _render_verification_report(machine_data, manifest_payload), encoding="utf-8"
    )
    return manifest_payload


def manifest_order_key(pair_id: str) -> tuple[int, str]:
    m = re.search(r"\((\d+)\)", pair_id)
    return (int(m.group(1)), pair_id) if m else (0, pair_id)


def _write_manifest_csv(path: Path, entries: list[dict[str, Any]]) -> None:
    fields = [
        "pair_id",
        "sample_num_id",
        "exif_stratum",
        "coordinate_bounds_category",
        "machine_status",
        "review_coverage",
        "resolved_coordinate_hypothesis",
        "final_eligibility_status",
        "intra_duplicate_cluster_id",
        "intra_cluster_size",
        "cross_archive_duplicate_status",
        "overlay_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in entries:
            w.writerow({k: row.get(k, "") for k in fields})


def _render_verification_report(machine: dict[str, Any], manifest: dict[str, Any]) -> str:
    msum = machine["summary"]
    csum = manifest["summary"]
    integ = manifest["archive_integrity"]
    dup_p = manifest["duplicate_provenance"]
    lines = [
        "# Phase 11 — Step 3 External Annotation Verification Report",
        "",
        f"- **Target Archive:** `{machine['archive_relpath']}` (`{machine['archive_id']}`)",
        f"- **Archives Integrity Verified:** `{integ['verified']}` (`sha256_verified={integ['sha256_verified']}`, `{integ['post_file_count']}` files, `{integ['post_total_bytes']:,}` bytes)",
        f"- **Paired Candidates / Unmatched or Nonstandard:** `{csum['total_paired_candidates']}` / `{csum['unmatched_or_nonstandard_count']}`",
        "",
        "## 1. CSV Schema & EXIF Stratum Summary",
        "",
        f"- **Observed CSV Schemas:** `{msum['csv_schema_counts']}`",
        f"- **EXIF Strata (tag 274 kept separate from `missing_exif`):** `{msum['exif_stratum_counts']}`",
        f"- **Machine Bounds Diagnostics:** `{msum['coordinate_bounds_counts']}`",
        f"- **Machine Validation Counts:** `{msum['machine_status_counts']}`",
        "",
        "## 2. Two-Stage Review & Final Eligibility",
        "",
        f"- **Final Eligibility Counts:** `{csum['final_eligibility_counts']}`",
        f"- **Review Coverage Counts:** `{csum['review_coverage_counts']}`",
        f"- **Resolved Coordinate Hypotheses:** `{csum['resolved_hypothesis_counts']}`",
        f"- **Stratum Consensus (Explicit EXIF 1/3/6/8 only):** `{csum['resolved_stratum_hypotheses']}`",
        f"- **Pixel-Index `[0, W-1]` vs Pixel-Edge `[0, W]` Fit (Verified Samples):** `{csum['verified_bounds_fit']}`",
        "",
        "## 3. Duplicate Linkage & Provenance",
        "",
        f"- **Exhaustive Intra-Archive Clusters (`x3nm4cxr83-3`):** `{msum['intra_duplicate_clusters_count']}`",
        f"- **Global Per-Member Cross-Archive Index Available:** `{dup_p['global_member_index_available']}` (Step 2 `pairs_output_truncated={dup_p['step2_pairs_output_truncated']}`)",
        f"- **Step 2 Cross-Archive Clusters Involving `x3nm4cxr83-3`:** `{dup_p['step2_clusters_involving_x3nm_cross_archive']}`",
        f"- **Unmatched Cross-Archive Status:** `{dup_p['unmatched_cross_archive_status']}`",
        "",
        "## 4. Artifact Paths",
        "",
        "- `results/external_annotation_verification_report.md` (tracked)",
        "- `results/metrics/external_machine_candidates.json` & `.csv` (gitignored, immutable Stage 1)",
        "- `results/metrics/external_visual_review_log.json` & `.csv` (gitignored, human visual-review ledger)",
        "- `results/metrics/external_eval_manifest.json` & `.csv` (gitignored, compiled Stage 2 manifest)",
        "- `results/comparisons/step3_external_verification/` (gitignored, 3-panel overlays & contact sheets)",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 11 Step 3 external annotation verification.")
    parser.add_argument(
        "--stage",
        choices=("machine", "compile-manifest"),
        required=True,
        help="Execution stage: 'machine' (Stage 1 audit + overlays) or 'compile-manifest' (Stage 2).",
    )
    args = parser.parse_args(argv)

    if args.stage == "machine":
        res = run_machine_verification()
        print("Step 3 Stage 1 (machine verification) complete:")
        print(json.dumps(res["summary"], indent=2, sort_keys=True))
        if not res["archive_integrity"]["verified"]:
            return 2
        return 0

    manifest = compile_evaluation_manifest()
    print("Step 3 Stage 2 (manifest compilation) complete:")
    print(json.dumps(manifest["summary"], indent=2, sort_keys=True))
    if not manifest["archive_integrity"]["verified"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
