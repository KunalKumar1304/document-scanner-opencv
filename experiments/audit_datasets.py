"""Read-only, memory-budgeted, parser-bounded dataset archive auditor (Phase 11 Step 2).

Audits all seven physical ZIP archives across six dataset families under
``archives/`` using sequential in-memory streaming with CRC-32 verification to
EOF, never extracting or modifying anything inside ``archives/``.
"""

from __future__ import annotations

import ast
from collections import Counter
import csv
import dataclasses
from dataclasses import dataclass, field
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any
import warnings
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np
from PIL import Image, ImageOps
import yaml

# Allow direct CLI execution (`python experiments/audit_datasets.py`) from project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.preprocessing.loader import load_image  # noqa: E402
from src.utils.paths import get_project_root, get_results_dir  # noqa: E402


DEFAULT_ARCHIVE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("x3nm4cxr83-3", "x3nm4cxr83-3", "archives/x3nm4cxr83-3.zip"),
    ("Dataset_SmartDoc-QA", "SmartDoc-QA", "archives/Dataset SmartDoc-QA.zip"),
    ("UVDoc_final", "UVDoc_final", "archives/UVDoc_final.zip"),
    ("DocReal", "DocReal", "archives/DocReal.zip"),
    ("original", "original", "archives/original.zip"),
    ("DIR300_part1", "DIR300", "archives/DIR300/dist-20261129T101250Z-1-001.zip"),
    ("DIR300_part2", "DIR300", "archives/DIR300/dist-20261129T101250Z-1-002.zip"),
)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif", ".ppm", ".pgm", ".pbm"}
)
_LOADER_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
)
_DECLARATIVE_ANNOTATION_EXTENSIONS: frozenset[str] = frozenset(
    {".csv", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".txt"}
)
_SAFE_HEADER_BINARY_EXTENSIONS: frozenset[str] = frozenset({".npy", ".npz", ".mat", ".h5", ".hdf5"})
_FORBIDDEN_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib", ".dill", ".marshal"}
)
_METADATA_EXTENSIONS: frozenset[str] = frozenset({".md", ".chk", ".md5", ".sha256", ".sha1"})
_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".doc", ".docx"})
_EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".sh", ".bat", ".ps1", ".exe", ".dll", ".vbs", ".cmd"}
)

_METADATA_FILENAME_TOKENS: tuple[str, ...] = (
    "readme",
    "license",
    "licence",
    "md5_verification",
    "checksum",
    "manifest",
    "filelist",
)
_NON_LABEL_NAME_TOKENS: tuple[str, ...] = ("readme", "license", "md5", "checksum", "howto")

_MODE_TO_BPP: dict[str, int] = {
    "1": 1,
    "L": 1,
    "P": 1,
    "LA": 2,
    "RGB": 3,
    "YCbCr": 3,
    "RGBA": 4,
    "CMYK": 4,
    "I": 4,
    "F": 4,
    "I;16": 4,
    "I;16L": 4,
    "I;16B": 4,
    "I;16N": 4,
}

_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_JSON_DELIMITERS = frozenset(" \t\r\n,:}]")
_JSON_WHITESPACE = frozenset(" \t\r\n")
_XML_UNSAFE_DTD_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_SMARTDOC_VARIANT_RE = re.compile(r"_(Mb\d+|Ob\d+)$", re.IGNORECASE)
_X3NM_FILENAME_RE = re.compile(r"^\((\d+)\)\.(jpg|jpeg|png|csv)(?:\s+(\d+))?$", re.IGNORECASE)
_DIR300_ID_RE = re.compile(r"([a-zA-Z0-9_\-]+)")

_STREAM_CHUNK_BYTES = 65_536
_SHA_FILE_CHUNK_BYTES = 1_048_576
_DHASH_BAND_SHIFTS_WIDTHS: tuple[tuple[int, int], ...] = (
    (0, 11),
    (11, 11),
    (22, 11),
    (33, 11),
    (44, 11),
    (55, 9),
)
_EXIF_ORIENTATION_TAG = 274

_FAMILY_AGGREGATION_MAP: dict[frozenset[str], str] = {
    frozenset({"4_corner_flat_eval"}): "4_corner_flat_eval",
    frozenset({"enhancement_stress_only"}): "enhancement_stress_only",
    frozenset({"incompatible_or_no_quad_gt"}): "incompatible_or_no_quad_gt",
    frozenset({"4_corner_flat_eval", "enhancement_stress_only"}): "mixed_subset_eval_and_stress",
    frozenset({"4_corner_flat_eval", "incompatible_or_no_quad_gt"}): "mixed_subset_eval_and_incompatible",
    frozenset({"enhancement_stress_only", "incompatible_or_no_quad_gt"}): "mixed_subset_stress_and_incompatible",
    frozenset(
        {"4_corner_flat_eval", "enhancement_stress_only", "incompatible_or_no_quad_gt"}
    ): "mixed_subset_all_categories",
}

_WRAPPER_IGNORE_DIRS = frozenset({"__macosx"})


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """Configurable admission-memory, parser-resource, and duplicate parameters."""

    max_member_bytes: int = 100 * 1024 * 1024  # 100 MiB uncompressed image buffer cap
    max_annotation_bytes: int = 16 * 1024 * 1024  # 16 MiB uncompressed annotation cap
    max_decoded_pixels: int = 64_000_000
    max_image_dimension: int = 20_000
    max_estimated_decoded_bytes: int = 256 * 1024 * 1024  # 256 MiB
    max_total_image_budget_bytes: int = 512 * 1024 * 1024  # 512 MiB admission-control budget
    fixed_safety_overhead: int = 16 * 1024 * 1024  # 16 MiB
    default_loader_limit_mb: float = 20.0
    raised_loader_limit_mb: float = 100.0
    max_nesting_depth: int = 32
    max_annotation_records: int = 50_000
    max_parsed_nodes: int = 250_000
    max_yaml_aliases: int = 100
    max_csv_field_bytes: int = 1 * 1024 * 1024
    max_line_bytes: int = 1 * 1024 * 1024
    max_npz_entries: int = 100
    max_npy_header_bytes: int = 65_536
    dhash_max_hamming: int = 5
    max_clique_verify_members: int = 100
    max_duplicate_pairs_output: int = 100_000
    max_duplicate_pairs_per_bucket: int = 2_000
    probe_samples_per_archive: int = 3
    probe_oversized_samples_per_archive: int = 2
    progress_interval: int = 500
    verify_archive_sha256: bool = True


@dataclass(slots=True)
class _ImageHashRecord:
    index: int
    archive_id: str
    family_id: str
    member_path: str
    sha256: str
    dhash: int | None
    integrity_status: str
    group_hint: str


@dataclass(slots=True)
class _AnnotationSummary:
    archive_id: str
    family_id: str
    member_path: str
    extension: str
    file_role: str
    member_integrity_status: str
    inspection_status: str
    processing_status: str
    has_4_corner_coords: bool = False
    is_ocr_or_text_gt: bool = False
    is_mask_or_mesh: bool = False
    schema_hint: str = ""
    diagnostic_reason: str = ""


class _ComplexityLimitExceeded(Exception):
    """Internal signal when an annotation exceeds pre-/during-parse resource limits."""


class _UntrustedContentRejected(Exception):
    """Internal signal when an annotation contains forbidden DTD/entities or object dtypes."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_SHA_FILE_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def snapshot_archives_directory(
    archives_dir: Path, *, compute_sha256: bool = True
) -> dict[str, Any]:
    """Capture a complete recursive inventory of ``archives/`` without modifying anything."""
    if not archives_dir.exists() or not archives_dir.is_dir():
        raise FileNotFoundError(f"Archives directory not found: {archives_dir}")

    dirs: list[str] = []
    files: dict[str, dict[str, Any]] = {}
    total_bytes = 0

    for entry in sorted(archives_dir.rglob("*"), key=lambda p: p.as_posix()):
        rel = entry.relative_to(archives_dir).as_posix()
        if entry.is_dir():
            dirs.append(rel)
        elif entry.is_file():
            st = entry.stat()
            total_bytes += int(st.st_size)
            files[rel] = {
                "size_bytes": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "sha256": _sha256_file(entry) if compute_sha256 else None,
            }

    return {
        "archives_dir": archives_dir.as_posix(),
        "directory_count": len(dirs),
        "directories": dirs,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def compare_archive_snapshots(
    pre: dict[str, Any], post: dict[str, Any]
) -> dict[str, Any]:
    """Verify exact equality between pre-audit and post-audit ``archives/`` snapshots."""
    diffs: list[str] = []
    if pre["directories"] != post["directories"]:
        diffs.append("Directory list under archives/ changed during audit.")

    pre_keys = set(pre["files"].keys())
    post_keys = set(post["files"].keys())
    added = sorted(post_keys - pre_keys)
    removed = sorted(pre_keys - post_keys)
    if added:
        diffs.append(f"Unexpected file(s) created in archives/: {added}")
    if removed:
        diffs.append(f"Unexpected file(s) removed from archives/: {removed}")

    for key in sorted(pre_keys & post_keys):
        a = pre["files"][key]
        b = post["files"][key]
        if a["size_bytes"] != b["size_bytes"]:
            diffs.append(f"Byte size changed for {key}: {a['size_bytes']} != {b['size_bytes']}")
        if a["mtime_ns"] != b["mtime_ns"]:
            diffs.append(f"mtime_ns changed for {key}: {a['mtime_ns']} != {b['mtime_ns']}")
        if a["sha256"] is not None and b["sha256"] is not None and a["sha256"] != b["sha256"]:
            diffs.append(f"SHA-256 changed for {key}: {a['sha256']} != {b['sha256']}")

    return {
        "verified": len(diffs) == 0,
        "pre_file_count": pre["file_count"],
        "post_file_count": post["file_count"],
        "pre_total_bytes": pre["total_bytes"],
        "post_total_bytes": post["total_bytes"],
        "sha256_verified": bool(
            all(v["sha256"] is not None for v in pre["files"].values())
            and all(v["sha256"] is not None for v in post["files"].values())
        ),
        "differences": diffs,
    }


def classify_file_role(member_path: str) -> str:
    """Assign an orthogonal content role (``file_role``) from path and extension."""
    name_lower = Path(member_path).name.lower()
    ext = Path(name_lower).suffix

    if ext in _IMAGE_EXTENSIONS:
        return "image"
    if ext in _EXECUTABLE_EXTENSIONS:
        return "executable"
    if ext in _VIDEO_EXTENSIONS:
        return "video"
    if ext in _DOCUMENT_EXTENSIONS:
        return "document"
    if ext in _METADATA_EXTENSIONS or any(tok in name_lower for tok in _METADATA_FILENAME_TOKENS):
        return "metadata"
    if (
        ext in _DECLARATIVE_ANNOTATION_EXTENSIONS
        or ext in _SAFE_HEADER_BINARY_EXTENSIONS
        or ext in _FORBIDDEN_BINARY_EXTENSIONS
    ):
        return "annotation"
    return "unknown"


def _resolve_processing_status(
    member_integrity_status: str, inspection_status: str
) -> str:
    """Resolve final ``processing_status`` so integrity failures always take precedence."""
    if member_integrity_status in {"crc_failed", "stream_error", "not_verified"}:
        return "corrupt_member"
    return inspection_status


def scan_json_complexity(
    text: str,
    *,
    max_depth: int,
    max_nodes: int,
    initial_nodes: int = 0,
) -> tuple[bool, int, int, str | None]:
    """Scan JSON text before ``json.loads()`` tracking exact RFC 8259 value tokens.

    Object keys are explicitly excluded from ``value_node_count``. Nesting depth
    is tracked solely outside string literals. Syntax errors with bounded depth
    and token counts are allowed to pass through to ``json.loads()`` so they are
    classified as ``invalid_annotation`` rather than ``skipped_complexity_limit``.
    """
    stack: list[list[Any]] = []
    node_count = int(initial_nodes)
    max_seen_depth = 0
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch in _JSON_WHITESPACE:
            i += 1
            continue

        if ch == '"':
            j = i + 1
            escaped = False
            while j < n:
                c = text[j]
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    break
                j += 1
            if j >= n:
                # Unterminated string; bounded text passes to json.loads() -> invalid_annotation
                break

            is_obj_key = bool(stack and stack[-1][0] == "object" and stack[-1][1] is True)
            if not is_obj_key:
                node_count += 1
                if node_count > max_nodes:
                    return False, max_seen_depth, node_count, "json_value_node_limit"
            i = j + 1
            continue

        if ch == "{":
            stack.append(["object", True])
            depth = len(stack)
            if depth > max_seen_depth:
                max_seen_depth = depth
            if depth > max_depth:
                return False, depth, node_count, "json_depth_limit"
            node_count += 1
            if node_count > max_nodes:
                return False, max_seen_depth, node_count, "json_value_node_limit"
            i += 1
            continue

        if ch == "[":
            stack.append(["array", False])
            depth = len(stack)
            if depth > max_seen_depth:
                max_seen_depth = depth
            if depth > max_depth:
                return False, depth, node_count, "json_depth_limit"
            node_count += 1
            if node_count > max_nodes:
                return False, max_seen_depth, node_count, "json_value_node_limit"
            i += 1
            continue

        if ch == "}" or ch == "]":
            if stack:
                stack.pop()
            i += 1
            continue

        if ch == ":":
            if stack and stack[-1][0] == "object":
                stack[-1][1] = False
            i += 1
            continue

        if ch == ",":
            if stack and stack[-1][0] == "object":
                stack[-1][1] = True
            i += 1
            continue

        if ch == "-" or ("0" <= ch <= "9"):
            m = _JSON_NUMBER_RE.match(text, i)
            if m is not None and (m.end() == n or text[m.end()] in _JSON_DELIMITERS):
                node_count += 1
                if node_count > max_nodes:
                    return False, max_seen_depth, node_count, "json_value_node_limit"
                i = m.end()
                continue
            # Malformed numeric token: advance to delimiter so json.loads() catches syntax
            j = i + 1
            while j < n and text[j] not in _JSON_DELIMITERS:
                j += 1
            i = j
            continue

        matched_literal = False
        for lit in ("true", "false", "null"):
            if text.startswith(lit, i):
                end_pos = i + len(lit)
                if end_pos == n or text[end_pos] in _JSON_DELIMITERS:
                    node_count += 1
                    if node_count > max_nodes:
                        return False, max_seen_depth, node_count, "json_value_node_limit"
                    i = end_pos
                    matched_literal = True
                    break
        if matched_literal:
            continue

        i += 1

    return True, max_seen_depth, node_count, None


def _inspect_json_payload(text: str, cfg: AuditConfig) -> tuple[str, dict[str, Any], str]:
    ok, max_depth, node_count, reason = scan_json_complexity(
        text, max_depth=cfg.max_nesting_depth, max_nodes=cfg.max_parsed_nodes
    )
    if not ok:
        return "skipped_complexity_limit", {}, reason or "json_complexity_limit"

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        return "invalid_annotation", {}, f"json_decode_error: {exc}"

    has_quad = _json_contains_4_corner_signal(data)
    info = {
        "root_type": type(data).__name__,
        "max_depth": max_depth,
        "value_node_count": node_count,
        "has_4_corner_coords": has_quad,
    }
    return "processed", info, ""


def _inspect_jsonl_payload(text: str, cfg: AuditConfig) -> tuple[str, dict[str, Any], str]:
    record_count = 0
    cumulative_nodes = 0
    max_depth = 0
    has_quad = False

    buf = io.StringIO(text)
    for raw_line in buf:
        if len(raw_line.encode("utf-8", errors="replace")) > cfg.max_line_bytes:
            return "skipped_complexity_limit", {}, "jsonl_line_size_limit"
        line = raw_line.strip()
        if not line:
            continue
        record_count += 1
        if record_count > cfg.max_annotation_records:
            return "skipped_complexity_limit", {}, "jsonl_record_limit"

        ok, line_depth, cumulative_nodes, reason = scan_json_complexity(
            line,
            max_depth=cfg.max_nesting_depth,
            max_nodes=cfg.max_parsed_nodes,
            initial_nodes=cumulative_nodes,
        )
        if line_depth > max_depth:
            max_depth = line_depth
        if not ok:
            return "skipped_complexity_limit", {}, reason or "jsonl_complexity_limit"

        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, RecursionError, ValueError) as exc:
            return "invalid_annotation", {}, f"jsonl_decode_error: {exc}"
        if not has_quad and _json_contains_4_corner_signal(obj):
            has_quad = True

    return (
        "processed",
        {
            "records": record_count,
            "max_depth": max_depth,
            "value_node_count": cumulative_nodes,
            "has_4_corner_coords": has_quad,
        },
        "",
    )


def _inspect_yaml_payload(text: str, cfg: AuditConfig) -> tuple[str, dict[str, Any], str]:
    depth = 0
    max_seen_depth = 0
    node_count = 0
    alias_count = 0

    try:
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(event, (yaml.SequenceStartEvent, yaml.MappingStartEvent)):
                depth += 1
                if depth > max_seen_depth:
                    max_seen_depth = depth
                if depth > cfg.max_nesting_depth:
                    return "skipped_complexity_limit", {}, "yaml_depth_limit"
                node_count += 1
            elif isinstance(event, (yaml.SequenceEndEvent, yaml.MappingEndEvent)):
                depth = max(0, depth - 1)
            elif isinstance(event, yaml.AliasEvent):
                alias_count += 1
                if alias_count > cfg.max_yaml_aliases:
                    return "skipped_complexity_limit", {}, "yaml_alias_limit"
                node_count += 1
            elif isinstance(event, yaml.ScalarEvent):
                node_count += 1

            if node_count > cfg.max_parsed_nodes:
                return "skipped_complexity_limit", {}, "yaml_node_limit"
    except yaml.YAMLError as exc:
        return "invalid_annotation", {}, f"yaml_parse_error: {exc}"

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return "invalid_annotation", {}, f"yaml_compose_error: {exc}"

    has_quad = _json_contains_4_corner_signal(data)
    return (
        "processed",
        {
            "root_type": type(data).__name__,
            "max_depth": max_seen_depth,
            "node_count": node_count,
            "alias_count": alias_count,
            "has_4_corner_coords": has_quad,
        },
        "",
    )


def _inspect_csv_payload(text: str, cfg: AuditConfig) -> tuple[str, dict[str, Any], str]:
    prev_limit = csv.field_size_limit()
    row_count = 0
    cell_count = 0
    numeric_8_rows = 0
    try:
        csv.field_size_limit(min(prev_limit, cfg.max_csv_field_bytes) if prev_limit > 0 else cfg.max_csv_field_bytes)
        reader = csv.reader(io.StringIO(text))
        for row in reader:
            row_count += 1
            if row_count > cfg.max_annotation_records:
                return "skipped_complexity_limit", {}, "csv_row_limit"
            cell_count += len(row)
            if cell_count > cfg.max_parsed_nodes:
                return "skipped_complexity_limit", {}, "csv_cell_limit"
            if row and _csv_row_has_8_floats(row):
                numeric_8_rows += 1
    except csv.Error as exc:
        msg = str(exc).lower()
        if "field larger than field limit" in msg:
            return "skipped_complexity_limit", {}, "csv_field_size_limit"
        return "invalid_annotation", {}, f"csv_error: {exc}"
    finally:
        csv.field_size_limit(prev_limit)

    return (
        "processed",
        {
            "rows": row_count,
            "cells": cell_count,
            "has_4_corner_coords": numeric_8_rows > 0,
        },
        "",
    )


def _inspect_txt_payload(text: str, cfg: AuditConfig) -> tuple[str, dict[str, Any], str]:
    line_count = 0
    non_empty_lines = 0
    numeric_8_lines = 0
    for raw_line in io.StringIO(text):
        if len(raw_line.encode("utf-8", errors="replace")) > cfg.max_line_bytes:
            return "skipped_complexity_limit", {}, "txt_line_size_limit"
        line_count += 1
        if line_count > cfg.max_annotation_records:
            return "skipped_complexity_limit", {}, "txt_line_limit"
        stripped = raw_line.strip()
        if stripped:
            non_empty_lines += 1
            parts = [p for p in re.split(r"[\s,;]+", stripped) if p]
            if len(parts) == 8 and _csv_row_has_8_floats(parts):
                numeric_8_lines += 1

    # Free-form OCR prose containing an isolated numeric line must not count as 4-corner geometry.
    has_pure_quad_lines = non_empty_lines > 0 and numeric_8_lines == non_empty_lines
    return (
        "processed",
        {"lines": line_count, "has_4_corner_coords": has_pure_quad_lines},
        "",
    )


def _inspect_xml_payload(raw_bytes: bytes, text: str, cfg: AuditConfig) -> tuple[str, dict[str, Any], str]:
    if _XML_UNSAFE_DTD_RE.search(text):
        return "forbidden_or_untrusted_binary", {}, "xml_dtd_or_entity_rejected"

    depth = 0
    max_seen_depth = 0
    node_count = 0
    root_tag = ""
    has_quad = False

    try:
        for event, elem in ET.iterparse(io.BytesIO(raw_bytes), events=("start", "end")):
            if event == "start":
                if not root_tag:
                    root_tag = elem.tag
                depth += 1
                if depth > max_seen_depth:
                    max_seen_depth = depth
                if depth > cfg.max_nesting_depth:
                    return "skipped_complexity_limit", {}, "xml_depth_limit"
                node_count += 1 + len(elem.attrib)
                if node_count > cfg.max_parsed_nodes:
                    return "skipped_complexity_limit", {}, "xml_node_limit"
                tag_l = elem.tag.lower()
                if any(k in tag_l for k in ("corner", "quad", "polygon")):
                    has_quad = True
            else:
                depth = max(0, depth - 1)
                elem.clear()
    except ET.ParseError as exc:
        return "invalid_annotation", {}, f"xml_parse_error: {exc}"

    return (
        "processed",
        {
            "root_tag": root_tag,
            "max_depth": max_seen_depth,
            "node_count": node_count,
            "has_4_corner_coords": has_quad,
        },
        "",
    )


def _parse_npy_header_only(header_bytes: bytes, max_header_bytes: int) -> tuple[str, tuple[int, ...], str, bool]:
    """Parse ``.npy`` magic and header dictionary safely without loading array payloads."""
    if len(header_bytes) < 10 or header_bytes[:6] != b"\x93NUMPY":
        raise ValueError("Missing or truncated NPY magic prefix")

    major = header_bytes[6]
    minor = header_bytes[7]
    if (major, minor) == (1, 0):
        header_len = struct.unpack("<H", header_bytes[8:10])[0]
        offset = 10
        encoding = "latin1"
    elif (major, minor) in {(2, 0), (3, 0)}:
        if len(header_bytes) < 12:
            raise ValueError("Truncated NPY v2/v3 header length")
        header_len = struct.unpack("<I", header_bytes[8:12])[0]
        offset = 12
        encoding = "latin1" if major == 2 else "utf-8"
    else:
        raise ValueError(f"Unsupported NPY format version {(major, minor)}")

    if header_len <= 0 or (offset + header_len) > max_header_bytes:
        raise ValueError(f"NPY header length {header_len} exceeds safe limit {max_header_bytes}")
    if len(header_bytes) < offset + header_len:
        raise ValueError("Truncated NPY header payload")

    header_str = header_bytes[offset : offset + header_len].decode(encoding)
    header_dict = ast.literal_eval(header_str)
    if not isinstance(header_dict, dict):
        raise ValueError("NPY header is not a dictionary")
    if "descr" not in header_dict or "shape" not in header_dict:
        raise ValueError("NPY header missing required 'descr' or 'shape'")

    descr = header_dict["descr"]
    shape = tuple(int(x) for x in header_dict["shape"])
    dt = np.dtype(descr)
    return str(descr), shape, f"{major}.{minor}", bool(dt.hasobject)


def _inspect_npy_bytes(header_bytes: bytes, cfg: AuditConfig) -> tuple[str, dict[str, Any], str]:
    try:
        descr, shape, ver, has_obj = _parse_npy_header_only(header_bytes, cfg.max_npy_header_bytes)
    except Exception as exc:
        return "invalid_annotation", {}, f"npy_header_error: {exc}"

    if has_obj:
        return (
            "forbidden_or_untrusted_binary",
            {"descr": descr, "shape": shape, "version": ver},
            "npy_object_dtype_rejected",
        )
    return "header_only", {"descr": descr, "shape": shape, "version": ver}, ""


def _inspect_npz_container(
    raw_bytes: bytes, cfg: AuditConfig
) -> tuple[str, str, dict[str, Any], str]:
    """Inspect ``.npz`` as a ZIP container of internal ``.npy`` headers without pickle or payload load.

    Returns ``(internal_integrity_status, inspection_status, info, diagnostic_reason)``.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as npz_zf:
            entries = sorted(
                (m for m in npz_zf.infolist() if not m.is_dir()),
                key=lambda m: (m.filename, m.header_offset),
            )
            if len(entries) > cfg.max_npz_entries:
                return "verified", "skipped_complexity_limit", {}, "npz_entry_count_limit"

            entry_summaries: list[dict[str, Any]] = []
            saw_oversized = False
            saw_object_dtype = False
            saw_invalid_header = False
            first_error = ""

            for entry in entries:
                if entry.flag_bits & 0x1:
                    return "stream_error", "not_inspected", {}, f"npz_encrypted_entry:{entry.filename}"

                header_buf = bytearray()
                actual_bytes = 0
                entry_oversized = entry.file_size > cfg.max_annotation_bytes

                try:
                    with npz_zf.open(entry, "r") as member_stream:
                        while True:
                            chunk = member_stream.read(_STREAM_CHUNK_BYTES)
                            if not chunk:
                                break
                            actual_bytes += len(chunk)
                            if actual_bytes > cfg.max_annotation_bytes:
                                entry_oversized = True
                            if not entry_oversized and len(header_buf) < cfg.max_npy_header_bytes:
                                take = min(len(chunk), cfg.max_npy_header_bytes - len(header_buf))
                                header_buf.extend(chunk[:take])
                except zipfile.BadZipFile as exc:
                    msg = str(exc)
                    if "CRC-32" in msg or "crc" in msg.lower():
                        return "crc_failed", "not_inspected", {}, f"npz_crc_failed:{entry.filename}:{exc}"
                    return "stream_error", "not_inspected", {}, f"npz_badzip:{entry.filename}:{exc}"
                except (zlib.error, EOFError, RuntimeError, OSError) as exc:
                    return "stream_error", "not_inspected", {}, f"npz_stream_error:{entry.filename}:{exc}"

                if entry_oversized:
                    saw_oversized = True
                    continue

                if entry.filename.lower().endswith(".npy"):
                    npy_status, npy_info, npy_reason = _inspect_npy_bytes(bytes(header_buf), cfg)
                    if npy_status == "forbidden_or_untrusted_binary":
                        saw_object_dtype = True
                        first_error = first_error or f"{entry.filename}:{npy_reason}"
                    elif npy_status == "invalid_annotation":
                        saw_invalid_header = True
                        first_error = first_error or f"{entry.filename}:{npy_reason}"
                    else:
                        entry_summaries.append({"entry": entry.filename, **npy_info})

            if saw_object_dtype:
                return "verified", "forbidden_or_untrusted_binary", {"entries": entry_summaries}, first_error
            if saw_invalid_header:
                return "verified", "invalid_annotation", {"entries": entry_summaries}, first_error
            if saw_oversized:
                return "verified", "skipped_oversized_bytes", {"entries": entry_summaries}, "npz_internal_entry_oversized"
            return "verified", "header_only", {"entries": entry_summaries}, ""
    except zipfile.BadZipFile as exc:
        return "stream_error", "not_inspected", {}, f"npz_corrupt_zip:{exc}"
    except (zlib.error, EOFError, RuntimeError, OSError) as exc:
        return "stream_error", "not_inspected", {}, f"npz_open_error:{exc}"


def _csv_row_has_8_floats(row: list[str]) -> bool:
    if len(row) < 8:
        return False
    nums = 0
    for val in row[:8]:
        try:
            f = float(val.strip())
            if math.isfinite(f):
                nums += 1
        except ValueError:
            return False
    return nums == 8


def _json_contains_4_corner_signal(obj: Any) -> bool:
    """Heuristically detect candidate 4-corner polygon keys in declarative JSON/YAML."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in {"corners", "quad", "polygon", "points", "bbox_quad", "document_corners"}:
                if isinstance(v, list) and len(v) == 4:
                    return True
            if _json_contains_4_corner_signal(v):
                return True
    elif isinstance(obj, list):
        for item in obj[:25]:
            if _json_contains_4_corner_signal(item):
                return True
    return False


def _compute_dhash64(gray_9x8: Image.Image) -> int:
    """Compute 64-bit difference hash from a (9, 8) grayscale image."""
    pixels = np.asarray(gray_9x8, dtype=np.uint8).reshape(-1).tolist()
    bits = 0
    for y in range(8):
        row_start = y * 9
        for x in range(8):
            if pixels[row_start + x + 1] > pixels[row_start + x]:
                bits |= 1 << (y * 8 + x)
    return bits


def _corrected_dimensions(raw_w: int, raw_h: int, exif_orientation: int) -> tuple[int, int]:
    if exif_orientation in {5, 6, 7, 8}:
        return raw_h, raw_w
    return raw_w, raw_h


def _stream_member_to_eof(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    buffer_limit_bytes: int,
) -> tuple[str, bytes | None, str, int, bool, str]:
    """Stream a ZIP member in 64 KiB chunks to EOF for CRC-32 and SHA-256.

    Returns ``(integrity_status, buffered_bytes_or_none, sha256_hex, actual_bytes, exceeded_limit, reason)``.
    """
    if info.flag_bits & 0x1:
        return "stream_error", None, "", 0, False, "encrypted_zip_member"

    declared_oversized = buffer_limit_bytes > 0 and info.file_size > buffer_limit_bytes
    should_buffer = buffer_limit_bytes > 0 and not declared_oversized
    chunks: list[bytes] | None = [] if should_buffer else None
    sha = hashlib.sha256()
    actual_bytes = 0
    exceeded_limit = declared_oversized

    try:
        with zf.open(info, "r") as stream:
            while True:
                chunk = stream.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                sha.update(chunk)
                actual_bytes += len(chunk)
                if chunks is not None:
                    if actual_bytes > buffer_limit_bytes:
                        chunks.clear()
                        chunks = None
                        exceeded_limit = True
                    else:
                        chunks.append(chunk)
    except zipfile.BadZipFile as exc:
        chunks = None
        msg = str(exc)
        if "CRC-32" in msg or "crc" in msg.lower():
            return "crc_failed", None, "", actual_bytes, exceeded_limit, f"crc_failed: {exc}"
        return "stream_error", None, "", actual_bytes, exceeded_limit, f"bad_zip_stream: {exc}"
    except (zlib.error, EOFError, RuntimeError, OSError) as exc:
        chunks = None
        return "stream_error", None, "", actual_bytes, exceeded_limit, f"stream_error: {exc}"

    raw_bytes = b"".join(chunks) if chunks is not None else None
    chunks = None
    return "verified", raw_bytes, sha.hexdigest(), actual_bytes, exceeded_limit, ""


def _inspect_image_member(
    raw_bytes: bytes,
    member_path: str,
    cfg: AuditConfig,
) -> tuple[str, dict[str, Any], str]:
    """Inspect an image member under strict pre-decode admission memory limits."""
    buffered_bytes = len(raw_bytes)
    bio: io.BytesIO | None = io.BytesIO(raw_bytes)
    img: Image.Image | None = None
    work_img: Image.Image | None = None
    gray_small: Image.Image | None = None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(bio)
            pil_format = (img.format or "").upper() or "UNKNOWN"
            raw_w, raw_h = int(img.size[0]), int(img.size[1])
            mode = str(img.mode)

            if raw_w <= 0 or raw_h <= 0:
                return "invalid_image", {}, f"non_positive_dimensions: {(raw_w, raw_h)}"

            bpp = _MODE_TO_BPP.get(mode)
            if bpp is None:
                return (
                    "skipped_pixel_limit",
                    {"raw_width": raw_w, "raw_height": raw_h, "mode": mode, "pil_format": pil_format},
                    f"unbounded_decode_memory: unsupported_mode={mode!r}",
                )

            pixels = raw_w * raw_h
            if pixels > cfg.max_decoded_pixels:
                return (
                    "skipped_pixel_limit",
                    {"raw_width": raw_w, "raw_height": raw_h, "mode": mode, "pil_format": pil_format},
                    f"exceeded_pixel_limit: {pixels} > {cfg.max_decoded_pixels}",
                )
            if max(raw_w, raw_h) > cfg.max_image_dimension:
                return (
                    "skipped_pixel_limit",
                    {"raw_width": raw_w, "raw_height": raw_h, "mode": mode, "pil_format": pil_format},
                    f"exceeded_dimension_limit: max({raw_w},{raw_h}) > {cfg.max_image_dimension}",
                )

            estimated_decoded_bytes = pixels * bpp
            if estimated_decoded_bytes > cfg.max_estimated_decoded_bytes:
                return (
                    "skipped_pixel_limit",
                    {"raw_width": raw_w, "raw_height": raw_h, "mode": mode, "pil_format": pil_format},
                    f"exceeded_decoded_allocation_cap: {estimated_decoded_bytes} > {cfg.max_estimated_decoded_bytes}",
                )

            estimated_total_bytes = (
                buffered_uncompressed := buffered_bytes
            ) + math.ceil(estimated_decoded_bytes * 1.5) + cfg.fixed_safety_overhead
            if estimated_total_bytes > cfg.max_total_image_budget_bytes:
                return (
                    "skipped_pixel_limit",
                    {"raw_width": raw_w, "raw_height": raw_h, "mode": mode, "pil_format": pil_format},
                    f"exceeded_total_memory_budget: {estimated_total_bytes} > {cfg.max_total_image_budget_bytes}",
                )

            # Read EXIF tag 274 prior to draft() or thumbnail()
            exif_category = "missing_default_1"
            exif_tag_val: int | None = 1
            try:
                exif_data = img.getexif()
                if exif_data is not None and _EXIF_ORIENTATION_TAG in exif_data:
                    raw_tag = exif_data.get(_EXIF_ORIENTATION_TAG)
                    if isinstance(raw_tag, int) and not isinstance(raw_tag, bool) and 1 <= raw_tag <= 8:
                        exif_tag_val = int(raw_tag)
                        if exif_tag_val in {1, 3, 6, 8}:
                            exif_category = f"orientation_{exif_tag_val}"
                        else:
                            exif_category = f"other_valid_{exif_tag_val}"
                    else:
                        exif_tag_val = None
                        exif_category = "invalid_or_corrupt"
            except Exception:
                exif_tag_val = None
                exif_category = "invalid_or_corrupt"

            corr_w, corr_h = _corrected_dimensions(
                raw_w, raw_h, exif_tag_val if exif_tag_val is not None else 1
            )

            # Decode & downsample safely
            if getattr(img, "n_frames", 1) > 1:
                img.seek(0)
            if pil_format == "JPEG":
                img.draft("L", (256, 256))
            img.load()
            work_img = img.copy()
            work_img.thumbnail((256, 256), Image.Resampling.BILINEAR)
            if exif_tag_val is not None and exif_tag_val in {2, 3, 4, 5, 6, 7, 8}:
                work_img = ImageOps.exif_transpose(work_img)
            gray_l = work_img.convert("L")
            gray_small = gray_l.resize((9, 8), Image.Resampling.BILINEAR)
            gray_l.close()
            dhash_val = _compute_dhash64(gray_small)

            info_out = {
                "pil_format": pil_format,
                "mode": mode,
                "bpp": bpp,
                "raw_width": raw_w,
                "raw_height": raw_h,
                "corrected_width": corr_w,
                "corrected_height": corr_h,
                "estimated_decoded_bytes": estimated_decoded_bytes,
                "buffered_uncompressed_bytes": buffered_uncompressed,
                "exif_orientation": exif_tag_val,
                "exif_category": exif_category,
                "dhash": dhash_val,
                "exceeds_default_20mb_loader_limit": buffered_bytes
                > int(cfg.default_loader_limit_mb * 1024 * 1024),
            }
            return "processed", info_out, ""
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        return "skipped_pixel_limit", {}, f"decompression_bomb: {exc}"
    except MemoryError as exc:
        return "skipped_pixel_limit", {}, f"decoder_memory_error: {exc}"
    except (Image.UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        return "invalid_image", {}, f"image_decode_error: {exc}"
    finally:
        if gray_small is not None:
            gray_small.close()
        if work_img is not None:
            work_img.close()
        if img is not None:
            img.close()
        if bio is not None:
            bio.close()
        gray_small = None
        work_img = None
        img = None
        bio = None
        if buffered_bytes > 32 * 1024 * 1024:
            gc.collect()


def _run_loader_probe(
    raw_bytes: bytes,
    *,
    member_path: str,
    img_info: dict[str, Any],
    cfg: AuditConfig,
) -> dict[str, Any]:
    """Run sequential ``load_image()`` compatibility probes under 3x-buffer admission control."""
    buffered_bytes = len(raw_bytes)
    corr_w = int(img_info["corrected_width"])
    corr_h = int(img_info["corrected_height"])
    est_decoded = int(img_info["estimated_decoded_bytes"])

    probe_estimated_total_bytes = (
        3 * buffered_bytes
        + (corr_h * corr_w * 3)
        + math.ceil(est_decoded * 1.5)
        + cfg.fixed_safety_overhead
    )
    ext = Path(member_path).suffix.lower()

    if probe_estimated_total_bytes > cfg.max_total_image_budget_bytes:
        return {
            "member_path": member_path,
            "uncompressed_bytes": buffered_bytes,
            "probe_estimated_total_bytes": probe_estimated_total_bytes,
            "probe_status": "skipped_memory_budget",
            "default_20mb_outcome": "skipped_memory_budget",
            "raised_100mb_outcome": "skipped_memory_budget",
            "reason": (
                f"probe_estimated_total_bytes={probe_estimated_total_bytes} > "
                f"budget={cfg.max_total_image_budget_bytes}"
            ),
        }

    if ext not in _LOADER_SUPPORTED_EXTENSIONS:
        return {
            "member_path": member_path,
            "uncompressed_bytes": buffered_bytes,
            "probe_estimated_total_bytes": probe_estimated_total_bytes,
            "probe_status": "unsupported_extension_for_loader",
            "default_20mb_outcome": "not_run",
            "raised_100mb_outcome": "not_run",
            "reason": f"extension {ext!r} not in loader allowed_extensions",
        }

    default_outcome = "passed"
    raised_outcome = "passed"
    failure_reasons: list[str] = []

    for label, limit_mb in (
        ("default_20mb", cfg.default_loader_limit_mb),
        ("raised_100mb", cfg.raised_loader_limit_mb),
    ):
        probe_bio: io.BytesIO | None = None
        full_bgr: np.ndarray | None = None
        meta: Any = None
        try:
            probe_bio = io.BytesIO(raw_bytes)
            full_bgr, meta = load_image(probe_bio, max_upload_size_mb=limit_mb)
            if full_bgr.shape[:2] != (corr_h, corr_w):
                raise ValueError(
                    f"Shape mismatch: got {full_bgr.shape[:2]}, expected {(corr_h, corr_w)}"
                )
        except Exception as exc:
            exceeds_limit = buffered_bytes > int(limit_mb * 1024 * 1024)
            if label == "default_20mb" and exceeds_limit:
                default_outcome = "rejected_expected_20mb_cap"
            else:
                if label == "default_20mb":
                    default_outcome = "failed"
                else:
                    raised_outcome = "failed"
                failure_reasons.append(f"{label}:{type(exc).__name__}:{exc}")
        finally:
            if probe_bio is not None:
                probe_bio.close()
            del full_bgr
            del meta
            probe_bio = None
            full_bgr = None
            meta = None

    if default_outcome == "failed" or raised_outcome == "failed":
        probe_status = "failed"
    elif default_outcome == "rejected_expected_20mb_cap" and raised_outcome == "passed":
        probe_status = "passed_with_raised_limit"
    else:
        probe_status = "passed"

    return {
        "member_path": member_path,
        "uncompressed_bytes": buffered_bytes,
        "probe_estimated_total_bytes": probe_estimated_total_bytes,
        "probe_status": probe_status,
        "default_20mb_outcome": default_outcome,
        "raised_100mb_outcome": raised_outcome,
        "reason": "; ".join(failure_reasons),
    }


def _inspect_annotation_or_metadata(
    raw_bytes: bytes,
    member_path: str,
    file_role: str,
    cfg: AuditConfig,
) -> tuple[str, str, dict[str, Any], str]:
    """Inspect non-image buffered payload under strict parser resource and security limits.

    Returns ``(integrity_override_or_empty, inspection_status, info, diagnostic_reason)``.
    """
    ext = Path(member_path).suffix.lower()

    if ext in _FORBIDDEN_BINARY_EXTENSIONS or file_role == "executable":
        return "", "forbidden_or_untrusted_binary", {}, f"forbidden_extension:{ext}"

    if ext == ".npz":
        npz_int, npz_insp, npz_info, npz_reason = _inspect_npz_container(raw_bytes, cfg)
        override = "" if npz_int == "verified" else npz_int
        return override, npz_insp, npz_info, npz_reason

    if ext == ".npy":
        st, info, reason = _inspect_npy_bytes(raw_bytes[: cfg.max_npy_header_bytes], cfg)
        return "", st, info, reason

    if ext == ".mat":
        is_hdf5 = raw_bytes[:8] == b"\x89HDF\r\n\x1a\n"
        header_txt = raw_bytes[:116].decode("latin1", errors="replace").strip()
        return "", "header_only", {"mat_hdf5": is_hdf5, "header_preview": header_txt[:60]}, ""

    if ext in {".h5", ".hdf5"}:
        is_hdf5 = raw_bytes[:8] == b"\x89HDF\r\n\x1a\n"
        if not is_hdf5:
            return "", "invalid_annotation", {}, "missing_hdf5_magic"
        return "", "header_only", {"hdf5_magic": True}, ""

    if file_role == "metadata":
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin1", errors="replace")
        return "", "processed", {"lines": len(text.splitlines())}, ""

    # Declarative text annotation formats
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return "", "invalid_annotation", {}, f"utf8_decode_error: {exc}"

    if ext == ".json":
        st, info, reason = _inspect_json_payload(text, cfg)
        return "", st, info, reason
    if ext == ".jsonl":
        st, info, reason = _inspect_jsonl_payload(text, cfg)
        return "", st, info, reason
    if ext in {".yaml", ".yml"}:
        st, info, reason = _inspect_yaml_payload(text, cfg)
        return "", st, info, reason
    if ext == ".csv":
        st, info, reason = _inspect_csv_payload(text, cfg)
        return "", st, info, reason
    if ext == ".xml":
        st, info, reason = _inspect_xml_payload(raw_bytes, text, cfg)
        return "", st, info, reason
    if ext == ".txt":
        st, info, reason = _inspect_txt_payload(text, cfg)
        return "", st, info, reason

    return "", "unsupported_format", {}, f"unsupported_annotation_extension:{ext}"


def _dhash_bands(h: int) -> tuple[int, ...]:
    return tuple((h >> shift) & ((1 << width) - 1) for shift, width in _DHASH_BAND_SHIFTS_WIDTHS)


def _variant_relationship(rec_a: _ImageHashRecord, rec_b: _ImageHashRecord) -> str:
    if rec_a.archive_id != rec_b.archive_id:
        return "cross_archive"
    if rec_a.group_hint and rec_a.group_hint == rec_b.group_hint:
        return "intra_archive_same_group"
    return "intra_archive_distinct_group"


def _group_hint_for_member(archive_id: str, member_path: str) -> str:
    name = Path(member_path).name
    m_x3nm = _X3NM_FILENAME_RE.match(name)
    if m_x3nm:
        return f"id:{m_x3nm.group(1)}"
    stem = Path(name).stem
    base = _SMARTDOC_VARIANT_RE.sub("", stem)
    if base != stem:
        return f"{Path(member_path).parent.as_posix()}::{base}"
    return f"{Path(member_path).parent.as_posix()}::{stem}"


def detect_duplicates(
    records: list[_ImageHashRecord], cfg: AuditConfig
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute exact SHA-256 and 6-band Pigeonhole dHash pairs and candidate clusters cleanly in bounded RAM."""
    ordered_recs = sorted(records, key=lambda r: (r.archive_id, r.member_path))
    pairs_out: list[dict[str, Any]] = []
    global_cap = max(0, int(cfg.max_duplicate_pairs_output))
    bucket_cap = max(1, int(cfg.max_duplicate_pairs_per_bucket))
    pairs_truncated = False

    exact_sha256_pairs = 0
    dhash_exact_pairs = 0
    dhash_near_pairs = 0
    cross_archive_pairs = 0

    def _emit_pair(ra: _ImageHashRecord, rb: _ImageHashRecord, match_type: str, h_dist: int) -> bool:
        nonlocal pairs_truncated
        if len(pairs_out) >= global_cap:
            pairs_truncated = True
            return False
        pairs_out.append(
            {
                "archive_a": ra.archive_id,
                "member_a": ra.member_path,
                "archive_b": rb.archive_id,
                "member_b": rb.member_path,
                "match_type": match_type,
                "hamming_distance": h_dist,
                "scope": "cross_archive" if ra.archive_id != rb.archive_id else "intra_archive",
                "variant_relation": _variant_relationship(ra, rb),
            }
        )
        return True

    # 1. Exact SHA-256 equivalence classes (O(N) counting + bounded pair emission)
    sha_buckets: dict[str, list[int]] = {}
    for pos, rec in enumerate(ordered_recs):
        if rec.sha256:
            sha_buckets.setdefault(rec.sha256, []).append(pos)

    for sha_val in sorted(sha_buckets):
        idxs = sha_buckets[sha_val]
        k = len(idxs)
        if k < 2:
            continue
        exact_sha256_pairs += k * (k - 1) // 2
        arch_c = Counter(ordered_recs[i].archive_id for i in idxs)
        cross_archive_pairs += (k * k - sum(c * c for c in arch_c.values())) // 2

        emitted_here = 0
        total_here = k * (k - 1) // 2
        if total_here > bucket_cap and len(arch_c) > 1:
            # Emit cross-archive sample pairs first so oversized intra-archive blocks don't hide them
            for p_i in range(k):
                ra = ordered_recs[idxs[p_i]]
                for p_j in range(p_i + 1, k):
                    rb = ordered_recs[idxs[p_j]]
                    if ra.archive_id == rb.archive_id:
                        continue
                    if emitted_here >= bucket_cap or not _emit_pair(
                        ra,
                        rb,
                        "sha256",
                        (ra.dhash ^ rb.dhash).bit_count() if (ra.dhash is not None and rb.dhash is not None) else -1,
                    ):
                        pairs_truncated = True
                        break
                    emitted_here += 1
                if emitted_here >= bucket_cap or len(pairs_out) >= global_cap:
                    break
        if emitted_here < bucket_cap and total_here > emitted_here:
            for p_i in range(k):
                ra = ordered_recs[idxs[p_i]]
                for p_j in range(p_i + 1, k):
                    if emitted_here >= bucket_cap:
                        pairs_truncated = True
                        break
                    rb = ordered_recs[idxs[p_j]]
                    if total_here > bucket_cap and len(arch_c) > 1 and ra.archive_id != rb.archive_id:
                        continue
                    h_dist = (
                        (ra.dhash ^ rb.dhash).bit_count()
                        if (ra.dhash is not None and rb.dhash is not None)
                        else -1
                    )
                    if not _emit_pair(ra, rb, "sha256", h_dist):
                        break
                    emitted_here += 1
                if emitted_here >= bucket_cap or len(pairs_out) >= global_cap:
                    if total_here > emitted_here:
                        pairs_truncated = True
                    break

    # 2. Group non-None dHashes by exact dHash and SHA subbuckets -> zero O(k^2) blowup on identical dHashes
    dh_sha_subbuckets: dict[int, dict[str, list[int]]] = {}
    dh_all_members: dict[int, list[int]] = {}
    for pos, rec in enumerate(ordered_recs):
        if rec.dhash is not None:
            dh_sha_subbuckets.setdefault(rec.dhash, {}).setdefault(rec.sha256 or f"__nosha_{pos}", []).append(pos)
            dh_all_members.setdefault(rec.dhash, []).append(pos)

    for dh in sorted(dh_sha_subbuckets):
        sub_map = dh_sha_subbuckets[dh]
        if len(sub_map) < 2:
            continue
        sha_keys = sorted(sub_map.keys())
        members_flat = dh_all_members[dh]
        m_total = len(members_flat)
        sum_sq_sha = sum(len(sub_map[sk]) ** 2 for sk in sha_keys)
        total_exact_here = (m_total * m_total - sum_sq_sha) // 2
        dhash_exact_pairs += total_exact_here

        all_arch_c = Counter(ordered_recs[i].archive_id for i in members_flat)
        total_cross_dh = (m_total * m_total - sum(c * c for c in all_arch_c.values())) // 2
        within_sha_cross = sum(
            (len(sub_map[sk]) ** 2 - sum(c * c for c in Counter(ordered_recs[i].archive_id for i in sub_map[sk]).values())) // 2
            for sk in sha_keys
        )
        cross_archive_pairs += total_cross_dh - within_sha_cross

        emitted_here = 0
        for r_a in range(len(sha_keys)):
            list_a = sub_map[sha_keys[r_a]]
            for r_b in range(r_a + 1, len(sha_keys)):
                list_b = sub_map[sha_keys[r_b]]
                for u in list_a:
                    ra = ordered_recs[u]
                    for v in list_b:
                        if emitted_here >= bucket_cap:
                            pairs_truncated = True
                            break
                        if not _emit_pair(ra, ordered_recs[v], "dhash_exact", 0):
                            break
                        emitted_here += 1
                    if emitted_here >= bucket_cap or len(pairs_out) >= global_cap:
                        break
                if emitted_here >= bucket_cap or len(pairs_out) >= global_cap:
                    break
            if emitted_here >= bucket_cap or len(pairs_out) >= global_cap:
                break

    # 3. 6-band Pigeonhole search over UNIQUE dHash values (dramatically smaller & O(1) per identical bucket)
    unique_dhashes = sorted(dh_all_members.keys())
    dh_arch_hists: list[Counter[str]] = [
        Counter(ordered_recs[i].archive_id for i in dh_all_members[dh]) for dh in unique_dhashes
    ]
    band_tables: list[dict[int, list[int]]] = [{} for _ in _DHASH_BAND_SHIFTS_WIDTHS]
    for u_idx, dh in enumerate(unique_dhashes):
        for b_idx, b_val in enumerate(_dhash_bands(dh)):
            band_tables[b_idx].setdefault(b_val, []).append(u_idx)

    dh_adj: dict[int, set[int]] = {}
    dh_edge_dist: dict[tuple[int, int], int] = {}

    for u_idx, dh_a in enumerate(unique_dhashes):
        cand_u: set[int] = set()
        for b_idx, b_val in enumerate(_dhash_bands(dh_a)):
            for other_u in band_tables[b_idx].get(b_val, ()):
                if other_u > u_idx:
                    cand_u.add(other_u)
        if not cand_u:
            continue

        members_a = dh_all_members[dh_a]
        hist_a = dh_arch_hists[u_idx]
        for v_idx in sorted(cand_u):
            dh_b = unique_dhashes[v_idx]
            dist = (dh_a ^ dh_b).bit_count()
            if dist <= cfg.dhash_max_hamming:
                dh_adj.setdefault(u_idx, set()).add(v_idx)
                dh_adj.setdefault(v_idx, set()).add(u_idx)
                dh_edge_dist[(u_idx, v_idx)] = dist

                members_b = dh_all_members[dh_b]
                hist_b = dh_arch_hists[v_idx]
                pair_cnt = len(members_a) * len(members_b)
                dhash_near_pairs += pair_cnt
                same_arch = sum(cnt * hist_b.get(arch, 0) for arch, cnt in hist_a.items())
                cross_archive_pairs += pair_cnt - same_arch

                emitted_here = 0
                for p_u in members_a:
                    ra = ordered_recs[p_u]
                    for p_v in members_b:
                        if emitted_here >= bucket_cap:
                            pairs_truncated = True
                            break
                        if not _emit_pair(ra, ordered_recs[p_v], "dhash_near", dist):
                            break
                        emitted_here += 1
                    if emitted_here >= bucket_cap or len(pairs_out) >= global_cap:
                        break

    pairs_out.sort(
        key=lambda r: (
            r["match_type"],
            r["archive_a"],
            r["member_a"],
            r["archive_b"],
            r["member_b"],
        )
    )

    # 4. Connected components on unique dHash nodes + any dhash=None multi-member SHA buckets
    visited_u: set[int] = set()
    raw_cluster_specs: list[tuple[list[int], list[int], bool]] = []
    for start_u in range(len(unique_dhashes)):
        if start_u in visited_u:
            continue
        if start_u not in dh_adj and len(dh_all_members[unique_dhashes[start_u]]) < 2:
            continue
        comp_u: list[int] = []
        stack = [start_u]
        visited_u.add(start_u)
        while stack:
            cur = stack.pop()
            comp_u.append(cur)
            for nxt in dh_adj.get(cur, ()):
                if nxt not in visited_u:
                    visited_u.add(nxt)
                    stack.append(nxt)
        comp_u.sort()
        member_idxs = sorted(
            (idx for u in comp_u for idx in dh_all_members[unique_dhashes[u]]),
            key=lambda idx: (ordered_recs[idx].archive_id, ordered_recs[idx].member_path),
        )
        raw_cluster_specs.append((comp_u, member_idxs, False))

    # Isolated dhash=None SHA-256 duplicate clusters (e.g. skipped-pixel-limit exact files)
    for sha_val in sorted(sha_buckets):
        none_idxs = [i for i in sha_buckets[sha_val] if ordered_recs[i].dhash is None]
        if len(none_idxs) >= 2:
            raw_cluster_specs.append(([], none_idxs, True))

    raw_cluster_specs.sort(
        key=lambda spec: (ordered_recs[spec[1][0]].archive_id, ordered_recs[spec[1][0]].member_path)
    )

    clusters_out: list[dict[str, Any]] = []
    fully_verified_count = 0
    transitive_count = 0

    for c_idx, (comp_u, member_idxs, is_none_sha) in enumerate(raw_cluster_specs, start=1):
        k = len(member_idxs)
        possible_pairs = k * (k - 1) // 2

        if is_none_sha or len(comp_u) == 1:
            verified_edges = possible_pairs
            max_edge_h = 0
            max_all_h: int | str = 0
            is_clique = True
        else:
            weights = [len(dh_all_members[unique_dhashes[u]]) for u in comp_u]
            verified_edges = sum(w * (w - 1) // 2 for w in weights)
            max_edge_h = 0
            for a_i in range(len(comp_u)):
                ua = comp_u[a_i]
                for b_i in range(a_i + 1, len(comp_u)):
                    ub = comp_u[b_i]
                    e_key = (min(ua, ub), max(ua, ub))
                    if e_key in dh_edge_dist:
                        verified_edges += weights[a_i] * weights[b_i]
                        if dh_edge_dist[e_key] > max_edge_h:
                            max_edge_h = dh_edge_dist[e_key]

            if len(comp_u) <= cfg.max_clique_verify_members:
                max_all_int = max_edge_h
                all_within = True
                for a_i in range(len(comp_u)):
                    dh_a = unique_dhashes[comp_u[a_i]]
                    for b_i in range(a_i + 1, len(comp_u)):
                        d_ab = (dh_a ^ unique_dhashes[comp_u[b_i]]).bit_count()
                        if d_ab > cfg.dhash_max_hamming:
                            all_within = False
                        if d_ab > max_all_int:
                            max_all_int = d_ab
                max_all_h = max_all_int
                is_clique = (verified_edges == possible_pairs) and all_within
            else:
                max_all_h = f"not_evaluated_unique_dhashes_gt_{cfg.max_clique_verify_members}"
                is_clique = verified_edges == possible_pairs

        if is_clique:
            fully_verified_count += 1
            ver_type = "fully_pairwise_verified"
        else:
            transitive_count += 1
            ver_type = "transitive_candidate_cluster"

        archives_involved = sorted({ordered_recs[idx].archive_id for idx in member_idxs})
        clusters_out.append(
            {
                "cluster_id": f"C{c_idx:05d}",
                "member_count": k,
                "verified_pair_count": verified_edges,
                "total_possible_pairs": possible_pairs,
                "max_verified_edge_hamming": max_edge_h,
                "max_all_pairs_hamming": max_all_h,
                "cluster_verification_type": ver_type,
                "is_cross_archive": len(archives_involved) > 1,
                "archives_involved": ";".join(archives_involved),
                "sample_members": ";".join(
                    f"{ordered_recs[idx].archive_id}:{ordered_recs[idx].member_path}"
                    for idx in member_idxs[:6]
                ),
            }
        )

    summary = {
        "exact_sha256_pairs": exact_sha256_pairs,
        "dhash_exact_pairs": dhash_exact_pairs,
        "dhash_near_pairs": dhash_near_pairs,
        "cross_archive_pairs": cross_archive_pairs,
        "emitted_pairs_count": len(pairs_out),
        "pairs_output_truncated": pairs_truncated,
        "candidate_clusters_total": len(clusters_out),
        "fully_verified_clique_clusters": fully_verified_count,
        "transitive_candidate_clusters": transitive_count,
    }
    return pairs_out, clusters_out, summary


def _pairing_key_for_member(member_path: str) -> tuple[str, str]:
    """Derive a normalized pairing key and variant token for image/annotation matching."""
    name = Path(member_path).name
    m_x3nm = _X3NM_FILENAME_RE.match(name)
    if m_x3nm:
        ident = m_x3nm.group(1)
        variant = m_x3nm.group(3) or "base"
        return f"id:{ident}", variant

    stem = Path(name).stem
    base = _SMARTDOC_VARIANT_RE.sub("", stem)
    var_m = _SMARTDOC_VARIANT_RE.search(stem)
    variant = var_m.group(1) if var_m else "base"
    return f"stem:{base.lower()}", variant.lower()


def analyze_pairing(
    archive_id: str,
    family_id: str,
    members: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Analyze image-to-annotation relationships without assuming validity."""
    images_by_key: dict[str, list[dict[str, Any]]] = {}
    anns_by_key: dict[str, list[dict[str, Any]]] = {}

    for m in members:
        role = m["file_role"]
        path = m["member_path"]
        name_lower = Path(path).name.lower()
        if role == "image":
            key, var = _pairing_key_for_member(path)
            images_by_key.setdefault(key, []).append({"member_path": path, "variant": var, "archive_id": m["archive_id"]})
        elif role == "annotation" and not any(tok in name_lower for tok in _NON_LABEL_NAME_TOKENS):
            key, var = _pairing_key_for_member(path)
            anns_by_key.setdefault(key, []).append({"member_path": path, "variant": var, "archive_id": m["archive_id"]})

    rows: list[dict[str, Any]] = []
    counts = {
        "exact_unique_pair": 0,
        "duplicate_id_conflict": 0,
        "ambiguous_pair": 0,
        "unmatched_image": 0,
        "unmatched_annotation": 0,
    }

    all_keys = sorted(set(images_by_key.keys()) | set(anns_by_key.keys()))
    for key in all_keys:
        imgs = sorted(images_by_key.get(key, []), key=lambda x: (x["archive_id"], x["member_path"]))
        anns = sorted(anns_by_key.get(key, []), key=lambda x: (x["archive_id"], x["member_path"]))

        if imgs and not anns:
            for im in imgs:
                counts["unmatched_image"] += 1
                rows.append(
                    {
                        "scope": archive_id,
                        "family_id": family_id,
                        "pair_key": key,
                        "variant": im["variant"],
                        "pairing_status": "unmatched_image",
                        "image_member": f"{im['archive_id']}:{im['member_path']}",
                        "annotation_member": "",
                    }
                )
            continue

        if anns and not imgs:
            for an in anns:
                counts["unmatched_annotation"] += 1
                rows.append(
                    {
                        "scope": archive_id,
                        "family_id": family_id,
                        "pair_key": key,
                        "variant": an["variant"],
                        "pairing_status": "unmatched_annotation",
                        "image_member": "",
                        "annotation_member": f"{an['archive_id']}:{an['member_path']}",
                    }
                )
            continue

        # Match by variant when both sides have items
        img_by_var: dict[str, list[dict[str, Any]]] = {}
        ann_by_var: dict[str, list[dict[str, Any]]] = {}
        for im in imgs:
            img_by_var.setdefault(im["variant"], []).append(im)
        for an in anns:
            ann_by_var.setdefault(an["variant"], []).append(an)

        matched_im: set[tuple[str, str]] = set()
        matched_an: set[tuple[str, str]] = set()

        for var in sorted(set(img_by_var) & set(ann_by_var)):
            vi = img_by_var[var]
            va = ann_by_var[var]
            if len(vi) == 1 and len(va) == 1:
                counts["exact_unique_pair"] += 1
                matched_im.add((vi[0]["archive_id"], vi[0]["member_path"]))
                matched_an.add((va[0]["archive_id"], va[0]["member_path"]))
                rows.append(
                    {
                        "scope": archive_id,
                        "family_id": family_id,
                        "pair_key": key,
                        "variant": var,
                        "pairing_status": "exact_unique_pair",
                        "image_member": f"{vi[0]['archive_id']}:{vi[0]['member_path']}",
                        "annotation_member": f"{va[0]['archive_id']}:{va[0]['member_path']}",
                    }
                )
            else:
                counts["duplicate_id_conflict"] += 1
                rows.append(
                    {
                        "scope": archive_id,
                        "family_id": family_id,
                        "pair_key": key,
                        "variant": var,
                        "pairing_status": "duplicate_id_conflict",
                        "image_member": ";".join(f"{x['archive_id']}:{x['member_path']}" for x in vi),
                        "annotation_member": ";".join(f"{x['archive_id']}:{x['member_path']}" for x in va),
                    }
                )
                for x in vi:
                    matched_im.add((x["archive_id"], x["member_path"]))
                for x in va:
                    matched_an.add((x["archive_id"], x["member_path"]))

        rem_im = [im for im in imgs if (im["archive_id"], im["member_path"]) not in matched_im]
        rem_an = [an for an in anns if (an["archive_id"], an["member_path"]) not in matched_an]

        if len(rem_im) == 1 and len(rem_an) == 1 and not matched_im and not matched_an:
            counts["ambiguous_pair"] += 1
            rows.append(
                {
                    "scope": archive_id,
                    "family_id": family_id,
                    "pair_key": key,
                    "variant": f"{rem_im[0]['variant']}~{rem_an[0]['variant']}",
                    "pairing_status": "ambiguous_pair",
                    "image_member": f"{rem_im[0]['archive_id']}:{rem_im[0]['member_path']}",
                    "annotation_member": f"{rem_an[0]['archive_id']}:{rem_an[0]['member_path']}",
                }
            )
        else:
            for im in rem_im:
                status = "ambiguous_pair" if rem_an else "unmatched_image"
                counts[status] += 1
                rows.append(
                    {
                        "scope": archive_id,
                        "family_id": family_id,
                        "pair_key": key,
                        "variant": im["variant"],
                        "pairing_status": status,
                        "image_member": f"{im['archive_id']}:{im['member_path']}",
                        "annotation_member": ";".join(
                            f"{x['archive_id']}:{x['member_path']}" for x in rem_an
                        )
                        if rem_an
                        else "",
                    }
                )
            for an in rem_an:
                if not rem_im:
                    counts["unmatched_annotation"] += 1
                    rows.append(
                        {
                            "scope": archive_id,
                            "family_id": family_id,
                            "pair_key": key,
                            "variant": an["variant"],
                            "pairing_status": "unmatched_annotation",
                            "image_member": "",
                            "annotation_member": f"{an['archive_id']}:{an['member_path']}",
                        }
                    )

    return rows, counts


def _strip_single_redundant_wrapper(paths: list[str]) -> tuple[list[str], str | None]:
    """Strip at most one top-level wrapper directory when objectively justified."""
    parts_list = [
        [p for p in Path(path).parts if p not in {".", ""}]
        for path in paths
    ]
    non_empty = [parts for parts in parts_list if len(parts) >= 2]
    if len(non_empty) != len(parts_list):
        return paths, None

    first_dirs = {parts[0] for parts in non_empty if parts[0].lower() not in _WRAPPER_IGNORE_DIRS}
    if len(first_dirs) != 1:
        return paths, None

    wrapper = next(iter(first_dirs))
    second_dirs = {parts[1] for parts in non_empty if len(parts) >= 3}
    if len(second_dirs) < 2 and "dataset" not in wrapper.lower() and "all my dataset" not in wrapper.lower():
        return paths, None

    stripped = ["/".join(parts[1:]) if parts[0] == wrapper else "/".join(parts) for parts in parts_list]
    return stripped, wrapper


def identify_subsets_and_classify(
    archive_id: str,
    family_id: str,
    members: list[dict[str, Any]],
    pairing_counts: dict[str, int],
) -> tuple[str, str, list[dict[str, Any]], str]:
    """Run the deterministic 7-step subset-identification sequence and classify."""
    valid_members = [
        m
        for m in members
        if not any(seg.lower() in _WRAPPER_IGNORE_DIRS for seg in Path(m["member_path"]).parts)
    ]
    if not valid_members:
        return (
            "archive_level_fallback",
            "no_valid_non_metadata_members",
            [{"subset_id": archive_id, "member_count": 0, "classification": "incompatible_or_no_quad_gt"}],
            "incompatible_or_no_quad_gt",
        )

    raw_paths = [m["member_path"] for m in valid_members]
    rel_paths, _ = _strip_single_redundant_wrapper(raw_paths)

    partitions: dict[str, list[dict[str, Any]]] = {}
    for m, rel in zip(valid_members, rel_paths):
        parts = Path(rel).parts
        part_key = parts[0] if len(parts) >= 2 else "_root_"
        partitions.setdefault(part_key, []).append(m)

    # Check meaningful partition criteria: >= 2 non-root partitions each with >= 10 files (or >= 5 images)
    # and representing distinct semantic capture/split/modality groups rather than plain file-type buckets.
    non_root_keys = [k for k in sorted(partitions) if k != "_root_"]
    qualifying = []
    for k in non_root_keys:
        grp = partitions[k]
        img_cnt = sum(1 for m in grp if m["file_role"] == "image")
        if len(grp) >= 10 or img_cnt >= 5:
            qualifying.append(k)

    # Only resolve subsets when >= 2 partitions each actually contain images (e.g. Nokia_phone vs Samsung_phone,
    # train vs test) or clearly distinct modality groupings, not merely Images/ vs Annotations/ split folders.
    partitions_with_images = [
        k for k in qualifying if sum(1 for m in partitions[k] if m["file_role"] == "image") >= 5
    ]

    if len(partitions_with_images) >= 2 and "_root_" not in partitions:
        subset_status = "resolved_subsets"
        fallback_reason = ""
        subset_groups = [(k, partitions[k]) for k in sorted(partitions)]
    else:
        subset_status = "archive_level_fallback"
        if len(non_root_keys) <= 1:
            fallback_reason = "single_or_flat_directory_layout"
        elif len(partitions_with_images) < 2:
            fallback_reason = "subdirectories_separate_file_roles_or_shards_not_independent_datasets"
        else:
            fallback_reason = "ambiguous_root_and_subdirectory_boundaries"
        subset_groups = [(archive_id, valid_members)]

    subset_results: list[dict[str, Any]] = []
    for sub_id, grp in subset_groups:
        cls = _classify_member_group(grp, pairing_counts, is_archive_level=(subset_status == "archive_level_fallback"))
        subset_results.append(
            {
                "subset_id": sub_id,
                "member_count": len(grp),
                "image_count": sum(1 for m in grp if m["file_role"] == "image"),
                "processed_image_count": sum(
                    1
                    for m in grp
                    if m["file_role"] == "image" and m["processing_status"] == "processed"
                ),
                "annotation_count": sum(1 for m in grp if m["file_role"] == "annotation"),
                "classification": cls,
            }
        )

    sub_classes = frozenset(s["classification"] for s in subset_results)
    archive_cls = _FAMILY_AGGREGATION_MAP.get(sub_classes, "incompatible_or_no_quad_gt")
    return subset_status, fallback_reason, subset_results, archive_cls


def _classify_member_group(
    grp: list[dict[str, Any]],
    pairing_counts: dict[str, int],
    *,
    is_archive_level: bool,
) -> str:
    """Classify a coherent subset or archive into one of the 3 atomic compatibility labels."""
    usable_images = sum(
        1
        for m in grp
        if m["file_role"] == "image" and m["processing_status"] == "processed"
    )
    if usable_images == 0:
        return "incompatible_or_no_quad_gt"

    has_4_corner_ann = any(
        m["file_role"] == "annotation"
        and m["processing_status"] in {"processed", "header_only"}
        and m.get("has_4_corner_coords", False)
        for m in grp
    )
    if has_4_corner_ann:
        if not is_archive_level or pairing_counts.get("exact_unique_pair", 0) > 0:
            return "4_corner_flat_eval"

    # Check if archive has images + OCR/text/unannotated captures (enhancement stress) vs mesh/3D-only
    has_mesh_or_3d_hint = any(
        any(tok in m["member_path"].lower() for tok in ("mesh", "uv", "3d", "grid", "flow"))
        for m in grp
    )
    has_safe_4_corner = has_4_corner_ann
    if has_mesh_or_3d_hint and not has_safe_4_corner:
        # Curved/mesh dewarping datasets without 4-corner perspective GT
        has_flat_stress_images = usable_images > 0 and any(
            m["file_role"] == "annotation" and m["processing_status"] == "processed"
            for m in grp
        )
        if not has_flat_stress_images:
            return "enhancement_stress_only"

    return "enhancement_stress_only"


def aggregate_family_classifications(
    archive_results: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate subset/archive atomic classifications cleanly to the 6 dataset families."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    for ar in archive_results:
        by_family.setdefault(ar["family_id"], []).append(ar)

    family_summary: dict[str, dict[str, Any]] = {}
    for fam in sorted(by_family):
        ars = sorted(by_family[fam], key=lambda x: x["archive_id"])
        atomic_labels: set[str] = set()
        per_archive: list[dict[str, Any]] = []
        for ar in ars:
            for sub in ar["subsets"]:
                atomic_labels.add(sub["classification"])
            per_archive.append(
                {
                    "archive_id": ar["archive_id"],
                    "archive_classification": ar["archive_classification"],
                    "subset_identification_status": ar["subset_identification_status"],
                    "subsets": ar["subsets"],
                }
            )
        fam_cls = _FAMILY_AGGREGATION_MAP.get(frozenset(atomic_labels), "incompatible_or_no_quad_gt")
        family_summary[fam] = {
            "family_id": fam,
            "family_classification": fam_cls,
            "atomic_classifications_present": sorted(atomic_labels),
            "archives": per_archive,
        }
    return family_summary


def audit_single_archive(
    archive_id: str,
    family_id: str,
    zip_path: Path,
    cfg: AuditConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[_ImageHashRecord], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream and audit one physical ZIP file read-only without disk extraction."""
    print(f"[Audit] Opening {archive_id} ({zip_path.name})...")
    member_records: list[dict[str, Any]] = []
    hash_records: list[_ImageHashRecord] = []
    error_rows: list[dict[str, Any]] = []
    probe_rows: list[dict[str, Any]] = []

    role_counts: dict[str, int] = {}
    integrity_counts: dict[str, int] = {}
    inspection_counts: dict[str, int] = {}
    processing_counts: dict[str, int] = {}
    image_ext_counts: dict[str, int] = {}
    ann_ext_counts: dict[str, int] = {}
    exif_counts: dict[str, int] = {}
    loader_20mb_exceeded = 0
    seen_paths: set[str] = set()
    duplicate_zip_paths: list[str] = []
    top_dirs: set[str] = set()

    # Deterministic probe candidate buffer indices
    valid_image_members_for_probe: list[tuple[zipfile.ZipInfo, str, dict[str, Any]]] = []
    oversized_20mb_members_for_probe: list[tuple[zipfile.ZipInfo, str, dict[str, Any]]] = []

    if not zip_path.exists():
        error_rows.append(
            {
                "archive_id": archive_id,
                "member_path": zip_path.name,
                "file_role": "unknown",
                "member_integrity_status": "not_verified",
                "inspection_status": "not_inspected",
                "processing_status": "corrupt_member",
                "diagnostic_reason": f"archive_not_found:{zip_path}",
            }
        )
        summary = _build_empty_archive_summary(archive_id, family_id, zip_path, open_error="archive_not_found")
        return summary, member_records, hash_records, error_rows, probe_rows

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = sorted(
                (info for info in zf.infolist() if not info.is_dir()),
                key=lambda info: (info.filename, info.header_offset),
            )
            total_members = len(infos)

            for idx, info in enumerate(infos, start=1):
                m_path = info.filename.replace("\\", "/")
                if m_path in seen_paths:
                    duplicate_zip_paths.append(m_path)
                seen_paths.add(m_path)

                parts = Path(m_path).parts
                if len(parts) > 1:
                    top_dirs.add(parts[0])

                role = classify_file_role(m_path)
                ext = Path(m_path).suffix.lower() or "[none]"
                role_counts[role] = role_counts.get(role, 0) + 1
                if role == "image":
                    image_ext_counts[ext] = image_ext_counts.get(ext, 0) + 1
                elif role == "annotation":
                    ann_ext_counts[ext] = ann_ext_counts.get(ext, 0) + 1

                if role == "image":
                    buf_limit = cfg.max_member_bytes
                elif role in {"annotation", "metadata"}:
                    buf_limit = cfg.max_annotation_bytes
                else:
                    buf_limit = 0  # video, document, executable, unknown: stream SHA-256 + CRC only

                integ_st, raw_bytes, sha256_hex, actual_bytes, exceeded, stream_reason = (
                    _stream_member_to_eof(zf, info, buffer_limit_bytes=buf_limit)
                )

                insp_st = "not_inspected"
                diag_reason = stream_reason
                extra_meta: dict[str, Any] = {}
                integrity_override = ""

                if integ_st != "verified":
                    if exceeded:
                        insp_st = "skipped_oversized_bytes"
                    else:
                        insp_st = "not_inspected"
                elif exceeded:
                    insp_st = "skipped_oversized_bytes"
                    diag_reason = f"uncompressed_bytes_exceeded:{actual_bytes}>{buf_limit}"
                    if role == "image" and actual_bytes > int(cfg.default_loader_limit_mb * 1024 * 1024):
                        loader_20mb_exceeded += 1
                elif role == "image":
                    assert raw_bytes is not None
                    insp_st, extra_meta, diag_reason = _inspect_image_member(raw_bytes, m_path, cfg)
                    if extra_meta.get("exceeds_default_20mb_loader_limit"):
                        loader_20mb_exceeded += 1
                    if insp_st == "processed":
                        if extra_meta.get("exceeds_default_20mb_loader_limit"):
                            if len(oversized_20mb_members_for_probe) < cfg.probe_oversized_samples_per_archive:
                                oversized_20mb_members_for_probe.append((info, m_path, dict(extra_meta)))
                        elif len(valid_image_members_for_probe) < 50:
                            valid_image_members_for_probe.append((info, m_path, dict(extra_meta)))
                    ex_cat = extra_meta.get("exif_category")
                    if ex_cat:
                        exif_counts[ex_cat] = exif_counts.get(ex_cat, 0) + 1
                elif role in {"annotation", "metadata"}:
                    assert raw_bytes is not None
                    integrity_override, insp_st, extra_meta, diag_reason = _inspect_annotation_or_metadata(
                        raw_bytes, m_path, role, cfg
                    )
                    if integrity_override:
                        integ_st = integrity_override
                elif role == "executable":
                    insp_st = "forbidden_or_untrusted_binary"
                    diag_reason = f"archive_executable:{ext}"
                else:
                    insp_st = "unsupported_format"
                    diag_reason = f"non_inspected_role:{role}"

                raw_bytes = None  # release immediately
                proc_st = _resolve_processing_status(integ_st, insp_st)

                integrity_counts[integ_st] = integrity_counts.get(integ_st, 0) + 1
                inspection_counts[insp_st] = inspection_counts.get(insp_st, 0) + 1
                processing_counts[proc_st] = processing_counts.get(proc_st, 0) + 1

                rec = {
                    "archive_id": archive_id,
                    "family_id": family_id,
                    "member_path": m_path,
                    "compress_size": int(info.compress_size),
                    "declared_file_size": int(info.file_size),
                    "actual_uncompressed_bytes": int(actual_bytes),
                    "file_role": role,
                    "member_integrity_status": integ_st,
                    "inspection_status": insp_st,
                    "processing_status": proc_st,
                    "has_4_corner_coords": bool(extra_meta.get("has_4_corner_coords", False)),
                    "sha256": sha256_hex,
                }
                member_records.append(rec)

                if role == "image" and sha256_hex:
                    hash_records.append(
                        _ImageHashRecord(
                            index=-1,
                            archive_id=archive_id,
                            family_id=family_id,
                            member_path=m_path,
                            sha256=sha256_hex,
                            dhash=extra_meta.get("dhash"),
                            integrity_status=integ_st,
                            group_hint=_group_hint_for_member(archive_id, m_path),
                        )
                    )

                if proc_st not in {"processed", "header_only"}:
                    error_rows.append(
                        {
                            "archive_id": archive_id,
                            "member_path": m_path,
                            "file_role": role,
                            "member_integrity_status": integ_st,
                            "inspection_status": insp_st,
                            "processing_status": proc_st,
                            "diagnostic_reason": diag_reason,
                        }
                    )

                if cfg.progress_interval > 0 and (idx % cfg.progress_interval == 0 or idx == total_members):
                    print(f"  [{archive_id}] {idx}/{total_members} members streamed")

            # Sequential load_image() compatibility probes on deterministic sample
            probe_targets: list[tuple[zipfile.ZipInfo, str, dict[str, Any]]] = []
            if valid_image_members_for_probe:
                n_valid = len(valid_image_members_for_probe)
                picks = sorted(
                    {
                        min(n_valid - 1, round(i * (n_valid - 1) / max(1, cfg.probe_samples_per_archive - 1)))
                        for i in range(min(cfg.probe_samples_per_archive, n_valid))
                    }
                )
                probe_targets.extend(valid_image_members_for_probe[p] for p in picks)
            probe_targets.extend(oversized_20mb_members_for_probe)

            for p_info, p_path, p_meta in probe_targets:
                p_integ, p_bytes, _, _, p_exc, _ = _stream_member_to_eof(
                    zf, p_info, buffer_limit_bytes=cfg.max_member_bytes
                )
                if p_integ == "verified" and p_bytes is not None and not p_exc:
                    probe_res = _run_loader_probe(
                        p_bytes, member_path=p_path, img_info=p_meta, cfg=cfg
                    )
                    probe_res["archive_id"] = archive_id
                    probe_rows.append(probe_res)
                p_bytes = None
                gc.collect()

    except (zipfile.BadZipFile, OSError, EOFError, zlib.error) as exc:
        error_rows.append(
            {
                "archive_id": archive_id,
                "member_path": zip_path.name,
                "file_role": "unknown",
                "member_integrity_status": "not_verified",
                "inspection_status": "not_inspected",
                "processing_status": "corrupt_member",
                "diagnostic_reason": f"archive_open_error:{exc}",
            }
        )
        summary = _build_empty_archive_summary(archive_id, family_id, zip_path, open_error=str(exc))
        return summary, member_records, hash_records, error_rows, probe_rows

    _, pairing_counts = analyze_pairing(archive_id, family_id, member_records)
    sub_status, sub_reason, subsets, archive_cls = identify_subsets_and_classify(
        archive_id, family_id, member_records, pairing_counts
    )

    summary = {
        "archive_id": archive_id,
        "family_id": family_id,
        "zip_relpath": zip_path.name,
        "zip_size_bytes": int(zip_path.stat().st_size),
        "total_members": len(member_records),
        "duplicate_internal_zip_paths": duplicate_zip_paths,
        "top_level_dirs": sorted(top_dirs),
        "file_role_counts": dict(sorted(role_counts.items())),
        "member_integrity_counts": dict(sorted(integrity_counts.items())),
        "inspection_status_counts": dict(sorted(inspection_counts.items())),
        "processing_status_counts": dict(sorted(processing_counts.items())),
        "image_extension_counts": dict(sorted(image_ext_counts.items())),
        "annotation_extension_counts": dict(sorted(ann_ext_counts.items())),
        "exif_orientation_counts": dict(sorted(exif_counts.items())),
        "exceeds_default_20mb_loader_limit_count": loader_20mb_exceeded,
        "loader_probes": probe_rows,
        "pairing_summary": pairing_counts,
        "subset_identification_status": sub_status,
        "subset_fallback_reason": sub_reason,
        "subsets": subsets,
        "archive_classification": archive_cls,
        "open_error": "",
    }
    return summary, member_records, hash_records, error_rows, probe_rows


def _build_empty_archive_summary(
    archive_id: str, family_id: str, zip_path: Path, *, open_error: str
) -> dict[str, Any]:
    return {
        "archive_id": archive_id,
        "family_id": family_id,
        "zip_relpath": zip_path.name,
        "zip_size_bytes": int(zip_path.stat().st_size) if zip_path.exists() else 0,
        "total_members": 0,
        "duplicate_internal_zip_paths": [],
        "top_level_dirs": [],
        "file_role_counts": {},
        "member_integrity_counts": {"not_verified": 1},
        "inspection_status_counts": {"not_inspected": 1},
        "processing_status_counts": {"corrupt_member": 1},
        "image_extension_counts": {},
        "annotation_extension_counts": {},
        "exif_orientation_counts": {},
        "exceeds_default_20mb_loader_limit_count": 0,
        "loader_probes": [],
        "pairing_summary": {
            "exact_unique_pair": 0,
            "duplicate_id_conflict": 0,
            "ambiguous_pair": 0,
            "unmatched_image": 0,
            "unmatched_annotation": 0,
        },
        "subset_identification_status": "archive_level_fallback",
        "subset_fallback_reason": "archive_unreadable_or_missing",
        "subsets": [
            {"subset_id": archive_id, "member_count": 0, "classification": "incompatible_or_no_quad_gt"}
        ],
        "archive_classification": "incompatible_or_no_quad_gt",
        "open_error": open_error,
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown_report(audit_data: dict[str, Any]) -> str:
    """Render deterministic, timestamp-free Markdown summary report."""
    lines: list[str] = [
        "# Phase 11 — Step 2 Read-Only Dataset Archive Audit Report",
        "",
        "**Notice:** This report summarizes structural, EXIF, duplicate, security, and pairing findings from a strict read-only audit of `archives/`. No archives were extracted or modified. Any dataset marked `4_corner_flat_eval` is **candidate geometric evaluation data pending Step 3 visual verification** — not verified ground truth.",
        "",
        "## 1. Pre-Audit vs. Post-Audit `archives/` Integrity Verification",
        "",
    ]
    integ = audit_data["archive_integrity"]
    lines.extend(
        [
            f"- **Integrity Verified:** `{integ['verified']}`",
            f"- **SHA-256 Verified Across All Files:** `{integ['sha256_verified']}`",
            f"- **Pre / Post File Count:** `{integ['pre_file_count']}` / `{integ['post_file_count']}`",
            f"- **Pre / Post Total Bytes:** `{integ['pre_total_bytes']:,}` / `{integ['post_total_bytes']:,}`",
            "",
            "## 2. Per-Archive Inventory & Classification",
            "",
            "| Archive ID | Family | Members | Images (`processed`) | Annotations (`processed`/`header_only`) | EXIF (`1`/`3`/`6`/`8`/other/miss) | `>20 MiB` Images | Subset Status | Classification |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- | :--- |",
        ]
    )

    for ar in audit_data["archives"]:
        rc = ar["file_role_counts"]
        pc = ar["processing_status_counts"]
        ex = ar["exif_orientation_counts"]
        img_total = rc.get("image", 0)
        ann_total = rc.get("annotation", 0)
        exif_str = (
            f"{ex.get('orientation_1', 0)}/"
            f"{ex.get('orientation_3', 0)}/"
            f"{ex.get('orientation_6', 0)}/"
            f"{ex.get('orientation_8', 0)}/"
            f"{sum(v for k, v in ex.items() if k.startswith('other_valid') or k == 'invalid_or_corrupt')}/"
            f"{ex.get('missing_default_1', 0)}"
        )
        sub_st = ar["subset_identification_status"]
        lines.append(
            f"| `{ar['archive_id']}` | `{ar['family_id']}` | {ar['total_members']} | "
            f"{img_total} ({pc.get('processed', 0)} total ok) | {ann_total} | `{exif_str}` | "
            f"{ar['exceeds_default_20mb_loader_limit_count']} | `{sub_st}` | `{ar['archive_classification']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Dataset Family Aggregation",
            "",
            "| Dataset Family | Family Classification | Atomic Subset Classifications Present | Notes |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for fam, info in sorted(audit_data["families"].items()):
        present = ", ".join(f"`{c}`" for c in info["atomic_classifications_present"])
        note = (
            "Candidate 4-corner labels require Step 3 visual verification."
            if "4_corner_flat_eval" in info["atomic_classifications_present"]
            else "Preserved for enhancement stress testing / non-quad evaluation."
        )
        lines.append(f"| `{fam}` | `{info['family_classification']}` | {present} | {note} |")

    dup = audit_data["duplicate_summary"]
    lines.extend(
        [
            "",
            "## 4. Duplicate & Near-Duplicate Summary",
            "",
            f"- **Exact SHA-256 Pairs:** `{dup['exact_sha256_pairs']:,}`",
            f"- **dHash Exact Pairs ($d_H = 0$):** `{dup['dhash_exact_pairs']:,}`",
            f"- **dHash Near-Duplicate Pairs ($1 \\le d_H \\le 5$):** `{dup['dhash_near_pairs']:,}`",
            f"- **Cross-Archive Pairs:** `{dup['cross_archive_pairs']:,}`",
            f"- **Emitted CSV Pair Rows:** `{dup.get('emitted_pairs_count', 0):,}` "
            f"(truncated=`{dup.get('pairs_output_truncated', False)}`)",
            f"- **Candidate Connected Clusters:** `{dup['candidate_clusters_total']:,}` "
            f"(`{dup['fully_verified_clique_clusters']}` fully pairwise-verified cliques, "
            f"`{dup['transitive_candidate_clusters']}` transitive chains)",
            "",
            "## 5. Admission Control, Safety Skips & Compatibility Probes",
            "",
        ]
    )
    for ar in audit_data["archives"]:
        lines.append(f"- **`{ar['archive_id']}`:** processing=`{ar['processing_status_counts']}`"
                     + (f", subset_fallback=`{ar['subset_fallback_reason']}`" if ar["subset_fallback_reason"] else ""))
        for pr in ar["loader_probes"]:
            lines.append(
                f"  - Probe `{pr['member_path']}`: status=`{pr['probe_status']}`, "
                f"20MB=`{pr['default_20mb_outcome']}`, 100MB=`{pr['raised_100mb_outcome']}`"
            )

    lines.extend(
        [
            "",
            "## 6. Generated Output Artifacts",
            "",
            "- `results/dataset_audit_report.md` (tracked)",
            "- `results/metrics/dataset_audit.json` (gitignored)",
            "- `results/metrics/dataset_audit_inventory.csv` (gitignored)",
            "- `results/metrics/dataset_audit_duplicates_pairs.csv` (gitignored)",
            "- `results/metrics/dataset_audit_duplicates_clusters.csv` (gitignored)",
            "- `results/metrics/dataset_audit_pairing.csv` (gitignored)",
            "- `results/metrics/dataset_audit_errors.csv` (gitignored)",
        ]
    )
    return "\n".join(lines) + "\n"


def run_dataset_audit(
    *,
    project_root: Path | None = None,
    archives_specs: tuple[tuple[str, str, str], ...] = DEFAULT_ARCHIVE_SPECS,
    archives_dir: Path | None = None,
    metrics_dir: Path | None = None,
    report_path: Path | None = None,
    config: AuditConfig | None = None,
) -> dict[str, Any]:
    """Execute the complete read-only dataset archive audit and write deterministic outputs."""
    root = project_root or get_project_root()
    eff_archives_dir = archives_dir or (root / "archives")
    eff_results_dir = get_results_dir() if project_root is None else (root / "results")
    eff_metrics_dir = metrics_dir or (eff_results_dir / "metrics")
    eff_report_path = report_path or (eff_results_dir / "dataset_audit_report.md")
    cfg = config or AuditConfig()

    pre_snapshot = snapshot_archives_directory(
        eff_archives_dir, compute_sha256=cfg.verify_archive_sha256
    )

    archive_summaries: list[dict[str, Any]] = []
    all_members_by_family: dict[str, list[dict[str, Any]]] = {}
    all_hash_records: list[_ImageHashRecord] = []
    all_pairing_rows: list[dict[str, Any]] = []
    all_error_rows: list[dict[str, Any]] = []

    for archive_id, family_id, rel_zip in archives_specs:
        zip_path = root / rel_zip
        summary, members, hashes, errors, probes = audit_single_archive(
            archive_id, family_id, zip_path, cfg
        )
        archive_summaries.append(summary)
        all_members_by_family.setdefault(family_id, []).extend(members)
        all_hash_records.extend(hashes)
        all_error_rows.extend(errors)

        p_rows, _ = analyze_pairing(archive_id, family_id, members)
        all_pairing_rows.extend(p_rows)

        for pr in probes:
            if pr["probe_status"] not in {"passed", "passed_with_raised_limit"}:
                all_error_rows.append(
                    {
                        "archive_id": archive_id,
                        "member_path": pr["member_path"],
                        "file_role": "image",
                        "member_integrity_status": "verified",
                        "inspection_status": pr["probe_status"],
                        "processing_status": pr["probe_status"],
                        "diagnostic_reason": pr["reason"],
                    }
                )

    # Cross-ZIP pairing check for multi-part families (e.g. DIR300 part1 + part2)
    for fam_id, fam_members in sorted(all_members_by_family.items()):
        archive_ids_in_fam = {m["archive_id"] for m in fam_members}
        if len(archive_ids_in_fam) > 1:
            fam_pair_rows, fam_pair_counts = analyze_pairing(
                f"{fam_id}_family_combined", fam_id, fam_members
            )
            all_pairing_rows.extend(fam_pair_rows)
            # Re-evaluate family members if cross-ZIP pairing unlocked 4-corner pairs
            if fam_pair_counts.get("exact_unique_pair", 0) > 0:
                for ar in archive_summaries:
                    if ar["family_id"] == fam_id and ar["archive_classification"] == "enhancement_stress_only":
                        has_4c = any(m.get("has_4_corner_coords") for m in fam_members)
                        if has_4c:
                            ar["archive_classification"] = "4_corner_flat_eval"
                            for sub in ar["subsets"]:
                                if sub["image_count"] > 0:
                                    sub["classification"] = "4_corner_flat_eval"

    # Re-index hash records deterministically before duplicate search
    all_hash_records.sort(key=lambda r: (r.archive_id, r.member_path))
    for i, rec in enumerate(all_hash_records):
        rec.index = i

    dup_pairs, dup_clusters, dup_summary = detect_duplicates(all_hash_records, cfg)
    families_summary = aggregate_family_classifications(archive_summaries)

    post_snapshot = snapshot_archives_directory(
        eff_archives_dir, compute_sha256=cfg.verify_archive_sha256
    )
    integrity_comparison = compare_archive_snapshots(pre_snapshot, post_snapshot)

    all_pairing_rows.sort(
        key=lambda r: (r["scope"], r["pair_key"], r["pairing_status"], r["image_member"], r["annotation_member"])
    )
    all_error_rows.sort(
        key=lambda r: (r["archive_id"], r["member_path"], r["processing_status"])
    )

    audit_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "config": dataclasses.asdict(cfg),
        "archive_integrity": integrity_comparison,
        "archives": archive_summaries,
        "families": families_summary,
        "duplicate_summary": dup_summary,
    }

    eff_metrics_dir.mkdir(parents=True, exist_ok=True)
    json_path = eff_metrics_dir / "dataset_audit.json"
    json_path.write_text(json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    inventory_rows = [
        {
            "archive_id": ar["archive_id"],
            "family_id": ar["family_id"],
            "zip_size_bytes": ar["zip_size_bytes"],
            "total_members": ar["total_members"],
            "file_role_counts": json.dumps(ar["file_role_counts"], sort_keys=True),
            "member_integrity_counts": json.dumps(ar["member_integrity_counts"], sort_keys=True),
            "inspection_status_counts": json.dumps(ar["inspection_status_counts"], sort_keys=True),
            "processing_status_counts": json.dumps(ar["processing_status_counts"], sort_keys=True),
            "image_extension_counts": json.dumps(ar["image_extension_counts"], sort_keys=True),
            "annotation_extension_counts": json.dumps(ar["annotation_extension_counts"], sort_keys=True),
            "exif_orientation_counts": json.dumps(ar["exif_orientation_counts"], sort_keys=True),
            "exceeds_default_20mb_loader_limit_count": ar["exceeds_default_20mb_loader_limit_count"],
            "probe_statuses": json.dumps(
                [p["probe_status"] for p in ar["loader_probes"]], sort_keys=False
            ),
            "subset_identification_status": ar["subset_identification_status"],
            "subset_fallback_reason": ar["subset_fallback_reason"],
            "archive_classification": ar["archive_classification"],
            "family_classification": families_summary[ar["family_id"]]["family_classification"],
        }
        for ar in archive_summaries
    ]
    _write_csv(
        eff_metrics_dir / "dataset_audit_inventory.csv",
        list(inventory_rows[0].keys()) if inventory_rows else ["archive_id"],
        inventory_rows,
    )
    _write_csv(
        eff_metrics_dir / "dataset_audit_duplicates_pairs.csv",
        [
            "archive_a",
            "member_a",
            "archive_b",
            "member_b",
            "match_type",
            "hamming_distance",
            "scope",
            "variant_relation",
        ],
        dup_pairs,
    )
    _write_csv(
        eff_metrics_dir / "dataset_audit_duplicates_clusters.csv",
        [
            "cluster_id",
            "member_count",
            "verified_pair_count",
            "total_possible_pairs",
            "max_verified_edge_hamming",
            "max_all_pairs_hamming",
            "cluster_verification_type",
            "is_cross_archive",
            "archives_involved",
            "sample_members",
        ],
        dup_clusters,
    )
    _write_csv(
        eff_metrics_dir / "dataset_audit_pairing.csv",
        [
            "scope",
            "family_id",
            "pair_key",
            "variant",
            "pairing_status",
            "image_member",
            "annotation_member",
        ],
        all_pairing_rows,
    )
    _write_csv(
        eff_metrics_dir / "dataset_audit_errors.csv",
        [
            "archive_id",
            "member_path",
            "file_role",
            "member_integrity_status",
            "inspection_status",
            "processing_status",
            "diagnostic_reason",
        ],
        all_error_rows,
    )

    eff_report_path.parent.mkdir(parents=True, exist_ok=True)
    eff_report_path.write_text(_render_markdown_report(audit_payload), encoding="utf-8")

    return audit_payload


def main() -> int:
    result = run_dataset_audit()
    integ = result["archive_integrity"]
    print("\n=== ARCHIVE AUDIT SUMMARY ===")
    print(f"Integrity verified: {integ['verified']} (SHA-256 verified: {integ['sha256_verified']})")
    if not integ["verified"]:
        print("INTEGRITY DIFFERENCES:", integ["differences"])
        return 1
    for fam, info in sorted(result["families"].items()):
        print(f"Family {fam:15s}: {info['family_classification']}")
    print("Duplicate summary:", result["duplicate_summary"])
    return 0


__all__ = [
    "AuditConfig",
    "DEFAULT_ARCHIVE_SPECS",
    "aggregate_family_classifications",
    "analyze_pairing",
    "audit_single_archive",
    "classify_file_role",
    "compare_archive_snapshots",
    "detect_duplicates",
    "identify_subsets_and_classify",
    "run_dataset_audit",
    "scan_json_complexity",
    "snapshot_archives_directory",
]


if __name__ == "__main__":
    raise SystemExit(main())
