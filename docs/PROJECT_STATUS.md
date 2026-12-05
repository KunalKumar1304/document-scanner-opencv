# Project Status Document

## Project Metadata
- **Project Title:** Document Scanner Application Using Edge Detection and Perspective Transformation
- **Target OS:** Windows 11 (64-bit)
- **Python Version:** 3.13.15 (64-bit, system-wide installation)
- **Authoritative Plan:** `docs/PROJECT_UNDERSTANDING.md`
- **Last Updated:** 2026-12-04

---

## 1. Current Project Status
- **Completed Phases:**
  - **Phase 0 — Project Foundation and Existing Codebase Audit** (Completed & Verified)
- **Current Phase:** **Phase 1 — Architecture and Core Configuration** (**Remediation Implemented & Verified — Awaiting Final User Review/Acceptance**)
- **Next Planned Phase:** **Phase 2 — Image Ingestion and Preprocessing** (**Not Started**; awaiting explicit Phase 1 acceptance and Phase 2 approval)
- **Implementation Scope Note:** Foundation utilities (`src/utils/`), exception hierarchy (`src/utils/exceptions.py`), typed pipeline contracts (`src/utils/types.py`), and schema-validated central configuration (`config.yaml`) are implemented and verified. Core CV algorithms (`preprocessing`, `edge_detection`, `morphology`, `detection`, `transformation`, `enhancement`, `export`, `scanner`) and Streamlit UI (`app/`) remain stub-only for Phases 2–10.

---

## 2. Development Phase Tracker

| Phase | Title | Status |
| :---: | :--- | :--- |
| **Phase 0** | Project Foundation and Existing Codebase Audit | **Completed & Verified** |
| **Phase 1** | Architecture and Core Configuration | **Implemented & Verified** *(Awaiting final user review)* |
| **Phase 2** | Image Ingestion and Preprocessing | Pending *(Not started)* |
| **Phase 3** | Edge Detection and Morphology | Pending |
| **Phase 4** | Document Boundary Detection | Pending |
| **Phase 5** | Candidate Ranking and Confidence Estimation | Pending |
| **Phase 6** | Corner Ordering and Perspective Transformation | Pending |
| **Phase 7** | Image Enhancement | Pending |
| **Phase 8** | Manual Document Adjustment | Pending |
| **Phase 9** | Streamlit Application | Pending |
| **Phase 10** | Export and Document Management | Pending |
| **Phase 11** | Dataset Evaluation and Performance Testing | Pending |
| **Phase 12** | Final Testing, Optimization and Documentation | Pending |

---

## 3. Dependency-Driven Execution Order

```text
Phase 1 -> Phase 2 -> Phase 3 -> Phase 4 -> Phase 5 -> Phase 6 -> Phase 7 -> Phase 10 -> Phase 8 -> Phase 9 -> Phase 11 -> Phase 12
```

- **Roadmap Numbering vs. Execution Sequence:** The phase numbers (`Phase 0` through `Phase 12`) represent the structured project roadmap, whereas the execution sequence reflects technical dependencies. Specifically, **Phase 10 (Export and Document Management)** depends on Phases 6 and 7 and is scheduled before **Phase 8 (Manual Document Adjustment)** and **Phase 9 (Streamlit Application)** so that the Export UI section integrates directly with a verified export backend.

---

## 4. Architecture Overview & Module Implementation State

### Layer Separation & Responsibilities
- **Core Utilities & Contracts (`src/utils/` — Implemented):**
  - `paths.py`: `pathlib.Path`-based project root, `data/`, `logs/`, `config/`, and `results/` resolution without machine-specific paths.
  - `config.py`: YAML loading (`load_config`), dot-path lookup (`get_config_value`), and hardened schema/bounds validation (`validate_config`) enforcing finite numeric values (rejecting `NaN`, `±inf`, and `OverflowError`), required vs. optional nested mapping validation (`_require_dict` / `_optional_dict`), and backward-compatible support for absent optional sections and dict/scalar `morphology.iterations`.
  - `exceptions.py`: Domain exception hierarchy (`ScannerError` base, `ConfigurationError`, `ImageLoadError`, `InvalidImageError`, `DetectionFailedError`, `GeometryError`, `ExportError`).
  - `types.py`: Typed pipeline dataclasses (`ImageMetadata`, `PreprocessedFrame`, `QuadCandidate`, `DetectionResult`, `EnhancementResult`, `PipelineArtifacts`, `ScanResult`). `PreprocessedFrame` coordinate mappers (`map_padded_to_working`, `map_working_to_full_res`, `map_padded_to_full_res`) enforce finite positive scales, finite non-negative padding, finite `(N, 2)` coordinates (preserving valid empty `(0, 2)` arrays after scale/padding validation), `OverflowError`/conversion guards (`GeometryError`), and `full_res_bgr` shape validation when clipping.
  - `logger.py`: Rotating file and console logger initialization with duplicate-handler prevention.
  - `environment.py`: Runtime and dependency diagnostic helper (`inspect_environment`).
- **Core CV Engine (`src/` — Stub `__init__.py` Only; Phases 2–8 & 10):**
  - `preprocessing/`, `edge_detection/`, `morphology/`, `detection/`, `transformation/`, `enhancement/`, `export/`, `scanner/`.
- **Frontend Layer (`app/` — Stub `__init__.py` Only; Phase 9):**
  - `app/components/` and `app/pages/` remain strictly isolated from `src/` CV logic; `src/` has zero static or runtime `streamlit` import side effects (verified in `tests/unit/test_contracts.py` via both source inspection and an isolated clean-interpreter subprocess import test).
- **Research & Dataset Archives (`experiments/`, `results/`, `archives/`):**
  - `experiments/` and `results/` contain `.gitkeep` placeholders pending Phase 11.
  - `archives/` remains strictly read-only and unmodified.

---

## 5. Phase 1 Configuration Structure (`config.yaml`)

All Phase 0 top-level keys (`project`, `logging`, `preprocessing`, `edge_detection`, `morphology`, `detection`, `transformation`, `enhancement`, `application`, `experiments`) are preserved, and `export` has been added:

1. **`preprocessing`**: Longest-edge scaling (`resize_mode: "longest_edge"`, `max_dimension: 1080`, `min_image_dimension: 64`), `exif_auto_orient: true`, reversible border padding (`border_padding_px: 16`, `border_padding_mode: "constant"`), Gaussian blur (`ksize: [5, 5]`), and optional bilateral filter defaults.
2. **`edge_detection`**: Fixed mixed-derivative Sobel bug (`dx: 1, dy: 1` replaced by independent `dx_order: 1`, `dy_order: 1`, `combine_mode: "magnitude"`), plus Canny defaults (`mode: "adaptive_median"`, `sigma: 0.33`, `multi_channel_fusion: true`).
3. **`morphology`**: `kernel_shape: "RECT"`, `kernel_size: [5, 5]`, and per-operation `iterations` mapping (`dilation: 1`, `erosion: 1`, `closing: 2`, `opening: 1`).
4. **`detection`**: Lowered `min_contour_area_ratio: 0.03` for small corner-positioned sheets, multi-$\epsilon$ factors, angular/edge-length bounds, optional `hough_fallback` settings, normalized `scoring.weights` (`edge_support: 0.35`, `rectangularity: 0.25`, `contrast: 0.20`, `angle_orthogonality: 0.10`, `area_prior: 0.10`, summing to `1.0`), `confidence` thresholds (`confident_threshold: 0.60`, `review_threshold: 0.45`), and `manual_default_inset_ratio: 0.10`.
5. **`transformation`**: `output_aspect_ratio: "auto"`, 300 DPI `A4`/`letter` dimensions, `interpolation: "INTER_LINEAR"`, `border_mode: "BORDER_REPLICATE"`.
6. **`enhancement`**: `block_size_mode: "dynamic"` (`block_size_ratio: 0.025`, `min_block_size: 11`, `max_block_size: 101`, fallback `block_size: 11`, `c_constant: 10`), Otsu, CLAHE, brightness/contrast, and shadow correction defaults.
7. **`export`**: `default_format: "pdf"`, PNG (`compression_level: 6`, `optimize: true`), JPEG (`quality: 92`, `subsampling: 0`), and PDF (`page_layout: "auto"`, `fit_mode: "contain"`, `jpeg_quality: 85`, `max_pages: 100`).
   - **`export.dpi` (`300`) vs. `export.pdf.resolution_dpi` (`200`):** `export.dpi` sets single-image PNG/JPEG print metadata DPI (matching 300 DPI A4/Letter dimensions), whereas `export.pdf.resolution_dpi` sets PDF page/rasterization DPI to balance crisp text with compact multi-page PDF file sizes.
8. **`application`**: Preserved host/port/limits and added `".tif"` alongside `".tiff"` in `allowed_extensions`.

---

## 6. Phase 1 Files Created & Modified

- **Created:**
  - `src/utils/exceptions.py`
  - `src/utils/types.py`
  - `tests/unit/test_contracts.py`
- **Modified:**
  - `config.yaml`
  - `src/utils/config.py`
  - `src/utils/__init__.py`
  - `tests/unit/test_config.py`
  - `docs/PROJECT_STATUS.md`

---

## 7. Environment & Verified Dependencies

- **Operating System:** Windows 11 (64-bit) | **Shell:** Windows PowerShell
- **Python Runtime:** System-wide Python `3.13.15` (no virtual environment created)

| Package | Pinned / Reported Version | Purpose |
| :--- | :---: | :--- |
| `opencv-python` (`cv2`) | `5.0.0.93` (runtime `5.0.0`) | Classical filtering, edge detection, contours, perspective transformation |
| `numpy` | `2.2.6` | Matrix operations and coordinate geometry |
| `pillow` (`PIL`) | `12.3.0` | EXIF-aware image I/O, image export, and PDF generation |
| `matplotlib` | `3.11.2` | Visualization, plotting, and experiment figures |
| `streamlit` | `1.64.0` | Web application presentation layer |
| `PyYAML` | `6.0.3` | Centralized YAML configuration parsing |
| `pytest` | `9.2.0` | Automated testing framework |

---

## 8. Phase 1 Verification & Test Results

All checks executed using `python -m pytest` (note: direct `pytest.exe` remains blocked by Windows Application Control):

| Check / Test Suite | Command | Result |
|---|---|---:|
| Config YAML & Path Verification | `python -c "from src.utils.config import load_config; cfg = load_config(validate=True); ..."` | Passed (11 sections validated; `export.dpi=300`, `export.pdf.resolution_dpi=200`) |
| Smoke Tests (Phase 0 Baseline) | `python -m pytest -m smoke` | **21 passed** (`155 deselected`) |
| Unit Tests (Phase 0 + Phase 1) | `python -m pytest -m unit` | **155 passed** (`21 deselected`) |
| Full Test Suite | `python -m pytest` | **176 passed** (0 failed, 0 skipped) |
| Diff Formatting Check | `git diff --check` | Exited `0` |

---

## 9. Important Technical Decisions
1. **Classical Computer Vision Scope:** Neural networks, deep learning, model training, and pretrained detection models are strictly excluded from project scope.
2. **Backward-Compatible Validation:** `load_config()` retains `validate=False` as its default for partial YAML test fixtures while exposing `validate_config()` and `load_config(validate=True)` raising `ConfigurationError(ScannerError, ValueError)`. Optional nested sections preserve defaults when absent while rejecting explicit non-dict values.
3. **Pathlib-Based Path Management:** All path resolution uses `pathlib.Path` relative to the project root (`src/utils/paths.py`) without hardcoded machine-specific paths.
4. **Strict Separation of CV Core and Frontend:** `src/` contains zero static or runtime `streamlit` imports (verified via source scan and an isolated subprocess importing `src` and all `src.*` submodules).
5. **Coordinate-Safe Contracts:** `PreprocessedFrame` stores both the EXIF-corrected full-resolution frame and working/padded scale & padding metadata, enforcing finite/shape/scale/padding validation while preserving valid empty `(0, 2)` arrays.
6. **Archive Preservation:** `archives/` remains strictly read-only and untouched.

---

## 10. Known Limitations & Pending Work
- **Windows Test Runner Policy:** Run tests via `python -m pytest` rather than direct `pytest.exe`.
- **Documentation Sync:** `README.md` still retains the older 11-phase roadmap table from before Phase 0 audit and is left untouched outside Phase 1 scope (scheduled for Phase 12 or explicit update).
- **Unimplemented Functional Modules (Phases 2–10):** `src/preprocessing`, `src/edge_detection`, `src/morphology`, `src/detection`, `src/transformation`, `src/enhancement`, `src/export`, `src/scanner`, and `app/*` remain `__init__.py` stubs until their respective phases.
- **Pending Dataset Investigation (Phase 11):** `UVDoc_final.zip`, `DIR300`, `DocReal.zip`, `original.zip`, and the 50+ self-captured annotated photos remain scheduled for Phase 11.

---

## 11. Next Planned Phase and Authorization
- **Current Phase:** Phase 1 — Architecture and Core Configuration (Remediation implemented & verified; awaiting final user review/acceptance).
- **Next Planned Phase:** **Phase 2 — Image Ingestion and Preprocessing** (Not started).
- **Authorization Status:** Stopped after Phase 1 remediation; awaiting explicit user review and approval before accepting Phase 1 or beginning Phase 2.
