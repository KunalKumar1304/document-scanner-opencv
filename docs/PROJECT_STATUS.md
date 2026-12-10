# Project Status Document

## Project Metadata
- **Project Title:** Document Scanner Application Using Edge Detection and Perspective Transformation
- **Target OS:** Windows 11 (64-bit)
- **Python Version:** 3.13.15 (64-bit, system-wide installation)
- **Authoritative Plan:** `docs/PROJECT_UNDERSTANDING.md`
- **Last Updated:** 2026-12-10

---

## 1. Current Project Status
- **Completed Phases:**
  - **Phase 0 — Project Foundation and Existing Codebase Audit** (Completed & Verified)
  - **Phase 1 — Architecture and Core Configuration** (Completed, Verified, Committed at `ffcf5ec`, & Pushed)
  - **Phase 2 — Image Ingestion and Preprocessing** (Completed & Verified)
  - **Phase 3 — Edge Detection and Morphology** (Completed & Verified)
  - **Phase 4 — Document Boundary Detection** (Completed & Verified)
  - **Phase 5 — Candidate Ranking and Confidence Estimation** (Completed & Verified)
  - **Phase 6 — Corner Ordering and Perspective Transformation** (Completed & Verified)
  - **Phase 7 — Image Enhancement** (Completed & Verified)
  - **Phase 8 — Manual Document Adjustment** (Completed & Verified)
  - **Phase 10 — Export and Document Management** *(dependency-ordered before Phase 8 / Phase 9)* (Completed & Verified)
- **Next Planned Phase:** **Phase 9 — Streamlit Application** (**Not Started**; awaiting explicit user review and authorization)
- **Implementation Scope Note:** Foundation utilities (`src/utils/`), exception hierarchy (`src/utils/exceptions.py`), typed pipeline contracts (`src/utils/types.py`), schema-validated central configuration (`config.yaml`), EXIF-aware ingestion and preprocessing (`src/preprocessing/`), classical edge detection (`src/edge_detection/`), morphological operations (`src/morphology/`), classical document boundary detection and ranking (`src/detection/`: `geometry.py`, `contours.py`, `line_quad.py`, `scoring.py`, `corners.py`), perspective transformation (`src/transformation/`: `geometry.py`, `perspective.py`), classical image enhancement (`src/enhancement/`: `filters.py`, `postprocess.py`), image/PDF export + queue management (`src/export/`: `image_export.py`, `pdf_export.py`, `manager.py`), and headless pipeline orchestration + manual adjustment (`src/scanner/`: `pipeline.py`, `visualizer.py`) are implemented and verified. Remaining frontend package (`app/`) remains pending for Phase 9.

---

## 2. Development Phase Tracker

| Phase | Title | Status |
| :---: | :--- | :--- |
| **Phase 0** | Project Foundation and Existing Codebase Audit | **Completed & Verified** |
| **Phase 1** | Architecture and Core Configuration | **Completed & Verified** |
| **Phase 2** | Image Ingestion and Preprocessing | **Completed & Verified** |
| **Phase 3** | Edge Detection and Morphology | **Completed & Verified** |
| **Phase 4** | Document Boundary Detection | **Completed & Verified** |
| **Phase 5** | Candidate Ranking and Confidence Estimation | **Completed & Verified** |
| **Phase 6** | Corner Ordering and Perspective Transformation | **Completed & Verified** |
| **Phase 7** | Image Enhancement | **Completed & Verified** |
| **Phase 8** | Manual Document Adjustment | **Completed & Verified** |
| **Phase 9** | Streamlit Application | Pending |
| **Phase 10** | Export and Document Management | **Completed & Verified** |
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
- **Image Ingestion & Preprocessing (`src/preprocessing/` — Implemented):**
  - `loader.py`: Safe loading from `Path`, `str`, `bytes`/`bytearray`, or seekable/non-seekable `BinaryIO` via partial-read-safe bounded reading (`<= max_bytes + 1`), stream cursor restoration, Pillow `DecompressionBombWarning`/`DecompressionBombError` protection, single-pass EXIF normalization (tags `1–8`, TIFF `exif_auto_orient=False` suppression, and malformed EXIF fallback), deterministic fixed-range 16-bit (`I;16`, `I;16L`, `I;16B`, `[0, 65535]` `I`) and 8-bit (`RGB`, `RGBA`/`LA`/`P` white compositing, `L`, `CMYK`) conversion to `uint8` `BGR`, and `ImageMetadata` population.
  - `transform.py`: Aspect-preserving longest-edge resizing (rejecting `preserve_aspect_ratio=False` with `ConfigurationError`), reversible symmetric border padding (`constant` / `replicate`), grayscale conversion, mutually exclusive Gaussian or bilateral smoothing, on-demand `LAB`/`HSV` conversion helpers, strict `PreprocessedFrame` input/metadata validation, and isolated owned read-only `full_res_bgr` retention.
- **Edge Detection (`src/edge_detection/` — Implemented):**
  - `sobel.py`: Independent `Sobel` $G_x$ (`dx=dx_order, dy=0`) and $G_y$ (`dx=0, dy=dy_order`) derivatives in `CV_64F`, Euclidean L2 (`magnitude`) and weighted L1 (`weighted`) magnitude maps, `float32` orientation maps in $[-\pi, \pi]$, OpenCV 5.0.0 derivative-order/ksize validation (`<= 2` for `ksize=1`, `< ksize` for `ksize >= 3`), and `PipelineArtifacts` recording.
  - `canny.py`: Fixed, adaptive median (`sigma`), adaptive Otsu, and multi-channel (`Gray + LAB L/a/b + HSV S`) Canny fusion following the deterministic `mode` × `multi_channel_fusion` decision table, constant-intensity short-circuiting, strict `0 <= low < high <= 255` threshold separation guards, and `PipelineArtifacts` recording.
- **Morphology (`src/morphology/` — Implemented):**
  - `operations.py`: `RECT`/`CROSS`/`ELLIPSE` structuring element factory (`[height, width]` config convention mapped to OpenCV `(width, height)`), atomic `apply_dilation`/`apply_erosion`/`apply_opening`/`apply_closing` supporting both `{0, 255}` binary and `[0, 255]` grayscale `uint8` images, 3-tier iteration precedence (explicit arg > dict/scalar config > built-in defaults), `apply_morphology_sequence`, and strict binary `{0, 255}` closing-first `bridge_edge_gaps` with `PipelineArtifacts` recording.
- **Document Boundary Detection, Scoring & Corner Ordering (`src/detection/` — Phases 4–6 Implemented):**
  - `geometry.py`: Direct public-contract validation (`validate_binary_edge_map`), pre-canonicalization order and 4-vertex convex-hull verification (`order_quad_cyclic`, `validate_quad_geometry`), `compute_interior_angles_deg`, `clone_candidate`, positive clipping-evidence vs. ambiguous boundary-contact classification, cyclic corner alignment + analytical convex polygon IoU + relative-area-difference deduplication (`deduplicate_candidates`), and deterministic structural ordering (`sort_candidates_deterministically`).
  - `contours.py`: Full-frame contour extraction (`RETR_LIST`/`RETR_EXTERNAL`), multi-$\epsilon$ `approxPolyDP` on raw contours and convex hulls, geometry-aware 5–8-vertex simplification (`simplify_polygon_to_quad`), structured `rejection_counts` diagnostics (`CandidateDetectionResult`), and `detect_quad_candidates` orchestrator.
  - `line_quad.py`: `HoughLinesP` segment extraction (`detect_hough_segments`), modulo-180° double-angle collinear merging, configurable near-90° 2-family clustering with deterministic tie-breaking (`cluster_dominant_lines`), and pairwise outer-line intersection quad recovery (`detect_hough_quad_candidates`).
  - `scoring.py`: Position-invariant five-feature scoring (`edge_support` with boundary-coincident vs. unavailable vs. weak/missing edge classification, `rectangularity`, normal-strip `contrast_score`, `angle_score`, and bounded `area_prior_score` eliminating largest-contour bias), config-driven weighted ranking (`score_candidate`, `rank_candidates`), heuristic confidence estimation (`estimate_confidence`) across three tiers (`high >= 0.60`, `intermediate [0.45, 0.60)`, `low < 0.45`), explicit uncertainty flags (`confirmed_clipping`, `ambiguous_boundary_contact`, `low_margin_over_distinct_competitor`, `missing_contrast_evidence`), manual inset fallback (`build_manual_inset_quad`) strictly on zero candidates, and `rank_and_select_document` / `detect_document` orchestrators.
  - `corners.py`: Permutation-invariant cyclic corner ordering wrapping `order_quad_cyclic` (`order_corners_cyclic`), decoupled document orientation policy (`assign_document_orientation` supporting `"auto"`, `"portrait"`, and `"landscape"`), explicit `"origin"` and `"pixel_center"` working-to-full-resolution coordinate mapping (`map_working_corners_to_full_res`), and strict `DetectionResult` state/fallback validation (`resolve_full_res_corners`).
- **Perspective Transformation (`src/transformation/` — Phase 6 Implemented):**
  - `geometry.py`: Opposing-edge representative mean sizing, per-pair taper ratio (`compute_opposing_edge_taper_ratio`), orientation-aware `auto`/`A4`/`letter` sizing, proportional min/max dimension clamping (`32..8192`), and post-rotation size calculation (`analyze_output_dimensions`, `compute_output_dimensions`).
  - `perspective.py`: Full `float64` RMS-based Hartley-style coordinate normalization (`RMS radius = sqrt(2)`), 8×9 normalized DLT/SVD homography solver with rank/condition/denominator checks in normalized space, `float64` denormalization, `cv2.warpPerspective` execution, lossless `0°/90°/180°/270°` post-warp rotation, atomic `PipelineArtifacts.warped_raw` updates, and strict fallback-state enforcement (`warp_perspective`, `warp_from_detection`).
- **Image Enhancement (`src/enhancement/` — Phase 7 Implemented):**
  - `filters.py`: Classical tonal, contrast, and thresholding filters (`apply_original`, `apply_grayscale`, `apply_clahe` with CIE LAB `L`-channel color preservation and tiny-tile clamping, `apply_adaptive_gaussian` with resolution-scaled odd `compute_adaptive_block_size` and `BORDER_REPLICATE` oversized-block safety, `apply_otsu_threshold`, and LUT-based `apply_brightness_contrast`), strict `{0, 255}` binary invariants, and full effective `EnhancementResult.parameters` recording.
  - `postprocess.py`: Classical HSV `V`-channel / grayscale background illumination estimation (morphological dilation + `uint8` median blur) and guarded division (`apply_shadow_correction`), polarity-aware connected-component `despeckle_binary` supporting `THRESH_BINARY` and `THRESH_BINARY_INV`, and the unified `enhance_document` orchestrator accepting `np.ndarray` or `TransformationResult` with composable shadow correction and atomic `PipelineArtifacts.stage_timings_ms["enhancement"]` updates.
- **Image & PDF Export and Document Management (`src/export/` — Phase 10 Implemented):**
  - `image_export.py`: Unified `ExportSource` (`np.ndarray`, `TransformationResult`, `EnhancementResult`, `ScanResult`) extraction, non-mutating BGR->RGB / grayscale conversion, explicit/inferred format resolution defaulting to PNG (independent of `export.default_format='pdf'`), `.jpg` auto-generation while preserving explicit `.jpeg` paths, PNG/JPEG DPI metadata encoding (`export_image_bytes`, `export_image`, `export_png`, `export_jpeg`), and atomic file publication (`os.replace` for `overwrite=True`, strict `os.link` no-clobber for `overwrite=False` without `O_EXCL` fallback) with `PipelineArtifacts.stage_timings_ms["export"]` atomic recording.
  - `pdf_export.py`: Pillow single-page and multi-page PDF generation (`export_pdf_bytes`, `export_pdf`) supporting `auto` (native aspect), `A4`, and `letter` layouts at `resolution_dpi`, `contain`/`cover`/`stretch` fit modes, per-page portrait/landscape orientation matching (`page_orientation="auto"`), `max_pages` enforcement, `%PDF-` validation, and atomic publication.
  - `manager.py`: Copy-isolated `QueuedPage` and `DocumentExportManager` (`add_page`, `get_page`, `list_pages`, `replace_page`, `rotate_page` reusing `rotate_warped_image`, `move_page`, `reorder_pages`, `remove_page`, `clear`, `export_page`, `export_page_bytes`, `export_pdf`, `export_pdf_bytes`).
- **Headless Scanner Orchestrator & Manual Adjustment (`src/scanner/` — Phase 8 Implemented):**
  - `pipeline.py`: Canonical working-space four-corner validation (`validate_manual_corners`, `ManualValidationResult`) with separate uniform/anisotropic threshold scaling (`s_lin`, `s_area`), Phase 6 full-res homography safety-floor enforcement, `P0`-preserving CW/CCW handling (`orientation_policy="preserve"`), crossed-corner rejection with opt-in `auto_reorder=True`, reset helpers (`compute_reset_corners`), and `DocumentScannerPipeline` (`prepare`, `detect_document`, `recalculate_from_corners`, `rotate`, `re_enhance`, `reset_corners`, `scan`) caching `PreprocessedFrame`, `_initial_detection` (preserving automatic confidence metrics), unrotated `_base_transformation`, and rotated `_last_transformation` with atomic `PipelineArtifacts` updates.
  - `visualizer.py`: Pure OpenCV/NumPy corner overlays (`render_corner_overlay` with numbered `1: TL..4: BL` markers and border-clamped labels), `render_candidate_overlay`, and `render_stage_previews` for `PipelineArtifacts`.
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
5. **`transformation`**: `output_aspect_ratio: "auto"`, 300 DPI `A4`/`letter` dimensions, `interpolation: "INTER_LINEAR"`, `border_mode: "BORDER_REPLICATE"`, `min_output_dimension: 32`, `max_output_dimension: 8192`.
6. **`enhancement`**: `block_size_mode: "dynamic"` (`block_size_ratio: 0.025`, `min_block_size: 11`, `max_block_size: 101`, fallback `block_size: 11`, `c_constant: 10`), Otsu, CLAHE, brightness/contrast, and shadow correction defaults.
7. **`export`**: `default_format: "pdf"`, PNG (`compression_level: 6`, `optimize: true`), JPEG (`quality: 92`, `subsampling: 0`), and PDF (`page_layout: "auto"`, `fit_mode: "contain"`, `jpeg_quality: 85`, `max_pages: 100`).
   - **`export.dpi` (`300`) vs. `export.pdf.resolution_dpi` (`200`):** `export.dpi` sets single-image PNG/JPEG print metadata DPI (matching 300 DPI A4/Letter dimensions), whereas `export.pdf.resolution_dpi` sets PDF page/rasterization DPI to balance crisp text with compact multi-page PDF file sizes.
8. **`application`**: Preserved host/port/limits and added `".tif"` alongside `".tiff"` in `allowed_extensions`.

---

## 6. Phase 1 & Phase 2 Files Created & Modified

### Phase 1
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

### Phase 2
- **Created:**
  - `src/preprocessing/loader.py`
  - `src/preprocessing/transform.py`
  - `tests/unit/test_preprocessing.py`
- **Modified:**
  - `src/preprocessing/__init__.py`
  - `docs/PROJECT_STATUS.md`

### Phase 3
- **Created:**
  - `src/edge_detection/sobel.py`
  - `src/edge_detection/canny.py`
  - `src/morphology/operations.py`
  - `tests/unit/test_edge_detection.py`
  - `tests/unit/test_morphology.py`
  - `tests/integration/test_edge_morphology_pipeline.py`
- **Modified:**
  - `src/edge_detection/__init__.py`
  - `src/morphology/__init__.py`
  - `docs/PROJECT_STATUS.md`

### Phase 4
- **Created:**
  - `src/detection/geometry.py`
  - `src/detection/contours.py`
  - `src/detection/line_quad.py`
  - `tests/unit/test_detection_candidates.py`
  - `tests/integration/test_detection_pipeline.py`
- **Modified:**
  - `src/detection/__init__.py`
  - `docs/PROJECT_STATUS.md`

### Phase 5
- **Created:**
  - `src/detection/scoring.py`
  - `tests/unit/test_scoring.py`
- **Modified:**
  - `config.yaml`
  - `src/utils/config.py`
  - `src/detection/geometry.py`
  - `src/detection/__init__.py`
  - `tests/unit/test_config.py`
  - `tests/integration/test_detection_pipeline.py`
  - `docs/PROJECT_STATUS.md`

### Phase 6
- **Created:**
  - `src/detection/corners.py`
  - `src/transformation/geometry.py`
  - `src/transformation/perspective.py`
  - `tests/unit/test_corners.py`
  - `tests/unit/test_transformation.py`
  - `tests/integration/test_transformation_pipeline.py`
- **Modified:**
  - `config.yaml`
  - `src/utils/config.py`
  - `src/detection/__init__.py`
  - `src/transformation/__init__.py`
  - `tests/unit/test_config.py`
  - `docs/PROJECT_STATUS.md`

### Phase 7
- **Created:**
  - `src/enhancement/filters.py`
  - `src/enhancement/postprocess.py`
  - `tests/unit/test_enhancement.py`
  - `tests/integration/test_enhancement_pipeline.py`
- **Modified:**
  - `src/utils/config.py`
  - `src/enhancement/__init__.py`
  - `tests/unit/test_config.py`
  - `docs/PROJECT_STATUS.md`

### Phase 8
- **Created:**
  - `src/scanner/pipeline.py`
  - `src/scanner/visualizer.py`
  - `tests/unit/test_manual_adjustment.py`
  - `tests/integration/test_scanner_pipeline.py`
- **Modified:**
  - `src/scanner/__init__.py`
  - `docs/PROJECT_STATUS.md`

### Phase 10
- **Created:**
  - `src/export/image_export.py`
  - `src/export/pdf_export.py`
  - `src/export/manager.py`
  - `tests/unit/test_export.py`
  - `tests/integration/test_export_pipeline.py`
- **Modified:**
  - `src/export/__init__.py`
  - `src/utils/config.py`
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

## 8. Phase 8 Verification & Test Results

All checks executed using `python -m pytest` (note: direct `pytest.exe` remains blocked by Windows Application Control; full NTFS hard-link `os.link` tests in `test_export.py` executed outside the terminal sandbox because the Windows sandbox denies `CreateHardLinkW` with `WinError 5`):

| Check / Test Suite | Command | Result |
|---|---|---:|
| Manual Adjustment & Pipeline Integration (Phase 8) | `python -m pytest tests/unit/test_manual_adjustment.py tests/integration/test_scanner_pipeline.py` | **28 passed** |
| Smoke Tests (Baseline) | `python -m pytest -m smoke` | **21 passed** (`411 deselected`) |
| Unit Tests (Phases 0–8, 10) | `python -m pytest -m unit` | **392 passed** (`40 deselected`) |
| Integration Tests (Phases 3–8, 10) | `python -m pytest -m integration` | **19 passed** (`413 deselected`) |
| Full Test Suite | `python -m pytest` | **432 passed** (0 failed, 0 skipped) |
| CV/UI Import Isolation Check | `python -c "import sys; import src, src.scanner, src.export; assert 'streamlit' not in sys.modules"` | Exited `0` |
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
- **Unimplemented Functional Modules (Phase 9):** `app/*` remains pending until Phase 9.
- **Heuristic Scoring Calibration:** Phase 5 scoring weights and confidence penalties represent deterministic heuristic defaults; empirical calibration against real project datasets and 50+ personal photos is scheduled for Phase 11.
- **OpenCV Downscaling Raster Offset:** Analytical `PreprocessedFrame` coordinate round-trips achieve `< 1e-9 px` error, whereas `cv2.resize(..., INTER_AREA)` pixel-center sampling introduces a systematic `0.5 * (1 / scale - 1)` full-resolution pixel offset (`~1.35 px` per axis when resizing `4000 px` to `1080 px`). Phase 6 preserves `PreprocessedFrame.map_working_to_full_res` (`"origin"` default in `warp_from_detection`) while exposing explicit `"pixel_center"` mapping in `src/detection/corners.py` for empirical Phase 11 evaluation.
- **Pending Dataset Investigation (Phase 11):** `UVDoc_final.zip`, `DIR300`, `DocReal.zip`, `original.zip`, and the 50+ self-captured annotated photos remain scheduled for Phase 11.

---

## 11. Next Planned Phase and Authorization
- **Completed Phase:** Phase 8 — Manual Document Adjustment (Implemented & Verified).
- **Next Planned Phase:** **Phase 9 — Streamlit Application** (Not started).
- **Authorization Status:** Stopped after Phase 8 verification; awaiting explicit user review and approval before beginning Phase 9 or committing changes.
