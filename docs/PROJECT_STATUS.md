# Project Status Document

## Project Metadata
- **Project Title:** Document Scanner Application Using Edge Detection and Perspective Transformation
- **Target OS:** Windows 11 (64-bit)
- **Python Version:** 3.13.15 (64-bit, system-wide installation)
- **Authoritative Plan:** `docs/PROJECT_UNDERSTANDING.md`
- **Last Updated:** 2026-12-11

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
  - **Phase 10 — Export and Document Management** *(dependency-ordered before Phase 8 / Phase 9)* (Completed & Verified)
  - **Phase 8 — Manual Document Adjustment** (Completed, Verified, Committed at `712fb48` + post-Phase 8 Sobel/artifact-reset maintenance verified)
  - **Phase 9 — Streamlit Application (Steps 1–7)** (Completed & Verified)
- **Next Planned Phase:** **Phase 11 — Dataset Evaluation and Performance Testing** *(Pending — awaiting explicit user review and authorization)*
- **Implementation Scope Note:** Foundation utilities (`src/utils/`), exception hierarchy (`src/utils/exceptions.py`), typed pipeline contracts (`src/utils/types.py`), schema-validated central configuration (`config.yaml`), EXIF-aware ingestion and preprocessing (`src/preprocessing/`), classical edge detection (`src/edge_detection/`), morphological operations (`src/morphology/`), classical document boundary detection and ranking (`src/detection/`), perspective transformation (`src/transformation/`), classical image enhancement (`src/enhancement/`), image/PDF export + queue management (`src/export/`), headless pipeline orchestration + manual adjustment (`src/scanner/`), and the complete eight-section Streamlit web application (`app/`) are implemented and verified.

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
| **Phase 10** | Export and Document Management | **Completed & Verified** |
| **Phase 8** | Manual Document Adjustment | **Completed & Verified** |
| **Phase 9** | Streamlit Application | **Completed & Verified** |
| **Phase 11** | Dataset Evaluation and Performance Testing | Pending |
| **Phase 12** | Final Testing, Optimization and Documentation | Pending |

---

## 3. Dependency-Driven Execution Order

```text
Phase 1 -> Phase 2 -> Phase 3 -> Phase 4 -> Phase 5 -> Phase 6 -> Phase 7 -> Phase 10 -> Phase 8 -> Phase 9 -> Phase 11 -> Phase 12
```

- **Roadmap Numbering vs. Execution Sequence:** The phase numbers (`Phase 0` through `Phase 12`) represent the structured project roadmap, whereas the execution sequence reflects technical dependencies. Specifically, **Phase 10 (Export and Document Management)** precedes **Phase 8** and **Phase 9** so the Export UI integrates directly with a verified export backend, and **Phase 9** precedes **Phase 11** evaluation benchmarks and **Phase 12** final optimization/documentation.

---

## 4. Architecture Overview & Module Implementation State

### Layer Separation & Responsibilities
- **Core Utilities & Contracts (`src/utils/` — Implemented):**
  - `paths.py`: `pathlib.Path`-based project root, `data/`, `logs/`, `config/`, and `results/` resolution without machine-specific paths.
  - `config.py`: YAML loading (`load_config`), dot-path lookup (`get_config_value`), and hardened schema/bounds validation (`validate_config`) enforcing finite numeric values, required vs. optional nested mapping validation, and backward-compatible support for absent optional sections and dict/scalar `morphology.iterations`.
  - `exceptions.py`: Domain exception hierarchy (`ScannerError` base, `ConfigurationError`, `ImageLoadError`, `InvalidImageError`, `DetectionFailedError`, `GeometryError`, `ExportError`).
  - `types.py`: Typed pipeline dataclasses (`ImageMetadata`, `PreprocessedFrame`, `QuadCandidate`, `DetectionResult`, `EnhancementResult`, `PipelineArtifacts`, `ScanResult`). `PreprocessedFrame` coordinate mappers (`map_padded_to_working`, `map_working_to_full_res`, `map_padded_to_full_res`) enforce finite positive scales, finite non-negative padding, and finite `(N, 2)` coordinates.
  - `logger.py`: Rotating file and console logger initialization with duplicate-handler prevention.
  - `environment.py`: Runtime and dependency diagnostic helper (`inspect_environment`).
- **Image Ingestion & Preprocessing (`src/preprocessing/` — Implemented):**
  - `loader.py`: Safe loading from `Path`, `str`, `bytes`/`bytearray`, or seekable/non-seekable `BinaryIO` via bounded reading, stream cursor restoration, Pillow `DecompressionBomb` protection, single-pass EXIF normalization (tags `1–8`, TIFF `exif_auto_orient=False` suppression), 16-bit/8-bit normalization to `uint8` `BGR`, and `ImageMetadata` population.
  - `transform.py`: Aspect-preserving longest-edge resizing, reversible symmetric border padding (`constant` / `replicate`), grayscale conversion, Gaussian/bilateral smoothing, on-demand `LAB`/`HSV` helpers, and isolated full-res `full_res_bgr` retention.
- **Edge Detection & Morphology (`src/edge_detection/`, `src/morphology/` — Implemented):**
  - `sobel.py`: Independent `Sobel` $G_x$ (`dx=dx_order, dy=0`) and $G_y$ (`dx=0, dy=dy_order`) derivatives in `CV_64F`, L2/L1 magnitude maps, `float32` orientations in $[-\pi, \pi]$, and `PipelineArtifacts` recording.
  - `canny.py`: Fixed, adaptive median (`sigma`), adaptive Otsu, and multi-channel (`Gray + LAB L/a/b + HSV S`) Canny fusion with constant-intensity short-circuiting and `PipelineArtifacts` recording.
  - `operations.py`: `RECT`/`CROSS`/`ELLIPSE` kernel factory, atomic `apply_dilation`/`apply_erosion`/`apply_opening`/`apply_closing`, `apply_morphology_sequence`, and binary `{0, 255}` closing-first `bridge_edge_gaps`.
- **Document Boundary Detection, Scoring & Corner Ordering (`src/detection/` — Phases 4–6 Implemented):**
  - `geometry.py`: Direct binary edge validation, pre-canonicalization order and 4-vertex convex-hull verification (`order_quad_cyclic`, `validate_quad_geometry`), analytical convex polygon IoU deduplication, clipping vs. ambiguous boundary-contact classification, and deterministic structural sorting.
  - `contours.py`: Full-frame contour extraction, multi-$\epsilon$ `approxPolyDP` on raw contours and convex hulls, 5–8-vertex simplification, and structured `rejection_counts` diagnostics.
  - `line_quad.py`: `HoughLinesP` segment extraction, modulo-180° collinear merging, near-90° 2-family clustering, and pairwise outer-line intersection quads.
  - `scoring.py`: Position-invariant five-feature scoring (`edge_support`, `rectangularity`, `contrast_score`, `angle_score`, bounded `area_prior_score`), heuristic confidence tiers (`high >= 0.60`, `intermediate [0.45, 0.60)`, `low < 0.45`), explicit uncertainty flags, and manual inset fallback strictly on zero candidates.
  - `corners.py`: Permutation-invariant cyclic corner ordering, decoupled document orientation policy (`"auto"`, `"portrait"`, `"landscape"`), `"origin"` and `"pixel_center"` working-to-full-res coordinate mapping, and strict `DetectionResult` validation.
- **Perspective Transformation (`src/transformation/` — Phase 6 Implemented):**
  - `geometry.py`: Opposing-edge mean sizing, taper ratio, orientation-aware `auto`/`A4`/`letter` sizing, proportional min/max clamping (`32..8192`), and post-rotation size calculation.
  - `perspective.py`: `float64` RMS Hartley coordinate normalization, 8×9 normalized DLT/SVD homography solver, `cv2.warpPerspective`, lossless `0°/90°/180°/270°` post-warp rotation, and atomic `PipelineArtifacts.warped_raw` updates.
- **Image Enhancement (`src/enhancement/` — Phase 7 Implemented):**
  - `filters.py`: Classical `original`, `grayscale`, `clahe` (LAB `L`-channel color preservation), `adaptive_gaussian` (dynamic resolution-scaled odd `block_size`), `otsu`, and LUT-based `brightness_contrast`.
  - `postprocess.py`: Classical HSV `V`-channel / grayscale `apply_shadow_correction`, polarity-aware connected-component `despeckle_binary`, and unified `enhance_document` orchestrator enforcing valid binary/shadow-mode option rules.
- **Image & PDF Export and Document Management (`src/export/` — Phase 10 Implemented):**
  - `image_export.py`: Unified `ExportSource` extraction, non-mutating BGR->RGB/gray conversion, PNG/JPEG byte & file exports with DPI metadata, and atomic publication (`os.replace` / `os.link` no-clobber).
  - `pdf_export.py`: Pillow single-page and multi-page PDF generation (`auto`, `A4`, `letter` layouts, `contain`/`cover`/`stretch` fit, per-page auto orientation, `max_pages` enforcement, `%PDF-` header check).
  - `manager.py`: Copy-isolated `QueuedPage` and `DocumentExportManager` (`add_page`, `get_page`, `list_pages`, `replace_page`, `rotate_page`, `move_page`, `reorder_pages`, `remove_page`, `clear`, `export_page*`, `export_pdf*`).
- **Headless Scanner Orchestrator & Manual Adjustment (`src/scanner/` — Phase 8 + Maintenance Implemented):**
  - `pipeline.py`: `validate_manual_corners`, `compute_reset_corners`, and `DocumentScannerPipeline` (`prepare`, `detect_document`, `recalculate_from_corners`, `rotate`, `re_enhance`, `reset_corners`, `scan`) with `detect_sobel_edges()` integration, complete downstream artifact clearing on `prepare()` (`clear_sobel` + edge/overlay/timing invalidation), `P0`-preserving CW/CCW `"preserve"` handling, and atomic `PipelineArtifacts` commits.
  - `visualizer.py`: Pure OpenCV/NumPy corner overlays (`render_corner_overlay`), `render_candidate_overlay`, and `render_stage_previews`.
- **Frontend Layer (`app/` — Phase 9 Implemented & Verified):**
  - `app/__init__.py`: Lightweight package marker with zero runtime side effects.
  - `app/state.py`: Centralized `SessionKeys`, config-backed default builders, cached `DocumentScannerPipeline` and persistent `DocumentExportManager` lifecycles, cursor-safe upload fingerprinting, atomic temporary-pipeline upload replacement (preserving previous valid state on upload errors), separate pending vs. applied option tracking, working-space draft corners, two-scope resets (`reset_active_document`, `reset_entire_session`), and `format_scanner_error()`.
  - `app/main.py`: Entry point resolving project root on `sys.path`, validating `config.yaml`, rendering persistent global sidebar status and `Clear Doc` / `Reset All` actions (clearing cached download payloads cleanly), and registering all eight `st.Page` views via `st.navigation()`.
  - `app/components/`:
    - `uploader.py`: Config-driven upload extensions, duplicate-upload skip, reload control, and EXIF/dimension metadata card.
    - `visualizers.py`: Non-mutating BGR/gray display conversion (`to_display_image`), side-by-side comparison, tabbed stage gallery, candidate score breakdown, and `SessionKeys.PAGE_OBJECTS`-verified `render_missing_prerequisite_guard()`.
    - `corner_editor.py`: Working-resolution-only numeric/nudge editing for `P0–P3` source identities, read-only full-res table, live `validate_manual_corners()` feedback, `"preserve"` (`P0 → Output TL`) and auto-ordering support, and `render_corner_overlay()` visualization.
    - `export_controls.py`: Browser-based PNG, JPEG, single-page PDF, and multi-page batch PDF `st.download_button` workflows with explicit `Prepare Download` caching and queue management (zero server-side disk writes).
  - `app/pages/` (8 implemented sections):
    1. `home.py` (**Home**): Active session metrics, workflow summary, supported modes, `inspect_environment()` table, and safe quick-action navigation.
    2. `upload.py` (**Upload Document**): Atomic uploader, `PreprocessedFrame` dimension/scale/padding metrics, working & smoothed previews.
    3. `detection.py` (**Document Detection**): Missing-frame guard, explicit `Detect Document` trigger with Sobel toggle & coordinate mode, diagnostics, and stage gallery.
    4. `scan.py` (**Scan Document**): Explicit `Scan Document` and lossless `90°` rotation controls, manual-override orientation & fallback lock, latest `last_scan_result` comparison, and export handoff.
    5. `enhancement.py` (**Enhancement**): All 7 `VALID_ENHANCEMENT_MODES`, mode-synchronized shadow-correction & despeckle widgets, complete default-options preservation, explicit `Apply Enhancement` via `re_enhance()`, `Reset to Defaults`, before/after comparison, and preserved rotation/manual-corner state.
    6. `manual_adjustment.py` (**Manual Adjustment**): Working-space `P0–P3` corner editor (`recalculate_from_corners()` works directly after upload even when `current_detection is None`), aspect/interpolation/border/coordinate options, invalid-geometry apply guard, `Reset to Auto Corners` / `Reset to 10% Inset`, lossless rotation, and side-by-side preview.
    7. `export.py` (**Export**): Single-page PNG/JPEG/PDF browser downloads, active-scan cache invalidation on `ScanResult` changes, and persistent copy-isolated multi-page PDF batch queue (accessible across uploads and `Clear Doc`).
    8. `evaluation.py` (**Evaluation**): Strictly read-only stage timing table & bar chart, candidate scoring diagnostics, NumPy manual-vs-auto corner displacement, homography quality metrics, effective enhancement parameters, stage visual gallery, and configured threshold summary.
  - **Strict CV/UI Isolation:** `app/` contains zero `cv2` imports (AST-verified across every `.py` file under `app/`), and `src/` contains zero `streamlit` imports (verified in isolated clean subprocesses).
- **Research & Dataset Archives (`experiments/`, `results/`, `archives/`):**
  - `experiments/` and `results/` contain `.gitkeep` placeholders pending Phase 11.
  - `archives/` remains strictly read-only and unmodified.

---

## 5. Phase 1 Configuration Structure (`config.yaml`)

All Phase 0 top-level keys (`project`, `logging`, `preprocessing`, `edge_detection`, `morphology`, `detection`, `transformation`, `enhancement`, `application`, `experiments`) are preserved alongside `export`:

1. **`preprocessing`**: Longest-edge scaling (`resize_mode: "longest_edge"`, `max_dimension: 1080`, `min_image_dimension: 64`), `exif_auto_orient: true`, reversible border padding (`border_padding_px: 16`, `border_padding_mode: "constant"`), Gaussian blur (`ksize: [5, 5]`), and optional bilateral defaults.
2. **`edge_detection`**: Independent Sobel (`dx_order: 1`, `dy_order: 1`, `combine_mode: "magnitude"`) and Canny (`mode: "adaptive_median"`, `sigma: 0.33`, `multi_channel_fusion: true`).
3. **`morphology`**: `kernel_shape: "RECT"`, `kernel_size: [5, 5]`, per-operation `iterations` (`dilation: 1`, `erosion: 1`, `closing: 2`, `opening: 1`).
4. **`detection`**: `min_contour_area_ratio: 0.03`, multi-$\epsilon$ factors, angular/edge bounds, `hough_fallback`, normalized `scoring.weights` (`0.35 / 0.25 / 0.20 / 0.10 / 0.10`), `confidence` thresholds (`confident_threshold: 0.60`, `review_threshold: 0.45`), and `manual_default_inset_ratio: 0.10`.
5. **`transformation`**: `output_aspect_ratio: "auto"`, 300 DPI `A4`/`letter` dimensions, `interpolation: "INTER_LINEAR"`, `border_mode: "BORDER_REPLICATE"`, `min_output_dimension: 32`, `max_output_dimension: 8192`.
6. **`enhancement`**: `block_size_mode: "dynamic"` (`block_size_ratio: 0.025`, `min_block_size: 11`, `max_block_size: 101`, fallback `block_size: 11`, `c_constant: 10`), Otsu, CLAHE, brightness/contrast, and shadow correction defaults.
7. **`export`**: `default_format: "pdf"`, `dpi: 300`, PNG (`compression_level: 6`, `optimize: true`), JPEG (`quality: 92`, `subsampling: 0`), PDF (`page_layout: "auto"`, `resolution_dpi: 200`, `fit_mode: "contain"`, `jpeg_quality: 85`, `max_pages: 100`).
8. **`application`**: `host: "127.0.0.1"`, `port: 8501`, `title: "Document Scanner"`, `max_upload_size_mb: 20`, `allowed_extensions` (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`).

---

## 6. Files Created & Modified Across Completed Phases

### Phases 1–7, 10, & 8
- **Phases 1–7, 10, 8 Core Modules:** All backend files under `src/utils/`, `src/preprocessing/`, `src/edge_detection/`, `src/morphology/`, `src/detection/`, `src/transformation/`, `src/enhancement/`, `src/export/`, and `src/scanner/`, plus `config.yaml` and unit/integration suites `tests/unit/test_*.py` and `tests/integration/test_*_pipeline.py` (`712fb48` and preceding commits).
- **Post-Phase 8 Maintenance Corrections (Verified):**
  - Modified `src/scanner/pipeline.py`: Replaced `compute_sobel_gradients()` with `detect_sobel_edges()` (`SobelResult`, `artifacts` support), added `clear_sobel` handling to `_commit_artifacts()`, and ensured successful `prepare()` invalidates all previous image downstream artifacts (`canny_edges`, `morphology_edges`, `contour_overlay`, `corner_overlay`, `warped_raw`, Sobel maps, obsolete timings).
  - Modified `tests/unit/test_manual_adjustment.py` and `tests/integration/test_scanner_pipeline.py`: Added Sobel regression coverage, artifact clearing checks, and `prepare()` artifact invalidation atomicity tests.

### Phase 9 — Streamlit Application (Steps 1–7)
- **Step 1 — Package & Core State Shell:**
  - Verified/preserved `app/__init__.py`
  - Created `app/state.py`, `app/main.py`, `tests/unit/test_app_state.py`
- **Step 2 — Reusable Components:**
  - Modified `app/components/__init__.py`
  - Created `app/components/uploader.py`, `app/components/visualizers.py`, `app/components/corner_editor.py`, `app/components/export_controls.py`, `tests/unit/test_app_components.py`
- **Step 3 — Sections 1–4 (`Home`, `Upload`, `Detection`, `Scan`):**
  - Created `app/pages/home.py`, `app/pages/upload.py`, `app/pages/detection.py`, `app/pages/scan.py`, `tests/unit/test_app_pages_core.py`
  - Modified `app/pages/__init__.py`, `app/main.py`
- **Step 4 — Section 5 (`Enhancement`):**
  - Created `app/pages/enhancement.py`, `tests/unit/test_app_pages_enhancement.py`
  - Modified `app/pages/__init__.py`, `app/main.py`
- **Step 5 — Sections 6–8 (`Manual Adjustment`, `Export`, `Evaluation`):**
  - Created `app/pages/manual_adjustment.py`, `app/pages/export.py`, `app/pages/evaluation.py`, `tests/unit/test_app_pages_advanced.py`
  - Modified `app/pages/__init__.py`, `app/main.py`
- **Step 6 — Full Integration Testing & Cross-Page Defect Resolution:**
  - Created `tests/integration/test_app_imports.py`, `tests/integration/test_app_end_to_end.py`
  - Modified `app/main.py` (`_clear_cached_export_payloads` on `Clear Doc` / `Reset All`), `app/pages/detection.py`, `app/pages/scan.py`, `app/pages/enhancement.py`, `app/pages/export.py` (complete cross-page single-export cache invalidation and `ScanResult` signature tracking)
- **Step 7 — Documentation & Launch Reconciliation:**
  - Modified `README.md` and `docs/PROJECT_STATUS.md`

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

## 8. Reconciled Verification History & Final Phase 9 Test Results

### Historical Test Progression
- **Phase 8 Initial Completion (`712fb48`):** `432 passed` (`21 smoke`, `392 unit`, `19 integration`).
- **Post-Phase 8 Maintenance + Phase 9 Step 1 Audit:** `457` baseline expanded to **`468 passed`** after Sobel integration/artifact-reset regression tests and Step 1 state tests.
- **Phase 9 Incremental Expansion:** `476 passed` (Step 2) → `480 passed` (Step 3) → `484 passed` (Step 4) → `488 passed` (Step 5) → **`494 passed, 0 failed, 0 skipped`** (Step 6 & Step 7 final verified suite).

### Final Phase 9 Verification Summary (`python -m pytest`)

| Check / Test Suite | Command | Result |
|---|---|---:|
| **Full Suite (Outside Terminal Sandbox)** | `python -m pytest -q` | **494 passed** (`0 failed, 0 skipped`) |
| **Full Suite (Inside Terminal Sandbox)** | `python -m pytest -q` | `492 passed, 2 failed` (`WinError 5` `os.link` restriction only) |
| Smoke Tests | `python -m pytest -m smoke -q` | **21 passed** (`473 deselected`) |
| Unit Tests (Phases 0–10 + Phase 9 App/Pages) | `python -m pytest -m unit -q` | **446 passed** (full pass outside sandbox; `2` `os.link` sandbox denials in `test_export.py`) |
| Integration Tests (CV Pipelines + Streamlit 8-Section E2E) | `python -m pytest -m integration -q` | **27 passed** (`467 deselected`) |
| Phase 9 Targeted Suites (`app` State, Components, Pages & E2E) | `python -m pytest tests/unit/test_app_state.py tests/unit/test_app_components.py tests/unit/test_app_pages_core.py tests/unit/test_app_pages_enhancement.py tests/unit/test_app_pages_advanced.py tests/integration/test_app_imports.py tests/integration/test_app_end_to_end.py -v` | **34 passed** |
| CV/UI Import Isolation Check | `python -c "import sys; import src, src.scanner, src.export; assert 'streamlit' not in sys.modules; print('CV backend isolation verified')"` | **Exited `0`** |
| Headless Streamlit Launch Check (from project root) | `python -m streamlit run app/main.py --server.headless=true --server.address=127.0.0.1 --server.port=8504 --browser.gatherUsageStats=false` | **HTTP `200` on `/_stcore/health` (`'ok'`) & `/`** |
| Diff Formatting Check | `git diff --check` | **Exited `0`** |

*(Note: Direct `pytest.exe` and `streamlit.exe` invocations are blocked by Windows Application Control on this machine; all test and UI runs use `python -m pytest` and `python -m streamlit`. Inside the restricted terminal sandbox, Windows denies `os.link` hard-link creation with `PermissionError: [WinError 5]` in `test_atomic_file_publication_overwrite_and_noclobber` and `test_pdf_export_single_multipage_layouts_and_mixed_orientations`, and Streamlit headless socket binding requires running outside the sandbox.)*

---

## 9. Important Technical Decisions
1. **Classical Computer Vision Scope:** Neural networks, deep learning, model training, and pretrained detection models remain strictly excluded from project scope.
2. **Strict Frontend/Backend Decoupling:** `app/` orchestrates UI, state, and browser downloads (`PNG`, `JPEG`, `single-page PDF`, `multi-page PDF`) with zero `cv2` imports and zero OpenCV algorithms duplicated inside `app/`; `src/` remains completely free of `streamlit`.
3. **Atomic Upload & Explicit Processing Controls:** New uploads prepare into a temporary `DocumentScannerPipeline` before swapping active state (preserving prior valid scans on failure), cursor-safe fingerprinting skips duplicate reruns, and expensive CV operations run only on explicit button clicks while tracking pending vs. applied settings separately.
4. **Cross-Page Cache Consistency & Queue Isolation:** `DocumentExportManager` survives `Clear Doc` and new uploads using copy-isolated `QueuedPage` snapshots, while active single-export download caches track `ScanResult` / `final_image` identities and invalidate cleanly across `Detection`, `Scan`, `Enhancement`, `Manual Adjustment`, `Export`, and sidebar resets.
5. **Working-Resolution Corner Identity Contract:** Manual adjustment operates in working resolution with read-only full-res display, preserving caller `P0–P3` source identity (`P0 → Output TL`) under `"preserve"` and deferring canonical ordering to `validate_manual_corners()`.
6. **Archive Preservation:** `archives/` remains strictly read-only and unmodified.

---

## 10. Known Limitations & Pending Work
- **Windows Executable Policy:** Run tests and UI via `python -m pytest` and `python -m streamlit run app/main.py` rather than `pytest.exe` or `streamlit.exe`.
- **Windows Sandbox Restrictions:** In restricted sandboxed terminal sessions, `CreateHardLinkW` (`os.link`) raises `WinError 5` for the two no-clobber tests in `tests/unit/test_export.py`, and Streamlit server binding/cookie-secret access requires unsandboxed execution. Both pass cleanly outside the sandbox.
- **`AppTest` `st.navigation` Limitation (`streamlit==1.64.0`):** `AppTest._run()` resets `PagesManager.uses_pages_directory = None` on each rerun when `app/pages/` exists alongside `app/main.py`; therefore `test_app_imports.py` verifies direct `AppTest.from_file(app/main.py)` boot and `Home → Section` switching, while `test_app_end_to_end.py` drives `app.main.build_navigation_pages()` and `app.main._render_sidebar_status()` across multi-rerun 8-section flows.
- **Heuristic Scoring Calibration & Benchmarks (Phase 11):** Phase 5 scoring weights and offline dataset benchmarking (`UVDoc_final.zip`, `DIR300`, `DocReal.zip`, `original.zip`, `SmartDoc-QA`, and 50+ self-captured annotated photos in `src/scanner/evaluator.py` + `experiments/`) remain scheduled for Phase 11.
- **Technical Report & Diagrams (Phase 12):** Architecture diagrams, methodology formulas, final optimization, and MCA report assets under `docs/architecture/`, `docs/diagrams/`, `docs/methodology/`, and `docs/report/` remain scheduled for Phase 12.

---

## 11. Next Planned Phase and Authorization
- **Completed Phase:** **Phase 9 — Streamlit Application** (Steps 1–7 Implemented & Verified)
- **Next Planned Phase:** **Phase 11 — Dataset Evaluation and Performance Testing**
- **Authorization Status:** Phase 9 complete; awaiting explicit user review and authorization before committing changes or starting Phase 11.
