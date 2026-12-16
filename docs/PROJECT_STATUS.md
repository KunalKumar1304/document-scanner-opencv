# Project Status Document

## Project Metadata
- **Project Title:** Document Scanner Application Using Edge Detection and Perspective Transformation
- **Target OS:** Windows 11 (64-bit)
- **Python Version:** 3.13.15 (64-bit, system-wide installation)
- **Authoritative Plan:** `docs/PROJECT_UNDERSTANDING.md`
- **Last Updated:** 2026-12-16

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
  - **Phase 11 — Dataset Evaluation and Performance Testing (Exp1–Exp6)** (Completed & Verified; Exp6 accepted with documented caveats)
- **Next Planned Phase:** **Phase 12 — Final Testing, Optimization and Documentation** *(Pending — awaiting explicit user review and authorization)*
- **Implementation Scope Note:** Foundation utilities (`src/utils/`), exception hierarchy (`src/utils/exceptions.py`), typed pipeline contracts (`src/utils/types.py`), schema-validated central configuration (`config.yaml`), EXIF-aware ingestion and preprocessing (`src/preprocessing/`), classical edge detection (`src/edge_detection/`), morphological operations (`src/morphology/`), classical document boundary detection and ranking (`src/detection/`), perspective transformation (`src/transformation/`), classical image enhancement (`src/enhancement/`), image/PDF export + queue management (`src/export/`), headless pipeline orchestration, manual adjustment, and evaluation metrics (`src/scanner/`), the complete eight-section Streamlit web application (`app/`), and the Phase 11 evaluation harness (`experiments/exp1..exp6/` on the frozen `60`-image personal dataset) are implemented and verified. Production scoring weights in `config.yaml` remain unchanged.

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
| **Phase 11** | Dataset Evaluation and Performance Testing | **Completed & Verified** |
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
- **Headless Scanner Orchestrator, Manual Adjustment & Evaluation (`src/scanner/` — Phases 8 & 11 Implemented):**
  - `pipeline.py`: `validate_manual_corners`, `compute_reset_corners`, and `DocumentScannerPipeline` (`prepare`, `detect_document`, `recalculate_from_corners`, `rotate`, `re_enhance`, `reset_corners`, `scan`) with `detect_sobel_edges()` integration, complete downstream artifact clearing on `prepare()`, `P0`-preserving CW/CCW `"preserve"` handling, and atomic `PipelineArtifacts` commits.
  - `visualizer.py`: Pure OpenCV/NumPy corner overlays (`render_corner_overlay`), `render_candidate_overlay`, and `render_stage_previews`.
  - `evaluator.py`: Strict polygon IoU, corner localization (`MCE`/`NMCE`), standard/clipped segregation, subgroup aggregation, confidence calibration/ECE, and frozen dataset manifest verification (`_verify_frozen_manifest`).
- **Frontend Layer (`app/` — Phase 9 Implemented & Verified):**
  - `app/__init__.py`, `app/state.py`, `app/main.py`, `app/components/` (`uploader.py`, `visualizers.py`, `corner_editor.py`, `export_controls.py`), and all eight sections in `app/pages/` (`home.py`, `upload.py`, `detection.py`, `scan.py`, `enhancement.py`, `manual_adjustment.py`, `export.py`, `evaluation.py`) with strict zero-`cv2` / zero-`streamlit` cross-layer isolation.
- **Evaluation Harness, Frozen Dataset & Read-Only Archives (`experiments/`, `data/`, `results/`, `archives/` — Phase 11 Completed):**
  - `archives/`: Strictly read-only (`27` files, `52,313,466,152` bytes verified unchanged before and after Phase 11 audit and Exp1–Exp6 runs).
  - `data/`: Frozen personal dataset `personal_smartphone_documents` v`1.0.0` (`60` real photos: `56` standard 4-corner + `4` clipped multi-vertex, verified `60/60` against `results/metrics/personal_dataset_manifest.json`).
  - `experiments/`: Read-only dataset audit (`audit_datasets.py`), external annotation verifier (`verify_external_annotations.py`), annotation/freeze scripts (`annotate_personal_dataset.py`, `freeze_personal_dataset.py`), baseline evaluator (`evaluate_dataset.py`), and `Exp1–Exp6` ablation scripts (`exp1_edge_detection/run_exp1.py` .. `exp6_detection_evaluation/run_exp6.py`) configured under `experiments/configs/`.
  - `results/`: Phase 11 audit/freeze/external verification reports and `Exp1–Exp6` CSV/JSON metrics, plots, and comparison visuals (`docs/PHASE_11_FINAL_REPORT.md` summarizes all verified findings).

---

## 5. Phase 1 Configuration Structure (`config.yaml`)

All Phase 0 top-level keys (`project`, `logging`, `preprocessing`, `edge_detection`, `morphology`, `detection`, `transformation`, `enhancement`, `application`, `experiments`) are preserved alongside `export`, with production detection weights kept unchanged after Phase 11 (`edge_support: 0.35`, `rectangularity: 0.25`, `contrast: 0.20`, `angle_orthogonality: 0.10`, `area_prior: 0.10`).

---

## 6. Files Created & Modified Across Completed Phases

### Phases 1–10 (Summary)
- Core CV engine (`src/*`), configuration (`config.yaml`), Streamlit app (`app/*`), unit/integration suites (`tests/unit/test_*.py`, `tests/integration/test_*`), `README.md`, and `docs/PROJECT_STATUS.md`.

### Phase 11 — Dataset Evaluation & Ablation Benchmarks (Completed)
- **Backend Evaluation:** Created `src/scanner/evaluator.py` (`tests/unit/test_evaluator.py`).
- **Dataset Governance & Audits:**
  - Created `data/README.md`, `data/ANNOTATION_SCHEMA.md`, `experiments/audit_datasets.py`, `experiments/verify_external_annotations.py`, `experiments/annotate_personal_dataset.py`, `experiments/freeze_personal_dataset.py`, `experiments/evaluate_dataset.py`
  - Created `results/dataset_audit_report.md`, `results/external_annotation_verification_report.md` (and gitignored manifests/CSV/JSON artifacts under `results/metrics/`)
  - Created `tests/unit/test_dataset_audit.py`, `tests/unit/test_external_annotation_verification.py`, `tests/unit/test_personal_dataset_annotation.py`, `tests/unit/test_personal_dataset_freeze.py`
- **Ablation & Weight-Tuning Experiments (`Exp1–Exp6`):**
  - Created `experiments/configs/evaluation_config.yaml` and `exp1_edge_detection.yaml` .. `exp6_detection_evaluation.yaml`
  - Created `experiments/exp1_edge_detection/run_exp1.py` .. `experiments/exp6_detection_evaluation/run_exp6.py`
  - Created `tests/unit/test_exp1_edge_detection.py` .. `tests/unit/test_exp6_detection_weights.py` and `tests/integration/test_exp1_integration.py` .. `tests/integration/test_exp6_integration.py`
- **Phase 11 Closure Documentation:**
  - Created `docs/PHASE_11_FINAL_REPORT.md`
  - Updated `docs/PROJECT_STATUS.md` and added concise Phase 11 closure status notes in `docs/PROJECT_UNDERSTANDING.md`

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

## 8. Reconciled Verification History & Final Phase 11 Verification Results

### Historical Test Progression
- **Phase 8 Initial Completion (`712fb48`):** `432 passed` (`21 smoke`, `392 unit`, `19 integration`).
- **Post-Phase 8 Maintenance + Phase 9 Step 1 Audit:** `457` baseline expanded to `468 passed`.
- **Phase 9 Final Completion (Steps 1–7):** `494 passed` (`21 smoke`, `446 unit`, `27 integration`).
- **Phase 11 Closure (Evaluator, Dataset Audits, Freeze, Exp1–Exp6 Unit & Integration Suites):** **`608 passed, 0 failed, 0 skipped`** (`21 smoke`, `484 unit`, `39 integration`, including parametrized expansions).

### Final Phase 11 Verification Summary

| Check / Suite | Command / Target | Actual Result |
|---|---|---:|
| **Full Regression Suite** | `python -m pytest -q` | **608 passed** in `119.20s` (`0 failed, 0 skipped`) |
| Exp6 Real Benchmark | `python experiments/exp6_detection_evaluation/run_exp6.py` | **Completed in `97.0 s`** (`parity_ok: true` across all 4 cached-vs-live arms; strict finite JSON verified) |
| Personal Dataset Manifest | `results/metrics/personal_dataset_manifest.json` (`60` photos: `56` standard, `4` clipped) | **Verified `60/60`** (`errors=[]`, SHA-256 `6a3660656ef5182da6b060688e33f2ce6ef411aaadd510a1a172f4d82dbaa617`) |
| Archive Integrity | `archives/` (`27` files) | **Unchanged** (pre/post file counts and byte sizes match) |
| Exp1–Exp5 Invariance | Pre/post SHA-256 & byte comparison across `441` Exp1–Exp5 artifacts | **Unchanged** (`441/441` identical) |
| Production Isolation & Diff Check | `git diff --check` and tracked diff review | **Passed** (zero `src/`, `app/`, or `config.yaml` edits) |

---

## 9. Important Technical Decisions & Phase 11 Policy Rulings
1. **Classical Computer Vision Scope:** Neural networks, deep learning, model training, and pretrained detection models remain strictly excluded.
2. **Production Scoring Weights Retained Unchanged:** Although Exp6 found modest in-sample/descriptive gains for re-weighted simplex vectors (`0.8713` vs `0.8534` OOF IoU on `exp3_otsu_k3`; `0.8565` vs `0.8560` OOF IoU on `pre_clahe_otsu_k3`), **consensus CV weights are NOT approved for production** because `Acc@0.85` differences were statistically non-significant ($p = 1.0$, $N=56$ grouped images) and re-weighting did not close cluttered-scene or clipped-document failures. `config.yaml` production weights (`0.35 / 0.25 / 0.20 / 0.10 / 0.10`) remain untouched.
3. **Frozen Personal Dataset Policy:** `personal_smartphone_documents` v`1.0.0` remains immutable (`60` images: `56` standard + `4` clipped); any future addition requires a dataset version increment.
4. **Archive Preservation:** `archives/` remains strictly read-only (`27` files untouched).

---

## 10. Known Limitations & Pending Work
- **Clipped-Document Detection & Manual Review Flagging (Unresolved):** Across all 5 Exp6 verification arms, `4` clipped photos recorded `det_is_clipped = 0/4`, and `1–2/4` clipped samples passed automatic confidence thresholds without setting `needs_manual_review = True`. Severely clipped documents remain dependent on fallback failures or explicit user inspection until Phase 12 remediation.
- **Cluttered-Background Oracle Ceiling:** In `exp3_otsu_k3` (`n=12` cluttered samples), production weights achieved `0.4407` IoU vs. `0.7412` oracle best candidate IoU (`Acc@0.85 = 0.0` on cluttered OOF), showing candidate-generation/feature limits beyond linear weight tuning.
- **Windows Executable Policy:** Run tests and UI via `python -m pytest` and `python -m streamlit run app/main.py` rather than `pytest.exe` or `streamlit.exe` (blocked by Windows Application Control).
- **Phase 12 Pending Scope:** Final runtime optimization, clipped-boundary safety improvements (if authorized), architecture/methodology diagrams under `docs/architecture/`, `docs/diagrams/`, `docs/methodology/`, `docs/report/`, and final `README.md` / submission packaging.

---

## 11. Next Planned Phase and Authorization
- **Completed Phase:** **Phase 11 — Dataset Evaluation and Performance Testing (`Exp1–Exp6`)** (Completed & Verified; Exp6 accepted with documented caveats)
- **Next Planned Phase:** **Phase 12 — Final Testing, Optimization and Documentation**
- **Authorization Status:** Stopped after Phase 11 closure and integrity verification; awaiting explicit user review before committing/pushing changes or starting Phase 12.
