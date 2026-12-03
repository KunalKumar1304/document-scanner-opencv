# Project Status Document

## Project Metadata
- **Project Title:** Document Scanner Application Using Edge Detection and Perspective Transformation
- **Target OS:** Windows 11 (64-bit)
- **Python Version:** 3.13.15 (64-bit, system-wide installation)
- **Authoritative Plan:** `docs/PROJECT_UNDERSTANDING.md`
- **Last Updated:** 2026-12-03

---

## 1. Current Project Status
- **Completed Phase:** **Phase 0 — Project Foundation and Existing Codebase Audit** (Completed & Verified)
- **Next Planned Phase:** **Phase 1 — Architecture and Core Configuration**
- **Phase 1 Implementation Status:** **Not Started** (Awaiting explicit user approval before modifying source code or `config.yaml`)
- **Implementation Scope Note:** Core foundation utilities (`src/utils/`) and the Phase 0 test baseline are complete. Document detection, perspective transformation, image enhancement, manual adjustment, Streamlit UI, and image/PDF export are **not yet implemented**.

---

## 2. Development Phase Tracker

| Phase | Title | Status |
| :---: | :--- | :--- |
| **Phase 0** | Project Foundation and Existing Codebase Audit | **Completed & Verified** |
| **Phase 1** | Architecture and Core Configuration | Pending *(Awaiting explicit approval; not started)* |
| **Phase 2** | Image Ingestion and Preprocessing | Pending |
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

- **Root Directory:** `Document Scanner App/`
- **Implemented Foundation (`src/utils/`):**
  - `paths.py`, `config.py`, `logger.py`, `environment.py`, and `__init__.py` are implemented and covered by unit tests.
- **Planned Core Engine Packages (`src/` — Currently Placeholder `__init__.py` Stubs Only):**
  - `preprocessing/`: Image loading, validation, EXIF orientation correction, resizing, and smoothing.
  - `edge_detection/`: Sobel X/Y gradients, gradient magnitude, and Canny edge detection.
  - `morphology/`: Dilation, erosion, opening, and closing operations.
  - `detection/`: Contour extraction, polygon approximation, convex hull, quadrilateral candidate generation, ranking, and corner ordering.
  - `transformation/`: Output geometry calculation, homography, perspective warp, and rotation.
  - `enhancement/`: Original color, grayscale, CLAHE, adaptive thresholding, Otsu thresholding, and shadow correction.
  - `export/`: PNG, JPEG, single-page PDF, and multi-page PDF export.
  - `scanner/`: End-to-end pipeline orchestration, manual adjustment recalculation, and evaluation helpers.
- **Planned Frontend Layer (`app/` — Currently Placeholder `__init__.py` Stubs Only):**
  - `app/components/` and `app/pages/` contain only `__init__.py` stubs; `app/main.py` is not yet created.
  - Designed to remain strictly isolated from core CV algorithms in `src/`.
- **Research & Validation (`experiments/` and `results/`):**
  - Directory structure initialized with `.gitkeep` placeholders; benchmark scripts and evaluation outputs are pending Phase 11.
- **Dataset Archives (`archives/`):**
  - Original archives (`Dataset SmartDoc-QA.zip`, `x3nm4cxr83-3.zip`, `UVDoc_final.zip`, `DIR300/`, `DocReal.zip`, `original.zip`) and prior inspection artifacts are preserved strictly read-only.

---

## 5. Environment Details
- **Operating System:** Windows 11 (64-bit)
- **Shell:** Windows PowerShell
- **Python Runtime:** System-wide Python `3.13.15` (64-bit)
- **Virtual Environment Policy:** System Python installation is used directly; no virtual environments or Conda environments are created.
- **Hardware Target:** CPU-only classical computer vision execution (no GPU-based neural-network inference required).

---

## 6. Verified Dependencies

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

## 7. Phase 0 Test Baseline

All Phase 0 checks were verified via `python -m pytest` (with strict markers configured in `pytest.ini`):

| Test Category | Result |
|---|---:|
| Smoke Tests | 21 passed |
| Unit Tests | 13 passed |
| Full Test Suite | 34 passed |

### Standard Test Execution Commands

```powershell
python -m pytest
python -m pytest -m smoke
python -m pytest -m unit
```

---

## 8. Important Technical Decisions
1. **Classical Computer Vision Scope:** Neural networks, deep learning, model training, and pretrained detection models are strictly excluded from project scope.
2. **System Environment Preservation:** The project uses the verified system-wide Python `3.13.15` installation directly without creating virtual environments or installing unnecessary packages.
3. **Pathlib-Based Path Management:** All path resolution uses `pathlib.Path` relative to the project root (`src/utils/paths.py`) without hardcoded user-specific paths.
4. **Strict Separation of CV Core and Frontend:** The core scanning engine (`src/`) will contain zero Streamlit dependencies, enabling headless unit/integration testing and benchmarking.
5. **Defensive Configuration Loading & Rotating Logging:** `src/utils/config.py` validates YAML structure safely, and `src/utils/logger.py` configures `StreamHandler` and `RotatingFileHandler` with duplicate-handler guards.
6. **Position-Invariant & Resolution-Preserving Design:** Detection will never assume centered documents, use center cropping, or assume the largest contour is the document; final warping will operate on the full-resolution EXIF-corrected image.
7. **Archive Preservation:** Original dataset archives and prior audit outputs in `archives/` must never be extracted over, renamed, modified, deleted, or merged.

---

## 9. Known Issues, Limitations, and Pending Work

### Current Operational Issues
- **Windows Test Runner Policy:** Direct `pytest.exe` invocation is blocked by Windows Application Control in the development environment; run all tests using `python -m pytest`.
- **Documentation Sync Gap:** `README.md` currently retains the earlier 11-phase roadmap table and direct `pytest` command examples; it remains untouched under current task restrictions and is scheduled for synchronization in **Phase 12** (or earlier if authorized).

### Known Technical Limitations (Unimplemented Modules)
- **Core CV and UI Modules Not Yet Implemented (Phases 2–10):** Only `src/utils/` (`config.py`, `environment.py`, `logger.py`, `paths.py`) is implemented and tested. All other `src/*` packages (`preprocessing`, `edge_detection`, `morphology`, `detection`, `transformation`, `enhancement`, `export`, `scanner`) and `app/*` packages (`app`, `app.components`, `app.pages`) are currently placeholder `__init__.py` stubs (`app/main.py` does not exist yet).
- **Capabilities Pending Implementation:** Document boundary detection, four-corner ordering, perspective transformation, image enhancement, manual corner adjustment, the Streamlit web interface, and PNG/JPEG/PDF export are **not yet functional**.

### Planned Configuration Improvements (Scheduled for Phase 1)
- `edge_detection.sobel` in `config.yaml` currently specifies `dx: 1, dy: 1` (mixed second partial derivative) and will be corrected to independent `Gx`/`Gy` gradient parameters.
- `preprocessing` currently specifies height-only resizing (`target_height: 1080`) rather than longest-edge scaling and lacks EXIF orientation and border-padding settings.
- `detection` currently uses `min_contour_area_ratio: 0.10` and lacks candidate scoring weights and confidence threshold parameters.
- `enhancement.adaptive_threshold.block_size: 11` is fixed rather than dynamically scaled for high-resolution warped scans.
- An `export` configuration section has not yet been added to `config.yaml`.

### Pending Dataset Investigation (Scheduled for Phase 11)
- While `Dataset SmartDoc-QA.zip` and `x3nm4cxr83-3.zip` have initial audit summaries in `archives/`, dataset verification remains pending for `UVDoc_final.zip`, `DIR300` (`dist-20261129T101250Z-1-001.zip`, `002.zip`), `DocReal.zip`, and `original.zip` (all archives remain read-only).
- At least **50 self-captured test images** covering varied alignments, orientations, lighting, and backgrounds still need to be collected and annotated for empirical evaluation.

---

## 10. Next Planned Phase and Authorization

- **Completed Phase:** Phase 0 — Project Foundation and Existing Codebase Audit.
- **Next Planned Phase:** Phase 1 — Architecture and Core Configuration.
- **Implementation Status:** Phase 1 implementation has not started.
- **Authorization Status:** Phase 1 is awaiting explicit user approval.
- **Scope Restriction:** No source-code or `config.yaml` modifications are authorized until explicit approval is received.
