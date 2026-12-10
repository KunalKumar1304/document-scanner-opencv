# Document Scanner App using Edge Detection and Perspective Transform

## 1. Project Description
The **Document Scanner App** is a classical computer vision application that detects, crops, perspective-rectifies, enhances, and exports photographs of physical documents into clean digital scans and multi-page PDF files via an interactive eight-section Streamlit web interface.

> **Current Project Status:** **Phase 9 (Streamlit Application)** is **Completed & Verified** (`494 passed, 0 failed, 0 skipped`). Phases 0–8, 10, and 9 are implemented and verified; **Phase 11 (Dataset Evaluation and Performance Testing)** is the next planned phase.

---

## 2. Problem Statement
Capturing physical documents with handheld smartphone cameras introduces optical challenges:
- Arbitrary perspective distortions due to camera pitch and yaw.
- Cluttered backgrounds and variable surface boundaries.
- Uneven ambient illumination, shadows, and color casts.
- Non-flat paper curvature and wrinkles.

This project implements a classical, transparent, and reproducible computer vision pipeline that automatically isolates document boundaries, corrects perspective geometry, enhances readability, and exports standardized digital documents without relying on deep neural networks or pretrained detection models.

---

## 3. Project Objectives
- Build a modular, strictly classical computer vision pipeline for document extraction.
- Detect quadrilateral document boundaries reliably anywhere in the frame without center-cropping or largest-contour assumptions.
- Perform twist-proof `TL/TR/BR/BL` corner ordering and full-resolution 4-point homography rectification.
- Support classical enhancement filters (original, grayscale, CLAHE, adaptive Gaussian thresholding, Otsu binarization, brightness/contrast, shadow correction, and binary despeckling).
- Deliver an eight-section Streamlit web application with interactive `P0–P3` manual corner adjustment fallback, explicit processing controls, and read-only evaluation telemetry.
- Support browser-based downloads for **PNG**, **JPEG**, **single-page PDF**, and **multi-page PDF** documents through a persistent scan queue.
- Benchmark detection accuracy and execution time across personal photographs and dataset archives in Phase 11.

---

## 4. Implemented Computer Vision & Application Pipeline
```text
[Input Image (Photo)]
         │
         ▼
[Preprocessing] ──────── EXIF normalization, longest-edge resize (working frame), border padding
         │
         ▼
[Edge Detection] ─────── Independent Sobel Gx/Gy & multi-channel/adaptive Canny edge fusion
         │
         ▼
[Morphology] ─────────── Closing & dilation gap bridging on padded edge maps
         │
         ▼
[Boundary & Scoring] ─── Contour + Hough quad candidates & position-invariant 5-feature ranking
         │               (with manual working-space P0–P3 corner adjustment & reset fallback)
         ▼
[Perspective Warp] ───── Hartley-normalized DLT homography on full-res EXIF-corrected pixels + 90° rotation
         │
         ▼
[Image Enhancement] ──── Shadow correction, grayscale, CLAHE, adaptive Gaussian, Otsu, brightness/contrast
         │
         ▼
[Export Engine] ──────── Browser downloads: PNG, JPEG, single-page PDF, and multi-page PDF queue
```

---

## 5. Technology Stack
- **Language:** Python `3.13.15`
- **Computer Vision:** OpenCV (`opencv-python==5.0.0.93`)
- **Numerical Computing:** NumPy (`2.2.6`)
- **Image Processing:** Pillow (`12.3.0`)
- **Data Visualization & Plotting:** Matplotlib (`3.11.2`)
- **Web Interface:** Streamlit (`1.64.0`)
- **Configuration Management:** PyYAML (`6.0.3`)
- **Testing Framework:** Pytest (`9.2.0`)

---

## 6. Project Structure
```text
Document Scanner App/
│
├── src/                                 # Classical Computer Vision Engine (zero Streamlit imports)
│   ├── __init__.py
│   ├── preprocessing/                   # EXIF-safe loader, longest-edge resize, border padding
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── transform.py
│   ├── edge_detection/                  # Independent Sobel Gx/Gy & fixed/adaptive/multi-channel Canny
│   │   ├── __init__.py
│   │   ├── canny.py
│   │   └── sobel.py
│   ├── morphology/                      # Morphological kernels & edge gap bridging
│   │   ├── __init__.py
│   │   └── operations.py
│   ├── detection/                       # Contours, Hough quads, 5-feature scoring & corner ordering
│   │   ├── __init__.py
│   │   ├── contours.py
│   │   ├── corners.py
│   │   ├── geometry.py
│   │   ├── line_quad.py
│   │   └── scoring.py
│   ├── transformation/                  # Output sizing & full-res homography warp + 90° rotation
│   │   ├── __init__.py
│   │   ├── geometry.py
│   │   └── perspective.py
│   ├── enhancement/                     # Classical tonal, contrast, binarization & shadow filters
│   │   ├── __init__.py
│   │   ├── filters.py
│   │   └── postprocess.py
│   ├── scanner/                         # Headless pipeline coordinator, manual validation & overlays
│   │   ├── __init__.py
│   │   ├── pipeline.py
│   │   └── visualizer.py
│   ├── export/                          # PNG, JPEG, single/multi-page PDF & copy-isolated queue manager
│   │   ├── __init__.py
│   │   ├── image_export.py
│   │   ├── manager.py
│   │   └── pdf_export.py
│   └── utils/                           # Config schema validation, exceptions, dataclasses, paths, logging
│       ├── __init__.py
│       ├── config.py
│       ├── environment.py
│       ├── exceptions.py
│       ├── logger.py
│       ├── paths.py
│       └── types.py
│
├── app/                                 # Streamlit Presentation Layer (zero cv2 imports)
│   ├── __init__.py
│   ├── main.py                          # Entrypoint, global sidebar status, 2-scope resets, 8-page router
│   ├── state.py                         # Session keys, atomic upload prep, pending/applied tracking
│   ├── components/                      # Reusable UI components
│   │   ├── __init__.py
│   │   ├── corner_editor.py             # Working-space P0–P3 editor + read-only full-res table
│   │   ├── export_controls.py           # Single & multi-page browser download + queue controls
│   │   ├── uploader.py                  # Cursor-safe file uploader & metadata summary
│   │   └── visualizers.py               # Read-only comparisons, stage gallery, candidate table, safe guards
│   └── pages/                           # Eight implemented application sections
│       ├── __init__.py
│       ├── home.py                      # 1. Home
│       ├── upload.py                    # 2. Upload Document
│       ├── detection.py                 # 3. Document Detection
│       ├── scan.py                      # 4. Scan Document
│       ├── enhancement.py               # 5. Enhancement
│       ├── manual_adjustment.py         # 6. Manual Adjustment
│       ├── export.py                    # 7. Export
│       └── evaluation.py                # 8. Evaluation
│
├── tests/                               # Automated Unit, Smoke & Integration Suites (494 tests)
│   ├── __init__.py
│   ├── fixtures/                        # Synthetic fixtures package
│   ├── unit/                            # Isolated module, component, page & state tests (467 smoke+unit)
│   └── integration/                     # End-to-end CV & 8-section Streamlit AppTest suites (27 integration)
│
├── archives/                            # Read-only dataset archives & inventory reports (never modified)
├── data/                                # Dataset workspace (raw/, processed/, annotations/, test/)
├── experiments/                         # Phase 11 parameter ablation structure (exp1–exp6)
├── results/                             # Phase 11 benchmark outputs (excluded from Git)
├── docs/                                # Project governance, status & future Phase 12 documentation
│   ├── PROJECT_STATUS.md                # Authoritative phase & verification tracker
│   ├── PROJECT_UNDERSTANDING.md         # Phase 0 master plan & audit baseline
│   ├── architecture/
│   ├── diagrams/
│   ├── methodology/
│   └── report/
│
├── logs/                                # Runtime application logs
├── config/                              # Additional configuration presets
├── .gitignore
├── config.yaml                          # Validated central pipeline & application settings
├── pytest.ini
├── requirements.txt                     # Pinned system Python 3.13.15 dependencies
└── README.md
```

---

## 7. Development Environment Requirements
- **Operating System:** Windows 10/11 (64-bit)
- **Shell:** Windows PowerShell
- **Python:** System Python `3.13.15`
- **Virtual Environment Policy:** In accordance with project governance, do **not** create virtual environments or Conda environments. Execute directly using the verified system Python environment.

---

## 8. Environment Setup Instructions
Because all required dependencies are pre-installed in the development environment, no installation steps are required.

To verify your system environment matches requirements, run:
```powershell
python -c "import sys; print('Python executable:', sys.executable); print('Version:', sys.version)"
```

To verify package availability without modifying packages:
```powershell
python -c "from src.utils.environment import inspect_environment; import pprint; pprint.pprint(inspect_environment())"
```

---

## 9. Dependency Verification Instructions
Confirm all required packages are present and importable:
```powershell
python -c "import cv2, numpy, streamlit, matplotlib, PIL, pytest, yaml; print('All core libraries verified!')"
```

---

## 10. Test Execution Instructions
On this Windows host, direct `pytest.exe` invocation is blocked by Windows Application Control; always run via **`python -m pytest`** from the project root:

```powershell
# Run full suite (494 tests: 21 smoke, 446 unit, 27 integration)
python -m pytest -q

# Run by marker
python -m pytest -m smoke
python -m pytest -m unit
python -m pytest -m integration

# Run Streamlit Phase 9 integration suite
python -m pytest tests/integration/test_app_imports.py tests/integration/test_app_end_to_end.py -v
```

*(Note: Inside restricted Windows sandboxes where `CreateHardLinkW` / `os.link` is denied with `WinError 5`, the two atomic no-clobber export tests in `tests/unit/test_export.py` require running outside the sandbox; all 494 tests pass in standard Windows PowerShell.)*

---

## 11. Application Launch & Usage Guide
Launch the interactive Streamlit web application from the project root using **`python -m streamlit`** (direct `streamlit.exe` is also blocked by Windows Application Control):

```powershell
python -m streamlit run app/main.py
```

The application implements **eight interactive sections** backed exclusively by the classical CV modules in `src/` (zero neural networks, zero `cv2` logic inside `app/`):

1. **Home:** Session readiness overview, active document/detection/scan/queue metrics, workflow guide, environment check, and quick-action navigation.
2. **Upload Document:** EXIF-safe image upload (`JPG`, `JPEG`, `PNG`, `BMP`, `TIF`, `TIFF`), atomic pipeline replacement (failed uploads preserve the previous valid scan), preprocessing frame metrics, and working/smoothed previews.
3. **Document Detection:** Explicit `Detect Document` trigger with optional Sobel gradient diagnostics, working-to-full-res coordinate mode selector, candidate ranking table, confidence/boundary alerts, and intermediate CV stage gallery.
4. **Scan Document:** Full-resolution perspective rectification (`auto`/`A4`/`letter`, orientation policies, interpolation, border modes, optional 10% inset fallback), lossless `0°/90°/180°/270°` rotation, automatic manual-override orientation lock, side-by-side comparison, and queue/single download handoff.
5. **Enhancement:** Classical `original`, `grayscale`, `clahe`, `adaptive_gaussian`, `otsu`, `brightness_contrast`, and `shadow_corrected` filters plus composable shadow correction and binary despeckling, preserving existing rotation and manual corners.
6. **Manual Adjustment:** Working-resolution `P0–P3` coordinate inputs and fine nudge controls, read-only full-res correspondence table (`P0 → Output TL` preserved under `"preserve"`), real-time geometric validation, recalculation, rotation, and reset (`auto` or `10%` inset).
7. **Export:** Browser-based downloads (`st.download_button`) for **PNG**, **JPEG**, **single-page PDF**, and **multi-page PDF** using the persistent, copy-isolated `DocumentExportManager` batch queue (with page rotate, reorder, remove, and clear controls).
8. **Evaluation:** Strictly read-only diagnostics showing stage timing breakdown, candidate scoring features, manual-vs-auto corner displacement, homography condition/reprojection metrics, effective enhancement parameters, intermediate stage gallery, and active config thresholds.

---

## 12. Dataset Organization
Place datasets into the designated directories under `data/raw/`:
- `data/raw/personal_photos/`: User-captured photographs under varying lighting and orientation (Phase 11).
- `data/raw/smartdoc/`: SmartDoc challenge dataset samples (Phase 11).
- `data/annotations/`: Ground truth corner coordinates formatted as JSON or CSV.

Read-only reference archives in `archives/` must never be modified. All large dataset directories are excluded from version control via `.gitignore`.

---

## 13. Development Roadmap
Execution follows the dependency-driven order (**Phase 10** built ahead of **Phases 8–9** so the Export UI connects directly to a verified export backend):

```text
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7 → Phase 10 → Phase 8 → Phase 9 → Phase 11 → Phase 12
```

| Execution Order | Phase | Title | Status |
| :---: | :---: | :--- | :--- |
| 0 | **Phase 0** | Project Foundation and Existing Codebase Audit | **Completed & Verified** |
| 1 | **Phase 1** | Architecture and Core Configuration | **Completed & Verified** |
| 2 | **Phase 2** | Image Ingestion and Preprocessing | **Completed & Verified** |
| 3 | **Phase 3** | Edge Detection and Morphology | **Completed & Verified** |
| 4 | **Phase 4** | Document Boundary Detection | **Completed & Verified** |
| 5 | **Phase 5** | Candidate Ranking and Confidence Estimation | **Completed & Verified** |
| 6 | **Phase 6** | Corner Ordering and Perspective Transformation | **Completed & Verified** |
| 7 | **Phase 7** | Image Enhancement | **Completed & Verified** |
| 8 | **Phase 10** | Export and Document Management | **Completed & Verified** |
| 9 | **Phase 8** | Manual Document Adjustment | **Completed & Verified** |
| 10 | **Phase 9** | Streamlit Application (8 Sections, Integration & Launch Verified) | **Completed & Verified** |
| 11 | **Phase 11** | Dataset Evaluation and Performance Testing | Pending |
| 12 | **Phase 12** | Final Testing, Optimization and Documentation | Pending |

---

## 14. Project Status
- **Completed Phases:** Phases 0–8, Phase 10, and Phase 9 (Steps 1–7)
- **Test Suite:** **494 passed, 0 failed, 0 skipped** (`21 smoke`, `446 unit`, `27 integration` via `python -m pytest`)
- **Web Interface Launch:** Verified headless launch via `python -m streamlit run app/main.py` (`HTTP 200` on `/_stcore/health` and `/`)
- **Next Planned Phase:** **Phase 11 — Dataset Evaluation and Performance Testing**
