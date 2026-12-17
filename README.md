# Document Scanner App using Edge Detection and Perspective Transform

## 1. Project Description
The **Document Scanner App** is a classical computer vision application that detects, crops, perspective-rectifies, enhances, and exports photographs of physical documents into clean digital scans and multi-page PDF files via an interactive eight-section Streamlit web interface.

> **Current Project Status:** **All Phases (Phases 0–12) are Completed & Verified** (`656 passed, 0 failed, 0 skipped` via `python -m pytest -q -p no:cacheprovider`). Phase 11 dataset evaluation (`Exp1–Exp6` on the frozen 60-photo smartphone dataset) and Phase 12 final verification (requirements traceability, interactive zoom/pan corner canvas, and reproducible CPU performance benchmarking) are complete.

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
- Deliver an eight-section Streamlit web application with an interactive drag-and-drop `P0–P3` corner canvas (supporting zoom and pan), explicit processing controls, and read-only evaluation telemetry.
- Support browser-based downloads for **PNG**, **JPEG**, **single-page PDF**, and **multi-page PDF** documents through a persistent, copy-isolated scan queue.
- Evaluate detection accuracy across real smartphone photographs and dataset archives (Phase 11) and establish reproducible CPU latency and Windows memory baselines across representative workloads (Phase 12).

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
         │               (with interactive drag/zoom/pan P0–P3 adjustment & reset fallback)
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
│   ├── scanner/                         # Headless pipeline, manual validation, overlays & evaluator
│   │   ├── __init__.py
│   │   ├── evaluator.py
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
│   │   ├── corner_canvas.py             # Interactive drag-and-drop P0–P3 SVG canvas with zoom & pan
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
├── tests/                               # Automated Unit, Smoke & Integration Suites (656 tests)
│   ├── __init__.py
│   ├── fixtures/                        # Synthetic fixtures package
│   ├── unit/                            # Module, component, page, state, Phase 11 & benchmark unit tests
│   │   └── test_cpu_benchmark.py        # Unit tests for Phase 12.4 CPU/memory benchmark harness
│   └── integration/                     # End-to-end CV, Exp1–Exp6 & 8-section Streamlit AppTest suites
│
├── archives/                            # Read-only dataset archives (27 files, never modified)
├── data/                                # Dataset workspace (frozen personal dataset v1.0.0)
├── experiments/                         # Phase 11 ablations (exp1–exp6) & Phase 12.4 CPU benchmark
│   ├── configs/                         # Validated experiment YAML configurations
│   ├── exp1_edge_detection/ .. exp6_detection_evaluation/
│   ├── audit_datasets.py
│   ├── benchmark_cpu_performance.py     # Phase 12.4 Step 1 CPU & Windows memory benchmark runner
│   ├── evaluate_dataset.py
│   ├── freeze_personal_dataset.py
│   └── verify_external_annotations.py
│
├── results/                             # Evaluation reports & Phase 12.4 CPU benchmark artifacts
│   ├── benchmarks/
│   │   └── phase12_4/                   # CPU benchmark results & report
│   │       ├── CPU_BENCHMARK_REPORT.md
│   │       └── cpu_benchmark_results.json
│   ├── dataset_audit_report.md
│   ├── external_annotation_verification_report.md
│   └── metrics/, plots/, comparisons/, failure_gallery/  # Gitignored experiment outputs
│
├── docs/                                # Project governance, traceability, evaluation & status docs
│   ├── PHASE_11_FINAL_REPORT.md         # Phase 11 dataset evaluation & Exp1–Exp6 final report
│   ├── PROJECT_STATUS.md                # Authoritative phase & module tracker
│   ├── PROJECT_UNDERSTANDING.md         # Phase 0 master plan & audit baseline
│   ├── REQUIREMENTS_TRACEABILITY.md     # Phase 12.1 SRS forward traceability matrix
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
Because all required dependencies are pre-installed in the system Python `3.13.15` environment, no package installation steps are required.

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
On Windows 11, direct `pytest.exe` invocation may be blocked by Windows Application Control; always run via **`python -m pytest`** from the project root (with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` to avoid cache/bytecode clutter):

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"

# Run full verified suite (656 passed, 0 failed, 0 skipped)
python -m pytest -q -p no:cacheprovider

# Run by marker
python -m pytest -q -p no:cacheprovider -m smoke
python -m pytest -q -p no:cacheprovider -m unit
python -m pytest -q -p no:cacheprovider -m integration

# Run UI component, page & CPU benchmark unit suites
python -m pytest -q -p no:cacheprovider tests/unit/test_app_components.py tests/unit/test_app_pages_advanced.py tests/unit/test_cpu_benchmark.py
```

---

## 11. Application Launch & Usage Guide
Launch the interactive Streamlit web application from the project root using **`python -m streamlit`** (direct `streamlit.exe` may also be blocked by Windows Application Control):

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
python -m streamlit run app/main.py
```

The application implements **eight interactive sections** backed exclusively by the classical CV modules in `src/` (zero neural networks, zero `cv2` logic inside `app/`):

1. **Home:** Session readiness overview, active document/detection/scan/queue metrics, workflow guide, environment check, and quick-action navigation.
2. **Upload Document:** EXIF-safe image upload (`JPG`, `JPEG`, `PNG`, `BMP`, `TIF`, `TIFF`), atomic pipeline replacement (failed uploads preserve the previous valid scan), preprocessing frame metrics, and working/smoothed previews.
3. **Document Detection:** Explicit `Detect Document` trigger with optional Sobel gradient diagnostics, working-to-full-res coordinate mode selector, candidate ranking table, confidence/boundary alerts, and intermediate CV stage gallery.
4. **Scan Document:** Full-resolution perspective rectification (`auto`/`A4`/`letter`, orientation policies, interpolation, border modes, optional 10% inset fallback), lossless `0°/90°/180°/270°` rotation, automatic manual-override orientation lock, side-by-side comparison, and queue/single download handoff.
5. **Enhancement:** Classical `original`, `grayscale`, `clahe`, `adaptive_gaussian`, `otsu`, `brightness_contrast`, and `shadow_corrected` filters plus composable shadow correction and binary despeckling, preserving existing rotation and manual corners.
6. **Manual Adjustment:** Interactive working-resolution `P0–P3` corner canvas (`app/components/corner_canvas.py`) paired side-by-side with numeric coordinate inputs, fine `1`/`5`/`20` px nudge controls, read-only full-res correspondence table (`P0 → Output TL` preserved under `"preserve"`), real-time geometric validation, explicit `Apply Corners & Recalculate`, lossless rotation, and reset (`auto` or `10%` inset):
   - **Drag-and-Drop Handles:** Drag `P0–P3` handles directly on the working-frame preview with live polygon feedback, stale-token and duplicate-commit protection, and canonical `0.1`-px clamping/rounding in Python (`apply_canvas_drag_commit()`).
   - **Zoom Controls:** `50%–400%` zoom range (`25%` `+`/`−` toolbar steps, `100%` `Fit to Screen` reset, continuous cursor-centered mouse-wheel zoom, trackpad pinch, and two-finger touch pinch) with consistent screen-pixel handle and hit-target sizing.
   - **Pan Functionality:** Smooth panning via empty-canvas drag, `Space` + left-click drag, middle-mouse drag, or one-finger touch pan without altering corner coordinates or triggering processing before `Apply`.
   - **View Persistence:** Zoom and pan persist across ordinary Streamlit reruns and reset to `100%` Fit to Screen when a genuinely new document is loaded.
7. **Export:** Browser-based downloads (`st.download_button`) for **PNG**, **JPEG**, **single-page PDF**, and **multi-page PDF** using the persistent, copy-isolated `DocumentExportManager` batch queue (with page rotate, reorder, remove, and clear controls).
8. **Evaluation:** Strictly read-only session diagnostics showing stage timing breakdown, candidate scoring features, manual-vs-auto corner displacement, homography condition/reprojection metrics, effective enhancement parameters, intermediate stage gallery, and active config thresholds.

---

## 12. Dataset Evaluation & CPU Performance Benchmarking

### Phase 11 Dataset Evaluation (`Exp1–Exp6`)
- Evaluated classical edge, blur, morphology, thresholding, and candidate-scoring behavior on the frozen 60-photo `personal_smartphone_documents` v`1.0.0` dataset (`56` standard 4-corner + `4` clipped captures) and `SmartDoc-QA` stress subset.
- Production weights in `config.yaml` (`0.35 / 0.25 / 0.20 / 0.10 / 0.10`) remain preserved; detailed findings are documented in [docs/PHASE_11_FINAL_REPORT.md](docs/PHASE_11_FINAL_REPORT.md) and mapped against SRS requirements in [docs/REQUIREMENTS_TRACEABILITY.md](docs/REQUIREMENTS_TRACEABILITY.md).

### Phase 12.4 CPU Performance Benchmarking
- Implemented an isolated, CPU-only benchmarking runner in [experiments/benchmark_cpu_performance.py](experiments/benchmark_cpu_performance.py) (unit-tested in [tests/unit/test_cpu_benchmark.py](tests/unit/test_cpu_benchmark.py)) without modifying `src/` or `app/`.
- Executed on Windows 11 (`Python 3.13.15`, `12` logical CPU cores, `12` default OpenCV threads; `2` warm-up runs and `10` measured runs for standard workloads / `5` for `24 MP` `W04` and `W12` real photos, plus isolated fresh-subprocess Win32 `PROCESS_MEMORY_COUNTERS_EX` + `tracemalloc` probes):
  - **End-to-End Scan Scaling:** Median `34.16 ms` (`640×480` `W01`), `64.44 ms` (`1600×1200` `W02`), `96.89 ms` (`4000×3000` `W03`), and `138.21 ms` (`6000×4000` `24 MP` `W04`).
  - **Separated Operations & Modes:** EXIF tag `6` decode/transpose `32.22 ms` (`W06-B`); post-scan `90°` rotation `11.56 ms` without enhancement / `31.08 ms` with enhancement (`W06-C`); `5.6 MP` enhancement sweep from `0.96 ms` (`grayscale`) and `19.28 ms` (`adaptive_gaussian`) to `158.21 ms` (`clahe` + shadow correction) (`W09`); `12 MP` manual recalculation `38.70–46.80 ms` (`W10`); `8.7 MP` A4 export `56.25 ms` (JPEG memory) to `610.79 ms` (5-page PDF disk) (`W11`); and `183.37–229.03 ms` across 6 representative real smartphone photos (`W12`).
- Full tables, per-stage measurements, and subprocess memory deltas are recorded in:
  - [Phase 12.4 CPU Benchmark Report](results/benchmarks/phase12_4/CPU_BENCHMARK_REPORT.md)
  - [Phase 12.4 Raw & Summary JSON](results/benchmarks/phase12_4/cpu_benchmark_results.json)

**Recorded Benchmark Limitations (Reported Explicitly):**
- **`W06-A_rotated_det`:** The synthetic rotated workload failed geometry validation (`GeometryError: Quadrilateral aspect ratio (16.560) exceeds max_aspect_ratio (12.000).`, `0/10` measured runs succeeded; subprocess memory probe `unavailable`).
- **`W08_clipped_fallback`:** Although all `10/10` runs succeeded timing-wise (`median 76.71 ms`), `contour_raw` succeeded directly on the synthetic clipped fixture (`detection_succeeded: True`, `hough_fallback_executed: False`, `fallback_quad_used: False`), so the intended Hough/inset fallback path was **not exercised** (`scenario_status: "not_exercised"`).

To re-run the benchmark:
```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
python -m experiments.benchmark_cpu_performance
```

---

## 13. Dataset Organization
Datasets and read-only archives are organized under `data/` and `archives/`:
- `data/raw/personal_photos/`: Frozen personal smartphone benchmark (`personal_smartphone_documents` v`1.0.0`, `60` photos).
- `data/raw/smartdoc/`: SmartDoc challenge dataset samples (enhancement stress testing).
- `data/annotations/`: Ground truth corner coordinates and freeze/audit artifacts.

Read-only reference archives in `archives/` (`27` files) must never be modified. Large dataset files and Phase 11 raw metric dumps are excluded from version control via `.gitignore`.

---

## 14. Development Roadmap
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
| 11 | **Phase 11** | Dataset Evaluation and Performance Testing (`Exp1–Exp6`) | **Completed & Verified** |
| 12 | **Phase 12** | Final Testing, Traceability, Manual Zoom/Pan & CPU Benchmarking | **Completed & Verified** |

---

## 15. Project Status
- **Completed Phases:** Phases 0–12 (Full Classical CV Pipeline, Export Engine, 8-Section Streamlit UI, Phase 11 Dataset Evaluation `Exp1–Exp6`, and Phase 12 Traceability, Interactive Corner Zoom/Pan & CPU Performance Benchmarking)
- **Automated Test Suite:** **656 passed, 0 failed, 0 skipped** (`python -m pytest -q -p no:cacheprovider`)
- **Web Interface Launch:** `python -m streamlit run app/main.py`
- **CPU Benchmark Report:** [results/benchmarks/phase12_4/CPU_BENCHMARK_REPORT.md](results/benchmarks/phase12_4/CPU_BENCHMARK_REPORT.md)
