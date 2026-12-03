# Document Scanner App using Edge Detection and Perspective Transform

## 1. Project Description
The **Document Scanner App** is a computer vision application designed to automatically detect, crop, perspective-correct, and enhance photographs of physical documents, turning them into clean, high-contrast digital scans and multi-page PDF documents.

> **Current Phase Notice:** This project is currently at **Phase 0: Project Foundation & Architecture**. Foundation modules, configuration, logging, and test suites are initialized. Core scanning algorithms and UI workflows will be implemented in subsequent development phases.

---

## 2. Problem Statement
Capturing physical documents with handheld smartphone cameras introduces optical challenges:
- Arbitrary perspective distortions due to camera pitch and yaw.
- Cluttered backgrounds and variable surface boundaries.
- Uneven ambient illumination, shadows, and color casts.
- Non-flat paper curvature and wrinkles.

This project implements a classical, transparent, and reproducible computer vision pipeline that automatically isolates document boundaries, corrects perspective geometry, enhances readability, and exports standardized digital documents without relying on heavy or opaque deep neural networks.

---

## 3. Project Objectives
- Build a modular, classical computer vision pipeline for document extraction.
- Detect quadrilateral document boundaries reliably against varied backgrounds.
- Perform robust 4-point perspective transformation to rectify optical skew.
- Apply adaptive and Otsu thresholding for document binarization and readability enhancement.
- Provide a responsive Streamlit web application with interactive manual corner adjustment fallback.
- Support multi-page PDF generation and image exports.
- Benchmark detection accuracy and execution time across personal photographs and the SmartDoc dataset.

---

## 4. Planned Computer Vision Pipeline
```
[Input Image (Photo)]
         │
         ▼
[Preprocessing] ──────── Grayscale conversion, Gaussian blurring & noise reduction
         │
         ▼
[Edge Detection] ─────── Sobel gradient analysis & Canny edge detector
         │
         ▼
[Morphology] ─────────── Dilation & closing to bridge contour gaps
         │
         ▼
[Contour Detection] ──── Contour hierarchy & polygon approximation (cv2.approxPolyDP)
         │
         ▼
[Corner Ordering] ────── Top-left, top-right, bottom-right, bottom-left ordering
         │              (with manual corner correction fallback if detection fails)
         ▼
[Perspective Warp] ───── 4-point homography & perspective transformation matrix
         │
         ▼
[Image Enhancement] ──── Adaptive Gaussian thresholding, Otsu binarization & contrast boost
         │
         ▼
[Export Engine] ──────── Searchable/printable PDF & high-resolution image export
```

---

## 5. Technology Stack
- **Language:** Python 3.13.15
- **Computer Vision:** OpenCV (`opencv-python` 5.0.0.93)
- **Numerical Computing:** NumPy (2.2.6)
- **Image Processing:** Pillow (12.3.0)
- **Data Visualization & Plotting:** Matplotlib (3.11.2)
- **Web Interface:** Streamlit (1.64.0)
- **Configuration Management:** PyYAML (6.0.3)
- **Testing Framework:** Pytest (9.2.0)

---

## 6. Project Structure
```
Document Scanner App/
│
├── data/                                # Datasets (excluded from Git)
│   ├── raw/                             # Original input captures
│   │   ├── personal_photos/             # Real-world user photographs
│   │   └── smartdoc/                    # SmartDoc benchmark dataset subset
│   ├── processed/                       # Cropped, warped, and enhanced outputs
│   ├── annotations/                     # Ground truth corner annotations
│   └── test/                            # Dedicated validation test captures
│
├── src/                                 # Core Computer Vision Engine
│   ├── __init__.py
│   ├── preprocessing/                   # Resizing, grayscale, Gaussian filtering
│   ├── edge_detection/                  # Sobel, Canny edge detection
│   ├── morphology/                      # Morphological operations (dilation, erosion, closing)
│   ├── detection/                       # Contour & document corner detection
│   ├── transformation/                  # Perspective warp & homography calculation
│   ├── enhancement/                     # Adaptive & Otsu thresholding
│   ├── scanner/                         # Pipeline orchestration & coordination
│   ├── export/                          # PDF and image export generation
│   └── utils/                           # Central configuration, logging, path management
│
├── app/                                 # Frontend Presentation Layer (Streamlit)
│   ├── __init__.py
│   ├── components/                      # Reusable UI widgets and interactive canvas
│   └── pages/                           # Multi-page views (Scanner, Batch, Experiments)
│
├── experiments/                         # Controlled parameter experiments
│   ├── exp1_edge_detection/             # Sobel vs Canny comparison
│   ├── exp2_canny_parameters/           # Low/high threshold sensitivity tuning
│   ├── exp3_blur_parameters/            # Gaussian blur kernel size ablation
│   ├── exp4_morphology/                 # Structuring element shapes and iterations
│   ├── exp5_thresholding/               # Adaptive Gaussian vs Otsu vs Sauvola
│   └── exp6_detection_evaluation/       # IoU and corner error against SmartDoc
│
├── results/                             # Generated benchmark artifacts (excluded from Git)
│   ├── metrics/                         # Accuracy tables and CSV benchmark logs
│   ├── plots/                           # Parameter sensitivity and ROC curve plots
│   ├── comparisons/                     # Side-by-side visual pipeline comparisons
│   └── failure_gallery/                 # Edge cases and failure mode analysis
│
├── tests/                               # Comprehensive Test Infrastructure
│   ├── __init__.py
│   ├── unit/                            # Isolated module and utility unit tests
│   ├── integration/                     # Pipeline integration tests
│   └── fixtures/                        # Synthetic images and test fixtures
│
├── docs/                                # Technical Documentation & Reports
│   ├── architecture/                    # Architectural design records
│   ├── methodology/                     # Algorithm mathematical formulations
│   ├── diagrams/                        # Pipeline flowcharts & sequence diagrams
│   ├── report/                          # Final evaluation report
│   └── PROJECT_STATUS.md                # Development phase tracker
│
├── logs/                                # Application runtime logs
├── config/                              # Additional configuration presets
├── .gitignore                           # Git exclusion rules
├── requirements.txt                     # Verified dependency specifications
├── pytest.ini                           # Pytest configuration
├── config.yaml                          # Centralized application parameters
└── README.md                            # Project guide & documentation
```

---

## 7. Development Environment Requirements
- **Operating System:** Windows 10/11 (64-bit)
- **Shell:** Windows PowerShell
- **Python:** System Python 3.13.15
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
Run the complete Pytest suite from the project root:
```powershell
pytest
```

Run only smoke tests:
```powershell
pytest -m smoke
```

Run only unit tests:
```powershell
pytest -m unit
```

Run with verbose output:
```powershell
pytest -v
```

---

## 11. Application Launch Instructions (Future Phase)
Once the Streamlit interface is implemented in Phase 8, start the web interface with:
```powershell
streamlit run app/main.py
```
*(Note: Core scanning interface will be developed in Phase 8.)*

---

## 12. Dataset Organization
Place datasets into the designated directories under `data/raw/`:
- `data/raw/personal_photos/`: User-captured photographs under varying lighting and orientation.
- `data/raw/smartdoc/`: SmartDoc challenge dataset samples.
- `data/annotations/`: Ground truth corner coordinates formatted as JSON or CSV.

All dataset directories are excluded from version control via `.gitignore` to prevent committing large binary assets.

---

## 13. Development Roadmap
| Phase | Title | Status |
| :---: | :--- | :---: |
| **0** | **Project Foundation & Architecture** | **In Progress / Verified** |
| 1 | Dataset Collection & Preparation | Pending |
| 2 | Image Preprocessing Pipeline | Pending |
| 3 | Edge Detection Implementation | Pending |
| 4 | Morphological Operations | Pending |
| 5 | Contour Detection & Document Extraction | Pending |
| 6 | Perspective Transformation | Pending |
| 7 | Thresholding & Visual Enhancement | Pending |
| 8 | Streamlit Web Application Interface | Pending |
| 9 | Comprehensive Testing & Pipeline Integration | Pending |
| 10 | Experimental Benchmarking & Documentation | Pending |

---

## 14. Project Status
- **Phase:** Phase 0 (Project Foundation & Architecture)
- **Status:** **Completed & Verified**
- **Test Suite:** 34 passing tests (100% pass rate)
- **Next Phase:** Phase 1 (Dataset Collection & Preparation)
