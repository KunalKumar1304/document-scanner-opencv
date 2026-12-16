# Project Understanding & Master Development Plan

**Project Title:** Document Scanner Application Using Edge Detection and Perspective Transformation<br>
**Project Type:** MCA Academic Project (Strictly Classical Computer Vision)<br>
**Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`) | Python `3.13.15`<br>
**Document Status:** Historical Phase 0 Planning Baseline (Preserved) — **Phases 0–11 Completed & Verified** (see [PROJECT_STATUS.md](PROJECT_STATUS.md) and [PHASE_11_FINAL_REPORT.md](PHASE_11_FINAL_REPORT.md))

---

## 1. Confirmed Facts vs. Assumptions

### 1.1 Confirmed Facts (Observed Directly in Workspace & Terminal)
- **Python Runtime & Interpreter:** Python `3.13.15` (`C:\Users\kunal\AppData\Local\Programs\Python\Python313\python.exe`), used directly without creating virtual environments or Conda environments per project policy.
- **Verified Installed Packages (`src.utils.environment.inspect_environment()`):**
  - `opencv-python` (`cv2`): `5.0.0` (pinned as `5.0.0.93` in `requirements.txt`; verified `findContours`, `findHomography`, `getPerspectiveTransform`, `warpPerspective`, `createCLAHE` are available)
  - `numpy`: `2.2.6`
  - `pillow` (`PIL`): `12.3.0`
  - `matplotlib`: `3.11.2`
  - `streamlit`: `1.64.0`
  - `PyYAML` (`yaml`): `6.0.3`
  - `pytest`: `9.2.0`
- **Pytest Execution Constraint:** Invoking `pytest.exe` directly is blocked by a Windows Application Control policy on this machine. Executing **`python -m pytest`** works reliably and currently passes **34/34** baseline tests (`tests/unit/test_config.py`, `test_environment.py`, `test_logger.py`, `test_paths.py`, `test_smoke.py`).
- **Existing Codebase State (Phase 0):**
  - Implemented modules: `src/utils/config.py`, `src/utils/environment.py`, `src/utils/logger.py`, `src/utils/paths.py`, `src/utils/__init__.py`.
  - Stub-only packages (`__init__.py` docstrings only): `src/preprocessing`, `src/edge_detection`, `src/morphology`, `src/detection`, `src/transformation`, `src/enhancement`, `src/scanner`, `src/export`, `app`, `app/components`, `app/pages`.
  - Git repository on branch `main` has no commits yet; all files are untracked.
- **Configuration Findings (`config.yaml`):**
  - Currently defines sections: `project`, `logging`, `preprocessing`, `edge_detection`, `morphology`, `detection`, `transformation`, `enhancement`, `application`, `experiments`.
  - Observed issues to fix in Phase 1:
    1. `edge_detection.sobel` has `dx: 1, dy: 1`, which computes a mixed second partial derivative ($\partial^2 I / \partial x \partial y$) rather than independent $G_x$ and $G_y$ gradients for gradient magnitude.
    2. `preprocessing` sets `target_height: 1080` instead of longest-edge scaling, and lacks EXIF auto-orientation and border-padding settings.
    3. `detection` sets `min_contour_area_ratio: 0.10` (too high for small corner-positioned documents) and lacks multi-candidate scoring and confidence gating keys.
    4. `enhancement.adaptive_threshold.block_size: 11` is fixed rather than dynamically scaled to high-resolution warped document dimensions.
    5. No `export` configuration section exists.
- **Dataset Archive Audit Findings (`archives/`):**
  - `Dataset SmartDoc-QA.zip`: 4,280 images (2,130 Nokia, 2,130 Samsung, 20 Unknown; 4,270 `.jpg`, 10 `.tif`; 4,266 landscape, 14 portrait; all 4,280 EXIF Orientation `1`; includes base, `Mb*` motion blur, and `Ob*` out-of-focus variants), plus OCR accuracy `.txt` files and `Ground_truth/page_*.txt`. No 4-corner coordinate files were reported in `archives/smartdoc_qa_zip_inventory.txt`.
  - `x3nm4cxr83-3.zip`: 1,440 images and 1,456 CSV files; 1,439 matched pairs and 32 pairing issues (`archives/orientation_audit_issues.csv`). EXIF orientations among matched pairs: Orientation `1` (1,125), `3` (28), `6` (269), `8` (17). Coordinate validation against raw vs. EXIF-corrected dimensions (`archives/orientation_audit_summary.txt`): `both: 1164`, `corrected_only: 249`, `raw_only: 5`, `neither: 21`.
  - `UVDoc_final.zip`, `DocReal.zip`, `original.zip`, and `DIR300/` (`dist-20261129T101250Z-1-001.zip`, `002.zip`, noted as 150 PNG images each) exist on disk and must remain untouched.

### 1.2 Assumptions (To Be Verified in Later Phases)
1. **Unverified Archives:** Internal folder structures, annotation formats, image quality, and duplicate counts in `UVDoc_final.zip`, `DIR300/*.zip`, `DocReal.zip`, and `original.zip` are unverified until Phase 11.
2. **SRS Document:** `documents/Document_Scanner_Software_Requirements_Specification.docx` was not parsed in this phase and is assumed aligned with the Master Roadmap and `README.md`.
3. **Manual Corner Adjustment UX in Streamlit `1.64.0`:** Assuming no extra third-party JS canvas packages are added, manual corner editing will use native Streamlit widgets (coordinate numeric inputs/sliders + fine-nudge buttons + labeled `TL/TR/BR/BL` live preview + rotation/reset buttons).
4. **PDF Generation:** Pillow (`12.3.0`) native multi-page PDF writing (`save_all=True, append_images=...`) is assumed sufficient for Phase 10 without adding `reportlab` or `pypdf`.

---

## 2. Understanding of Core Scope & Critical Requirements

### 2.1 Non-Negotiable Technical Constraints
- **Strictly Classical Computer Vision:** All detection, scoring, warping, and enhancement must use classical image processing and computational geometry (OpenCV + NumPy + Pillow). Neural networks, deep learning, ML model training, and pretrained models are strictly out of scope.
- **No GPU Inference Required:** Despite local RTX 3050 hardware, the application must run fast on CPU alone.
- **No Unnecessary Packages / No Virtual Environments:** Use the verified system Python `3.13.15` environment and existing 7 dependencies only.
- **Archives Protection:** Never extract over, rename, modify, delete, or merge files in `archives/`.

### 2.2 Understanding of the 16 Functional Requirements
The scanner must reliably handle real-world smartphone captures rather than idealized centered sheets:
1. **Position Independence (Requirements 1–7):** Must detect fully visible documents anywhere in the frame—center, left, right, top, bottom, and any of the 4 corners. **Never** assume centered placement, **never** use center-cropping, and **never** assume the largest contour is the document (a desk edge, monitor, or shadow often has a larger area than an off-center document).
2. **Boundary Touching vs. Partial Cropping:** Documents touching 1–2 frame borders cleanly should be closed via border padding and/or Hough-line intersection and flagged with an informational boundary notice; severely clipped/incomplete documents missing corners must be flagged as distinct uncertain cases (`needs_manual_review = True`).
3. **Orientation & Aspect Ratio (Requirements 8–10):** Must normalize EXIF Orientation (`tag 274`, values `1..8`) once at ingestion before any coordinate computation, support portrait and landscape aspect ratios naturally without distortion, and support `0°`, `90°`, `180°`, and `270°` image rotations.
4. **Geometry & Rectification (Requirements 11–13):** Must detect 4 corners, order them consistently (`TL, TR, BR, BL`) using twist-proof centroid polar-angle sorting + shoelace winding verification, map working coordinates back to the **full-resolution EXIF-corrected image**, and apply 4-point homography (`cv2.getPerspectiveTransform` + `cv2.warpPerspective`).
5. **Fallback & Readability (Requirements 14–15):** Must provide manual 4-corner adjustment with validation, reset, rotation, and recalculation when auto-detection is uncertain or overridden; must offer original color, grayscale, CLAHE, adaptive thresholding, Otsu thresholding, brightness/contrast, and optional shadow correction.
6. **Export (Requirement 16):** Must export crisp scans as PNG, JPEG, single-page PDF, and multi-page PDF.

---

## 3. Master Development Plan (Phases 0–12)

### Phase 0: Project Foundation and Existing Codebase Audit
1. **Objective:** Audit existing files, utilities, configuration, test suite, and archive inspection reports without modifying the baseline.
2. **Detailed Tasks:** Inspect directory tree, `config.yaml`, `pytest.ini`, `requirements.txt`, `src/utils/*`, `tests/unit/*`, `archives/*`, and run `python -m pytest`.
3. **Required Modules & Files:** Existing `config.yaml`, `src/utils/*`, `tests/unit/*`, `docs/PROJECT_STATUS.md`.
4. **Dependencies:** None.
5. **Expected Deliverables:** Completed audit and verified 34-test baseline.
6. **Testing Strategy:** `python -m pytest` and `inspect_environment()`.
7. **Completion Criteria:** 34/34 baseline tests pass; preserved files and configuration gaps documented.
8. **Potential Technical Risks:** Roadmap numbering mismatch between `README.md` (11 phases) and Master Roadmap (13 phases).
9. **Estimated Complexity:** Low (Completed).

### Phase 1: Architecture and Core Configuration
1. **Objective:** Establish inter-module data contracts, exception hierarchy, logging conventions, and fix `config.yaml` parameter bugs.
2. **Detailed Tasks:**
   - Create `src/utils/exceptions.py` (`ScannerError`, `ImageLoadError`, `InvalidImageError`, `DetectionFailedError`, `GeometryError`, `ExportError`).
   - Create `src/utils/types.py` (`ImageMetadata`, `PreprocessedFrame`, `QuadCandidate`, `DetectionResult`, `EnhancementResult`, `ScanResult`, `PipelineArtifacts`).
   - Fix `config.yaml` (separate Sobel `dx_order`/`dy_order`, longest-edge `max_dimension`, `exif_auto_orient`, `border_padding_px`, `min_contour_area_ratio: 0.03`, scoring/confidence config, dynamic adaptive threshold mode, and `export` section) while preserving existing top-level keys tested by `test_smoke.py`.
3. **Required Modules & Files:** `src/utils/exceptions.py`, `src/utils/types.py`, `src/utils/config.py`, `src/utils/__init__.py`, `config.yaml`, `tests/unit/test_config.py`.
4. **Dependencies:** Phase 0.
5. **Expected Deliverables:** Typed pipeline contracts, error classes, corrected `config.yaml`, config tests.
6. **Testing Strategy:** Unit tests for config schema, exception hierarchy, dataclass contracts, and regression pass on all 34 Phase 0 tests.
7. **Completion Criteria:** Validated config, zero broken existing tests.
8. **Potential Technical Risks:** Breaking `test_smoke.py` key checks if top-level YAML keys are renamed.
9. **Estimated Complexity:** Low.

### Phase 2: Image Ingestion and Preprocessing
1. **Objective:** Implement safe loading, validation, EXIF orientation correction, aspect-preserving resizing, border padding, and full-resolution retention.
2. **Detailed Tasks:**
   - `src/preprocessing/loader.py`: Load from `Path`, `str`, or `bytes`/`BytesIO`; validate extension, buffer size, minimum dimensions ($\ge 64 \times 64$); apply `PIL.ImageOps.exif_transpose()` once; normalize `RGBA`/`LA`/`P`/16-bit/`L` to BGR `uint8`; capture `ImageMetadata`.
   - `src/preprocessing/transform.py`: Resize longest edge (`max(H, W) -> max_dimension`), track exact `(scale_x, scale_y)`, apply reversible border padding (`border_padding_px`) to help close frame-touching edges, plus grayscale conversion, Gaussian blur, and optional Bilateral/LAB/HSV helpers.
3. **Required Modules & Files:** `src/preprocessing/__init__.py`, `src/preprocessing/loader.py`, `src/preprocessing/transform.py`, `tests/unit/test_preprocessing.py`.
4. **Dependencies:** Phase 1.
5. **Expected Deliverables:** EXIF-safe loader, coordinate-tracked resizer/padder, preprocessing tests.
6. **Testing Strategy:** Test valid formats, corrupt/empty inputs, EXIF tags `1/3/6/8`, portrait/landscape aspect preservation, and working-to-full-res coordinate mapping ($\le 1\text{ px}$).
7. **Completion Criteria:** Full-res EXIF-corrected image preserved; coordinate round-trips verified; all tests pass.
8. **Potential Technical Risks:** Corrupt EXIF headers or channel order mismatches (`RGB` vs `BGR`).
9. **Estimated Complexity:** Medium.

### Phase 3: Edge Detection and Morphology
1. **Objective:** Implement classical multi-cue edge extraction and morphological operations.
2. **Detailed Tasks:**
   - `src/edge_detection/sobel.py`: Independent `Sobel` $G_x$ (`1,0`) and $G_y$ (`0,1`), gradient magnitude $\sqrt{G_x^2 + G_y^2}$, and orientation map.
   - `src/edge_detection/canny.py`: Fixed Canny, median/Otsu adaptive Canny, and multi-channel Canny fusion (Gray + LAB `L`/`a`/`b` + HSV `S`) for isoluminant backgrounds.
   - `src/morphology/operations.py`: `RECT`/`CROSS`/`ELLIPSE` kernel factory, `dilate`, `erode`, `open`, `close`, and controlled gap bridging.
3. **Required Modules & Files:** `src/edge_detection/__init__.py`, `sobel.py`, `canny.py`, `src/morphology/__init__.py`, `operations.py`, `tests/unit/test_edge_detection.py`, `test_morphology.py`.
4. **Dependencies:** Phase 1, Phase 2.
5. **Expected Deliverables:** Sobel, Canny (fixed/auto/multi-channel), and morphology modules + unit tests.
6. **Testing Strategy:** Verify gradient directions/magnitudes on synthetic step edges, auto-Canny lighting adaptability, and gap closure on broken edges.
7. **Completion Criteria:** Clean, deterministic `uint8` edge/morph outputs; all unit tests pass.
8. **Potential Technical Risks:** Over-dilation merging background clutter with the document perimeter.
9. **Estimated Complexity:** Medium.

### Phase 4: Document Boundary Detection
1. **Objective:** Extract valid quadrilateral boundary candidates anywhere in an image without center-cropping or largest-contour assumptions.
2. **Detailed Tasks:**
   - `src/detection/contours.py`: Extract contours (`RETR_LIST`, `RETR_EXTERNAL`) on padded edge maps; filter extreme noise (`< min_area_ratio`) and full-frame artifacts; distinguish edge-touching documents from cropped/clipped cases; generate quads via multi-$\epsilon$ `approxPolyDP` on raw contours and convex hulls (plus polygon simplification for 5–8 vertices).
   - `src/detection/line_quad.py`: `HoughLinesP` / `HoughLines` fallback clustering into two dominant orientation families and intersecting outer lines into candidate quads when edges are broken.
   - Geometric hard filters: 4 distinct vertices, convexity, non-self-intersection, minimum edge length, plausible interior angles.
3. **Required Modules & Files:** `src/detection/__init__.py`, `contours.py`, `line_quad.py`, `tests/unit/test_detection_candidates.py`.
4. **Dependencies:** Phase 2, Phase 3.
5. **Expected Deliverables:** Multi-strategy quad candidate generator handling center, edge, corner, portrait/landscape, and rotated sheets.
6. **Testing Strategy:** Test synthetic docs in all 9 spatial zones, `0°/90°/180°/270°` + tilted angles, broken edges (Hough path), and scenes with larger non-document distractor rectangles.
7. **Completion Criteria:** True document quad is reliably generated among candidates regardless of position or distractor size.
8. **Potential Technical Risks:** Spurious Hough intersections on dense text lines or striped tables.
9. **Estimated Complexity:** High.

### Phase 5: Candidate Ranking and Confidence Estimation
1. **Objective:** Rank candidate quads using position-invariant geometric/photometric evidence and estimate confidence to flag uncertain detections.
2. **Detailed Tasks:**
   - `src/detection/scoring.py`: Compute normalized `[0, 1]` features: boundary edge support, rectangularity (`contour_area / minAreaRect_area`), interior–exterior normal-strip contrast, angle orthogonality prior, bounded area prior (strictly preventing largest-contour dominance), and boundary-clipping flag.
   - Compute calibrated `confidence` score, `is_confident`, `needs_manual_review`, and human-readable diagnostic reasons.
   - Ensure weights are config-driven and empirically calibrated in Phase 11 (not arbitrary hard-coded heuristics).
3. **Required Modules & Files:** `src/detection/scoring.py`, `tests/unit/test_scoring.py`, updates to `config.yaml`.
4. **Dependencies:** Phase 4.
5. **Expected Deliverables:** Position-invariant ranker, confidence estimator, diagnostic explanations.
6. **Testing Strategy:** Feature-level unit tests; adversarial tests where larger background rectangles lose to smaller high-support corner documents; blank/cluttered scenes triggering `needs_manual_review = True`.
7. **Completion Criteria:** Accurate ranking without center/largest-contour bias; reliable uncertainty flagging.
8. **Potential Technical Risks:** Weight sensitivity across unseen desk textures.
9. **Estimated Complexity:** High.

### Phase 6: Corner Ordering and Perspective Transformation
1. **Objective:** Order 4 corners consistently under any tilt/rotation, calculate target portrait/landscape dimensions, warp full-resolution pixels via homography, and validate output geometry.
2. **Detailed Tasks:**
   - `src/detection/corners.py`: Centroid polar-angle clockwise sorting + top-left anchor rotation + shoelace signed-area winding verification; unpad & unscale coordinates back to full-res EXIF-corrected space.
   - `src/transformation/geometry.py`: Auto output dimensions from opposing edge lengths (`max(w_top, w_bot)`, `max(h_left, h_right)`) plus portrait/landscape-aware `A4`/`Letter` sizing.
   - `src/transformation/perspective.py`: `cv2.getPerspectiveTransform` + `cv2.warpPerspective` (`INTER_CUBIC`/`INTER_LINEAR`), explicit `0°/90°/180°/270°` `cv2.rotate`, and post-warp validation.
3. **Required Modules & Files:** `src/detection/corners.py`, `src/transformation/__init__.py`, `geometry.py`, `perspective.py`, `tests/unit/test_corners.py`, `test_transformation.py`.
4. **Dependencies:** Phase 2, Phase 4, Phase 5.
5. **Expected Deliverables:** Twist-proof corner orderer, full-res homography warper, rotation controls.
6. **Testing Strategy:** Shuffled corner permutations across extreme tilts/`0°–270°`; round-trip projective recovery checking corner error $< 2\text{ px}$ and collinearity guards.
7. **Completion Criteria:** Zero twisted warps; full-res portrait/landscape fidelity; all tests pass.
8. **Potential Technical Risks:** Near-collinear corners causing singular homography matrices (mitigated via pre-warp geometry checks).
9. **Estimated Complexity:** Medium.

### Phase 7: Image Enhancement
1. **Objective:** Implement classical enhancement pipelines to maximize scan readability.
2. **Detailed Tasks:**
   - `src/enhancement/filters.py` & `postprocess.py`: Implement `original`, `grayscale`, `clahe`, `adaptive_gaussian` (with resolution-scaled odd `block_size`), `otsu`, `brightness_contrast`, and classical `shadow_correction` (background illumination estimation & division).
3. **Required Modules & Files:** `src/enhancement/__init__.py`, `filters.py`, `postprocess.py`, `tests/unit/test_enhancement.py`.
4. **Dependencies:** Phase 1, Phase 6.
5. **Expected Deliverables:** Modular classical enhancement library + unit tests.
6. **Testing Strategy:** Verify output dtypes/channels, `{0, 255}` binary invariant, dynamic block scaling on high-res pages, and shadow-gradient correction on synthetic captures.
7. **Completion Criteria:** All enhancement modes verified; zero dependency on deep learning.
8. **Potential Technical Risks:** Speckle noise on blank margins under small adaptive `C` constants.
9. **Estimated Complexity:** Medium.

### Phase 8: Manual Document Adjustment
1. **Objective:** Build manual 4-corner validation, coordinate adjustment, rotation, reset, and perspective recalculation APIs in the headless engine.
2. **Detailed Tasks:**
   - `src/scanner/pipeline.py`: `DocumentScannerPipeline` (`detect_document`, `recalculate_from_corners`, `scan`, `reset_corners`) keeping full-res EXIF-corrected image cached for instant re-warps without re-running edge detection.
   - `validate_manual_corners`: Check bounds, minimum quad area, convexity, non-collinearity, returning descriptive errors.
   - `src/scanner/visualizer.py`: Pure OpenCV/Pillow rendering of numbered corner markers (`1: TL`, `2: TR`, `3: BR`, `4: BL`) and intermediate CV stage previews.
3. **Required Modules & Files:** `src/scanner/__init__.py`, `pipeline.py`, `visualizer.py`, `tests/unit/test_manual_adjustment.py`.
4. **Dependencies:** Phase 5, Phase 6, Phase 7.
5. **Expected Deliverables:** End-to-end orchestrator, manual validation/reset/recalculation engine, visual overlays.
6. **Testing Strategy:** Test invalid/collinear/out-of-bounds/crossed manual corners, reset fallback (`10%` inset rectangle), rotation + re-warp consistency.
7. **Completion Criteria:** Seamless auto-to-manual transition and fast recalculation; all tests pass.
8. **Potential Technical Risks:** User entering crossed corners (handled via validation + canonical reordering option).
9. **Estimated Complexity:** Medium.

### Phase 9: Streamlit Application
1. **Objective:** Build the interactive 8-section Streamlit web application cleanly decoupled from CV algorithms.
2. **Detailed Tasks:**
   - `app/main.py`, `app/state.py`, `app/components/` (`uploader.py`, `corner_editor.py`, `visualizers.py`), and `app/pages/` covering all 8 required sections:
     1. **Home**
     2. **Upload Document**
     3. **Document Detection**
     4. **Scan Document**
     5. **Enhancement**
     6. **Manual Adjustment**
     7. **Export**
     8. **Evaluation**
3. **Required Modules & Files:** `app/main.py`, `app/state.py`, `app/components/*.py`, `app/pages/*.py`, `tests/integration/test_app_imports.py`.
4. **Dependencies:** Phase 7, Phase 8, Phase 10 (for Export section wiring).
5. **Expected Deliverables:** Complete, responsive Streamlit web interface.
6. **Testing Strategy:** Import/smoke tests via `python -m pytest` + live UI verification via `streamlit run app/main.py`.
7. **Completion Criteria:** All 8 sections functional without crashes; zero `cv2` algorithm logic inside `app/`.
8. **Potential Technical Risks:** UI lag on slider changes (mitigated by `st.session_state` caching of EXIF-corrected full-res images and warped outputs).
9. **Estimated Complexity:** High.

### Phase 10: Export and Document Management
1. **Objective:** Implement PNG, JPEG, single-page PDF, and multi-page PDF export plus multi-page queue management.
2. **Detailed Tasks:**
   - `src/export/image_export.py`: PNG and JPEG export (bytes & file) with DPI metadata via Pillow.
   - `src/export/pdf_export.py`: Single-page and multi-page PDF generation via Pillow supporting native aspect, A4, or Letter fit-to-page layouts (handling mixed portrait/landscape pages cleanly).
   - `src/export/manager.py`: Multi-page scan session queue (add, reorder, rotate, delete, export combined PDF).
3. **Required Modules & Files:** `src/export/__init__.py`, `image_export.py`, `pdf_export.py`, `manager.py`, `tests/unit/test_export.py`.
4. **Dependencies:** Phase 6, Phase 7.
5. **Expected Deliverables:** Multi-format image & PDF exporter + queue manager.
6. **Testing Strategy:** Verify PNG/JPEG headers and DPI metadata, `%PDF-` header, multi-page PDF generation, mixed portrait/landscape page handling, and empty-input error handling.
7. **Completion Criteria:** Valid, printable outputs in all formats; all unit tests pass.
8. **Potential Technical Risks:** Large uncompressed multi-page PDFs (mitigated by configurable DPI/JPEG compression options).
9. **Estimated Complexity:** Medium.

### Phase 11: Dataset Evaluation and Performance Testing
*(Status: **Completed & Verified** — Frozen personal dataset `1.0.0` at `60` images; read-only `archives/` verified untouched across `27` files; `Exp1–Exp6` completed with `Exp6` finishing in `97.0 s`. Production scoring weights remain unchanged; consensus CV weights are not approved for production; clipped-document detection/manual-review limitations remain open. Full test suite: `608 passed`. See `docs/PHASE_11_FINAL_REPORT.md`.)*
1. **Objective:** Audit candidate datasets safely (without altering `archives/`), collect $\ge 50$ self-captured test images, run ablations, and quantify detection & runtime metrics.
2. **Detailed Tasks:**
   - Inspect `x3nm4cxr83-3.zip`, `DIR300`, `UVDoc_final.zip`, `DocReal.zip`, `original.zip`, and `SmartDoc-QA` via read-only scripts (checking annotation format, EXIF consistency, duplicates).
   - Capture and annotate $\ge 50$ personal test photos (`data/raw/personal_photos/`, `data/annotations/`) spanning all alignments, portrait/landscape, and `0°/90°/180°/270°` orientations.
   - Implement `src/scanner/evaluator.py` (IoU, corner error, runtime `ms`) and experiment scripts (`experiments/exp1..exp6/`), calibrating Phase 5 scoring weights empirically and storing outputs in `results/`.
3. **Required Modules & Files:** `src/scanner/evaluator.py`, `experiments/exp1..exp6/*`, `tests/unit/test_metrics.py`, `data/raw/personal_photos/*`, `data/annotations/*`, `results/*`.
4. **Dependencies:** Phase 7, Phase 8, Phase 10.
5. **Expected Deliverables:** Dataset audit report, 50+ annotated real photos, ablation tables/plots, calibrated weights, failure gallery.
6. **Testing Strategy:** Unit-test IoU and corner-error calculations on exact geometric fixtures before running benchmarks.
7. **Completion Criteria:** Verified benchmark metrics across positions/orientations; `archives/` untouched.
8. **Potential Technical Risks:** Annotation coordinate-space mismatch (e.g., `x3nm4cxr83-3.zip` raw vs. EXIF-corrected frames), mitigated via visual overlay verification per dataset.
9. **Estimated Complexity:** High.

### Phase 12: Final Testing, Optimization and Documentation
1. **Objective:** Execute full end-to-end verification, optimize classical pipeline latency, and finalize MCA documentation and demo materials.
2. **Detailed Tasks:** End-to-end integration tests (`tests/integration/test_pipeline_e2e.py`), stage-level profiling & CPU optimization, architecture/methodology/report docs in `docs/`, and final `README.md` / `PROJECT_STATUS.md` synchronization.
3. **Required Modules & Files:** `tests/integration/*.py`, `docs/*`, `README.md`, `docs/PROJECT_STATUS.md`.
4. **Dependencies:** Phases 0–11.
5. **Expected Deliverables:** Passing full test suite, benchmarked performance report, complete MCA documentation.
6. **Testing Strategy:** Full `python -m pytest` (`smoke`, `unit`, `integration`) + end-to-end Streamlit verification.
7. **Completion Criteria:** 100% pass rate, zero regressions on Phase 0 tests, all 16 functional requirements verified.
8. **Potential Technical Risks:** Edge-case regressions uncovered late (mitigated by phase-by-phase test gating).
9. **Estimated Complexity:** Medium.

---

## 4. Development Dependency Diagram & Implementation Order

```text
Phase 0 (Audit - Done)
  └─> Phase 1 (Types, Exceptions & config.yaml Fix)
        └─> Phase 2 (Ingestion, Validation & EXIF Correction)
              └─> Phase 3 (Sobel, Canny & Morphology)
                    └─> Phase 4 (Boundary & Quad Candidate Detection)
                          └─> Phase 5 (Candidate Ranking & Confidence)
                                └─> Phase 6 (Corner Ordering & Perspective Warp)
                                      ├─> Phase 7 (Image Enhancement)
                                      └─> Phase 10 (Image & PDF Export)
                                            └─> Phase 8 (Manual Adjustment & Pipeline Orchestrator)
                                                  └─> Phase 9 (8-Section Streamlit App)
                                                        └─> Phase 11 (Dataset Evaluation & 50+ Personal Photos)
                                                              └─> Phase 12 (Final Testing, Optimization & Docs)
```

**Recommended Implementation Order:** Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7 → Phase 10 → Phase 8 → Phase 9 → Phase 11 → Phase 12 *(building Phase 10 before/alongside Phase 8–9 ensures the Export tab works end-to-end immediately upon Phase 9 completion)*.

---

## 5. Project Milestones

| Milestone | Phases | Exit Criteria |
| :--- | :--- | :--- |
| **M1: Contracts & EXIF-Safe Ingestion** | Phases 0–2 | Typed contracts, fixed `config.yaml`, EXIF-normalized full-res & scaled loader tested. |
| **M2: Position-Invariant Geometry Engine** | Phases 3–6 | Multi-cue detection, justified candidate scoring, twist-proof ordering, full-res homography. |
| **M3: Complete Headless Scanner SDK** | Phases 7, 8, 10 | All enhancement modes, manual override/reset, and PNG/JPEG/PDF export passing unit tests. |
| **M4: 8-Section Streamlit Web App** | Phase 9 | Interactive web app running cleanly with manual adjustment & batch PDF export. |
| **M5: Empirical Benchmark & MCA Delivery** | Phases 11–12 | Verified dataset + 50+ personal photo benchmarks, optimized CPU latency, complete docs. |

---

## 6. Preserved Existing Files

The following existing files must be preserved (never deleted; `archives/` never modified):
- Root config & governance: `.gitignore`, `pytest.ini`, `requirements.txt`, `README.md`, `config.yaml` *(keys refined carefully in Phase 1 without breaking existing top-level keys)*.
- Implemented utilities & tests: `src/utils/__init__.py`, `src/utils/config.py`, `src/utils/environment.py`, `src/utils/logger.py`, `src/utils/paths.py`, `tests/unit/test_config.py`, `tests/unit/test_environment.py`, `tests/unit/test_logger.py`, `tests/unit/test_paths.py`, `tests/unit/test_smoke.py`, and all existing `__init__.py` package markers.
- Documentation: `docs/PROJECT_STATUS.md`, `documents/Document_Scanner_Software_Requirements_Specification.docx`.
- Entire `archives/` folder (strict read-only): `Dataset SmartDoc-QA.zip`, `DocReal.zip`, `UVDoc_final.zip`, `original.zip`, `x3nm4cxr83-3.zip`, `DIR300/dist-20261129T101250Z-1-001.zip`, `DIR300/dist-20261129T101250Z-1-002.zip`, all existing `archives/*.py` scripts, `archives/*.csv`, `archives/*.txt`, and `archives/smartdoc_qa_contact_sheets/*.jpg`.

---

## 7. Decisions Requiring User Approval Before Phase 1

1. **Sequential Phase Execution Order:** Approve starting strictly with **Phase 1** only, and building **Phase 10 (Export)** right before **Phase 9 (Streamlit App)** so the Export UI connects directly to a tested backend.
2. **Phase 1 `config.yaml` Fixes:** Approve correcting `sobel` (`dx: 1, dy: 1` → separate `dx_order`/`dy_order`), longest-edge resizing (`max_dimension: 1080`), lowering `min_contour_area_ratio` to `0.03` for small corner-positioned documents, and switching `adaptive_threshold` to dynamic resolution-scaled `block_size`.
3. **Manual Corner Editor Without Extra Dependencies:** Confirm implementing manual corner adjustment using Streamlit native coordinate inputs/sliders, fine-nudge buttons, rotation/reset buttons, and numbered `TL/TR/BR/BL` visual overlays instead of installing extra third-party JS canvas packages.
4. **Edge-Touching vs. Partially Cropped Behavior:** Confirm treating cleanly edge-touching documents as solvable (via border padding + Hough fallback + UI notice) while flagging severely clipped documents missing corners as `needs_manual_review = True`.
5. **Documentation Roadmap Sync:** Confirm updating `README.md` and `docs/PROJECT_STATUS.md` from the older 11-phase table to this 13-phase Master Roadmap.
