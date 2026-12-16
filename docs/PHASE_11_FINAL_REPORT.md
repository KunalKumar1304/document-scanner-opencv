# Phase 11 Final Report — Dataset Evaluation & Performance Testing

**Project:** Document Scanner Application Using Edge Detection and Perspective Transformation (Strictly Classical CV)
**Date Completed:** 2026-12-16
**Status:** Completed & Verified (`Exp1–Exp6` complete; `Exp6` accepted with documented caveats)

---

## 1. Executive Summary

Phase 11 audited the external read-only archives, verified external coordinate conventions, built and froze a 60-image real-world smartphone benchmark (`personal_smartphone_documents` v`1.0.0`), implemented a contract-safe evaluation engine ([evaluator.py](file:///d:/MCA/3rd/Projects/Project1_CV/Document%20Scanner%20App/src/scanner/evaluator.py)), and executed six controlled classical experiments (**Exp1–Exp6**).

Key governance outcome:
- **Production scoring weights in `config.yaml` remain unchanged** (`edge_support=0.35`, `rectangularity=0.25`, `contrast=0.20`, `angle_orthogonality=0.10`, `area_prior=0.10`).
- **Exp6 CV consensus weights are NOT approved for production** because out-of-fold localization improvements over production weights were small and statistically non-significant ($p = 1.0$, $N = 56$ grouped standard images), and linear weight re-tuning does not resolve cluttered-background or clipped-document failure modes.
- **Cluttered-scene localization headroom and clipped-document `needs_manual_review` flagging remain open limitations** carried forward for Phase 12 assessment.

---

## 2. Dataset Audit, Verification & Frozen Benchmark

1. **Read-Only Archive Audit ([dataset_audit_report.md](file:///d:/MCA/3rd/Projects/Project1_CV/Document%20Scanner%20App/results/dataset_audit_report.md)):**
   - Inspected `archives/` (`27` files, `52,313,466,152` bytes) read-only without extraction or modification (`sha256_verified=True`).
   - Classified `x3nm4cxr83-3` as candidate `4_corner_flat_eval`; classified `Dataset SmartDoc-QA`, `UVDoc_final`, `DocReal`, `original`, and `DIR300` as `enhancement_stress_only`.
2. **External Annotation Verification ([external_annotation_verification_report.md](file:///d:/MCA/3rd/Projects/Project1_CV/Document%20Scanner%20App/results/external_annotation_verification_report.md)):**
   - Audited `1,094` paired candidates in `x3nm4cxr83-3.zip`: verified `526` samples (`96` individually verified + `430` stratum-supported) and quarantined `567` unresolved/missing-EXIF samples (`510` resolved in `corrected_direct`, `7` in `raw_transformed`, `10` in `missing_exif_visual_identity`).
3. **Frozen Personal Benchmark ([personal_dataset_freeze_report.md](file:///d:/MCA/3rd/Projects/Project1_CV/Document%20Scanner%20App/results/metrics/personal_dataset_freeze_report.md)):**
   - **Dataset:** `personal_smartphone_documents`, version `1.0.0`, status `frozen`.
   - **Counts:** **`60` total real smartphone photographs** = **`56` standard 4-corner documents** (`is_clipped=false`, `1` boundary-touching) + **`4` clipped multi-vertex captures** (`is_clipped=true`, strictly excluded from standard 4-corner IoU/MCE metrics).
   - **Integrity:** `60/60` image/annotation/EXIF checks passed (`0` duplicates, `dHash <= 5` near-duplicates `0`, manifest SHA-256 `6a3660656ef5182da6b060688e33f2ce6ef411aaadd510a1a172f4d82dbaa617`).

---

## 3. Summary of Experiments Exp1–Exp5

All ablations varied one subsystem at a time against the production baseline (`56` standard + `4` clipped segregated):

| Exp | Focus | Arms | Baseline Metrics (56 Standard) | Best Classical Configuration & Metrics | Key Takeaway |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **Exp1** | Sobel vs. Canny Edge Extractors | `8` | `canny_multi_adaptive_median`: `mean_iou=0.7561`, `Acc@0.85=0.625` | `canny_multi_adaptive_otsu`: `mean_iou=0.7902`, `Acc@0.85=0.7143`, `valid=1.000`, `ms=56.37` | Multi-channel Otsu fusion eliminates fallback failures (`0%`) and cuts runtime vs. adaptive median |
| **Exp2** | Canny Threshold & Aperture Ablation | `19` | `canny_median_multi_s033`: `mean_iou=0.7561`, `Acc@0.85=0.625` | `canny_otsu_multi_ap3_l1`: `mean_iou=0.7902`, `Acc@0.85=0.7143`, `MCE=382.61 px`, `ms=59.37` | `aperture_size=3` with L1 gradient preserves precision; `aperture_size=5` floods edges and collapses accuracy (`0.056–0.058`) |
| **Exp3** | Blur Smoothing & Front-End Tuning | `16` | `blur=[5,5]`, `adaptive_median` (`0.7561` IoU) | `blur_otsu_k3_auto` (`blur=[3,3]`, `adaptive_otsu` 5-ch): `mean_iou=0.8534`, `Acc@0.85=0.750`, `MCE=250.28 px`, `ms=61.06` | Lighter `[3,3]` blur retains weak document border edges lost under `[5,5]`, raising IoU by `+0.0972` |
| **Exp4** | Morphological Kernels & Sequences | `21` | Reference Exp3 (`0.8534` IoU) | `morph_otsu_k3_close_rect_5_i2`: `mean_iou=0.8534`, `Acc@0.85=0.750`, `ms=56.53` (vs. `0.6744` with no closing) | Closing `RECT [5,5]`, 2 iters is critical to bridge perimeter gaps (`+0.1790` vs. unclosed); opening/erosion degrade quads |
| **Exp5** | Track A Enhancement & Track B Pre-Conditioning | `22` (A) + `6` (B) | Track B native `0.7561` IoU; Exp3 ref `0.8534` IoU (`Acc@0.85=0.750`) | Track A: `enh_adap_dyn_c15` (`grad_corr=0.8236`, `speckles/MP=52.6`), `enh_adap_despeckle` (`0.0 speckles/MP`); Track B: `det_pre_clahe_otsu_k3` (`mean_iou=0.8560`, `Acc@0.85=0.7857`) | Pre-detection CLAHE slightly improves `Acc@0.85` (`+0.036`), while pre-detection shadow correction hurts edge localization; on `SmartDoc` stress (`n=60`), dynamic block sizing prevents the `11/60` blank failures seen with fixed block `15` |

---

## 4. Exp6 — Candidate Scoring Weight Tuning, Nested CV & Threshold Study

- **Execution Runtime:** **`97.0 s`** (`29.55 s` feature caching + `0.61 s` grouped nested CV + `50.96 s` 5-arm full pipeline verification) on `60` frozen images (`56` standard + `4` clipped).
- **Search Space & Parity:** Deterministic simplex lattice (`1,431` vectors, step `0.05`) reduced via Farthest-First integer $L_2$ to `300` representative vectors (covering radius $L_2 \le 0.07071$). All 4 cached-vs-live parity checks passed (`max_iou_diff = 0.0`, `flag_mismatches = 0`).

### 4.1 Grouped Nested Cross-Validation (`5 repeats × 4 outer × 3 inner`, Primary `dHash <= 5`)

| Front-End | Primary OOF Mean IoU | Primary OOF `Acc@0.85` | Paired $\Delta\text{IoU}$ vs. Prod [95% CI] | Exact McNemar / Wilcoxon $p$ | `dHash <= 10` (51 Groups) Mean IoU | `56`-Fold LOOCV Mean IoU | Reduced vs. Full Lattice In-Sample IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp3_otsu_k3`** | `0.8713` (`std=0.0057`) | `0.750` (`std=0.000`) | `+0.0179` (`[0.0000, +0.0508]`) | `1.0` / `1.0` | `0.8713` | `0.8684` | `0.8952` vs. `0.8952` (`gap=0.0000`) |
| **`pre_clahe_otsu_k3`** | `0.8565` (`std=0.0003`) | `0.800` (`std=0.007`) | `+0.0006` (`[~0.0000, +0.0017]`) | `1.0` / `1.0` | `0.8572` | `0.8567` | `0.8710` vs. `0.8719` (`gap=0.0009`) |

- **Consensus Weights (Descriptive / Diagnostic Only — NOT Approved for Production):**
  - Production baseline (kept active): `edge_support=0.35, rectangularity=0.25, contrast=0.20, angle_orthogonality=0.10, area_prior=0.10`
  - `exp3_otsu_k3` consensus (mode across `4` outer selections): `edge_support=0.15, rectangularity=0.40, contrast=0.10, angle_orthogonality=0.10, area_prior=0.25`
  - `pre_clahe_otsu_k3` consensus (mode across `3` outer selections): `edge_support=0.15, rectangularity=0.25, contrast=0.35, angle_orthogonality=0.00, area_prior=0.25`

### 4.2 Full Pipeline Comparison (56 Standard Images)

| Pipeline Arm | Role | Valid Rate | Fallback Rate | Mean IoU | Median IoU | `Acc@0.75` | `Acc@0.85` | `Acc@0.90` | MCE (px) / NMCE | Total Mean (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pipe_native_baseline_prod_w`** | Reference baseline | `0.964` | `0.036` | `0.7561` | `0.9752` | `0.679` | `0.625` | `0.625` | `401.37` / `0.0787` | `129.54` |
| **`pipe_exp3_otsu_k3_prod_w`** | Reference Exp3 | `1.000` | `0.000` | `0.8534` | `0.9857` | `0.839` | `0.750` | `0.750` | `250.28` / `0.0491` | `98.98` |
| **`pipe_pre_clahe_otsu_k3_prod_w`** | Reference Exp5 CLAHE | `1.000` | `0.000` | `0.8560` | `0.9861` | `0.839` | `0.786` | `0.786` | `249.37` / `0.0489` | `106.00` |
| **`pipe_exp3_otsu_k3_cv_consensus_w`** | Diagnostic/descriptive | `1.000` | `0.000` | `0.8952` | `0.9857` | `0.875` | `0.750` | `0.750` | `123.75` / `0.0243` | `95.43` |
| **`pipe_pre_clahe_otsu_k3_cv_consensus_w`** | Diagnostic/descriptive | `1.000` | `0.000` | `0.8710` | `0.9861` | `0.857` | `0.804` | `0.786` | `201.90` / `0.0396` | `107.20` |

### 4.3 Oracle Diagnostics, Threshold Sensitivity & Clipped Safety

- **Oracle Headroom (`56` standard images):** Both tuned front-ends achieved `zero_candidate_count = 0`. Mean ranking headroom above production weights was `+0.0647` (`0.9181` vs. `0.8534`) on `exp3_otsu_k3` (`5` images with headroom `> 0.05`) and `+0.0408` (`0.8968` vs. `0.8560`) on `pre_clahe_otsu_k3` (`4` images `> 0.05`). In cluttered backgrounds (`n=12`), production IoU was `0.4407` vs. oracle `0.7412` on `exp3_otsu_k3` (`0.3992` vs. `0.5896` on `pre_clahe_otsu_k3`).
- **Threshold Sensitivity (`224` rows):** Tightening `confident_threshold` to `0.65–0.70` with `review_threshold=0.40, min_margin=0.03` cuts `false_confident_lt075_rate` under production weights from `4.65%` (`2/43`) to `2.56%` (`1/39`) on `exp3_otsu_k3` and from `6.00%` (`3/50`) to `2.56%` (`1/39`) on `pre_clahe_otsu_k3`, trading confident coverage (`0.768/0.893` → `0.696`).
- **Clipped-Image Safety (`4` clipped images):** Standard 4-corner metrics excluded these properly (`standard_4_corner_metrics_excluded=True`), but across all 5 arms **`det_is_clipped = 0/4`** and `1–2/4` clipped captures (`1` on pre-CLAHE / consensus arms, `2` on native and `exp3` prod arms) still passed automatic thresholds without `needs_manual_review = True`. Under `pre_clahe_otsu_k3`, `personal_0055` hit `fallback_failure` (`1/4`).

---

## 5. Limitations & Phase 12 Recommendations

1. **Unresolved Clipped-Document Detection / Review Flagging:** `is_clipped` was never triggered on the `4` clipped samples during full-pipeline execution, leaving `1–2/4` clipped sheets unflagged for manual review. Investigate clipping heuristics / border-proximity logic in Phase 12 without regressing standard boundary-touching documents.
2. **Cluttered-Scene Localization Ceiling:** Even under oracle candidate selection, cluttered backgrounds cap mean IoU at `0.59–0.74` (`exp3_otsu_k3` cluttered OOF `Acc@0.85 = 0.0`), showing structural limits of pure edge/contour/Hough quad extraction on high-clutter scenes rather than weighting alone.
3. **Production Weight Stability Decision:** Keep existing `config.yaml` production weights unchanged; future weight tuning should only revisit once candidate generation improves on cluttered captures and sample size expands beyond `N=56`.

---

## 6. Final Verification & Integrity Statement

- **Full Pytest Suite:** **`608 passed` in `119.20s` (`0 failed, 0 skipped`)** (`21 smoke`, `484 unit`, `39 integration`).
- **Manifest Integrity:** `60/60` (`personal_dataset_manifest.json` SHA-256 `6a3660656ef5182da6b060688e33f2ce6ef411aaadd510a1a172f4d82dbaa617`).
- **Archives & Prior Artifacts:** All `27` files in `archives/` and all `441` Exp1–Exp5 artifacts verified unchanged; `src/`, `app/`, `config.yaml`, and `data/` untouched during Phase 11 closure.
