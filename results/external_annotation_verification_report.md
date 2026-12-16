# Phase 11 — Step 3 External Annotation Verification Report

- **Target Archive:** `archives/x3nm4cxr83-3.zip` (`x3nm4cxr83-3`)
- **Archives Integrity Verified:** `True` (`sha256_verified=True`, `27` files, `52,313,466,152` bytes)
- **Paired Candidates / Unmatched or Nonstandard:** `1094` / `708`

## 1. CSV Schema & EXIF Stratum Summary

- **Observed CSV Schemas:** `{'cols=8,header=False,rows=1': 23, 'cols=9,header=False,rows=1': 1071}`
- **EXIF Strata (tag 274 kept separate from `missing_exif`):** `{'missing_exif': 548, 'orientation_1': 232, 'orientation_3': 28, 'orientation_6': 269, 'orientation_8': 17}`
- **Machine Bounds Diagnostics:** `{'both': 817, 'corrected_only': 243, 'neither': 29, 'raw_only': 5}`
- **Machine Validation Counts:** `{'excluded_invalid_geometry': 29, 'valid_geometry_unresolved_space': 1065}`

## 2. Two-Stage Review & Final Eligibility

- **Final Eligibility Counts:** `{'excluded_invalid_geometry': 29, 'excluded_visual_mismatch': 1, 'quarantined_unresolved_space': 538, 'verified_individual': 96, 'verified_stratum_inferred': 430}`
- **Review Coverage Counts:** `{'individually_visually_reviewed': 97, 'stratum_convention_supported': 430, 'unreviewed_quarantined': 567}`
- **Resolved Coordinate Hypotheses:** `{'corrected_direct': 510, 'missing_exif_visual_identity': 10, 'raw_transformed': 7, 'unresolved': 567}`
- **Stratum Consensus (Explicit EXIF 1/3/6/8 only):** `{'orientation_1::both': 'corrected_direct', 'orientation_3::both': 'corrected_direct', 'orientation_6::corrected_only': 'corrected_direct', 'orientation_6::raw_only': 'raw_transformed', 'orientation_8::both': 'corrected_direct', 'orientation_8::corrected_only': 'corrected_direct'}`
- **Pixel-Index `[0, W-1]` vs Pixel-Edge `[0, W]` Fit (Verified Samples):** `{'fits_pixel_index_0_to_w_minus_1': 523, 'fits_pixel_edge_only_w_minus_1_to_w': 3}`

## 3. Duplicate Linkage & Provenance

- **Exhaustive Intra-Archive Clusters (`x3nm4cxr83-3`):** `19`
- **Global Per-Member Cross-Archive Index Available:** `False` (Step 2 `pairs_output_truncated=True`)
- **Step 2 Cross-Archive Clusters Involving `x3nm4cxr83-3`:** `11`
- **Unmatched Cross-Archive Status:** `unknown/unverified`

## 4. Artifact Paths

- `results/external_annotation_verification_report.md` (tracked)
- `results/metrics/external_machine_candidates.json` & `.csv` (gitignored, immutable Stage 1)
- `results/metrics/external_visual_review_log.json` & `.csv` (gitignored, human visual-review ledger)
- `results/metrics/external_eval_manifest.json` & `.csv` (gitignored, compiled Stage 2 manifest)
- `results/comparisons/step3_external_verification/` (gitignored, 3-panel overlays & contact sheets)
