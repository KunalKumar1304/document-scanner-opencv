# Phase 11 — Step 2 Read-Only Dataset Archive Audit Report

**Notice:** This report summarizes structural, EXIF, duplicate, security, and pairing findings from a strict read-only audit of `archives/`. No archives were extracted or modified. Any dataset marked `4_corner_flat_eval` is **candidate geometric evaluation data pending Step 3 visual verification** — not verified ground truth.

## 1. Pre-Audit vs. Post-Audit `archives/` Integrity Verification

- **Integrity Verified:** `True`
- **SHA-256 Verified Across All Files:** `True`
- **Pre / Post File Count:** `27` / `27`
- **Pre / Post Total Bytes:** `52,313,466,152` / `52,313,466,152`

## 2. Per-Archive Inventory & Classification

| Archive ID | Family | Members | Images (`processed`) | Annotations (`processed`/`header_only`) | EXIF (`1`/`3`/`6`/`8`/other/miss) | `>20 MiB` Images | Subset Status | Classification |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- | :--- |
| `x3nm4cxr83-3` | `x3nm4cxr83-3` | 2896 | 1094 (2202 total ok) | 1108 | `232/28/269/17/0/548` | 0 | `archive_level_fallback` | `4_corner_flat_eval` |
| `Dataset_SmartDoc-QA` | `SmartDoc-QA` | 29884 | 4280 (29873 total ok) | 25590 | `4267/0/0/0/0/13` | 0 | `archive_level_fallback` | `enhancement_stress_only` |
| `UVDoc_final` | `UVDoc_final` | 182480 | 94082 (70915 total ok) | 80322 | `0/0/0/0/0/46882` | 0 | `archive_level_fallback` | `enhancement_stress_only` |
| `DocReal` | `DocReal` | 251 | 250 (249 total ok) | 0 | `0/0/0/0/0/249` | 8 | `resolved_subsets` | `enhancement_stress_only` |
| `original` | `original` | 130 | 130 (130 total ok) | 0 | `100/0/30/0/0/0` | 0 | `archive_level_fallback` | `enhancement_stress_only` |
| `DIR300_part1` | `DIR300` | 150 | 150 (150 total ok) | 0 | `0/0/0/0/0/150` | 0 | `archive_level_fallback` | `enhancement_stress_only` |
| `DIR300_part2` | `DIR300` | 150 | 150 (150 total ok) | 0 | `0/0/0/0/0/150` | 1 | `archive_level_fallback` | `enhancement_stress_only` |

## 3. Dataset Family Aggregation

| Dataset Family | Family Classification | Atomic Subset Classifications Present | Notes |
| :--- | :--- | :--- | :--- |
| `DIR300` | `enhancement_stress_only` | `enhancement_stress_only` | Preserved for enhancement stress testing / non-quad evaluation. |
| `DocReal` | `enhancement_stress_only` | `enhancement_stress_only` | Preserved for enhancement stress testing / non-quad evaluation. |
| `SmartDoc-QA` | `enhancement_stress_only` | `enhancement_stress_only` | Preserved for enhancement stress testing / non-quad evaluation. |
| `UVDoc_final` | `enhancement_stress_only` | `enhancement_stress_only` | Preserved for enhancement stress testing / non-quad evaluation. |
| `original` | `enhancement_stress_only` | `enhancement_stress_only` | Preserved for enhancement stress testing / non-quad evaluation. |
| `x3nm4cxr83-3` | `4_corner_flat_eval` | `4_corner_flat_eval` | Candidate 4-corner labels require Step 3 visual verification. |

## 4. Duplicate & Near-Duplicate Summary

- **Exact SHA-256 Pairs:** `1,098,984,422`
- **dHash Exact Pairs ($d_H = 0$):** `52,121`
- **dHash Near-Duplicate Pairs ($1 \le d_H \le 5$):** `711,078`
- **Cross-Archive Pairs:** `179,024`
- **Emitted CSV Pair Rows:** `100,000` (truncated=`True`)
- **Candidate Connected Clusters:** `957` (`754` fully pairwise-verified cliques, `203` transitive chains)

## 5. Admission Control, Safety Skips & Compatibility Probes

- **`x3nm4cxr83-3`:** processing=`{'processed': 2202, 'unsupported_format': 694}`, subset_fallback=`single_or_flat_directory_layout`
  - Probe `All My Dataset/(1).jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `All My Dataset/(102).jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `All My Dataset/(1042).jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
- **`Dataset_SmartDoc-QA`:** processing=`{'processed': 29873, 'unsupported_format': 11}`, subset_fallback=`ambiguous_root_and_subdirectory_boundaries`
  - Probe `Dataset SmartDoc-QA/Captured_Images/Nokia_phone/Images/M_Img_WP_D10_L2_r35_a-10_b-5.jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `Dataset SmartDoc-QA/Captured_Images/Nokia_phone/Images/M_Img_WP_D10_L3_r35_a-10_b5.jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `Dataset SmartDoc-QA/Captured_Images/Nokia_phone/Images/M_Img_WP_D10_L4_r35_a-5_b10_Mb2.jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
- **`UVDoc_final`:** processing=`{'corrupt_member': 9072, 'header_only': 23854, 'invalid_annotation': 24033, 'invalid_image': 46883, 'processed': 70915, 'unsupported_format': 7723}`, subset_fallback=`ambiguous_root_and_subdirectory_boundaries`
  - Probe `UVDoc_final/img/00000.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `UVDoc_final/img/00024.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `UVDoc_final/img/00049.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
- **`DocReal`:** processing=`{'processed': 249, 'skipped_pixel_limit': 1, 'unsupported_format': 1}`
  - Probe `DocReal/distorted/10_1.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `DocReal/distorted/16_1.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `DocReal/distorted/21_2.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `DocReal/scanned/42.png`: status=`passed_with_raised_limit`, 20MB=`rejected_expected_20mb_cap`, 100MB=`passed`
  - Probe `DocReal/scanned/43.png`: status=`passed_with_raised_limit`, 20MB=`rejected_expected_20mb_cap`, 100MB=`passed`
- **`original`:** processing=`{'processed': 130}`, subset_fallback=`single_or_flat_directory_layout`
  - Probe `original/10_1.jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `original/21_1.jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `original/32_2.jpg`: status=`passed`, 20MB=`passed`, 100MB=`passed`
- **`DIR300_part1`:** processing=`{'processed': 150}`, subset_fallback=`single_or_flat_directory_layout`
  - Probe `dist/1.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `dist/145.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `dist/186.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
- **`DIR300_part2`:** processing=`{'processed': 150}`, subset_fallback=`single_or_flat_directory_layout`
  - Probe `dist/10.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `dist/14.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `dist/191.png`: status=`passed`, 20MB=`passed`, 100MB=`passed`
  - Probe `dist/233.png`: status=`passed_with_raised_limit`, 20MB=`rejected_expected_20mb_cap`, 100MB=`passed`

## 6. Generated Output Artifacts

- `results/dataset_audit_report.md` (tracked)
- `results/metrics/dataset_audit.json` (gitignored)
- `results/metrics/dataset_audit_inventory.csv` (gitignored)
- `results/metrics/dataset_audit_duplicates_pairs.csv` (gitignored)
- `results/metrics/dataset_audit_duplicates_clusters.csv` (gitignored)
- `results/metrics/dataset_audit_pairing.csv` (gitignored)
- `results/metrics/dataset_audit_errors.csv` (gitignored)
