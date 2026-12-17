# Phase 12.4 — Step 1: CPU Performance Benchmark Report

- **Phase:** `12.4-step1`
- **Schema Version:** `1.0.0`
- **Timestamp (UTC):** `2026-12-16T23:05:13Z`
- **Git Commit:** `77546a2a9d76c45c31bf7e44b422f386092a183e`
- **Platform:** `Windows-11-10.0.26300-SP0` | CPU logical cores: `12`
- **Python:** `3.13.15` | OpenCV threads: `12`
- **Policy:** warm-up `2`, measured `10` (heavy `5`), percentiles `linear`

## 1. Workload Timing Summary (ms)

| Workload / Variant | N (Fail) | Median (ms) | Mean (ms) | Std (ms) | IQR (ms) | P95 (ms) | Min–Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W01_small_syn` | 10 (0) | 34.16 | 34.49 | 0.78 | 1.26 | 35.63 | 33.58–35.75 |
| `W02_medium_syn` | 10 (0) | 64.44 | 64.79 | 1.35 | 1.78 | 66.56 | 62.51–66.58 |
| `W03_large_syn` | 10 (0) | 96.89 | 96.85 | 1.56 | 2.54 | 99.02 | 94.75–99.44 |
| `W04_xlarge_syn` | 5 (0) | 138.21 | 137.90 | 1.22 | 1.48 | 139.01 | 136.07–139.05 |
| `W05_off_center` | 10 (0) | 108.25 | 108.41 | 1.12 | 1.58 | 110.02 | 106.91–110.23 |
| `W07_boundary_touch` | 10 (0) | 58.40 | 58.44 | 0.51 | 0.40 | 59.19 | 57.54–59.41 |
| `W08_clipped_fallback` | 10 (0) | 76.71 | 76.78 | 1.75 | 1.16 | 79.26 | 73.59–80.53 |
| `W06-A_rotated_det` | 0 (10) | null | null | null | null | null | null–null |
| `W06-B_exif_norm` | 10 (0) | 32.22 | 32.59 | 1.52 | 1.01 | 34.87 | 30.63–36.46 |
| `W06-C_post_rotate:rotate_90_enhance_false` | 10 (0) | 11.56 | 11.53 | 0.22 | 0.18 | 11.86 | 11.17–11.97 |
| `W06-C_post_rotate:rotate_90_enhance_true` | 10 (0) | 31.08 | 30.95 | 0.43 | 0.63 | 31.46 | 30.25–31.53 |
| `W09_enhancement_sweep:original` | 10 (0) | 2.71 | 2.73 | 0.07 | 0.05 | 2.86 | 2.66–2.88 |
| `W09_enhancement_sweep:grayscale` | 10 (0) | 0.96 | 0.95 | 0.06 | 0.11 | 1.03 | 0.86–1.03 |
| `W09_enhancement_sweep:clahe` | 10 (0) | 23.62 | 23.64 | 0.18 | 0.21 | 23.92 | 23.37–24.00 |
| `W09_enhancement_sweep:adaptive_gaussian` | 10 (0) | 19.28 | 19.41 | 0.42 | 0.25 | 20.13 | 18.94–20.38 |
| `W09_enhancement_sweep:otsu` | 10 (0) | 6.56 | 6.54 | 0.06 | 0.08 | 6.63 | 6.46–6.66 |
| `W09_enhancement_sweep:brightness_contrast` | 10 (0) | 1.58 | 1.59 | 0.05 | 0.06 | 1.66 | 1.52–1.67 |
| `W09_enhancement_sweep:shadow_corrected` | 10 (0) | 131.54 | 132.76 | 3.75 | 4.09 | 138.64 | 128.42–141.35 |
| `W09_enhancement_sweep:adaptive_gaussian_despeckle` | 10 (0) | 36.49 | 36.49 | 0.66 | 0.84 | 37.49 | 35.62–37.60 |
| `W09_enhancement_sweep:otsu_despeckle` | 10 (0) | 24.14 | 24.06 | 0.70 | 1.17 | 24.88 | 23.08–24.88 |
| `W09_enhancement_sweep:adaptive_gaussian_shadow` | 10 (0) | 153.64 | 154.24 | 3.26 | 5.39 | 158.80 | 149.98–159.49 |
| `W09_enhancement_sweep:otsu_shadow` | 10 (0) | 137.97 | 139.00 | 3.01 | 3.17 | 144.18 | 136.28–145.26 |
| `W09_enhancement_sweep:clahe_shadow` | 10 (0) | 158.21 | 159.02 | 2.28 | 3.30 | 162.22 | 155.67–162.79 |
| `W10_manual_recalc:preserve_inter_linear` | 10 (0) | 38.70 | 38.68 | 0.57 | 0.88 | 39.43 | 37.89–39.66 |
| `W10_manual_recalc:auto_inter_linear` | 10 (0) | 43.33 | 43.39 | 0.46 | 0.65 | 44.04 | 42.66–44.06 |
| `W10_manual_recalc:preserve_inter_cubic` | 10 (0) | 46.80 | 46.91 | 0.76 | 0.82 | 48.16 | 46.14–48.50 |
| `W11_export_suite:png_memory` | 10 (0) | 112.85 | 114.28 | 2.97 | 3.84 | 119.03 | 111.54–120.75 |
| `W11_export_suite:jpeg_memory` | 10 (0) | 56.25 | 56.91 | 2.26 | 3.77 | 60.04 | 54.23–60.12 |
| `W11_export_suite:pdf_1page_memory` | 10 (0) | 119.87 | 121.26 | 2.55 | 4.49 | 124.67 | 118.52–124.77 |
| `W11_export_suite:pdf_5page_memory` | 10 (0) | 607.12 | 605.00 | 5.23 | 5.80 | 609.96 | 595.90–610.65 |
| `W11_export_suite:png_disk` | 10 (0) | 115.77 | 117.43 | 3.78 | 2.87 | 124.12 | 114.00–125.76 |
| `W11_export_suite:jpeg_disk` | 10 (0) | 59.65 | 59.88 | 1.31 | 1.12 | 61.73 | 57.22–61.94 |
| `W11_export_suite:pdf_1page_disk` | 10 (0) | 123.14 | 123.96 | 2.67 | 3.48 | 127.98 | 120.37–128.29 |
| `W11_export_suite:pdf_5page_disk` | 10 (0) | 610.79 | 611.60 | 8.53 | 12.73 | 624.84 | 603.16–625.12 |
| `W12_real_sample:personal_0001` | 5 (0) | 229.03 | 229.06 | 2.30 | 1.21 | 231.97 | 226.43–232.67 |
| `W12_real_sample:personal_0008` | 5 (0) | 197.02 | 197.72 | 2.57 | 3.82 | 200.88 | 195.24–201.23 |
| `W12_real_sample:personal_0002` | 5 (0) | 212.37 | 214.27 | 4.00 | 6.16 | 219.19 | 210.70–219.64 |
| `W12_real_sample:personal_0040` | 5 (0) | 183.37 | 182.22 | 4.53 | 6.77 | 186.99 | 176.74–187.45 |
| `W12_real_sample:personal_0007` | 5 (0) | 214.41 | 215.43 | 2.87 | 4.97 | 218.70 | 212.62–218.84 |
| `W12_real_sample:personal_0016` | 5 (0) | 221.67 | 221.29 | 3.37 | 2.05 | 223.96 | 215.61–224.06 |

## 2. Windows Process Memory Profiles (Isolated Fresh Subprocesses)

*Note: `PrivateUsage` delta measures current committed private memory change (not peak private memory).*

| Workload | Inc. Peak WS (MB) | Current WS Delta (MB) | Current Private Delta (MB) | Python Traced Peak (MB) |
|---|---:|---:|---:|---:|
| `W01_small_syn` | 23.81 | 23.81 | 19.89 | 8.45 |
| `W02_medium_syn` | 47.01 | 43.69 | 39.10 | 28.56 |
| `W03_large_syn` | 147.48 | 103.99 | 100.49 | 100.33 |
| `W04_xlarge_syn` | 259.04 | 172.44 | 168.60 | 185.03 |
| `W05_off_center` | 65.01 | 55.02 | 50.32 | 40.09 |
| `W06-A_rotated_det` | unavailable | — | — | — |
| `W06-B_exif_norm` | 23.16 | 17.33 | 18.46 | 34.39 |
| `W06-C_post_rotate` | 36.22 | -5.90 | -6.77 | 36.55 |
| `W07_boundary_touch` | 93.20 | 66.54 | 63.42 | 57.34 |
| `W08_clipped_fallback` | 79.36 | 60.28 | 87.63 | 48.05 |
| `W09_enhancement_sweep` | 130.64 | 8.50 | 7.41 | 128.19 |
| `W10_manual_recalc` | 95.66 | 73.18 | 70.54 | 63.42 |
| `W11_export_suite` | 72.28 | 5.65 | 4.70 | 24.90 |
| `W12_real_sample` | 205.06 | 114.71 | 143.35 | 150.52 |
