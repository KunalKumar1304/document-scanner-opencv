"""Unit tests for Phase 11 Exp6 Candidate Scoring Weight Tuning & Cross-Validation."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.exp6_detection_evaluation.run_exp6 import (
    APPROVED_PIPELINE_ARM_IDS,
    CachedCandidate,
    CachedImageEntry,
    DEFAULT_EXP6_CONFIG_PATH,
    build_cached_image_entry,
    build_dhash_components,
    build_stratified_group_folds,
    compute_exact_mcnemar,
    compute_paired_bootstrap_ci,
    compute_wilcoxon_signed_rank,
    generate_bounded_simplex_lattice,
    load_exp6_config,
    precompute_weight_grid_matrices,
    reduce_simplex_farthest_first,
    run_decoupled_threshold_sensitivity,
    run_exp6_experiment,
    run_nested_cv_for_frontend,
    score_cached_entry,
    select_optimal_weight_index,
)
from src.detection.contours import detect_quad_candidates
from src.detection.scoring import _SCORING_WEIGHT_KEYS, estimate_confidence, rank_and_select_document
from src.edge_detection.canny import detect_canny_edges
from src.morphology.operations import bridge_edge_gaps
from src.preprocessing.transform import preprocess_frame
from src.scanner.evaluator import evaluate_detection_sample
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, ScannerError
from src.utils.types import ImageMetadata, QuadCandidate


def _make_synth_doc_with_competitor(width: int = 800, height: int = 600) -> tuple[np.ndarray, ImageMetadata, list[list[float]]]:
    rng = np.random.default_rng(seed=606)
    bgr = rng.integers(30, 80, size=(height, width, 3), dtype=np.uint8)
    # Clutter rectangle in background + actual document quad
    cv2.rectangle(bgr, (30, 30), (350, 560), (145, 145, 145), thickness=-1)
    doc_pts = np.array([[220, 120], [660, 140], [620, 500], [200, 480]], dtype=np.int32)
    cv2.fillConvexPoly(bgr, doc_pts, (242, 240, 235))
    cv2.putText(bgr, "EXP6 DOC", (300, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3)
    meta = ImageMetadata(
        source_name="synth_exp6.png",
        raw_width=width,
        raw_height=height,
        width=width,
        height=height,
        channels=3,
        exif_orientation=1,
        color_mode="BGR",
    )
    gt = [[float(x), float(y)] for x, y in doc_pts]
    return bgr, meta, gt


def test_exp6_config_exact_1431_to_300_simplex_reduction_and_symmetry() -> None:
    cfg = load_exp6_config(DEFAULT_EXP6_CONFIG_PATH)
    assert tuple(a.arm_id for a in cfg.pipeline_arms) == APPROVED_PIPELINE_ARM_IDS
    assert len(cfg.pipeline_arms) == 5
    assert cfg.expected_full_lattice_count == 1431
    assert cfg.reduced_count == 300

    full_pts, base_idx = generate_bounded_simplex_lattice(
        sum_units=cfg.simplex_sum_units,
        bounds_units=cfg.simplex_bounds_units,
        production_weights=cfg.production_weights,
        expected_count=1431,
    )
    assert len(full_pts) == 1431
    assert len(set(full_pts)) == 1431
    assert full_pts[base_idx] == (7, 5, 4, 2, 2)

    red_a = reduce_simplex_farthest_first(
        full_pts, baseline_idx=base_idx, target_count=300, sum_units=cfg.simplex_sum_units
    )
    red_b = reduce_simplex_farthest_first(
        full_pts, baseline_idx=base_idx, target_count=300, sum_units=cfg.simplex_sum_units
    )
    assert red_a["selected_indices"] == red_b["selected_indices"]
    assert red_a["reduced_count"] == 300
    assert red_a["baseline_index_in_reduced"] == 0
    assert red_a["covering_radius_l2"] <= 0.0708
    w_sub = red_a["reduced_weights"]
    assert np.all(w_sub >= 0.0)
    assert np.allclose(np.sum(w_sub, axis=1), 1.0, atol=1e-12)

    for k in _SCORING_WEIGHT_KEYS:
        audit = red_a["feature_coverage_audit"][k]
        assert audit["reduced_min"] == pytest.approx(audit["full_min"])
        assert audit["reduced_max"] == pytest.approx(audit["full_max"])
        assert abs(audit["mean_shift"]) < 0.02

    with pytest.raises(ConfigurationError):
        load_exp6_config(Path("nonexistent_exp6_cfg.yaml"))


def test_exp6_cached_vs_live_scoring_bit_exact_parity() -> None:
    cfg = load_exp6_config(DEFAULT_EXP6_CONFIG_PATH)
    base_cfg = load_config(validate=True)
    fe = cfg.frontends["exp3_otsu_k3"]
    fe_cfg = fe.build_pipeline_config(base_cfg)

    bgr, meta, gt = _make_synth_doc_with_competitor()
    rec = {
        "sample_id": "synth_0001",
        "filename": "synth_exp6.png",
        "dhash_hex": "0" * 16,
        "corners": gt,
        "is_clipped": False,
        "clipped_edges": [],
        "background_type": "cluttered",
        "lighting_condition": "bright_even",
        "aspect_category": "landscape",
        "exif_stratum": "orientation_1",
        "document_orientation_deg": 0,
        "position_category": "center",
        "touches_boundary": False,
    }
    cached = build_cached_image_entry(
        bgr,
        meta,
        record=rec,
        frontend=fe,
        frontend_cfg=fe_cfg,
        coordinate_mode="origin",
        bounds_tolerance_px=1.0,
        load_ms=1.0,
        stratification_fields=cfg.stratification_fields,
    )
    assert len(cached.candidates) >= 1

    # Compare against live pipeline ranking across diverse weights including tie-sensitive corners
    frame = preprocess_frame(bgr, meta, config=fe_cfg)
    canny = detect_canny_edges(frame, config=fe_cfg)
    morph = bridge_edge_gaps(canny.edges, config=fe_cfg)
    cands = detect_quad_candidates(morph.image, frame=frame, config=fe_cfg)

    weight_trials = [
        {"edge_support": 0.35, "rectangularity": 0.25, "contrast": 0.20, "angle_orthogonality": 0.10, "area_prior": 0.10},
        {"edge_support": 0.55, "rectangularity": 0.15, "contrast": 0.10, "angle_orthogonality": 0.10, "area_prior": 0.10},
        {"edge_support": 0.15, "rectangularity": 0.10, "contrast": 0.40, "angle_orthogonality": 0.20, "area_prior": 0.15},
    ]
    for w_dict in weight_trials:
        w_vec = [w_dict[k] for k in _SCORING_WEIGHT_KEYS]
        c_res = score_cached_entry(cached, w_vec)
        trial_cfg = copy.deepcopy(fe_cfg)
        trial_cfg["detection"]["scoring"]["weights"] = w_dict
        det_live = rank_and_select_document(cands, morph.image, frame=frame, config=trial_cfg, raise_on_empty=False)
        eval_live = evaluate_detection_sample(
            det_live,
            sample_id="synth_0001",
            filename="synth_exp6.png",
            image_width=meta.width,
            image_height=meta.height,
            gt_corners=gt,
            is_clipped=False,
        )
        assert c_res["iou"] == pytest.approx(eval_live.iou, abs=1e-12)
        assert c_res["confidence"] == pytest.approx(eval_live.confidence, abs=1e-12)
        assert c_res["is_valid_prediction"] == eval_live.is_valid_prediction
        assert c_res["is_confident"] == eval_live.is_confident
        assert c_res["needs_manual_review"] == eval_live.needs_manual_review
        assert c_res["selected_source"] == eval_live.selected_source


def test_exp6_lexicographic_validity_fixed_denominator_and_empty_handling() -> None:
    def _dummy_entry(sid: str, cands: list[CachedCandidate]) -> CachedImageEntry:
        fmat = np.asarray([c.features for c in cands], dtype=np.float64) if cands else np.zeros((0, 5))
        return CachedImageEntry(
            sample_id=sid,
            filename=f"{sid}.jpg",
            image_width=100,
            image_height=100,
            dhash_hex="0" * 16,
            is_clipped=False,
            gt_clipped_edges=(),
            attributes={"background_type": "dark_contrast", "lighting_condition": "bright_even", "aspect_category": "landscape"},
            timings_ms={},
            pre_conditioning_ms=None,
            contrast_available=True,
            candidates=tuple(cands),
            feature_matrix=fmat,
            pairwise_iou=np.zeros((len(cands), len(cands)), dtype=np.float64),
            oracle_best_candidate_iou=max((c.gt_iou for c in cands if c.gt_valid_pred), default=0.0),
        )

    quad_ok = np.array([[10.0, 10.0], [90.0, 10.0], [90.0, 90.0], [10.0, 90.0]])
    # Candidate A is invalid downstream; Candidate B is valid (wins only when contrast dominates)
    cand_bad = CachedCandidate((0.9, 0.9, 0.1, 0.9, 0.9), "contour_raw", 0, 50.0, 50.0, quad_ok, quad_ok, False, (), False, False, 0.0, False, False, False, None, None, "invalid_geom")
    cand_good = CachedCandidate((0.4, 0.4, 0.95, 0.4, 0.4), "contour_hull", 1, 50.0, 50.0, quad_ok, quad_ok, False, (), False, True, 0.92, True, True, True, 5.0, 0.03, None)
    e_empty = _dummy_entry("empty_sample", [])
    e_mixed = _dummy_entry("mixed_sample", [cand_bad, cand_good])

    w_mat = np.asarray(
        [
            [0.35, 0.25, 0.20, 0.10, 0.10],  # picks cand_bad -> valid=0
            [0.15, 0.10, 0.65, 0.05, 0.05],  # picks cand_good -> valid=1
        ],
        dtype=np.float64,
    )
    vmat, imat, amat = precompute_weight_grid_matrices([e_empty, e_mixed], w_mat)
    # Fixed denominator N=2: max achievable validity is 0.5 (never 1.0 due to empty_sample!)
    assert vmat[:, 0].tolist() == [0.0, 0.0]
    assert vmat[:, 1].tolist() == [0.0, 1.0]
    best = select_optimal_weight_index(
        inner_valid_rates=np.mean(vmat, axis=0),
        inner_mean_ious=np.mean(imat, axis=0),
        inner_acc85s=np.mean(amat, axis=0),
        l2_dist2_to_baseline=np.array([0.0, 0.30]),
        l2_shrinkage_lambda=0.01,
        acc_tie_weight=0.05,
    )
    assert best == 1  # lexicographic validity selects weight maximizing achievable validity without collapsing


def test_exp6_grouped_folds_no_leakage_and_clipping_invariants() -> None:
    cfg = load_exp6_config(DEFAULT_EXP6_CONFIG_PATH)
    # Construct 16 entries where indices (0, 1, 2) share exact dHash prefix within <= 5 bits
    entries = []
    for i in range(16):
        h = "ffff000000000000" if i in (0, 1, 2) else f"{(i * 0x123456789abcdef) & ((1 << 64) - 1):016x}"
        entries.append(
            CachedImageEntry(
                sample_id=f"s_{i:02d}",
                filename=f"s_{i:02d}.jpg",
                image_width=100,
                image_height=100,
                dhash_hex=h,
                is_clipped=False,
                gt_clipped_edges=(),
                attributes={
                    "background_type": ["cluttered", "light_contrast", "dark_contrast", "textured_or_wood"][i % 4],
                    "lighting_condition": ["bright_even", "low_light", "uneven_shadow"][i % 3],
                    "aspect_category": ["portrait", "landscape"][i % 2],
                },
                timings_ms={},
                pre_conditioning_ms=None,
                contrast_available=True,
                candidates=(),
                feature_matrix=np.zeros((0, 5)),
                pairwise_iou=np.zeros((0, 0)),
                oracle_best_candidate_iou=0.0,
            )
        )
    comp = build_dhash_components(entries, dhash_threshold=5)
    assert comp["largest_component_size"] == 3
    folds = build_stratified_group_folds(
        entries, comp["components"], n_folds=4, seed=1106, stratify_fields=cfg.cv_stratify_fields
    )
    # Connected group {0, 1, 2} must sit entirely in ONE fold
    grp_folds = [f for f, members in enumerate(folds) if any(x in members for x in (0, 1, 2))]
    assert len(grp_folds) == 1 and {0, 1, 2}.issubset(set(folds[grp_folds[0]]))
    assert sum(len(f) for f in folds) == 16

    # Verify extreme simplex corners cannot suppress confirmed_clipping OR mark touching-only as clipped
    quad = np.array([[1.0, 20.0], [80.0, 20.0], [80.0, 80.0], [1.0, 80.0]])
    clipped_cand = QuadCandidate(
        corners=quad,
        source="contour_simplified",
        area=4740.0,
        area_ratio=0.474,
        rectangularity=0.95,
        touches_boundary=True,
        touching_edges=("left",),
        is_clipped=True,
    )
    clipped_cand.total_score = 0.99
    boundary_only = QuadCandidate(
        corners=quad,
        source="contour_raw",
        area=4740.0,
        area_ratio=0.474,
        rectangularity=0.95,
        touches_boundary=True,
        touching_edges=("left",),
        is_clipped=False,
    )
    boundary_only.total_score = 0.99

    full_pts, base_idx = generate_bounded_simplex_lattice(
        sum_units=cfg.simplex_sum_units,
        bounds_units=cfg.simplex_bounds_units,
        production_weights=cfg.production_weights,
        expected_count=1431,
    )
    red = reduce_simplex_farthest_first(full_pts, baseline_idx=base_idx, target_count=300, sum_units=20)
    base_cfg = load_config(validate=True)
    # Test all 5 extreme unit corners + sample from reduced lattice
    test_vectors = [[1.0 if j == i else 0.0 for j in range(5)] for i in range(5)]
    test_vectors.extend(red["reduced_weights"][::30].tolist())
    for wv in test_vectors:
        wcfg = copy.deepcopy(base_cfg)
        wcfg["detection"]["scoring"]["weights"] = {k: float(wv[i]) for i, k in enumerate(_SCORING_WEIGHT_KEYS)}
        ca_clip = estimate_confidence([clipped_cand], config=wcfg, contrast_available=True)
        assert ca_clip.needs_manual_review is True
        assert ca_clip.is_confident is False
        assert "confirmed_clipping" in ca_clip.uncertainty_flags
        assert ca_clip.confidence < 0.60

        ca_bnd = estimate_confidence([boundary_only], config=wcfg, contrast_available=True)
        assert "confirmed_clipping" not in ca_bnd.uncertainty_flags


def test_exp6_paired_statistics_mcnemar_wilcoxon_bootstrap_json_strict() -> None:
    mc = compute_exact_mcnemar([True, False, False, False, True], [True, True, True, False, True])
    assert mc["n01_improved"] == 2 and mc["n10_regressed"] == 0
    assert mc["exact_p_value"] == pytest.approx(0.5)

    wx = compute_wilcoxon_signed_rank([0.1, 0.2, 0.05, 0.15, 0.3, -0.02])
    assert wx["n_nonzero"] == 6 and 0.0 < wx["p_value"] <= 1.0

    boot = compute_paired_bootstrap_ci([0.05, 0.02, 0.04, 0.01, 0.03], n_resamples=500, seed=1106)
    assert boot["ci95_low"] <= boot["mean"] <= boot["ci95_high"]
    json.dumps({"mc": mc, "wx": wx, "boot": boot}, allow_nan=False)
