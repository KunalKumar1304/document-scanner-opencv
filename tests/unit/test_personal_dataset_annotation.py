"""Unit tests for Phase 11 Step 4A personal dataset annotation tool and validator."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from experiments.annotate_personal_dataset import (
    DEFAULT_WORKAREA,
    KEY_ACTIONS,
    RESERVED_DECORATION_H,
    RESERVED_DECORATION_W,
    AnnotationSampleState,
    GuiSessionController,
    compute_gui_layout,
    compute_initial_window_layout,
    extract_exif_metadata,
    get_usable_screen_workarea,
    image_to_screen_coords,
    load_annotations_store,
    main as annotator_main,
    render_gui_frame,
    render_personal_overlays,
    run_interactive_annotator,
    save_annotations_store,
    screen_to_image_coords,
    validate_personal_dataset,
    validate_single_record_geometry,
    verify_unique_key_bindings,
)
from src.preprocessing.loader import load_image


def _make_photo_bytes(
    *,
    width: int = 160,
    height: int = 100,
    exif_tag: int | None = 1,
    seed: int = 0,
) -> bytes:
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = ((xx * (2 + seed) + yy) % 256).astype(np.uint8)
    arr[..., 1] = ((yy * (3 + seed) + xx) % 256).astype(np.uint8)
    arr[..., 2] = 160
    pil = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    if exif_tag is not None:
        exif = Image.Exif()
        exif[274] = exif_tag
        pil.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    else:
        pil.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.mark.unit
def test_unique_key_bindings_and_headless_state_transitions():
    """Verify zero duplicate key assignments (no 'p' conflict) and deterministic state updates."""
    verify_unique_key_bindings()
    assert KEY_ACTIONS["p"] == "cycle_position_category"
    assert KEY_ACTIONS["["] == "prev_image"
    assert KEY_ACTIONS["]"] == "next_image"

    st = AnnotationSampleState(
        sample_id="personal_0001",
        filename="p1.jpg",
        corr_width=200,
        corr_height=300,
        image_sha256="a" * 64,
        exif_tag=6,
        exif_stratum="orientation_6",
        raw_width=300,
        raw_height=200,
    )
    assert st.add_point(10, 10) is True
    assert st.add_point(180, 10) is True
    assert st.apply_key("z") == "undo_vertex"
    assert len(st.corners) == 1
    assert st.apply_key("r") == "reset_vertices"
    assert len(st.corners) == 0

    assert st.apply_key("p") == "cycle_position_category"
    assert st.position_category == "left"
    assert st.apply_key("o") == "cycle_document_orientation"
    assert st.document_orientation_deg == 90
    assert st.apply_key("l") == "cycle_lighting_condition"
    assert st.lighting_condition == "uneven_shadow"
    assert st.apply_key("k") == "cycle_background_type"
    assert st.background_type == "light_contrast"
    assert st.apply_key("b") == "toggle_touches_boundary"
    assert st.touches_boundary is True
    assert st.apply_key("c") == "toggle_clipped"
    assert st.is_clipped is True
    assert st.apply_key("[") == "prev_image"
    assert st.apply_key("]") == "next_image"
    assert st.apply_key("s") == "save_annotation"
    assert st.apply_key("q") == "quit_session"


@pytest.mark.unit
@pytest.mark.parametrize("exif_tag,expected_stratum", [(1, "orientation_1"), (3, "orientation_3"), (6, "orientation_6"), (8, "orientation_8"), (None, "missing_exif")])
def test_exif_corrected_display_scaling_roundtrip(exif_tag: int | None, expected_stratum: str):
    """Verify coordinate scaling works in EXIF-corrected load_image() dimensions without mutating EXIF."""
    raw = _make_photo_bytes(width=160, height=100, exif_tag=exif_tag)
    meta = extract_exif_metadata(raw)
    assert meta["exif_stratum"] == expected_stratum

    corr_bgr, _ = load_image(raw, max_upload_size_mb=100.0, exif_auto_orient=True)
    corr_h, corr_w = corr_bgr.shape[:2]
    if exif_tag in {6, 8}:
        assert (corr_w, corr_h) == (100, 160)
    else:
        assert (corr_w, corr_h) == (160, 100)

    scale = 0.75
    sx, sy = image_to_screen_coords(40.0, 60.0, scale)
    ix, iy = screen_to_image_coords(sx, sy, scale)
    assert abs(ix - 40.0) <= 1.0 and abs(iy - 60.0) <= 1.0


@pytest.mark.unit
def test_geometry_validation_clipped_vs_touches_boundary():
    """Keep boundary-touching standard quads separate from genuinely clipped docs without invented corners."""
    # 1. Valid fully-visible quad touching top and left edges
    ok_touch, errs_touch, edges = validate_single_record_geometry(
        corners=[[0.0, 2.0], [150.0, 10.0], [150.0, 180.0], [1.0, 175.0]],
        corr_width=200,
        corr_height=200,
        is_clipped=False,
        touches_boundary=True,
    )
    assert ok_touch is True
    assert errs_touch == []
    assert "left" in edges and "top" in edges

    # 2. Clipped document with 4 visible polygon vertices (no fabricated off-frame coordinates) -> valid
    ok_clip, errs_clip, _ = validate_single_record_geometry(
        corners=[[0.0, 20.0], [120.0, 25.0], [115.0, 199.0], [0.0, 199.0]],
        corr_width=200,
        corr_height=200,
        is_clipped=True,
        touches_boundary=False,
        clipped_edges=["left", "bottom"],
    )
    assert ok_clip is True
    assert errs_clip == []

    # 3. Clipped document attempting to invent negative off-frame corner -> rejected!
    bad_clip, bad_clip_errs, _ = validate_single_record_geometry(
        corners=[[-20.0, 20.0], [120.0, 25.0], [115.0, 199.0], [0.0, 199.0]],
        corr_width=200,
        corr_height=200,
        is_clipped=True,
        touches_boundary=False,
    )
    assert bad_clip is False
    assert any("out_of_bounds" in e for e in bad_clip_errs)

    # 4. Non-clipped bowtie quad -> rejected!
    bad_bowtie, bad_errs, _ = validate_single_record_geometry(
        corners=[[20.0, 20.0], [180.0, 180.0], [180.0, 20.0], [20.0, 180.0]],
        corr_width=200,
        corr_height=200,
        is_clipped=False,
        touches_boundary=False,
    )
    assert bad_bowtie is False
    assert any("invalid_convex_quad" in e for e in bad_errs)


@pytest.mark.unit
def test_validate_and_render_overlays_end_to_end_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test full headless validation, SHA mismatch rejection, duplicate detection, overlay PNGs, and CLI."""
    photos_dir = tmp_path / "data" / "raw" / "personal_photos"
    ann_dir = tmp_path / "data" / "annotations"
    out_dir = tmp_path / "results" / "comparisons" / "step4_personal_verification"
    photos_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    # Create 2 distinct photos: one standard (EXIF 6), one clipped (EXIF 1)
    b1 = _make_photo_bytes(width=160, height=100, exif_tag=6, seed=1)
    b2 = _make_photo_bytes(width=160, height=100, exif_tag=1, seed=9)
    (photos_dir / "p1.jpg").write_bytes(b1)
    (photos_dir / "p2.jpg").write_bytes(b2)

    rec1 = AnnotationSampleState(
        sample_id="personal_0001",
        filename="p1.jpg",
        corr_width=100,
        corr_height=160,
        image_sha256=hashlib.sha256(b1).hexdigest(),
        exif_tag=6,
        exif_stratum="orientation_6",
        raw_width=160,
        raw_height=100,
        corners=[[10.0, 15.0], [90.0, 15.0], [90.0, 145.0], [10.0, 145.0]],
        is_clipped=False,
        document_orientation_deg=90,
        position_category="left",
    ).to_record(dhash_hex="00" * 8)

    rec2 = AnnotationSampleState(
        sample_id="personal_0002",
        filename="p2.jpg",
        corr_width=160,
        corr_height=100,
        image_sha256=hashlib.sha256(b2).hexdigest(),
        exif_tag=1,
        exif_stratum="orientation_1",
        raw_width=160,
        raw_height=100,
        corners=[[0.0, 10.0], [130.0, 10.0], [130.0, 99.0], [0.0, 99.0]],
        is_clipped=True,
        clipped_edges=["left", "bottom"],
        document_orientation_deg=180,
        position_category="center",
    ).to_record(dhash_hex="ff" * 8)

    save_annotations_store(
        ann_dir / "personal_annotations.json",
        ann_dir / "personal_annotations.csv",
        [rec1, rec2],
    )
    loaded = load_annotations_store(ann_dir / "personal_annotations.json")
    assert len(loaded["records"]) == 2

    rep = validate_personal_dataset(photos_dir=photos_dir, annotations_dir=ann_dir)
    assert rep["valid"] is True
    assert rep["quota_summary"]["valid_standard_count"] == 1
    assert rep["quota_summary"]["valid_clipped_count"] == 1
    assert rep["quota_summary"]["meets_minimum_50"] is False  # only 2 photos so far

    ov_res = render_personal_overlays(photos_dir=photos_dir, annotations_dir=ann_dir, output_dir=out_dir)
    assert ov_res["rendered_standard"] == 1
    assert ov_res["rendered_clipped"] == 1
    assert (out_dir / "standard" / "personal_0001.png").exists()
    assert (out_dir / "clipped" / "personal_0002.png").exists()
    assert (out_dir / "contact_sheet_standard.png").exists()

    # Corrupt SHA-256 on rec1 -> validation fails cleanly
    rec1_bad = dict(rec1)
    rec1_bad["image_sha256"] = "0" * 64
    save_annotations_store(
        ann_dir / "personal_annotations.json",
        ann_dir / "personal_annotations.csv",
        [rec1_bad, rec2],
    )
    rep_bad = validate_personal_dataset(photos_dir=photos_dir, annotations_dir=ann_dir)
    assert rep_bad["valid"] is False
    assert any("image_sha256_mismatch" in item["errors"] for item in rep_bad["record_issues"])

    # Verify CLI --validate and --render-overlays dispatch using patched path helpers
    save_annotations_store(
        ann_dir / "personal_annotations.json",
        ann_dir / "personal_annotations.csv",
        [rec1, rec2],
    )
    monkeypatch.setattr("experiments.annotate_personal_dataset.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("experiments.annotate_personal_dataset.get_results_dir", lambda: tmp_path / "results")
    assert annotator_main(["--validate"]) == 0
    assert annotator_main(["--render-overlays"]) == 0


@pytest.mark.unit
def test_screen_workarea_detection_and_fallbacks(monkeypatch: pytest.MonkeyPatch):
    """Verify exception-safe Windows -> Tkinter -> headless fallback chain."""
    # Force Win32 check to fail and Tkinter to succeed cleanly
    monkeypatch.setattr("experiments.annotate_personal_dataset.sys.platform", "linux")
    destroy_called = {"n": 0}

    class _FakeTk:
        def withdraw(self):
            pass

        def winfo_screenwidth(self):
            return 1600

        def winfo_screenheight(self):
            return 900

        def destroy(self):
            destroy_called["n"] += 1

    import types

    monkeypatch.setitem(
        __import__("sys").modules,
        "tkinter",
        types.SimpleNamespace(Tk=lambda: _FakeTk()),
    )
    assert get_usable_screen_workarea() == (1600, 900 - 64)
    assert destroy_called["n"] == 1

    # Force Tkinter failure too -> safe headless fallback without raising
    def _boom():
        raise RuntimeError("no display")

    monkeypatch.setitem(
        __import__("sys").modules,
        "tkinter",
        types.SimpleNamespace(Tk=_boom),
    )
    assert get_usable_screen_workarea() == DEFAULT_WORKAREA


@pytest.mark.unit
@pytest.mark.parametrize("workarea", [(1536, 816), (1920, 1080), (640, 480)])
@pytest.mark.parametrize("img_dims", [(3000, 4000), (4000, 3000)])
def test_screen_boundary_compliance_and_aspect_fitting(
    workarea: tuple[int, int], img_dims: tuple[int, int]
):
    """Ensure portrait and landscape layouts never exceed workarea minus decorations."""
    corr_w, corr_h = img_dims
    work_w, work_h = workarea
    layout = compute_initial_window_layout(corr_w, corr_h, workarea=workarea)

    assert layout.canvas_w <= work_w - RESERVED_DECORATION_W
    assert layout.canvas_h <= work_h - RESERVED_DECORATION_H
    assert 0 <= layout.img_x0
    assert layout.img_x0 + layout.disp_w <= layout.sidebar_x < layout.canvas_w
    assert 0 <= layout.img_y0
    assert layout.img_y0 + layout.disp_h <= layout.bottom_y < layout.canvas_h
    assert abs((layout.disp_w / layout.disp_h) - (corr_w / corr_h)) < 0.01


@pytest.mark.unit
def test_fail_closed_coordinate_sync_resize_drift_and_out_of_image_rejection():
    """Reject clicks during unsynchronized/missing image rects, ignore desktop origin, and keep zero drift on resize."""
    corr_w, corr_h = 2000, 1500
    layout = compute_initial_window_layout(corr_w, corr_h, workarea=(1536, 816))
    st = AnnotationSampleState(
        sample_id="personal_0001",
        filename="p1.jpg",
        corr_width=corr_w,
        corr_height=corr_h,
        image_sha256="b" * 64,
        exif_tag=1,
        exif_stratum="orientation_1",
        raw_width=corr_w,
        raw_height=corr_h,
    )
    corr_bgr = np.zeros((corr_h, corr_w, 3), dtype=np.uint8)

    # Start with invalid/unavailable image rect (None) -> FAIL CLOSED
    rect_holder: dict[str, tuple[int, int, int, int] | None] = {"rect": None}
    ctrl = GuiSessionController(
        state=st,
        layout=layout,
        max_canvas_w=1536 - RESERVED_DECORATION_W,
        max_canvas_h=816 - RESERVED_DECORATION_H,
        get_image_rect_fn=lambda: rect_holder["rect"],
    )
    cx = layout.img_x0 + layout.disp_w // 2
    cy = layout.img_y0 + layout.disp_h // 2
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, cx, cy, cv2.EVENT_FLAG_LBUTTON, corr_bgr=corr_bgr)
    assert len(st.corners) == 0
    assert ctrl.status_is_error is True

    # Mismatched rendering rect (e.g. OS stretched client vs canvas dims) -> FAIL CLOSED
    rect_holder["rect"] = (250, 140, 400, 300)  # != layout.canvas_w x canvas_h
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, cx, cy, cv2.EVENT_FLAG_LBUTTON, corr_bgr=corr_bgr)
    assert len(st.corners) == 0
    assert ctrl.status_is_error is True

    # Synchronized rect with large non-zero desktop (rx=250, ry=140) -> desktop offset ignored cleanly
    rect_holder["rect"] = (250, 140, ctrl.layout.canvas_w, ctrl.layout.canvas_h)
    # Click outside photo (in right sidebar, bottom bar, or letterbox margin) -> rejected cleanly
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, ctrl.layout.sidebar_x + 20, 50, cv2.EVENT_FLAG_LBUTTON)
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, 50, ctrl.layout.bottom_y + 10, cv2.EVENT_FLAG_LBUTTON)
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, -5, -5, cv2.EVENT_FLAG_LBUTTON)
    assert len(st.corners) == 0

    # Click inside displayed photo -> maps cleanly to EXIF-corrected space
    sx0, sy0 = ctrl.layout.image_to_screen(400.0, 300.0)
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, sx0, sy0, cv2.EVENT_FLAG_LBUTTON)
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONUP, sx0, sy0, 0)
    assert len(st.corners) == 1
    orig_pt = list(st.corners[0])
    assert abs(orig_pt[0] - 400.0) <= (1.0 / ctrl.layout.scale) + 0.5
    assert abs(orig_pt[1] - 300.0) <= (1.0 / ctrl.layout.scale) + 0.5

    # Now resize window -> rect changes to (100, 80, 960, 580)
    rect_holder["rect"] = (100, 80, 960, 580)
    resized = ctrl.handle_resize_if_needed(corr_bgr=corr_bgr)
    assert resized is True
    assert (ctrl.layout.canvas_w, ctrl.layout.canvas_h) == (960, 580)
    # Zero coordinate drift on existing stored corner & resized projection round-trip!
    assert st.corners[0] == orig_pt
    rx0, ry0 = ctrl.layout.image_to_screen(orig_pt[0], orig_pt[1])
    ix_back, iy_back = ctrl.layout.screen_to_image(rx0, ry0)
    assert abs(ix_back - orig_pt[0]) <= (1.0 / ctrl.layout.scale) + 0.5
    assert abs(iy_back - orig_pt[1]) <= (1.0 / ctrl.layout.scale) + 0.5


@pytest.mark.unit
def test_drag_corner_index_preservation_boundary_clamp_and_external_release():
    """Preserve dragged corner index near siblings, clamp to edges, and release outside window cleanly."""
    layout = compute_gui_layout(1000, 800, 960, 620)
    st = AnnotationSampleState(
        sample_id="personal_0001",
        filename="p1.jpg",
        corr_width=1000,
        corr_height=800,
        image_sha256="c" * 64,
        exif_tag=1,
        exif_stratum="orientation_1",
        raw_width=1000,
        raw_height=800,
        corners=[[100.0, 100.0], [300.0, 100.0], [320.0, 300.0], [100.0, 300.0]],
    )
    ctrl = GuiSessionController(
        state=st,
        layout=layout,
        max_canvas_w=1200,
        max_canvas_h=800,
        get_image_rect_fn=lambda: (0, 0, layout.canvas_w, layout.canvas_h),
    )

    # Grab C1 (300, 100) and drag past sibling C2 (320, 300) toward right/bottom edge outside photo
    s1x, s1y = layout.image_to_screen(300.0, 100.0)
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, s1x, s1y, cv2.EVENT_FLAG_LBUTTON)
    assert ctrl.drag_idx == 1

    # Pass right across C2 -> drag_idx MUST stay 1!
    s2x, s2y = layout.image_to_screen(320.0, 300.0)
    ctrl.handle_mouse_event(cv2.EVENT_MOUSEMOVE, s2x, s2y, cv2.EVENT_FLAG_LBUTTON)
    assert ctrl.drag_idx == 1
    assert st.corners[2] == [320.0, 300.0]

    # Drag outside bottom-right image padding -> clamped cleanly to corr_w-1 / corr_h-1
    ctrl.handle_mouse_event(
        cv2.EVENT_MOUSEMOVE, layout.img_x0 + layout.disp_w + 50, layout.img_y0 + layout.disp_h + 50, cv2.EVENT_FLAG_LBUTTON
    )
    assert ctrl.drag_idx == 1
    assert 0.0 <= st.corners[1][0] <= 999.0 and 0.0 <= st.corners[1][1] <= 799.0
    assert st.corners[1][0] > 980.0 and st.corners[1][1] > 780.0

    # Release outside photo (in sidebar) -> terminates drag cleanly
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONUP, layout.sidebar_x + 40, 200, 0)
    assert ctrl.drag_idx is None

    # Simulate missed LBUTTONUP outside window -> MOUSEMOVE without LBUTTON flag clears drag cleanly
    ctrl.handle_mouse_event(cv2.EVENT_LBUTTONDOWN, s2x, s2y, cv2.EVENT_FLAG_LBUTTON)
    assert ctrl.drag_idx == 2
    saved_c2 = list(st.corners[2])
    ctrl.handle_mouse_event(cv2.EVENT_MOUSEMOVE, s1x, s1y, 0)
    assert ctrl.drag_idx is None
    assert st.corners[2] == saved_c2


@pytest.mark.unit
def test_dirty_flag_idle_zero_resize_cache_reuse_hysteresis_and_window_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify zero cv2.resize/imshow on idle ticks, cache reuse across metadata toggles, hysteresis, and X-close."""
    photos_dir = tmp_path / "data" / "raw" / "personal_photos"
    ann_dir = tmp_path / "data" / "annotations"
    photos_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    (photos_dir / "sample.jpg").write_bytes(_make_photo_bytes(width=320, height=240, exif_tag=1))

    counts = {"resize_gui": 0, "resize_dhash": 0, "imshow": 0}
    orig_resize = cv2.resize

    def _counting_resize(src, dsize, *args, **kwargs):
        if src.shape[0] == 240 and src.shape[1] == 320:
            if dsize == (9, 8):
                counts["resize_dhash"] += 1
            else:
                counts["resize_gui"] += 1
        return orig_resize(src, dsize, *args, **kwargs)

    win_state = {"rect": None, "visible": 1.0, "wait_calls": 0}

    def _fake_named_window(*a, **k):
        pass

    def _fake_resize_window(name, w, h):
        win_state["rect"] = (50, 50, w, h)

    def _fake_imshow(name, mat):
        counts["imshow"] += 1
        if win_state["rect"] is None:
            win_state["rect"] = (50, 50, mat.shape[1], mat.shape[0])

    # Idle ticks x4 -> jitter 2px (<=4px hysteresis) -> metadata key 'l' -> real resize (+80,+60) -> idle -> close window
    scripted_keys = [255, 255, 255, 255, ord("l"), 255, 255, 255]

    def _fake_wait_key(delay):
        idx = win_state["wait_calls"]
        win_state["wait_calls"] += 1
        if idx == 2 and win_state["rect"] is not None:
            rx, ry, rw, rh = win_state["rect"]
            win_state["rect"] = (rx, ry, rw + 2, rh + 1)  # minor jitter <= 4px -> ignored
        elif idx == 5 and win_state["rect"] is not None:
            rx, ry, rw, rh = win_state["rect"]
            win_state["rect"] = (rx, ry, max(560, rw - 80), max(420, rh - 60))  # genuine resize!
        elif idx == 7:
            win_state["visible"] = 0.0  # simulate clicking OS window X button
        return scripted_keys[idx] if idx < len(scripted_keys) else 255

    monkeypatch.setattr("experiments.annotate_personal_dataset.get_usable_screen_workarea", lambda: (1536, 816))
    monkeypatch.setattr(cv2, "resize", _counting_resize)
    monkeypatch.setattr(cv2, "namedWindow", _fake_named_window)
    monkeypatch.setattr(cv2, "resizeWindow", _fake_resize_window)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", _fake_imshow)
    monkeypatch.setattr(cv2, "waitKey", _fake_wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: win_state["visible"])
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *a, **k: win_state["rect"])
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    rc = run_interactive_annotator(photos_dir=photos_dir, annotations_dir=ann_dir)
    assert rc == 0
    assert counts["resize_dhash"] == 1
    # Exactly 2 GUI full-res resizes (1 initial + 1 actual resize; zero on idle ticks, <=4px jitter, or 'l' key!)
    assert counts["resize_gui"] == 2
    # Exactly 3 imshow calls (initial + 'l' metadata toggle + resized frame; zero on idle ticks!)
    assert counts["imshow"] == 3


@pytest.mark.unit
def test_cache_identity_metadata_rendering_and_save_resave_compatibility(tmp_path: Path):
    """Verify ScaledPhotoCache reuse, dynamic metadata updates, and in-place re-save JSON/CSV sync."""
    photos_dir = tmp_path / "data" / "raw" / "personal_photos"
    ann_dir = tmp_path / "data" / "annotations"
    out_dir = tmp_path / "results" / "comparisons" / "step4_personal_verification"
    photos_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    b1 = _make_photo_bytes(width=200, height=150, exif_tag=1, seed=2)
    b2 = _make_photo_bytes(width=180, height=240, exif_tag=6, seed=7)
    (photos_dir / "img1.jpg").write_bytes(b1)
    (photos_dir / "img2.jpg").write_bytes(b2)

    # Save first annotation + existing second annotation
    st1 = AnnotationSampleState(
        sample_id="personal_0001",
        filename="img1.jpg",
        corr_width=200,
        corr_height=150,
        image_sha256=hashlib.sha256(b1).hexdigest(),
        exif_tag=1,
        exif_stratum="orientation_1",
        raw_width=200,
        raw_height=150,
        corners=[[20.0, 20.0], [180.0, 20.0], [180.0, 130.0], [20.0, 130.0]],
    )
    st2 = AnnotationSampleState(
        sample_id="personal_0002",
        filename="img2.jpg",
        corr_width=240,
        corr_height=180,
        image_sha256=hashlib.sha256(b2).hexdigest(),
        exif_tag=6,
        exif_stratum="orientation_6",
        raw_width=180,
        raw_height=240,
        corners=[[20.0, 20.0], [210.0, 20.0], [210.0, 160.0], [20.0, 160.0]],
    )

    layout = compute_initial_window_layout(200, 150, workarea=(1536, 816))
    ctrl = GuiSessionController(
        state=st1,
        layout=layout,
        max_canvas_w=1512,
        max_canvas_h=764,
        get_image_rect_fn=lambda: (0, 0, layout.canvas_w, layout.canvas_h),
    )
    corr_bgr = np.zeros((150, 200, 3), dtype=np.uint8)
    f1 = render_gui_frame(ctrl, corr_bgr=corr_bgr, index_in_queue=0, queue_len=2, saved_count=1, total_photos=2)
    cache_before = ctrl.cache
    assert cache_before is not None
    # Dynamic metadata change updates rendered pixels while reusing exact ScaledPhotoCache!
    st1.apply_key("l")
    st1.apply_key("k")
    f2 = render_gui_frame(ctrl, corr_bgr=corr_bgr, index_in_queue=0, queue_len=2, saved_count=1, total_photos=2)
    assert ctrl.cache is cache_before
    assert not np.array_equal(f1[:, layout.sidebar_x :, :], f2[:, layout.sidebar_x :, :])

    ann_json = ann_dir / "personal_annotations.json"
    ann_csv = ann_dir / "personal_annotations.csv"
    records_map = {
        "img1.jpg": st1.to_record(dhash_hex="11" * 8),
        "img2.jpg": st2.to_record(dhash_hex="22" * 8),
    }
    save_annotations_store(ann_json, ann_csv, list(records_map.values()))

    # Re-save updated img1 corners + attributes -> must update in place without duplicating records!
    st1.corners = [[25.0, 25.0], [175.0, 25.0], [175.0, 125.0], [25.0, 125.0]]
    st1.apply_key("o")
    records_map["img1.jpg"] = st1.to_record(dhash_hex="11" * 8)
    save_annotations_store(ann_json, ann_csv, list(records_map.values()))

    loaded = load_annotations_store(ann_json)
    assert len(loaded["records"]) == 2
    by_fn = {r["filename"]: r for r in loaded["records"]}
    assert by_fn["img1.jpg"]["corners"][0] == [25.0, 25.0]
    assert by_fn["img1.jpg"]["lighting_condition"] == "uneven_shadow"
    assert by_fn["img1.jpg"]["background_type"] == "light_contrast"
    assert by_fn["img2.jpg"]["corners"][0] == [20.0, 20.0]

    import csv as _csv

    with ann_csv.open("r", encoding="utf-8") as fh:
        csv_rows = list(_csv.DictReader(fh))
    assert len(csv_rows) == 2
    assert {r["filename"] for r in csv_rows} == {"img1.jpg", "img2.jpg"}

    rep = validate_personal_dataset(photos_dir=photos_dir, annotations_dir=ann_dir)
    assert rep["valid"] is True
    ov = render_personal_overlays(photos_dir=photos_dir, annotations_dir=ann_dir, output_dir=out_dir)
    assert ov["rendered_standard"] == 2
