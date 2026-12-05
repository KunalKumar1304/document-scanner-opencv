"""Unit tests for Phase 1 exception hierarchy, pipeline contracts, and CV/UI separation."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.utils.exceptions import (
    ConfigurationError,
    DetectionFailedError,
    ExportError,
    GeometryError,
    ImageLoadError,
    InvalidImageError,
    ScannerError,
)
from src.utils.types import (
    DetectionResult,
    EnhancementResult,
    ImageMetadata,
    PipelineArtifacts,
    PreprocessedFrame,
    QuadCandidate,
    ScanResult,
)


def _make_frame(
    *,
    full_shape: tuple[int, int] = (2000, 1000),
    working_shape: tuple[int, int] = (1000, 500),
    scale_x: float = 0.5,
    scale_y: float = 0.5,
    padding_px: int = 16,
) -> PreprocessedFrame:
    """Create a synthetic PreprocessedFrame fixture for coordinate tests."""
    h_full, w_full = full_shape
    h_work, w_work = working_shape
    h_pad = h_work + max(padding_px, 0) * 2 if isinstance(padding_px, int) else h_work
    w_pad = w_work + max(padding_px, 0) * 2 if isinstance(padding_px, int) else w_work
    return PreprocessedFrame(
        full_res_bgr=np.zeros((h_full, w_full, 3), dtype=np.uint8),
        working_bgr=np.zeros((h_work, w_work, 3), dtype=np.uint8),
        padded_bgr=np.zeros((h_pad, w_pad, 3), dtype=np.uint8),
        gray=np.zeros((h_pad, w_pad), dtype=np.uint8),
        metadata=ImageMetadata(source_name="sample.jpg", width=w_full, height=h_full),
        scale_x=scale_x,
        scale_y=scale_y,
        padding_px=padding_px,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc_cls",
    [
        ConfigurationError,
        ImageLoadError,
        InvalidImageError,
        DetectionFailedError,
        GeometryError,
        ExportError,
    ],
)
def test_exception_hierarchy(exc_cls):
    """Verify all scanner exceptions derive from ScannerError and preserve context."""
    err = exc_cls("failure details", context={"stage": "unit_test"})
    assert isinstance(err, ScannerError)
    assert isinstance(err, Exception)
    assert str(err) == "failure details"
    assert err.context == {"stage": "unit_test"}


@pytest.mark.unit
def test_image_metadata_properties():
    """Verify ImageMetadata portrait and aspect ratio calculations."""
    portrait = ImageMetadata(source_name="doc.jpg", width=1500, height=3000)
    assert portrait.is_portrait is True
    assert portrait.aspect_ratio == pytest.approx(0.5)

    landscape = ImageMetadata(source_name="doc_land.jpg", width=3000, height=1500)
    assert landscape.is_portrait is False
    assert landscape.aspect_ratio == pytest.approx(2.0)


@pytest.mark.unit
def test_preprocessed_frame_coordinate_mapping():
    """Verify padded -> working -> full-res coordinate mapping math."""
    frame = _make_frame()

    assert frame.full_res_shape == (2000, 1000)
    assert frame.working_shape == (1000, 500)
    assert frame.padded_shape == (1032, 532)

    padded_pts = np.array([[16.0, 16.0], [116.0, 216.0]], dtype=np.float64)
    working_pts = frame.map_padded_to_working(padded_pts)
    assert np.allclose(working_pts, [[0.0, 0.0], [100.0, 200.0]])

    full_pts = frame.map_padded_to_full_res(padded_pts)
    assert np.allclose(full_pts, [[0.0, 0.0], [200.0, 400.0]])


@pytest.mark.unit
def test_preprocessed_frame_empty_coordinate_array():
    """Verify valid (0, 2) coordinate arrays return (0, 2) while invalid scales/padding fail."""
    frame = _make_frame()
    empty = np.empty((0, 2), dtype=np.float64)

    res_working = frame.map_padded_to_working(empty)
    assert res_working.shape == (0, 2)
    assert res_working.dtype == np.float64

    res_full = frame.map_working_to_full_res(empty)
    assert res_full.shape == (0, 2)
    assert res_full.dtype == np.float64

    res_padded_full = frame.map_padded_to_full_res(empty, clip=False)
    assert res_padded_full.shape == (0, 2)
    assert res_padded_full.dtype == np.float64

    bad_scale_frame = _make_frame(scale_x=0.0)
    with pytest.raises(GeometryError):
        bad_scale_frame.map_working_to_full_res(empty)
    with pytest.raises(GeometryError):
        bad_scale_frame.map_padded_to_full_res(empty)

    bad_pad_frame = _make_frame(padding_px=-1)
    with pytest.raises(GeometryError):
        bad_pad_frame.map_padded_to_working(empty)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_scale",
    [0.0, -0.5, float("nan"), float("inf"), float("-inf"), 10**400, True],
)
def test_preprocessed_frame_invalid_scales_raise_geometry_error(bad_scale):
    """Verify non-positive, non-finite, boolean, and overflowing scales raise GeometryError."""
    pts = np.array([[10.0, 10.0]], dtype=np.float64)

    frame_x = _make_frame(scale_x=bad_scale, scale_y=0.5)
    with pytest.raises(GeometryError):
        frame_x.map_working_to_full_res(pts)
    with pytest.raises(GeometryError):
        frame_x.map_padded_to_full_res(pts)

    frame_y = _make_frame(scale_x=0.5, scale_y=bad_scale)
    with pytest.raises(GeometryError):
        frame_y.map_working_to_full_res(pts)
    with pytest.raises(GeometryError):
        frame_y.map_padded_to_full_res(pts)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_padding",
    [-1, -0.5, float("nan"), float("inf"), float("-inf"), 10**400, True],
)
def test_preprocessed_frame_invalid_padding_raises_geometry_error(bad_padding):
    """Verify negative, non-finite, boolean, and overflowing padding_px raise GeometryError."""
    pts = np.array([[10.0, 10.0]], dtype=np.float64)
    frame = _make_frame(padding_px=0)
    frame.padding_px = bad_padding  # type: ignore[assignment]

    with pytest.raises(GeometryError):
        frame.map_padded_to_working(pts)
    with pytest.raises(GeometryError):
        frame.map_padded_to_full_res(pts)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_coord",
    [float("nan"), float("inf"), float("-inf"), 10**400],
)
def test_preprocessed_frame_non_finite_and_overflow_coordinates_raise_geometry_error(bad_coord):
    """Verify NaN, Inf, and overflowing coordinates raise GeometryError across all mappers."""
    frame = _make_frame()
    pts = np.array([[bad_coord, 20.0]], dtype=object if isinstance(bad_coord, int) else np.float64)

    with pytest.raises(GeometryError):
        frame.map_padded_to_working(pts)
    with pytest.raises(GeometryError):
        frame.map_working_to_full_res(pts, clip=True)
    with pytest.raises(GeometryError):
        frame.map_working_to_full_res(pts, clip=False)
    with pytest.raises(GeometryError):
        frame.map_padded_to_full_res(pts, clip=True)
    with pytest.raises(GeometryError):
        frame.map_padded_to_full_res(pts, clip=False)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_points",
    [
        5.0,
        [1.0, 2.0, 3.0],
        np.zeros((1, 4, 2), dtype=np.float64),
        np.zeros((4, 3), dtype=np.float64),
        [["a", "b"]],
    ],
)
def test_preprocessed_frame_invalid_shapes_and_types_raise_geometry_error(bad_points):
    """Verify invalid point shapes and non-numeric inputs raise GeometryError."""
    frame = _make_frame()
    with pytest.raises(GeometryError):
        frame.map_padded_to_working(bad_points)  # type: ignore[arg-type]
    with pytest.raises(GeometryError):
        frame.map_working_to_full_res(bad_points)  # type: ignore[arg-type]
    with pytest.raises(GeometryError):
        frame.map_padded_to_full_res(bad_points)  # type: ignore[arg-type]


@pytest.mark.unit
def test_preprocessed_frame_clipping_behavior():
    """Verify clipping bounds on working/padded full-res mappers and unclipped behavior."""
    frame = _make_frame(full_shape=(200, 100), working_shape=(100, 50), scale_x=0.5, scale_y=0.5, padding_px=10)

    # map_padded_to_working has no clip parameter and subtracts padding directly
    padded_oob = np.array([[0.0, 0.0], [70.0, 120.0]], dtype=np.float64)
    working_oob = frame.map_padded_to_working(padded_oob)
    assert np.allclose(working_oob, [[-10.0, -10.0], [60.0, 110.0]])

    # map_working_to_full_res(clip=True) clamps to [0, w_full - 1] x [0, h_full - 1]
    clipped_from_working = frame.map_working_to_full_res(working_oob, clip=True)
    assert np.allclose(clipped_from_working, [[0.0, 0.0], [99.0, 199.0]])

    # map_padded_to_full_res(clip=True) clamps identically
    clipped_from_padded = frame.map_padded_to_full_res(padded_oob, clip=True)
    assert np.allclose(clipped_from_padded, [[0.0, 0.0], [99.0, 199.0]])

    # clip=False preserves unclipped coordinates
    unclipped_from_working = frame.map_working_to_full_res(working_oob, clip=False)
    assert np.allclose(unclipped_from_working, [[-20.0, -20.0], [120.0, 220.0]])
    unclipped_from_padded = frame.map_padded_to_full_res(padded_oob, clip=False)
    assert np.allclose(unclipped_from_padded, [[-20.0, -20.0], [120.0, 220.0]])

    # Degenerate full_res_bgr shape fails cleanly when clip=True
    empty_frame = _make_frame(full_shape=(0, 0), working_shape=(10, 10), scale_x=0.5, scale_y=0.5, padding_px=0)
    with pytest.raises(GeometryError):
        empty_frame.map_working_to_full_res(np.array([[1.0, 1.0]]), clip=True)


@pytest.mark.unit
def test_pipeline_result_contracts():
    """Verify QuadCandidate, DetectionResult, EnhancementResult, and ScanResult contracts."""
    corners = np.array([[0, 0], [100, 0], [100, 200], [0, 200]], dtype=np.float32)
    cand = QuadCandidate(corners=corners, source="contour", total_score=0.82)
    det = DetectionResult(
        success=True,
        corners_working=corners,
        corners_full_res=corners * 2.0,
        confidence=0.82,
        is_confident=True,
        needs_manual_review=False,
        selected_candidate=cand,
        candidates=[cand],
    )
    warped = np.full((200, 100, 3), 255, dtype=np.uint8)
    enh_img = np.full((200, 100), 255, dtype=np.uint8)
    enh = EnhancementResult(image=enh_img, mode="adaptive_gaussian", is_binary=True)
    artifacts = PipelineArtifacts(warped_raw=warped, stage_timings_ms={"total": 12.5})

    scan_without_enh = ScanResult(
        metadata=ImageMetadata(source_name="page1.jpg", width=200, height=400),
        detection=det,
        warped_image=warped,
        artifacts=artifacts,
    )
    assert scan_without_enh.final_image is warped

    scan_with_enh = ScanResult(
        metadata=ImageMetadata(source_name="page1.jpg", width=200, height=400),
        detection=det,
        warped_image=warped,
        enhancement=enh,
        artifacts=artifacts,
    )
    assert scan_with_enh.final_image is enh_img


@pytest.mark.unit
def test_cv_core_has_no_streamlit_dependency():
    """Verify CV core modules have no static or runtime Streamlit import side effects."""
    project_root = Path(__file__).resolve().parents[2]
    src_root = project_root / "src"
    for py_file in src_root.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "import streamlit" not in content, f"Forbidden streamlit import in {py_file}"
        assert "from streamlit" not in content, f"Forbidden streamlit import in {py_file}"

    # Verify in a clean subprocess so prior UI smoke tests do not pollute sys.modules
    check_script = (
        "import sys; "
        "import src, src.utils, src.preprocessing, src.edge_detection, "
        "src.morphology, src.detection, src.transformation, src.enhancement, "
        "src.scanner, src.export; "
        "assert 'streamlit' not in sys.modules, 'streamlit loaded by src imports'"
    )
    result = subprocess.run(
        [sys.executable, "-c", check_script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Isolated import check failed: {result.stderr or result.stdout}"
