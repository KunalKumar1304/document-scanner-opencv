"""Unit tests for Phase 3 morphological operations and binary gap bridging."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from src.morphology import (
    MorphologyResult,
    apply_closing,
    apply_dilation,
    apply_erosion,
    apply_morphology_sequence,
    apply_opening,
    bridge_edge_gaps,
    create_kernel,
)
from src.utils.config import load_config
from src.utils.exceptions import ConfigurationError, InvalidImageError
from src.utils.types import PipelineArtifacts


@pytest.mark.unit
def test_create_kernel_shapes_and_non_square_dimensions():
    """Verify RECT, CROSS, ELLIPSE kernels and exact (height, width) non-square shapes."""
    rect = create_kernel("RECT", (3, 5))
    assert rect.shape == (3, 5)
    assert rect.dtype == np.uint8
    assert np.all(rect == 1)

    cross = create_kernel("CROSS", (5, 5))
    assert cross.shape == (5, 5)
    assert int(cross[0, 0]) == 0
    assert np.all(cross[2, :] == 1)
    assert np.all(cross[:, 2] == 1)

    ellipse = create_kernel("ELLIPSE", (5, 7))
    assert ellipse.shape == (5, 7)
    assert int(ellipse[0, 0]) == 0
    assert int(ellipse[2, 3]) == 1

    with pytest.raises(ConfigurationError):
        create_kernel("DIAMOND", (5, 5))
    with pytest.raises(ConfigurationError):
        create_kernel("RECT", (4, 5))
    with pytest.raises(ConfigurationError):
        create_kernel("RECT", (0, 5))
    with pytest.raises(ConfigurationError):
        create_kernel("RECT", (True, 5))  # type: ignore[arg-type]


@pytest.mark.unit
def test_atomic_morphology_binary_and_grayscale_inputs():
    """Verify atomic ops support both {0, 255} binary and continuous grayscale uint8 images."""
    # Binary input preserves strict {0, 255} semantics
    binary = np.zeros((40, 40), dtype=np.uint8)
    binary[18:22, 10:30] = 255
    binary[5, 5] = 255  # Isolated 1px noise

    dil = apply_dilation(binary, kernel_shape="RECT", kernel_size=(3, 3), iterations=1)
    ero = apply_erosion(binary, kernel_shape="RECT", kernel_size=(3, 3), iterations=1)
    opn = apply_opening(binary, kernel_shape="RECT", kernel_size=(3, 3), iterations=1)
    cls = apply_closing(binary, kernel_shape="RECT", kernel_size=(3, 3), iterations=1)

    for out in (dil, ero, opn, cls):
        assert out.dtype == np.uint8 and out.shape == binary.shape
        assert set(np.unique(out)).issubset({0, 255})

    assert int(np.count_nonzero(dil)) > int(np.count_nonzero(binary))
    assert int(opn[5, 5]) == 0  # Opening removes isolated 1px speckle
    assert int(np.count_nonzero(opn[18:22, 10:30])) > 0

    # Grayscale [0, 255] input works on atomic ops and raises when require_binary=True
    gray = np.arange(1600, dtype=np.uint8).reshape(40, 40) % 200
    gray_dil = apply_dilation(gray, kernel_size=(3, 3), iterations=1)
    assert gray_dil.dtype == np.uint8 and gray_dil.shape == gray.shape
    assert int(gray_dil[20, 20]) >= int(gray[20, 20])

    with pytest.raises(InvalidImageError, match="strictly binary"):
        apply_dilation(gray, require_binary=True)

    # Non-2D or non-uint8 rejected
    with pytest.raises(InvalidImageError):
        apply_erosion(np.zeros((20, 20, 3), dtype=np.uint8))
    with pytest.raises(InvalidImageError):
        apply_opening(np.zeros((20, 20), dtype=np.float32))


@pytest.mark.unit
def test_morphology_iteration_precedence_and_zero_iterations():
    """Verify explicit arg > config (dict or scalar) > built-in default precedence."""
    img = np.zeros((32, 32), dtype=np.uint8)
    img[15, 10:22] = 255
    img[15, 15:17] = 0  # 2px gap

    # Explicit 0 iterations returns an owned copy matching input
    zero_out = apply_dilation(img, iterations=0)
    assert np.array_equal(zero_out, img)
    assert not np.shares_memory(zero_out, img)

    # Scalar morphology.iterations config support
    cfg_scalar = deepcopy(load_config(validate=True))
    cfg_scalar["morphology"]["iterations"] = 0
    assert np.array_equal(apply_dilation(img, config=cfg_scalar), img)
    # Explicit argument overrides scalar config
    dil_override = apply_dilation(img, config=cfg_scalar, iterations=1)
    assert int(np.count_nonzero(dil_override)) > int(np.count_nonzero(img))

    # Dict morphology.iterations config support vs explicit override
    cfg_dict = deepcopy(load_config(validate=True))
    cfg_dict["morphology"]["iterations"]["closing"] = 0
    assert int(apply_closing(img, config=cfg_dict)[15, 15]) == 0
    assert int(apply_closing(img, config=cfg_dict, iterations=1)[15, 15]) == 255


@pytest.mark.unit
def test_bridge_edge_gaps_binary_contract_closing_default_and_distractor_separation():
    """Verify bridge_edge_gaps bridges small breaks without merging nearby distractors."""
    # Reject grayscale non-binary input
    gray = np.full((48, 48), 120, dtype=np.uint8)
    with pytest.raises(InvalidImageError, match="strictly binary"):
        bridge_edge_gaps(gray)

    # Synthetic broken document edge at row 20 with a 3px gap (cols 24..26),
    # plus a parallel background distractor at row 32 (12px away -> must NOT merge)
    edges = np.zeros((64, 64), dtype=np.uint8)
    edges[20, 10:24] = 255
    edges[20, 27:48] = 255
    edges[32, 10:48] = 255
    snapshot = edges.copy()

    # Read-only and non-contiguous check
    edges_ro = edges.copy()
    edges_ro.setflags(write=False)

    artifacts = PipelineArtifacts()
    res = bridge_edge_gaps(edges_ro, artifacts=artifacts)
    assert isinstance(res, MorphologyResult)
    assert res.operations_applied == ["close(2)"]  # closing-first, dilation & opening disabled
    assert set(np.unique(res.image)).issubset({0, 255})
    assert np.array_equal(edges, snapshot)

    # Gap is closed cleanly
    assert np.all(res.image[20, 10:48] == 255)
    # Separation from background distractor is preserved (empty rows between row 20 and row 32)
    assert np.all(res.image[22:31, :] == 0)

    # PipelineArtifacts populated
    assert artifacts.morphology_edges is res.image
    assert artifacts.stage_timings_ms["morphology"] >= 0.0

    # Explicit dilation and opening overrides are respected in order
    res_custom = bridge_edge_gaps(
        edges_ro,
        close_iterations=1,
        dilate_iterations=1,
        open_iterations=1,
    )
    assert res_custom.operations_applied == ["close(1)", "dilate(1)", "open(1)"]


@pytest.mark.unit
def test_morphology_sequence_and_non_contiguous_views():
    """Verify apply_morphology_sequence handles non-contiguous inputs and non-square kernels."""
    base = np.zeros((50, 70), dtype=np.uint8)
    base[20, 10:60] = 255
    base[20, 30:33] = 0  # Horizontal 3px break

    transposed_view = base.T  # Non-contiguous (70, 50) view with vertical 3px break
    assert not transposed_view.flags.c_contiguous

    res = apply_morphology_sequence(
        transposed_view,
        operations=("close", "open"),
        kernel_shape="RECT",
        kernel_size=(5, 3),  # Vertical-dominant odd kernel
        iterations={"close": 1, "open": 0},
    )
    assert res.image.shape == (70, 50)
    assert res.image.flags.c_contiguous
    assert res.operations_applied == ["close(1)"]
    assert np.all(res.image[10:60, 20] == 255)

    with pytest.raises(ConfigurationError):
        apply_morphology_sequence(base, operations=())
    with pytest.raises(ConfigurationError):
        apply_morphology_sequence(base, operations=("unknown",))
