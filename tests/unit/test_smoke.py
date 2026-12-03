"""Phase 0 Smoke Tests.

Verifies runtime availability, core dependencies, package imports,
and project configuration readability.
"""

import importlib
import sys
from pathlib import Path
import pytest

from src.utils.config import load_config
from src.utils.paths import get_project_root


@pytest.mark.smoke
def test_python_runtime_accessible():
    """Verify that Python runtime is accessible and conforms to version requirements."""
    assert sys.version_info >= (3, 13), f"Expected Python >= 3.13, got {sys.version}"
    assert Path(sys.executable).is_file(), f"Python executable does not exist: {sys.executable}"


@pytest.mark.smoke
def test_opencv_available():
    """Verify that OpenCV is installed and functional."""
    import cv2
    import numpy as np

    assert hasattr(cv2, "__version__"), "OpenCV version attribute missing."
    assert isinstance(cv2.__version__, str) and len(cv2.__version__) > 0

    # Test basic matrix creation and operations
    dummy_img = np.zeros((10, 10, 3), dtype=np.uint8)
    gray = cv2.cvtColor(dummy_img, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (10, 10)


@pytest.mark.smoke
def test_numpy_available():
    """Verify that NumPy is installed and functional."""
    import numpy as np

    assert hasattr(np, "__version__"), "NumPy version attribute missing."
    arr = np.array([1, 2, 3, 4], dtype=np.float32)
    assert arr.sum() == 10.0


@pytest.mark.smoke
def test_streamlit_available():
    """Verify that Streamlit is installed."""
    import streamlit as st

    assert hasattr(st, "__version__"), "Streamlit version attribute missing."
    assert isinstance(st.__version__, str) and len(st.__version__) > 0


@pytest.mark.smoke
def test_matplotlib_available():
    """Verify that Matplotlib is installed and functional in headless/non-interactive mode."""
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt

    assert hasattr(matplotlib, "__version__"), "Matplotlib version attribute missing."
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    plt.close(fig)


@pytest.mark.smoke
def test_pillow_available():
    """Verify that Pillow is installed and functional."""
    import PIL
    from PIL import Image

    assert hasattr(PIL, "__version__"), "Pillow version attribute missing."
    img = Image.new("RGB", (10, 10), color="white")
    assert img.size == (10, 10)


@pytest.mark.smoke
def test_pytest_configuration_works():
    """Verify that Pytest test discovery and execution is functional."""
    assert True


@pytest.mark.smoke
@pytest.mark.parametrize(
    "package_name",
    [
        "src",
        "src.preprocessing",
        "src.edge_detection",
        "src.morphology",
        "src.detection",
        "src.transformation",
        "src.enhancement",
        "src.scanner",
        "src.export",
        "src.utils",
        "app",
        "app.components",
        "app.pages",
    ],
)
def test_project_packages_importable(package_name: str):
    """Verify that all modular project packages and subpackages can be imported."""
    module = importlib.import_module(package_name)
    assert module is not None


@pytest.mark.smoke
def test_project_configuration_file_exists_and_readable():
    """Verify that config.yaml exists at the root and can be parsed into a dictionary."""
    root = get_project_root()
    config_file = root / "config.yaml"
    assert config_file.exists(), f"Configuration file missing at {config_file}"

    config = load_config(config_file)
    assert isinstance(config, dict), "Configuration must be parsed into a dictionary."
    assert "project" in config
    assert "logging" in config
    assert "preprocessing" in config
    assert "edge_detection" in config
    assert "morphology" in config
    assert "detection" in config
    assert "transformation" in config
    assert "enhancement" in config
    assert "application" in config
    assert "experiments" in config
    assert config["project"]["name"] == "Document Scanner App"
