"""Unit tests for src.utils.environment module."""

import pytest

from src.utils.environment import inspect_environment


@pytest.mark.unit
def test_inspect_environment_structure():
    """Verify inspect_environment returns complete system diagnostics."""
    env = inspect_environment()
    assert isinstance(env, dict)
    assert "python_version" in env
    assert "executable" in env
    assert "platform" in env
    assert "system" in env
    assert "packages" in env
    assert "all_critical_packages_available" in env

    packages = env["packages"]
    for pkg in ["cv2", "numpy", "streamlit", "matplotlib", "PIL", "pytest", "yaml"]:
        assert pkg in packages, f"Package {pkg} missing from diagnostics report."
        assert packages[pkg]["installed"] is True, f"Package {pkg} reported not installed."

    assert env["all_critical_packages_available"] is True
