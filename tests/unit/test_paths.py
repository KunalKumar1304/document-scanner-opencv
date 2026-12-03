"""Unit tests for src.utils.paths module."""

from pathlib import Path
import pytest

from src.utils.paths import (
    get_project_root,
    get_data_dir,
    get_logs_dir,
    get_config_dir,
    get_results_dir,
    get_config_path,
)


@pytest.mark.unit
def test_get_project_root():
    """Verify that get_project_root returns an existing directory containing config.yaml."""
    root = get_project_root()
    assert isinstance(root, Path)
    assert root.is_dir()
    assert (root / "config.yaml").exists()
    assert (root / "src").is_dir()


@pytest.mark.unit
def test_directory_helpers():
    """Verify standard directory getters return valid Paths."""
    root = get_project_root()
    assert get_data_dir() == root / "data"
    assert get_logs_dir() == root / "logs"
    assert get_logs_dir().is_dir()
    assert get_config_dir() == root / "config"
    assert get_results_dir() == root / "results"


@pytest.mark.unit
def test_get_config_path():
    """Verify get_config_path locates the main configuration file."""
    config_path = get_config_path("config.yaml")
    assert config_path.exists()
    assert config_path.is_file()
    assert config_path.name == "config.yaml"
