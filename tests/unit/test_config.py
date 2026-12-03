"""Unit tests for src.utils.config module."""

from pathlib import Path
import pytest

from src.utils.config import load_config, get_config_value


@pytest.mark.unit
def test_load_default_config():
    """Verify loading default config.yaml returns expected dictionary structure."""
    config = load_config()
    assert isinstance(config, dict)
    assert config["project"]["name"] == "Document Scanner App"
    assert config["project"]["version"] == "0.1.0"


@pytest.mark.unit
def test_load_config_nonexistent(tmp_path: Path):
    """Verify loading from non-existent path raises FileNotFoundError."""
    missing_file = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(missing_file)


@pytest.mark.unit
def test_load_config_empty(tmp_path: Path):
    """Verify loading an empty YAML file raises ValueError."""
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="is empty"):
        load_config(empty_file)


@pytest.mark.unit
def test_load_config_malformed(tmp_path: Path):
    """Verify loading a malformed YAML file raises ValueError."""
    malformed_file = tmp_path / "malformed.yaml"
    malformed_file.write_text("key: [unclosed list", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse configuration YAML"):
        load_config(malformed_file)


@pytest.mark.unit
def test_load_config_not_a_dict(tmp_path: Path):
    """Verify loading a YAML file with a non-dictionary root raises ValueError."""
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected dictionary at root"):
        load_config(list_file)


@pytest.mark.unit
def test_get_config_value():
    """Verify nested key path retrieval with get_config_value."""
    data = {
        "logging": {"level": "DEBUG"},
        "edge_detection": {"canny": {"low_threshold": 50}},
    }
    assert get_config_value(data, "logging.level") == "DEBUG"
    assert get_config_value(data, "edge_detection.canny.low_threshold") == 50
    assert get_config_value(data, "missing.key", default=100) == 100
    assert get_config_value(data, "edge_detection.sobel.ksize") is None
