"""Configuration management utility.

Loads and validates the project configuration from YAML files.
"""

from pathlib import Path
from typing import Any
import yaml

from src.utils.paths import get_config_path


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and parse the project configuration YAML file.

    Args:
        config_path: Optional explicit path to the configuration file.
            If None, resolves using get_config_path().

    Returns:
        dict[str, Any]: Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file cannot be found.
        ValueError: If the configuration file is empty or malformed.
    """
    if config_path is None:
        target_path = get_config_path("config.yaml")
    else:
        target_path = Path(config_path).resolve()

    if not target_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at: {target_path}"
        )

    if not target_path.is_file():
        raise ValueError(
            f"Configuration path is not a regular file: {target_path}"
        )

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Failed to parse configuration YAML at {target_path}: {exc}"
        ) from exc

    if data is None:
        raise ValueError(
            f"Configuration file at {target_path} is empty."
        )

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected dictionary at root of configuration, got {type(data).__name__}."
        )

    return data


def get_config_value(config: dict[str, Any], key_path: str, default: Any = None) -> Any:
    """Retrieve a nested configuration value using a dot-separated key path.

    Args:
        config: Configuration dictionary.
        key_path: Dot-separated path string (e.g., 'logging.level', 'edge_detection.canny.low_threshold').
        default: Fallback value if key is not found.

    Returns:
        Value at key_path or default if not found.
    """
    keys = key_path.split(".")
    current: Any = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current
