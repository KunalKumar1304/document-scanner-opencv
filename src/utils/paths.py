"""Filesystem and directory path utilities for the Document Scanner project.

Provides reliable, path-independent access to project root, data, logs,
configuration, and results directories.
"""

from pathlib import Path


def get_project_root() -> Path:
    """Return the absolute Path to the project root directory.

    Calculates the root relative to this utility's location in src/utils/.
    """
    return Path(__file__).resolve().parents[2]


def get_data_dir() -> Path:
    """Return the absolute Path to the data directory."""
    return get_project_root() / "data"


def get_logs_dir() -> Path:
    """Return the absolute Path to the logs directory, ensuring it exists."""
    logs_dir = get_project_root() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def get_config_dir() -> Path:
    """Return the absolute Path to the config directory."""
    return get_project_root() / "config"


def get_results_dir() -> Path:
    """Return the absolute Path to the results directory."""
    return get_project_root() / "results"


def get_config_path(filename: str = "config.yaml") -> Path:
    """Return the absolute Path to a configuration file.

    Checks the project root first, then the config/ subdirectory.

    Args:
        filename: Name of the configuration file.

    Returns:
        Path to the configuration file.
    """
    root_path = get_project_root() / filename
    if root_path.exists():
        return root_path

    config_subpath = get_config_dir() / filename
    if config_subpath.exists():
        return config_subpath

    # Default to root path even if it doesn't exist yet (for clear error messaging)
    return root_path
