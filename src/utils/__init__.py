"""Shared utility modules (configuration, logging, path management, validation, contracts)."""

from src.utils.paths import (
    get_project_root,
    get_data_dir,
    get_logs_dir,
    get_config_dir,
    get_results_dir,
    get_config_path,
)
from src.utils.config import load_config, get_config_value, validate_config
from src.utils.logger import setup_logger, get_logger
from src.utils.environment import inspect_environment
from src.utils.exceptions import (
    ScannerError,
    ConfigurationError,
    ImageLoadError,
    InvalidImageError,
    DetectionFailedError,
    GeometryError,
    ExportError,
)
from src.utils.types import (
    ImageMetadata,
    PreprocessedFrame,
    QuadCandidate,
    DetectionResult,
    EnhancementResult,
    PipelineArtifacts,
    ScanResult,
)

__all__ = [
    "get_project_root",
    "get_data_dir",
    "get_logs_dir",
    "get_config_dir",
    "get_results_dir",
    "get_config_path",
    "load_config",
    "get_config_value",
    "validate_config",
    "setup_logger",
    "get_logger",
    "inspect_environment",
    "ScannerError",
    "ConfigurationError",
    "ImageLoadError",
    "InvalidImageError",
    "DetectionFailedError",
    "GeometryError",
    "ExportError",
    "ImageMetadata",
    "PreprocessedFrame",
    "QuadCandidate",
    "DetectionResult",
    "EnhancementResult",
    "PipelineArtifacts",
    "ScanResult",
]
