"""Logging initialization and configuration utility.

Provides a unified logging setup supporting console and rotating file output
with structured timestamps and duplicate handler prevention.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from src.utils.paths import get_logs_dir, get_project_root


DEFAULT_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logger(
    name: str = "document_scanner",
    level: str | int = "INFO",
    log_to_console: bool = True,
    log_to_file: bool = True,
    log_file: Optional[Path | str] = None,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Configure and return a Logger instance.

    Prevents handler duplication when called multiple times with the same name.

    Args:
        name: Name of the logger (typically module or component name).
        level: Logging level (e.g., 'DEBUG', 'INFO', 'WARNING', 'ERROR').
        log_to_console: Whether to attach a console StreamHandler.
        log_to_file: Whether to attach a file RotatingFileHandler.
        log_file: Optional path to log file. Defaults to logs/scanner.log.
        max_bytes: Maximum log file size in bytes before rotation.
        backup_count: Number of rotated backup files to preserve.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)

    if isinstance(level, str):
        numeric_level = getattr(logging, level.upper(), logging.INFO)
    else:
        numeric_level = level

    logger.setLevel(numeric_level)

    # Avoid duplicate handlers if already configured
    if logger.handlers:
        return logger

    # Ensure logger doesn't propagate to root to avoid duplicate root logging
    logger.propagate = False

    formatter = logging.Formatter(fmt=DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)

    if log_to_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_to_file:
        if log_file is None:
            resolved_log_path = get_logs_dir() / "scanner.log"
        else:
            resolved_log_path = Path(log_file)
            if not resolved_log_path.is_absolute():
                resolved_log_path = get_project_root() / resolved_log_path
            resolved_log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            filename=str(resolved_log_path),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "document_scanner") -> logging.Logger:
    """Retrieve an existing logger or create a default one.

    Args:
        name: Logger name.

    Returns:
        logging.Logger: Existing or newly configured logger.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name=name)
    return logger
