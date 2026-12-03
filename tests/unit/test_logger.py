"""Unit tests for src.utils.logger module."""

import logging
from pathlib import Path
import pytest

from src.utils.logger import setup_logger, get_logger


@pytest.mark.unit
def test_setup_logger_creates_file_and_logs(tmp_path: Path):
    """Verify setup_logger creates log file and correctly writes log records."""
    log_file = tmp_path / "test.log"
    test_logger = setup_logger(
        name="unit_test_logger_1",
        level="DEBUG",
        log_to_console=False,
        log_to_file=True,
        log_file=log_file,
    )

    test_message = "Test message for file verification"
    test_logger.info(test_message)

    # Flush handlers to ensure content is written to disk
    for handler in test_logger.handlers:
        handler.flush()

    assert log_file.exists(), "Log file was not created."
    content = log_file.read_text(encoding="utf-8")
    assert test_message in content
    assert "[INFO]" in content
    assert "unit_test_logger_1" in content


@pytest.mark.unit
def test_setup_logger_prevents_duplicate_handlers(tmp_path: Path):
    """Verify that repeatedly calling setup_logger on the same logger does not add duplicate handlers."""
    log_file = tmp_path / "dedup.log"
    logger1 = setup_logger(
        name="unit_test_logger_dedup",
        level="INFO",
        log_to_console=True,
        log_to_file=True,
        log_file=log_file,
    )
    initial_handler_count = len(logger1.handlers)

    # Call setup_logger again with the same name
    logger2 = setup_logger(
        name="unit_test_logger_dedup",
        level="DEBUG",
        log_to_console=True,
        log_to_file=True,
        log_file=log_file,
    )

    assert len(logger2.handlers) == initial_handler_count
    assert logger1 is logger2


@pytest.mark.unit
def test_get_logger_retrieves_or_initializes():
    """Verify get_logger returns an initialized Logger instance."""
    logger = get_logger("unit_test_get_logger")
    assert isinstance(logger, logging.Logger)
    assert len(logger.handlers) > 0
