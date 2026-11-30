"""
Structured logging for Bot-CryptoV2.

Provides a consistent logging interface using Python's logging module
with rich formatting for terminal output and file rotation.
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional

try:  # rich is optional (e.g. Kaggle images without internet)
    from rich.logging import RichHandler
    from rich.console import Console
    _HAS_RICH = True
except ImportError:  # pragma: no cover - fallback path
    RichHandler = None  # type: ignore[assignment]
    Console = None  # type: ignore[assignment]
    _HAS_RICH = False


# Project root
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
LOG_DIR = PROJECT_ROOT / "logs"


def setup_logger(
    name: str = "bot_crypto",
    level: str = "INFO",
    log_file: Optional[str] = None,
    max_bytes: int = 10_485_760,  # 10MB
    backup_count: int = 5,
) -> logging.Logger:
    """
    Set up a logger with rich terminal output and optional file logging.

    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (relative to project root). None = no file logging.
        max_bytes: Max size per log file before rotation
        backup_count: Number of rotated log files to keep

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Prevent duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    # Terminal handler (rich when available, plain logging otherwise)
    if _HAS_RICH:
        console_handler = RichHandler(
            console=Console(stderr=True),
            rich_tracebacks=True,
            show_time=True,
            show_path=False,
        )
        console_format = logging.Formatter("%(message)s", datefmt="[%X]")
    else:
        console_handler = logging.StreamHandler(sys.stderr)
        console_format = logging.Formatter(
            "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        # log_file dari config bisa relatif ke project root (mis. "logs/bot.log")
        # atau absolute. Jangan digabung dengan LOG_DIR lagi — dulu menghasilkan
        # logs/logs/bot.log karena config sudah memuat prefix "logs/".
        file_path = Path(log_file) if Path(log_file).is_absolute() else PROJECT_ROOT / log_file
        file_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            file_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)  # File always gets DEBUG
        file_format = logging.Formatter(
            "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "bot_crypto") -> logging.Logger:
    """Get an existing logger by name."""
    return logging.getLogger(name)
