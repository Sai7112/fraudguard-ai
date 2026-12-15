"""Centralized logging configuration for FraudGuard AI."""

import logging

from logging.handlers import RotatingFileHandler
from pathlib import Path


ROOT = Path(__file__).resolve().parent

LOG_DIR = ROOT / "logs"


def get_logger(name="fraudguard"):
    """Create and configure an application logger."""

    logger = logging.getLogger(name)

    logger.setLevel(logging.INFO)

    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    # Console logging
    console_handler = logging.StreamHandler()

    console_handler.setFormatter(formatter)

    logger.addHandler(console_handler)

    # File logging
    try:
        LOG_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        file_handler = RotatingFileHandler(
            LOG_DIR / "fraudguard.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8"
        )

        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)

    except OSError:
        logger.warning(
            "File logging unavailable. "
            "Using console logging only."
        )

    return logger