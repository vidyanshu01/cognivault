"""Structured logging configuration for Cognivault AI backend."""

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with consistent timestamped formatting."""
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=resolved_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
