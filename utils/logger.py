"""Centralised logging factory for stock-dashboard.

Every module should obtain its logger via ``get_logger(__name__)`` rather
than calling ``logging.getLogger`` directly. This ensures a consistent
format and that the log level is driven by ``config.settings``.
"""

from __future__ import annotations

import logging
import sys

from config.settings import settings

_LOG_FORMAT = "[%(levelname)s] %(asctime)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))

_root_logger = logging.getLogger("stock_dashboard")
_root_logger.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))
if not _root_logger.handlers:
    _root_logger.addHandler(_handler)
_root_logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger namespaced under the stock_dashboard root.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A ``logging.Logger`` instance that inherits level and handler from
        the root ``stock_dashboard`` logger.
    """
    return _root_logger.getChild(name)
