"""Input validation helpers used across the application boundary.

Validators are pure functions that return ``bool``. They do not raise
exceptions — callers decide how to react to invalid input.
"""

from __future__ import annotations

import pandas as pd

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_REQUIRED_OHLCV_COLUMNS = {"open", "high", "low", "close", "volume"}


def validate_ticker(ticker: str) -> bool:
    """Check that a ticker symbol is structurally valid.

    Args:
        ticker: The ticker string to validate (e.g. ``"RELIANCE.NS"``).

    Returns:
        ``True`` if the ticker is a non-empty string, entirely uppercase
        (ignoring the ``.`` separator and digits), and at most 20 characters.
        ``False`` otherwise.
    """
    if not isinstance(ticker, str) or not ticker.strip():
        logger.debug("validate_ticker failed: empty or non-string input")
        return False
    if len(ticker) > 20:
        logger.debug("validate_ticker failed: ticker '%s' exceeds 20 chars", ticker)
        return False
    alpha_part = ticker.replace(".", "").replace("-", "")
    if not alpha_part:
        return False
    if not alpha_part == alpha_part.upper():
        logger.debug("validate_ticker failed: ticker '%s' is not uppercase", ticker)
        return False
    return True


def validate_period(period: str) -> bool:
    """Check that a period string is accepted by yfinance.

    Args:
        period: Period string such as ``"1y"`` or ``"6mo"``.

    Returns:
        ``True`` if *period* is in the allowed set defined in
        ``config.settings.VALID_PERIODS``.
    """
    if period not in settings.VALID_PERIODS:
        logger.debug(
            "validate_period failed: '%s' not in %s", period, settings.VALID_PERIODS
        )
        return False
    return True


def validate_dataframe(df: pd.DataFrame) -> bool:
    """Check that a DataFrame has the expected OHLCV columns and is non-empty.

    Args:
        df: The DataFrame to validate. Expects lowercase column names
            ``open``, ``high``, ``low``, ``close``, ``volume``.

    Returns:
        ``True`` if all required columns are present and the DataFrame has at
        least one row. ``False`` otherwise.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        logger.debug("validate_dataframe failed: input is not a DataFrame")
        return False
    if df.empty:
        logger.debug("validate_dataframe failed: DataFrame is empty")
        return False
    missing = _REQUIRED_OHLCV_COLUMNS - set(df.columns)
    if missing:
        logger.debug("validate_dataframe failed: missing columns %s", missing)
        return False
    return True
