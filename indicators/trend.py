"""Trend indicators: SMA, EMA, MACD.

Implemented with pure pandas — no external indicator library required.
All functions accept a DataFrame with at least a ``close`` column and
return either a ``pd.Series`` or an annotated ``pd.DataFrame``.
"""

from __future__ import annotations

import pandas as pd

from utils.logger import get_logger
from utils.validators import validate_dataframe

logger = get_logger(__name__)


def calculate_sma(df: pd.DataFrame, period: int) -> pd.Series:
    """Compute Simple Moving Average of the closing price.

    Args:
        df: OHLCV DataFrame with at least a ``close`` column.
        period: Number of bars for the rolling window.

    Returns:
        A ``pd.Series`` of SMA values indexed like *df*, named
        ``SMA_{period}``.

    Raises:
        ValueError: If *df* fails validation or *period* is not positive.
    """
    if not validate_dataframe(df):
        raise ValueError("Invalid DataFrame passed to calculate_sma.")
    if period <= 0:
        raise ValueError(f"period must be a positive integer, got {period}.")

    logger.debug("Calculating SMA(%d)", period)
    result = df["close"].rolling(window=period).mean()
    result.name = f"SMA_{period}"
    return result


def calculate_ema(df: pd.DataFrame, period: int) -> pd.Series:
    """Compute Exponential Moving Average of the closing price.

    Args:
        df: OHLCV DataFrame with at least a ``close`` column.
        period: Span for exponential smoothing.

    Returns:
        A ``pd.Series`` of EMA values indexed like *df*, named
        ``EMA_{period}``.

    Raises:
        ValueError: If *df* fails validation or *period* is not positive.
    """
    if not validate_dataframe(df):
        raise ValueError("Invalid DataFrame passed to calculate_ema.")
    if period <= 0:
        raise ValueError(f"period must be a positive integer, got {period}.")

    logger.debug("Calculating EMA(%d)", period)
    result = df["close"].ewm(span=period, adjust=False).mean()
    result.name = f"EMA_{period}"
    return result


def calculate_macd(
    df: pd.DataFrame,
    fast: int,
    slow: int,
    signal: int,
) -> pd.DataFrame:
    """Compute Moving Average Convergence Divergence.

    Args:
        df: OHLCV DataFrame with at least a ``close`` column.
        fast: Fast EMA period.
        slow: Slow EMA period.
        signal: Signal-line smoothing period.

    Returns:
        A ``pd.DataFrame`` with three columns:
        - ``macd``: The MACD line (fast EMA − slow EMA).
        - ``macd_signal``: The signal line (EMA of the MACD line).
        - ``macd_histogram``: Difference between MACD and signal.

    Raises:
        ValueError: If *df* fails validation or any period is not positive.
    """
    if not validate_dataframe(df):
        raise ValueError("Invalid DataFrame passed to calculate_macd.")
    for name, val in [("fast", fast), ("slow", slow), ("signal", signal)]:
        if val <= 0:
            raise ValueError(f"{name} must be a positive integer, got {val}.")

    logger.debug("Calculating MACD(%d, %d, %d)", fast, slow, signal)
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame(
        {"macd": macd_line, "macd_signal": signal_line, "macd_histogram": histogram},
        index=df.index,
    )
