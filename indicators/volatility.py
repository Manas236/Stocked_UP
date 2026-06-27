"""Volatility indicators: Bollinger Bands, ATR.

Implemented with pure pandas — no external indicator library required.
"""

from __future__ import annotations

import pandas as pd

from utils.logger import get_logger
from utils.validators import validate_dataframe

logger = get_logger(__name__)


def calculate_bollinger_bands(
    df: pd.DataFrame,
    period: int,
    std_dev: float,
) -> pd.DataFrame:
    """Compute Bollinger Bands around the closing price.

    Args:
        df: OHLCV DataFrame with at least a ``close`` column.
        period: Rolling window for the middle band (SMA). Commonly 20.
        std_dev: Number of standard deviations for the upper/lower bands.

    Returns:
        A ``pd.DataFrame`` with three columns:
        - ``bb_upper``: Upper band (SMA + std_dev × σ).
        - ``bb_middle``: Middle band (SMA).
        - ``bb_lower``: Lower band (SMA − std_dev × σ).

    Raises:
        ValueError: If *df* fails validation, *period* ≤ 0, or *std_dev* ≤ 0.
    """
    if not validate_dataframe(df):
        raise ValueError("Invalid DataFrame passed to calculate_bollinger_bands.")
    if period <= 0:
        raise ValueError(f"period must be a positive integer, got {period}.")
    if std_dev <= 0:
        raise ValueError(f"std_dev must be a positive number, got {std_dev}.")

    logger.debug("Calculating Bollinger Bands(period=%d, std_dev=%.1f)", period, std_dev)
    middle = df["close"].rolling(window=period).mean()
    std = df["close"].rolling(window=period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std

    return pd.DataFrame(
        {"bb_upper": upper, "bb_middle": middle, "bb_lower": lower},
        index=df.index,
    )


def calculate_atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Compute the Average True Range using Wilder's smoothing.

    Args:
        df: OHLCV DataFrame with ``high``, ``low``, and ``close`` columns.
        period: Smoothing period (commonly 14).

    Returns:
        A ``pd.Series`` of ATR values indexed like *df*, named
        ``ATR_{period}``.

    Raises:
        ValueError: If *df* fails validation or *period* is not positive.
    """
    if not validate_dataframe(df):
        raise ValueError("Invalid DataFrame passed to calculate_atr.")
    if period <= 0:
        raise ValueError(f"period must be a positive integer, got {period}.")

    logger.debug("Calculating ATR(%d)", period)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    atr.name = f"ATR_{period}"
    return atr
