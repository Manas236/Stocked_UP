"""Momentum indicators: RSI, Stochastic Oscillator.

Implemented with pure pandas — no external indicator library required.
"""

from __future__ import annotations

import pandas as pd

from utils.logger import get_logger
from utils.validators import validate_dataframe

logger = get_logger(__name__)


def calculate_rsi(df: pd.DataFrame, period: int) -> pd.Series:
    """Compute the Relative Strength Index using Wilder's smoothing.

    Args:
        df: OHLCV DataFrame with at least a ``close`` column.
        period: Look-back period (commonly 14).

    Returns:
        A ``pd.Series`` of RSI values (0–100) indexed like *df*, named
        ``RSI_{period}``.

    Raises:
        ValueError: If *df* fails validation or *period* is not positive.
    """
    if not validate_dataframe(df):
        raise ValueError("Invalid DataFrame passed to calculate_rsi.")
    if period <= 0:
        raise ValueError(f"period must be a positive integer, got {period}.")

    logger.debug("Calculating RSI(%d)", period)
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothing = EWM with alpha = 1/period
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    rsi.name = f"RSI_{period}"
    return rsi


def calculate_stochastic(
    df: pd.DataFrame,
    k_period: int,
    d_period: int,
) -> pd.DataFrame:
    """Compute the Stochastic Oscillator (%K and %D).

    Args:
        df: OHLCV DataFrame with ``high``, ``low``, and ``close`` columns.
        k_period: Look-back window for %K (commonly 14).
        d_period: Smoothing window for %D (commonly 3).

    Returns:
        A ``pd.DataFrame`` with two columns:
        - ``stoch_k``: Raw stochastic %K line.
        - ``stoch_d``: Smoothed %D signal line.

    Raises:
        ValueError: If *df* fails validation or either period is not positive.
    """
    if not validate_dataframe(df):
        raise ValueError("Invalid DataFrame passed to calculate_stochastic.")
    for name, val in [("k_period", k_period), ("d_period", d_period)]:
        if val <= 0:
            raise ValueError(f"{name} must be a positive integer, got {val}.")

    logger.debug("Calculating Stochastic(%d, %d)", k_period, d_period)
    lowest_low = df["low"].rolling(window=k_period).min()
    highest_high = df["high"].rolling(window=k_period).max()
    denom = (highest_high - lowest_low).replace(0, float("nan"))
    stoch_k = 100 * (df["close"] - lowest_low) / denom
    stoch_d = stoch_k.rolling(window=d_period).mean()

    return pd.DataFrame(
        {"stoch_k": stoch_k, "stoch_d": stoch_d},
        index=df.index,
    )
