"""Pytest tests for all indicator functions.

All tests use a synthetic 200-row OHLCV DataFrame generated with NumPy.
No network calls are made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from indicators.momentum import calculate_rsi, calculate_stochastic
from indicators.trend import calculate_ema, calculate_macd, calculate_sma
from indicators.volatility import calculate_atr, calculate_bollinger_bands

# ── Fixtures ──────────────────────────────────────────────────────────────────

_N_ROWS = 200


@pytest.fixture()
def ohlcv_df() -> pd.DataFrame:
    """Return a synthetic 200-row OHLCV DataFrame with a DatetimeIndex."""
    rng = np.random.default_rng(seed=42)
    close = 1000.0 + np.cumsum(rng.normal(0, 10, _N_ROWS))
    high = close + rng.uniform(5, 20, _N_ROWS)
    low = close - rng.uniform(5, 20, _N_ROWS)
    open_ = close + rng.normal(0, 5, _N_ROWS)
    volume = rng.integers(100_000, 1_000_000, _N_ROWS).astype(float)

    index = pd.date_range("2023-01-01", periods=_N_ROWS, freq="D")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


# ── SMA ───────────────────────────────────────────────────────────────────────


def test_sma_return_type(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_sma(ohlcv_df, period=20)
    assert isinstance(result, pd.Series)


def test_sma_name(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_sma(ohlcv_df, period=20)
    assert result.name == "SMA_20"


def test_sma_warmup_nans(ohlcv_df: pd.DataFrame) -> None:
    period = 20
    result = calculate_sma(ohlcv_df, period=period)
    # First (period-1) values are NaN; from index period-1 onward, values exist.
    assert result.iloc[period - 1 :].notna().all()


def test_sma_length(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_sma(ohlcv_df, period=20)
    assert len(result) == len(ohlcv_df)


def test_sma_invalid_period(ohlcv_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        calculate_sma(ohlcv_df, period=0)


def test_sma_invalid_df() -> None:
    with pytest.raises(ValueError):
        calculate_sma(pd.DataFrame(), period=20)


# ── EMA ───────────────────────────────────────────────────────────────────────


def test_ema_return_type(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_ema(ohlcv_df, period=12)
    assert isinstance(result, pd.Series)


def test_ema_name(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_ema(ohlcv_df, period=12)
    assert result.name == "EMA_12"


def test_ema_no_nan_after_warmup(ohlcv_df: pd.DataFrame) -> None:
    period = 12
    result = calculate_ema(ohlcv_df, period=period)
    assert result.iloc[period - 1 :].notna().all()


def test_ema_length(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_ema(ohlcv_df, period=12)
    assert len(result) == len(ohlcv_df)


# ── MACD ──────────────────────────────────────────────────────────────────────


def test_macd_return_type(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_macd(ohlcv_df, fast=12, slow=26, signal=9)
    assert isinstance(result, pd.DataFrame)


def test_macd_columns(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_macd(ohlcv_df, fast=12, slow=26, signal=9)
    assert {"macd", "macd_signal", "macd_histogram"} == set(result.columns)


def test_macd_no_nan_after_warmup(ohlcv_df: pd.DataFrame) -> None:
    slow = 26
    result = calculate_macd(ohlcv_df, fast=12, slow=slow, signal=9)
    # At minimum, values after the slow EMA warm-up + signal period should exist.
    warmup = slow + 9 - 1
    assert result["macd"].iloc[warmup:].notna().all()


def test_macd_length(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_macd(ohlcv_df, fast=12, slow=26, signal=9)
    assert len(result) == len(ohlcv_df)


# ── RSI ───────────────────────────────────────────────────────────────────────


def test_rsi_return_type(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_rsi(ohlcv_df, period=14)
    assert isinstance(result, pd.Series)


def test_rsi_name(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_rsi(ohlcv_df, period=14)
    assert result.name == "RSI_14"


def test_rsi_range(ohlcv_df: pd.DataFrame) -> None:
    period = 14
    result = calculate_rsi(ohlcv_df, period=period)
    valid = result.iloc[period:].dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_rsi_no_nan_after_warmup(ohlcv_df: pd.DataFrame) -> None:
    period = 14
    result = calculate_rsi(ohlcv_df, period=period)
    assert result.iloc[period:].notna().all()


def test_rsi_invalid_period(ohlcv_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        calculate_rsi(ohlcv_df, period=-1)


# ── Stochastic ────────────────────────────────────────────────────────────────


def test_stochastic_return_type(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_stochastic(ohlcv_df, k_period=14, d_period=3)
    assert isinstance(result, pd.DataFrame)


def test_stochastic_columns(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_stochastic(ohlcv_df, k_period=14, d_period=3)
    assert {"stoch_k", "stoch_d"} == set(result.columns)


def test_stochastic_length(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_stochastic(ohlcv_df, k_period=14, d_period=3)
    assert len(result) == len(ohlcv_df)


def test_stochastic_no_nan_after_warmup(ohlcv_df: pd.DataFrame) -> None:
    k, d = 14, 3
    warmup = k + d - 1
    result = calculate_stochastic(ohlcv_df, k_period=k, d_period=d)
    assert result["stoch_k"].iloc[warmup:].notna().all()


# ── Bollinger Bands ───────────────────────────────────────────────────────────


def test_bb_return_type(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_bollinger_bands(ohlcv_df, period=20, std_dev=2.0)
    assert isinstance(result, pd.DataFrame)


def test_bb_columns(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_bollinger_bands(ohlcv_df, period=20, std_dev=2.0)
    assert {"bb_upper", "bb_middle", "bb_lower"} == set(result.columns)


def test_bb_ordering(ohlcv_df: pd.DataFrame) -> None:
    period = 20
    result = calculate_bollinger_bands(ohlcv_df, period=period, std_dev=2.0)
    valid = result.iloc[period - 1 :].dropna()
    assert (valid["bb_upper"] >= valid["bb_middle"]).all()
    assert (valid["bb_middle"] >= valid["bb_lower"]).all()


def test_bb_length(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_bollinger_bands(ohlcv_df, period=20, std_dev=2.0)
    assert len(result) == len(ohlcv_df)


def test_bb_invalid_std_dev(ohlcv_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        calculate_bollinger_bands(ohlcv_df, period=20, std_dev=-1.0)


# ── ATR ───────────────────────────────────────────────────────────────────────


def test_atr_return_type(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_atr(ohlcv_df, period=14)
    assert isinstance(result, pd.Series)


def test_atr_name(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_atr(ohlcv_df, period=14)
    assert result.name == "ATR_14"


def test_atr_positive(ohlcv_df: pd.DataFrame) -> None:
    period = 14
    result = calculate_atr(ohlcv_df, period=period)
    valid = result.iloc[period:].dropna()
    assert (valid > 0).all()


def test_atr_length(ohlcv_df: pd.DataFrame) -> None:
    result = calculate_atr(ohlcv_df, period=14)
    assert len(result) == len(ohlcv_df)
