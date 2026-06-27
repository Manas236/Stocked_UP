"""Abstract base class that all data providers must implement.

This module defines the interface contract for historical and live market
data. Any new broker integration (Upstox, Zerodha, Alpaca, etc.) must
subclass ``BaseDataProvider`` and implement every abstract method.

Column contract
---------------
All ``fetch_historical`` implementations **must** return a
``pd.DataFrame`` with:
- A ``DatetimeIndex`` (timezone-aware or naive, consistently applied).
- Lowercase column names: ``open``, ``high``, ``low``, ``close``, ``volume``.
- No NaN rows at the start; the provider is responsible for dropping them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import pandas as pd

_OHLCV_COLUMNS: List[str] = ["open", "high", "low", "close", "volume"]


class BaseDataProvider(ABC):
    """Contract that every market-data provider must satisfy.

    Subclasses are responsible for all network I/O, authentication, and
    data normalisation. Callers receive clean, validated DataFrames and
    dicts; they must not handle provider-specific errors.
    """

    @staticmethod
    def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce a provider's raw frame into the canonical OHLCV contract.

        Every provider must funnel its output through this method so that the
        recommendation engine sees *identical* structure regardless of source.
        It applies, in order:

        1. A ``DatetimeIndex`` (parsed if necessary).
        2. Timezone removal — the index is made tz-naive so frames from
           different providers (Upstox is Asia/Kolkata-aware; yfinance daily is
           naive) sort and align consistently.
        3. The canonical column set ``open, high, low, close, volume`` in a
           fixed order, with all values coerced to numeric.
        4. Missing-value handling — ``volume`` NaNs become ``0``; any row with a
           NaN in an OHLC field is dropped.
        5. De-duplicated, ascending-sorted index.

        Args:
            df: Raw DataFrame with (at least) the OHLCV columns, in any order
                and with any index type.

        Returns:
            A cleaned, sorted ``pd.DataFrame`` with exactly the canonical
            columns present in the input.
        """
        if df is None or df.empty:
            return df

        out = df.copy()

        if not isinstance(out.index, pd.DatetimeIndex):
            out.index = pd.to_datetime(out.index, errors="coerce")
        if out.index.tz is not None:
            out.index = out.index.tz_localize(None)

        present = [c for c in _OHLCV_COLUMNS if c in out.columns]
        out = out[present]

        for col in present:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        if "volume" in out.columns:
            out["volume"] = out["volume"].fillna(0)

        ohlc = [c for c in ("open", "high", "low", "close") if c in out.columns]
        if ohlc:
            out = out.dropna(subset=ohlc)

        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    @abstractmethod
    def fetch_historical(
        self,
        ticker: str,
        period: str,
        interval: str,
    ) -> pd.DataFrame:
        """Fetch OHLCV bars for a single ticker.

        Args:
            ticker: Exchange-qualified symbol, e.g. ``"RELIANCE.NS"``.
            period: Lookback window accepted by the underlying API,
                e.g. ``"1y"``.
            interval: Bar frequency accepted by the underlying API,
                e.g. ``"1d"``.

        Returns:
            A ``pd.DataFrame`` with a ``DatetimeIndex`` and lowercase columns
            ``open``, ``high``, ``low``, ``close``, ``volume``. Rows are
            sorted ascending by date.

        Raises:
            ValueError: If the ticker, period, or interval is invalid.
            RuntimeError: If the upstream API call fails or returns no data.
        """

    @abstractmethod
    def fetch_live_quote(self, ticker: str) -> dict:
        """Fetch the latest market quote for a single ticker.

        Args:
            ticker: Exchange-qualified symbol, e.g. ``"RELIANCE.NS"``.

        Returns:
            A ``dict`` with at least the following keys (``None`` when
            the field is unavailable from the underlying API):

            - ``ticker`` (str): The queried symbol.
            - ``ltp`` (float | None): Last traded price.
            - ``open`` (float | None): Day open price.
            - ``high`` (float | None): Day high price.
            - ``low`` (float | None): Day low price.
            - ``volume`` (int | None): Day volume.
            - ``market_cap`` (float | None): Market capitalisation in
              the native currency.

        Raises:
            RuntimeError: If the upstream API call fails.
        """

    @abstractmethod
    def get_provider_name(self) -> str:
        """Return a human-readable identifier for this provider.

        Returns:
            A short string, e.g. ``"YFinance"`` or ``"Upstox"``.
        """
