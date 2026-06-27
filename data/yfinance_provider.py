"""YFinance implementation of BaseDataProvider.

Uses the ``yfinance`` library to fetch historical OHLCV data and live
quotes from Yahoo Finance. This is the default, production-ready provider
that requires no API key.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import yfinance as yf

from data.base_provider import BaseDataProvider
from utils.logger import get_logger
from utils.validators import validate_dataframe, validate_period, validate_ticker

logger = get_logger(__name__)

_LIVE_QUOTE_FIELDS = ("open", "dayHigh", "dayLow", "volume", "marketCap", "regularMarketPrice")


class YFinanceProvider(BaseDataProvider):
    """Fetches market data from Yahoo Finance via the yfinance library.

    No constructor arguments or authentication are required. The provider
    is stateless and safe to instantiate multiple times.
    """

    def fetch_historical(
        self,
        ticker: str,
        period: str,
        interval: str,
    ) -> pd.DataFrame:
        """Download OHLCV bars from Yahoo Finance for a single ticker.

        Args:
            ticker: Exchange-qualified symbol, e.g. ``"RELIANCE.NS"``.
            period: Lookback window string, e.g. ``"1y"``.
            interval: Bar frequency string, e.g. ``"1d"``.

        Returns:
            A ``pd.DataFrame`` with a ``DatetimeIndex`` and lowercase
            columns ``open``, ``high``, ``low``, ``close``, ``volume``.

        Raises:
            ValueError: If ticker or period fails validation.
            RuntimeError: If yfinance returns an empty result.
        """
        if not validate_ticker(ticker):
            raise ValueError(f"Invalid ticker: '{ticker}'")
        if not validate_period(period):
            raise ValueError(f"Invalid period: '{period}'")

        logger.info("Fetching historical data: ticker=%s period=%s interval=%s", ticker, period, interval)

        try:
            raw: pd.DataFrame = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )
        except Exception as exc:
            logger.error("yfinance download failed for %s: %s", ticker, exc)
            raise RuntimeError(f"Failed to download data for '{ticker}': {exc}") from exc

        if raw is None or raw.empty:
            logger.error("yfinance returned empty DataFrame for %s", ticker)
            raise RuntimeError(f"No data returned for ticker '{ticker}'. Check the symbol and try again.")

        df = self._normalise_columns(raw)
        df = self.normalize_ohlcv(df)

        if not validate_dataframe(df):
            raise RuntimeError(f"Downloaded data for '{ticker}' failed validation after normalisation.")

        logger.info("Fetched %d rows for %s (period=%s interval=%s)", len(df), ticker, period, interval)
        return df

    def fetch_live_quote(self, ticker: str) -> Dict[str, Optional[Any]]:
        """Retrieve the latest quote snapshot from Yahoo Finance.

        Args:
            ticker: Exchange-qualified symbol, e.g. ``"RELIANCE.NS"``.

        Returns:
            A dict with keys ``ticker``, ``ltp``, ``open``, ``high``,
            ``low``, ``volume``, ``market_cap``. Any unavailable field
            is ``None``.

        Raises:
            RuntimeError: If the yfinance Ticker call fails.
        """
        if not validate_ticker(ticker):
            raise ValueError(f"Invalid ticker: '{ticker}'")

        logger.info("Fetching live quote for %s", ticker)
        try:
            info: dict = yf.Ticker(ticker).info
        except Exception as exc:
            logger.error("Failed to fetch live quote for %s: %s", ticker, exc)
            raise RuntimeError(f"Live quote fetch failed for '{ticker}': {exc}") from exc

        return {
            "ticker": ticker,
            "ltp": info.get("regularMarketPrice"),
            "open": info.get("open"),
            "high": info.get("dayHigh"),
            "low": info.get("dayLow"),
            "volume": info.get("volume"),
            "market_cap": info.get("marketCap"),
        }

    def get_provider_name(self) -> str:
        """Return the human-readable provider name.

        Returns:
            The string ``"YFinance"``.
        """
        return "YFinance"

    @staticmethod
    def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Rename DataFrame columns to lowercase OHLCV standard.

        Args:
            df: Raw DataFrame from yfinance with mixed-case column names.

        Returns:
            DataFrame with columns renamed to ``open``, ``high``, ``low``,
            ``close``, ``volume`` (others dropped or kept as-is).
        """
        rename_map = {
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "close",
            "Volume": "volume",
        }
        df = df.rename(columns=rename_map)
        keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        return df[keep].copy()
