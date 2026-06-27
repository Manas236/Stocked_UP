"""Upstox live-data provider using the Analytics Token (Bearer auth).

Makes raw HTTP requests via ``requests``; the upstox-python-sdk is NOT used
because it requires a full OAuth flow that is incompatible with the Analytics
Token credential type.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd
import requests

from config import settings as _settings_module
from data.base_provider import BaseDataProvider
from utils.logger import get_logger

logger = get_logger(__name__)

# Module-level alias so callers inside this file read the singleton.
settings = _settings_module.settings


@dataclass
class UpstoxFetchResult:
    """Full diagnostic record of a single Upstox historical fetch.

    This is the diagnostic backbone of Upstox-only mode: it captures exactly
    what was requested, what endpoint was hit, and what came back — so the UI
    can show whether Upstox actually returns the expected history per timeframe
    instead of silently falling back to another provider.

    Attributes:
        ticker: Requested ticker.
        period: Requested period string (e.g. ``"2y"``).
        requested_interval: Interval string the caller asked for (e.g. ``"1wk"``).
        instrument_key: Resolved Upstox instrument key, or ``None`` if it could
            not be resolved.
        unit: Upstox V3 candle unit actually requested (e.g. ``"weeks"``).
        multiplier: Upstox V3 candle multiplier actually requested (e.g. ``1``).
        from_date / to_date: Date range sent to Upstox (``YYYY-MM-DD``).
        endpoint_url: The exact URL called (``None`` if the request was never
            made, e.g. instrument-key resolution failed).
        http_status: HTTP status code returned, or ``None`` on connection error.
        raw_candle_count: Number of candles in the raw API response.
        df: Normalised OHLCV frame, or ``None`` if the fetch failed.
        error: Human-readable error message, or ``None`` on success.
    """

    ticker: str
    period: str
    requested_interval: str
    instrument_key: Optional[str] = None
    unit: Optional[str] = None
    multiplier: Optional[int] = None
    from_date: Optional[str] = None
    to_date: Optional[str] = None
    endpoint_url: Optional[str] = None
    http_status: Optional[int] = None
    raw_candle_count: int = 0
    df: Optional[pd.DataFrame] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        """True when a non-empty normalised frame was produced."""
        return self.df is not None and not self.df.empty

    @property
    def candle_count(self) -> int:
        """Number of candles after normalisation."""
        return 0 if self.df is None else len(self.df)

    @property
    def first_date(self) -> Optional[pd.Timestamp]:
        if self.df is None or self.df.empty:
            return None
        return self.df.index[0]

    @property
    def last_date(self) -> Optional[pd.Timestamp]:
        if self.df is None or self.df.empty:
            return None
        return self.df.index[-1]

    @property
    def detected_interval(self) -> Optional[str]:
        """Infer the actual bar size from the median spacing of timestamps."""
        if self.df is None or len(self.df) < 2:
            return None
        diffs = pd.Series(self.df.index).diff().dropna()
        if diffs.empty:
            return None
        secs = diffs.median().total_seconds()
        if secs < 3600:
            return f"~{round(secs / 60)}m"
        if secs < 86400:
            return f"~{round(secs / 3600)}h"
        days = secs / 86400
        if 6 <= days <= 8:
            return "~1wk"
        if 27 <= days <= 32:
            return "~1mo"
        return f"~{round(days)}d"

    def request_params(self) -> Dict[str, Any]:
        """Return the request parameters as a plain dict for display."""
        return {
            "instrument_key": self.instrument_key,
            "unit": self.unit,
            "multiplier": self.multiplier,
            "from_date": self.from_date,
            "to_date": self.to_date,
            "period": self.period,
            "requested_interval": self.requested_interval,
        }


class UpstoxProvider(BaseDataProvider):
    """Live and historical market-data provider backed by the Upstox Analytics API.

    Uses the Upstox V2/V3 REST endpoints with a Bearer Analytics Token.
    All instrument keys must be pre-registered in
    ``config.settings.UPSTOX_INSTRUMENT_KEYS``; automatic resolution from
    ticker symbols is not supported.

    Args:
        api_token: Upstox Analytics Token obtained from the Upstox Developer
            Portal. Must be non-empty.

    Raises:
        ValueError: If ``api_token`` is empty or ``None``.
    """

    PROVIDER_NAME: str = "Upstox (Live)"

    def __init__(self, api_token: str) -> None:
        if not api_token:
            raise ValueError("UPSTOX_ANALYTICS_TOKEN is not set.")
        self._api_token: str = api_token
        self._headers: Dict[str, str] = {
            "Authorization": f"Bearer {api_token}",
            "Accept": "application/json",
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_instrument_key(self, ticker: str) -> str:
        """Return the Upstox instrument key for a yfinance-style ticker.

        Args:
            ticker: yfinance-style ticker symbol, e.g. ``"RELIANCE.NS"``.

        Returns:
            Upstox instrument key, e.g. ``"NSE_EQ|INE002A01018"``.

        Raises:
            KeyError: If the ticker is absent from
                ``config.settings.UPSTOX_INSTRUMENT_KEYS``.
        """
        key = settings.UPSTOX_INSTRUMENT_KEYS.get(ticker)
        if key is None:
            raise KeyError(
                f"No Upstox instrument key configured for '{ticker}'. "
                f"Add it to config/settings.py UPSTOX_INSTRUMENT_KEYS."
            )
        return key

    # ------------------------------------------------------------------
    # BaseDataProvider implementation
    # ------------------------------------------------------------------

    def fetch_with_metadata(
        self,
        ticker: str,
        period: str,
        interval: str,
        instrument_key: Optional[str] = None,
    ) -> UpstoxFetchResult:
        """Fetch historical candles and return a full diagnostic record.

        Unlike :meth:`fetch_historical`, this method **never raises** — every
        failure (unmapped instrument, connection error, non-200 status, empty
        response) is captured in the returned :class:`UpstoxFetchResult` so the
        UI can report exactly what happened. This is the method used by the
        Upstox-only diagnostic flow.

        Args:
            ticker: yfinance-style ticker symbol, e.g. ``"RELIANCE.NS"``.
            period: Lookback window string (e.g. ``"2y"``, ``"6mo"``, ``"1mo"``).
            interval: Bar interval string (e.g. ``"30m"``, ``"1d"``, ``"1wk"``).
            instrument_key: Pre-resolved Upstox instrument key (from the symbol
                resolver / instrument master). When provided it is used as-is;
                otherwise the key is looked up in the static settings map.

        Returns:
            A populated :class:`UpstoxFetchResult`.
        """
        result = UpstoxFetchResult(
            ticker=ticker, period=period, requested_interval=interval
        )

        # ── Resolve instrument key ───────────────────────────────────────────
        if instrument_key:
            result.instrument_key = instrument_key
        else:
            try:
                result.instrument_key = self._resolve_instrument_key(ticker)
            except KeyError as exc:
                result.error = str(exc).strip('"')
                logger.error("Upstox instrument resolution failed for %s: %s", ticker, exc)
                return result

        # ── Resolve date range + candle unit/multiplier ─────────────────────
        days = settings.PERIOD_TO_DAYS.get(period)
        if days is None:
            logger.warning(
                "Unrecognised period '%s' for Upstox provider; defaulting to 365 days.",
                period,
            )
            days = 365

        unit, multiplier = settings.UPSTOX_INTERVAL_MAP.get(interval, ["days", 1])
        if interval not in settings.UPSTOX_INTERVAL_MAP:
            logger.warning(
                "Unsupported interval '%s' for Upstox provider; defaulting to days/1.",
                interval,
            )
        result.unit, result.multiplier = unit, multiplier

        today = datetime.date.today()
        result.to_date = today.strftime("%Y-%m-%d")
        result.from_date = (today - datetime.timedelta(days=days)).strftime("%Y-%m-%d")

        result.endpoint_url = (
            f"{settings.UPSTOX_HISTORICAL_BASE_URL}"
            f"/{result.instrument_key}/{unit}/{multiplier}/{result.to_date}/{result.from_date}"
        )

        logger.info(
            "Upstox historical fetch: ticker=%s interval=%s -> %s/%s period=%s (%d days) url=%s",
            ticker, interval, unit, multiplier, period, days, result.endpoint_url,
        )

        # ── HTTP request ─────────────────────────────────────────────────────
        try:
            response = requests.get(
                result.endpoint_url,
                headers=self._headers,
                timeout=settings.UPSTOX_REQUEST_TIMEOUT,
            )
        except requests.exceptions.RequestException as exc:
            result.error = f"Connection error: {exc}"
            logger.error("Connection error fetching %s: %s", ticker, exc)
            return result

        result.http_status = response.status_code
        if response.status_code != 200:
            result.error = f"HTTP {response.status_code}: {response.text[:300]}"
            logger.error("Upstox historical API %d for %s: %s", response.status_code, ticker, response.text)
            return result

        try:
            payload = response.json()
        except ValueError as exc:
            result.error = f"Invalid JSON in response: {exc}"
            return result

        candles = payload.get("data", {}).get("candles", [])
        result.raw_candle_count = len(candles)

        if not candles:
            result.error = "Upstox returned 0 candles for this request."
            logger.warning("Upstox returned no candles for %s (%s)", ticker, interval)
            return result

        # ── Parse + normalise ────────────────────────────────────────────────
        try:
            df = pd.DataFrame(
                candles,
                columns=["timestamp", "open", "high", "low", "close", "volume", "oi"],
            )
            df.index = (
                pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
            )
            df = df.drop(columns=["timestamp", "oi"])
            result.df = self.normalize_ohlcv(df)
        except Exception as exc:  # noqa: BLE001 — surface any parse failure
            result.error = f"Failed to parse candles: {exc}"
            logger.error("Failed to parse Upstox candles for %s: %s", ticker, exc)
            return result

        logger.info(
            "Upstox fetched %d candles for %s (raw=%d, detected interval=%s)",
            result.candle_count, ticker, result.raw_candle_count, result.detected_interval,
        )
        return result

    def fetch_historical(
        self,
        ticker: str,
        period: str,
        interval: str,
    ) -> pd.DataFrame:
        """Fetch normalised OHLCV bars from the Upstox V3 historical-candle endpoint.

        Thin wrapper over :meth:`fetch_with_metadata` that preserves the
        ``BaseDataProvider`` contract (returns a DataFrame, raises on failure).

        Args:
            ticker: yfinance-style ticker symbol, e.g. ``"RELIANCE.NS"``.
            period: Lookback window string (e.g. ``"2y"``, ``"6mo"``, ``"1mo"``).
            interval: Bar interval string (e.g. ``"30m"``, ``"1d"``, ``"1wk"``).

        Returns:
            A normalised ``pd.DataFrame`` with a tz-naive ``DatetimeIndex`` and
            lowercase columns ``open``, ``high``, ``low``, ``close``, ``volume``.

        Raises:
            RuntimeError: If the fetch fails for any reason (the diagnostic
                ``error`` is used as the message).
        """
        result = self.fetch_with_metadata(ticker, period, interval)
        if not result.ok:
            raise RuntimeError(result.error or f"Upstox fetch failed for {ticker}")
        return result.df

    def fetch_live_quote(
        self, ticker: str, instrument_key: Optional[str] = None
    ) -> Dict[str, Optional[Any]]:
        """Fetch the latest full market quote from the Upstox V2 endpoint.

        Degrades gracefully on any error: returns a dict with all value fields
        set to ``None`` rather than raising. The ``ticker`` key is always
        populated.

        Args:
            ticker: yfinance-style ticker symbol, e.g. ``"RELIANCE.NS"``.
            instrument_key: Pre-resolved Upstox instrument key; looked up in the
                static settings map when omitted.

        Returns:
            A dict with keys ``ticker``, ``ltp``, ``open``, ``high``, ``low``,
            ``volume``, ``market_cap``. Values are ``None`` when unavailable
            or when the request fails.
        """
        null_result: Dict[str, Optional[Any]] = {
            "ticker": ticker,
            "ltp": None,
            "open": None,
            "high": None,
            "low": None,
            "volume": None,
            "market_cap": None,
        }

        try:
            if not instrument_key:
                instrument_key = self._resolve_instrument_key(ticker)

            response = requests.get(
                settings.UPSTOX_FULL_QUOTE_URL,
                headers=self._headers,
                params={"instrument_key": instrument_key},
                timeout=settings.UPSTOX_REQUEST_TIMEOUT,
            )

            if response.status_code != 200:
                logger.error(
                    "Upstox full-quote API returned %d for %s: %s",
                    response.status_code,
                    ticker,
                    response.text,
                )
                return null_result

            data = response.json().get("data", {})
            # Upstox keys the response by exchange:trading_symbol
            # (e.g. "NSE_EQ:RELIANCE"), NOT by the instrument key we sent. Since
            # we always query exactly one instrument, take the single value;
            # fall back to the colon-joined key for older response shapes.
            quote = data.get(instrument_key.replace("|", ":"))
            if not quote and data:
                quote = next(iter(data.values()), {})

            if not quote:
                logger.warning(
                    "No quote data found for %s (%s) in Upstox response.",
                    ticker, instrument_key,
                )
                return null_result

            return {
                "ticker": ticker,
                "ltp": quote.get("last_price"),
                "open": quote.get("ohlc", {}).get("open"),
                "high": quote.get("ohlc", {}).get("high"),
                "low": quote.get("ohlc", {}).get("low"),
                "volume": quote.get("volume"),
                # Upstox full market quote does not return market capitalisation
                "market_cap": None,
            }

        except Exception as exc:
            logger.error("Live quote fetch error for %s: %s", ticker, exc)
            return null_result

    def get_provider_name(self) -> str:
        """Return the human-readable provider identifier.

        Returns:
            The string ``"Upstox (Live)"``.
        """
        return self.PROVIDER_NAME
