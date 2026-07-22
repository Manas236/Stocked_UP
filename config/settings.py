"""Application-wide configuration and constants.

All tunable values live here. No other module may hardcode a constant
that appears in this file. Environment variables loaded from .env take
precedence over the defaults defined in the Settings dataclass.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass, field, fields, replace
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class TimeframeProfile:
    """A single analysis horizon: what data to fetch and how to read it.

    Each profile fully specifies a recommendation horizon — the data window
    and bar interval to download, the look-back period for every indicator,
    the band/threshold settings, and the consensus strength required before
    the aggregate signal leaves the HOLD zone. ``TechnicalEngine`` consumes
    one profile per ``generate`` call, so three profiles yield three
    independent BUY/HOLD/SELL reads on the same instrument.

    Attributes:
        key: Stable machine identifier, e.g. ``"intraday"``.
        label: Human-readable name shown in the UI, e.g. ``"Intraday"``.
        description: One-line summary of the horizon for the UI.
        period: Data window to request from the provider, e.g. ``"1mo"``.
        interval: Bar interval to request, e.g. ``"30m"``, ``"1d"``, ``"1wk"``.
        rsi_period: RSI look-back.
        sma_short / sma_long: Simple moving-average crossover windows.
        ema_short / ema_long: Exponential moving-average crossover windows.
        macd_fast / macd_slow / macd_signal: MACD periods.
        bb_period: Bollinger Bands middle-band SMA window.
        bb_std: Bollinger Bands standard-deviation multiplier.
        rsi_oversold / rsi_overbought: RSI buy/sell trigger levels.
        hold_confidence: Minimum directional confidence to escape HOLD.
        min_bars: Minimum number of bars required to evaluate the profile
            (must be >= ``sma_long`` so the long SMA is defined).
    """

    key: str
    label: str
    description: str
    period: str
    interval: str
    rsi_period: int
    sma_short: int
    sma_long: int
    ema_short: int
    ema_long: int
    macd_fast: int
    macd_slow: int
    macd_signal: int
    bb_period: int
    bb_std: float
    rsi_oversold: float
    rsi_overbought: float
    hold_confidence: float
    min_bars: int


@dataclass(frozen=True)
class InstrumentSpec:
    """A single tradable instrument the dashboard knows how to fetch.

    This is the single source of truth that ties together everything the app
    needs to turn a user's free-text query into an Upstox request: the
    canonical ticker shown in the UI, the human display name, the Upstox
    instrument key, the asset class, and a list of accepted aliases. The
    symbol resolver (``data.symbol_resolver``) consumes this registry to
    transform messy input ("nifty50", "reliance") into a real instrument.

    Attributes:
        ticker: Canonical symbol used throughout the app, e.g. ``"RELIANCE.NS"``
            for equities or ``"NIFTY 50"`` for indices.
        name: Human-readable display name, e.g. ``"Reliance Industries"``.
        instrument_key: Upstox instrument key. Equities use the
            ``NSE_EQ|<ISIN>`` form; indices use ``NSE_INDEX|<Index Name>``.
        asset_type: ``"equity"`` or ``"index"``.
        aliases: Extra strings users might type for this instrument (case- and
            spacing-insensitive). The bare equity symbol (ticker without the
            ``.NS`` suffix) is always accepted automatically and need not be
            listed here.
        sector: Industry sector for equities, e.g. ``"Banking"`` or ``"IT"``.
            Drives the sector grouping on the home grid and the per-sector
            prediction-parameter overrides (see ``profile_for``). ``None`` for
            indices and any equity left untagged.
    """

    ticker: str
    name: str
    instrument_key: str
    asset_type: str
    aliases: tuple = ()
    sector: Optional[str] = None


# ── Instrument registry ──────────────────────────────────────────────────────
# Single source of truth for every instrument the app can fetch. Equity and
# index maps, the quick-select watchlist, and the index overview strip are all
# derived from this list, so adding a new ticker is a one-line change here.
#
# Index keys come from the Upstox instruments file and use the index *name*
# rather than an ISIN:
#   https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz
# To add an equity, look up its ISIN and use the form ``NSE_EQ|{ISIN}``.
INSTRUMENT_REGISTRY: List[InstrumentSpec] = [
    # ── Indices ──────────────────────────────────────────────────────────────
    InstrumentSpec(
        "NIFTY 50", "Nifty 50", "NSE_INDEX|Nifty 50", "index",
        aliases=("nifty", "nifty50", "cnx nifty", "nse nifty", "nifty index"),
    ),
    InstrumentSpec(
        "BANKNIFTY", "Nifty Bank", "NSE_INDEX|Nifty Bank", "index",
        aliases=("bank nifty", "nifty bank", "banknifty"),
    ),
    InstrumentSpec(
        "FINNIFTY", "Nifty Financial Services", "NSE_INDEX|Nifty Fin Service", "index",
        aliases=("fin nifty", "nifty fin", "nifty financial", "finnifty"),
    ),
    InstrumentSpec(
        "NIFTY IT", "Nifty IT", "NSE_INDEX|Nifty IT", "index",
        aliases=("nifty it", "it index"),
    ),
    InstrumentSpec(
        "NIFTY NEXT 50", "Nifty Next 50", "NSE_INDEX|Nifty Next 50", "index",
        aliases=("next 50", "nifty junior", "junior nifty"),
    ),
    InstrumentSpec(
        "NIFTY FMCG", "Nifty FMCG", "NSE_INDEX|Nifty FMCG", "index",
        aliases=("nifty fmcg", "fmcg index", "fmcg nifty"),
    ),
    # ── Equities (NSE) ───────────────────────────────────────────────────────
    InstrumentSpec("RELIANCE.NS", "Reliance Industries", "NSE_EQ|INE002A01018", "equity",
                   sector="Energy"),
    InstrumentSpec("TCS.NS", "Tata Consultancy Services", "NSE_EQ|INE467B01029", "equity",
                   aliases=("tata consultancy",), sector="IT"),
    InstrumentSpec("INFY.NS", "Infosys", "NSE_EQ|INE009A01021", "equity",
                   aliases=("infosys",), sector="IT"),
    InstrumentSpec("HDFCBANK.NS", "HDFC Bank", "NSE_EQ|INE040A01034", "equity",
                   aliases=("hdfc bank", "hdfc"), sector="Banking"),
    InstrumentSpec("ICICIBANK.NS", "ICICI Bank", "NSE_EQ|INE090A01021", "equity",
                   aliases=("icici bank", "icici"), sector="Banking"),
    InstrumentSpec("SBIN.NS", "State Bank of India", "NSE_EQ|INE062A01020", "equity",
                   aliases=("sbi", "state bank"), sector="Banking"),
    InstrumentSpec("AXISBANK.NS", "Axis Bank", "NSE_EQ|INE238A01034", "equity",
                   aliases=("axis bank", "axis"), sector="Banking"),
    InstrumentSpec("KOTAKBANK.NS", "Kotak Mahindra Bank", "NSE_EQ|INE237A01036", "equity",
                   aliases=("kotak bank", "kotak"), sector="Banking"),
    InstrumentSpec("LT.NS", "Larsen & Toubro", "NSE_EQ|INE018A01030", "equity",
                   aliases=("larsen", "larsen and toubro", "l&t"), sector="Infrastructure"),
    InstrumentSpec("BAJFINANCE.NS", "Bajaj Finance", "NSE_EQ|INE296A01032", "equity",
                   aliases=("bajaj finance",), sector="Finance"),
    InstrumentSpec("HINDUNILVR.NS", "Hindustan Unilever", "NSE_EQ|INE030A01027", "equity",
                   aliases=("hul", "hindustan unilever"), sector="FMCG"),
    InstrumentSpec("ITC.NS", "ITC", "NSE_EQ|INE154A01025", "equity", sector="FMCG"),
    # FMCG additions (ISINs are best-known at add time; the instrument master's
    # authoritative key overrides these at resolve time, see symbol_resolver).
    InstrumentSpec("NESTLEIND.NS", "Nestle India", "NSE_EQ|INE239A01024", "equity",
                   aliases=("nestle", "nestle india"), sector="FMCG"),
    InstrumentSpec("BRITANNIA.NS", "Britannia Industries", "NSE_EQ|INE216A01030", "equity",
                   aliases=("britannia",), sector="FMCG"),
    InstrumentSpec("DABUR.NS", "Dabur India", "NSE_EQ|INE016A01026", "equity",
                   aliases=("dabur",), sector="FMCG"),
    InstrumentSpec("MARICO.NS", "Marico", "NSE_EQ|INE196A01026", "equity",
                   aliases=("marico",), sector="FMCG"),
    InstrumentSpec("TATACONSUM.NS", "Tata Consumer Products", "NSE_EQ|INE192A01025", "equity",
                   aliases=("tata consumer", "tata consumer products", "tcpl"), sector="FMCG"),
    InstrumentSpec("WIPRO.NS", "Wipro", "NSE_EQ|INE075A01022", "equity", sector="IT"),
    # IT additions (ISINs are best-known at add time; the instrument master's
    # authoritative key overrides these at resolve time, see symbol_resolver).
    InstrumentSpec("HCLTECH.NS", "HCL Technologies", "NSE_EQ|INE860A01027", "equity",
                   aliases=("hcl", "hcl tech", "hcl technologies"), sector="IT"),
    InstrumentSpec("TECHM.NS", "Tech Mahindra", "NSE_EQ|INE669C01036", "equity",
                   aliases=("tech mahindra", "techm"), sector="IT"),
    InstrumentSpec("LTIM.NS", "LTIMindtree", "NSE_EQ|INE214T01019", "equity",
                   aliases=("ltimindtree", "ltim", "mindtree", "l&t infotech"), sector="IT"),
]


# ── Sector grouping & per-sector prediction overrides ────────────────────────
# Display order for the sector sections on the home watchlist. Sectors present
# in the registry but absent here are appended alphabetically; untagged equities
# fall into a trailing "Other" bucket (see ``equities_by_sector``).
SECTOR_ORDER: List[str] = ["Banking", "IT", "Energy", "FMCG", "Finance", "Infrastructure"]

# Per-sector overrides applied on top of a TimeframeProfile by ``profile_for``
# immediately before the engine runs. Only indicator look-backs, band settings,
# and the HOLD-confidence cutoff may be overridden — NEVER ``period``/``interval``
# (the data window stays per-timeframe so the fetch is identical to the base).
#
# Kept DELIBERATELY MINIMAL: one sector, one knob. Tune and backtest a single
# parameter at a time so any change in prediction behaviour is attributable to
# it. The remaining sectors are commented templates showing the shape — do not
# widen this set without a backtest to justify each value.
SECTOR_PARAMETER_OVERRIDES: Dict[str, Dict[str, float]] = {
    "Banking": {"hold_confidence": 0.45},
    # "IT":             {"hold_confidence": 0.55},
    # "Energy":         {"rsi_overbought": 75.0},
    # "FMCG":           {"hold_confidence": 0.60},
    # "Finance":        {"hold_confidence": 0.55},
    # "Infrastructure": {"rsi_oversold": 35.0},
}


# ── Banking module feature flag ──────────────────────────────────────────────
# Master switch for the self-contained banking module (the ``banking/`` package).
# When ``False`` the app behaves EXACTLY as it does today: no banking signal
# overlays and no banking detail view — every banking dispatch site falls
# through to the generic path. When ``True``, any instrument whose bare symbol
# appears in ``banking/fundamentals_cache.csv`` is routed through
# ``banking.signals`` (home-board glance signal + detail signal) and
# ``banking.visuals`` (detail view). Nothing else changes.
BANKING_MODULE_ENABLED: bool = True


# ── FMCG module feature flag ─────────────────────────────────────────────────
# Master switch for the self-contained FMCG module (the ``fmcg/`` package),
# mirroring the banking flag above. When ``False`` the app behaves exactly as
# without the module: no FMCG signal overlays and no FMCG detail view — every
# FMCG dispatch site falls through to the generic path. When ``True``, any
# instrument whose bare symbol appears in ``fmcg/fundamentals_cache.csv`` is
# routed through ``fmcg.signals`` (home-board glance signal + detail signal)
# and ``fmcg.visuals`` (detail view). Nothing else changes.
FMCG_MODULE_ENABLED: bool = True


# ── IT module feature flag ───────────────────────────────────────────────────
# Master switch for the self-contained IT module (the ``it/`` package), mirroring
# the banking/FMCG flags above. When ``False`` the app behaves exactly as without
# the module: no IT signal overlays and no IT detail view — every IT dispatch site
# falls through to the generic path. When ``True``, any instrument whose bare
# symbol appears in ``it/fundamentals_cache.csv`` is routed through ``it.signals``
# (home-board glance signal + detail signal) and ``it.visuals`` (detail view).
IT_MODULE_ENABLED: bool = True


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded once at import time.

    Attributes:
        DEFAULT_TICKERS: NSE tickers in yfinance format used as quick-select options.
        DEFAULT_PERIOD: Default historical data window passed to yfinance.
        DEFAULT_INTERVAL: Default OHLCV bar interval passed to yfinance.
        RSI_PERIOD: Lookback period for RSI calculation.
        SMA_SHORT: Short simple moving-average period.
        SMA_LONG: Long simple moving-average period.
        EMA_SHORT: Short exponential moving-average period.
        EMA_LONG: Long exponential moving-average period.
        MACD_SIGNAL: Signal-line smoothing period for MACD.
        RECOMMENDATION_THRESHOLDS: RSI buy/sell thresholds and minimum confidence.
        APP_TITLE: Browser tab / page title shown in Streamlit.
        LOG_LEVEL: Python logging level string (DEBUG, INFO, WARNING, ERROR).
        UPSTOX_ANALYTICS_TOKEN: Broker API token; empty string when not configured.
        UPSTOX_INSTRUMENT_KEYS: Mapping of yfinance-style tickers to Upstox instrument keys.
        UPSTOX_HISTORICAL_BASE_URL: Base URL for Upstox V3 historical candle endpoint.
        UPSTOX_LTP_URL: URL for Upstox V3 LTP market-quote endpoint.
        UPSTOX_FULL_QUOTE_URL: URL for Upstox V2 full market-quote endpoint.
        UPSTOX_REQUEST_TIMEOUT: HTTP request timeout in seconds for Upstox API calls.
    """

    # Quick-select / watchlist equities and the index overview strip are both
    # derived from INSTRUMENT_REGISTRY so there is exactly one place to edit.
    DEFAULT_TICKERS: List[str] = field(default_factory=lambda: [
        s.ticker for s in INSTRUMENT_REGISTRY if s.asset_type == "equity"
    ])
    INDEX_TICKERS: List[str] = field(default_factory=lambda: [
        s.ticker for s in INSTRUMENT_REGISTRY if s.asset_type == "index"
    ])
    DEFAULT_PERIOD: str = "1y"
    DEFAULT_INTERVAL: str = "1d"
    RSI_PERIOD: int = 14
    SMA_SHORT: int = 20
    SMA_LONG: int = 50
    EMA_SHORT: int = 12
    EMA_LONG: int = 26
    MACD_SIGNAL: int = 9
    RECOMMENDATION_THRESHOLDS: Dict[str, float] = field(default_factory=lambda: {
        "rsi_oversold": 30.0,
        "rsi_overbought": 70.0,
        "hold_confidence": 0.55,
    })

    # Per-indicator weights for the technical sub-signals fed to the SignalScorer.
    # RSI and Bollinger Bands sit in their neutral (HOLD) zone the vast majority
    # of the time — RSI between oversold/overbought, price inside the ±2σ bands —
    # so at equal weight they drown the trend trio (SMA/EMA/MACD) and pin the
    # aggregate at HOLD. Down-weighting them lets a genuine trend produce a
    # directional call instead of defaulting to HOLD. Keyed by indicator name as
    # used in TechnicalEngine.build_signals.
    TECHNICAL_SIGNAL_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        "rsi": 0.5,
        "sma": 1.0,
        "ema": 1.0,
        "macd": 1.0,
        "bollinger": 0.5,
    })

    # Vote weights for sector overlays folded into the SignalScorer alongside the
    # technical sub-signals (the "first-class voter" model). Fundamentals
    # (franchise/growth, asset-quality/margin) carry more weight than market-wide
    # tilts. Keyed by OverlayOutcome.category (see banking/fmcg signals modules).
    # Asset-quality/margin overlays get a hybrid risk-guard treatment in
    # ``recommendations.overlay_voting``: a *deteriorating* read is a one-way veto
    # (caps a BUY to HOLD, never a SELL vote), an *improving* read votes BUY at
    # this weight.
    OVERLAY_VOTE_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        "franchise": 1.5,
        "growth": 1.5,
        "asset_quality_gate": 1.5,
        "margin_gate": 1.5,
        "regime_gate": 1.0,
        "relative_strength": 0.75,
        "flows": 0.5,
        "gsec": 0.5,
        "cpi": 0.5,
        "usdinr": 0.5,
        "us10y": 0.5,
        "nasdaq": 0.5,
    })

    # Three analysis horizons. Each is evaluated independently by the
    # TechnicalEngine to produce its own BUY/HOLD/SELL recommendation.
    # Longer horizons use longer look-backs and demand stronger consensus
    # (higher hold_confidence) so they flip less often than shorter ones.
    TIMEFRAME_PROFILES: List[TimeframeProfile] = field(default_factory=lambda: [
        TimeframeProfile(
            key="intraday",
            label="Intraday",
            description="30-minute bars over the last month — fast, reactive read for day traders.",
            period="1mo",
            interval="30m",
            rsi_period=9,
            sma_short=10,
            sma_long=30,
            ema_short=9,
            ema_long=21,
            macd_fast=6,
            macd_slow=13,
            macd_signal=5,
            bb_period=20,
            bb_std=2.0,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
            hold_confidence=0.50,
            min_bars=30,
        ),
        TimeframeProfile(
            key="short",
            label="Short term",
            description="Daily bars over 6 months — swing-trading horizon (days to weeks).",
            period="6mo",
            interval="1d",
            rsi_period=14,
            sma_short=20,
            sma_long=50,
            ema_short=12,
            ema_long=26,
            macd_fast=12,
            macd_slow=26,
            macd_signal=9,
            bb_period=20,
            bb_std=2.0,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
            hold_confidence=0.45,
            min_bars=50,
        ),
        TimeframeProfile(
            key="long",
            label="Long term",
            description="Weekly bars over 2 years — positional/investor horizon (months).",
            period="2y",
            interval="1wk",
            rsi_period=14,
            sma_short=10,
            sma_long=40,
            ema_short=12,
            ema_long=26,
            macd_fast=12,
            macd_slow=26,
            macd_signal=9,
            bb_period=20,
            bb_std=2.0,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
            hold_confidence=0.50,
            min_bars=40,
        ),
    ])

    APP_TITLE: str = "Stock Recommendation Dashboard"
    LOG_LEVEL: str = "INFO"
    UPSTOX_ANALYTICS_TOKEN: str = ""

    # Ticker → Upstox instrument key, derived from INSTRUMENT_REGISTRY (see that
    # list to add equities or indices). The resolver maps free-text user input
    # to one of these canonical tickers before any fetch is attempted.
    UPSTOX_INSTRUMENT_KEYS: Dict[str, str] = field(default_factory=lambda: {
        s.ticker: s.instrument_key for s in INSTRUMENT_REGISTRY
    })

    UPSTOX_HISTORICAL_BASE_URL: str = "https://api.upstox.com/v3/historical-candle"
    UPSTOX_LTP_URL: str = "https://api.upstox.com/v3/market-quote/ltp"
    UPSTOX_FULL_QUOTE_URL: str = "https://api.upstox.com/v2/market-quote/quotes"
    UPSTOX_REQUEST_TIMEOUT: int = 10  # seconds

    # Single source of truth for translating a period string into a number of
    # calendar days. Used to build the from/to date range for any provider
    # that requires explicit dates (e.g. Upstox), so every provider covers the
    # same window for a given period.
    PERIOD_TO_DAYS: Dict[str, int] = field(default_factory=lambda: {
        "max": 3650,
        "10y": 3650,
        "5y": 1825,
        "2y": 730,
        "1y": 365,
        "ytd": 365,
        "6mo": 180,
        "3mo": 90,
        "1mo": 30,
        "5d": 5,
        "1d": 1,
    })

    # Translates a yfinance-style interval into an Upstox V3 (unit, multiplier)
    # pair. Keeping this in config guarantees both providers are asked for the
    # SAME bar size for a given timeframe profile, which is what keeps the
    # recommendation consistent across providers.
    UPSTOX_INTERVAL_MAP: Dict[str, List] = field(default_factory=lambda: {
        "1m": ["minutes", 1],
        "5m": ["minutes", 5],
        "15m": ["minutes", 15],
        "30m": ["minutes", 30],
        "60m": ["hours", 1],
        "1h": ["hours", 1],
        "1d": ["days", 1],
        "1wk": ["weeks", 1],
        "1mo": ["months", 1],
    })

    VALID_PERIODS: List[str] = field(default_factory=lambda: [
        "1d", "5d", "1mo", "3mo", "6mo",
        "1y", "2y", "5y", "10y", "ytd", "max",
    ])
    VALID_INTERVALS: List[str] = field(default_factory=lambda: [
        "30m", "1d", "1wk", "1mo",
    ])


def _get_secret(key: str, default: str = "") -> str:
    """Read a config value, preferring Streamlit secrets over the environment.

    Streamlit Cloud exposes secrets only through ``st.secrets`` — they are not
    injected as environment variables — so we check there first. Accessing
    ``st.secrets`` raises when no secrets file is present (the usual case for
    local development), so any failure falls through to ``os.getenv``, which
    picks up values from ``.env`` via the ``load_dotenv`` call above.

    Args:
        key: Name of the secret / environment variable to read.
        default: Value returned when the key is absent from both sources.

    Returns:
        The configured value, or *default* if it is set in neither place.
    """
    try:
        import streamlit as st

        value = st.secrets.get(key)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(key, default)


def _load_settings() -> Settings:
    """Construct Settings, overriding defaults with environment variables.

    Returns:
        A fully populated, frozen Settings instance.
    """
    return Settings(
        LOG_LEVEL=_get_secret("LOG_LEVEL", "INFO").upper(),
        UPSTOX_ANALYTICS_TOKEN=_get_secret("UPSTOX_ANALYTICS_TOKEN", ""),
    )


settings: Settings = _load_settings()

# The horizon used when a caller does not specify a profile (e.g. legacy
# single-timeframe callers and unit tests). Matches the historical default
# indicator windows so existing behaviour is preserved.
DEFAULT_TIMEFRAME_KEY: str = "short"


def get_timeframe_profile(key: str) -> TimeframeProfile:
    """Return the configured ``TimeframeProfile`` for *key*.

    Args:
        key: Profile identifier such as ``"intraday"``, ``"short"``, or
            ``"long"``.

    Returns:
        The matching ``TimeframeProfile``.

    Raises:
        KeyError: If no profile with *key* is configured.
    """
    for profile in settings.TIMEFRAME_PROFILES:
        if profile.key == key:
            return profile
    raise KeyError(
        f"No timeframe profile '{key}'. Configured keys: "
        f"{[p.key for p in settings.TIMEFRAME_PROFILES]}."
    )


def default_timeframe_profile() -> TimeframeProfile:
    """Return the default (short-term) profile used when none is specified."""
    return get_timeframe_profile(DEFAULT_TIMEFRAME_KEY)


# Ticker → InstrumentSpec, built once for O(1) lookups by UI code.
_REGISTRY_BY_TICKER: Dict[str, InstrumentSpec] = {
    s.ticker: s for s in INSTRUMENT_REGISTRY
}


def get_instrument_spec(ticker: str) -> Optional[InstrumentSpec]:
    """Return the :class:`InstrumentSpec` for *ticker*, or ``None`` if unknown."""
    return _REGISTRY_BY_TICKER.get(ticker)


def instrument_display_name(ticker: str) -> str:
    """Return the human display name for *ticker*, falling back to the ticker."""
    spec = _REGISTRY_BY_TICKER.get(ticker)
    return spec.name if spec else ticker


def is_index(ticker: str) -> bool:
    """Return ``True`` when *ticker* is a known index (vs. an equity)."""
    spec = _REGISTRY_BY_TICKER.get(ticker)
    return spec is not None and spec.asset_type == "index"


def get_sector(ticker: str) -> Optional[str]:
    """Return the sector tag for *ticker*, or ``None`` if unknown/untagged."""
    spec = _REGISTRY_BY_TICKER.get(ticker)
    return spec.sector if spec else None


def equities_by_sector() -> "OrderedDict[str, List[str]]":
    """Group watchlist equities by sector for the home grid.

    Returns an ordered mapping ``sector -> [ticker, ...]`` following
    ``SECTOR_ORDER`` first, then any sectors found in the registry but not listed
    there (alphabetically), and finally an ``"Other"`` bucket for equities with
    no sector tag. Indices are excluded — they render in the Markets strip.
    """
    equities = [s for s in INSTRUMENT_REGISTRY if s.asset_type == "equity"]

    def bucket(sector: Optional[str]) -> str:
        return sector if sector else "Other"

    present = {bucket(s.sector) for s in equities}
    extras = sorted(present - set(SECTOR_ORDER) - {"Other"})
    ordered = [s for s in SECTOR_ORDER if s in present] + extras
    if "Other" in present:
        ordered.append("Other")

    groups: "OrderedDict[str, List[str]]" = OrderedDict()
    for sector in ordered:
        groups[sector] = [s.ticker for s in equities if bucket(s.sector) == sector]
    return groups


def profile_for(ticker: str, base_profile: TimeframeProfile) -> TimeframeProfile:
    """Return *base_profile* adjusted by *ticker*'s sector parameter overrides.

    Resolves the instrument's sector and applies ``SECTOR_PARAMETER_OVERRIDES``
    on top of the supplied timeframe profile. Only indicator look-backs, band
    settings, and the HOLD-confidence cutoff are ever changed — the data window
    (``period``/``interval``) is deliberately left untouched so the provider
    fetch is identical to the base profile and only the indicator maths shifts
    per sector.

    The function is pure (no I/O, no logging) and fails loud rather than emitting
    a structurally invalid profile.

    Args:
        ticker: Canonical symbol, e.g. ``"HDFCBANK.NS"``.
        base_profile: The timeframe profile to adjust.

    Returns:
        ``base_profile`` itself (same identity) when *ticker* has no sector or
        its sector defines no overrides; otherwise a new, validated profile with
        the overrides applied.

    Raises:
        ValueError: If an override names an unknown field, tries to change the
            data window, or yields moving-average windows whose short >= long.
    """
    sector = get_sector(ticker)
    overrides = SECTOR_PARAMETER_OVERRIDES.get(sector, {}) if sector else {}
    if not overrides:
        return base_profile

    valid_fields = {f.name for f in fields(TimeframeProfile)}
    unknown = set(overrides) - valid_fields
    if unknown:
        raise ValueError(
            f"Sector '{sector}' overrides unknown TimeframeProfile field(s): "
            f"{sorted(unknown)}."
        )
    if {"period", "interval"} & set(overrides):
        raise ValueError(
            f"Sector '{sector}' must not override the data window "
            f"(period/interval); only indicator parameters may differ."
        )

    merged = replace(base_profile, **overrides)

    # The engine assumes min_bars >= sma_long so the long SMA is defined on the
    # last row; bump min_bars when an override widens the long window.
    if merged.sma_long > merged.min_bars:
        merged = replace(merged, min_bars=merged.sma_long)

    # Crossovers are meaningless when short >= long; fail loud rather than emit
    # silently inverted signals.
    if merged.sma_short >= merged.sma_long:
        raise ValueError(
            f"Sector '{sector}' override gives sma_short ({merged.sma_short}) "
            f">= sma_long ({merged.sma_long})."
        )
    if merged.ema_short >= merged.ema_long:
        raise ValueError(
            f"Sector '{sector}' override gives ema_short ({merged.ema_short}) "
            f">= ema_long ({merged.ema_long})."
        )

    return merged


# ── Provider policy ─────────────────────────────────────────────────────────
# This build is Upstox-only: there is no Yahoo Finance fallback. If Upstox
# cannot serve a timeframe, the failure is surfaced in the UI rather than
# masked by switching providers.
