"""Free, optional, cached data sources for the IT module.

Every source follows the sector-common rule: **graceful degradation**. A
function never raises and never silently substitutes another source; it returns
a :class:`~sectors.data_sources.SourceResult` whose ``ok`` flag says whether real
data was obtained and whose ``reason`` explains exactly why it was skipped. That
is what lets the IT detail view render a labeled "data unavailable" placeholder
instead of dropping a panel, and what feeds the IT diagnostics.

Shared plumbing is **imported from ``sectors.data_sources`` and reused, never
copied**: the ``SourceResult`` envelope, the CSV/fundamentals store, the
market-wide FII/DII fetcher, the generic sector-index candle fetcher, and the
market-wide USD/INR rate (whose *reading* IT flips vs FMCG — a weak rupee is an
export tailwind for IT exporters — in its :class:`MacroOverlaySpec`, not here).

Sources, and how each degrades:

* **NIFTY IT candles** - the existing Upstox pipeline. Skips when the token is
  missing or Upstox returns nothing.
* **FII/DII net flows** - reused from the sector core (market-wide).
* **USD/INR rate** - reused from the sector core (market-wide). Sign-flipped for
  IT: a weakening rupee lifts reported (INR) revenue and margins for exporters.
* **US 10Y Treasury yield** - ``FRED`` (St. Louis Fed) series ``DGS10`` via a
  free API key in ``FRED_API_KEY`` (mirrors the ``data.gov.in`` pattern; skips
  when unset). A proxy for global client tech-spend appetite - rising yields
  tighten conditions and crimp discretionary IT budgets (headwind).
* **NASDAQ-100 index** - ``stooq`` daily CSV (keyless). A demand/risk-appetite
  proxy for the sector IT sells into - a rising NASDAQ-100 is a tailwind.
* **Fundamentals** - read from :data:`FUNDAMENTALS_PATH`
  (``it/fundamentals_cache.csv``). The app runs even if the file is absent (the
  IT universe is then empty and nothing routes to the module).

There is **no Yahoo fallback anywhere**, by design.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Shared envelope + helpers, reused from the sector-common core. ``*`` re-exports
# so IT consumers (and the suite's offline patcher) can address them as
# ``it.data_sources.*``; ``fetch_usdinr_rate`` is bound here so ``it.signals``
# picks it up by local name (patchable per :mod:`tests.conftest`).
from sectors.data_sources import (  # noqa: F401  (re-exports)
    FundamentalsStore,
    SourceResult,
    _cache_data,
    fetch_fii_dii_flows,
    fetch_index_candles,
    fetch_usdinr_rate,
    fundamentals_mode,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Canonical location of the hand-maintained quarterly fundamentals cache.
FUNDAMENTALS_PATH: Path = Path(__file__).with_name("fundamentals_cache.csv")


# ── Fundamentals cache (hand-maintained CSV) ─────────────────────────────────

@dataclass(frozen=True)
class ITFundamentals:
    """One IT company's quarterly fundamentals row from the cache CSV.

    All metric fields are ``Optional[float]`` so a partially filled row (blank
    cells) loads without error; consumers treat missing metrics as "unknown" and
    degrade the corresponding overlay/panel rather than failing.

    ``verified`` is the data-trust gate: the IT signal overlays only ever consume
    a metric when ``verified is True`` **and** the metric is present. Seed/
    unverified rows are treated exactly like missing data.

    Attributes:
        revenue_growth_cc_pct: Revenue growth, YoY, constant-currency (%) — the
            demand read that strips the FX tailwind out.
        ebit_margin_pct: EBIT / operating margin (%) — the profitability read;
            contraction is the margin-pressure risk the gate watches.
        attrition_pct: LTM voluntary attrition (%) — a delivery-cost/quality
            risk; rising attrition is a headwind the gate watches.
        utilization_pct: Utilization excl. trainees (%) — operating efficiency.
        deal_tcv_usd_bn: Total contract value of new deals signed in the quarter
            (USD bn) — the deal-momentum read.
        roe_pct: Return on equity (%) — franchise quality (IT is high-RoE).
    """

    symbol: str
    as_of_date: Optional[str]
    revenue_growth_cc_pct: Optional[float]
    ebit_margin_pct: Optional[float]
    attrition_pct: Optional[float]
    utilization_pct: Optional[float]
    deal_tcv_usd_bn: Optional[float]
    roe_pct: Optional[float]
    verified: bool = False


# CSV column -> ITFundamentals float field (symbol/as_of_date handled apart).
_NUMERIC_FIELDS: tuple = (
    "revenue_growth_cc_pct",
    "ebit_margin_pct",
    "attrition_pct",
    "utilization_pct",
    "deal_tcv_usd_bn",
    "roe_pct",
)

# The IT fundamentals store (generic loader parameterized by this sector's record
# type, numeric columns, and CSV path). Module-level functions below are thin
# delegations so ``it.data_sources.*`` call sites and the ``it.signals`` re-binds
# are untouched.
_STORE = FundamentalsStore("it", FUNDAMENTALS_PATH, ITFundamentals, _NUMERIC_FIELDS)


def _load_all_rows(*, force_reload: bool = False) -> List[ITFundamentals]:
    """Load every parsed row (compat shim over the store); syncs the store to the
    current module-level ``FUNDAMENTALS_PATH`` so path-reassigning tests work."""
    _STORE.path = FUNDAMENTALS_PATH
    return _STORE.load_all_rows(force_reload=force_reload)


def load_fundamentals(*, force_reload: bool = False) -> Dict[str, ITFundamentals]:
    """Return the latest row per symbol by as-of date (ANY verified status).

    Keeps the IT universe non-empty and serves the degraded case. For trend
    analysis use :func:`load_fundamentals_history`.
    """
    return _STORE.load_fundamentals(force_reload=force_reload)


def load_fundamentals_history(
    *, force_reload: bool = False
) -> Dict[str, List[ITFundamentals]]:
    """Return the VERIFIED rows per symbol, sorted ascending by as-of date.

    Unverified/seed rows are excluded entirely; symbols with no verified rows are
    absent from the mapping.
    """
    return _STORE.load_fundamentals_history(force_reload=force_reload)


def it_universe() -> "frozenset[str]":
    """Return the set of bare symbols that constitute the IT universe.

    Exactly the set of ``symbol`` values in the fundamentals cache, so routing an
    instrument to the IT module is equivalent to membership here (see
    :func:`it.routing.is_it_symbol`).
    """
    return _STORE.universe()


def get_fundamentals(symbol: str) -> SourceResult:
    """Return the VERIFIED fundamentals history for *symbol* as a :class:`SourceResult`.

    ``data`` is the verified history (ascending by as-of date); degrades to
    ``ok=False`` with a reason when the symbol is absent or carries no verified
    quarters, in which case the IT signal falls through to the pure technical call.
    """
    return _STORE.get_fundamentals(symbol)


# ── NIFTY IT index candles (generic Upstox pipeline, unchanged) ──────────────

@_cache_data(ttl=900, show_spinner=False)
def fetch_niftyit_candles(period: str, interval: str, token: str) -> SourceResult:
    """Fetch NIFTY IT index candles via the shared Upstox candle fetcher."""
    return fetch_index_candles("NIFTY IT candles", "NIFTY IT", period, interval, token)


# ── US 10Y Treasury yield (FRED, free API key) ───────────────────────────────

@_cache_data(ttl=86400, show_spinner=False)
def fetch_us10y_yield(lookback: int = 60) -> SourceResult:
    """Fetch the US 10Y Treasury yield series (``DGS10``) from FRED.

    Configured via ``FRED_API_KEY`` (a free St. Louis Fed key), the same pattern
    FMCG/banking use for their data.gov.in sources. FRED already returns a
    multi-observation history, so the direction read is available on the first
    successful fetch (no local accumulation needed). Rising US yields tighten
    global financial conditions and crimp discretionary client tech budgets - a
    headwind for Indian IT exporters. Degrades to a skip when the key is unset or
    the call fails. Never raises.

    Args:
        lookback: Maximum recent observations (business days) to request.

    Returns:
        ``ok=True`` with a date-indexed yield ``Series`` on success, else a skip.
    """
    name = "US 10Y Treasury yield"
    api_key = os.getenv("FRED_API_KEY", "")
    if not api_key:
        return SourceResult(
            name=name, ok=False,
            reason="No US 10Y source configured (FRED_API_KEY unset).",
        )
    try:
        import requests

        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": "DGS10", "api_key": api_key, "file_type": "json",
                "sort_order": "desc", "limit": lookback,
            },
            timeout=10,
        )
        if resp.status_code != 200:
            return SourceResult(
                name=name, ok=False, source="FRED",
                reason=f"HTTP {resp.status_code} from FRED.",
            )
        obs = resp.json().get("observations", [])
        frame = pd.DataFrame(obs)
        if frame.empty or "value" not in frame.columns:
            return SourceResult(
                name=name, ok=False, source="FRED", reason="FRED returned no observations.",
            )
        # FRED encodes missing values as ".": coerce and drop, then order ascending.
        frame = frame[["date", "value"]].copy()
        series = pd.Series(
            pd.to_numeric(frame["value"], errors="coerce").values,
            index=pd.to_datetime(frame["date"], errors="coerce"),
            name="us10y",
        ).dropna().sort_index()
        if series.empty:
            return SourceResult(
                name=name, ok=False, source="FRED", reason="FRED values all non-numeric.",
            )
        return SourceResult(
            name=name, ok=True, data=series, source="FRED (DGS10)",
            as_of=str(series.index[-1].date()),
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never raise
        logger.warning("it: US 10Y via FRED failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="FRED",
            reason=f"FRED call failed: {type(exc).__name__}: {exc}",
        )


# ── NASDAQ-100 index (stooq daily CSV, keyless) ──────────────────────────────

@_cache_data(ttl=3600, show_spinner=False)
def fetch_nasdaq100(lookback: int = 60) -> SourceResult:
    """Fetch the NASDAQ-100 daily close series from ``stooq`` (keyless CSV).

    stooq serves a plain daily-history CSV with no API key, so this source is
    available out of the box. The NASDAQ-100 is a demand / risk-appetite proxy
    for the (largely US) markets Indian IT sells into: a rising index is a
    tailwind, a falling one a headwind. Degrades to a skip when stooq is
    unreachable or the CSV is unparseable. Never raises.

    Args:
        lookback: Trailing window of daily closes to retain.

    Returns:
        ``ok=True`` with a date-indexed close ``Series`` on success, else a skip.
    """
    name = "NASDAQ-100 index"
    try:
        import io

        import requests

        # ^ndx is stooq's symbol for the NASDAQ-100 index; i=d => daily bars.
        resp = requests.get(
            "https://stooq.com/q/d/l/", params={"s": "^ndx", "i": "d"}, timeout=10
        )
        if resp.status_code != 200 or not resp.text.strip():
            return SourceResult(
                name=name, ok=False, source="stooq",
                reason=f"HTTP {resp.status_code} / empty body from stooq.",
            )
        frame = pd.read_csv(io.StringIO(resp.text))
        if frame.empty or "Close" not in frame.columns or "Date" not in frame.columns:
            return SourceResult(
                name=name, ok=False, source="stooq",
                reason="stooq CSV missing Date/Close columns.",
            )
        frame = frame.tail(lookback)
        series = pd.Series(
            pd.to_numeric(frame["Close"], errors="coerce").values,
            index=pd.to_datetime(frame["Date"], errors="coerce"),
            name="nasdaq",
        ).dropna().sort_index()
        if series.empty:
            return SourceResult(
                name=name, ok=False, source="stooq", reason="stooq closes all non-numeric.",
            )
        return SourceResult(
            name=name, ok=True, data=series, source="stooq (^ndx)",
            as_of=str(series.index[-1].date()),
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never raise
        logger.warning("it: NASDAQ-100 via stooq failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="stooq",
            reason=f"stooq call failed: {type(exc).__name__}: {exc}",
        )


def all_source_probes() -> List[str]:
    """Return the human-readable names of every source (for diagnostics listing)."""
    return [
        "NIFTY IT candles",
        "FII/DII net flows",
        "USD/INR rate",
        "US 10Y Treasury yield",
        "NASDAQ-100 index",
        "Fundamentals cache",
    ]
