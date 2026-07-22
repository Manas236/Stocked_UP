"""Free, optional, cached data sources for the FMCG module.

Every source follows the banking module's rule: **graceful degradation**. A
function never raises and never silently substitutes another source. It returns
a :class:`~banking.data_sources.SourceResult` whose ``ok`` flag says whether
real data was obtained and whose ``reason`` explains exactly why it was skipped
when it wasn't. This is what lets the FMCG detail view render a labeled
"data unavailable" placeholder instead of dropping a panel, and what feeds the
FMCG diagnostics.

Shared plumbing is **imported from ``banking.data_sources`` and reused, never
copied** (the same rule ``banking.visuals`` applies to ``ui/charts.py``): the
``SourceResult`` envelope, the CSV cell parsers, the session-history appender,
and the market-wide FII/DII fetcher (whose accumulated history CSV lives in
``banking/`` and is deliberately shared — there is exactly one market-wide
FII/DII history, not one per sector). When a third sector module appears, these
belong in a sector-common module.

Sources, and how each degrades:

* **NIFTY FMCG candles** - the existing Upstox pipeline (imported, unchanged).
  Degrades to skip when the token is missing or Upstox returns nothing.
* **FII/DII net flows** - reused from the banking module (market-wide source).
* **CPI inflation (YoY %)** - ``data.gov.in`` (free API key) via the
  ``DATA_GOV_IN_API_KEY`` / ``DATA_GOV_IN_CPI_RESOURCE`` environment variables,
  the same pattern as banking's G-Sec fallback. Rising food/headline inflation
  squeezes FMCG input costs and rural demand. Degrades to skip when unset.
* **USD/INR rate** - the RBI homepage via ``jugaad-data`` (optional
  dependency). The page carries only the CURRENT rate, so each fetch is
  appended to a local history CSV; the direction overlay becomes available
  once two sessions have been observed. A weakening rupee inflates imported
  input costs (palm oil, crude-linked packaging). Degrades to skip when the
  backend is unavailable or the page layout changes.
* **Fundamentals** - read from :data:`FUNDAMENTALS_PATH`
  (``fmcg/fundamentals_cache.csv``). The app runs even if the file is absent
  (the FMCG universe is then empty and nothing routes to the module).

There is **no Yahoo fallback anywhere**, by design (same as banking).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Shared envelope + helpers, reused from the sector-common core (see module
# docstring). ``fetch_fii_dii_flows`` / ``fundamentals_mode`` are re-exported so
# FMCG consumers (and the test suite's offline patcher) can address them as
# ``fmcg.data_sources.*``.
from sectors.data_sources import (  # noqa: F401  (re-exports)
    USDINR_HISTORY_PATH,
    FundamentalsStore,
    SourceResult,
    _append_history,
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
class FMCGFundamentals:
    """One FMCG company's quarterly fundamentals row from the cache CSV.

    All metric fields are ``Optional[float]`` so a partially filled row (blank
    cells) loads without error; consumers treat missing metrics as "unknown"
    and degrade the corresponding overlay/panel rather than failing.

    ``verified`` is the data-trust gate: the FMCG signal overlays only ever
    consume a metric when ``verified is True`` **and** the metric is present.
    Seed/unverified rows are treated exactly like missing data.

    Attributes:
        volume_growth_pct: Underlying volume growth, quarterly YoY (%).
        revenue_growth_yoy_pct: Revenue growth, quarterly YoY (%).
        gross_margin_pct: Gross margin (% of sales) — the input-cost read.
        ebitda_margin_pct: EBITDA margin (% of sales).
        ad_spend_pct: Advertising & promotion spend (% of sales). Recorded for
            the panels; deliberately NOT an overlay input (a cut can be either
            margin-propping or efficiency — too ambiguous for a rule).
        roce_pct / roe_pct: Return ratios (franchise quality).
    """

    symbol: str
    as_of_date: Optional[str]
    volume_growth_pct: Optional[float]
    revenue_growth_yoy_pct: Optional[float]
    gross_margin_pct: Optional[float]
    ebitda_margin_pct: Optional[float]
    ad_spend_pct: Optional[float]
    roce_pct: Optional[float]
    roe_pct: Optional[float]
    verified: bool = False


# CSV column -> FMCGFundamentals float field (symbol/as_of_date handled apart).
_NUMERIC_FIELDS: tuple = (
    "volume_growth_pct",
    "revenue_growth_yoy_pct",
    "gross_margin_pct",
    "ebitda_margin_pct",
    "ad_spend_pct",
    "roce_pct",
    "roe_pct",
)

# The FMCG fundamentals store (generic loader parameterized by this sector's
# record type, numeric columns, and CSV path). Module-level functions below are
# thin delegations so existing ``fmcg.data_sources.*`` call sites and the
# ``fmcg.signals`` re-binds are untouched.
_STORE = FundamentalsStore("fmcg", FUNDAMENTALS_PATH, FMCGFundamentals, _NUMERIC_FIELDS)


def _load_all_rows(*, force_reload: bool = False) -> List[FMCGFundamentals]:
    """Load every parsed row (compat shim over the store); syncs the store to the
    current module-level ``FUNDAMENTALS_PATH`` so path-reassigning tests work."""
    _STORE.path = FUNDAMENTALS_PATH
    return _STORE.load_all_rows(force_reload=force_reload)


def load_fundamentals(*, force_reload: bool = False) -> Dict[str, FMCGFundamentals]:
    """Return the latest row per symbol by as-of date (ANY verified status).

    Keeps the FMCG universe non-empty and serves the degraded case. For trend
    analysis use :func:`load_fundamentals_history`.
    """
    return _STORE.load_fundamentals(force_reload=force_reload)


def load_fundamentals_history(
    *, force_reload: bool = False
) -> Dict[str, List[FMCGFundamentals]]:
    """Return the VERIFIED rows per symbol, sorted ascending by as-of date.

    Unverified/seed rows are excluded entirely; symbols with no verified rows
    are absent from the mapping.
    """
    return _STORE.load_fundamentals_history(force_reload=force_reload)


def fmcg_universe() -> "frozenset[str]":
    """Return the set of bare symbols that constitute the FMCG universe.

    Exactly the set of ``symbol`` values in the fundamentals cache, so routing
    an instrument to the FMCG module is equivalent to membership here (see
    :func:`fmcg.routing.is_fmcg_symbol`).
    """
    return _STORE.universe()


def get_fundamentals(symbol: str) -> SourceResult:
    """Return the VERIFIED fundamentals history for *symbol* as a :class:`SourceResult`.

    ``data`` is the verified history (ascending by as-of date); degrades to
    ``ok=False`` with a reason when the symbol is absent or carries no verified
    quarters, in which case the FMCG signal falls through to the pure technical
    call.
    """
    return _STORE.get_fundamentals(symbol)


# ── NIFTY FMCG index candles (generic Upstox pipeline, unchanged) ────────────

@_cache_data(ttl=900, show_spinner=False)
def fetch_niftyfmcg_candles(period: str, interval: str, token: str) -> SourceResult:
    """Fetch NIFTY FMCG index candles via the shared Upstox candle fetcher."""
    return fetch_index_candles("NIFTY FMCG candles", "NIFTY FMCG", period, interval, token)


# ── CPI inflation (data.gov.in, free API key) ────────────────────────────────

@_cache_data(ttl=86400, show_spinner=False)
def fetch_cpi_inflation(lookback: int = 24) -> SourceResult:
    """Fetch the CPI inflation series from ``data.gov.in`` (free API key).

    Configured via ``DATA_GOV_IN_API_KEY`` and ``DATA_GOV_IN_CPI_RESOURCE``
    (a CPI/inflation resource id), the same pattern banking uses for its G-Sec
    fallback. Rising inflation is an input-cost and rural-demand headwind for
    FMCG; moderating inflation is a tailwind. Degrades to a skip when the key
    or resource id is unset, or the call fails. Never raises.

    Args:
        lookback: Maximum records (months) to request.

    Returns:
        ``ok=True`` with a ``DataFrame`` of records on success, else a skip.
    """
    name = "CPI inflation"
    api_key = os.getenv("DATA_GOV_IN_API_KEY", "")
    resource = os.getenv("DATA_GOV_IN_CPI_RESOURCE", "")
    if not api_key or not resource:
        return SourceResult(
            name=name, ok=False,
            reason=(
                "No CPI source configured (DATA_GOV_IN_API_KEY / "
                "DATA_GOV_IN_CPI_RESOURCE unset)."
            ),
        )
    try:
        import requests

        url = f"https://api.data.gov.in/resource/{resource}"
        resp = requests.get(
            url,
            params={"api-key": api_key, "format": "json", "limit": lookback},
            timeout=10,
        )
        if resp.status_code != 200:
            return SourceResult(
                name=name, ok=False, source="data.gov.in",
                reason=f"HTTP {resp.status_code} from data.gov.in.",
            )
        records = resp.json().get("records", [])
        df = pd.DataFrame(records)
        if df.empty:
            return SourceResult(
                name=name, ok=False, source="data.gov.in",
                reason="data.gov.in returned 0 records.",
            )
        return SourceResult(name=name, ok=True, data=df, source="data.gov.in")
    except Exception as exc:  # noqa: BLE001 - degrade, never raise
        logger.warning("fmcg: CPI via data.gov.in failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="data.gov.in",
            reason=f"data.gov.in call failed: {type(exc).__name__}: {exc}",
        )


def all_source_probes() -> List[str]:
    """Return the human-readable names of every source (for diagnostics listing)."""
    return [
        "NIFTY FMCG candles",
        "FII/DII net flows",
        "CPI inflation",
        "USD/INR rate",
        "Fundamentals cache",
    ]
