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

import csv
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

# Shared envelope + helpers, reused from the banking module (see module
# docstring). ``fetch_fii_dii_flows`` is re-exported so FMCG consumers (and the
# test suite's offline patcher) can address it as ``fmcg.data_sources.*``.
from banking.data_sources import (  # noqa: F401  (re-exports)
    SourceResult,
    fetch_fii_dii_flows,
    fundamentals_mode,
    parse_as_of_date,
    _append_history,
    _cache_data,
    _to_bool,
    _to_float,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Canonical location of the hand-maintained quarterly fundamentals cache.
FUNDAMENTALS_PATH: Path = Path(__file__).with_name("fundamentals_cache.csv")

# Local append-only observation log for the RBI USD/INR rate (current value
# only on the page; one row per session accumulates into a usable history).
USDINR_HISTORY_PATH: Path = Path(__file__).with_name("usdinr_history.csv")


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


# Every parsed row (any verified status), read once and memoised.
_FUNDAMENTALS_ROWS: Optional[List[FMCGFundamentals]] = None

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


def _decomment(lines: Iterable[str]):
    """Drop blank lines and ``#`` comment lines so the CSV may be annotated."""
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        yield line


def _row_to_fundamentals(symbol: str, raw: Dict[str, str]) -> FMCGFundamentals:
    """Build a :class:`FMCGFundamentals` from one ``csv.DictReader`` row."""
    metrics = {field: _to_float(raw.get(field)) for field in _NUMERIC_FIELDS}
    as_of = (raw.get("as_of_date") or "").strip() or None
    verified = _to_bool(raw.get("verified"))
    return FMCGFundamentals(symbol=symbol, as_of_date=as_of, verified=verified, **metrics)


def _sort_key(record: FMCGFundamentals) -> date:
    """Ascending sort key by as-of date; undated rows sort earliest."""
    return parse_as_of_date(record.as_of_date) or date.min


def _load_all_rows(*, force_reload: bool = False) -> List[FMCGFundamentals]:
    """Parse every CSV row once (any verified status). Never raises.

    A missing or malformed file yields an empty list (logged), and the FMCG
    universe is then empty.

    Args:
        force_reload: Re-read the file even if a cached copy exists (test hook
            and a way to pick up hand edits without restarting).
    """
    global _FUNDAMENTALS_ROWS
    if _FUNDAMENTALS_ROWS is not None and not force_reload:
        return _FUNDAMENTALS_ROWS

    rows: List[FMCGFundamentals] = []
    if not FUNDAMENTALS_PATH.exists():
        logger.warning(
            "fmcg: fundamentals cache missing at %s; FMCG universe is empty.",
            FUNDAMENTALS_PATH,
        )
        _FUNDAMENTALS_ROWS = rows
        return rows

    try:
        with FUNDAMENTALS_PATH.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(_decomment(fh))
            for raw in reader:
                symbol = (raw.get("symbol") or "").strip().upper()
                if not symbol:
                    continue
                rows.append(_row_to_fundamentals(symbol, raw))
    except Exception as exc:  # noqa: BLE001 - a bad cache must not break the app
        logger.warning("fmcg: failed to read fundamentals cache: %s", exc)
        rows = []

    _FUNDAMENTALS_ROWS = rows
    logger.info(
        "fmcg: loaded %d fundamentals row(s) across %d symbol(s).",
        len(rows), len({r.symbol for r in rows}),
    )
    return rows


def load_fundamentals(*, force_reload: bool = False) -> Dict[str, FMCGFundamentals]:
    """Return the latest row per symbol by as-of date (ANY verified status).

    This keeps the FMCG universe non-empty and serves the degraded case. For
    trend analysis use :func:`load_fundamentals_history`.
    """
    latest: Dict[str, FMCGFundamentals] = {}
    for record in sorted(_load_all_rows(force_reload=force_reload), key=_sort_key):
        latest[record.symbol] = record  # ascending sort => last write wins (newest)
    return latest


def load_fundamentals_history(
    *, force_reload: bool = False
) -> Dict[str, List[FMCGFundamentals]]:
    """Return the VERIFIED rows per symbol, sorted ascending by as-of date.

    Unverified/seed rows are excluded entirely; symbols with no verified rows
    are absent from the mapping.
    """
    history: Dict[str, List[FMCGFundamentals]] = {}
    for record in sorted(_load_all_rows(force_reload=force_reload), key=_sort_key):
        if record.verified:
            history.setdefault(record.symbol, []).append(record)
    return history


def fmcg_universe() -> "frozenset[str]":
    """Return the set of bare symbols that constitute the FMCG universe.

    Exactly the set of ``symbol`` values in the fundamentals cache, so routing
    an instrument to the FMCG module is equivalent to membership here (see
    :func:`fmcg.routing.is_fmcg_symbol`).
    """
    return frozenset(load_fundamentals().keys())


def get_fundamentals(symbol: str) -> SourceResult:
    """Return the VERIFIED fundamentals history for *symbol* as a :class:`SourceResult`.

    Mirrors ``banking.data_sources.get_fundamentals``: ``data`` is the verified
    history (ascending by as-of date); degrades to ``ok=False`` with a reason
    when the symbol is absent or carries no verified quarters, in which case
    the FMCG signal falls through to the pure technical call.
    """
    name = "Fundamentals cache"
    sym = (symbol or "").strip().upper()
    latest_by_symbol = load_fundamentals()
    if sym not in latest_by_symbol:
        return SourceResult(
            name=name, ok=False, source="CSV",
            reason=f"No fundamentals row for '{symbol}' in {FUNDAMENTALS_PATH.name}.",
        )
    history = load_fundamentals_history().get(sym, [])
    if not history:
        return SourceResult(
            name=name, ok=False, source="CSV",
            as_of=latest_by_symbol[sym].as_of_date,
            reason=(
                f"No verified quarters for '{symbol}' (seed/unverified data); "
                "not used to shape the signal."
            ),
        )
    return SourceResult(
        name=name, ok=True, data=history, source="CSV", as_of=history[-1].as_of_date
    )


# ── NIFTY FMCG index candles (existing Upstox pipeline, unchanged) ───────────

@_cache_data(ttl=900, show_spinner=False)
def fetch_niftyfmcg_candles(period: str, interval: str, token: str) -> SourceResult:
    """Fetch NIFTY FMCG index candles via the existing Upstox provider.

    Reuses :class:`data.upstox_provider.UpstoxProvider` and the authoritative
    instrument key from the symbol resolver - no new fetch logic, no Yahoo.

    Args:
        period: Lookback window string (e.g. ``"6mo"``).
        interval: Bar interval string (e.g. ``"1d"``).
        token: Upstox analytics token (empty string degrades the source).

    Returns:
        ``ok=True`` with ``data`` set to a normalised OHLCV ``DataFrame`` on
        success; otherwise ``ok=False`` with the precise reason.
    """
    name = "NIFTY FMCG candles"
    if not token:
        return SourceResult(name=name, ok=False, reason="No Upstox token configured.")
    try:
        from data.symbol_resolver import resolve
        from data.upstox_provider import UpstoxProvider

        res = resolve("NIFTY FMCG")
        key = res.instrument_key if res.ok else None
        provider = UpstoxProvider(api_token=token)
        fetch = provider.fetch_with_metadata(
            "NIFTY FMCG", period, interval, instrument_key=key
        )
        if not fetch.ok:
            return SourceResult(
                name=name,
                ok=False,
                source="Upstox",
                reason=fetch.error or "Upstox returned no candles for NIFTY FMCG.",
            )
        last = fetch.last_date
        return SourceResult(
            name=name,
            ok=True,
            data=fetch.df,
            source="Upstox",
            as_of=last.strftime("%Y-%m-%d %H:%M") if last is not None else None,
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never raise
        logger.warning("fmcg: NIFTY FMCG candle fetch failed: %s", exc)
        return SourceResult(
            name=name, ok=False, reason=f"{type(exc).__name__}: {exc}"
        )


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


# ── USD/INR rate (RBI homepage via jugaad-data) ──────────────────────────────

def _parse_fx_rate(value: Any) -> Optional[float]:
    """Parse an RBI FX cell like ``"₹ 83.5250"`` / ``"83.52"`` to a float.

    Range cells (containing ``-``) are ambiguous and resolve to ``None``.
    """
    text = str(value or "").strip()
    if "-" in text:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(match.group(1)) if match else None


@_cache_data(ttl=3600, show_spinner=False)
def fetch_usdinr_rate(lookback_days: int = 60) -> SourceResult:
    """Fetch the USD/INR rate series (RBI homepage via ``jugaad-data``).

    The RBI page carries only the CURRENT rate, so each observation is
    appended to :data:`USDINR_HISTORY_PATH`; the returned series (and hence the
    direction overlay) becomes meaningful once two sessions have been observed.
    A rising USD/INR (weakening rupee) inflates imported FMCG input costs
    (palm oil, crude-linked packaging). Degrades to a skip when ``jugaad-data``
    is absent, the fetch fails, or the page carries no USD entry. Never raises.

    Args:
        lookback_days: Trailing window of rate observations to retain.

    Returns:
        ``ok=True`` with a date-indexed rate ``Series`` on success, else skip.
    """
    name = "USD/INR rate"
    try:
        from jugaad_data.rbi import RBI  # type: ignore

        rates = RBI().current_rates()
        usd_key = next((k for k in rates if "USD" in str(k).upper()), None)
        level = _parse_fx_rate(rates.get(usd_key)) if usd_key else None
        if level is None:
            return SourceResult(
                name=name, ok=False, source="RBI",
                reason="RBI page reachable but no parseable USD/INR entry.",
            )
        today = date.today().isoformat()
        history = _append_history(
            USDINR_HISTORY_PATH, {"date": today, "usdinr": level}
        )
        recent = history.tail(lookback_days)
        series = pd.Series(
            pd.to_numeric(recent["usdinr"], errors="coerce").values,
            index=pd.to_datetime(recent["date"], errors="coerce"),
            name="usdinr",
        ).dropna()
        return SourceResult(
            name=name, ok=True, data=series, source=f"RBI ({usd_key})", as_of=today
        )
    except ImportError:
        return SourceResult(
            name=name, ok=False,
            reason="jugaad-data not installed (optional dependency).",
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never raise
        logger.warning("fmcg: USD/INR via jugaad-data/RBI failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="RBI",
            reason=f"RBI fetch failed: {type(exc).__name__}: {exc}",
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
