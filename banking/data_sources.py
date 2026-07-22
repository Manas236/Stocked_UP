"""Free, optional, cached data sources for the banking module.

Every source here follows the same rule: **graceful degradation**. A function
never raises and never silently substitutes another source. It returns a
:class:`SourceResult` whose ``ok`` flag says whether real data was obtained and
whose ``reason`` explains exactly why it was skipped when it wasn't. This is
what lets the banking detail view render a labeled "data unavailable" placeholder
instead of dropping a panel, and what feeds the banking diagnostics.

Sources, and how each degrades:

* **NIFTY BANK candles** - the existing Upstox pipeline (imported, unchanged).
  Degrades to skip when the token is missing or Upstox returns nothing.
* **FII/DII net flows** - NSE's public ``fiidiiTradeReact`` API (cash-market
  provisional figures, latest session). Each fetch is appended to a small local
  history CSV so a multi-session view accumulates. Degrades to skip when NSE is
  unreachable or the schema changes.
* **Bank Nifty F&O PCR** - NSE's public option-chain v3 API (nearest expiry,
  put/call open-interest ratio). Degrades to skip when NSE is unreachable.
* **10Y G-Sec yield** and **policy rates (repo/CRR)** - the RBI homepage via
  ``jugaad-data`` (optional dependency), with ``data.gov.in`` (free API key) as
  a G-Sec fallback. The RBI page carries only the CURRENT yield level, so each
  fetch is appended to a local history CSV; the yield-direction overlay becomes
  available once two sessions have been observed. Degrades to skip when neither
  backend is available.
* **Fundamentals** - read from :data:`FUNDAMENTALS_PATH`
  (``banking/fundamentals_cache.csv``). The app runs even if the file is absent
  (the banking universe is then empty and nothing routes to the module).

There is **no Yahoo fallback anywhere**, by design.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Sector-agnostic core (envelope, helpers, fundamentals store, FII/DII, index
# candles) hoisted to ``sectors/`` at the third sector. Re-exported below so
# existing ``banking.data_sources.*`` import sites and test monkeypatches keep
# working unchanged.
from sectors.data_sources import (  # noqa: F401  (re-exports)
    FundamentalsStore,
    SourceResult,
    _NSE_HOME,
    _append_history,
    _cache_data,
    _nse_session,
    _to_float,
    fetch_fii_dii_flows,
    fetch_index_candles,
    fundamentals_mode,
    parse_as_of_date,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Canonical location of the hand-maintained quarterly fundamentals cache.
FUNDAMENTALS_PATH: Path = Path(__file__).with_name("fundamentals_cache.csv")

# Local append-only observation log for the RBI 10Y G-Sec yield (current value
# only on the page; one row per session accumulates into a usable history).
GSEC_HISTORY_PATH: Path = Path(__file__).with_name("gsec_history.csv")


# ── Fundamentals cache (hand-maintained CSV) ─────────────────────────────────

@dataclass(frozen=True)
class BankFundamentals:
    """One bank's quarterly fundamentals row from the cache CSV.

    All metric fields are ``Optional[float]`` so a partially filled row (blank
    cells) loads without error; consumers treat missing metrics as "unknown"
    and degrade the corresponding overlay/panel rather than failing.

    ``verified`` is the data-trust gate: the banking signal overlays only ever
    consume a metric when ``verified is True`` **and** the metric is present.
    Seed/unverified rows are treated exactly like missing data - they keep the
    universe non-empty without letting fabricated numbers shape any signal.
    """

    symbol: str
    as_of_date: Optional[str]
    nim_pct: Optional[float]
    casa_ratio_pct: Optional[float]
    deposit_growth_yoy_pct: Optional[float]
    credit_growth_yoy_pct: Optional[float]
    gnpa_pct: Optional[float]
    nnpa_pct: Optional[float]
    slippage_rate_pct: Optional[float]
    pcr_pct: Optional[float]
    roa_pct: Optional[float]
    roe_pct: Optional[float]
    car_pct: Optional[float]
    cet1_pct: Optional[float]
    cost_to_income_pct: Optional[float]
    repo_linked_loan_share_pct: Optional[float]
    verified: bool = False


# CSV column -> BankFundamentals float field (symbol/as_of_date handled apart).
_NUMERIC_FIELDS: tuple = (
    "nim_pct",
    "casa_ratio_pct",
    "deposit_growth_yoy_pct",
    "credit_growth_yoy_pct",
    "gnpa_pct",
    "nnpa_pct",
    "slippage_rate_pct",
    "pcr_pct",
    "roa_pct",
    "roe_pct",
    "car_pct",
    "cet1_pct",
    "cost_to_income_pct",
    "repo_linked_loan_share_pct",
)

# The banking fundamentals store (generic loader parameterized by this sector's
# record type, numeric columns, and CSV path). The module-level functions below
# are thin delegations so existing ``banking.data_sources.*`` call sites and the
# ``banking.signals`` re-binds are untouched.
_STORE = FundamentalsStore("banking", FUNDAMENTALS_PATH, BankFundamentals, _NUMERIC_FIELDS)


def _load_all_rows(*, force_reload: bool = False) -> List[BankFundamentals]:
    """Load every parsed row (compat shim over the store).

    Kept so callers/tests that reassign the module-level ``FUNDAMENTALS_PATH``
    and force a reload still work: it syncs the store to the current path before
    loading. New code should prefer the store views (:func:`load_fundamentals`).
    """
    _STORE.path = FUNDAMENTALS_PATH
    return _STORE.load_all_rows(force_reload=force_reload)


def load_fundamentals(*, force_reload: bool = False) -> Dict[str, BankFundamentals]:
    """Return the latest row per symbol by as-of date (ANY verified status).

    The single-latest-row view: keeps the banking universe non-empty and serves
    the degraded case. For trend analysis use :func:`load_fundamentals_history`.
    """
    return _STORE.load_fundamentals(force_reload=force_reload)


def load_fundamentals_history(
    *, force_reload: bool = False
) -> Dict[str, List[BankFundamentals]]:
    """Return the VERIFIED rows per symbol, sorted ascending by as-of date.

    Unverified/seed rows are excluded entirely; symbols with no verified rows are
    absent from the mapping.
    """
    return _STORE.load_fundamentals_history(force_reload=force_reload)


def banking_universe() -> "frozenset[str]":
    """Return the set of bare symbols that constitute the banking universe.

    Exactly the set of ``symbol`` values in the fundamentals cache, so routing an
    instrument to the banking module is equivalent to membership here (see
    :func:`banking.routing.is_banking_symbol`).
    """
    return _STORE.universe()


def get_fundamentals(symbol: str) -> SourceResult:
    """Return the VERIFIED fundamentals history for *symbol* as a :class:`SourceResult`.

    The overlays and panels derive trend-or-level from ``data`` (the verified
    quarters, ascending by as-of date). Degrades to ``ok=False`` with a reason
    when the symbol is absent from the cache, or present but with no verified
    quarters (seed data) - the banking signal then falls through to the pure
    technical call, exactly like missing data.
    """
    return _STORE.get_fundamentals(symbol)


# ── NIFTY BANK index candles (generic Upstox pipeline, unchanged) ────────────

@_cache_data(ttl=900, show_spinner=False)
def fetch_banknifty_candles(period: str, interval: str, token: str) -> SourceResult:
    """Fetch NIFTY BANK index candles via the shared Upstox candle fetcher."""
    return fetch_index_candles("NIFTY BANK candles", "BANKNIFTY", period, interval, token)


# ── Bank Nifty F&O PCR (NSE public API, banking-specific) ────────────────────

@_cache_data(ttl=3600, show_spinner=False)
def fetch_banknifty_pcr() -> SourceResult:
    """Fetch the Bank Nifty put/call open-interest ratio (nearest expiry, NSE).

    Uses NSE's option-chain v3 API (the pre-v3 endpoint now returns 404, which
    is also why ``nselib``'s own option-chain call fails): first the contract
    info for the expiry list, then the chain for the nearest expiry, with
    ``PCR = total put OI / total call OI``.

    Returns:
        ``ok=True`` with the PCR as a ``float`` on success, else a skip.
    """
    name = "Bank Nifty F&O PCR"
    try:
        session = _nse_session("/option-chain")
        info = session.get(
            f"{_NSE_HOME}/api/option-chain-contract-info",
            params={"symbol": "BANKNIFTY"}, timeout=15,
        )
        expiries = info.json().get("expiryDates") or [] if info.status_code == 200 else []
        if not expiries:
            return SourceResult(
                name=name, ok=False, source="NSE",
                reason="NSE returned no BANKNIFTY option expiries.",
            )
        resp = session.get(
            f"{_NSE_HOME}/api/option-chain-v3",
            params={"type": "Indices", "symbol": "BANKNIFTY", "expiry": expiries[0]},
            timeout=15,
        )
        if resp.status_code != 200:
            return SourceResult(
                name=name, ok=False, source="NSE",
                reason=f"HTTP {resp.status_code} from NSE option-chain API.",
            )
        payload = resp.json()
        filtered = payload.get("filtered") or {}
        call_oi = _to_float(str((filtered.get("CE") or {}).get("totOI", "")))
        put_oi = _to_float(str((filtered.get("PE") or {}).get("totOI", "")))
        if not call_oi or put_oi is None:
            return SourceResult(
                name=name, ok=False, source="NSE",
                reason="NSE option chain reachable but OI totals missing.",
            )
        as_of = (payload.get("records") or {}).get("timestamp")
        return SourceResult(
            name=name, ok=True, data=put_oi / call_oi, source="NSE",
            as_of=str(as_of) if as_of else None,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("banking: Bank Nifty PCR fetch from NSE failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="NSE",
            reason=f"NSE call failed: {type(exc).__name__}: {exc}",
        )


# ── 10Y G-Sec yield + policy rates (RBI via jugaad-data / data.gov.in) ───────

def _rbi_percent(value: Any) -> Optional[float]:
    """Parse an RBI rate cell like ``"6.7528%"`` to a float; ``None`` on failure.

    Range cells like ``"7.80% - 7.95%"`` are ambiguous and resolve to ``None``.
    """
    text = str(value or "").strip()
    if text.count("%") != 1 or "-" in text:
        return None
    return _to_float(text.replace("%", ""))


def _rbi_current_rates() -> Dict[str, Any]:
    """Return the RBI homepage current-rates table via ``jugaad-data``.

    Raises on any failure (missing dependency, network, page-layout change);
    callers translate that into their skip envelope.
    """
    from jugaad_data.rbi import RBI  # type: ignore

    return RBI().current_rates()


def _pick_10y_gsec(rates: Dict[str, Any]) -> Optional[Tuple[str, float]]:
    """Pick the ~10Y benchmark from RBI's G-Sec entries (keys like ``6.94% GS 2036``).

    Returns ``(key, yield_pct)`` for the bond whose maturity year is closest to
    ten years from today, or ``None`` when no G-Sec entry parses.
    """
    target_year = date.today().year + 10
    best: Optional[Tuple[int, str, float]] = None
    for key, value in rates.items():
        match = re.search(r"\bGS\s+(\d{4})\b", str(key))
        yield_pct = _rbi_percent(value)
        if match is None or yield_pct is None:
            continue
        distance = abs(int(match.group(1)) - target_year)
        if best is None or distance < best[0]:
            best = (distance, str(key), yield_pct)
    return (best[1], best[2]) if best else None


@_cache_data(ttl=3600, show_spinner=False)
def fetch_gsec_10y_yield(lookback_days: int = 60) -> SourceResult:
    """Fetch the 10Y G-Sec benchmark yield series (RBI / data.gov.in).

    Tries the RBI homepage via ``jugaad-data`` first. RBI carries only the
    CURRENT yield level, so each observation is appended to
    :data:`GSEC_HISTORY_PATH`; the returned series (and hence the direction
    overlay) becomes meaningful once two sessions have been observed. Falls
    back to ``data.gov.in`` if a free API key is configured via
    ``DATA_GOV_IN_API_KEY`` (and a resource id via
    ``DATA_GOV_IN_GSEC_RESOURCE``). Degrades to a skip when neither is
    available. Never raises.

    Args:
        lookback_days: Trailing window of yield observations to retain.

    Returns:
        ``ok=True`` with a date-indexed yield ``Series`` (RBI path) or a
        ``DataFrame`` (data.gov.in path) on success, else skip.
    """
    name = "10Y G-Sec yield"

    # 1) RBI homepage via jugaad-data, if installed.
    try:
        picked = _pick_10y_gsec(_rbi_current_rates())
        if picked is not None:
            bond, level = picked
            today = date.today().isoformat()
            history = _append_history(
                GSEC_HISTORY_PATH, {"date": today, "yield_pct": level, "bond": bond}
            )
            recent = history.tail(lookback_days)
            series = pd.Series(
                pd.to_numeric(recent["yield_pct"], errors="coerce").values,
                index=pd.to_datetime(recent["date"], errors="coerce"),
                name="yield_pct",
            ).dropna()
            return SourceResult(
                name=name, ok=True, data=series, source=f"RBI ({bond})", as_of=today
            )
        logger.info("banking: RBI current rates carried no parseable G-Sec entry.")
    except Exception as exc:  # noqa: BLE001 - fall through to data.gov.in
        logger.warning("banking: G-Sec via jugaad-data/RBI failed: %s", exc)

    # 2) data.gov.in, if a free API key + resource id are configured.
    api_key = os.getenv("DATA_GOV_IN_API_KEY", "")
    resource = os.getenv("DATA_GOV_IN_GSEC_RESOURCE", "")
    if api_key and resource:
        try:
            import requests

            url = f"https://api.data.gov.in/resource/{resource}"
            resp = requests.get(
                url,
                params={"api-key": api_key, "format": "json", "limit": lookback_days},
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
        except Exception as exc:  # noqa: BLE001
            logger.warning("banking: G-Sec via data.gov.in failed: %s", exc)
            return SourceResult(
                name=name, ok=False, source="data.gov.in",
                reason=f"data.gov.in call failed: {type(exc).__name__}: {exc}",
            )

    return SourceResult(
        name=name, ok=False,
        reason=(
            "No G-Sec source available (RBI fetch via jugaad-data failed and "
            "DATA_GOV_IN_API_KEY / DATA_GOV_IN_GSEC_RESOURCE unset)."
        ),
    )


@_cache_data(ttl=86400, show_spinner=False)
def fetch_policy_rates() -> SourceResult:
    """Fetch RBI policy rates (repo / CRR) from the RBI homepage via ``jugaad-data``.

    Degrades to a skip when ``jugaad-data`` is absent or the fetch/parse fails.
    Never raises.

    Returns:
        ``ok=True`` with a ``dict`` such as ``{"repo": 5.25, "crr": 3.0}`` on
        success, else a skip with a reason.
    """
    name = "RBI policy rates (repo/CRR)"
    try:
        rates = _rbi_current_rates()
        repo = _rbi_percent(rates.get("Policy Repo Rate"))
        crr = _rbi_percent(rates.get("CRR"))
        if repo is None and crr is None:
            return SourceResult(
                name=name, ok=False, source="RBI",
                reason="RBI page reachable but repo/CRR not found (layout change?).",
            )
        return SourceResult(
            name=name, ok=True, data={"repo": repo, "crr": crr},
            source="RBI", as_of=date.today().isoformat(),
        )
    except ImportError:
        return SourceResult(
            name=name, ok=False,
            reason="jugaad-data not installed (optional dependency).",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("banking: RBI policy-rate fetch failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="RBI",
            reason=f"RBI fetch failed: {type(exc).__name__}: {exc}",
        )


def all_source_probes() -> List[str]:
    """Return the human-readable names of every source (for diagnostics listing)."""
    return [
        "NIFTY BANK candles",
        "FII/DII net flows",
        "Bank Nifty F&O PCR",
        "10Y G-Sec yield",
        "RBI policy rates (repo/CRR)",
        "Fundamentals cache",
    ]
