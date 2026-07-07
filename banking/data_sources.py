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

import csv
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

# Canonical location of the hand-maintained quarterly fundamentals cache.
FUNDAMENTALS_PATH: Path = Path(__file__).with_name("fundamentals_cache.csv")

# Local append-only observation logs for sources that only expose the CURRENT
# value (RBI yield level) or the latest session (NSE FII/DII). One row per
# session accumulates into the history the overlays and panels need.
GSEC_HISTORY_PATH: Path = Path(__file__).with_name("gsec_history.csv")
FII_DII_HISTORY_PATH: Path = Path(__file__).with_name("fii_dii_history.csv")


# ── Streamlit cache shim ─────────────────────────────────────────────────────

def _cache_data(**cache_kwargs: Any):
    """Return ``st.cache_data(**kwargs)`` or a no-op decorator.

    Lets this module be imported (and unit-tested) in a plain-Python context
    where Streamlit's script-run machinery is not active. Streamlit is a hard
    dependency of the app, so in practice the real cache is always used at
    runtime; the no-op path only matters for isolated imports.
    """
    try:
        import streamlit as st

        return st.cache_data(**cache_kwargs)
    except Exception:  # pragma: no cover - streamlit is present in app + tests
        def _decorator(func):
            return func

        return _decorator


# ── Standard result envelope (powers graceful degradation + diagnostics) ─────

@dataclass
class SourceResult:
    """Outcome of one data-source call.

    Attributes:
        name: Human-readable source label, e.g. ``"FII/DII net flows"``.
        ok: ``True`` when real data was obtained; ``False`` when skipped/failed.
        data: The payload on success (``DataFrame``, ``dict``, ``float``...), else
            ``None``.
        source: Which backend served the data, e.g. ``"Upstox"``, ``"nselib"``,
            ``"data.gov.in"`` - or ``None`` when skipped before any backend.
        as_of: Freshness / as-of marker for the data (a date or timestamp
            string), or ``None`` when unknown/unavailable.
        reason: Why the source was skipped or failed; ``None`` when ``ok``.
    """

    name: str
    ok: bool
    data: Optional[Any] = None
    source: Optional[str] = None
    as_of: Optional[str] = None
    reason: Optional[str] = None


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


# Every parsed row (any verified status), read once and memoised. The
# single-latest and verified-history views below are derived from it.
_FUNDAMENTALS_ROWS: Optional[List[BankFundamentals]] = None

# Two most-recent verified quarters must be at most this many months apart to
# count as a trend (~2 quarters, with slack for quarter-end day jitter). A
# larger gap falls back to a level proxy labeled "history gap" so a trend is
# never computed across a meaningless span (see :func:`fundamentals_mode`).
_QUARTER_GAP_MAX_MONTHS: int = 7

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


def _to_float(value: Optional[str]) -> Optional[float]:
    """Parse a CSV cell to ``float``; blank/garbage becomes ``None`` (no raise)."""
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_bool(value: Optional[str]) -> bool:
    """Parse a CSV cell to ``bool``; only explicit truthy tokens are ``True``.

    Anything else - blank, missing column, ``"false"``, ``"0"``, garbage -
    resolves to ``False`` so an unmarked row is never treated as verified.
    """
    return (value or "").strip().lower() in {"true", "1", "yes", "y", "t"}


def _decomment(lines: Iterable[str]) -> Iterator[str]:
    """Drop blank lines and ``#`` comment lines so the CSV may be annotated."""
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        yield line


def _row_to_fundamentals(symbol: str, raw: Dict[str, str]) -> BankFundamentals:
    """Build a :class:`BankFundamentals` from one ``csv.DictReader`` row."""
    metrics = {field: _to_float(raw.get(field)) for field in _NUMERIC_FIELDS}
    as_of = (raw.get("as_of_date") or "").strip() or None
    verified = _to_bool(raw.get("verified"))
    return BankFundamentals(symbol=symbol, as_of_date=as_of, verified=verified, **metrics)


def parse_as_of_date(value: Optional[str]) -> Optional[date]:
    """Parse a ``YYYY-MM-DD`` as-of date; return ``None`` when blank/unparseable."""
    try:
        return date.fromisoformat((value or "").strip())
    except (ValueError, TypeError):
        return None


def _sort_key(record: BankFundamentals) -> date:
    """Ascending sort key by as-of date; undated rows sort earliest."""
    return parse_as_of_date(record.as_of_date) or date.min


def _load_all_rows(*, force_reload: bool = False) -> List[BankFundamentals]:
    """Parse every CSV row once (any verified status). Never raises.

    The CSV is a hand-maintained quarterly file, so the result is memoised for
    the session. A missing or malformed file yields an empty list (logged), and
    the banking universe is then empty.

    Args:
        force_reload: Re-read the file even if a cached copy exists (test hook
            and a way to pick up hand edits without restarting).
    """
    global _FUNDAMENTALS_ROWS
    if _FUNDAMENTALS_ROWS is not None and not force_reload:
        return _FUNDAMENTALS_ROWS

    rows: List[BankFundamentals] = []
    if not FUNDAMENTALS_PATH.exists():
        logger.warning(
            "banking: fundamentals cache missing at %s; banking universe is empty.",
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
        logger.warning("banking: failed to read fundamentals cache: %s", exc)
        rows = []

    _FUNDAMENTALS_ROWS = rows
    logger.info(
        "banking: loaded %d fundamentals row(s) across %d symbol(s).",
        len(rows), len({r.symbol for r in rows}),
    )
    return rows


def load_fundamentals(*, force_reload: bool = False) -> Dict[str, BankFundamentals]:
    """Return the latest row per symbol by as-of date (ANY verified status).

    This is the single-latest-row view: it keeps the banking universe non-empty
    and serves the degraded case. For trend analysis use
    :func:`load_fundamentals_history`.

    Returns:
        Mapping ``SYMBOL -> BankFundamentals`` (the most recent quarter on file).
    """
    latest: Dict[str, BankFundamentals] = {}
    for record in sorted(_load_all_rows(force_reload=force_reload), key=_sort_key):
        latest[record.symbol] = record  # ascending sort => last write wins (newest)
    return latest


def load_fundamentals_history(
    *, force_reload: bool = False
) -> Dict[str, List[BankFundamentals]]:
    """Return the VERIFIED rows per symbol, sorted ascending by as-of date.

    Unverified/seed rows are excluded entirely, so the history reflects only
    quarters the maintainer has vouched for. Symbols with no verified rows are
    absent from the mapping.
    """
    history: Dict[str, List[BankFundamentals]] = {}
    for record in sorted(_load_all_rows(force_reload=force_reload), key=_sort_key):
        if record.verified:
            history.setdefault(record.symbol, []).append(record)
    return history


def fundamentals_mode(history: List[BankFundamentals]) -> Tuple[str, str]:
    """Decide trend-vs-level for a verified history, with the display label.

    Returns ``(mode, label_note)`` where *mode* is one of:

    * ``"trend"`` - >=2 verified quarters whose two most recent are within
      ~2 quarters of each other (:data:`_QUARTER_GAP_MAX_MONTHS`).
    * ``"level_gap"`` - >=2 verified quarters, but the latest two are too far
      apart to trend across (a trend there would be meaningless).
    * ``"level"`` - fewer than 2 verified quarters.

    *label_note* is the human, ASCII title suffix the panels display.
    """
    if len(history) < 2:
        return "level", "levels (trend needs >=2 verified quarters)"
    latest_d = parse_as_of_date(history[-1].as_of_date)
    prior_d = parse_as_of_date(history[-2].as_of_date)
    if latest_d is None or prior_d is None:
        return "level_gap", "levels (history gap)"
    months = abs((latest_d.year - prior_d.year) * 12 + (latest_d.month - prior_d.month))
    if months > _QUARTER_GAP_MAX_MONTHS:
        return "level_gap", "levels (history gap)"
    return "trend", "trend (latest 2 verified quarters)"


def banking_universe() -> "frozenset[str]":
    """Return the set of bare symbols that constitute the banking universe.

    This is exactly the set of ``symbol`` values in the fundamentals cache, so
    routing an instrument to the banking module is equivalent to membership
    here (see :func:`banking.routing.is_banking_symbol`).
    """
    return frozenset(load_fundamentals().keys())


def get_fundamentals(symbol: str) -> SourceResult:
    """Return the VERIFIED fundamentals history for *symbol* as a :class:`SourceResult`.

    The overlays and panels derive trend-or-level from ``data`` (the verified
    quarters, ascending by as-of date). Degrades to ``ok=False`` with a reason
    when the symbol is absent from the cache, or present but with no verified
    quarters (seed data) - in which case the banking signal falls through to the
    pure technical call, exactly like missing data.

    Args:
        symbol: Bare upper-case symbol, e.g. ``"HDFCBANK"``.

    Returns:
        ``ok=True`` with ``data`` set to a ``List[BankFundamentals]`` (verified,
        ascending) when verified quarters exist; otherwise ``ok=False``.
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


# ── NIFTY BANK index candles (existing Upstox pipeline, unchanged) ───────────

@_cache_data(ttl=900, show_spinner=False)
def fetch_banknifty_candles(period: str, interval: str, token: str) -> SourceResult:
    """Fetch NIFTY BANK index candles via the existing Upstox provider.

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
    name = "NIFTY BANK candles"
    if not token:
        return SourceResult(name=name, ok=False, reason="No Upstox token configured.")
    try:
        from data.symbol_resolver import resolve
        from data.upstox_provider import UpstoxProvider

        res = resolve("BANKNIFTY")
        key = res.instrument_key if res.ok else None
        provider = UpstoxProvider(api_token=token)
        fetch = provider.fetch_with_metadata(
            "BANKNIFTY", period, interval, instrument_key=key
        )
        if not fetch.ok:
            return SourceResult(
                name=name,
                ok=False,
                source="Upstox",
                reason=fetch.error or "Upstox returned no candles for NIFTY BANK.",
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
        logger.warning("banking: NIFTY BANK candle fetch failed: %s", exc)
        return SourceResult(
            name=name, ok=False, reason=f"{type(exc).__name__}: {exc}"
        )


# ── Session-history persistence (for current-value-only sources) ─────────────

def _append_history(path: Path, row: Dict[str, Any]) -> pd.DataFrame:
    """Append one dated observation to a local history CSV; return the history.

    Idempotent per date (re-runs on the same session do not duplicate rows), and
    never raises: an unreadable/unwritable file degrades to just the in-memory
    row so the caller still gets today's observation.
    """
    history = pd.DataFrame()
    try:
        if path.exists():
            history = pd.read_csv(path, dtype={"date": str})
    except Exception as exc:  # noqa: BLE001 - a bad history must not break the fetch
        logger.warning("banking: could not read history %s: %s", path.name, exc)
    if history.empty or str(row["date"]) not in set(history["date"].astype(str)):
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
        history = history.sort_values("date").reset_index(drop=True)
        try:
            history.to_csv(path, index=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("banking: could not write history %s: %s", path.name, exc)
    return history


# ── NSE public API session (browser-style headers + cookie warm-up) ──────────

_NSE_HOME = "https://www.nseindia.com"
_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


def _nse_session(referer_path: str):
    """Return a ``requests.Session`` primed for NSE's JSON APIs.

    NSE rejects bare clients: the APIs need browser-style headers plus the
    cookies set by a first visit to the referring page, so the session warms up
    with one GET before the caller hits the API endpoint.
    """
    import requests

    session = requests.Session()
    session.headers.update({**_NSE_HEADERS, "Referer": f"{_NSE_HOME}{referer_path}"})
    session.get(f"{_NSE_HOME}{referer_path}", timeout=10)
    return session


def _parse_nse_date(value: str) -> str:
    """Normalise NSE's ``01-Jul-2026`` date to ISO; fall back to the raw text."""
    try:
        return datetime.strptime(value.strip(), "%d-%b-%Y").date().isoformat()
    except (ValueError, AttributeError):
        return (value or "").strip()


# ── FII/DII flows + Bank Nifty F&O PCR (NSE public APIs) ─────────────────────

@_cache_data(ttl=3600, show_spinner=False)
def fetch_fii_dii_flows(lookback_sessions: int = 10) -> SourceResult:
    """Fetch FII/DII net cash-market flows from NSE's public API.

    NSE's ``fiidiiTradeReact`` endpoint returns only the latest session's
    provisional figures, so each fetch is appended to
    :data:`FII_DII_HISTORY_PATH` and the accumulated recent sessions are
    returned - the flow tilt and the flows panel get richer with use.

    Args:
        lookback_sessions: How many recent sessions to retain.

    Returns:
        ``ok=True`` with a ``DataFrame`` of ``date`` / ``fii_net`` / ``dii_net``
        rows (crores) on success, else a skip with the reason.
    """
    name = "FII/DII net flows"
    try:
        session = _nse_session("/reports/fii-dii")
        resp = session.get(f"{_NSE_HOME}/api/fiidiiTradeReact", timeout=15)
        if resp.status_code != 200:
            return SourceResult(
                name=name, ok=False, source="NSE",
                reason=f"HTTP {resp.status_code} from NSE FII/DII API.",
            )
        raw = resp.json()
        fii = next((r for r in raw if "FII" in str(r.get("category", "")).upper()), None)
        dii = next((r for r in raw if "DII" in str(r.get("category", "")).upper()), None)
        if fii is None and dii is None:
            return SourceResult(
                name=name, ok=False, source="NSE",
                reason="NSE FII/DII API returned an unrecognised schema.",
            )
        as_of = _parse_nse_date((fii or dii).get("date", ""))
        row: Dict[str, Any] = {
            "date": as_of,
            "fii_net": _to_float(fii.get("netValue")) if fii else None,
            "dii_net": _to_float(dii.get("netValue")) if dii else None,
        }
        history = _append_history(FII_DII_HISTORY_PATH, row)
        return SourceResult(
            name=name, ok=True, data=history.tail(lookback_sessions),
            source="NSE", as_of=as_of or None,
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never raise
        logger.warning("banking: FII/DII fetch from NSE failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="NSE",
            reason=f"NSE call failed: {type(exc).__name__}: {exc}",
        )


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
