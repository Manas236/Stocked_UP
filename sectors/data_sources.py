"""Sector-agnostic data-source core: the standard result envelope, the graceful
-degradation helpers, the CSV fundamentals store, the market-wide FII/DII
fetcher, and a generic sector-index candle fetcher.

Every source follows one rule: **graceful degradation**. A function never raises
and never silently substitutes another source. It returns a :class:`SourceResult`
whose ``ok`` flag says whether real data was obtained and whose ``reason``
explains exactly why it was skipped when it wasn't. That is what lets a sector
detail view render a labeled "data unavailable" placeholder instead of dropping a
panel, and what feeds the sector diagnostics.

This module used to live inside ``banking/`` (with ``fmcg/`` importing it from
there). It was hoisted here at the third sector so no sector package is the
de-facto base library. There is **no Yahoo fallback anywhere**, by design.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Type

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

# Two most-recent verified quarters must be at most this many months apart to
# count as a trend (~2 quarters, with slack for quarter-end day jitter). A larger
# gap falls back to a level proxy labeled "history gap" so a trend is never
# computed across a meaningless span (see :func:`fundamentals_mode`).
_QUARTER_GAP_MAX_MONTHS: int = 7


# ── Streamlit cache shim ─────────────────────────────────────────────────────

def _cache_data(**cache_kwargs: Any):
    """Return ``st.cache_data(**kwargs)`` or a no-op decorator.

    Lets these modules be imported (and unit-tested) in a plain-Python context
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


# ── CSV cell parsers (shared) ────────────────────────────────────────────────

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
    """Drop blank lines and ``#`` comment lines so a CSV may be annotated."""
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        yield line


def parse_as_of_date(value: Optional[str]) -> Optional[date]:
    """Parse a ``YYYY-MM-DD`` as-of date; return ``None`` when blank/unparseable."""
    try:
        return date.fromisoformat((value or "").strip())
    except (ValueError, TypeError):
        return None


def fundamentals_mode(history: List[Any]) -> Tuple[str, str]:
    """Decide trend-vs-level for a verified history, with the display label.

    Works for any record type exposing an ``as_of_date`` attribute. Returns
    ``(mode, label_note)`` where *mode* is one of:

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


# ── Generic fundamentals store (hand-maintained quarterly CSV) ───────────────

class FundamentalsStore:
    """Loads and memoises one sector's quarterly fundamentals CSV.

    A sector supplies its record dataclass (whose constructor accepts
    ``symbol``, ``as_of_date``, ``verified`` and each numeric field as keywords),
    the tuple of numeric CSV columns, and the CSV path. The store provides the
    latest-row, verified-history, universe, and :class:`SourceResult` views that
    every sector's routing/overlays/panels consume - identical logic across
    sectors, so it lives here rather than being copied per package.

    The trust gate is ``verified``: :meth:`load_fundamentals_history` (and hence
    :meth:`get_fundamentals`) exposes only verified rows, while
    :meth:`load_fundamentals` / :meth:`universe` keep every row so the universe
    stays non-empty even on seed/unverified data.
    """

    def __init__(
        self,
        label: str,
        path: Path,
        row_cls: Type[Any],
        numeric_fields: Tuple[str, ...],
    ) -> None:
        self.label = label
        self.path = path
        self.row_cls = row_cls
        self.numeric_fields = numeric_fields
        self._rows: Optional[List[Any]] = None

    # -- parsing --------------------------------------------------------------

    def _row_from_raw(self, symbol: str, raw: Dict[str, str]) -> Any:
        """Build one record from a ``csv.DictReader`` row."""
        metrics = {field: _to_float(raw.get(field)) for field in self.numeric_fields}
        as_of = (raw.get("as_of_date") or "").strip() or None
        verified = _to_bool(raw.get("verified"))
        return self.row_cls(symbol=symbol, as_of_date=as_of, verified=verified, **metrics)

    def _sort_key(self, record: Any) -> date:
        """Ascending sort key by as-of date; undated rows sort earliest."""
        return parse_as_of_date(record.as_of_date) or date.min

    def load_all_rows(self, *, force_reload: bool = False) -> List[Any]:
        """Parse every CSV row once (any verified status). Never raises.

        The CSV is a hand-maintained quarterly file, so the result is memoised
        for the session. A missing or malformed file yields an empty list
        (logged), and the sector universe is then empty.
        """
        if self._rows is not None and not force_reload:
            return self._rows

        rows: List[Any] = []
        if not self.path.exists():
            logger.warning(
                "%s: fundamentals cache missing at %s; universe is empty.",
                self.label, self.path,
            )
            self._rows = rows
            return rows

        try:
            with self.path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(_decomment(fh))
                for raw in reader:
                    symbol = (raw.get("symbol") or "").strip().upper()
                    if not symbol:
                        continue
                    rows.append(self._row_from_raw(symbol, raw))
        except Exception as exc:  # noqa: BLE001 - a bad cache must not break the app
            logger.warning("%s: failed to read fundamentals cache: %s", self.label, exc)
            rows = []

        self._rows = rows
        logger.info(
            "%s: loaded %d fundamentals row(s) across %d symbol(s).",
            self.label, len(rows), len({r.symbol for r in rows}),
        )
        return rows

    # -- views ----------------------------------------------------------------

    def load_fundamentals(self, *, force_reload: bool = False) -> Dict[str, Any]:
        """Return the latest row per symbol by as-of date (ANY verified status).

        The single-latest-row view: it keeps the universe non-empty and serves
        the degraded case. For trend analysis use :meth:`load_fundamentals_history`.
        """
        latest: Dict[str, Any] = {}
        for record in sorted(self.load_all_rows(force_reload=force_reload), key=self._sort_key):
            latest[record.symbol] = record  # ascending sort => last write wins (newest)
        return latest

    def load_fundamentals_history(self, *, force_reload: bool = False) -> Dict[str, List[Any]]:
        """Return the VERIFIED rows per symbol, sorted ascending by as-of date.

        Unverified/seed rows are excluded entirely; symbols with no verified rows
        are absent from the mapping.
        """
        history: Dict[str, List[Any]] = {}
        for record in sorted(self.load_all_rows(force_reload=force_reload), key=self._sort_key):
            if record.verified:
                history.setdefault(record.symbol, []).append(record)
        return history

    def universe(self) -> "frozenset[str]":
        """Return the set of bare symbols that constitute the sector universe.

        Exactly the set of ``symbol`` values in the fundamentals cache, so routing
        an instrument to the sector module is equivalent to membership here.
        """
        return frozenset(self.load_fundamentals().keys())

    def get_fundamentals(self, symbol: str) -> SourceResult:
        """Return the VERIFIED fundamentals history for *symbol* as a :class:`SourceResult`.

        ``data`` is the verified history (ascending by as-of date). Degrades to
        ``ok=False`` with a reason when the symbol is absent from the cache, or
        present but with no verified quarters (seed data) - in which case the
        sector signal falls through to the pure technical call, exactly like
        missing market data.
        """
        name = "Fundamentals cache"
        sym = (symbol or "").strip().upper()
        latest_by_symbol = self.load_fundamentals()
        if sym not in latest_by_symbol:
            return SourceResult(
                name=name, ok=False, source="CSV",
                reason=f"No fundamentals row for '{symbol}' in {self.path.name}.",
            )
        history = self.load_fundamentals_history().get(sym, [])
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


# ── Generic sector-index candles (existing Upstox pipeline, unchanged) ───────

def fetch_index_candles(
    name: str, index_symbol: str, period: str, interval: str, token: str
) -> SourceResult:
    """Fetch a sector index's candles via the existing Upstox provider.

    Reuses :class:`data.upstox_provider.UpstoxProvider` and the authoritative
    instrument key from the symbol resolver - no new fetch logic, no Yahoo. The
    per-sector cached wrappers (``fetch_banknifty_candles`` etc.) delegate here.

    Args:
        name: Source label for the :class:`SourceResult` (e.g. ``"NIFTY BANK candles"``).
        index_symbol: Symbol passed to the resolver and provider (e.g. ``"BANKNIFTY"``,
            ``"NIFTY FMCG"``, ``"NIFTY IT"``).
        period: Lookback window string (e.g. ``"6mo"``).
        interval: Bar interval string (e.g. ``"1d"``).
        token: Upstox analytics token (empty string degrades the source).

    Returns:
        ``ok=True`` with ``data`` set to a normalised OHLCV ``DataFrame`` on
        success; otherwise ``ok=False`` with the precise reason.
    """
    if not token:
        return SourceResult(name=name, ok=False, reason="No Upstox token configured.")
    try:
        from data.symbol_resolver import resolve
        from data.upstox_provider import UpstoxProvider

        res = resolve(index_symbol)
        key = res.instrument_key if res.ok else None
        provider = UpstoxProvider(api_token=token)
        fetch = provider.fetch_with_metadata(index_symbol, period, interval, instrument_key=key)
        if not fetch.ok:
            return SourceResult(
                name=name, ok=False, source="Upstox",
                reason=fetch.error or f"Upstox returned no candles for {index_symbol}.",
            )
        last = fetch.last_date
        return SourceResult(
            name=name, ok=True, data=fetch.df, source="Upstox",
            as_of=last.strftime("%Y-%m-%d %H:%M") if last is not None else None,
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never raise
        logger.warning("%s fetch failed: %s", name, exc)
        return SourceResult(name=name, ok=False, reason=f"{type(exc).__name__}: {exc}")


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
        logger.warning("could not read history %s: %s", path.name, exc)
    if history.empty or str(row["date"]) not in set(history["date"].astype(str)):
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
        history = history.sort_values("date").reset_index(drop=True)
        try:
            history.to_csv(path, index=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not write history %s: %s", path.name, exc)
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


# ── FII/DII flows (NSE public API, market-wide, shared by every sector) ──────

@_cache_data(ttl=3600, show_spinner=False)
def fetch_fii_dii_flows(lookback_sessions: int = 10) -> SourceResult:
    """Fetch FII/DII net cash-market flows from NSE's public API.

    Market-wide (not per-sector): there is exactly one FII/DII history, so the
    accumulated history CSV lives alongside this module and every sector reuses
    the same fetcher. NSE's ``fiidiiTradeReact`` endpoint returns only the latest
    session's provisional figures, so each fetch is appended to
    :data:`FII_DII_HISTORY_PATH` and the accumulated recent sessions returned.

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
        logger.warning("FII/DII fetch from NSE failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="NSE",
            reason=f"NSE call failed: {type(exc).__name__}: {exc}",
        )


# Market-wide FII/DII observation log (shared; one history, not one per sector).
FII_DII_HISTORY_PATH: Path = Path(__file__).with_name("fii_dii_history.csv")


# ── USD/INR rate (RBI homepage via jugaad-data, market-wide macro FX) ─────────
# Shared like FII/DII: there is exactly one USD/INR history, and more than one
# sector reads it (FMCG as an input-cost headwind, IT as an export tailwind - the
# sign flip lives in each sector's MacroOverlaySpec, not here). The RBI page
# carries only the CURRENT rate, so each observation accumulates into one history.
USDINR_HISTORY_PATH: Path = Path(__file__).with_name("usdinr_history.csv")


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

    The RBI page carries only the CURRENT rate, so each observation is appended
    to :data:`USDINR_HISTORY_PATH`; the returned series (and hence any direction
    overlay) becomes meaningful once two sessions have been observed. The
    directional *reading* is sector-specific (a rising USD/INR is an input-cost
    headwind for FMCG but an export-revenue tailwind for IT) and lives in each
    sector's :class:`~sectors.signals.MacroOverlaySpec`. Degrades to a skip when
    ``jugaad-data`` is absent, the fetch fails, or the page carries no USD entry.
    Never raises.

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
        history = _append_history(USDINR_HISTORY_PATH, {"date": today, "usdinr": level})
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
        logger.warning("USD/INR via jugaad-data/RBI failed: %s", exc)
        return SourceResult(
            name=name, ok=False, source="RBI",
            reason=f"RBI fetch failed: {type(exc).__name__}: {exc}",
        )
