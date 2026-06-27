"""Upstox instrument master: the full searchable universe of instruments.

The dashboard must let users search *any* listed stock, not a hand-maintained
list. Upstox publishes the authoritative instrument files (one per exchange);
this module downloads them once, filters to the things a retail user searches
(NSE/BSE equities and NSE indices), caches the result to disk, and exposes
fast exact + fuzzy lookups. :mod:`data.symbol_resolver` is the public face;
this module is the data backend.

Design notes:

* **Authoritative keys.** Instrument keys come straight from Upstox, so we
  never hand-type ISINs (which go stale — e.g. after a face-value split).
* **Resilient.** Network or parse failures never raise; the loader falls back
  to a stale cache, then to an empty universe (the curated registry in
  :mod:`config.settings` still works). Set ``UPSTOX_INSTRUMENTS_DISABLE=1`` to
  skip the network entirely (used by the test suite).
* **Streamlit-agnostic.** No Streamlit imports, so the resolver remains unit-
  testable. The caller is responsible for showing a spinner on first load.
"""

from __future__ import annotations

import datetime
import gzip
import json
import os
import re
import urllib.request
from dataclasses import asdict, dataclass
from difflib import get_close_matches
from typing import Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

_EXCHANGE_URLS = {
    "NSE": "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
    "BSE": "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz",
}
_CACHE_PATH = os.path.join(os.path.dirname(__file__), "instruments_cache.json")
_CACHE_MAX_AGE_DAYS = 7
_DOWNLOAD_TIMEOUT = 30


@dataclass(frozen=True)
class InstrumentRecord:
    """One searchable instrument resolved from the Upstox master.

    Attributes:
        ticker: Canonical app ticker — ``SYMBOL.NS`` (NSE equity),
            ``SYMBOL.BO`` (BSE equity), or the index name (e.g. ``Nifty 50``).
        symbol: Exchange trading symbol, e.g. ``RELIANCE``.
        name: Human-readable company/index name.
        instrument_key: Authoritative Upstox instrument key.
        exchange: ``NSE`` or ``BSE``.
        asset_type: ``equity`` or ``index``.
    """

    ticker: str
    symbol: str
    name: str
    instrument_key: str
    exchange: str
    asset_type: str


# ── Module state (loaded once) ───────────────────────────────────────────────
_RECORDS: Optional[List[InstrumentRecord]] = None
_BY_TICKER: Dict[str, InstrumentRecord] = {}
_NORM_INDEX: Dict[str, str] = {}          # normalised key → ticker (NSE wins)
_FUZZY_MAP: Dict[str, str] = {}           # corpus string → ticker


def _norm(text: str) -> str:
    """Uppercase-alphanumeric comparison key (matches symbol_resolver._norm)."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def _disabled() -> bool:
    return os.getenv("UPSTOX_INSTRUMENTS_DISABLE", "") == "1"


def _nice_name(name: str) -> str:
    """Title-case all-caps Upstox names; leave already-mixed-case names alone."""
    name = (name or "").strip()
    return name.title() if name and name.upper() == name else name


# ── Download + filter ────────────────────────────────────────────────────────

def _fetch_exchange(exchange: str, url: str) -> List[InstrumentRecord]:
    """Download one exchange file and filter to equities / indices."""
    raw = urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT).read()
    rows = json.loads(gzip.decompress(raw))
    out: List[InstrumentRecord] = []
    for r in rows:
        seg = r.get("segment")
        sym = r.get("trading_symbol") or ""
        key = r.get("instrument_key") or ""
        if not sym or not key:
            continue
        if seg == "NSE_EQ" and r.get("instrument_type") == "EQ":
            out.append(InstrumentRecord(
                f"{sym}.NS", sym, _nice_name(r.get("name", sym)), key, "NSE", "equity"))
        elif seg == "BSE_EQ":
            out.append(InstrumentRecord(
                f"{sym}.BO", sym, _nice_name(r.get("name", sym)), key, "BSE", "equity"))
        elif seg == "NSE_INDEX":
            name = _nice_name(r.get("name", sym))
            out.append(InstrumentRecord(name, sym, name, key, "NSE", "index"))
    return out


def _download_and_filter() -> List[InstrumentRecord]:
    """Fetch every configured exchange; NSE first so it wins symbol collisions."""
    records: List[InstrumentRecord] = []
    for exchange in ("NSE", "BSE"):
        try:
            recs = _fetch_exchange(exchange, _EXCHANGE_URLS[exchange])
            records.extend(recs)
            logger.info("Instrument master: fetched %d %s instruments", len(recs), exchange)
        except Exception as exc:  # noqa: BLE001 — one exchange failing is non-fatal
            logger.warning("Instrument master: %s fetch failed: %s", exchange, exc)
    return records


# ── Disk cache ───────────────────────────────────────────────────────────────

def _load_cache(*, require_fresh: bool) -> Optional[List[InstrumentRecord]]:
    if not os.path.exists(_CACHE_PATH):
        return None
    try:
        with open(_CACHE_PATH, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        if require_fresh:
            fetched = datetime.date.fromisoformat(blob.get("fetched_at", "1970-01-01"))
            if (datetime.date.today() - fetched).days > _CACHE_MAX_AGE_DAYS:
                return None
        return [InstrumentRecord(**r) for r in blob.get("records", [])]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Instrument master: cache read failed: %s", exc)
        return None


def _save_cache(records: List[InstrumentRecord]) -> None:
    try:
        blob = {
            "fetched_at": datetime.date.today().isoformat(),
            "records": [asdict(r) for r in records],
        }
        with open(_CACHE_PATH, "w", encoding="utf-8") as fh:
            json.dump(blob, fh)
        logger.info("Instrument master: cached %d instruments to %s",
                    len(records), _CACHE_PATH)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Instrument master: cache write failed: %s", exc)


# ── Index construction ───────────────────────────────────────────────────────

def _index_records(records: List[InstrumentRecord]) -> None:
    """(Re)build the in-memory lookup tables from *records*."""
    global _BY_TICKER, _NORM_INDEX, _FUZZY_MAP
    _BY_TICKER = {}
    _NORM_INDEX = {}
    _FUZZY_MAP = {}
    for rec in records:
        _BY_TICKER.setdefault(rec.ticker, rec)
        # NSE is appended before BSE, so setdefault keeps NSE on collisions.
        for token in (rec.ticker, rec.symbol):
            nk = _norm(token)
            if nk:
                _NORM_INDEX.setdefault(nk, rec.ticker)
        _FUZZY_MAP.setdefault(rec.symbol.upper(), rec.ticker)
        _FUZZY_MAP.setdefault(rec.name.upper(), rec.ticker)


def ensure_loaded() -> None:
    """Populate the universe once. Never raises; degrades to an empty set."""
    global _RECORDS
    if _RECORDS is not None:
        return
    if _disabled():
        _RECORDS = []
        _index_records(_RECORDS)
        return

    records = _load_cache(require_fresh=True)
    if records is None:
        records = _download_and_filter()
        if records:
            _save_cache(records)
        else:
            # Download failed — fall back to any stale cache we have.
            records = _load_cache(require_fresh=False) or []
    _RECORDS = records
    _index_records(_RECORDS)
    logger.info("Instrument master ready: %d instruments", len(_RECORDS))


# ── Public API ───────────────────────────────────────────────────────────────

def get_record(ticker: str) -> Optional[InstrumentRecord]:
    """Return the record for a canonical *ticker*, or ``None``."""
    ensure_loaded()
    return _BY_TICKER.get(ticker)


def get_key(ticker: str) -> Optional[str]:
    """Return the authoritative Upstox instrument key for *ticker*, or ``None``."""
    rec = get_record(ticker)
    return rec.instrument_key if rec else None


def lookup(query: str) -> Optional[InstrumentRecord]:
    """Exact (normalised) match against ticker / symbol. ``None`` if no hit."""
    ensure_loaded()
    ticker = _NORM_INDEX.get(_norm(query))
    return _BY_TICKER.get(ticker) if ticker else None


def search(query: str, limit: int = 5) -> List[InstrumentRecord]:
    """Return up to *limit* best matches for *query* (best first).

    Ranking favours, in order: exact symbol, names containing *all* query
    words, symbol-prefix / name-substring, then difflib fuzzy (for typos).
    NSE is preferred over BSE and shorter names over longer ones on ties, so a
    company-name query like ``"tata motors"`` surfaces the real companies
    rather than incidental fuzzy noise.
    """
    ensure_loaded()
    q = query.strip().upper()
    if not q or not _RECORDS:
        return []
    tokens = [t for t in q.split() if t]
    nq = _norm(q)

    ranked = []
    for rec in _RECORDS:
        name_u = rec.name.upper()
        sym_u = rec.symbol.upper()
        nse_bonus = 0 if rec.exchange == "NSE" else 1
        if nq and nq == _norm(sym_u):
            tier = 0                                   # exact symbol
        elif tokens and all(t in name_u for t in tokens):
            tier = 1                                   # all words present in name
        elif (nq and sym_u.startswith(nq)) or (nq and nq in _norm(name_u)):
            tier = 2                                   # prefix / substring
        else:
            continue
        ranked.append(((tier, nse_bonus, len(name_u)), rec))

    ranked.sort(key=lambda x: x[0])
    out: List[InstrumentRecord] = [rec for _, rec in ranked[:limit]]

    # Backfill with difflib fuzzy for genuine typos when ranking came up short.
    if len(out) < limit and _FUZZY_MAP:
        seen = {r.ticker for r in out}
        for m in get_close_matches(q, list(_FUZZY_MAP.keys()), n=limit * 3, cutoff=0.6):
            rec = _BY_TICKER[_FUZZY_MAP[m]]
            if rec.ticker not in seen:
                out.append(rec)
                seen.add(rec.ticker)
            if len(out) >= limit:
                break
    return out


def count() -> int:
    """Number of instruments currently loaded."""
    ensure_loaded()
    return len(_RECORDS or [])


def set_records_for_testing(records: List[InstrumentRecord]) -> None:
    """Inject a fixed universe (test hook; bypasses network and cache)."""
    global _RECORDS
    _RECORDS = list(records)
    _index_records(_RECORDS)
