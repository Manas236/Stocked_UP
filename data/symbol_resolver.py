"""Input preprocessor and query transformer for ticker/index search.

The dashboard accepts free-text from users ("nifty", "Nifty 50", "reliance",
"hdfc bank") and must turn it into a *canonical* instrument the rest of the app
understands — a ticker plus an Upstox instrument key. This module is that
translation layer. It is deliberately UI- and provider-agnostic: it only
depends on the instrument registry in :mod:`config.settings` and pure-Python
string handling, so it can be unit-tested without Streamlit or any network.

Resolution strategy, in order of confidence:

1. **Exact canonical ticker** — the input already *is* a known ticker.
2. **Normalised exact match** — case/spacing/punctuation-insensitive match
   against tickers, bare equity symbols, display names, and aliases. This is
   what turns ``"nifty50"``, ``"Nifty 50"`` and ``"NIFTY-50"`` all into the
   canonical ``"NIFTY 50"``.
3. **Fuzzy match** — when nothing matches exactly, return the closest known
   instruments as *suggestions* so the UI can offer "did you mean …?".

Nothing here raises on bad input; callers inspect :class:`ResolveResult.ok`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import get_close_matches
from typing import Dict, List, Optional, Tuple

from config.settings import INSTRUMENT_REGISTRY, InstrumentSpec
from data import instrument_master
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of resolving one free-text query.

    Attributes:
        ok: ``True`` when the query was resolved to a single instrument.
        query: The original, untouched user input.
        ticker: Canonical ticker (e.g. ``"RELIANCE.NS"``) when ``ok``.
        instrument_key: Upstox instrument key when ``ok``.
        display_name: Human-readable name when ``ok``.
        asset_type: ``"equity"`` or ``"index"`` when ``ok``.
        match_kind: How the match was made — ``"exact"``, ``"normalised"`` or
            ``""`` when unresolved.
        suggestions: Ordered list of ``(ticker, display_name)`` near-matches,
            populated when ``ok`` is ``False`` (and sometimes alongside a
            low-confidence match) so the UI can prompt the user.
        message: Human-readable explanation, suitable for showing in the UI.
    """

    ok: bool
    query: str
    ticker: Optional[str] = None
    instrument_key: Optional[str] = None
    display_name: Optional[str] = None
    asset_type: Optional[str] = None
    match_kind: str = ""
    suggestions: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    message: str = ""


# ── Normalisation ────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    """Collapse a string to a comparison key: uppercase alphanumerics only.

    ``"Nifty 50"`` → ``"NIFTY50"``; ``"hdfc-bank"`` → ``"HDFCBANK"``;
    ``"RELIANCE.NS"`` → ``"RELIANCENS"``. This is what makes matching robust to
    spacing, case, and punctuation differences.
    """
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _bare_symbol(ticker: str) -> str:
    """Return an equity ticker without its exchange suffix (``RELIANCE.NS`` → ``RELIANCE``)."""
    return ticker.split(".", 1)[0]


# ── Lookup-table construction (built once, lazily) ───────────────────────────

# Maps a normalised key → canonical ticker. Multiple keys (ticker, bare symbol,
# display name, each alias) point at the same ticker.
_NORM_INDEX: Dict[str, str] = {}
# Display strings used as the fuzzy-match corpus, mapped back to their ticker.
_FUZZY_CORPUS: Dict[str, str] = {}
_BY_TICKER: Dict[str, InstrumentSpec] = {}
_BUILT = False


def _register(key: str, ticker: str) -> None:
    norm = _norm(key)
    if norm and norm not in _NORM_INDEX:
        _NORM_INDEX[norm] = ticker


def _build_tables() -> None:
    """Populate the lookup tables from the instrument registry (idempotent)."""
    global _BUILT
    if _BUILT:
        return
    for spec in INSTRUMENT_REGISTRY:
        _BY_TICKER[spec.ticker] = spec
        _register(spec.ticker, spec.ticker)
        _register(_bare_symbol(spec.ticker), spec.ticker)
        _register(spec.name, spec.ticker)
        for alias in spec.aliases:
            _register(alias, spec.ticker)
        # Fuzzy corpus uses readable forms so suggestions feel natural.
        _FUZZY_CORPUS[spec.name.upper()] = spec.ticker
        _FUZZY_CORPUS[_bare_symbol(spec.ticker).upper()] = spec.ticker
    _BUILT = True
    logger.debug("symbol_resolver: indexed %d instruments", len(_BY_TICKER))


def _result_for(spec: InstrumentSpec, query: str, match_kind: str) -> ResolveResult:
    # Prefer the master's authoritative key so a stale hand-typed key in the
    # registry can never reach the provider (e.g. after an ISIN change).
    key = instrument_master.get_key(spec.ticker) or spec.instrument_key
    return ResolveResult(
        ok=True,
        query=query,
        ticker=spec.ticker,
        instrument_key=key,
        display_name=spec.name,
        asset_type=spec.asset_type,
        match_kind=match_kind,
        message=f"{spec.name} ({spec.ticker})",
    )


def _result_from_record(rec, query: str, match_kind: str) -> ResolveResult:
    """Build a result from an instrument-master :class:`InstrumentRecord`."""
    return ResolveResult(
        ok=True,
        query=query,
        ticker=rec.ticker,
        instrument_key=rec.instrument_key,
        display_name=rec.name,
        asset_type=rec.asset_type,
        match_kind=match_kind,
        message=f"{rec.name} ({rec.ticker})",
    )


def _suggest(norm_query: str, limit: int) -> Tuple[Tuple[str, str], ...]:
    """Return up to *limit* ``(ticker, name)`` fuzzy near-matches for a query."""
    corpus_keys = list(_FUZZY_CORPUS.keys())
    matches = get_close_matches(norm_query, corpus_keys, n=limit * 2, cutoff=0.5)
    seen: List[str] = []
    out: List[Tuple[str, str]] = []
    for m in matches:
        ticker = _FUZZY_CORPUS[m]
        if ticker in seen:
            continue
        seen.append(ticker)
        out.append((ticker, _BY_TICKER[ticker].name))
        if len(out) >= limit:
            break
    return tuple(out)


def _combined_suggestions(
    norm_query: str, collapsed: str, limit: int
) -> Tuple[Tuple[str, str], ...]:
    """Merge curated-registry fuzzy hits with full-universe fuzzy hits.

    Curated instruments (watchlist + indices) come first so familiar names win,
    then the broader Upstox universe fills the remainder.
    """
    out: List[Tuple[str, str]] = []
    seen: set = set()
    for ticker, name in _suggest(norm_query, limit):
        if ticker not in seen:
            out.append((ticker, name))
            seen.add(ticker)
    for rec in instrument_master.search(collapsed, limit):
        if rec.ticker not in seen:
            out.append((rec.ticker, rec.name))
            seen.add(rec.ticker)
        if len(out) >= limit:
            break
    return tuple(out[:limit])


def resolve(query: str, *, suggestion_limit: int = 5) -> ResolveResult:
    """Transform free-text *query* into a canonical instrument.

    Args:
        query: Raw user input, e.g. ``"nifty 50"``, ``"reliance"``,
            ``"HDFC Bank"``. Leading/trailing and internal extra whitespace are
            ignored; matching is case- and punctuation-insensitive.
        suggestion_limit: Maximum number of "did you mean" suggestions to
            return when the query cannot be resolved exactly.

    Returns:
        A :class:`ResolveResult`. When ``ok`` is ``True`` the canonical
        ``ticker``/``instrument_key`` are populated; otherwise ``suggestions``
        offers the closest known instruments and ``message`` explains why.
    """
    _build_tables()

    raw = (query or "").strip()
    if not raw:
        return ResolveResult(
            ok=False, query=query or "",
            message="Type a stock or index — e.g. RELIANCE, Nifty 50, HDFC Bank.",
        )

    collapsed = " ".join(raw.split())

    # 1. Exact canonical ticker (preserves case-insensitive direct hits).
    for ticker, spec in _BY_TICKER.items():
        if collapsed.upper() == ticker.upper():
            return _result_for(spec, query, "exact")

    # 2. Normalised exact match against curated tickers, symbols, names, aliases.
    norm_query = _norm(collapsed)
    ticker = _NORM_INDEX.get(norm_query)
    if ticker:
        return _result_for(_BY_TICKER[ticker], query, "normalised")

    # 3. Exact match against the full Upstox universe (any listed stock/index).
    rec = instrument_master.lookup(collapsed)
    if rec is not None:
        return _result_from_record(rec, query, "normalised")

    # 4. No exact match — autocorrect: offer the closest instruments as
    #    suggestions, drawing from both the curated set and the full universe.
    suggestions = _combined_suggestions(norm_query, collapsed, suggestion_limit)
    if suggestions:
        names = ", ".join(name for _, name in suggestions)
        message = f"No exact match for '{collapsed}'. Did you mean: {names}?"
    else:
        message = (
            f"'{collapsed}' isn't a listed NSE/BSE instrument we can find. "
            "Check the spelling, or try the exchange symbol (e.g. RELIANCE)."
        )
    logger.info("symbol_resolver: unresolved query=%r suggestions=%s", collapsed,
                [t for t, _ in suggestions])
    return ResolveResult(
        ok=False, query=query, suggestions=suggestions, message=message,
    )


def all_instruments() -> List[InstrumentSpec]:
    """Return every known instrument (registry order). Handy for UI listings."""
    _build_tables()
    return list(INSTRUMENT_REGISTRY)
