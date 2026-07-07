"""Banking-universe routing: the single rule that decides what is a "bank".

An instrument is routed to the banking module **if and only if** its bare
symbol appears in ``banking/fundamentals_cache.csv`` (the banking universe). This
module owns that membership test and the suffix-stripping that maps an app
ticker (``"HDFCBANK.NS"``) to a cache symbol (``"HDFCBANK"``).

It is deliberately tiny and side-effect free: no Streamlit, no network, no
signal or visualisation logic. The feature-flag gate (:data:`config.settings.
BANKING_MODULE_ENABLED`) lives at the dispatch sites, not here — this module
answers only "is this symbol a bank?", regardless of whether the module is on.
"""

from __future__ import annotations

from banking.data_sources import banking_universe


def bare_symbol(ticker: str) -> str:
    """Map an app ticker to its bare upper-case symbol.

    ``"HDFCBANK.NS"`` → ``"HDFCBANK"``; ``"sbin.bo"`` → ``"SBIN"``. An empty or
    ``None`` input yields ``""``.
    """
    return (ticker or "").split(".", 1)[0].strip().upper()


def is_banking_symbol(ticker: str) -> bool:
    """Return ``True`` when *ticker* belongs to the banking universe.

    Membership is exact: the bare symbol must be present in the fundamentals
    cache. Unknown tickers, indices, and any symbol absent from the cache all
    return ``False``.

    Args:
        ticker: App ticker such as ``"HDFCBANK.NS"`` or a bare ``"HDFCBANK"``.

    Returns:
        ``True`` if the instrument should be handled by the banking module.
    """
    if not ticker:
        return False
    return bare_symbol(ticker) in banking_universe()
