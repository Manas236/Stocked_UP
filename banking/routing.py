"""Banking-universe routing: the single rule that decides what is a "bank".

An instrument is routed to the banking module **if and only if** its bare
symbol appears in ``banking/fundamentals_cache.csv`` (the banking universe). The
generic membership test and the suffix-stripping (:func:`bare_symbol`) live in
:mod:`sectors.routing`; this module binds them to the banking universe.

It is deliberately tiny and side-effect free: no Streamlit, no network, no
signal or visualisation logic. The feature-flag gate (:data:`config.settings.
BANKING_MODULE_ENABLED`) lives at the dispatch sites, not here — this module
answers only "is this symbol a bank?", regardless of whether the module is on.
"""

from __future__ import annotations

from banking.data_sources import banking_universe
from sectors.routing import bare_symbol, is_in_universe

__all__ = ["bare_symbol", "is_banking_symbol"]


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
    return is_in_universe(ticker, banking_universe())
