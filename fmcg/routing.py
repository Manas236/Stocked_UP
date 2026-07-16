"""FMCG-universe routing: the single rule that decides what is an "FMCG stock".

An instrument is routed to the FMCG module **if and only if** its bare symbol
appears in ``fmcg/fundamentals_cache.csv`` (the FMCG universe). This module
owns that membership test; the ticker → cache-symbol mapping is the shared
:func:`banking.routing.bare_symbol` (reused, not copied).

It is deliberately tiny and side-effect free: no Streamlit, no network, no
signal or visualisation logic. The feature-flag gate (:data:`config.settings.
FMCG_MODULE_ENABLED`) lives at the dispatch sites, not here — this module
answers only "is this symbol an FMCG stock?", regardless of whether the module
is on.
"""

from __future__ import annotations

from banking.routing import bare_symbol
from fmcg.data_sources import fmcg_universe

__all__ = ["bare_symbol", "is_fmcg_symbol"]


def is_fmcg_symbol(ticker: str) -> bool:
    """Return ``True`` when *ticker* belongs to the FMCG universe.

    Membership is exact: the bare symbol must be present in the fundamentals
    cache. Unknown tickers, indices, and any symbol absent from the cache all
    return ``False``.

    Args:
        ticker: App ticker such as ``"HINDUNILVR.NS"`` or a bare ``"ITC"``.

    Returns:
        ``True`` if the instrument should be handled by the FMCG module.
    """
    if not ticker:
        return False
    return bare_symbol(ticker) in fmcg_universe()
