"""FMCG-universe routing: the single rule that decides what is an "FMCG stock".

An instrument is routed to the FMCG module **if and only if** its bare symbol
appears in ``fmcg/fundamentals_cache.csv`` (the FMCG universe). The generic
membership test and ticker -> cache-symbol mapping live in
:mod:`sectors.routing`; this module binds them to the FMCG universe.

It is deliberately tiny and side-effect free: no Streamlit, no network, no
signal or visualisation logic. The feature-flag gate (:data:`config.settings.
FMCG_MODULE_ENABLED`) lives at the dispatch sites, not here — this module
answers only "is this symbol an FMCG stock?", regardless of whether the module
is on.
"""

from __future__ import annotations

from fmcg.data_sources import fmcg_universe
from sectors.routing import bare_symbol, is_in_universe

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
    return is_in_universe(ticker, fmcg_universe())
