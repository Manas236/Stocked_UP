"""IT-universe routing: the single rule that decides what is an "IT stock".

An instrument is routed to the IT module **if and only if** its bare symbol
appears in ``it/fundamentals_cache.csv`` (the IT universe). The generic
membership test and ticker -> cache-symbol mapping live in :mod:`sectors.routing`;
this module binds them to the IT universe.

It is deliberately tiny and side-effect free: no Streamlit, no network, no signal
or visualisation logic. The feature-flag gate (:data:`config.settings.
IT_MODULE_ENABLED`) lives at the dispatch sites, not here - this module answers
only "is this symbol an IT stock?", regardless of whether the module is on.
"""

from __future__ import annotations

from it.data_sources import it_universe
from sectors.routing import bare_symbol, is_in_universe

__all__ = ["bare_symbol", "is_it_symbol"]


def is_it_symbol(ticker: str) -> bool:
    """Return ``True`` when *ticker* belongs to the IT universe.

    Membership is exact: the bare symbol must be present in the fundamentals
    cache. Unknown tickers, indices, and any symbol absent from the cache all
    return ``False``.

    Args:
        ticker: App ticker such as ``"TCS.NS"`` or a bare ``"INFY"``.

    Returns:
        ``True`` if the instrument should be handled by the IT module.
    """
    return is_in_universe(ticker, it_universe())
