"""Sector-agnostic routing primitives.

The ticker -> cache-symbol mapping (:func:`bare_symbol`) and the universe
membership test (:func:`is_in_universe`) are identical across sectors, so they
live here. Each sector's ``routing`` module is a one-line specialisation binding
its own universe.

Deliberately tiny and side-effect free: no Streamlit, no network, no signal or
visualisation logic. The feature-flag gate lives at the dispatch sites, not here.
"""

from __future__ import annotations

from typing import AbstractSet


def bare_symbol(ticker: str) -> str:
    """Map an app ticker to its bare upper-case symbol.

    ``"HDFCBANK.NS"`` -> ``"HDFCBANK"``; ``"tcs.bo"`` -> ``"TCS"``. An empty or
    ``None`` input yields ``""``.
    """
    return (ticker or "").split(".", 1)[0].strip().upper()


def is_in_universe(ticker: str, universe: AbstractSet[str]) -> bool:
    """Return ``True`` when *ticker*'s bare symbol is in *universe*.

    Membership is exact: unknown tickers, indices, and any symbol absent from the
    universe all return ``False``. A sector's ``is_<sector>_symbol`` is just this
    with the sector's fundamentals-cache universe passed in.
    """
    if not ticker:
        return False
    return bare_symbol(ticker) in universe
