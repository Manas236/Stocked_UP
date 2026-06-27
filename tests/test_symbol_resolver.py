"""Tests for the input preprocessor / query transformer (symbol_resolver).

These are pure-Python (no Streamlit, no network): they verify that messy
free-text input is transformed into the correct canonical ticker and Upstox
instrument key, that indices are supported, and that unresolved input yields
helpful "did you mean" suggestions rather than raising.
"""

from __future__ import annotations

import pytest

from config.settings import settings
from data.symbol_resolver import resolve


# ── Indices: the original "Nifty 50" failure ────────────────────────────────


@pytest.mark.parametrize(
    "query",
    ["Nifty 50", "nifty", "nifty50", "NIFTY-50", "  nifty   50 ", "cnx nifty"],
)
def test_nifty_variants_resolve_to_index(query) -> None:
    res = resolve(query)
    assert res.ok, res.message
    assert res.ticker == "NIFTY 50"
    assert res.instrument_key == "NSE_INDEX|Nifty 50"
    assert res.asset_type == "index"


def test_bank_nifty_alias() -> None:
    res = resolve("bank nifty")
    assert res.ok
    assert res.ticker == "BANKNIFTY"
    assert res.instrument_key == "NSE_INDEX|Nifty Bank"


# ── Equities: bare symbol, name, and exact ticker ───────────────────────────


@pytest.mark.parametrize(
    "query,ticker",
    [
        ("reliance", "RELIANCE.NS"),
        ("Reliance", "RELIANCE.NS"),
        ("RELIANCE.NS", "RELIANCE.NS"),
        ("hdfc bank", "HDFCBANK.NS"),
        ("hul", "HINDUNILVR.NS"),
        ("tata consultancy", "TCS.NS"),
        ("sbi", "SBIN.NS"),
    ],
)
def test_equity_aliases_resolve(query, ticker) -> None:
    res = resolve(query)
    assert res.ok, res.message
    assert res.ticker == ticker
    # Every resolved ticker must be fetchable by the provider.
    assert res.instrument_key == settings.UPSTOX_INSTRUMENT_KEYS[ticker]


def test_exact_ticker_match_kind() -> None:
    assert resolve("RELIANCE.NS").match_kind == "exact"
    assert resolve("reliance").match_kind == "normalised"


# ── Unresolved input: suggestions, no exceptions ────────────────────────────


def test_typo_yields_suggestions() -> None:
    res = resolve("relianse")
    assert not res.ok
    assert ("RELIANCE.NS", "Reliance Industries") in res.suggestions
    assert "did you mean" in res.message.lower()


def test_empty_input_is_not_ok_and_does_not_raise() -> None:
    res = resolve("   ")
    assert not res.ok
    assert res.ticker is None
    assert res.message


def test_complete_garbage_has_message_but_no_match() -> None:
    res = resolve("zzqwxyt")
    assert not res.ok
    assert res.ticker is None


# ── Every resolvable ticker is actually fetchable ───────────────────────────


def test_all_registry_tickers_have_instrument_keys() -> None:
    """Resolving any canonical ticker must map to a configured instrument key."""
    for ticker in settings.UPSTOX_INSTRUMENT_KEYS:
        res = resolve(ticker)
        assert res.ok
        assert res.instrument_key == settings.UPSTOX_INSTRUMENT_KEYS[ticker]
