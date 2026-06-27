"""Tests for the instrument master and its integration with the resolver.

Network is disabled suite-wide (see conftest); these tests inject a small fake
universe so they are deterministic and offline. They cover the things the user
hit: searching an arbitrary stock not in the curated registry, and getting the
authoritative key for a ticker (so stale hand-typed keys can't reach the API).
"""

from __future__ import annotations

import pytest

from data import instrument_master as im
from data.instrument_master import InstrumentRecord
from data.symbol_resolver import resolve


@pytest.fixture
def fake_universe():
    records = [
        InstrumentRecord("RELIANCE.NS", "RELIANCE", "Reliance Industries",
                         "NSE_EQ|INE002A01018", "NSE", "equity"),
        InstrumentRecord("BAJFINANCE.NS", "BAJFINANCE", "Bajaj Finance",
                         "NSE_EQ|INE296A01032", "NSE", "equity"),
        InstrumentRecord("CIANAGRO.BO", "CIANAGRO", "Cian Agro Ind & Infra Ltd",
                         "BSE_EQ|INE052V01019", "BSE", "equity"),
        InstrumentRecord("TATAMOTORS.NS", "TATAMOTORS", "Tata Motors",
                         "NSE_EQ|INE155A01022", "NSE", "equity"),
    ]
    im.set_records_for_testing(records)
    yield records
    im.set_records_for_testing([])  # reset


def test_master_exact_symbol_lookup(fake_universe) -> None:
    rec = im.lookup("cianagro")
    assert rec is not None
    assert rec.ticker == "CIANAGRO.BO"
    assert rec.instrument_key == "BSE_EQ|INE052V01019"


def test_master_fuzzy_search(fake_universe) -> None:
    hits = im.search("tata motor", limit=3)
    assert any(r.ticker == "TATAMOTORS.NS" for r in hits)


def test_resolver_finds_universe_stock_not_in_registry(fake_universe) -> None:
    """The exact case the user typed: a BSE stock outside the curated list."""
    res = resolve("cian agro")
    assert res.ok, res.message
    assert res.ticker == "CIANAGRO.BO"
    assert res.instrument_key == "BSE_EQ|INE052V01019"
    assert res.asset_type == "equity"


def test_resolver_prefers_master_key_over_stale_registry(fake_universe) -> None:
    """A registry ticker resolves to the master's authoritative key."""
    res = resolve("bajaj finance")  # alias -> BAJFINANCE.NS (curated)
    assert res.ok
    assert res.ticker == "BAJFINANCE.NS"
    assert res.instrument_key == "NSE_EQ|INE296A01032"  # corrected key


def test_unknown_still_suggests_or_messages(fake_universe) -> None:
    res = resolve("relianse")  # typo
    assert not res.ok
    assert res.suggestions  # at least one near match offered
