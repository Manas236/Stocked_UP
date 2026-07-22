"""Pytest tests for sector grouping and per-sector profile overrides.

Covers the ``profile_for`` resolver and ``equities_by_sector`` grouping added
for the sector-division feature. No network calls — pure config logic.
"""

from __future__ import annotations

from dataclasses import fields

import pytest

import config.settings as cfg
from config.settings import (
    INSTRUMENT_REGISTRY,
    SECTOR_ORDER,
    equities_by_sector,
    get_timeframe_profile,
    profile_for,
)

# Representative tickers (stable regardless of the live override set).
_IT_TICKER = "TCS.NS"          # sector = "IT"
_INDEX_TICKER = "NIFTY 50"     # sector = None
_OFF_REGISTRY = "TATAMOTORS.NS"  # not in the registry at all


# ── (a) Tagged stock → override applied, other fields untouched ──────────────


def test_override_applied_and_others_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "SECTOR_PARAMETER_OVERRIDES", {"IT": {"rsi_period": 21}})
    base = get_timeframe_profile("short")
    eff = profile_for(_IT_TICKER, base)

    assert eff.rsi_period == 21          # override reflected
    assert eff is not base               # a copy was made
    for f in fields(eff):
        if f.name != "rsi_period":
            assert getattr(eff, f.name) == getattr(base, f.name)


# ── (b) Untagged / off-registry → base profile, SAME identity ────────────────


def test_untagged_returns_base_identity() -> None:
    base = get_timeframe_profile("short")
    # Index (sector None) and a ticker outside the registry both fall through.
    assert profile_for(_INDEX_TICKER, base) is base
    assert profile_for(_OFF_REGISTRY, base) is base


def test_tagged_without_override_returns_base_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # IT is tagged but has no override here → base profile, same identity.
    monkeypatch.setattr(cfg, "SECTOR_PARAMETER_OVERRIDES", {"Banking": {"hold_confidence": 0.5}})
    base = get_timeframe_profile("short")
    assert profile_for(_IT_TICKER, base) is base


# ── (c) min_bars guard fires when an override widens the long SMA ────────────


def test_min_bars_guard_bumps_when_sma_long_widens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = get_timeframe_profile("short")  # sma_long=50, min_bars=50
    monkeypatch.setattr(cfg, "SECTOR_PARAMETER_OVERRIDES", {"IT": {"sma_long": 60}})
    eff = profile_for(_IT_TICKER, base)

    assert eff.sma_long == 60
    assert eff.min_bars == 60  # bumped from base 50 to keep min_bars >= sma_long


# ── (d) Invalid override fails loud ──────────────────────────────────────────


def test_inverted_sma_crossover_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    base = get_timeframe_profile("short")  # sma_short=20, sma_long=50
    monkeypatch.setattr(cfg, "SECTOR_PARAMETER_OVERRIDES", {"IT": {"sma_short": 60}})
    with pytest.raises(ValueError):
        profile_for(_IT_TICKER, base)


def test_inverted_ema_crossover_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    base = get_timeframe_profile("short")  # ema_short=12, ema_long=26
    monkeypatch.setattr(cfg, "SECTOR_PARAMETER_OVERRIDES", {"IT": {"ema_short": 30}})
    with pytest.raises(ValueError):
        profile_for(_IT_TICKER, base)


def test_unknown_field_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "SECTOR_PARAMETER_OVERRIDES", {"IT": {"not_a_field": 1}})
    with pytest.raises(ValueError):
        profile_for(_IT_TICKER, get_timeframe_profile("short"))


def test_data_window_override_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # period/interval are off-limits — the fetch must stay per-timeframe.
    monkeypatch.setattr(cfg, "SECTOR_PARAMETER_OVERRIDES", {"IT": {"interval": "1d"}})
    with pytest.raises(ValueError):
        profile_for(_IT_TICKER, get_timeframe_profile("short"))


# ── (e) Grouping is correct and ordered ──────────────────────────────────────


def test_equities_by_sector_grouping_and_order() -> None:
    groups = equities_by_sector()

    # Correct membership.
    assert set(groups["IT"]) == {"TCS.NS", "INFY.NS", "WIPRO.NS",
                                 "HCLTECH.NS", "TECHM.NS", "LTIM.NS"}
    assert {"HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"} <= set(groups["Banking"])

    # Stable order: known sectors appear in SECTOR_ORDER order.
    keys = list(groups.keys())
    expected = [s for s in SECTOR_ORDER if s in keys]
    assert keys == expected  # registry only uses SECTOR_ORDER sectors

    # Indices never leak into the equity groups; all equities are accounted for.
    flat = [t for tickers in groups.values() for t in tickers]
    assert _INDEX_TICKER not in flat
    equity_count = len([s for s in INSTRUMENT_REGISTRY if s.asset_type == "equity"])
    assert len(flat) == equity_count
