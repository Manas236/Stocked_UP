"""Tests for the flag-gated IT dispatch (mirrors test_fmcg_dispatch.py).

Two call sites route IT stocks to the IT module: ``ui.home._glance_signal``
(home board) and ``app._detail_signal`` (detail view). These tests lock down:

* Flag OFF -> both sites reproduce the technical result byte-for-byte (regression
  lock), for an IT stock and a non-IT stock.
* Flag ON  -> an IT stock routes through the IT module at BOTH sites and the two
  signals are equal (coherence); a non-IT stock still uses the base engine; a
  BANK still routes to banking and an FMCG stock to FMCG, never to IT (disjoint
  universes).
* An IT-path exception at either site degrades to the technical signal, never
  raises.
* Routing: the IT universe is exactly the fundamentals-cache symbols.

All offline: token is ``""`` so the market sources degrade with no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import app as appmod
import ui.home as home
from config.settings import get_timeframe_profile, profile_for
from it.routing import is_it_symbol
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine

_PROFILE = get_timeframe_profile("short")
_IT = "TCS.NS"              # in it/fundamentals_cache.csv -> IT universe
_NONIT = "RELIANCE.NS"      # Energy, no sector module
_BANK = "HDFCBANK.NS"       # banking universe, must NOT route to IT
_FMCG = "HINDUNILVR.NS"     # FMCG universe, must NOT route to IT


@pytest.fixture()
def df() -> pd.DataFrame:
    rng = np.random.default_rng(seed=7)
    close = 500.0 + np.cumsum(rng.normal(0.5, 8, 200))
    return pd.DataFrame(
        {"open": close, "high": close + 6, "low": close - 6, "close": close,
         "volume": rng.integers(50_000, 800_000, 200).astype(float)},
        index=pd.date_range("2023-01-01", periods=200, freq="D"),
    )


def _routed_to_it(result: RecommendationResult) -> bool:
    """An IT result carries the overlay audit-trail summary in its reasons."""
    return any("IT overlays" in r for r in result.reasons)


def _enable(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    """Set the flag at BOTH dispatch sites (each imported its own copy)."""
    monkeypatch.setattr(home, "IT_MODULE_ENABLED", on)
    monkeypatch.setattr(appmod, "IT_MODULE_ENABLED", on)


# ── Routing rule ──────────────────────────────────────────────────────────────

def test_universe_membership_is_the_routing_rule() -> None:
    assert is_it_symbol(_IT)
    assert is_it_symbol("infy.ns")          # case/suffix-insensitive
    assert is_it_symbol("WIPRO")            # bare symbol accepted
    assert is_it_symbol("LTIM")
    assert not is_it_symbol(_NONIT)
    assert not is_it_symbol(_BANK)          # disjoint from the banking universe
    assert not is_it_symbol(_FMCG)          # disjoint from the FMCG universe
    assert not is_it_symbol("NIFTY IT")     # the index itself is not routed
    assert not is_it_symbol("")


# ── Flag OFF: byte-for-byte technical (regression lock) ──────────────────────

@pytest.mark.parametrize("ticker", [_IT, _NONIT])
def test_flag_off_glance_matches_technical(df: pd.DataFrame, monkeypatch, ticker: str) -> None:
    _enable(monkeypatch, False)
    prof = profile_for(ticker, _PROFILE)
    got = home._glance_signal(df, ticker, prof, "")
    exp = TechnicalEngine().generate(df, ticker, prof)
    assert got.signal == exp.signal
    assert got.confidence == pytest.approx(exp.confidence)
    assert got.reasons == exp.reasons  # identical, incl. no IT lines
    assert not _routed_to_it(got)


@pytest.mark.parametrize("ticker", [_IT, _NONIT])
def test_flag_off_detail_matches_technical(df: pd.DataFrame, monkeypatch, ticker: str) -> None:
    _enable(monkeypatch, False)
    engine = TechnicalEngine()
    prof = profile_for(ticker, _PROFILE)
    got = appmod._detail_signal(engine, df, ticker, prof, "")
    exp = engine.generate(df, ticker, prof)
    assert got.signal == exp.signal
    assert got.confidence == pytest.approx(exp.confidence)
    assert got.reasons == exp.reasons


# ── Flag ON: IT routes to the module at both sites, coherently ───────────────

def test_flag_on_it_routes_to_module_and_is_coherent(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)
    prof = profile_for(_IT, _PROFILE)
    glance = home._glance_signal(df, _IT, prof, "")
    detail = appmod._detail_signal(TechnicalEngine(), df, _IT, prof, "")

    assert _routed_to_it(glance) and _routed_to_it(detail)  # both used IT
    assert glance.signal == detail.signal                    # coherence
    assert glance.confidence == pytest.approx(detail.confidence)


def test_flag_on_nonit_uses_base_engine_both_sites(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)
    prof = profile_for(_NONIT, _PROFILE)
    glance = home._glance_signal(df, _NONIT, prof, "")
    detail = appmod._detail_signal(TechnicalEngine(), df, _NONIT, prof, "")
    exp = TechnicalEngine().generate(df, _NONIT, prof)

    assert not _routed_to_it(glance) and not _routed_to_it(detail)
    assert glance.signal == exp.signal == detail.signal


def test_flag_on_bank_and_fmcg_never_route_to_it(df: pd.DataFrame, monkeypatch) -> None:
    """The sector universes are disjoint: a bank / FMCG stock never picks up IT."""
    _enable(monkeypatch, True)
    bank = home._glance_signal(df, _BANK, profile_for(_BANK, _PROFILE), "")
    fmcg = home._glance_signal(df, _FMCG, profile_for(_FMCG, _PROFILE), "")
    assert not _routed_to_it(bank)
    assert not _routed_to_it(fmcg)
    assert any("Banking overlays" in r for r in bank.reasons)
    assert any("FMCG overlays" in r for r in fmcg.reasons)


# ── IT failure degrades to the technical signal (never raises) ───────────────

def test_it_failure_falls_back_to_technical(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)

    def _boom(*args, **kwargs):
        raise RuntimeError("it blew up")

    monkeypatch.setattr(home, "it_signal_for", _boom)
    monkeypatch.setattr(appmod, "it_signal_for", _boom)

    prof = profile_for(_IT, _PROFILE)
    exp = TechnicalEngine().generate(df, _IT, prof)

    glance = home._glance_signal(df, _IT, prof, "")   # must not raise
    detail = appmod._detail_signal(TechnicalEngine(), df, _IT, prof, "")
    assert glance.signal == exp.signal and not _routed_to_it(glance)
    assert detail.signal == exp.signal and not _routed_to_it(detail)
