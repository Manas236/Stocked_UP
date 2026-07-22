"""Tests for the flag-gated FMCG dispatch (mirrors test_banking_dispatch.py).

Two call sites route FMCG stocks to the FMCG module: ``ui.home._glance_signal``
(home board) and ``app._detail_signal`` (detail view). These tests lock down:

* Flag OFF -> both sites reproduce the technical result byte-for-byte, for an
  FMCG stock and a non-FMCG stock (regression lock).
* Flag ON  -> an FMCG stock routes through the FMCG module at BOTH sites and
  the two signals are equal (coherence); a non-FMCG stock still uses the base
  engine; a BANK still routes to banking, not FMCG (disjoint universes).
* An FMCG-path exception at either site degrades to the technical signal and
  never raises.
* Routing: the FMCG universe is exactly the fundamentals-cache symbols.

All offline: token is ``""`` so the market sources degrade with no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import app as appmod
import ui.home as home
from config.settings import get_timeframe_profile, profile_for
from fmcg.routing import is_fmcg_symbol
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine

_PROFILE = get_timeframe_profile("short")
_FMCG = "HINDUNILVR.NS"      # in fmcg/fundamentals_cache.csv -> FMCG universe
_NONFMCG = "RELIANCE.NS"     # Energy, no sector module (pure technical control)
_BANK = "HDFCBANK.NS"        # banking universe, must NOT route to FMCG


@pytest.fixture()
def df() -> pd.DataFrame:
    rng = np.random.default_rng(seed=7)
    close = 500.0 + np.cumsum(rng.normal(0.5, 8, 200))
    return pd.DataFrame(
        {"open": close, "high": close + 6, "low": close - 6, "close": close,
         "volume": rng.integers(50_000, 800_000, 200).astype(float)},
        index=pd.date_range("2023-01-01", periods=200, freq="D"),
    )


def _routed_to_fmcg(result: RecommendationResult) -> bool:
    """An FMCG result carries the overlay audit-trail summary in its reasons."""
    return any("FMCG overlays" in r for r in result.reasons)


def _enable(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    """Set the flag at BOTH dispatch sites (each imported its own copy)."""
    monkeypatch.setattr(home, "FMCG_MODULE_ENABLED", on)
    monkeypatch.setattr(appmod, "FMCG_MODULE_ENABLED", on)


# ── Routing rule ──────────────────────────────────────────────────────────────

def test_universe_membership_is_the_routing_rule() -> None:
    assert is_fmcg_symbol(_FMCG)
    assert is_fmcg_symbol("itc.ns")          # case/suffix-insensitive
    assert is_fmcg_symbol("MARICO")          # bare symbol accepted
    assert not is_fmcg_symbol(_NONFMCG)
    assert not is_fmcg_symbol(_BANK)         # disjoint from the banking universe
    assert not is_fmcg_symbol("NIFTY FMCG")  # the index itself is not routed
    assert not is_fmcg_symbol("")


# ── Flag OFF: byte-for-byte technical (regression lock) ──────────────────────

@pytest.mark.parametrize("ticker", [_FMCG, _NONFMCG])
def test_flag_off_glance_matches_technical(df: pd.DataFrame, monkeypatch, ticker: str) -> None:
    _enable(monkeypatch, False)
    prof = profile_for(ticker, _PROFILE)
    got = home._glance_signal(df, ticker, prof, "")
    exp = TechnicalEngine().generate(df, ticker, prof)
    assert got.signal == exp.signal
    assert got.confidence == pytest.approx(exp.confidence)
    assert got.reasons == exp.reasons  # identical, incl. no FMCG lines
    assert not _routed_to_fmcg(got)


@pytest.mark.parametrize("ticker", [_FMCG, _NONFMCG])
def test_flag_off_detail_matches_technical(df: pd.DataFrame, monkeypatch, ticker: str) -> None:
    _enable(monkeypatch, False)
    engine = TechnicalEngine()
    prof = profile_for(ticker, _PROFILE)
    got = appmod._detail_signal(engine, df, ticker, prof, "")
    exp = engine.generate(df, ticker, prof)
    assert got.signal == exp.signal
    assert got.confidence == pytest.approx(exp.confidence)
    assert got.reasons == exp.reasons


# ── Flag ON: FMCG routes to the module at both sites, coherently ─────────────

def test_flag_on_fmcg_routes_to_module_and_is_coherent(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)
    prof = profile_for(_FMCG, _PROFILE)
    glance = home._glance_signal(df, _FMCG, prof, "")
    detail = appmod._detail_signal(TechnicalEngine(), df, _FMCG, prof, "")

    assert _routed_to_fmcg(glance) and _routed_to_fmcg(detail)  # both used FMCG
    assert glance.signal == detail.signal                        # coherence
    assert glance.confidence == pytest.approx(detail.confidence)


def test_flag_on_nonfmcg_uses_base_engine_both_sites(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)
    prof = profile_for(_NONFMCG, _PROFILE)
    glance = home._glance_signal(df, _NONFMCG, prof, "")
    detail = appmod._detail_signal(TechnicalEngine(), df, _NONFMCG, prof, "")
    exp = TechnicalEngine().generate(df, _NONFMCG, prof)

    assert not _routed_to_fmcg(glance) and not _routed_to_fmcg(detail)
    assert glance.signal == exp.signal == detail.signal


def test_flag_on_bank_still_routes_to_banking_not_fmcg(df: pd.DataFrame, monkeypatch) -> None:
    """The sector universes are disjoint: a bank never picks up FMCG overlays."""
    _enable(monkeypatch, True)
    prof = profile_for(_BANK, _PROFILE)
    glance = home._glance_signal(df, _BANK, prof, "")
    assert not _routed_to_fmcg(glance)
    assert any("Banking overlays" in r for r in glance.reasons)


# ── FMCG failure degrades to the technical signal (never raises) ─────────────

def test_fmcg_failure_falls_back_to_technical(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)

    def _boom(*args, **kwargs):
        raise RuntimeError("fmcg blew up")

    monkeypatch.setattr(home, "fmcg_signal_for", _boom)
    monkeypatch.setattr(appmod, "fmcg_signal_for", _boom)

    prof = profile_for(_FMCG, _PROFILE)
    exp = TechnicalEngine().generate(df, _FMCG, prof)

    glance = home._glance_signal(df, _FMCG, prof, "")   # must not raise
    detail = appmod._detail_signal(TechnicalEngine(), df, _FMCG, prof, "")
    assert glance.signal == exp.signal and not _routed_to_fmcg(glance)
    assert detail.signal == exp.signal and not _routed_to_fmcg(detail)
