"""Tests for the Step-4 flag-gated banking dispatch.

Two call sites route banks to the banking module: ``ui.home._glance_signal``
(home board) and ``app._detail_signal`` (detail view). These tests lock down:

* Flag OFF -> both sites reproduce today's technical result byte-for-byte, for
  a bank and a non-bank (regression lock).
* Flag ON  -> a bank routes through banking at BOTH sites and the two signals
  are equal (coherence); a non-bank still uses the base engine.
* A banking-path exception at either site degrades to the technical signal and
  never raises.
* ``_snapshot`` delegates the signal to ``_glance_signal`` (wiring), offline.

All offline: token is ``""`` so banking's market sources degrade with no
network, and the seed fundamentals are unverified (overlays skip) - so a banking
result for a bank equals its base technical call but still carries the banking
overlay audit trail in ``reasons`` (used here to detect routing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import app as appmod
import ui.home as home
from config.settings import get_timeframe_profile, profile_for
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine

_PROFILE = get_timeframe_profile("short")
_BANK = "HDFCBANK.NS"        # in fundamentals_cache.csv -> banking universe
_NONBANK = "RELIANCE.NS"     # Energy, no sector module (pure technical control)


@pytest.fixture()
def df() -> pd.DataFrame:
    rng = np.random.default_rng(seed=7)
    close = 500.0 + np.cumsum(rng.normal(0.5, 8, 200))
    return pd.DataFrame(
        {"open": close, "high": close + 6, "low": close - 6, "close": close,
         "volume": rng.integers(50_000, 800_000, 200).astype(float)},
        index=pd.date_range("2023-01-01", periods=200, freq="D"),
    )


def _routed_to_banking(result: RecommendationResult) -> bool:
    """A banking result carries the overlay audit-trail summary in its reasons."""
    return any("Banking overlays" in r for r in result.reasons)


def _enable(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    """Set the flag at BOTH dispatch sites (each imported its own copy)."""
    monkeypatch.setattr(home, "BANKING_MODULE_ENABLED", on)
    monkeypatch.setattr(appmod, "BANKING_MODULE_ENABLED", on)


# ── Flag OFF: byte-for-byte technical (regression lock) ──────────────────────

@pytest.mark.parametrize("ticker", [_BANK, _NONBANK])
def test_flag_off_glance_matches_technical(df: pd.DataFrame, monkeypatch, ticker: str) -> None:
    _enable(monkeypatch, False)
    prof = profile_for(ticker, _PROFILE)
    got = home._glance_signal(df, ticker, prof, "")
    exp = TechnicalEngine().generate(df, ticker, prof)
    assert got.signal == exp.signal
    assert got.confidence == pytest.approx(exp.confidence)
    assert got.reasons == exp.reasons  # identical, incl. no banking lines
    assert not _routed_to_banking(got)


@pytest.mark.parametrize("ticker", [_BANK, _NONBANK])
def test_flag_off_detail_matches_technical(df: pd.DataFrame, monkeypatch, ticker: str) -> None:
    _enable(monkeypatch, False)
    engine = TechnicalEngine()
    prof = profile_for(ticker, _PROFILE)
    got = appmod._detail_signal(engine, df, ticker, prof, "")
    exp = engine.generate(df, ticker, prof)
    assert got.signal == exp.signal
    assert got.confidence == pytest.approx(exp.confidence)
    assert got.reasons == exp.reasons


# ── Flag ON: bank routes to banking at both sites, coherently ────────────────

def test_flag_on_bank_routes_to_banking_and_is_coherent(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)
    prof = profile_for(_BANK, _PROFILE)
    glance = home._glance_signal(df, _BANK, prof, "")
    detail = appmod._detail_signal(TechnicalEngine(), df, _BANK, prof, "")

    assert _routed_to_banking(glance) and _routed_to_banking(detail)  # both used banking
    assert glance.signal == detail.signal                              # coherence
    assert glance.confidence == pytest.approx(detail.confidence)


def test_flag_on_nonbank_uses_base_engine_both_sites(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)
    prof = profile_for(_NONBANK, _PROFILE)
    glance = home._glance_signal(df, _NONBANK, prof, "")
    detail = appmod._detail_signal(TechnicalEngine(), df, _NONBANK, prof, "")
    exp = TechnicalEngine().generate(df, _NONBANK, prof)

    assert not _routed_to_banking(glance) and not _routed_to_banking(detail)
    assert glance.signal == exp.signal == detail.signal


# ── Banking failure degrades to the technical signal (never raises) ──────────

def test_banking_failure_falls_back_to_technical(df: pd.DataFrame, monkeypatch) -> None:
    _enable(monkeypatch, True)

    def _boom(*args, **kwargs):
        raise RuntimeError("banking blew up")

    monkeypatch.setattr(home, "banking_signal_for", _boom)
    monkeypatch.setattr(appmod, "banking_signal_for", _boom)

    prof = profile_for(_BANK, _PROFILE)
    exp = TechnicalEngine().generate(df, _BANK, prof)

    glance = home._glance_signal(df, _BANK, prof, "")   # must not raise
    detail = appmod._detail_signal(TechnicalEngine(), df, _BANK, prof, "")
    assert glance.signal == exp.signal and not _routed_to_banking(glance)
    assert detail.signal == exp.signal and not _routed_to_banking(detail)


# ── _snapshot wiring: delegates the signal to _glance_signal (offline) ───────

def test_snapshot_delegates_to_glance_signal(df: pd.DataFrame, monkeypatch) -> None:
    class _Fetch:
        ok = True
        error = None

        def __init__(self, frame: pd.DataFrame) -> None:
            self.df = frame
            self.candle_count = len(frame)

    class _Provider:
        def __init__(self, api_token: str) -> None:
            pass

        def fetch_live_quote(self, ticker, instrument_key=None):
            return {"ltp": 100.0, "open": 99.0}

        def fetch_with_metadata(self, ticker, period, interval, instrument_key=None):
            return _Fetch(df)

    monkeypatch.setattr(home, "UpstoxProvider", _Provider)
    monkeypatch.setattr(home, "resolve", lambda q: type("R", (), {"ok": True, "instrument_key": "K"})())

    calls = {"glance": 0}
    real = home._glance_signal

    def _spy(frame, ticker, profile, token):
        calls["glance"] += 1
        return real(frame, ticker, profile, token)

    monkeypatch.setattr(home, "_glance_signal", _spy)

    home._snapshot.clear()  # bust the 5-min cache so the function actually runs
    snap = home._snapshot(_BANK, "tok", "v1")

    assert calls["glance"] == 1
    assert snap["signal"] in {"BUY", "SELL", "HOLD"}
    assert snap["confidence"] is not None
