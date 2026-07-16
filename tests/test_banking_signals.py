"""Tests for the banking signal engine (banking/signals.py).

Two things matter here and are asserted explicitly:

1. **Contract.** A banking signal must be a fully valid ``RecommendationResult``
   so it can flow through the home board untouched — even when *every*
   fundamental and market source is unavailable (the overlay layer must never
   emit a malformed object that could break the grid).
2. **Data trust.** Fundamental overlays apply only when the row is ``verified``
   AND the metric is present; unverified/seed rows fall through to the pure
   technical signal exactly like missing data.

All offline: no token (market overlays degrade), seed rows are unverified, and
the verified-gating cases construct fundamentals in-memory.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from banking.data_sources import BankFundamentals, SourceResult
from banking.signals import (
    OverlayOutcome,
    _asset_quality_overlay,
    _franchise_overlay,
    generate_banking_signal,
    signal_for,
)
from config.settings import get_timeframe_profile, settings
from recommendations.base_engine import RecommendationResult
from recommendations.overlay_voting import apply_risk_veto, build_votes
from recommendations.technical_engine import TechnicalEngine

# Vote-weight map the voter model scores overlays with.
WEIGHTS = settings.OVERLAY_VOTE_WEIGHTS

_N_ROWS = 200
_NUMERIC_FIELDS = (
    "nim_pct", "casa_ratio_pct", "deposit_growth_yoy_pct", "credit_growth_yoy_pct",
    "gnpa_pct", "nnpa_pct", "slippage_rate_pct", "pcr_pct", "roa_pct", "roe_pct",
    "car_pct", "cet1_pct", "cost_to_income_pct", "repo_linked_loan_share_pct",
)


@pytest.fixture()
def ohlcv_df() -> pd.DataFrame:
    """Synthetic 200-row trending OHLCV frame (same shape the engine expects)."""
    rng = np.random.default_rng(seed=7)
    close = 500.0 + np.cumsum(rng.normal(0.5, 8, _N_ROWS))
    high = close + rng.uniform(3, 15, _N_ROWS)
    low = close - rng.uniform(3, 15, _N_ROWS)
    open_ = close + rng.normal(0, 4, _N_ROWS)
    volume = rng.integers(50_000, 800_000, _N_ROWS).astype(float)
    index = pd.date_range("2023-01-01", periods=_N_ROWS, freq="D")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


def _rec(as_of: str = "2025-03-31", *, verified: bool = True, symbol: str = "HDFCBANK",
         **metrics) -> BankFundamentals:
    """Build a BankFundamentals row, defaulting unspecified metrics to None."""
    values = {field: None for field in _NUMERIC_FIELDS}
    values.update(metrics)
    return BankFundamentals(symbol=symbol, as_of_date=as_of, verified=verified, **values)


def _history(records) -> SourceResult:
    """Wrap a verified history list in the SourceResult the overlays consume.

    Mirrors ``data_sources.get_fundamentals``: ``data`` is the verified history
    (ascending by as-of date), ``ok`` is whether any verified quarter exists.
    """
    return SourceResult(
        name="Fundamentals cache", ok=bool(records), data=records or None, source="CSV",
        as_of=records[-1].as_of_date if records else None,
        reason=None if records else "No verified quarters (seed/unverified data).",
    )


def _fund(symbol: str = "HDFCBANK", *, verified: bool = True, **metrics) -> SourceResult:
    """Single-quarter fundamentals envelope (verified => level mode)."""
    record = _rec(verified=verified, symbol=symbol, **metrics)
    return _history([record] if verified else [])


# ── (1) Contract: a banking result is a valid RecommendationResult ───────────

def _assert_contract(result: RecommendationResult, profile_label: str) -> None:
    assert isinstance(result, RecommendationResult)
    assert result.signal in {"BUY", "SELL", "HOLD"}
    assert isinstance(result.confidence, float)
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.indicator_values, dict) and result.indicator_values
    assert all(isinstance(k, str) for k in result.indicator_values)
    assert all(isinstance(v, float) for v in result.indicator_values.values())
    assert isinstance(result.reasons, list) and len(result.reasons) > 0
    assert all(isinstance(r, str) for r in result.reasons)
    assert result.timeframe == profile_label
    assert isinstance(result.generated_at, datetime)


def test_banking_signal_satisfies_contract(ohlcv_df: pd.DataFrame) -> None:
    profile = get_timeframe_profile("short")
    result = signal_for(ohlcv_df, "HDFCBANK.NS", profile, token="")
    _assert_contract(result, profile.label)


def test_contract_holds_when_all_data_unavailable(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token + no verified fundamentals → overlays all skip, but the object
    is still a valid contract and the call equals the pure technical one.

    The fundamentals skip is stubbed: the shipped cache now carries verified
    quarters, so the real loader would make those overlays available."""
    monkeypatch.setattr("banking.signals.get_fundamentals", lambda symbol: _history([]))
    profile = get_timeframe_profile("short")
    bundle = generate_banking_signal(ohlcv_df, "HDFCBANK.NS", profile, token="")

    _assert_contract(bundle.result, profile.label)

    # Every overlay degraded (no market data, seed fundamentals unverified)…
    assert all(not o.available for o in bundle.overlays)
    assert not any(o.applied for o in bundle.overlays)

    # …so the banking call is exactly the base technical call.
    base = TechnicalEngine().generate(ohlcv_df, "HDFCBANK.NS", profile)
    assert bundle.result.signal == base.signal == bundle.base_signal
    assert bundle.result.confidence == pytest.approx(base.confidence)


# ── (2) Data trust: verified-gating of fundamental overlays ──────────────────

def test_unverified_fundamentals_are_ignored() -> None:
    """An unverified row, however bad, must not be available to the overlays."""
    bad_unverified = _fund(verified=False, gnpa_pct=12.0, slippage_rate_pct=9.0, pcr_pct=20.0)
    aq = _asset_quality_overlay(bad_unverified)
    fr = _franchise_overlay(_fund(verified=False, roa_pct=2.5, roe_pct=22.0, casa_ratio_pct=50.0))
    assert aq.available is False and aq.hint == "na"
    assert fr.available is False and fr.hint == "na"
    assert "unverified" in aq.detail.lower()


def test_verified_deteriorating_asset_quality_vetoes_buy() -> None:
    """A verified deteriorating row is a one-way veto: it caps a BUY to HOLD,
    casts no SELL vote, and leaves a SELL/HOLD untouched (hybrid risk-guard)."""
    aq = _asset_quality_overlay(_fund(verified=True, gnpa_pct=8.0, pcr_pct=40.0))
    assert aq.available is True and aq.hint == "deteriorating"

    votes, vetoes, _ = build_votes([aq], WEIGHTS)
    assert votes == []           # risk guard never manufactures a SELL vote
    assert aq in vetoes

    signal, notes = apply_risk_veto("BUY", vetoes)
    assert signal == "HOLD"
    assert aq.applied is True
    assert any("Downgraded BUY" in n for n in notes)

    # A SELL is left untouched (the guard only suppresses BUYs).
    assert apply_risk_veto("SELL", vetoes)[0] == "SELL"


def test_verified_strong_franchise_votes_buy() -> None:
    """A verified strong franchise casts a weighted BUY vote (no veto)."""
    fr = _franchise_overlay(
        _fund(verified=True, roa_pct=2.2, roe_pct=18.0, casa_ratio_pct=45.0,
              car_pct=18.0, cet1_pct=16.0, cost_to_income_pct=38.0)
    )
    assert fr.available is True and fr.hint == "strong"

    votes, vetoes, _ = build_votes([fr], WEIGHTS)
    assert ("BUY", WEIGHTS["franchise"]) in votes
    assert vetoes == []
    assert fr.applied is True


def test_regime_is_a_symmetric_voter() -> None:
    """Regime is now a first-class voter: bullish votes BUY, bearish votes SELL."""
    bullish = OverlayOutcome(
        "Bank Nifty sector regime", "regime_gate", available=True, hint="bullish",
        detail="bullish regime",
    )
    bearish = OverlayOutcome(
        "Bank Nifty sector regime", "regime_gate", available=True, hint="bearish",
        detail="bearish regime",
    )
    assert ("BUY", WEIGHTS["regime_gate"]) in build_votes([bullish], WEIGHTS)[0]
    assert ("SELL", WEIGHTS["regime_gate"]) in build_votes([bearish], WEIGHTS)[0]


# ── (3) Trend deltas across verified quarters (Step 3.5) ─────────────────────

def test_trend_deteriorating_vetoes_buy() -> None:
    """Two close verified quarters with worsening asset quality => trend veto."""
    aq = _asset_quality_overlay(_history([
        _rec("2024-12-31", gnpa_pct=3.0, pcr_pct=72.0),
        _rec("2025-03-31", gnpa_pct=4.0, pcr_pct=70.0),  # GNPA up, PCR down = worse
    ]))
    assert aq.available and aq.raw["mode"] == "trend" and aq.hint == "deteriorating"
    votes, vetoes, _ = build_votes([aq], WEIGHTS)
    assert votes == [] and aq in vetoes
    signal, notes = apply_risk_veto("BUY", vetoes)
    assert signal == "HOLD"
    assert any("Downgraded BUY" in n for n in notes)


def test_trend_improving_votes_buy() -> None:
    """An improving asset-quality trend now casts a BUY vote (voter model)."""
    hist = _history([
        _rec("2024-12-31", gnpa_pct=4.0, pcr_pct=68.0),
        _rec("2025-03-31", gnpa_pct=3.0, pcr_pct=72.0),  # GNPA down, PCR up = better
    ])
    aq = _asset_quality_overlay(hist)
    assert aq.available and aq.raw["mode"] == "trend" and aq.hint == "improving"

    votes, vetoes, _ = build_votes([aq], WEIGHTS)
    assert ("BUY", WEIGHTS["asset_quality_gate"]) in votes  # improving => positive vote
    assert vetoes == []
    assert aq.applied is True


def test_staleness_gap_falls_back_to_level() -> None:
    """Two verified quarters too far apart => level proxy, not a trend."""
    aq = _asset_quality_overlay(_history([
        _rec("2023-03-31", gnpa_pct=3.0),
        _rec("2025-03-31", gnpa_pct=4.0),  # 24 months apart
    ]))
    assert aq.raw["mode"] == "level_gap"
    assert "history gap" in aq.raw["label_note"]
    assert aq.hint == "stable"  # 4.0 < 5.0 threshold => not flagged
    votes, vetoes, _ = build_votes([aq], WEIGHTS)
    assert votes == [] and vetoes == []            # stable casts no vote, no veto
    assert apply_risk_veto("BUY", vetoes)[0] == "BUY"


def test_subthreshold_change_reads_stable_and_casts_no_vote() -> None:
    """A move below the noise floor is 'stable' — no vote, no veto, no effect."""
    aq = _asset_quality_overlay(_history([
        _rec("2024-12-31", gnpa_pct=3.00),
        _rec("2025-03-31", gnpa_pct=3.05),  # +0.05pp < 0.10pp floor
    ]))
    assert aq.raw["mode"] == "trend" and aq.hint == "stable"
    votes, vetoes, _ = build_votes([aq], WEIGHTS)
    assert votes == [] and vetoes == []
    assert aq.applied is False


def test_single_verified_quarter_keeps_level_behavior() -> None:
    """<2 verified quarters => level proxy with the level label, as before."""
    aq = _asset_quality_overlay(_history([_rec("2025-03-31", gnpa_pct=8.0)]))
    assert aq.raw["mode"] == "level"
    assert "trend needs >=2" in aq.raw["label_note"]
    assert aq.hint == "deteriorating"  # 8.0 > 5.0


def test_contract_holds_with_trend_history(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end with a 2-quarter verified history: the contract still holds."""
    hist = [
        _rec("2024-12-31", gnpa_pct=3.0, nim_pct=3.9, casa_ratio_pct=42.0, roa_pct=1.8, roe_pct=17.0),
        _rec("2025-03-31", gnpa_pct=3.4, nim_pct=4.0, casa_ratio_pct=43.0, roa_pct=1.9, roe_pct=17.5),
    ]
    monkeypatch.setattr("banking.signals.get_fundamentals", lambda symbol: _history(hist))
    profile = get_timeframe_profile("short")
    _assert_contract(signal_for(ohlcv_df, "HDFCBANK.NS", profile, token=""), profile.label)
