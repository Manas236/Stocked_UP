"""Tests for the IT signal engine (it/signals.py).

Mirrors test_fmcg_signals.py. Two things matter and are asserted explicitly:

1. **Contract.** An IT signal must be a fully valid ``RecommendationResult`` so
   it can flow through the home board untouched - even when *every* fundamental
   and market source is unavailable.
2. **Data trust + voter semantics.** Fundamental overlays apply only when the
   row is ``verified`` AND the metric is present; the margin/cost gate keeps the
   hybrid risk-guard (deteriorating vetoes a BUY, improving votes BUY); the
   regime is a symmetric voter.

All offline: no token (market overlays degrade), and the verified-gating cases
construct fundamentals in-memory.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from config.settings import get_timeframe_profile, settings
from it.data_sources import ITFundamentals, SourceResult
from it.signals import (
    OverlayOutcome,
    _growth_overlay,
    _margin_overlay,
    generate_it_signal,
    signal_for,
)
from recommendations.base_engine import RecommendationResult
from recommendations.overlay_voting import apply_risk_veto, build_votes
from recommendations.technical_engine import TechnicalEngine

# Vote-weight map the voter model scores overlays with.
WEIGHTS = settings.OVERLAY_VOTE_WEIGHTS

_N_ROWS = 200
_NUMERIC_FIELDS = (
    "revenue_growth_cc_pct", "ebit_margin_pct", "attrition_pct",
    "utilization_pct", "deal_tcv_usd_bn", "roe_pct",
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


def _rec(as_of: str = "2026-03-31", *, verified: bool = True, symbol: str = "TCS",
         **metrics) -> ITFundamentals:
    """Build an ITFundamentals row, defaulting unspecified metrics to None."""
    values = {field: None for field in _NUMERIC_FIELDS}
    values.update(metrics)
    return ITFundamentals(symbol=symbol, as_of_date=as_of, verified=verified, **values)


def _history(records) -> SourceResult:
    """Wrap a verified history list in the SourceResult the overlays consume."""
    return SourceResult(
        name="Fundamentals cache", ok=bool(records), data=records or None, source="CSV",
        as_of=records[-1].as_of_date if records else None,
        reason=None if records else "No verified quarters (seed/unverified data).",
    )


def _fund(symbol: str = "TCS", *, verified: bool = True, **metrics) -> SourceResult:
    """Single-quarter fundamentals envelope (verified => level mode)."""
    record = _rec(verified=verified, symbol=symbol, **metrics)
    return _history([record] if verified else [])


# ── (1) Contract: an IT result is a valid RecommendationResult ───────────────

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


def test_it_signal_satisfies_contract(ohlcv_df: pd.DataFrame) -> None:
    profile = get_timeframe_profile("short")
    result = signal_for(ohlcv_df, "TCS.NS", profile, token="")
    _assert_contract(result, profile.label)


def test_contract_holds_when_all_data_unavailable(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token + no verified fundamentals -> overlays all skip, but the object is
    still a valid contract and the call equals the pure technical one."""
    monkeypatch.setattr("it.signals.get_fundamentals", lambda symbol: _history([]))
    profile = get_timeframe_profile("short")
    bundle = generate_it_signal(ohlcv_df, "TCS.NS", profile, token="")

    _assert_contract(bundle.result, profile.label)

    # Every overlay degraded (no market data, no verified fundamentals)...
    assert all(not o.available for o in bundle.overlays)
    assert not any(o.applied for o in bundle.overlays)

    # ...so the IT call is exactly the base technical call.
    base = TechnicalEngine().generate(ohlcv_df, "TCS.NS", profile)
    assert bundle.result.signal == base.signal == bundle.base_signal
    assert bundle.result.confidence == pytest.approx(base.confidence)


# ── (2) Data trust + voter semantics ─────────────────────────────────────────

def test_unverified_fundamentals_are_ignored() -> None:
    """An unverified row, however bad, must not be available to the overlays."""
    bad = _fund(verified=False, ebit_margin_pct=8.0, attrition_pct=25.0)
    mg = _margin_overlay(bad)
    gr = _growth_overlay(_fund(verified=False, revenue_growth_cc_pct=10.0, roe_pct=40.0))
    assert mg.available is False and mg.hint == "na"
    assert gr.available is False and gr.hint == "na"
    assert "unverified" in mg.detail.lower()


def test_verified_margin_pressure_vetoes_buy() -> None:
    """A verified below-threshold EBIT margin is a one-way veto: caps a BUY to
    HOLD, casts no SELL vote, leaves a SELL untouched (hybrid risk-guard)."""
    mg = _margin_overlay(_fund(verified=True, ebit_margin_pct=10.0))
    assert mg.available is True and mg.hint == "deteriorating"

    votes, vetoes, _ = build_votes([mg], WEIGHTS)
    assert votes == []           # risk guard never manufactures a SELL vote
    assert mg in vetoes

    signal, notes = apply_risk_veto("BUY", vetoes)
    assert signal == "HOLD"
    assert mg.applied is True
    assert any("Downgraded BUY" in n for n in notes)
    assert apply_risk_veto("SELL", vetoes)[0] == "SELL"


def test_verified_strong_growth_votes_buy() -> None:
    """A verified strong growth/deal read casts a weighted BUY vote (no veto)."""
    gr = _growth_overlay(
        _fund(verified=True, revenue_growth_cc_pct=8.0, utilization_pct=88.0,
              deal_tcv_usd_bn=2.0, roe_pct=30.0)
    )
    assert gr.available is True and gr.hint == "strong"

    votes, vetoes, _ = build_votes([gr], WEIGHTS)
    assert ("BUY", WEIGHTS["growth"]) in votes
    assert vetoes == []
    assert gr.applied is True


def test_regime_is_a_symmetric_voter() -> None:
    """Regime is a first-class voter: bullish votes BUY, bearish votes SELL."""
    bullish = OverlayOutcome(
        "Nifty IT sector regime", "regime_gate", available=True, hint="bullish",
        detail="bullish regime",
    )
    bearish = OverlayOutcome(
        "Nifty IT sector regime", "regime_gate", available=True, hint="bearish",
        detail="bearish regime",
    )
    assert ("BUY", WEIGHTS["regime_gate"]) in build_votes([bullish], WEIGHTS)[0]
    assert ("SELL", WEIGHTS["regime_gate"]) in build_votes([bearish], WEIGHTS)[0]


# ── (3) Trend deltas across verified quarters ────────────────────────────────

def test_margin_contraction_trend_vetoes_buy() -> None:
    """Two close verified quarters with contracting EBIT margin => trend veto."""
    mg = _margin_overlay(_history([
        _rec("2025-12-31", ebit_margin_pct=20.0),
        _rec("2026-03-31", ebit_margin_pct=18.0),  # margin down = worse
    ]))
    assert mg.available and mg.raw["mode"] == "trend" and mg.hint == "deteriorating"
    votes, vetoes, _ = build_votes([mg], WEIGHTS)
    assert votes == [] and mg in vetoes
    signal, notes = apply_risk_veto("BUY", vetoes)
    assert signal == "HOLD"
    assert any("Downgraded BUY" in n for n in notes)


def test_rising_attrition_trend_vetoes_buy() -> None:
    """Rising attrition (lower-is-better) reads deteriorating and vetoes a BUY."""
    mg = _margin_overlay(_history([
        _rec("2025-12-31", attrition_pct=12.0),
        _rec("2026-03-31", attrition_pct=15.0),  # attrition up = worse
    ]))
    assert mg.available and mg.raw["mode"] == "trend" and mg.hint == "deteriorating"
    assert apply_risk_veto("BUY", build_votes([mg], WEIGHTS)[1])[0] == "HOLD"


def test_margin_expansion_votes_buy() -> None:
    """An improving (expanding) EBIT-margin trend now casts a BUY vote."""
    mg = _margin_overlay(_history([
        _rec("2025-12-31", ebit_margin_pct=18.0),
        _rec("2026-03-31", ebit_margin_pct=20.0),  # margin up = better
    ]))
    assert mg.available and mg.raw["mode"] == "trend" and mg.hint == "improving"
    votes, vetoes, _ = build_votes([mg], WEIGHTS)
    assert ("BUY", WEIGHTS["margin_gate"]) in votes
    assert vetoes == []
    assert mg.applied is True


def test_staleness_gap_falls_back_to_level() -> None:
    """Two verified quarters too far apart => level proxy, not a trend."""
    mg = _margin_overlay(_history([
        _rec("2024-03-31", ebit_margin_pct=22.0),
        _rec("2026-03-31", ebit_margin_pct=20.0),  # 24 months apart
    ]))
    assert mg.raw["mode"] == "level_gap"
    assert "history gap" in mg.raw["label_note"]
    assert mg.hint == "stable"  # 20.0 > 14.0 threshold => not flagged
    votes, vetoes, _ = build_votes([mg], WEIGHTS)
    assert votes == [] and vetoes == []            # stable casts no vote, no veto
    assert apply_risk_veto("BUY", vetoes)[0] == "BUY"


def test_subthreshold_change_reads_stable_and_casts_no_vote() -> None:
    """A move below the noise floor is 'stable' - no vote, no veto, no effect."""
    mg = _margin_overlay(_history([
        _rec("2025-12-31", ebit_margin_pct=20.00),
        _rec("2026-03-31", ebit_margin_pct=20.10),  # +0.10pp < 0.30pp floor
    ]))
    assert mg.raw["mode"] == "trend" and mg.hint == "stable"
    votes, vetoes, _ = build_votes([mg], WEIGHTS)
    assert votes == [] and vetoes == [] and mg.applied is False


def test_single_verified_quarter_keeps_level_behavior() -> None:
    """<2 verified quarters => level proxy with the level label."""
    mg = _margin_overlay(_history([_rec("2026-03-31", ebit_margin_pct=10.0)]))
    assert mg.raw["mode"] == "level"
    assert "trend needs >=2" in mg.raw["label_note"]
    assert mg.hint == "deteriorating"  # 10.0 < 14.0


def test_growth_trend_net_verdict() -> None:
    """Growth trend reads the NET of improving vs deteriorating metrics."""
    gr = _growth_overlay(_history([
        _rec("2025-12-31", revenue_growth_cc_pct=3.0, utilization_pct=84.0),
        _rec("2026-03-31", revenue_growth_cc_pct=5.0, utilization_pct=86.0),  # both up
    ]))
    assert gr.available and gr.raw["mode"] == "trend" and gr.hint == "improving"
    votes, vetoes, _ = build_votes([gr], WEIGHTS)
    assert ("BUY", WEIGHTS["growth"]) in votes and vetoes == []


def test_contract_holds_with_trend_history(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end with a 2-quarter verified history: the contract still holds."""
    hist = [
        _rec("2025-12-31", ebit_margin_pct=24.0, revenue_growth_cc_pct=3.0,
             utilization_pct=85.0, roe_pct=48.0),
        _rec("2026-03-31", ebit_margin_pct=24.5, revenue_growth_cc_pct=4.0,
             utilization_pct=86.0, roe_pct=50.0),
    ]
    monkeypatch.setattr("it.signals.get_fundamentals", lambda symbol: _history(hist))
    profile = get_timeframe_profile("short")
    _assert_contract(signal_for(ohlcv_df, "TCS.NS", profile, token=""), profile.label)
