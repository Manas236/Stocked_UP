"""Tests for the FMCG signal engine (fmcg/signals.py).

Mirrors test_banking_signals.py. Two things matter and are asserted explicitly:

1. **Contract.** An FMCG signal must be a fully valid ``RecommendationResult``
   so it can flow through the home board untouched — even when *every*
   fundamental and market source is unavailable.
2. **Data trust.** Fundamental overlays apply only when the row is ``verified``
   AND the metric is present; unverified/seed rows fall through to the pure
   technical signal exactly like missing data.

All offline: no token (market overlays degrade), and the verified-gating cases
construct fundamentals in-memory.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from config.settings import get_timeframe_profile
from fmcg.data_sources import FMCGFundamentals, SourceResult
from fmcg.signals import (
    OverlayOutcome,
    _apply_overlays,
    _growth_overlay,
    _margin_overlay,
    generate_fmcg_signal,
    signal_for,
)
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine

_N_ROWS = 200
_NUMERIC_FIELDS = (
    "volume_growth_pct", "revenue_growth_yoy_pct", "gross_margin_pct",
    "ebitda_margin_pct", "ad_spend_pct", "roce_pct", "roe_pct",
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


def _rec(as_of: str = "2026-03-31", *, verified: bool = True, symbol: str = "HINDUNILVR",
         **metrics) -> FMCGFundamentals:
    """Build an FMCGFundamentals row, defaulting unspecified metrics to None."""
    values = {field: None for field in _NUMERIC_FIELDS}
    values.update(metrics)
    return FMCGFundamentals(symbol=symbol, as_of_date=as_of, verified=verified, **values)


def _history(records) -> SourceResult:
    """Wrap a verified history list in the SourceResult the overlays consume."""
    return SourceResult(
        name="Fundamentals cache", ok=bool(records), data=records or None, source="CSV",
        as_of=records[-1].as_of_date if records else None,
        reason=None if records else "No verified quarters (seed/unverified data).",
    )


def _fund(symbol: str = "HINDUNILVR", *, verified: bool = True, **metrics) -> SourceResult:
    """Single-quarter fundamentals envelope (verified => level mode)."""
    record = _rec(verified=verified, symbol=symbol, **metrics)
    return _history([record] if verified else [])


# ── (1) Contract: an FMCG result is a valid RecommendationResult ─────────────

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


def test_fmcg_signal_satisfies_contract(ohlcv_df: pd.DataFrame) -> None:
    profile = get_timeframe_profile("short")
    result = signal_for(ohlcv_df, "HINDUNILVR.NS", profile, token="")
    _assert_contract(result, profile.label)


def test_contract_holds_when_all_data_unavailable(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token + no verified fundamentals → overlays all skip, but the object
    is still a valid contract and the call equals the pure technical one.

    The fundamentals skip is stubbed: the shipped cache carries verified
    quarters, so the real loader would make those overlays available."""
    monkeypatch.setattr("fmcg.signals.get_fundamentals", lambda symbol: _history([]))
    profile = get_timeframe_profile("short")
    bundle = generate_fmcg_signal(ohlcv_df, "HINDUNILVR.NS", profile, token="")

    _assert_contract(bundle.result, profile.label)

    # Every overlay degraded (no market data, no verified fundamentals)…
    assert all(not o.available for o in bundle.overlays)
    assert not any(o.applied for o in bundle.overlays)

    # …so the FMCG call is exactly the base technical call.
    base = TechnicalEngine().generate(ohlcv_df, "HINDUNILVR.NS", profile)
    assert bundle.result.signal == base.signal == bundle.base_signal
    assert bundle.result.confidence == pytest.approx(base.confidence)


# ── (2) Data trust: verified-gating of fundamental overlays ──────────────────

def test_unverified_fundamentals_are_ignored() -> None:
    """An unverified row, however bad, must not be available to the overlays."""
    bad_unverified = _fund(verified=False, gross_margin_pct=20.0, ebitda_margin_pct=8.0)
    mg = _margin_overlay(bad_unverified)
    gr = _growth_overlay(_fund(verified=False, volume_growth_pct=12.0, roce_pct=40.0))
    assert mg.available is False and mg.hint == "na"
    assert gr.available is False and gr.hint == "na"
    assert "unverified" in mg.detail.lower()


def test_verified_margin_pressure_downgrades_buy() -> None:
    """A verified below-threshold margin row gates a technical BUY down to HOLD."""
    mg = _margin_overlay(_fund(verified=True, gross_margin_pct=28.0, ebitda_margin_pct=10.0))
    assert mg.available is True and mg.hint == "deteriorating"

    signal, confidence, notes = _apply_overlays("BUY", 0.9, [mg])
    assert signal == "HOLD"
    assert mg.applied is True
    assert 0.0 <= confidence <= 1.0
    assert any("Downgraded BUY" in n for n in notes)


def test_verified_strong_growth_strengthens_buy() -> None:
    """A verified strong growth read raises confidence in an existing BUY."""
    gr = _growth_overlay(
        _fund(verified=True, volume_growth_pct=7.0, revenue_growth_yoy_pct=12.0,
              roce_pct=35.0, roe_pct=28.0)
    )
    assert gr.available is True and gr.hint == "strong"

    signal, confidence, _ = _apply_overlays("BUY", 0.60, [gr])
    assert signal == "BUY"
    assert confidence > 0.60 and confidence <= 1.0
    assert gr.applied is True


def test_regime_gate_only_downgrades_buy_never_sell() -> None:
    """The bearish-regime gate suppresses a BUY but leaves a SELL untouched."""
    bearish = OverlayOutcome(
        "Nifty FMCG sector regime", "regime_gate", available=True, hint="bearish",
        detail="bearish regime",
    )
    assert _apply_overlays("BUY", 0.8, [bearish])[0] == "HOLD"

    bearish2 = OverlayOutcome(
        "Nifty FMCG sector regime", "regime_gate", available=True, hint="bearish",
        detail="bearish regime",
    )
    assert _apply_overlays("SELL", 0.8, [bearish2])[0] == "SELL"


# ── (3) Trend deltas across verified quarters ────────────────────────────────

def test_margin_contraction_trend_vetoes_buy() -> None:
    """Two close verified quarters with contracting margins => trend veto."""
    mg = _margin_overlay(_history([
        _rec("2025-12-31", gross_margin_pct=48.0, ebitda_margin_pct=23.0),
        _rec("2026-03-31", gross_margin_pct=46.0, ebitda_margin_pct=21.5),  # both down
    ]))
    assert mg.available and mg.raw["mode"] == "trend" and mg.hint == "deteriorating"
    signal, _, notes = _apply_overlays("BUY", 0.9, [mg])
    assert signal == "HOLD"
    assert any("Downgraded BUY" in n for n in notes)


def test_margin_expansion_strengthens_but_never_creates_buy() -> None:
    """Improving margin trend strengthens a BUY but never lifts a HOLD."""
    hist = _history([
        _rec("2025-12-31", gross_margin_pct=44.0, ebitda_margin_pct=21.0),
        _rec("2026-03-31", gross_margin_pct=46.0, ebitda_margin_pct=22.5),  # both up
    ])
    mg = _margin_overlay(hist)
    assert mg.available and mg.raw["mode"] == "trend" and mg.hint == "improving"

    # HOLD base must stay HOLD (improving fundamentals never create a BUY).
    assert _apply_overlays("HOLD", 0.5, [_margin_overlay(hist)])[0] == "HOLD"
    # BUY base is strengthened.
    sig_buy, conf_buy, _ = _apply_overlays("BUY", 0.60, [_margin_overlay(hist)])
    assert sig_buy == "BUY" and conf_buy > 0.60


def test_staleness_gap_falls_back_to_level() -> None:
    """Two verified quarters too far apart => level proxy, not a trend."""
    mg = _margin_overlay(_history([
        _rec("2024-03-31", ebitda_margin_pct=23.0),
        _rec("2026-03-31", ebitda_margin_pct=21.0),  # 24 months apart
    ]))
    assert mg.raw["mode"] == "level_gap"
    assert "history gap" in mg.raw["label_note"]
    assert mg.hint == "stable"  # 21.0 > 14.0 threshold => not flagged
    assert _apply_overlays("BUY", 0.8, [mg])[0] == "BUY"  # no veto from a level read


def test_subthreshold_change_reads_stable_and_does_not_move_signal() -> None:
    """A move below the noise floor is 'stable' and changes nothing."""
    mg = _margin_overlay(_history([
        _rec("2025-12-31", ebitda_margin_pct=23.30),
        _rec("2026-03-31", ebitda_margin_pct=23.45),  # +0.15pp < 0.30pp floor
    ]))
    assert mg.raw["mode"] == "trend" and mg.hint == "stable"
    signal, confidence, _ = _apply_overlays("BUY", 0.80, [mg])
    assert signal == "BUY" and confidence == pytest.approx(0.80)
    assert mg.applied is False


def test_single_verified_quarter_keeps_level_behavior() -> None:
    """<2 verified quarters => level proxy with the level label, as before."""
    mg = _margin_overlay(_history([_rec("2026-03-31", ebitda_margin_pct=9.0)]))
    assert mg.raw["mode"] == "level"
    assert "trend needs >=2" in mg.raw["label_note"]
    assert mg.hint == "deteriorating"  # 9.0 < 14.0


def test_growth_trend_net_verdict() -> None:
    """Growth trend reads the NET of improving vs deteriorating metrics."""
    gr = _growth_overlay(_history([
        _rec("2025-12-31", volume_growth_pct=4.0, revenue_growth_yoy_pct=6.0),
        _rec("2026-03-31", volume_growth_pct=6.0, revenue_growth_yoy_pct=8.0),  # both up
    ]))
    assert gr.available and gr.raw["mode"] == "trend" and gr.hint == "improving"
    sig, conf, _ = _apply_overlays("BUY", 0.60, [gr])
    assert sig == "BUY" and conf > 0.60


def test_contract_holds_with_trend_history(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end with a 2-quarter verified history: the contract still holds."""
    hist = [
        _rec("2025-12-31", volume_growth_pct=4.0, revenue_growth_yoy_pct=6.0,
             ebitda_margin_pct=23.3),
        _rec("2026-03-31", volume_growth_pct=6.0, revenue_growth_yoy_pct=8.0,
             ebitda_margin_pct=23.7),
    ]
    monkeypatch.setattr("fmcg.signals.get_fundamentals", lambda symbol: _history(hist))
    profile = get_timeframe_profile("short")
    _assert_contract(signal_for(ohlcv_df, "HINDUNILVR.NS", profile, token=""), profile.label)
