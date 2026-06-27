"""Pytest tests for TechnicalEngine and SignalScorer.

Uses synthetic OHLCV data — no network calls.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from config.settings import (
    default_timeframe_profile,
    get_timeframe_profile,
    settings,
)
from recommendations.base_engine import RecommendationResult
from recommendations.scoring import SignalScorer
from recommendations.technical_engine import TechnicalEngine

# ── Fixtures ──────────────────────────────────────────────────────────────────

_N_ROWS = 200


@pytest.fixture()
def ohlcv_df() -> pd.DataFrame:
    """Return a synthetic 200-row trending OHLCV DataFrame."""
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


@pytest.fixture()
def engine() -> TechnicalEngine:
    return TechnicalEngine()


@pytest.fixture()
def scorer() -> SignalScorer:
    return SignalScorer()


# ── RecommendationResult dataclass ────────────────────────────────────────────


def test_result_valid_construction() -> None:
    r = RecommendationResult(ticker="TEST.NS", signal="BUY", confidence=0.8)
    assert r.signal == "BUY"
    assert r.confidence == 0.8
    assert isinstance(r.generated_at, datetime)


def test_result_invalid_signal() -> None:
    with pytest.raises(ValueError):
        RecommendationResult(ticker="TEST.NS", signal="MAYBE", confidence=0.5)


def test_result_confidence_out_of_range() -> None:
    with pytest.raises(ValueError):
        RecommendationResult(ticker="TEST.NS", signal="BUY", confidence=1.5)


def test_result_negative_confidence() -> None:
    with pytest.raises(ValueError):
        RecommendationResult(ticker="TEST.NS", signal="SELL", confidence=-0.1)


# ── TechnicalEngine ───────────────────────────────────────────────────────────


def test_engine_returns_result(engine: TechnicalEngine, ohlcv_df: pd.DataFrame) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert isinstance(result, RecommendationResult)


def test_engine_result_ticker(engine: TechnicalEngine, ohlcv_df: pd.DataFrame) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert result.ticker == "SYNTH.NS"


def test_engine_result_signal_valid(engine: TechnicalEngine, ohlcv_df: pd.DataFrame) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert result.signal in {"BUY", "SELL", "HOLD"}


def test_engine_result_confidence_in_range(
    engine: TechnicalEngine, ohlcv_df: pd.DataFrame
) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert 0.0 <= result.confidence <= 1.0


def test_engine_result_has_reasons(engine: TechnicalEngine, ohlcv_df: pd.DataFrame) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert isinstance(result.reasons, list)
    assert len(result.reasons) > 0


def test_engine_result_has_indicator_values(
    engine: TechnicalEngine, ohlcv_df: pd.DataFrame
) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert isinstance(result.indicator_values, dict)
    assert len(result.indicator_values) > 0


def test_engine_result_has_generated_at(
    engine: TechnicalEngine, ohlcv_df: pd.DataFrame
) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert isinstance(result.generated_at, datetime)


def test_engine_raises_on_empty_df(engine: TechnicalEngine) -> None:
    with pytest.raises(ValueError):
        engine.generate(pd.DataFrame(), "TEST.NS")


def test_engine_raises_on_short_df(engine: TechnicalEngine) -> None:
    """DataFrame shorter than the default profile's min_bars must raise."""
    short_df = pd.DataFrame(
        {
            "open": [100.0] * 30,
            "high": [105.0] * 30,
            "low": [95.0] * 30,
            "close": [102.0] * 30,
            "volume": [100000.0] * 30,
        },
        index=pd.date_range("2023-01-01", periods=30, freq="D"),
    )
    with pytest.raises(ValueError):
        engine.generate(short_df, "TEST.NS")


# ── Timeframe profiles ──────────────────────────────────────────────────────


def test_default_profile_is_short_term() -> None:
    assert default_timeframe_profile().label == "Short term"


def test_engine_default_tags_short_term(
    engine: TechnicalEngine, ohlcv_df: pd.DataFrame
) -> None:
    result = engine.generate(ohlcv_df, "SYNTH.NS")
    assert result.timeframe == "Short term"


@pytest.mark.parametrize("key", ["intraday", "short", "long"])
def test_engine_runs_each_profile(
    engine: TechnicalEngine, ohlcv_df: pd.DataFrame, key: str
) -> None:
    profile = get_timeframe_profile(key)
    result = engine.generate(ohlcv_df, "SYNTH.NS", profile)
    assert result.timeframe == profile.label
    assert result.signal in {"BUY", "SELL", "HOLD"}
    assert 0.0 <= result.confidence <= 1.0


def test_engine_indicator_keys_follow_profile(
    engine: TechnicalEngine, ohlcv_df: pd.DataFrame
) -> None:
    profile = get_timeframe_profile("intraday")
    result = engine.generate(ohlcv_df, "SYNTH.NS", profile)
    assert f"RSI_{profile.rsi_period}" in result.indicator_values
    assert f"SMA_{profile.sma_short}" in result.indicator_values
    assert f"SMA_{profile.sma_long}" in result.indicator_values


def test_engine_min_bars_is_per_profile(engine: TechnicalEngine) -> None:
    """A 35-row frame clears intraday (min 30) but not short term (min 50)."""
    df = pd.DataFrame(
        {
            "open": [100.0] * 35,
            "high": [105.0] * 35,
            "low": [95.0] * 35,
            "close": [102.0] * 35,
            "volume": [100000.0] * 35,
        },
        index=pd.date_range("2023-01-01", periods=35, freq="D"),
    )
    intraday = get_timeframe_profile("intraday")
    short = get_timeframe_profile("short")

    # Intraday profile (min_bars=30) succeeds.
    result = engine.generate(df, "TEST.NS", intraday)
    assert result.timeframe == intraday.label

    # Short-term profile (min_bars=50) raises.
    with pytest.raises(ValueError):
        engine.generate(df, "TEST.NS", short)


def test_all_profiles_have_valid_min_bars() -> None:
    """Every profile must require at least enough bars for its long SMA."""
    for profile in settings.TIMEFRAME_PROFILES:
        assert profile.min_bars >= profile.sma_long


# ── SignalScorer ──────────────────────────────────────────────────────────────


def test_scorer_all_buy(scorer: SignalScorer) -> None:
    signals = [("BUY", 1.0)] * 5
    final, confidence = scorer.score_signals(signals)
    assert final == "BUY"
    assert confidence == pytest.approx(1.0)


def test_scorer_all_sell(scorer: SignalScorer) -> None:
    signals = [("SELL", 1.0)] * 5
    final, confidence = scorer.score_signals(signals)
    assert final == "SELL"
    assert confidence == pytest.approx(1.0)


def test_scorer_mixed_hold_zone(scorer: SignalScorer) -> None:
    # 3 BUY vs 2 SELL → confidence = 3/5 = 0.6 → above hold threshold → BUY
    # But if we make it exactly half, it should be HOLD.
    signals = [("BUY", 1.0), ("SELL", 1.0)]  # confidence = 0.5 < 0.55 → HOLD
    final, confidence = scorer.score_signals(signals)
    assert final == "HOLD"
    assert confidence == pytest.approx(0.5)


def test_scorer_buy_above_threshold(scorer: SignalScorer) -> None:
    signals = [("BUY", 1.0), ("BUY", 1.0), ("SELL", 1.0)]  # 2/3 ≈ 0.667 → BUY
    final, confidence = scorer.score_signals(signals)
    assert final == "BUY"
    assert confidence == pytest.approx(2 / 3)


def test_scorer_sell_above_threshold(scorer: SignalScorer) -> None:
    signals = [("SELL", 1.0), ("SELL", 1.0), ("BUY", 1.0)]  # 2/3 ≈ 0.667 → SELL
    final, confidence = scorer.score_signals(signals)
    assert final == "SELL"


def test_scorer_all_hold(scorer: SignalScorer) -> None:
    signals = [("HOLD", 1.0)] * 5  # 0 buy / 0 sell → confidence = 0 → HOLD
    final, confidence = scorer.score_signals(signals)
    assert final == "HOLD"


def test_scorer_empty_raises(scorer: SignalScorer) -> None:
    with pytest.raises(ValueError):
        scorer.score_signals([])


def test_scorer_invalid_label_raises(scorer: SignalScorer) -> None:
    with pytest.raises(ValueError):
        scorer.score_signals([("STRONG_BUY", 1.0)])


def test_scorer_weighted(scorer: SignalScorer) -> None:
    # SELL has higher weight → even though 1 SELL vs 1 BUY count, SELL wins
    signals = [("SELL", 3.0), ("BUY", 1.0)]  # sell=3/4=0.75 → SELL
    final, confidence = scorer.score_signals(signals)
    assert final == "SELL"
    assert confidence == pytest.approx(0.75)


def test_scorer_custom_hold_threshold(scorer: SignalScorer) -> None:
    # confidence = 0.6: HOLD under a strict 0.65 threshold, BUY under 0.5.
    signals = [("BUY", 3.0), ("SELL", 2.0)]
    strict, _ = scorer.score_signals(signals, hold_threshold=0.65)
    assert strict == "HOLD"
    loose, _ = scorer.score_signals(signals, hold_threshold=0.5)
    assert loose == "BUY"


def test_scorer_default_threshold_unchanged(scorer: SignalScorer) -> None:
    # Passing None must reproduce the legacy 0.55 global threshold behaviour.
    signals = [("BUY", 1.0), ("SELL", 1.0)]  # 0.5 < 0.55 → HOLD
    final, _ = scorer.score_signals(signals, hold_threshold=None)
    assert final == "HOLD"
