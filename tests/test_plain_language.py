"""Tests for the plain-language summary generator.

Fully offline: builds ``RecommendationResult`` objects directly and asserts on
the everyday-English wording produced by the plain-language helpers. The wording
is drawn from variant pools, so tests assert on the *guaranteed keyword* each pool
shares (documented in :mod:`recommendations.plain_language`) rather than an exact
sentence — that keeps them robust to which variant the hash happens to pick.
"""

from __future__ import annotations

from recommendations.base_engine import RecommendationResult
from recommendations.plain_language import (
    _driver,
    _read_indicators,
    _seed,
    plain_language_consensus,
    plain_language_summary,
)


def _result(signal: str, confidence: float, timeframe: str = "Short term", **indicators):
    return RecommendationResult(
        ticker="TEST.NS",
        signal=signal,
        confidence=confidence,
        reasons=[],
        indicator_values=indicators,
        timeframe=timeframe,
    )


# A "pullback in an uptrend" snapshot: fast average above slow, but momentum
# (MACD histogram) has rolled negative.
_PULLBACK = dict(
    RSI_14=48.0,
    SMA_10=818.9,
    SMA_30=814.7,
    EMA_9=818.8,
    EMA_21=816.7,
    MACD_Histogram=-0.03,
    BB_Upper=830.0,
    BB_Middle=815.0,
    BB_Lower=800.0,
    Close=818.0,
)


# ── Structure ─────────────────────────────────────────────────────────────────

def test_always_returns_nonempty_string_for_every_signal():
    for sig in ("BUY", "SELL", "HOLD"):
        text = plain_language_summary(_result(sig, 0.6, **_PULLBACK))
        assert isinstance(text, str) and text.strip()
        assert text.endswith(".")


def test_deterministic_same_input_same_output():
    a = plain_language_summary(_result("BUY", 0.7, **_PULLBACK))
    b = plain_language_summary(_result("BUY", 0.7, **_PULLBACK))
    assert a == b


# ── Timeframe anchoring (the fix for identical side-by-side cards) ─────────────

def test_each_timeframe_names_its_horizon():
    intraday = plain_language_summary(_result("BUY", 0.7, "Intraday", **_PULLBACK))
    short = plain_language_summary(_result("BUY", 0.7, "Short term", **_PULLBACK))
    long = plain_language_summary(_result("BUY", 0.7, "Long term", **_PULLBACK))
    assert "session" in intraday
    assert "week" in short or "day" in short
    assert "month" in long


def test_same_call_different_timeframes_read_differently():
    """The core bug: two identical BUY reads on different horizons must differ."""
    intraday = plain_language_summary(_result("BUY", 0.7, "Intraday", **_PULLBACK))
    short = plain_language_summary(_result("BUY", 0.7, "Short term", **_PULLBACK))
    assert intraday != short


def test_unknown_timeframe_omits_horizon_cleanly():
    text = plain_language_summary(_result("BUY", 0.7, timeframe="", **_PULLBACK))
    assert isinstance(text, str) and text.strip()
    assert "  " not in text and " ." not in text  # no gap left by empty horizon


# ── Phrasing diversity ────────────────────────────────────────────────────────

def test_wording_varies_across_stocks():
    """Different tickers with the same reading should not all read identically."""
    summaries = set()
    for i in range(12):
        r = RecommendationResult(
            ticker=f"STK{i}.NS", signal="BUY", confidence=0.7,
            indicator_values=_PULLBACK, timeframe="Short term",
        )
        summaries.add(plain_language_summary(r))
    assert len(summaries) > 1


# ── Confidence banding ────────────────────────────────────────────────────────

def test_strong_signal_is_not_hedged():
    text = plain_language_summary(_result("BUY", 0.8, **_PULLBACK))
    assert "mixed" not in text.lower()


def test_weak_signal_is_hedged_as_mixed():
    text = plain_language_summary(_result("SELL", 0.4, **_PULLBACK))
    assert "mixed" in text.lower()


# ── Plain-terms drivers (tested on the driver clause directly) ────────────────

def test_selling_pressure_surfaces_in_plain_terms():
    read = _read_indicators(_result("SELL", 0.6, **_PULLBACK))
    driver = _driver(read, _seed(_result("SELL", 0.6, **_PULLBACK), read))
    assert "sell" in driver.lower()


def test_buying_interest_surfaces_in_plain_terms():
    ind = {**_PULLBACK, "MACD_Histogram": 0.05}
    r = _result("BUY", 0.6, **ind)
    read = _read_indicators(r)
    driver = _driver(read, _seed(r, read))
    assert "buy" in driver.lower()


def test_downtrend_reads_as_down():
    ind = {**_PULLBACK, "SMA_10": 810.0, "SMA_30": 820.0}
    r = _result("SELL", 0.7, **ind)
    read = _read_indicators(r)
    driver = _driver(read, _seed(r, read))
    assert "down" in driver.lower()


def test_ema_used_when_sma_absent():
    ind = {"EMA_9": 820.0, "EMA_21": 810.0, "MACD_Histogram": 0.05}
    r = _result("BUY", 0.7, **ind)
    read = _read_indicators(r)
    driver = _driver(read, _seed(r, read))
    assert "up" in driver.lower()


def test_overbought_surfaces_in_driver():
    ind = {**_PULLBACK, "RSI_14": 78.0, "MACD_Histogram": 0.05}
    r = _result("BUY", 0.7, **ind)
    read = _read_indicators(r)
    driver = _driver(read, _seed(r, read))
    assert "overbought" in driver.lower()


# ── Takeaways ─────────────────────────────────────────────────────────────────

def test_sell_in_uptrend_suggests_buying_the_dip():
    text = plain_language_summary(_result("SELL", 0.6, **_PULLBACK))
    assert "dip" in text.lower()


def test_overbought_buy_warns_against_chasing():
    ind = {**_PULLBACK, "RSI_14": 78.0, "Close": 829.0, "MACD_Histogram": 0.05}
    text = plain_language_summary(_result("BUY", 0.7, **ind))
    assert "chase" in text.lower()


def test_hold_advises_waiting():
    text = plain_language_summary(_result("HOLD", 0.3, **_PULLBACK))
    assert "wait" in text.lower()


# ── Robustness ────────────────────────────────────────────────────────────────

def test_missing_indicators_do_not_raise_and_still_summarise():
    text = plain_language_summary(_result("HOLD", 0.5))
    assert isinstance(text, str) and text.strip()


def test_nan_indicators_are_ignored_gracefully():
    ind = {"RSI_14": float("nan"), "SMA_10": float("nan"), "SMA_30": 814.7}
    text = plain_language_summary(_result("BUY", 0.7, **ind))
    assert isinstance(text, str) and text.strip()


# ── Cross-horizon consensus ───────────────────────────────────────────────────

def test_consensus_rise_now_weaken_later():
    """Bullish near term + bearish long term → the 'rise now, fall later' story."""
    results = {
        "Intraday": _result("BUY", 0.64, "Intraday", **_PULLBACK),
        "Short term": _result("BUY", 0.64, "Short term", **_PULLBACK),
        "Long term": _result("SELL", 0.52, "Long term", **_PULLBACK),
    }
    text = plain_language_consensus(results)
    assert text and "rise now" in text.lower()


def test_consensus_aligned_across_horizons():
    results = {
        "Intraday": _result("BUY", 0.7, "Intraday", **_PULLBACK),
        "Short term": _result("BUY", 0.7, "Short term", **_PULLBACK),
        "Long term": _result("BUY", 0.7, "Long term", **_PULLBACK),
    }
    text = plain_language_consensus(results)
    assert text and "bullish" in text.lower()


def test_consensus_none_when_muddled():
    results = {
        "Intraday": _result("BUY", 0.7, "Intraday", **_PULLBACK),
        "Short term": _result("HOLD", 0.5, "Short term", **_PULLBACK),
        "Long term": _result("HOLD", 0.5, "Long term", **_PULLBACK),
    }
    assert plain_language_consensus(results) is None


def test_consensus_none_with_single_timeframe():
    assert plain_language_consensus({"Short term": _result("BUY", 0.7, **_PULLBACK)}) is None
    assert plain_language_consensus({"Short term": None}) is None
