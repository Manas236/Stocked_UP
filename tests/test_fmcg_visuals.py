"""Tests for the FMCG detail-view panels (fmcg/visuals.py).

Mirrors test_banking_visuals.py. Asserts the panel-set invariants:

* Strictly more panels than the generic 4 (11 total), with the standalone RSI
  panel replaced by relative strength (RSI never appears, relative strength
  always does).
* Every panel always carries a ``go.Figure`` (real chart or placeholder) — the
  count never shrinks when data is unavailable.
* Availability is read from the signal envelopes: with no token + no verified
  fundamentals, the market and fundamental panels degrade to placeholders
  while the data-independent panels (price/MACD/volume/signal) stay real.
* Verified fundamentals turn the fundamental panels back on (level vs trend
  titling included).
* Pure chart builders return ``go.Figure`` with ASCII titles and no Streamlit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import fmcg.signals as signals
from fmcg.data_sources import FMCGFundamentals, SourceResult
from fmcg.signals import generate_fmcg_signal
from fmcg.visuals import (
    base_vs_final_signal_chart,
    build_panels,
    cpi_sparkline,
    growth_franchise_chart,
    margins_chart,
    relative_strength_chart,
    sector_regime_gauge,
    unavailable_placeholder,
    usdinr_sparkline,
)
from config.settings import get_timeframe_profile

_GENERIC_PANEL_COUNT = 4
_NUMERIC_FIELDS = (
    "volume_growth_pct", "revenue_growth_yoy_pct", "gross_margin_pct",
    "ebitda_margin_pct", "ad_spend_pct", "roce_pct", "roe_pct",
)


@pytest.fixture()
def ohlcv_df() -> pd.DataFrame:
    rng = np.random.default_rng(seed=7)
    close = 500.0 + np.cumsum(rng.normal(0.5, 8, 200))
    return pd.DataFrame(
        {"open": close, "high": close + 6, "low": close - 6, "close": close,
         "volume": rng.integers(50_000, 800_000, 200).astype(float)},
        index=pd.date_range("2023-01-01", periods=200, freq="D"),
    )


def _record(*, as_of: str = "2026-03-31", verified: bool = True, **metrics) -> FMCGFundamentals:
    values = {f: None for f in _NUMERIC_FIELDS}
    values.update(metrics)
    return FMCGFundamentals(symbol="HINDUNILVR", as_of_date=as_of, verified=verified, **values)


def _fund_source(*records: FMCGFundamentals) -> SourceResult:
    """Verified-history envelope (data = list), mirroring get_fundamentals."""
    return SourceResult(
        name="Fundamentals cache", ok=bool(records), data=list(records) or None,
        source="CSV", as_of=records[-1].as_of_date if records else None,
    )


def _is_ascii(text: str) -> bool:
    try:
        (text or "").encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


# ── Panel-set invariants ─────────────────────────────────────────────────────

def test_panel_count_strictly_greater_than_generic(ohlcv_df: pd.DataFrame) -> None:
    profile = get_timeframe_profile("short")
    bundle = generate_fmcg_signal(ohlcv_df, "HINDUNILVR.NS", profile, token="")
    panels = build_panels(bundle, ohlcv_df, chart_profile=profile)

    assert len(panels) > _GENERIC_PANEL_COUNT
    assert len(panels) == 11
    assert all(isinstance(p.figure, go.Figure) for p in panels)
    assert all(_is_ascii(p.title) for p in panels)


def test_rsi_replaced_by_relative_strength(ohlcv_df: pd.DataFrame) -> None:
    profile = get_timeframe_profile("short")
    bundle = generate_fmcg_signal(ohlcv_df, "HINDUNILVR.NS", profile, token="")
    titles = [p.title.lower() for p in build_panels(bundle, ohlcv_df, chart_profile=profile)]

    assert not any("rsi" in t for t in titles)
    assert any("relative strength" in t for t in titles)
    # The kept generic panels survive.
    assert any("macd" in t for t in titles)
    assert any("volume" in t for t in titles)


def test_unavailable_sources_become_placeholders_not_dropped(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token + no verified fundamentals: market + fundamental panels are
    placeholders with reasons, while data-independent panels stay real.

    The fundamentals skip is stubbed: the shipped cache carries verified
    quarters, so the real loader would make those panels available."""
    monkeypatch.setattr(
        "fmcg.signals.get_fundamentals",
        lambda symbol: SourceResult(
            name="Fundamentals cache", ok=False, source="CSV",
            reason="No verified quarters (test stub).",
        ),
    )
    profile = get_timeframe_profile("short")
    bundle = generate_fmcg_signal(ohlcv_df, "HINDUNILVR.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    for title in ("Price", "MACD", "Volume", "Base vs final signal"):
        assert by_title[title].available is True

    for title in ("Relative strength vs NIFTY FMCG", "Nifty FMCG sector regime",
                  "FII/DII net flows", "CPI inflation", "USD/INR",
                  "Margins & input costs", "Growth & franchise"):
        panel = by_title[title]
        assert panel.available is False
        assert panel.reason and _is_ascii(panel.reason)
        assert isinstance(panel.figure, go.Figure)  # still a same-footprint figure


def test_verified_fundamentals_enable_those_panels(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record(
        verified=True, volume_growth_pct=6.0, revenue_growth_yoy_pct=8.0,
        gross_margin_pct=48.0, ebitda_margin_pct=23.7, roce_pct=30.0,
    )
    monkeypatch.setattr(signals, "get_fundamentals", lambda symbol: _fund_source(record))

    profile = get_timeframe_profile("short")
    bundle = generate_fmcg_signal(ohlcv_df, "HINDUNILVR.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    assert by_title["Margins & input costs"].available is True
    assert by_title["Growth & franchise"].available is True
    # A single verified quarter => level mode, labeled as such (not "trend").
    assert "level" in by_title["Margins & input costs"].figure.layout.title.text.lower()


def test_two_verified_quarters_retitle_panels_as_trend(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """>=2 close verified quarters => fundamental panels render as 'trend'."""
    hist = _fund_source(
        _record(as_of="2025-12-31", verified=True, volume_growth_pct=4.0,
                revenue_growth_yoy_pct=6.0, ebitda_margin_pct=23.3),
        _record(as_of="2026-03-31", verified=True, volume_growth_pct=6.0,
                revenue_growth_yoy_pct=8.0, ebitda_margin_pct=23.7),
    )
    monkeypatch.setattr(signals, "get_fundamentals", lambda symbol: hist)

    profile = get_timeframe_profile("short")
    bundle = generate_fmcg_signal(ohlcv_df, "HINDUNILVR.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    mg, gr = by_title["Margins & input costs"], by_title["Growth & franchise"]
    assert mg.available and gr.available
    assert "trend" in mg.figure.layout.title.text.lower()
    assert "trend" in gr.figure.layout.title.text.lower()


# ── Pure chart builders ──────────────────────────────────────────────────────

def test_relative_strength_chart_returns_figure() -> None:
    idx = pd.date_range("2023-01-01", periods=60, freq="D")
    stock = pd.Series(np.linspace(100, 130, 60), index=idx)
    fmcg_idx = pd.Series(np.linspace(100, 110, 60), index=idx)
    fig = relative_strength_chart(stock, fmcg_idx, lookback=20)
    assert isinstance(fig, go.Figure) and len(fig.data) >= 1
    assert _is_ascii(fig.layout.title.text)
    assert "fmcg" in fig.layout.title.text.lower()


def test_sector_regime_gauge_returns_indicator() -> None:
    fig = sector_regime_gauge(close=60000.0, sma_long=58000.0, sma_short=59000.0, hint="bullish")
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "indicator"


def test_cpi_and_usdinr_sparklines_return_figures() -> None:
    cpi = pd.Series([5.1, 4.8, 4.5], index=pd.date_range("2026-01-01", periods=3, freq="MS"))
    fig_cpi = cpi_sparkline(cpi, change_pp=-0.6)
    assert isinstance(fig_cpi, go.Figure) and _is_ascii(fig_cpi.layout.title.text)
    assert "tailwind" in fig_cpi.layout.title.text.lower()  # moderating CPI reads bullish

    fx = pd.Series([88.0, 88.6], index=pd.date_range("2026-07-01", periods=2))
    fig_fx = usdinr_sparkline(fx, change=0.6)
    assert isinstance(fig_fx, go.Figure) and _is_ascii(fig_fx.layout.title.text)
    assert "weakening" in fig_fx.layout.title.text.lower()  # rising USD/INR reads bearish


def test_fundamentals_charts_return_figures() -> None:
    rec = _record(verified=True, volume_growth_pct=6.0, revenue_growth_yoy_pct=8.0,
                  gross_margin_pct=48.0, ebitda_margin_pct=23.7, ad_spend_pct=10.0,
                  roce_pct=30.0, roe_pct=22.0)
    mg = margins_chart(rec)
    gr = growth_franchise_chart(rec)
    assert isinstance(mg, go.Figure) and _is_ascii(mg.layout.title.text)
    assert isinstance(gr, go.Figure) and _is_ascii(gr.layout.title.text)
    assert "level" in mg.layout.title.text.lower()  # labeled as level, not trend


def test_base_vs_final_signal_chart() -> None:
    fig = base_vs_final_signal_chart("BUY", 0.7, "HOLD", 0.55)
    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) == 2  # Base vs Final bars
    assert _is_ascii(fig.layout.title.text)
    assert "fmcg" in fig.layout.title.text.lower()


def test_placeholder_carries_reason_and_is_ascii() -> None:
    fig = unavailable_placeholder("Margins & input costs", "fundamentals row is unverified (seed data)", 300)
    assert isinstance(fig, go.Figure)
    text = fig.layout.annotations[0].text
    assert "Data unavailable" in text and "unverified" in text
    assert _is_ascii(text)
    assert fig.layout.height == 300
