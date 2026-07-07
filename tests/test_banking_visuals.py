"""Tests for the banking detail-view panels (banking/visuals.py).

Asserts the panel-set invariants the spec cares about:

* Strictly more panels than the generic 4, with the standalone RSI panel
  replaced by relative strength (RSI never appears, relative strength always
  does).
* Every panel always carries a ``go.Figure`` (real chart or placeholder) — the
  count never shrinks when data is unavailable.
* Availability is read from the Step-2 envelopes: with no token + unverified
  seed fundamentals, the market and fundamental panels degrade to placeholders
  while the data-independent panels (price/MACD/volume/signal) stay real.
* Verified fundamentals turn the fundamental panels back on.
* Pure chart builders return ``go.Figure`` with ASCII titles and no Streamlit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import banking.signals as signals
from banking.data_sources import BankFundamentals, SourceResult
from banking.signals import generate_banking_signal
from banking.visuals import (
    asset_quality_chart,
    base_vs_final_signal_chart,
    build_panels,
    fii_dii_flow_bars,
    funding_franchise_chart,
    gsec_yield_sparkline,
    relative_strength_chart,
    sector_regime_gauge,
    unavailable_placeholder,
)
from config.settings import get_timeframe_profile

_GENERIC_PANEL_COUNT = 4
_NUMERIC_FIELDS = (
    "nim_pct", "casa_ratio_pct", "deposit_growth_yoy_pct", "credit_growth_yoy_pct",
    "gnpa_pct", "nnpa_pct", "slippage_rate_pct", "pcr_pct", "roa_pct", "roe_pct",
    "car_pct", "cet1_pct", "cost_to_income_pct", "repo_linked_loan_share_pct",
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


def _record(*, as_of: str = "2025-03-31", verified: bool = True, **metrics) -> BankFundamentals:
    values = {f: None for f in _NUMERIC_FIELDS}
    values.update(metrics)
    return BankFundamentals(symbol="HDFCBANK", as_of_date=as_of, verified=verified, **values)


def _fund_source(*records: BankFundamentals) -> SourceResult:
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
    bundle = generate_banking_signal(ohlcv_df, "HDFCBANK.NS", profile, token="")
    panels = build_panels(bundle, ohlcv_df, chart_profile=profile)

    assert len(panels) > _GENERIC_PANEL_COUNT
    assert len(panels) == 10
    assert all(isinstance(p.figure, go.Figure) for p in panels)
    assert all(_is_ascii(p.title) for p in panels)


def test_rsi_replaced_by_relative_strength(ohlcv_df: pd.DataFrame) -> None:
    profile = get_timeframe_profile("short")
    bundle = generate_banking_signal(ohlcv_df, "HDFCBANK.NS", profile, token="")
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

    The fundamentals skip is stubbed: the shipped cache now carries verified
    quarters, so the real loader would make those panels available."""
    monkeypatch.setattr(
        "banking.signals.get_fundamentals",
        lambda symbol: SourceResult(
            name="Fundamentals cache", ok=False, source="CSV",
            reason="No verified quarters (test stub).",
        ),
    )
    profile = get_timeframe_profile("short")
    bundle = generate_banking_signal(ohlcv_df, "HDFCBANK.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    for title in ("Price", "MACD", "Volume", "Base vs final signal"):
        assert by_title[title].available is True

    for title in ("Relative strength vs NIFTY BANK", "Bank Nifty sector regime",
                  "FII/DII net flows", "10Y G-Sec yield", "Asset quality", "Funding & franchise"):
        panel = by_title[title]
        assert panel.available is False
        assert panel.reason and _is_ascii(panel.reason)
        assert isinstance(panel.figure, go.Figure)  # still a same-footprint figure


def test_verified_fundamentals_enable_those_panels(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record(
        verified=True, gnpa_pct=2.0, nnpa_pct=0.5, slippage_rate_pct=1.0, pcr_pct=75.0,
        nim_pct=4.0, casa_ratio_pct=42.0, deposit_growth_yoy_pct=12.0, credit_growth_yoy_pct=14.0,
    )
    monkeypatch.setattr(signals, "get_fundamentals", lambda symbol: _fund_source(record))

    profile = get_timeframe_profile("short")
    bundle = generate_banking_signal(ohlcv_df, "HDFCBANK.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    assert by_title["Asset quality"].available is True
    assert by_title["Funding & franchise"].available is True
    # A single verified quarter => level mode, labeled as such (not "trend").
    assert "level" in by_title["Asset quality"].figure.layout.title.text.lower()


def test_two_verified_quarters_retitle_panels_as_trend(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """>=2 close verified quarters => fundamental panels render as 'trend'."""
    hist = _fund_source(
        _record(as_of="2024-12-31", verified=True, gnpa_pct=3.0, nim_pct=3.9, casa_ratio_pct=42.0),
        _record(as_of="2025-03-31", verified=True, gnpa_pct=3.4, nim_pct=4.0, casa_ratio_pct=43.0),
    )
    monkeypatch.setattr(signals, "get_fundamentals", lambda symbol: hist)

    profile = get_timeframe_profile("short")
    bundle = generate_banking_signal(ohlcv_df, "HDFCBANK.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    aq, fr = by_title["Asset quality"], by_title["Funding & franchise"]
    assert aq.available and fr.available
    assert "trend" in aq.figure.layout.title.text.lower()
    assert "trend" in fr.figure.layout.title.text.lower()


# ── Pure chart builders ──────────────────────────────────────────────────────

def test_relative_strength_chart_returns_figure() -> None:
    idx = pd.date_range("2023-01-01", periods=60, freq="D")
    stock = pd.Series(np.linspace(100, 130, 60), index=idx)
    bn = pd.Series(np.linspace(100, 110, 60), index=idx)
    fig = relative_strength_chart(stock, bn, lookback=20)
    assert isinstance(fig, go.Figure) and len(fig.data) >= 1
    assert _is_ascii(fig.layout.title.text)


def test_sector_regime_gauge_returns_indicator() -> None:
    fig = sector_regime_gauge(close=48000.0, sma_long=46000.0, sma_short=47000.0, hint="bullish")
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "indicator"


def test_fii_dii_and_gsec_builders_return_figures() -> None:
    flows = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "fii_net": [1, -2, 3, -1, 4]})
    assert isinstance(fii_dii_flow_bars(flows), go.Figure)
    series = pd.Series([7.0, 7.1, 7.2], index=pd.date_range("2024-01-01", periods=3))
    fig = gsec_yield_sparkline(series, change_pp=0.2)
    assert isinstance(fig, go.Figure) and _is_ascii(fig.layout.title.text)


def test_fundamentals_charts_return_figures() -> None:
    rec = _record(verified=True, gnpa_pct=2.0, nnpa_pct=0.5, slippage_rate_pct=1.0, pcr_pct=75.0,
                  nim_pct=4.0, casa_ratio_pct=42.0, deposit_growth_yoy_pct=12.0, credit_growth_yoy_pct=14.0)
    aq = asset_quality_chart(rec)
    fr = funding_franchise_chart(rec)
    assert isinstance(aq, go.Figure) and _is_ascii(aq.layout.title.text)
    assert isinstance(fr, go.Figure) and _is_ascii(fr.layout.title.text)
    assert "level" in aq.layout.title.text.lower()  # labeled as level, not trend


def test_base_vs_final_signal_chart() -> None:
    fig = base_vs_final_signal_chart("BUY", 0.7, "HOLD", 0.55)
    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) == 2  # Base vs Final bars
    assert _is_ascii(fig.layout.title.text)


def test_placeholder_carries_reason_and_is_ascii() -> None:
    fig = unavailable_placeholder("Asset quality", "fundamentals row is unverified (seed data)", 300)
    assert isinstance(fig, go.Figure)
    text = fig.layout.annotations[0].text
    assert "Data unavailable" in text and "unverified" in text
    assert _is_ascii(text)
    assert fig.layout.height == 300
