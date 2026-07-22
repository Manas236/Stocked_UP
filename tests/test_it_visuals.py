"""Tests for the IT detail-view panels (it/visuals.py).

Mirrors test_fmcg_visuals.py. Asserts the panel-set invariants:

* Strictly more panels than the generic 4 (12 total: IT has three macro
  sparklines vs FMCG's two), with the standalone RSI panel replaced by relative
  strength (RSI never appears, relative strength always does).
* Every panel always carries a ``go.Figure`` (real chart or placeholder) - the
  count never shrinks when data is unavailable.
* With no token + no verified fundamentals, the market and fundamental panels
  degrade to placeholders while the data-independent panels (price/MACD/volume/
  signal) stay real.
* Verified fundamentals turn the fundamental panels back on (level vs trend
  titling included).
* The IT USD/INR sparkline reads a *weakening* rupee as a TAILWIND (the sign
  flip vs FMCG).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import it.signals as signals
from config.settings import get_timeframe_profile
from it.data_sources import ITFundamentals, SourceResult
from it.signals import generate_it_signal
from it.visuals import build_panels
from sectors.visuals import macro_sparkline, unavailable_placeholder

_GENERIC_PANEL_COUNT = 4
_NUMERIC_FIELDS = (
    "revenue_growth_cc_pct", "ebit_margin_pct", "attrition_pct",
    "utilization_pct", "deal_tcv_usd_bn", "roe_pct",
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


def _record(*, as_of: str = "2026-03-31", verified: bool = True, **metrics) -> ITFundamentals:
    values = {f: None for f in _NUMERIC_FIELDS}
    values.update(metrics)
    return ITFundamentals(symbol="TCS", as_of_date=as_of, verified=verified, **values)


def _fund_source(*records: ITFundamentals) -> SourceResult:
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
    bundle = generate_it_signal(ohlcv_df, "TCS.NS", profile, token="")
    panels = build_panels(bundle, ohlcv_df, chart_profile=profile)

    assert len(panels) > _GENERIC_PANEL_COUNT
    assert len(panels) == 12
    assert all(isinstance(p.figure, go.Figure) for p in panels)
    assert all(_is_ascii(p.title) for p in panels)


def test_rsi_replaced_by_relative_strength(ohlcv_df: pd.DataFrame) -> None:
    profile = get_timeframe_profile("short")
    bundle = generate_it_signal(ohlcv_df, "TCS.NS", profile, token="")
    titles = [p.title.lower() for p in build_panels(bundle, ohlcv_df, chart_profile=profile)]

    assert not any("rsi" in t for t in titles)
    assert any("relative strength" in t for t in titles)
    assert any("macd" in t for t in titles)
    assert any("volume" in t for t in titles)
    # IT-specific macro panels are present.
    assert any("us 10y" in t for t in titles)
    assert any("nasdaq" in t for t in titles)


def test_unavailable_sources_become_placeholders_not_dropped(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token + no verified fundamentals: market + fundamental panels are
    placeholders with reasons, while data-independent panels stay real."""
    monkeypatch.setattr(
        "it.signals.get_fundamentals",
        lambda symbol: SourceResult(
            name="Fundamentals cache", ok=False, source="CSV",
            reason="No verified quarters (test stub).",
        ),
    )
    profile = get_timeframe_profile("short")
    bundle = generate_it_signal(ohlcv_df, "TCS.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    for title in ("Price", "MACD", "Volume", "Base vs final signal"):
        assert by_title[title].available is True

    for title in ("Relative strength vs NIFTY IT", "Nifty IT sector regime",
                  "FII/DII net flows", "USD/INR", "US 10Y Treasury yield",
                  "NASDAQ-100 index", "Margins & delivery cost", "Growth & deal momentum"):
        panel = by_title[title]
        assert panel.available is False
        assert panel.reason and _is_ascii(panel.reason)
        assert isinstance(panel.figure, go.Figure)  # still a same-footprint figure


def test_verified_fundamentals_enable_those_panels(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record(
        verified=True, ebit_margin_pct=24.5, attrition_pct=13.0,
        revenue_growth_cc_pct=4.0, utilization_pct=86.0, deal_tcv_usd_bn=10.0, roe_pct=50.0,
    )
    monkeypatch.setattr(signals, "get_fundamentals", lambda symbol: _fund_source(record))

    profile = get_timeframe_profile("short")
    bundle = generate_it_signal(ohlcv_df, "TCS.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    assert by_title["Margins & delivery cost"].available is True
    assert by_title["Growth & deal momentum"].available is True
    # A single verified quarter => level mode, labeled as such (not "trend").
    assert "level" in by_title["Margins & delivery cost"].figure.layout.title.text.lower()


def test_two_verified_quarters_retitle_panels_as_trend(
    ohlcv_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """>=2 close verified quarters => fundamental panels render as 'trend'."""
    hist = _fund_source(
        _record(as_of="2025-12-31", verified=True, ebit_margin_pct=24.0,
                revenue_growth_cc_pct=3.0, roe_pct=48.0),
        _record(as_of="2026-03-31", verified=True, ebit_margin_pct=24.5,
                revenue_growth_cc_pct=4.0, roe_pct=50.0),
    )
    monkeypatch.setattr(signals, "get_fundamentals", lambda symbol: hist)

    profile = get_timeframe_profile("short")
    bundle = generate_it_signal(ohlcv_df, "TCS.NS", profile, token="")
    by_title = {p.title: p for p in build_panels(bundle, ohlcv_df, chart_profile=profile)}

    mg, gr = by_title["Margins & delivery cost"], by_title["Growth & deal momentum"]
    assert mg.available and gr.available
    assert "trend" in mg.figure.layout.title.text.lower()
    assert "trend" in gr.figure.layout.title.text.lower()


# ── The IT USD/INR sign flip vs FMCG ─────────────────────────────────────────

def test_it_usdinr_sparkline_reads_weakening_rupee_as_tailwind() -> None:
    """IT flips USD/INR vs FMCG: a rising USD/INR (weak rupee) is an export
    tailwind, so the panel wording must say 'tailwind', not 'headwind'."""
    fx = pd.Series([88.0, 88.6], index=pd.date_range("2026-07-01", periods=2))
    fig = macro_sparkline(
        fx, title_prefix="USD/INR", trace_name="USD/INR", yaxis_title="USD/INR",
        color="#4fc3f7", rising_word="rupee weakening (export-revenue tailwind)",
        falling_word="rupee strengthening (export-revenue headwind)", change=0.6,
    )
    assert isinstance(fig, go.Figure) and _is_ascii(fig.layout.title.text)
    assert "tailwind" in fig.layout.title.text.lower()


def test_placeholder_carries_reason_and_is_ascii() -> None:
    fig = unavailable_placeholder("Margins & delivery cost", "no verified quarters (seed data)", 300)
    text = fig.layout.annotations[0].text
    assert "Data unavailable" in text and _is_ascii(text)
    assert fig.layout.height == 300
