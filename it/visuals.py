"""IT detail-view panels (thin sector declaration).

The IT detail view has its OWN visualization set, strictly larger than the
generic 4-panel view (candlestick, RSI, MACD, volume): the standalone RSI panel
is replaced by *Relative Strength vs NIFTY IT*; candlestick, MACD, and volume are
kept; and IT-specific panels are added - regime gauge, FII/DII, three macro
sparklines (USD/INR, US 10Y, NASDAQ-100), and two fundamentals panels (margins &
delivery cost, growth & deal momentum) - plus the base-vs-final signal. 12 panels.

This module is a **thin declaration** over :mod:`sectors.visuals`: it binds the
shared pure chart builders (baking in the ``NIFTY IT`` index label and the IT
sparkline wording), declares the axis-group specs for its two fundamentals
panels, and assembles the ordered panel list. Every panel always gets a figure
(a real chart or a same-footprint "data unavailable" placeholder), so the panel
count is stable regardless of which sources were available.

All displayed strings are ASCII (the Windows cp1252 console cannot encode the
fancy dashes/arrows).
"""

from __future__ import annotations

from typing import List

import pandas as pd
import plotly.graph_objects as go

from config.settings import TimeframeProfile
from indicators.trend import calculate_macd
from it.signals import ITSignalResult
from sectors.visuals import (
    AxisGroup,
    Panel,
    TrendGroup,
    base_vs_final_signal_chart,
    build_price_figure,
    coerce_series,
    fii_dii_flow_bars,
    fundamentals_level_chart,
    fundamentals_panel,
    fundamentals_trend_chart,
    layout_panels,
    macro_sparkline,
    relative_strength_chart,
    safe_panel,
    sector_regime_gauge,
    _find_overlay,
    _find_source,
    _overlay_available,
    _overlay_reason,
)
from ui.charts import macd_chart, volume_chart

# Panel heights (placeholders reuse the height of the panel they stand in for so
# the grid footprint is identical whether data is present or not).
_H_PRICE = 450
_H_RS = 250
_H_MACD = 270
_H_VOLUME = 220
_H_REGIME = 250
_H_FLOWS = 250
_H_SPARK = 220
_H_FUND = 300
_H_SIGNAL = 250

_LOG = "it"


# ── Fundamentals axis-group specs (drive the two fundamentals panels) ─────────

# Margins & delivery cost: EBIT margin (higher better) and attrition (lower
# better), both in %, on one axis.
_MARGIN_LEVEL = [
    AxisGroup(
        name="EBIT margin / attrition (%)", axis_title="%",
        metrics=(("EBIT margin", "ebit_margin_pct"), ("Attrition", "attrition_pct")),
        color="#90caf9",
    ),
]
_MARGIN_TREND = [
    TrendGroup(
        axis_title="%",
        metrics=(("EBIT margin", "ebit_margin_pct", "#90caf9"),
                 ("Attrition", "attrition_pct", "#ff8a65")),
    ),
]

# Growth & deal momentum: CC revenue growth / utilization / RoE (%) on the primary
# axis; deal TCV (USD bn, different scale) on the secondary axis.
_GROWTH_LEVEL = [
    AxisGroup(
        name="Growth / utilization / RoE (%)", axis_title="%",
        metrics=(("Revenue gr. (CC)", "revenue_growth_cc_pct"),
                 ("Utilization", "utilization_pct"), ("RoE", "roe_pct")),
        color="#a5d6a7",
    ),
    AxisGroup(
        name="Deal TCV (USD bn)", axis_title="USD bn",
        metrics=(("Deal TCV", "deal_tcv_usd_bn"),),
        color="#ce93d8", secondary=True, text_fmt="{:.2f}",
    ),
]
_GROWTH_TREND = [
    TrendGroup(
        axis_title="%",
        metrics=(("Revenue gr. (CC)", "revenue_growth_cc_pct", "#a5d6a7"),
                 ("Utilization", "utilization_pct", "#80cbc4"),
                 ("RoE", "roe_pct", "#f48fb1")),
    ),
    TrendGroup(
        axis_title="USD bn",
        metrics=(("Deal TCV", "deal_tcv_usd_bn", "#ce93d8"),),
        secondary=True, dash="dot",
    ),
]


def _margins_level(record, *, title: str) -> go.Figure:
    return fundamentals_level_chart(record, title=title, height=_H_FUND, groups=_MARGIN_LEVEL)


def _margins_trend(history, *, title: str) -> go.Figure:
    return fundamentals_trend_chart(history, title=title, height=_H_FUND, groups=_MARGIN_TREND)


def _growth_level(record, *, title: str) -> go.Figure:
    return fundamentals_level_chart(record, title=title, height=_H_FUND, groups=_GROWTH_LEVEL)


def _growth_trend(history, *, title: str) -> go.Figure:
    return fundamentals_trend_chart(history, title=title, height=_H_FUND, groups=_GROWTH_TREND)


# ── Panel assembly (pure: returns figures, never raises) ─────────────────────

def build_panels(
    bundle: ITSignalResult,
    stock_df: pd.DataFrame,
    *,
    chart_profile: TimeframeProfile,
    show_bollinger: bool = True,
    overlay_niftyit: bool = True,
) -> List[Panel]:
    """Assemble the ordered IT panel set from the signal audit envelopes.

    Every panel is always produced (real chart or placeholder), so the panel
    count is stable regardless of which data sources were available.

    Returns:
        Ordered list of :class:`Panel` (12 panels): price, relative strength,
        MACD, volume, regime gauge, FII/DII, USD/INR, US 10Y, NASDAQ-100, margins
        & delivery cost, growth & deal momentum, base-vs-final signal.
    """
    ticker = bundle.result.ticker
    it_source = _find_source(bundle, "NIFTY IT candles")
    flows_source = _find_source(bundle, "FII/DII net flows")
    fx_source = _find_source(bundle, "USD/INR rate")
    us10y_source = _find_source(bundle, "US 10Y Treasury yield")
    nasdaq_source = _find_source(bundle, "NASDAQ-100 index")
    fund_source = _find_source(bundle, "Fundamentals cache")
    rs_ov = _find_overlay(bundle, "relative_strength")
    regime_ov = _find_overlay(bundle, "regime_gate")
    flows_ov = _find_overlay(bundle, "flows")
    fx_ov = _find_overlay(bundle, "usdinr")
    us10y_ov = _find_overlay(bundle, "us10y")
    nasdaq_ov = _find_overlay(bundle, "nasdaq")

    panels: List[Panel] = []

    # 1. Price (candlestick + SMA + optional BB + optional rebased NIFTY IT).
    panels.append(safe_panel(
        "Price", _H_PRICE, True, None,
        lambda: build_price_figure(
            stock_df, ticker, chart_profile, show_bollinger=show_bollinger,
            index_source=it_source, index_label="NIFTY IT", overlay_index=overlay_niftyit),
        log_label=_LOG,
    ))

    # 2. Relative strength vs NIFTY IT (replaces the standalone RSI panel).
    panels.append(safe_panel(
        "Relative strength vs NIFTY IT", _H_RS,
        _overlay_available(rs_ov), _overlay_reason(rs_ov),
        lambda: relative_strength_chart(
            stock_df["close"], it_source.data["close"], index_label="NIFTY IT",
            lookback=20, height=_H_RS),
        log_label=_LOG,
    ))

    # 3. MACD (kept from the generic view).
    panels.append(safe_panel(
        "MACD", _H_MACD, True, None,
        lambda: macd_chart(calculate_macd(
            stock_df, chart_profile.macd_fast, chart_profile.macd_slow, chart_profile.macd_signal)),
        log_label=_LOG,
    ))

    # 4. Volume (kept from the generic view).
    panels.append(safe_panel("Volume", _H_VOLUME, True, None,
                             lambda: volume_chart(stock_df), log_label=_LOG))

    # 5. Nifty IT sector-regime gauge.
    panels.append(safe_panel(
        "Nifty IT sector regime", _H_REGIME,
        _overlay_available(regime_ov), _overlay_reason(regime_ov),
        lambda: sector_regime_gauge(
            regime_ov.raw["close"], regime_ov.raw["sma_long"], regime_ov.raw["sma_short"],
            regime_ov.hint, regime_label="Nifty IT", height=_H_REGIME),
        log_label=_LOG,
    ))

    # 6. FII/DII net-flow bars.
    panels.append(safe_panel(
        "FII/DII net flows", _H_FLOWS,
        _overlay_available(flows_ov), _overlay_reason(flows_ov),
        lambda: fii_dii_flow_bars(flows_source.data, height=_H_FLOWS),
        log_label=_LOG,
    ))

    # 7. USD/INR sparkline (IT reading: a weakening rupee is an EXPORT TAILWIND -
    # the opposite sign to FMCG). One observation still renders.
    fx_series = (coerce_series(fx_source.data, ("usdinr", "rate", "value"))
                 if fx_source is not None and fx_source.ok else pd.Series(dtype="float64"))
    panels.append(safe_panel(
        "USD/INR", _H_SPARK, not fx_series.empty, _overlay_reason(fx_ov),
        lambda: macro_sparkline(
            fx_series, title_prefix="USD/INR", trace_name="USD/INR", yaxis_title="USD/INR",
            color="#4fc3f7", rising_word="rupee weakening (export-revenue tailwind)",
            falling_word="rupee strengthening (export-revenue headwind)",
            change=getattr(fx_ov, "raw", None), height=_H_SPARK),
        log_label=_LOG,
    ))

    # 8. US 10Y sparkline (rising = client-budget headwind). FRED returns a multi-
    # point series, so a direction is usually available on the first fetch.
    us10y_series = (coerce_series(us10y_source.data, ("us10y", "value", "dgs10", "yield", "rate"))
                    if us10y_source is not None and us10y_source.ok else pd.Series(dtype="float64"))
    panels.append(safe_panel(
        "US 10Y Treasury yield", _H_SPARK, not us10y_series.empty, _overlay_reason(us10y_ov),
        lambda: macro_sparkline(
            us10y_series, title_prefix="US 10Y", trace_name="US 10Y", yaxis_title="Yield (%)",
            color="#ffb74d", rising_word="rising (tighter conditions / client-budget headwind)",
            falling_word="falling (easier conditions tailwind)",
            change=getattr(us10y_ov, "raw", None), single_unit="%", height=_H_SPARK),
        log_label=_LOG,
    ))

    # 9. NASDAQ-100 sparkline (rising = tech-demand tailwind).
    nasdaq_series = (coerce_series(nasdaq_source.data, ("nasdaq", "close", "value"))
                     if nasdaq_source is not None and nasdaq_source.ok else pd.Series(dtype="float64"))
    panels.append(safe_panel(
        "NASDAQ-100 index", _H_SPARK, not nasdaq_series.empty, _overlay_reason(nasdaq_ov),
        lambda: macro_sparkline(
            nasdaq_series, title_prefix="NASDAQ-100", trace_name="NASDAQ-100", yaxis_title="Index",
            color="#81c784", rising_word="rising (tech-demand tailwind)",
            falling_word="falling (tech-demand headwind)",
            change=getattr(nasdaq_ov, "raw", None), height=_H_SPARK),
        log_label=_LOG,
    ))

    # 10. Margins & delivery cost: trend (>=2 close verified quarters) or level.
    panels.append(fundamentals_panel(
        fund_source, "Margins & delivery cost", _H_FUND,
        ("ebit_margin_pct", "attrition_pct"),
        _margins_level, _margins_trend, log_label=_LOG,
    ))

    # 11. Growth & deal momentum: trend or level.
    panels.append(fundamentals_panel(
        fund_source, "Growth & deal momentum", _H_FUND,
        ("revenue_growth_cc_pct", "utilization_pct", "deal_tcv_usd_bn", "roe_pct"),
        _growth_level, _growth_trend, log_label=_LOG,
    ))

    # 12. Base technical vs final IT signal (always available).
    panels.append(safe_panel(
        "Base vs final signal", _H_SIGNAL, True, None,
        lambda: base_vs_final_signal_chart(
            bundle.base_signal, bundle.base_confidence,
            bundle.result.signal, bundle.result.confidence,
            sector_label="IT", height=_H_SIGNAL),
        log_label=_LOG,
    ))

    return panels


def render_panels(
    bundle: ITSignalResult,
    stock_df: pd.DataFrame,
    *,
    chart_profile: TimeframeProfile,
    show_bollinger: bool = True,
    overlay_niftyit: bool = True,
    columns: int = 2,
) -> List[Panel]:
    """Lay out the full IT panel set in Streamlit (price full-width, rest gridded).

    Returns the assembled panels so callers (e.g. diagnostics) can inspect what
    was rendered vs placeheld.
    """
    panels = build_panels(
        bundle, stock_df, chart_profile=chart_profile,
        show_bollinger=show_bollinger, overlay_niftyit=overlay_niftyit,
    )
    return layout_panels(panels, columns=columns)
