"""FMCG detail-view panels.

The FMCG detail view has its OWN visualization set, strictly larger than the
generic 4-panel view (candlestick, RSI, MACD, volume). The standalone RSI panel
is replaced by *Relative Strength vs NIFTY FMCG*; candlestick, MACD, and volume
are kept; and seven FMCG-specific panels are added - 11 panels in total.

Structure mirrors ``banking/visuals.py``. Generic, sector-agnostic pieces are
**imported from there and reused, never copied**: the :class:`Panel` record,
:func:`unavailable_placeholder`, and :func:`fii_dii_flow_bars`. The shared
``ui/charts.py`` helpers are likewise imported and reused.

Two layers, kept cleanly separated:

* **Pure chart builders** - every ``*_chart`` / ``*_gauge`` / ``*_sparkline``
  function returns a ``plotly.graph_objects.Figure`` and makes **no** Streamlit
  calls.
* **Panel assembly** - :func:`build_panels` reads the
  :class:`~fmcg.signals.FMCGSignalResult` / ``SourceResult`` envelopes and
  returns an ordered list of :class:`Panel` objects. **Every panel always gets
  a figure**: a real chart when its data is available, or a same-footprint
  "data unavailable (reason)" placeholder otherwise. The count never shrinks.
* :func:`render_panels` is the only Streamlit-touching function here.

All displayed strings are ASCII (the Windows cp1252 console cannot encode the
fancy dashes/arrows).
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from banking.visuals import Panel, fii_dii_flow_bars, unavailable_placeholder
from config.settings import TimeframeProfile
from fmcg.data_sources import FMCGFundamentals, SourceResult, fundamentals_mode
from fmcg.signals import FMCGSignalResult, OverlayOutcome
from indicators.trend import calculate_macd, calculate_sma
from indicators.volatility import calculate_bollinger_bands
from ui.charts import candlestick_chart, macd_chart, volume_chart
from utils.logger import get_logger

logger = get_logger(__name__)

_TEMPLATE = "plotly_dark"
_MARGIN = {"l": 45, "r": 20, "t": 50, "b": 30}
_SIGNAL_COLOR = {"BUY": "#26a69a", "SELL": "#ef5350", "HOLD": "#b0bec5"}

# Panel heights (placeholders reuse the height of the panel they stand in for so
# the grid footprint is identical whether data is present or not).
_H_PRICE = 450
_H_RS = 250
_H_MACD = 270
_H_VOLUME = 220
_H_REGIME = 250
_H_FLOWS = 250
_H_CPI = 220
_H_FX = 220
_H_MARGINS = 300
_H_GROWTH = 300
_H_SIGNAL = 250


def _ascii(text: Optional[str]) -> str:
    """Return *text* with any non-ASCII characters replaced (cp1252-safe)."""
    return (text or "").encode("ascii", "replace").decode("ascii")


# ── Pure chart builders (no Streamlit) ───────────────────────────────────────

def relative_strength_chart(
    stock_close: pd.Series, fmcg_close: pd.Series, *, lookback: int = 20
) -> go.Figure:
    """Plot the stock's relative strength vs NIFTY FMCG (price ratio, rebased to 100).

    Args:
        stock_close: Stock closing-price series (DatetimeIndex).
        fmcg_close: NIFTY FMCG closing-price series (DatetimeIndex).
        lookback: Window (informational; used only in the subtitle).

    Returns:
        A ``go.Figure`` with the rebased ratio line and a 100 reference line.
        Rising above 100 = leading the sector; falling below = lagging.
    """
    joined = pd.concat(
        [stock_close.rename("stock"), fmcg_close.rename("fmcg")], axis=1
    ).dropna()
    ratio = joined["stock"] / joined["fmcg"]
    rebased = ratio / ratio.iloc[0] * 100.0
    color = "#26a69a" if float(rebased.iloc[-1]) >= 100.0 else "#ef5350"

    fig = go.Figure(
        go.Scatter(
            x=rebased.index, y=rebased, mode="lines",
            name="RS (start=100)", line={"color": color, "width": 1.5},
        )
    )
    fig.add_hline(y=100, line_dash="dot", line_color="grey")
    fig.update_layout(
        title="Relative Strength vs NIFTY FMCG (rebased to 100)",
        template=_TEMPLATE, height=_H_RS, margin=_MARGIN,
        yaxis={"title": "Stock / NIFTY FMCG"},
    )
    return fig


def _regime_color(hint: str) -> str:
    """Map a regime hint to a signal colour."""
    return _SIGNAL_COLOR[{"bullish": "BUY", "bearish": "SELL"}.get(hint, "HOLD")]


def sector_regime_gauge(
    close: float, sma_long: float, sma_short: float, hint: str
) -> go.Figure:
    """Gauge of NIFTY FMCG's deviation from its long SMA, coloured by regime.

    Args:
        close: Latest NIFTY FMCG close.
        sma_long: Long-SMA value on the last bar.
        sma_short: Short-SMA value (shown in the subtitle).
        hint: ``"bullish"`` / ``"bearish"`` / ``"neutral"``.

    Returns:
        A ``go.Figure`` gauge: the needle is close-vs-SMA(long) deviation (%),
        with bearish / neutral / bullish zones.
    """
    deviation = (close / sma_long - 1.0) * 100.0 if sma_long else 0.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=deviation,
            number={"suffix": "%", "valueformat": ".2f"},
            title={"text": f"Nifty FMCG regime: {_ascii(hint)}"},
            gauge={
                "axis": {"range": [-10, 10]},
                "bar": {"color": _regime_color(hint)},
                "steps": [
                    {"range": [-10, -1], "color": "#3a2323"},
                    {"range": [-1, 1], "color": "#2b2b2b"},
                    {"range": [1, 10], "color": "#23362b"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "value": 0},
            },
        )
    )
    fig.update_layout(template=_TEMPLATE, height=_H_REGIME, margin=_MARGIN)
    return fig


def cpi_sparkline(series: pd.Series, *, change_pp: Optional[float] = None) -> go.Figure:
    """Sparkline of CPI inflation, annotated with its read for FMCG.

    Args:
        series: Inflation observations (numeric, ordered).
        change_pp: Net change over the window in percentage points; drives the
            "rising/moderating" annotation when provided.

    Returns:
        A ``go.Figure`` line sparkline.
    """
    if change_pp is None and len(series) >= 2:
        change_pp = float(series.iloc[-1] - series.iloc[0])
    if change_pp is None:
        word = (
            f"{float(series.iloc[-1]):.2f} today (direction needs 2+ observations)"
            if len(series) == 1 else "trend n/a"
        )
    elif change_pp > 0:
        word = "rising (input-cost / demand headwind)"
    elif change_pp < 0:
        word = "moderating (margin / volume tailwind)"
    else:
        word = "broadly flat"

    # lines+markers so a single observation still renders visibly.
    fig = go.Figure(
        go.Scatter(x=series.index, y=series, mode="lines+markers", name="CPI",
                   line={"color": "#ffb74d", "width": 1.5}, marker={"size": 7})
    )
    fig.update_layout(
        title=f"CPI inflation - {word}",
        template=_TEMPLATE, height=_H_CPI, margin=_MARGIN,
        yaxis={"title": "CPI (%)"},
    )
    return fig


def usdinr_sparkline(series: pd.Series, *, change: Optional[float] = None) -> go.Figure:
    """Sparkline of the USD/INR rate, annotated with its read for FMCG.

    Args:
        series: Rate observations (numeric, ordered).
        change: Net change over the window in rupees; drives the
            "weakening/strengthening" annotation when provided.

    Returns:
        A ``go.Figure`` line sparkline.
    """
    if change is None and len(series) >= 2:
        change = float(series.iloc[-1] - series.iloc[0])
    if change is None:
        word = (
            f"{float(series.iloc[-1]):.2f} today (direction needs 2+ sessions)"
            if len(series) == 1 else "trend n/a"
        )
    elif change > 0:
        word = "rupee weakening (imported input-cost headwind)"
    elif change < 0:
        word = "rupee strengthening (input-cost tailwind)"
    else:
        word = "broadly flat"

    fig = go.Figure(
        go.Scatter(x=series.index, y=series, mode="lines+markers", name="USD/INR",
                   line={"color": "#4fc3f7", "width": 1.5}, marker={"size": 7})
    )
    fig.update_layout(
        title=f"USD/INR - {word}",
        template=_TEMPLATE, height=_H_FX, margin=_MARGIN,
        yaxis={"title": "USD/INR"},
    )
    return fig


def margins_chart(record: FMCGFundamentals, *, title: Optional[str] = None) -> go.Figure:
    """Bar chart of verified margin & spend LEVELS (gross/EBITDA margin, A&P).

    Used in level / level-gap mode; the trend variant is
    :func:`margins_trend_chart`.

    Args:
        record: A verified :class:`FMCGFundamentals` row.
        title: Figure title; defaults to the level-note title.

    Returns:
        A ``go.Figure`` with the present metrics as labeled bars.
    """
    title = title or "Margins & input costs - levels (trend needs >=2 verified quarters)"
    bars = [
        (label, value)
        for label, value in (
            ("Gross margin", record.gross_margin_pct),
            ("EBITDA margin", record.ebitda_margin_pct),
            ("A&P spend", record.ad_spend_pct),
        )
        if value is not None
    ]
    fig = go.Figure()
    if bars:
        fig.add_trace(
            go.Bar(
                x=[label for label, _ in bars],
                y=[value for _, value in bars],
                name="% of sales", marker_color="#90caf9",
                text=[f"{value:.1f}" for _, value in bars], textposition="outside",
            )
        )
    fig.update_layout(
        title=title,
        template=_TEMPLATE, height=_H_MARGINS, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
        yaxis={"title": "% of sales"},
    )
    return fig


def growth_franchise_chart(record: FMCGFundamentals, *, title: Optional[str] = None) -> go.Figure:
    """Bar chart of verified growth/franchise levels (volume, revenue, returns).

    RoCE/RoE are plotted on a secondary axis (larger scale). Titled as *levels*.

    Args:
        record: A verified :class:`FMCGFundamentals` row.

    Returns:
        A ``go.Figure`` with the present metrics as labeled bars.
    """
    title = title or "Growth & franchise - levels (trend needs >=2 verified quarters)"
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    left = [
        (label, value)
        for label, value in (
            ("Volume gr.", record.volume_growth_pct),
            ("Revenue gr.", record.revenue_growth_yoy_pct),
        )
        if value is not None
    ]
    if left:
        fig.add_trace(
            go.Bar(
                x=[label for label, _ in left],
                y=[value for _, value in left],
                name="Growth YoY (%)", marker_color="#a5d6a7",
                text=[f"{value:.1f}" for _, value in left], textposition="outside",
            ),
            secondary_y=False,
        )
    right = [
        (label, value)
        for label, value in (("RoCE", record.roce_pct), ("RoE", record.roe_pct))
        if value is not None
    ]
    if right:
        fig.add_trace(
            go.Bar(
                x=[label for label, _ in right],
                y=[value for _, value in right],
                name="Returns (%)", marker_color="#ce93d8",
                text=[f"{value:.1f}" for _, value in right], textposition="outside",
            ),
            secondary_y=True,
        )
    fig.update_layout(
        title=title,
        template=_TEMPLATE, height=_H_GROWTH, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    fig.update_yaxes(title_text="Growth YoY (%)", secondary_y=False)
    fig.update_yaxes(title_text="Returns (%)", secondary_y=True)
    return fig


def margins_trend_chart(
    history: List[FMCGFundamentals], *, title: str = "Margins & input costs - trend"
) -> go.Figure:
    """Multi-quarter trend of margin metrics across verified quarters.

    Gross/EBITDA margin and A&P spend are lines (all % of sales); x-axis is the
    as-of date of each verified quarter.
    """
    fig = go.Figure()
    x = [r.as_of_date for r in history]
    for label, field, color in (
        ("Gross margin", "gross_margin_pct", "#90caf9"),
        ("EBITDA margin", "ebitda_margin_pct", "#80cbc4"),
        ("A&P spend", "ad_spend_pct", "#ffcc80"),
    ):
        ys = [getattr(r, field) for r in history]
        if any(v is not None for v in ys):
            fig.add_trace(go.Scatter(
                x=x, y=ys, mode="lines+markers", name=f"{label} (%)",
                line={"color": color}))
    fig.update_layout(
        title=title, template=_TEMPLATE, height=_H_MARGINS, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
        yaxis={"title": "% of sales"},
    )
    return fig


def growth_franchise_trend_chart(
    history: List[FMCGFundamentals], *, title: str = "Growth & franchise - trend"
) -> go.Figure:
    """Multi-quarter trend of growth/franchise metrics across verified quarters.

    Volume and revenue growth are lines on the primary axis; RoCE/RoE on the
    secondary (larger scale). x-axis is each verified quarter's as-of date.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [r.as_of_date for r in history]
    for label, field, color in (
        ("Volume gr.", "volume_growth_pct", "#a5d6a7"),
        ("Revenue gr.", "revenue_growth_yoy_pct", "#ffcc80"),
    ):
        ys = [getattr(r, field) for r in history]
        if any(v is not None for v in ys):
            fig.add_trace(go.Scatter(
                x=x, y=ys, mode="lines+markers", name=f"{label} (%)",
                line={"color": color}), secondary_y=False)
    for label, field, color in (
        ("RoCE", "roce_pct", "#ce93d8"),
        ("RoE", "roe_pct", "#f48fb1"),
    ):
        ys = [getattr(r, field) for r in history]
        if any(v is not None for v in ys):
            fig.add_trace(go.Scatter(
                x=x, y=ys, mode="lines+markers", name=f"{label} (%)",
                line={"color": color, "dash": "dot"}), secondary_y=True)
    fig.update_layout(
        title=title, template=_TEMPLATE, height=_H_GROWTH, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    fig.update_yaxes(title_text="Growth YoY (%)", secondary_y=False)
    fig.update_yaxes(title_text="Returns (%)", secondary_y=True)
    return fig


def base_vs_final_signal_chart(
    base_signal: str, base_confidence: float, final_signal: str, final_confidence: float
) -> go.Figure:
    """Compare the base technical call with the final FMCG-overlaid call.

    Args:
        base_signal: Pure technical signal.
        base_confidence: Pure technical confidence.
        final_signal: Final FMCG signal after overlays.
        final_confidence: Final FMCG confidence.

    Returns:
        A two-bar ``go.Figure`` (Base vs Final), bar height = confidence, bar
        colour = signal, with the signal + confidence labeled on each bar.
    """
    labels = ["Base technical", "Final (FMCG)"]
    signals = [base_signal, final_signal]
    confidences = [base_confidence, final_confidence]
    fig = go.Figure(
        go.Bar(
            x=labels, y=confidences,
            marker_color=[_SIGNAL_COLOR.get(s, "#b0bec5") for s in signals],
            text=[f"{s} {c * 100:.0f}%" for s, c in zip(signals, confidences)],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Base technical vs final FMCG signal",
        template=_TEMPLATE, height=_H_SIGNAL, margin=_MARGIN,
        yaxis={"range": [0, 1.05], "title": "Confidence"},
    )
    return fig


# ── Envelope lookups ─────────────────────────────────────────────────────────

def _find_source(bundle: FMCGSignalResult, name: str) -> Optional[SourceResult]:
    return next((s for s in bundle.sources if s.name == name), None)


def _find_overlay(bundle: FMCGSignalResult, category: str) -> Optional[OverlayOutcome]:
    return next((o for o in bundle.overlays if o.category == category), None)


def _overlay_available(overlay: Optional[OverlayOutcome]) -> bool:
    return bool(overlay and overlay.available)


def _overlay_reason(overlay: Optional[OverlayOutcome]) -> str:
    if overlay is None:
        return "overlay not evaluated"
    return overlay.detail


def _coerce_series(data: Any, keywords: Tuple[str, ...]) -> pd.Series:
    """Best-effort numeric Series from an unknown-schema payload."""
    if isinstance(data, pd.Series):
        return pd.to_numeric(data, errors="coerce").dropna()
    if isinstance(data, pd.DataFrame) and not data.empty:
        candidates = [c for c in data.columns if any(
            k in str(c).lower() for k in keywords)]
        col = candidates[0] if candidates else data.columns[-1]
        return pd.to_numeric(data[col], errors="coerce").dropna()
    return pd.Series(dtype="float64")


def _fundamentals_panel(
    fund_source: Optional[SourceResult],
    panel_title: str,
    height: int,
    fields: Tuple[str, ...],
    level_builder: Callable[..., go.Figure],
    trend_builder: Callable[..., go.Figure],
) -> Panel:
    """Build a fundamentals panel from the verified history envelope.

    Renders a multi-quarter TREND chart when >=2 verified quarters are close
    enough (``fundamentals_mode`` == ``"trend"``), otherwise a LEVEL chart of the
    latest verified quarter (with the matching ``levels (...)`` title). Degrades
    to a same-footprint placeholder when there is no verified history or the
    latest quarter carries none of this panel's metrics.
    """
    if fund_source is None or not fund_source.ok or not fund_source.data:
        reason = fund_source.reason if fund_source else "no fundamentals source"
        return Panel(
            panel_title, unavailable_placeholder(panel_title, reason or "no data", height),
            False, reason,
        )
    history: List[FMCGFundamentals] = fund_source.data
    latest = history[-1]
    if not any(getattr(latest, field) is not None for field in fields):
        reason = "no verified metrics present for this panel"
        return Panel(panel_title, unavailable_placeholder(panel_title, reason, height), False, reason)

    mode, label_note = fundamentals_mode(history)
    title = f"{panel_title} - {label_note}"
    if mode == "trend":
        return _safe_panel(panel_title, height, True, None, lambda: trend_builder(history, title=title))
    return _safe_panel(panel_title, height, True, None, lambda: level_builder(latest, title=title))


# ── Panel assembly (pure: returns figures, never raises) ─────────────────────

def _safe_panel(
    title: str, height: int, available: bool, reason: Optional[str],
    builder: Callable[[], go.Figure],
) -> Panel:
    """Build one panel, falling back to a placeholder on unavailability or error."""
    if not available:
        return Panel(title, unavailable_placeholder(title, reason or "no data", height), False, reason)
    try:
        return Panel(title, builder(), True, None)
    except Exception as exc:  # noqa: BLE001 - a chart error must not drop the panel
        msg = f"chart error: {type(exc).__name__}: {exc}"
        logger.warning("fmcg visuals: %s failed: %s", title, msg)
        return Panel(title, unavailable_placeholder(title, msg, height), False, msg)


def build_panels(
    bundle: FMCGSignalResult,
    stock_df: pd.DataFrame,
    *,
    chart_profile: TimeframeProfile,
    show_bollinger: bool = True,
    overlay_niftyfmcg: bool = True,
) -> List[Panel]:
    """Assemble the ordered FMCG panel set from the signal audit envelopes.

    Every panel is always produced (real chart or placeholder), so the panel
    count is stable regardless of which data sources were available.

    Args:
        bundle: The :class:`FMCGSignalResult` from
            :func:`fmcg.signals.generate_fmcg_signal`.
        stock_df: The instrument's OHLCV frame (same one fed to the engine).
        chart_profile: Timeframe profile selecting SMA/MACD/BB look-backs.
        show_bollinger: Overlay Bollinger Bands on the price panel.
        overlay_niftyfmcg: Overlay a rebased NIFTY FMCG line on the price panel.

    Returns:
        Ordered list of :class:`Panel` (11 panels): price, relative strength,
        MACD, volume, regime gauge, FII/DII, CPI, USD/INR, margins & input
        costs, growth & franchise, base-vs-final signal.
    """
    ticker = bundle.result.ticker
    fmcg_source = _find_source(bundle, "NIFTY FMCG candles")
    flows_source = _find_source(bundle, "FII/DII net flows")
    cpi_source = _find_source(bundle, "CPI inflation")
    fx_source = _find_source(bundle, "USD/INR rate")
    fund_source = _find_source(bundle, "Fundamentals cache")
    rs_ov = _find_overlay(bundle, "relative_strength")
    regime_ov = _find_overlay(bundle, "regime_gate")
    flows_ov = _find_overlay(bundle, "flows")
    cpi_ov = _find_overlay(bundle, "cpi")
    fx_ov = _find_overlay(bundle, "usdinr")

    panels: List[Panel] = []

    # 1. Price (candlestick + SMA + optional BB + optional rebased NIFTY FMCG).
    def _build_price() -> go.Figure:
        sma_short = calculate_sma(stock_df, chart_profile.sma_short)
        sma_long = calculate_sma(stock_df, chart_profile.sma_long)
        fig = candlestick_chart(stock_df, ticker, sma_short, sma_long)
        if show_bollinger:
            bb = calculate_bollinger_bands(stock_df, chart_profile.bb_period, std_dev=chart_profile.bb_std)
            fig.add_trace(go.Scatter(
                x=bb.index, y=bb["bb_upper"], mode="lines", name="BB Upper",
                line={"color": "#ff8a65", "width": 1, "dash": "dot"}))
            fig.add_trace(go.Scatter(
                x=bb.index, y=bb["bb_lower"], mode="lines", name="BB Lower",
                line={"color": "#ff8a65", "width": 1, "dash": "dot"},
                fill="tonexty", fillcolor="rgba(255,138,101,0.05)"))
        if overlay_niftyfmcg and fmcg_source and fmcg_source.ok and fmcg_source.data is not None:
            fmcg_close = fmcg_source.data["close"].reindex(stock_df.index).dropna()
            if not fmcg_close.empty:
                factor = float(stock_df["close"].iloc[0]) / float(fmcg_close.iloc[0])
                fig.add_trace(go.Scatter(
                    x=fmcg_close.index, y=fmcg_close * factor, mode="lines",
                    name="NIFTY FMCG (rebased)",
                    line={"color": "#b0bec5", "width": 1, "dash": "dash"}))
        return fig

    panels.append(_safe_panel("Price", _H_PRICE, True, None, _build_price))

    # 2. Relative strength vs NIFTY FMCG (replaces the standalone RSI panel).
    panels.append(_safe_panel(
        "Relative strength vs NIFTY FMCG", _H_RS,
        _overlay_available(rs_ov), _overlay_reason(rs_ov),
        lambda: relative_strength_chart(
            stock_df["close"], fmcg_source.data["close"], lookback=20),
    ))

    # 3. MACD (kept from the generic view).
    panels.append(_safe_panel(
        "MACD", _H_MACD, True, None,
        lambda: macd_chart(calculate_macd(
            stock_df, chart_profile.macd_fast, chart_profile.macd_slow, chart_profile.macd_signal)),
    ))

    # 4. Volume (kept from the generic view).
    panels.append(_safe_panel("Volume", _H_VOLUME, True, None, lambda: volume_chart(stock_df)))

    # 5. Nifty FMCG sector-regime gauge.
    panels.append(_safe_panel(
        "Nifty FMCG sector regime", _H_REGIME,
        _overlay_available(regime_ov), _overlay_reason(regime_ov),
        lambda: sector_regime_gauge(
            regime_ov.raw["close"], regime_ov.raw["sma_long"],
            regime_ov.raw["sma_short"], regime_ov.hint),
    ))

    # 6. FII/DII net-flow bars (builder reused from banking.visuals).
    panels.append(_safe_panel(
        "FII/DII net flows", _H_FLOWS,
        _overlay_available(flows_ov), _overlay_reason(flows_ov),
        lambda: fii_dii_flow_bars(flows_source.data),
    ))

    # 7. CPI inflation sparkline. Unlike the overlay (which needs 2+ points for
    # a direction), the panel renders whenever the SOURCE produced at least one
    # observation - a single level is real data worth showing.
    cpi_series = (
        _coerce_series(cpi_source.data, ("inflation", "rate", "index", "value"))
        if cpi_source is not None and cpi_source.ok
        else pd.Series(dtype="float64")
    )
    panels.append(_safe_panel(
        "CPI inflation", _H_CPI,
        not cpi_series.empty, _overlay_reason(cpi_ov),
        lambda: cpi_sparkline(cpi_series, change_pp=getattr(cpi_ov, "raw", None)),
    ))

    # 8. USD/INR sparkline (same one-observation rule as CPI).
    fx_series = (
        _coerce_series(fx_source.data, ("usdinr", "rate", "value"))
        if fx_source is not None and fx_source.ok
        else pd.Series(dtype="float64")
    )
    panels.append(_safe_panel(
        "USD/INR", _H_FX,
        not fx_series.empty, _overlay_reason(fx_ov),
        lambda: usdinr_sparkline(fx_series, change=getattr(fx_ov, "raw", None)),
    ))

    # 9. Margins & input costs: trend (>=2 close verified quarters) or level.
    panels.append(_fundamentals_panel(
        fund_source, "Margins & input costs", _H_MARGINS,
        ("gross_margin_pct", "ebitda_margin_pct", "ad_spend_pct"),
        margins_chart, margins_trend_chart,
    ))

    # 10. Growth & franchise: trend (>=2 close verified quarters) or level.
    panels.append(_fundamentals_panel(
        fund_source, "Growth & franchise", _H_GROWTH,
        ("volume_growth_pct", "revenue_growth_yoy_pct", "roce_pct", "roe_pct"),
        growth_franchise_chart, growth_franchise_trend_chart,
    ))

    # 11. Base technical vs final FMCG signal (always available).
    panels.append(_safe_panel(
        "Base vs final signal", _H_SIGNAL, True, None,
        lambda: base_vs_final_signal_chart(
            bundle.base_signal, bundle.base_confidence,
            bundle.result.signal, bundle.result.confidence),
    ))

    return panels


# ── Streamlit layout (the only Streamlit-touching function here) ─────────────

def render_panels(
    bundle: FMCGSignalResult,
    stock_df: pd.DataFrame,
    *,
    chart_profile: TimeframeProfile,
    show_bollinger: bool = True,
    overlay_niftyfmcg: bool = True,
    columns: int = 2,
) -> List[Panel]:
    """Lay out the full FMCG panel set in Streamlit.

    The price panel spans full width; the remaining panels flow into a grid.
    Returns the assembled panels so callers (e.g. diagnostics) can inspect what
    was rendered vs placeheld.
    """
    panels = build_panels(
        bundle, stock_df, chart_profile=chart_profile,
        show_bollinger=show_bollinger, overlay_niftyfmcg=overlay_niftyfmcg,
    )
    st.plotly_chart(panels[0].figure, use_container_width=True)

    rest = panels[1:]
    for start in range(0, len(rest), columns):
        cols = st.columns(columns)
        for col, panel in zip(cols, rest[start:start + columns]):
            with col:
                st.plotly_chart(panel.figure, use_container_width=True)
    return panels
