"""Sector-agnostic detail-view toolkit: the :class:`Panel` record, the shared
pure chart builders (placeholder, relative strength, regime gauge, FII/DII bars,
macro sparkline, base-vs-final), the generic fundamentals level/trend chart
builders driven by axis-group specs, and the panel-assembly scaffolding
(``_safe_panel`` / ``_fundamentals_panel`` / ``layout_panels``).

A sector's ``visuals`` module stays a **thin declaration**: it binds the shared
builders (baking in its index label / sector label), declares the axis-group
specs for its fundamentals panels, and assembles its ordered panel list in
``build_panels``. Two layers are kept cleanly separated (mirroring
``ui/charts.py`` + ``app.py``):

* **Pure chart builders** return a ``plotly.graph_objects.Figure`` and make **no**
  Streamlit calls.
* **Panel assembly** reads the signal envelopes and returns an ordered list of
  :class:`Panel` objects; **every panel always gets a figure** (a real chart or a
  same-footprint "data unavailable" placeholder) so the count never shrinks.
* :func:`layout_panels` is the only Streamlit-touching function here.

All displayed strings are ASCII (the Windows cp1252 console cannot encode the
fancy dashes/arrows).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config.settings import TimeframeProfile
from indicators.trend import calculate_macd, calculate_sma  # noqa: F401 (re-export)
from indicators.volatility import calculate_bollinger_bands
from sectors.data_sources import fundamentals_mode
from ui.charts import candlestick_chart
from utils.logger import get_logger

logger = get_logger(__name__)

_TEMPLATE = "plotly_dark"
_MARGIN = {"l": 45, "r": 20, "t": 50, "b": 30}
_SIGNAL_COLOR = {"BUY": "#26a69a", "SELL": "#ef5350", "HOLD": "#b0bec5"}

# Default panel heights (placeholders reuse the height of the panel they stand in
# for so the grid footprint is identical whether data is present or not).
_H_PRICE = 450
_H_RS = 250
_H_MACD = 270
_H_VOLUME = 220
_H_REGIME = 250
_H_FLOWS = 250
_H_SPARK = 220
_H_FUND = 300
_H_SIGNAL = 250


def _ascii(text: Optional[str]) -> str:
    """Return *text* with any non-ASCII characters replaced (cp1252-safe)."""
    return (text or "").encode("ascii", "replace").decode("ascii")


# ── Panel record ─────────────────────────────────────────────────────────────

@dataclass
class Panel:
    """One detail-view panel: always carries a figure (real or placeholder).

    Attributes:
        title: ASCII panel title.
        figure: The chart to render - a real figure when ``available`` is
            ``True``, otherwise a same-footprint placeholder.
        available: ``True`` when real data backed the figure.
        reason: Why the placeholder was shown (``None`` when ``available``).
    """

    title: str
    figure: go.Figure
    available: bool
    reason: Optional[str] = None


# ── Pure chart builders (no Streamlit) ───────────────────────────────────────

def unavailable_placeholder(title: str, reason: str, height: int) -> go.Figure:
    """Build a same-footprint placeholder figure for an unavailable panel."""
    fig = go.Figure()
    fig.add_annotation(
        text=f"Data unavailable<br>{_ascii(reason)}",
        xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        align="center", font={"size": 14, "color": "#b0bec5"},
    )
    fig.update_layout(
        title=title, template=_TEMPLATE, height=height, margin=_MARGIN,
        xaxis={"visible": False}, yaxis={"visible": False},
    )
    return fig


def relative_strength_chart(
    stock_close: pd.Series, index_close: pd.Series, *,
    index_label: str, lookback: int = 20, height: int = _H_RS,
) -> go.Figure:
    """Plot the stock's relative strength vs the sector index (ratio, rebased 100).

    Rising above 100 = leading the sector; falling below = lagging.
    """
    joined = pd.concat(
        [stock_close.rename("stock"), index_close.rename("idx")], axis=1
    ).dropna()
    ratio = joined["stock"] / joined["idx"]
    rebased = ratio / ratio.iloc[0] * 100.0
    color = "#26a69a" if float(rebased.iloc[-1]) >= 100.0 else "#ef5350"

    fig = go.Figure(
        go.Scatter(x=rebased.index, y=rebased, mode="lines",
                   name="RS (start=100)", line={"color": color, "width": 1.5})
    )
    fig.add_hline(y=100, line_dash="dot", line_color="grey")
    fig.update_layout(
        title=f"Relative Strength vs {index_label} (rebased to 100)",
        template=_TEMPLATE, height=height, margin=_MARGIN,
        yaxis={"title": f"Stock / {index_label}"},
    )
    return fig


def _regime_color(hint: str) -> str:
    """Map a regime hint to a signal colour."""
    return _SIGNAL_COLOR[{"bullish": "BUY", "bearish": "SELL"}.get(hint, "HOLD")]


def sector_regime_gauge(
    close: float, sma_long: float, sma_short: float, hint: str, *,
    regime_label: str, height: int = _H_REGIME,
) -> go.Figure:
    """Gauge of the sector index's deviation from its long SMA, coloured by regime.

    The needle is close-vs-SMA(long) deviation (%), with bearish/neutral/bullish
    zones. *regime_label* is the sector prefix, e.g. ``"Bank Nifty"``.
    """
    deviation = (close / sma_long - 1.0) * 100.0 if sma_long else 0.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=deviation,
            number={"suffix": "%", "valueformat": ".2f"},
            title={"text": f"{regime_label} regime: {_ascii(hint)}"},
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
    fig.update_layout(template=_TEMPLATE, height=height, margin=_MARGIN)
    return fig


def fii_dii_flow_bars(df: pd.DataFrame, *, height: int = _H_FLOWS) -> go.Figure:
    """Bar chart of recent FII/DII net flows (best-effort on an unknown schema)."""
    fig = go.Figure()
    net_cols = [c for c in df.columns if "net" in str(c).lower()]
    date_cols = [c for c in df.columns if "date" in str(c).lower()]
    x = df[date_cols[0]] if date_cols else df.index
    for col in net_cols:
        fig.add_trace(
            go.Bar(x=x, y=pd.to_numeric(df[col], errors="coerce"), name=_ascii(str(col)))
        )
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.update_layout(
        title="FII/DII net flows (recent sessions)",
        template=_TEMPLATE, height=height, margin=_MARGIN,
        barmode="group", legend={"orientation": "h", "y": 1.05},
        # Session dates are labels, not a continuous time axis - category mode
        # keeps a sparse history readable (no "00:00:00" time ticks).
        xaxis={"type": "category"},
    )
    return fig


def macro_sparkline(
    series: pd.Series, *, title_prefix: str, trace_name: str, yaxis_title: str,
    color: str, rising_word: str, falling_word: str, flat_word: str = "broadly flat",
    change: Optional[float] = None, single_unit: str = "",
    single_note: str = "direction needs 2+ sessions", height: int = _H_SPARK,
) -> go.Figure:
    """Sparkline of a macro series, annotated with its directional read.

    A single accumulated observation still renders (lines+markers) with a
    "today" annotation; two or more drive the rising/falling wording.
    """
    if change is None and len(series) >= 2:
        change = float(series.iloc[-1] - series.iloc[0])
    if change is None:
        word = (
            f"{float(series.iloc[-1]):.2f}{single_unit} today ({single_note})"
            if len(series) == 1 else "trend n/a"
        )
    elif change > 0:
        word = rising_word
    elif change < 0:
        word = falling_word
    else:
        word = flat_word

    fig = go.Figure(
        go.Scatter(x=series.index, y=series, mode="lines+markers", name=trace_name,
                   line={"color": color, "width": 1.5}, marker={"size": 7})
    )
    fig.update_layout(
        title=f"{title_prefix} - {word}",
        template=_TEMPLATE, height=height, margin=_MARGIN,
        yaxis={"title": yaxis_title},
    )
    return fig


def base_vs_final_signal_chart(
    base_signal: str, base_confidence: float, final_signal: str, final_confidence: float,
    *, sector_label: str, height: int = _H_SIGNAL,
) -> go.Figure:
    """Compare the base technical call with the final sector-overlaid call.

    A two-bar figure (Base vs Final): bar height = confidence, colour = signal.
    *sector_label* names the sector, e.g. ``"banking"`` / ``"FMCG"``.
    """
    labels = ["Base technical", f"Final ({sector_label})"]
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
        title=f"Base technical vs final {sector_label} signal",
        template=_TEMPLATE, height=height, margin=_MARGIN,
        yaxis={"range": [0, 1.05], "title": "Confidence"},
    )
    return fig


# ── Generic fundamentals level/trend charts (axis-group driven) ──────────────

@dataclass(frozen=True)
class AxisGroup:
    """One axis's worth of LEVEL bars for a fundamentals chart.

    Attributes:
        name: Trace/legend label, e.g. ``"NPA / slippage (%)"``.
        axis_title: y-axis title for this group's axis.
        metrics: ``((display_label, record_field), ...)`` read off the record.
        color: Bar colour (one colour per group of bars).
        secondary: Plot on the secondary y-axis (larger-scale metrics).
        text_fmt: ``str.format`` spec for the bar labels (e.g. ``"{:.2f}"``).
    """

    name: str
    axis_title: str
    metrics: Tuple[Tuple[str, str], ...]
    color: str
    secondary: bool = False
    text_fmt: str = "{:.1f}"


@dataclass(frozen=True)
class TrendGroup:
    """One axis's worth of TREND lines across verified quarters.

    Attributes:
        axis_title: y-axis title for this group's axis.
        metrics: ``((display_label, record_field, colour), ...)`` - one line each.
        secondary: Plot on the secondary y-axis.
        dash: Optional dash style for the lines (e.g. ``"dot"`` on secondary).
    """

    axis_title: str
    metrics: Tuple[Tuple[str, str, str], ...]
    secondary: bool = False
    dash: Optional[str] = None


def fundamentals_level_chart(
    record: Any, *, title: str, height: int, groups: List[AxisGroup]
) -> go.Figure:
    """Bar chart of a single verified quarter's LEVELS, grouped by axis."""
    need_secondary = any(g.secondary for g in groups)
    fig = make_subplots(specs=[[{"secondary_y": True}]]) if need_secondary else go.Figure()
    for g in groups:
        bars = [(lab, getattr(record, f)) for lab, f in g.metrics if getattr(record, f) is not None]
        if not bars:
            continue
        trace = go.Bar(
            x=[lab for lab, _ in bars], y=[val for _, val in bars], name=g.name,
            marker_color=g.color, text=[g.text_fmt.format(val) for _, val in bars],
            textposition="outside",
        )
        if need_secondary:
            fig.add_trace(trace, secondary_y=g.secondary)
        else:
            fig.add_trace(trace)
    fig.update_layout(
        title=title, template=_TEMPLATE, height=height, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    if need_secondary:
        for g in groups:
            fig.update_yaxes(title_text=g.axis_title, secondary_y=g.secondary)
    else:
        fig.update_layout(yaxis={"title": groups[0].axis_title})
    return fig


def fundamentals_trend_chart(
    history: List[Any], *, title: str, height: int, groups: List[TrendGroup]
) -> go.Figure:
    """Multi-quarter TREND lines across verified quarters, grouped by axis."""
    need_secondary = any(g.secondary for g in groups)
    fig = make_subplots(specs=[[{"secondary_y": True}]]) if need_secondary else go.Figure()
    x = [r.as_of_date for r in history]
    for g in groups:
        for label, fieldname, color in g.metrics:
            ys = [getattr(r, fieldname) for r in history]
            if not any(v is not None for v in ys):
                continue
            line = {"color": color}
            if g.dash:
                line["dash"] = g.dash
            trace = go.Scatter(x=x, y=ys, mode="lines+markers", name=f"{label} (%)", line=line)
            if need_secondary:
                fig.add_trace(trace, secondary_y=g.secondary)
            else:
                fig.add_trace(trace)
    fig.update_layout(
        title=title, template=_TEMPLATE, height=height, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    if need_secondary:
        for g in groups:
            fig.update_yaxes(title_text=g.axis_title, secondary_y=g.secondary)
    else:
        fig.update_layout(yaxis={"title": groups[0].axis_title})
    return fig


def build_price_figure(
    stock_df: pd.DataFrame, ticker: str, chart_profile: TimeframeProfile, *,
    show_bollinger: bool, index_source: Any, index_label: str, overlay_index: bool,
) -> go.Figure:
    """Candlestick + SMA (+ optional Bollinger Bands, + optional rebased index)."""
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
    if overlay_index and index_source and index_source.ok and index_source.data is not None:
        idx_close = index_source.data["close"].reindex(stock_df.index).dropna()
        if not idx_close.empty:
            factor = float(stock_df["close"].iloc[0]) / float(idx_close.iloc[0])
            fig.add_trace(go.Scatter(
                x=idx_close.index, y=idx_close * factor, mode="lines",
                name=f"{index_label} (rebased)",
                line={"color": "#b0bec5", "width": 1, "dash": "dash"}))
    return fig


# ── Envelope lookups ─────────────────────────────────────────────────────────

def _find_source(bundle: Any, name: str) -> Optional[Any]:
    return next((s for s in bundle.sources if s.name == name), None)


def _find_overlay(bundle: Any, category: str) -> Optional[Any]:
    return next((o for o in bundle.overlays if o.category == category), None)


def _overlay_available(overlay: Optional[Any]) -> bool:
    return bool(overlay and overlay.available)


def _overlay_reason(overlay: Optional[Any]) -> str:
    if overlay is None:
        return "overlay not evaluated"
    return overlay.detail


def coerce_series(data: Any, keywords: Tuple[str, ...]) -> pd.Series:
    """Best-effort numeric Series from an unknown-schema payload (empty on miss)."""
    if isinstance(data, pd.Series):
        return pd.to_numeric(data, errors="coerce").dropna()
    if isinstance(data, pd.DataFrame) and not data.empty:
        candidates = [c for c in data.columns if any(k in str(c).lower() for k in keywords)]
        col = candidates[0] if candidates else data.columns[-1]
        return pd.to_numeric(data[col], errors="coerce").dropna()
    return pd.Series(dtype="float64")


# ── Panel assembly (pure: returns figures, never raises) ─────────────────────

def safe_panel(
    title: str, height: int, available: bool, reason: Optional[str],
    builder: Callable[[], go.Figure], *, log_label: str = "sector",
) -> Panel:
    """Build one panel, falling back to a placeholder on unavailability or error."""
    if not available:
        return Panel(title, unavailable_placeholder(title, reason or "no data", height), False, reason)
    try:
        return Panel(title, builder(), True, None)
    except Exception as exc:  # noqa: BLE001 - a chart error must not drop the panel
        msg = f"chart error: {type(exc).__name__}: {exc}"
        logger.warning("%s visuals: %s failed: %s", log_label, title, msg)
        return Panel(title, unavailable_placeholder(title, msg, height), False, msg)


def fundamentals_panel(
    fund_source: Optional[Any], panel_title: str, height: int,
    fields: Tuple[str, ...],
    level_builder: Callable[..., go.Figure], trend_builder: Callable[..., go.Figure],
    *, log_label: str = "sector",
) -> Panel:
    """Build a fundamentals panel from the verified-history envelope.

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
    history = fund_source.data
    latest = history[-1]
    if not any(getattr(latest, fieldname) is not None for fieldname in fields):
        reason = "no verified metrics present for this panel"
        return Panel(panel_title, unavailable_placeholder(panel_title, reason, height), False, reason)

    mode, label_note = fundamentals_mode(history)
    title = f"{panel_title} - {label_note}"
    if mode == "trend":
        return safe_panel(panel_title, height, True, None,
                          lambda: trend_builder(history, title=title), log_label=log_label)
    return safe_panel(panel_title, height, True, None,
                      lambda: level_builder(latest, title=title), log_label=log_label)


# ── Streamlit layout (the only Streamlit-touching function here) ─────────────

def layout_panels(panels: List[Panel], *, columns: int = 2) -> List[Panel]:
    """Lay out a sector's panel set in Streamlit (price full-width, rest in a grid).

    Returns *panels* so callers (e.g. diagnostics) can inspect what was rendered
    vs placeheld.
    """
    st.plotly_chart(panels[0].figure, use_container_width=True)
    rest = panels[1:]
    for start in range(0, len(rest), columns):
        cols = st.columns(columns)
        for col, panel in zip(cols, rest[start:start + columns]):
            with col:
                st.plotly_chart(panel.figure, use_container_width=True)
    return panels
