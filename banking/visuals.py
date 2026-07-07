"""Banking detail-view panels.

The banking detail view has its OWN visualization set, strictly larger than the
generic 4-panel view (candlestick, RSI, MACD, volume). The standalone RSI panel
is replaced by *Relative Strength vs NIFTY BANK*; candlestick, MACD, and volume
are kept; and six banking-specific panels are added - 10 panels in total.

Two layers, kept cleanly separated (mirroring ``ui/charts.py`` + ``app.py``):

* **Pure chart builders** - every ``*_chart`` / ``*_gauge`` / ``*_bars`` /
  ``*_sparkline`` function and :func:`unavailable_placeholder` return a
  ``plotly.graph_objects.Figure`` and make **no** Streamlit calls. The shared
  ``ui/charts.py`` helpers are imported and reused, never copied.
* **Panel assembly** - :func:`build_panels` reads the Step-2
  :class:`~banking.signals.BankingSignalResult` / ``SourceResult`` envelopes and
  returns an ordered list of :class:`Panel` objects. **Every panel always gets a
  figure**: a real chart when its data is available, or a same-footprint
  "data unavailable (reason)" placeholder otherwise. The count never shrinks.
* :func:`render_panels` is the only Streamlit-touching function here - a thin
  layout over :func:`build_panels`.

All displayed strings are ASCII (the Windows cp1252 console cannot encode the
fancy dashes/arrows).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from banking.data_sources import BankFundamentals, SourceResult, fundamentals_mode
from banking.signals import BankingSignalResult, OverlayOutcome
from config.settings import TimeframeProfile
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
_H_GSEC = 220
_H_ASSET = 300
_H_FUNDING = 300
_H_SIGNAL = 250

# Shared label so a level reading is never misread as a trend (see Step 3.5).
_LEVEL_NOTE = "levels (trend needs >=2 verified quarters)"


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
    """Build a same-footprint placeholder figure for an unavailable panel.

    Args:
        title: Panel title (shown so the slot stays labeled).
        reason: Human-readable, ASCII-safe explanation of why data is missing.
        height: Pixel height - must match the real panel's height.

    Returns:
        A dark-themed ``go.Figure`` with hidden axes and a centered
        "Data unavailable" message.
    """
    fig = go.Figure()
    fig.add_annotation(
        text=f"Data unavailable<br>{_ascii(reason)}",
        xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        align="center", font={"size": 14, "color": "#b0bec5"},
    )
    fig.update_layout(
        title=title,
        template=_TEMPLATE,
        height=height,
        margin=_MARGIN,
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


def relative_strength_chart(
    stock_close: pd.Series, banknifty_close: pd.Series, *, lookback: int = 20
) -> go.Figure:
    """Plot the stock's relative strength vs NIFTY BANK (price ratio, rebased to 100).

    Args:
        stock_close: Stock closing-price series (DatetimeIndex).
        banknifty_close: NIFTY BANK closing-price series (DatetimeIndex).
        lookback: Window (informational; used only in the subtitle).

    Returns:
        A ``go.Figure`` with the rebased ratio line and a 100 reference line.
        Rising above 100 = leading the sector; falling below = lagging.
    """
    joined = pd.concat(
        [stock_close.rename("stock"), banknifty_close.rename("bn")], axis=1
    ).dropna()
    ratio = joined["stock"] / joined["bn"]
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
        title="Relative Strength vs NIFTY BANK (rebased to 100)",
        template=_TEMPLATE, height=_H_RS, margin=_MARGIN,
        yaxis={"title": "Stock / NIFTY BANK"},
    )
    return fig


def _regime_color(hint: str) -> str:
    """Map a regime hint to a signal colour."""
    return _SIGNAL_COLOR[{"bullish": "BUY", "bearish": "SELL"}.get(hint, "HOLD")]


def sector_regime_gauge(
    close: float, sma_long: float, sma_short: float, hint: str
) -> go.Figure:
    """Gauge of NIFTY BANK's deviation from its long SMA, coloured by regime.

    Args:
        close: Latest NIFTY BANK close.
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
            title={"text": f"Bank Nifty regime: {_ascii(hint)}"},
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


def fii_dii_flow_bars(df: pd.DataFrame) -> go.Figure:
    """Bar chart of recent FII/DII net flows (best-effort on an unknown schema).

    Args:
        df: Frame of recent sessions; any column whose name contains "net" is
            plotted, with a date-like column (if present) on the x-axis.

    Returns:
        A grouped ``go.Figure`` bar chart.
    """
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
        template=_TEMPLATE, height=_H_FLOWS, margin=_MARGIN,
        barmode="group", legend={"orientation": "h", "y": 1.05},
        # Session dates are labels, not a continuous time axis - category mode
        # keeps a sparse history readable (no "00:00:00" time ticks).
        xaxis={"type": "category"},
    )
    return fig


def gsec_yield_sparkline(series: pd.Series, *, change_pp: Optional[float] = None) -> go.Figure:
    """Sparkline of the 10Y G-Sec yield, annotated with its read for banks.

    Args:
        series: Yield observations (numeric, ordered).
        change_pp: Net change over the window in percentage points; drives the
            "rising/falling" annotation when provided.

    Returns:
        A ``go.Figure`` line sparkline.
    """
    if change_pp is None and len(series) >= 2:
        change_pp = float(series.iloc[-1] - series.iloc[0])
    if change_pp is None:
        word = (
            f"{float(series.iloc[-1]):.2f}% today (direction needs 2+ sessions)"
            if len(series) == 1 else "trend n/a"
        )
    elif change_pp > 0:
        word = "rising (NIM/MTM headwind)"
    elif change_pp < 0:
        word = "falling (tailwind)"
    else:
        word = "broadly flat"

    # lines+markers so a single accumulated observation still renders visibly.
    fig = go.Figure(
        go.Scatter(x=series.index, y=series, mode="lines+markers", name="10Y G-Sec",
                   line={"color": "#ffb74d", "width": 1.5}, marker={"size": 7})
    )
    fig.update_layout(
        title=f"10Y G-Sec yield - {word}",
        template=_TEMPLATE, height=_H_GSEC, margin=_MARGIN,
        yaxis={"title": "Yield (%)"},
    )
    return fig


def asset_quality_chart(record: BankFundamentals, *, title: Optional[str] = None) -> go.Figure:
    """Bar chart of verified asset-quality LEVELS (GNPA/NNPA/slippage + PCR).

    PCR is plotted on a secondary axis because it lives on a much larger scale
    than the small NPA/slippage ratios. Used in level / level-gap mode; the
    trend variant is :func:`asset_quality_trend_chart`.

    Args:
        record: A verified :class:`BankFundamentals` row.
        title: Figure title; defaults to the level-note title.

    Returns:
        A ``go.Figure`` with the present metrics as labeled bars.
    """
    title = title or f"Asset quality - {_LEVEL_NOTE}"
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    small = [
        (label, value)
        for label, value in (
            ("GNPA", record.gnpa_pct),
            ("NNPA", record.nnpa_pct),
            ("Slippage", record.slippage_rate_pct),
        )
        if value is not None
    ]
    if small:
        fig.add_trace(
            go.Bar(
                x=[label for label, _ in small],
                y=[value for _, value in small],
                name="NPA / slippage (%)", marker_color="#ef9a9a",
                text=[f"{value:.2f}" for _, value in small], textposition="outside",
            ),
            secondary_y=False,
        )
    if record.pcr_pct is not None:
        fig.add_trace(
            go.Bar(
                x=["PCR"], y=[record.pcr_pct], name="PCR (%)", marker_color="#80cbc4",
                text=[f"{record.pcr_pct:.1f}"], textposition="outside",
            ),
            secondary_y=True,
        )
    fig.update_layout(
        title=title,
        template=_TEMPLATE, height=_H_ASSET, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    fig.update_yaxes(title_text="NPA / slippage (%)", secondary_y=False)
    fig.update_yaxes(title_text="PCR (%)", secondary_y=True)
    return fig


def funding_franchise_chart(record: BankFundamentals, *, title: Optional[str] = None) -> go.Figure:
    """Bar chart of verified funding/franchise levels (NIM, growth, CASA).

    CASA is plotted on a secondary axis (larger scale). Titled as *levels*.

    Args:
        record: A verified :class:`BankFundamentals` row.

    Returns:
        A ``go.Figure`` with the present metrics as labeled bars.
    """
    title = title or f"Funding & franchise - {_LEVEL_NOTE}"
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    left = [
        (label, value)
        for label, value in (
            ("NIM", record.nim_pct),
            ("Deposit gr.", record.deposit_growth_yoy_pct),
            ("Credit gr.", record.credit_growth_yoy_pct),
        )
        if value is not None
    ]
    if left:
        fig.add_trace(
            go.Bar(
                x=[label for label, _ in left],
                y=[value for _, value in left],
                name="NIM / growth (%)", marker_color="#90caf9",
                text=[f"{value:.1f}" for _, value in left], textposition="outside",
            ),
            secondary_y=False,
        )
    if record.casa_ratio_pct is not None:
        fig.add_trace(
            go.Bar(
                x=["CASA"], y=[record.casa_ratio_pct], name="CASA (%)", marker_color="#ce93d8",
                text=[f"{record.casa_ratio_pct:.1f}"], textposition="outside",
            ),
            secondary_y=True,
        )
    fig.update_layout(
        title=title,
        template=_TEMPLATE, height=_H_FUNDING, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    fig.update_yaxes(title_text="NIM / growth (%)", secondary_y=False)
    fig.update_yaxes(title_text="CASA (%)", secondary_y=True)
    return fig


def asset_quality_trend_chart(
    history: List[BankFundamentals], *, title: str = "Asset quality - trend"
) -> go.Figure:
    """Multi-quarter trend of asset-quality metrics across verified quarters.

    GNPA/NNPA/slippage are lines on the primary axis; PCR on the secondary
    (larger scale). x-axis is the as-of date of each verified quarter.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [r.as_of_date for r in history]
    for label, field, color in (
        ("GNPA", "gnpa_pct", "#ef9a9a"),
        ("NNPA", "nnpa_pct", "#ffab91"),
        ("Slippage", "slippage_rate_pct", "#f48fb1"),
    ):
        ys = [getattr(r, field) for r in history]
        if any(v is not None for v in ys):
            fig.add_trace(go.Scatter(
                x=x, y=ys, mode="lines+markers", name=f"{label} (%)",
                line={"color": color}), secondary_y=False)
    pcr = [r.pcr_pct for r in history]
    if any(v is not None for v in pcr):
        fig.add_trace(go.Scatter(
            x=x, y=pcr, mode="lines+markers", name="PCR (%)",
            line={"color": "#80cbc4", "dash": "dot"}), secondary_y=True)
    fig.update_layout(
        title=title, template=_TEMPLATE, height=_H_ASSET, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    fig.update_yaxes(title_text="NPA / slippage (%)", secondary_y=False)
    fig.update_yaxes(title_text="PCR (%)", secondary_y=True)
    return fig


def funding_franchise_trend_chart(
    history: List[BankFundamentals], *, title: str = "Funding & franchise - trend"
) -> go.Figure:
    """Multi-quarter trend of funding/franchise metrics across verified quarters.

    NIM and deposit/credit growth are lines on the primary axis; CASA on the
    secondary (larger scale). x-axis is each verified quarter's as-of date.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [r.as_of_date for r in history]
    for label, field, color in (
        ("NIM", "nim_pct", "#90caf9"),
        ("Deposit gr.", "deposit_growth_yoy_pct", "#a5d6a7"),
        ("Credit gr.", "credit_growth_yoy_pct", "#ffcc80"),
    ):
        ys = [getattr(r, field) for r in history]
        if any(v is not None for v in ys):
            fig.add_trace(go.Scatter(
                x=x, y=ys, mode="lines+markers", name=f"{label} (%)",
                line={"color": color}), secondary_y=False)
    casa = [r.casa_ratio_pct for r in history]
    if any(v is not None for v in casa):
        fig.add_trace(go.Scatter(
            x=x, y=casa, mode="lines+markers", name="CASA (%)",
            line={"color": "#ce93d8", "dash": "dot"}), secondary_y=True)
    fig.update_layout(
        title=title, template=_TEMPLATE, height=_H_FUNDING, margin=_MARGIN,
        legend={"orientation": "h", "y": 1.08},
    )
    fig.update_yaxes(title_text="NIM / growth (%)", secondary_y=False)
    fig.update_yaxes(title_text="CASA (%)", secondary_y=True)
    return fig


def base_vs_final_signal_chart(
    base_signal: str, base_confidence: float, final_signal: str, final_confidence: float
) -> go.Figure:
    """Compare the base technical call with the final banking-overlaid call.

    Args:
        base_signal: Pure technical signal.
        base_confidence: Pure technical confidence.
        final_signal: Final banking signal after overlays.
        final_confidence: Final banking confidence.

    Returns:
        A two-bar ``go.Figure`` (Base vs Final), bar height = confidence, bar
        colour = signal, with the signal + confidence labeled on each bar.
    """
    labels = ["Base technical", "Final (banking)"]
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
        title="Base technical vs final banking signal",
        template=_TEMPLATE, height=_H_SIGNAL, margin=_MARGIN,
        yaxis={"range": [0, 1.05], "title": "Confidence"},
    )
    return fig


# ── Envelope lookups ─────────────────────────────────────────────────────────

def _find_source(bundle: BankingSignalResult, name: str) -> Optional[SourceResult]:
    return next((s for s in bundle.sources if s.name == name), None)


def _find_overlay(bundle: BankingSignalResult, category: str) -> Optional[OverlayOutcome]:
    return next((o for o in bundle.overlays if o.category == category), None)


def _overlay_available(overlay: Optional[OverlayOutcome]) -> bool:
    return bool(overlay and overlay.available)


def _overlay_reason(overlay: Optional[OverlayOutcome]) -> str:
    if overlay is None:
        return "overlay not evaluated"
    return overlay.detail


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

    ``fund_source.data`` is the verified history list (ascending by as-of date),
    so the data-trust gate is simply ``fund_source.ok``.
    """
    if fund_source is None or not fund_source.ok or not fund_source.data:
        reason = fund_source.reason if fund_source else "no fundamentals source"
        return Panel(
            panel_title, unavailable_placeholder(panel_title, reason or "no data", height),
            False, reason,
        )
    history: List[BankFundamentals] = fund_source.data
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
        logger.warning("banking visuals: %s failed: %s", title, msg)
        return Panel(title, unavailable_placeholder(title, msg, height), False, msg)


def build_panels(
    bundle: BankingSignalResult,
    stock_df: pd.DataFrame,
    *,
    chart_profile: TimeframeProfile,
    show_bollinger: bool = True,
    overlay_banknifty: bool = True,
) -> List[Panel]:
    """Assemble the ordered banking panel set from the Step-2 audit envelopes.

    Every panel is always produced (real chart or placeholder), so the panel
    count is stable regardless of which data sources were available.

    Args:
        bundle: The :class:`BankingSignalResult` from
            :func:`banking.signals.generate_banking_signal`.
        stock_df: The instrument's OHLCV frame (same one fed to the engine).
        chart_profile: Timeframe profile selecting SMA/MACD/BB look-backs.
        show_bollinger: Overlay Bollinger Bands on the price panel.
        overlay_banknifty: Overlay a rebased NIFTY BANK line on the price panel.

    Returns:
        Ordered list of :class:`Panel` (10 panels): price, relative strength,
        MACD, volume, regime gauge, FII/DII, G-Sec, asset quality, funding &
        franchise, base-vs-final signal.
    """
    ticker = bundle.result.ticker
    bn_source = _find_source(bundle, "NIFTY BANK candles")
    flows_source = _find_source(bundle, "FII/DII net flows")
    gsec_source = _find_source(bundle, "10Y G-Sec yield")
    fund_source = _find_source(bundle, "Fundamentals cache")
    rs_ov = _find_overlay(bundle, "relative_strength")
    regime_ov = _find_overlay(bundle, "regime_gate")
    flows_ov = _find_overlay(bundle, "flows")
    gsec_ov = _find_overlay(bundle, "gsec")

    panels: List[Panel] = []

    # 1. Price (candlestick + SMA + optional BB + optional rebased NIFTY BANK).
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
        if overlay_banknifty and bn_source and bn_source.ok and bn_source.data is not None:
            bn_close = bn_source.data["close"].reindex(stock_df.index).dropna()
            if not bn_close.empty:
                factor = float(stock_df["close"].iloc[0]) / float(bn_close.iloc[0])
                fig.add_trace(go.Scatter(
                    x=bn_close.index, y=bn_close * factor, mode="lines",
                    name="NIFTY BANK (rebased)",
                    line={"color": "#b0bec5", "width": 1, "dash": "dash"}))
        return fig

    panels.append(_safe_panel("Price", _H_PRICE, True, None, _build_price))

    # 2. Relative strength vs NIFTY BANK (replaces the standalone RSI panel).
    panels.append(_safe_panel(
        "Relative strength vs NIFTY BANK", _H_RS,
        _overlay_available(rs_ov), _overlay_reason(rs_ov),
        lambda: relative_strength_chart(
            stock_df["close"], bn_source.data["close"], lookback=20),
    ))

    # 3. MACD (kept from the generic view).
    panels.append(_safe_panel(
        "MACD", _H_MACD, True, None,
        lambda: macd_chart(calculate_macd(
            stock_df, chart_profile.macd_fast, chart_profile.macd_slow, chart_profile.macd_signal)),
    ))

    # 4. Volume (kept from the generic view).
    panels.append(_safe_panel("Volume", _H_VOLUME, True, None, lambda: volume_chart(stock_df)))

    # 5. Bank Nifty sector-regime gauge.
    panels.append(_safe_panel(
        "Bank Nifty sector regime", _H_REGIME,
        _overlay_available(regime_ov), _overlay_reason(regime_ov),
        lambda: sector_regime_gauge(
            regime_ov.raw["close"], regime_ov.raw["sma_long"],
            regime_ov.raw["sma_short"], regime_ov.hint),
    ))

    # 6. FII/DII net-flow bars.
    panels.append(_safe_panel(
        "FII/DII net flows", _H_FLOWS,
        _overlay_available(flows_ov), _overlay_reason(flows_ov),
        lambda: fii_dii_flow_bars(flows_source.data),
    ))

    # 7. 10Y G-Sec yield sparkline. Unlike the overlay (which needs 2+ sessions
    # for a direction), the panel renders whenever the SOURCE produced at least
    # one observation - a single accumulated level is real data worth showing.
    gsec_series = (
        _coerce_series(gsec_source.data)
        if gsec_source is not None and gsec_source.ok
        else pd.Series(dtype="float64")
    )
    panels.append(_safe_panel(
        "10Y G-Sec yield", _H_GSEC,
        not gsec_series.empty, _overlay_reason(gsec_ov),
        lambda: gsec_yield_sparkline(gsec_series, change_pp=getattr(gsec_ov, "raw", None)),
    ))

    # 8. Asset-quality: trend (>=2 close verified quarters) or level proxy.
    panels.append(_fundamentals_panel(
        fund_source, "Asset quality", _H_ASSET,
        ("gnpa_pct", "nnpa_pct", "slippage_rate_pct", "pcr_pct"),
        asset_quality_chart, asset_quality_trend_chart,
    ))

    # 9. Funding & franchise: trend (>=2 close verified quarters) or level proxy.
    panels.append(_fundamentals_panel(
        fund_source, "Funding & franchise", _H_FUNDING,
        ("nim_pct", "casa_ratio_pct", "deposit_growth_yoy_pct", "credit_growth_yoy_pct"),
        funding_franchise_chart, funding_franchise_trend_chart,
    ))

    # 10. Base technical vs final banking signal (always available).
    panels.append(_safe_panel(
        "Base vs final signal", _H_SIGNAL, True, None,
        lambda: base_vs_final_signal_chart(
            bundle.base_signal, bundle.base_confidence,
            bundle.result.signal, bundle.result.confidence),
    ))

    return panels


def _coerce_series(data: Any) -> pd.Series:
    """Best-effort numeric Series from an unknown-schema G-Sec payload."""
    if isinstance(data, pd.Series):
        return pd.to_numeric(data, errors="coerce").dropna()
    if isinstance(data, pd.DataFrame) and not data.empty:
        candidates = [c for c in data.columns if any(
            k in str(c).lower() for k in ("yield", "value", "rate", "price"))]
        col = candidates[0] if candidates else data.columns[-1]
        return pd.to_numeric(data[col], errors="coerce").dropna()
    return pd.Series(dtype="float64")


# ── Streamlit layout (the only Streamlit-touching function here) ─────────────

def render_panels(
    bundle: BankingSignalResult,
    stock_df: pd.DataFrame,
    *,
    chart_profile: TimeframeProfile,
    show_bollinger: bool = True,
    overlay_banknifty: bool = True,
    columns: int = 2,
) -> List[Panel]:
    """Lay out the full banking panel set in Streamlit.

    The price panel spans full width; the remaining panels flow into a grid.
    Returns the assembled panels so callers (e.g. diagnostics) can inspect what
    was rendered vs placeheld.
    """
    panels = build_panels(
        bundle, stock_df, chart_profile=chart_profile,
        show_bollinger=show_bollinger, overlay_banknifty=overlay_banknifty,
    )
    st.plotly_chart(panels[0].figure, use_container_width=True)

    rest = panels[1:]
    for start in range(0, len(rest), columns):
        cols = st.columns(columns)
        for col, panel in zip(cols, rest[start:start + columns]):
            with col:
                st.plotly_chart(panel.figure, use_container_width=True)
    return panels
