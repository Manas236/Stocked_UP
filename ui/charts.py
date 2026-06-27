"""Plotly chart builders for the stock dashboard.

Every function returns a ``plotly.graph_objects.Figure`` and must not call
any Streamlit rendering function. Rendering is exclusively the caller's
responsibility (typically ``app.py``).

All charts use the ``plotly_dark`` template for a consistent dark theme.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.logger import get_logger

logger = get_logger(__name__)

_TEMPLATE = "plotly_dark"
_OVERBOUGHT = 70.0
_OVERSOLD = 30.0


def candlestick_chart(
    df: pd.DataFrame,
    ticker: str,
    sma_short: pd.Series,
    sma_long: pd.Series,
) -> go.Figure:
    """Build a candlestick chart with SMA overlays.

    Args:
        df: OHLCV DataFrame with a ``DatetimeIndex`` and lowercase
            ``open``, ``high``, ``low``, ``close`` columns.
        ticker: Ticker symbol displayed in the chart title.
        sma_short: Short SMA series (same index as *df*).
        sma_long: Long SMA series (same index as *df*).

    Returns:
        A ``go.Figure`` with candlestick body and two SMA line traces.
    """
    logger.debug("Building candlestick chart for %s", ticker)
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=ticker,
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sma_short.index,
            y=sma_short,
            mode="lines",
            name=sma_short.name,
            line={"color": "#ffeb3b", "width": 1.5},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sma_long.index,
            y=sma_long,
            mode="lines",
            name=sma_long.name,
            line={"color": "#42a5f5", "width": 1.5},
        )
    )

    fig.update_layout(
        title=f"{ticker} — Price",
        template=_TEMPLATE,
        xaxis_rangeslider_visible=False,
        height=450,
        margin={"l": 40, "r": 20, "t": 50, "b": 30},
        legend={"orientation": "h", "y": 1.02},
    )
    return fig


def rsi_chart(rsi: pd.Series) -> go.Figure:
    """Build an RSI chart with overbought/oversold reference lines.

    Args:
        rsi: RSI values as a ``pd.Series`` with a ``DatetimeIndex``.

    Returns:
        A ``go.Figure`` with the RSI line and horizontal markers at 70
        (overbought) and 30 (oversold).
    """
    logger.debug("Building RSI chart")
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=rsi.index,
            y=rsi,
            mode="lines",
            name="RSI",
            line={"color": "#ce93d8", "width": 1.5},
        )
    )

    for level, label, color in [
        (_OVERBOUGHT, "Overbought (70)", "#ef5350"),
        (_OVERSOLD, "Oversold (30)", "#26a69a"),
    ]:
        fig.add_hline(
            y=level,
            line_dash="dash",
            line_color=color,
            annotation_text=label,
            annotation_position="bottom right",
        )

    fig.update_layout(
        title="RSI",
        template=_TEMPLATE,
        height=250,
        margin={"l": 40, "r": 20, "t": 40, "b": 30},
        yaxis={"range": [0, 100]},
    )
    return fig


def macd_chart(macd_df: pd.DataFrame) -> go.Figure:
    """Build a MACD chart with line traces and histogram bars.

    Args:
        macd_df: DataFrame with columns ``macd``, ``macd_signal``,
            ``macd_histogram`` and a ``DatetimeIndex``.

    Returns:
        A ``go.Figure`` with MACD line, signal line, and histogram.
    """
    logger.debug("Building MACD chart")
    fig = make_subplots(rows=1, cols=1)

    histogram_colors = [
        "#26a69a" if v >= 0 else "#ef5350"
        for v in macd_df["macd_histogram"].fillna(0)
    ]

    fig.add_trace(
        go.Bar(
            x=macd_df.index,
            y=macd_df["macd_histogram"],
            name="Histogram",
            marker_color=histogram_colors,
            opacity=0.7,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=macd_df.index,
            y=macd_df["macd"],
            mode="lines",
            name="MACD",
            line={"color": "#42a5f5", "width": 1.5},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=macd_df.index,
            y=macd_df["macd_signal"],
            mode="lines",
            name="Signal",
            line={"color": "#ffeb3b", "width": 1.5},
        )
    )

    fig.add_hline(y=0, line_dash="dot", line_color="grey")

    fig.update_layout(
        title="MACD",
        template=_TEMPLATE,
        height=270,
        margin={"l": 40, "r": 20, "t": 40, "b": 30},
        legend={"orientation": "h", "y": 1.05},
    )
    return fig


def volume_chart(df: pd.DataFrame) -> go.Figure:
    """Build a volume bar chart.

    Args:
        df: OHLCV DataFrame with a ``DatetimeIndex`` and ``volume``,
            ``open``, ``close`` columns (used to colour bars green/red).

    Returns:
        A ``go.Figure`` with colour-coded volume bars.
    """
    logger.debug("Building volume chart")
    colors = [
        "#26a69a" if c >= o else "#ef5350"
        for c, o in zip(df["close"], df["open"])
    ]

    fig = go.Figure(
        go.Bar(
            x=df.index,
            y=df["volume"],
            marker_color=colors,
            name="Volume",
            opacity=0.8,
        )
    )

    fig.update_layout(
        title="Volume",
        template=_TEMPLATE,
        height=220,
        margin={"l": 40, "r": 20, "t": 40, "b": 30},
    )
    return fig
