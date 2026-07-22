"""Reusable Streamlit UI components for the stock dashboard.

All functions call Streamlit rendering APIs directly and return ``None``.
They are not testable in isolation without a running Streamlit session.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from html import escape
from typing import Generator, Optional

import streamlit as st

from recommendations.base_engine import RecommendationResult
from recommendations.plain_language import (
    plain_language_consensus,
    plain_language_summary,
)
from utils.logger import get_logger

logger = get_logger(__name__)

_SIGNAL_COLOURS: dict = {
    "BUY": "🟢",
    "SELL": "🔴",
    "HOLD": "⚪",
}

_SIGNAL_BADGE_STYLE: dict = {
    "BUY": "background-color:#1b5e20;color:#a5d6a7;padding:4px 16px;border-radius:8px;font-weight:700;font-size:1.3rem;",
    "SELL": "background-color:#b71c1c;color:#ef9a9a;padding:4px 16px;border-radius:8px;font-weight:700;font-size:1.3rem;",
    "HOLD": "background-color:#37474f;color:#cfd8dc;padding:4px 16px;border-radius:8px;font-weight:700;font-size:1.3rem;",
}


def render_live_quote_banner(quote: Optional[dict], provider_name: str) -> None:
    """Render a live quote metric row above the candlestick chart.

    Silently returns without rendering anything when ``quote`` is ``None``
    or when ``ltp`` is ``None``, so callers never see an empty widget.
    """
    if not quote or quote.get("ltp") is None:
        return

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        ltp = quote.get("ltp")
        st.metric("LTP", f"₹{ltp:,.2f}" if ltp is not None else "—")
    with col2:
        v = quote.get("open")
        st.metric("Open", f"₹{v:,.2f}" if v is not None else "—")
    with col3:
        v = quote.get("high")
        st.metric("High", f"₹{v:,.2f}" if v is not None else "—")
    with col4:
        v = quote.get("low")
        st.metric("Low", f"₹{v:,.2f}" if v is not None else "—")
    with col5:
        v = quote.get("volume")
        st.metric("Volume", f"{int(v):,}" if v is not None else "—")

    st.caption(
        f"Live quote • {provider_name} • {datetime.now().strftime('%H:%M:%S')}"
    )


def render_recommendation_card(
    result: RecommendationResult,
    subtitle: str = "",
) -> None:
    """Render a styled recommendation summary card.

    Displays the signal badge (BUY/SELL/HOLD), a confidence progress bar,
    and a bullet list of reasons derived from the technical engine. When the
    result carries a ``timeframe`` label, that label becomes the card title
    and the ticker is shown as a smaller subheading — this lets several cards
    for the same instrument sit side by side without ambiguity.

    Args:
        result: Populated RecommendationResult from any engine.
        subtitle: Optional one-line description of the horizon, rendered under
            the title (e.g. the timeframe profile's description).
    """
    logger.debug(
        "Rendering recommendation card for %s [%s]: %s",
        result.ticker,
        result.timeframe or "—",
        result.signal,
    )

    badge_style = _SIGNAL_BADGE_STYLE.get(result.signal, _SIGNAL_BADGE_STYLE["HOLD"])
    icon = _SIGNAL_COLOURS.get(result.signal, "⚪")

    title = result.timeframe or result.ticker
    subheading = result.ticker if result.timeframe else ""

    subheading_html = (
        f'<p style="margin:0 0 8px 0;color:#b0bec5;font-size:0.95rem;font-weight:600;">{subheading}</p>'
        if subheading
        else ""
    )
    subtitle_html = (
        f'<p style="margin:8px 0 0 0;color:#90a4ae;font-size:0.8rem;">{subtitle}</p>'
        if subtitle
        else ""
    )

    # Plain-English "what this means" line — the product view of the read. The
    # precise indicator reasons stay in the "Signal reasons" expander below as
    # the diagnostics behind it.
    summary_html = (
        f'<p style="margin:14px 0 0 0;color:#eceff1;font-size:0.95rem;line-height:1.5;">'
        f"{escape(plain_language_summary(result))}</p>"
    )

    st.markdown(
        f'<div style="border:1px solid #37474f;border-radius:12px;padding:20px;margin-bottom:16px;">'
        f'<h3 style="margin:0 0 4px 0;">{title}</h3>'
        f"{subheading_html}"
        f'<span style="{badge_style}">{icon} {result.signal}</span>'
        f"{summary_html}"
        f'<p style="margin:12px 0 4px 0;color:#90a4ae;font-size:0.85rem;">Confidence</p>'
        f"{subtitle_html}"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.progress(result.confidence, text=f"{result.confidence * 100:.1f}%")

    with st.expander("Signal reasons"):
        for reason in result.reasons:
            st.caption(f"- {reason}")
        st.caption(
            f"Generated at {result.generated_at.strftime('%Y-%m-%d %H:%M:%S')} UTC"
        )


def render_timeframe_summary(results: dict) -> None:
    """Render a compact one-line consensus banner across timeframes.

    Args:
        results: Mapping of timeframe label → ``RecommendationResult`` (or
            ``None`` when that timeframe could not be evaluated).
    """
    parts = []
    for label, result in results.items():
        if result is None:
            parts.append(f"**{label}:** —")
        else:
            icon = _SIGNAL_COLOURS.get(result.signal, "⚪")
            parts.append(f"**{label}:** {icon} {result.signal} ({result.confidence * 100:.0f}%)")
    st.markdown(" &nbsp;•&nbsp; ".join(parts))

    # Plain-English cross-horizon line: only appears when the horizons tell a
    # story worth spelling out (a call that flips near→long, or lines up across
    # all of them) — otherwise the chips above stand on their own.
    consensus = plain_language_consensus(results)
    if consensus:
        st.caption(consensus)


def render_indicator_table(indicator_values: dict) -> None:
    """Render a clean table of indicator readings.

    Args:
        indicator_values: Dict mapping indicator name to its latest numeric
            value, as produced by ``RecommendationResult.indicator_values``.
    """
    if not indicator_values:
        st.info("No indicator values to display.")
        return

    import pandas as pd

    df = pd.DataFrame(
        {"Indicator": list(indicator_values.keys()), "Value": list(indicator_values.values())}
    )
    st.dataframe(df, use_container_width=True)


def render_error_banner(message: str) -> None:
    """Display a styled error banner.

    Args:
        message: The human-readable error description.
    """
    logger.error("UI error banner: %s", message)
    st.error("⚠️  " + message)


@contextmanager
def render_loading_spinner(message: str) -> Generator[None, None, None]:
    """Context manager that wraps a Streamlit spinner.

    Usage::

        with render_loading_spinner("Fetching data…"):
            data = provider.fetch_historical(…)

    Args:
        message: Text shown inside the spinner widget.
    """
    with st.spinner(message):
        yield
