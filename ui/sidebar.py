"""Streamlit sidebar controls for the stock dashboard.

``render_sidebar`` is the single entry-point for all sidebar widgets. It
renders the navigation, the instrument switcher (free-text search routed
through the symbol resolver), the diagnostics toggle, and — on the detail
view only — the chart timeframe and overlay controls. It returns a plain dict
that ``app.py`` uses to drive chart rendering. The selected instrument lives in
``st.session_state["active_ticker"]``; the sidebar updates it directly.
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from config.settings import instrument_display_name, settings
from data.symbol_resolver import resolve
from utils.logger import get_logger

logger = get_logger(__name__)


def _navigate(ticker: str) -> None:
    """Point the app at *ticker*'s detail view and rerun."""
    st.session_state.pop("side_search_fail", None)
    st.session_state["active_ticker"] = ticker
    st.session_state["view"] = "detail"
    st.rerun()


def _render_instrument_switcher() -> None:
    """Render the quick-select dropdown and free-text search (resolver-backed)."""
    st.subheader("Instrument")

    all_tickers = settings.INDEX_TICKERS + settings.DEFAULT_TICKERS
    current = st.session_state.get("active_ticker", all_tickers[0])
    # A searched instrument (e.g. YESBANK.NS) won't be in the curated list. Show
    # it as the selected option anyway, so the selectbox can faithfully represent
    # the active ticker — otherwise it falls back to index 0 (NIFTY 50), and the
    # ``choice != current`` guard below misfires and bounces the user there.
    options = all_tickers if current in all_tickers else [current] + all_tickers

    choice = st.selectbox(
        "Quick-select",
        options,
        index=options.index(current),
        format_func=lambda t: f"{instrument_display_name(t)} · {t}",
        help="Indices and watchlist equities. Type below to search anything else.",
    )
    if choice != current:
        _navigate(choice)

    with st.form("sidebar_search", clear_on_submit=False):
        query = st.text_input(
            "Or search by name",
            placeholder="e.g. nifty, hdfc bank",
            help="Free text — handles spacing, case, and common typos.",
        )
        submitted = st.form_submit_button("Search", width="stretch")

    if submitted and query.strip():
        res = resolve(query)
        if res.ok:
            _navigate(res.ticker)
        else:
            # Persist so the suggestion buttons survive their own click's rerun.
            st.session_state["side_search_fail"] = res

    fail = st.session_state.get("side_search_fail")
    if fail is not None:
        st.warning(fail.message)
        for ticker, name in fail.suggestions:
            if st.button(name, key=f"side_sugg_{ticker}", width="stretch"):
                _navigate(ticker)


def render_sidebar(view: str = "detail") -> Dict[str, Any]:
    """Render all sidebar controls and return the current configuration.

    Args:
        view: The active view (``"home"`` or ``"detail"``). Chart-timeframe and
            overlay controls are only shown on the detail view.

    Returns:
        A dict with keys:

        - ``chart_timeframe`` (str): Profile key whose dataset feeds the charts.
        - ``show_debug`` (bool): Whether to render diagnostics/debug panels.
        - ``show_volume`` / ``show_rsi`` / ``show_macd`` / ``show_bollinger``
          (bool): Chart overlay toggles.
    """
    with st.sidebar:
        st.title("⚙️ Controls")

        # ── Navigation ────────────────────────────────────────────────────
        if st.button("🏠 Home", width="stretch"):
            st.session_state["view"] = "home"
            st.rerun()

        # ── Data source: Upstox only (no fallback) ────────────────────────
        if settings.UPSTOX_ANALYTICS_TOKEN:
            st.caption("🟢 Upstox-only mode — Yahoo fallback disabled")
        else:
            st.error(
                "⛔ UPSTOX_ANALYTICS_TOKEN not set in .env. This build is "
                "Upstox-only; set the token to fetch data."
            )

        st.divider()

        # ── Instrument switcher (search + quick-select) ───────────────────
        _render_instrument_switcher()

        st.divider()

        # ── Chart timeframe + overlays (detail view only) ─────────────────
        profiles = settings.TIMEFRAME_PROFILES
        chart_timeframe = next(
            (p.key for p in profiles if p.key == "short"), profiles[0].key
        )
        show_volume = show_rsi = show_macd = True
        show_bollinger = False

        if view == "detail":
            st.subheader("Chart timeframe")
            labels = [p.label for p in profiles]
            default_label = next(
                (p.label for p in profiles if p.key == "short"), labels[0]
            )
            chart_label = st.radio(
                "Show charts for",
                labels,
                index=labels.index(default_label),
                help="Recommendation cards always cover all three horizons; this "
                "picks the data series drawn in the candlestick and sub-charts.",
            )
            chart_timeframe = next(p.key for p in profiles if p.label == chart_label)

            st.divider()
            st.subheader("Chart overlays")
            show_volume = st.checkbox("Volume", value=True)
            show_rsi = st.checkbox("RSI", value=True)
            show_macd = st.checkbox("MACD", value=True)
            show_bollinger = st.checkbox("Bollinger Bands", value=False)
            st.divider()

        # ── Advanced / diagnostics (off by default) ───────────────────────
        with st.expander("🔧 Advanced / Diagnostics"):
            show_debug = st.checkbox(
                "Show data diagnostics & debug panels",
                value=False,
                help="Per-timeframe candle counts, expected-vs-returned, raw "
                "endpoint URLs, request params, and response metadata.",
            )

        st.caption("Data via Upstox · Built with Streamlit")

    logger.debug(
        "Sidebar config: view=%s chart_timeframe=%s show_debug=%s",
        view, chart_timeframe, show_debug,
    )

    return {
        "chart_timeframe": chart_timeframe,
        "show_debug": show_debug,
        "show_volume": show_volume,
        "show_rsi": show_rsi,
        "show_macd": show_macd,
        "show_bollinger": show_bollinger,
    }
