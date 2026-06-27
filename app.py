"""Stock Recommendation Dashboard — Streamlit entry point (Upstox-only mode).

Run with::

    streamlit run app.py

This build runs in **Upstox-only diagnostic mode**. There is no Yahoo Finance
fallback: every timeframe is fetched from Upstox, and any failure or shortfall
is reported in the UI rather than masked by switching providers. The goal is to
diagnose whether Upstox returns the expected historical data per timeframe.

Per timeframe the UI shows: the provider used, the interval requested, the
interval actually returned (inferred from candle spacing), the candle count, and
the first/last candle dates. An optional debug panel exposes the exact endpoint
URL, request parameters, raw response metadata, and any error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import streamlit as st

from config.settings import (
    get_timeframe_profile,
    instrument_display_name,
    is_index,
    settings,
)
from data import instrument_master
from data.symbol_resolver import resolve
from data.upstox_provider import UpstoxFetchResult, UpstoxProvider
from indicators.momentum import calculate_rsi
from indicators.trend import calculate_macd, calculate_sma
from indicators.volatility import calculate_bollinger_bands
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine
from ui.charts import candlestick_chart, macd_chart, rsi_chart, volume_chart
from ui.components import (
    render_error_banner,
    render_indicator_table,
    render_live_quote_banner,
    render_loading_spinner,
    render_recommendation_card,
    render_timeframe_summary,
)
from ui.home import render_home
from ui.sidebar import render_sidebar
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title=settings.APP_TITLE,
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

@dataclass
class TimeframeRun:
    """Everything computed for one timeframe in a single app run."""

    profile: object
    fetch: UpstoxFetchResult
    result: Optional[RecommendationResult] = None
    engine_error: Optional[str] = None

    @property
    def enough_bars(self) -> bool:
        return self.fetch.ok and self.fetch.candle_count >= self.profile.min_bars


def _approx_expected_bars(period: str, interval: str) -> int:
    """Rough expected candle count for a period/interval (NSE ~375 min/day)."""
    days = settings.PERIOD_TO_DAYS.get(period, 365)
    trading_days = days * 5 / 7
    if interval.endswith("m"):
        minutes = int(interval[:-1])
        bars_per_day = max(1, round(375 / minutes))
        return round(trading_days * bars_per_day)
    if interval in ("60m", "1h"):
        return round(trading_days * 6)
    if interval == "1d":
        return round(trading_days)
    if interval == "1wk":
        return round(days / 7)
    if interval == "1mo":
        return round(days / 30)
    return round(trading_days)


def _fmt_date(ts) -> str:
    return ts.strftime("%Y-%m-%d %H:%M") if ts is not None else "—"


def _render_profiles_overview() -> None:
    """Show which timeframe profile maps to which period/interval (req. 6)."""
    rows = [
        {
            "Timeframe": p.label,
            "Period": p.period,
            "Interval": p.interval,
            "Min bars": p.min_bars,
        }
        for p in settings.TIMEFRAME_PROFILES
    ]
    import pandas as pd

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_diagnostics(run: TimeframeRun) -> None:
    """Render the per-card data diagnostics (req. 3 + 7)."""
    fetch = run.fetch
    profile = run.profile

    st.caption(f"**Provider:** {UpstoxProvider.PROVIDER_NAME}")
    st.caption(
        f"**Interval:** requested `{fetch.requested_interval}` · "
        f"returned `{fetch.detected_interval or '—'}`"
    )
    st.caption(
        f"**Candles:** {fetch.candle_count} normalised "
        f"(raw {fetch.raw_candle_count}, ~{_approx_expected_bars(profile.period, profile.interval)} expected)"
    )
    st.caption(f"**Range:** {_fmt_date(fetch.first_date)} → {_fmt_date(fetch.last_date)}")

    if fetch.ok and not run.enough_bars:
        st.warning(
            "Insufficient data — not falling back.\n\n"
            f"- Minimum bars required: **{profile.min_bars}**\n"
            f"- Bars received: **{fetch.candle_count}**\n"
            f"- Raw candles returned: **{fetch.raw_candle_count}**\n"
            f"- Approx. expected for window: **~{_approx_expected_bars(profile.period, profile.interval)}**"
        )
    if run.engine_error:
        st.error(f"Indicator engine error: {run.engine_error}")


def _render_debug_panel(run: TimeframeRun) -> None:
    """Render the raw Upstox request/response debug panel (req. 4)."""
    fetch = run.fetch
    with st.expander(f"🔧 Debug · {run.profile.label}"):
        st.markdown("**Endpoint called**")
        st.code(fetch.endpoint_url or "(no request made)", language="text")
        st.markdown("**Request parameters**")
        st.json(fetch.request_params())
        st.markdown("**Response metadata**")
        st.json(
            {
                "http_status": fetch.http_status,
                "raw_candle_count": fetch.raw_candle_count,
                "normalised_candle_count": fetch.candle_count,
                "detected_interval": fetch.detected_interval,
                "first_candle": _fmt_date(fetch.first_date),
                "last_candle": _fmt_date(fetch.last_date),
            }
        )
        if fetch.error:
            st.markdown("**Error**")
            st.error(fetch.error)


def _init_state() -> None:
    """Initialise navigation state on first run."""
    if "view" not in st.session_state:
        st.session_state["view"] = "home"
    if "active_ticker" not in st.session_state:
        st.session_state["active_ticker"] = settings.INDEX_TICKERS[0]


def main() -> None:
    """Top-level router: render the sidebar, then the home or detail view."""
    _init_state()
    view: str = st.session_state["view"]

    # The sidebar may navigate (Home button, instrument switcher) and rerun,
    # so render it before the main content for the current view.
    config = render_sidebar(view)

    # ── Hard requirement: Upstox token ──────────────────────────────────────────
    if not settings.UPSTOX_ANALYTICS_TOKEN:
        render_error_banner(
            "UPSTOX_ANALYTICS_TOKEN is not set. This build is Upstox-only "
            "(Yahoo Finance fallback has been removed). Add the token to your "
            ".env and reload."
        )
        return

    # Warm the instrument universe once (downloads + caches on first run).
    with st.spinner("Loading instrument list…"):
        instrument_master.ensure_loaded()

    if view == "home":
        render_home(settings.UPSTOX_ANALYTICS_TOKEN)
        return

    render_detail(st.session_state["active_ticker"], config)


def render_detail(ticker: str, config: Dict[str, object]) -> None:
    """Render the full multi-timeframe analysis for a single instrument."""
    chart_key: str = config["chart_timeframe"]
    show_debug: bool = config["show_debug"]

    logger.info("Detail view (Upstox-only): ticker=%s chart_timeframe=%s", ticker, chart_key)

    provider = UpstoxProvider(api_token=settings.UPSTOX_ANALYTICS_TOKEN)
    engine = TechnicalEngine()

    # Resolve once to the authoritative Upstox key for every fetch below.
    res = resolve(ticker)
    instrument_key = res.instrument_key if res.ok else None
    display_name = res.display_name if res.ok else instrument_display_name(ticker)
    asset_type = res.asset_type if res.ok else ("index" if is_index(ticker) else "equity")

    # ── Header ──────────────────────────────────────────────────────────────────
    if st.button("← Back to home"):
        st.session_state["view"] = "home"
        st.rerun()

    kind = "Index" if asset_type == "index" else "Equity"
    st.title(f"📈 {display_name}")
    st.caption(f"{ticker} · {kind} · 🟢 Upstox-only mode")

    # ── Live quote up top ───────────────────────────────────────────────────────
    try:
        quote = provider.fetch_live_quote(ticker, instrument_key=instrument_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Upstox live quote failed: %s", exc)
        quote = None
    render_live_quote_banner(quote, provider_name=UpstoxProvider.PROVIDER_NAME)

    # ── Timeframe profile overview (diagnostics only) ───────────────────────────
    if show_debug:
        st.subheader("Upstox multi-timeframe diagnostics")
        _render_profiles_overview()
    st.divider()

    # ── Fetch + analyse every timeframe (no fallback) ───────────────────────────
    runs: Dict[str, TimeframeRun] = {}
    results: Dict[str, Optional[RecommendationResult]] = {}

    for profile in settings.TIMEFRAME_PROFILES:
        with render_loading_spinner(f"Fetching {ticker} · {profile.label} from Upstox…"):
            fetch = provider.fetch_with_metadata(
                ticker, profile.period, profile.interval, instrument_key=instrument_key)
        run = TimeframeRun(profile=profile, fetch=fetch)

        if run.enough_bars:
            # Log the dataframe shape before indicators are calculated (req. 5).
            logger.info(
                "[%s] DataFrame shape before indicators: %s (interval requested=%s, detected=%s)",
                profile.label,
                fetch.df.shape,
                profile.interval,
                fetch.detected_interval,
            )
            try:
                run.result = engine.generate(fetch.df, ticker, profile)
            except Exception as exc:  # noqa: BLE001
                run.engine_error = str(exc)
                logger.error("Engine failed for %s [%s]: %s", ticker, profile.label, exc)
        else:
            logger.warning(
                "[%s] insufficient/failed: ok=%s candles=%d min=%d error=%s",
                profile.label, fetch.ok, fetch.candle_count, profile.min_bars, fetch.error,
            )

        runs[profile.key] = run
        results[profile.label] = run.result

    # ── Consensus banner ────────────────────────────────────────────────────────
    render_timeframe_summary(results)
    st.divider()

    # ── One card per timeframe with full diagnostics ─────────────────────────────
    columns = st.columns(len(settings.TIMEFRAME_PROFILES))
    for col, profile in zip(columns, settings.TIMEFRAME_PROFILES):
        with col:
            run = runs[profile.key]
            if run.result is not None:
                render_recommendation_card(run.result, subtitle=profile.description)
            else:
                st.markdown(f"### {profile.label}")
                if run.fetch.error:
                    st.error(f"Upstox fetch failed: {run.fetch.error}")
                elif show_debug:
                    st.warning("No recommendation (see diagnostics below).")
                else:
                    st.warning(
                        "No recommendation — enable **Advanced / Diagnostics** "
                        "in the sidebar for details."
                    )

            # Per-timeframe diagnostics and debug panels are advanced-only.
            if show_debug:
                _render_diagnostics(run)
                _render_debug_panel(run)

    st.divider()

    # ── Charts for the selected timeframe (strict — no silent switching) ─────────
    chart_profile = get_timeframe_profile(chart_key)
    chart_run = runs.get(chart_key)
    st.subheader(f"Charts · {chart_profile.label}")

    if chart_run is None or not chart_run.fetch.ok or chart_run.fetch.candle_count < 2:
        st.info(
            f"No Upstox data available for the **{chart_profile.label}** timeframe, "
            "so charts cannot be drawn. Pick another timeframe in the sidebar, or "
            "enable **Advanced / Diagnostics** to see why."
        )
        return

    df_chart = chart_run.fetch.df

    sma_short = calculate_sma(df_chart, chart_profile.sma_short)
    sma_long = calculate_sma(df_chart, chart_profile.sma_long)

    try:
        fig_candle = candlestick_chart(df_chart, ticker, sma_short, sma_long)

        if config["show_bollinger"]:
            import plotly.graph_objects as go

            bb_df = calculate_bollinger_bands(
                df_chart, chart_profile.bb_period, std_dev=chart_profile.bb_std
            )
            fig_candle.add_trace(
                go.Scatter(
                    x=bb_df.index,
                    y=bb_df["bb_upper"],
                    mode="lines",
                    name="BB Upper",
                    line={"color": "#ff8a65", "width": 1, "dash": "dot"},
                )
            )
            fig_candle.add_trace(
                go.Scatter(
                    x=bb_df.index,
                    y=bb_df["bb_lower"],
                    mode="lines",
                    name="BB Lower",
                    line={"color": "#ff8a65", "width": 1, "dash": "dot"},
                    fill="tonexty",
                    fillcolor="rgba(255,138,101,0.05)",
                )
            )

        st.plotly_chart(fig_candle, use_container_width=True)
    except Exception as exc:
        render_error_banner(f"Candlestick chart error: {exc}")
        logger.error("Candlestick chart error: %s", exc)

    col_left, col_right = st.columns([1, 1])

    if config["show_rsi"]:
        try:
            rsi_series = calculate_rsi(df_chart, chart_profile.rsi_period)
            with col_left:
                st.plotly_chart(rsi_chart(rsi_series), use_container_width=True)
        except Exception as exc:
            render_error_banner(f"RSI chart error: {exc}")
            logger.error("RSI chart error: %s", exc)

    if config["show_macd"]:
        try:
            macd_data = calculate_macd(
                df_chart,
                chart_profile.macd_fast,
                chart_profile.macd_slow,
                chart_profile.macd_signal,
            )
            with col_right:
                st.plotly_chart(macd_chart(macd_data), use_container_width=True)
        except Exception as exc:
            render_error_banner(f"MACD chart error: {exc}")
            logger.error("MACD chart error: %s", exc)

    if config["show_volume"]:
        try:
            st.plotly_chart(volume_chart(df_chart), use_container_width=True)
        except Exception as exc:
            render_error_banner(f"Volume chart error: {exc}")
            logger.error("Volume chart error: %s", exc)

    st.subheader(f"Indicator readings · {chart_profile.label}")
    if chart_run.result is not None:
        render_indicator_table(chart_run.result.indicator_values)
    else:
        st.info("No indicator values to display for this timeframe.")


if __name__ == "__main__":
    main()
else:
    # Streamlit re-executes the module top-level on every interaction;
    # calling main() at module scope ensures the app runs in both modes.
    main()
