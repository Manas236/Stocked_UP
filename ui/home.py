"""Home dashboard view: market overview, watchlist grid, and search.

This is the landing screen shown before the user drills into a single
instrument. It renders three things:

1. A **search box** that runs free-text through :func:`data.symbol_resolver.resolve`
   so "nifty 50", "reliance", "hdfc bank" all work, with "did you mean"
   suggestions when the query is ambiguous.
2. A **market overview** strip of indices (NIFTY 50, BANK NIFTY, …).
3. A **watchlist grid** of equities, each card showing live price, day change,
   and a short-term BUY/HOLD/SELL read.

Navigation is via ``st.session_state``: selecting an instrument sets
``active_ticker``/``view="detail"`` and reruns, which ``app.py`` routes to the
detail view. Per-instrument snapshots are cached so bouncing between home and
detail does not refetch the whole board.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

import pandas as pd
import streamlit as st

from banking.routing import is_banking_symbol
from banking.signals import signal_for as banking_signal_for
from config.settings import (
    BANKING_MODULE_ENABLED,
    FMCG_MODULE_ENABLED,
    IT_MODULE_ENABLED,
    SECTOR_PARAMETER_OVERRIDES,
    TimeframeProfile,
    equities_by_sector,
    get_sector,
    get_timeframe_profile,
    instrument_display_name,
    is_index,
    profile_for,
    settings,
)
from data.symbol_resolver import resolve
from data.upstox_provider import UpstoxProvider
from fmcg.routing import is_fmcg_symbol
from fmcg.signals import signal_for as fmcg_signal_for
from it.routing import is_it_symbol
from it.signals import signal_for as it_signal_for
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine
from utils.logger import get_logger

logger = get_logger(__name__)

_SIGNAL_ICON: Dict[str, str] = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}
_SIGNAL_COLOUR: Dict[str, str] = {"BUY": "#66bb6a", "SELL": "#ef5350", "HOLD": "#b0bec5"}

# The horizon used for the at-a-glance signal on home cards. The full detail
# view still computes all three horizons.
_GLANCE_KEY = "short"

# Cache-buster for the snapshot cache: a short fingerprint of the active sector
# overrides. Passed into ``_snapshot`` so editing SECTOR_PARAMETER_OVERRIDES
# invalidates cached glance signals instead of serving stale (pre-tune) results.
_OVERRIDES_VERSION = hashlib.sha1(
    json.dumps(SECTOR_PARAMETER_OVERRIDES, sort_keys=True, default=str).encode()
).hexdigest()[:12]


def go_to_detail(ticker: str) -> None:
    """Switch to the detail view for *ticker* and rerun."""
    # Clear any lingering failed-search state so returning to home is clean.
    st.session_state.pop("search_fail", None)
    st.session_state["active_ticker"] = ticker
    st.session_state["view"] = "detail"
    st.rerun()


def _glance_signal(
    df: pd.DataFrame, ticker: str, profile: TimeframeProfile, token: str
) -> RecommendationResult:
    """Return the glance signal for a home card.

    The sector dispatch branches for the home board: when a sector module is
    enabled and *ticker* belongs to its universe, the signal is resolved through
    that module's ``signal_for`` (so the board card agrees with the sector
    detail view); otherwise the base :class:`TechnicalEngine` is used, exactly
    as before. The universes are disjoint, so at most one branch fires. A
    sector-module failure is caught and degraded to the technical signal so a
    card can never blank.
    """
    if BANKING_MODULE_ENABLED and is_banking_symbol(ticker):
        try:
            return banking_signal_for(df, ticker, profile, token=token)
        except Exception as exc:  # noqa: BLE001 - degrade to technical, never blank a card
            logger.warning("Banking glance failed for %s; using technical signal: %s", ticker, exc)
    if FMCG_MODULE_ENABLED and is_fmcg_symbol(ticker):
        try:
            return fmcg_signal_for(df, ticker, profile, token=token)
        except Exception as exc:  # noqa: BLE001 - degrade to technical, never blank a card
            logger.warning("FMCG glance failed for %s; using technical signal: %s", ticker, exc)
    if IT_MODULE_ENABLED and is_it_symbol(ticker):
        try:
            return it_signal_for(df, ticker, profile, token=token)
        except Exception as exc:  # noqa: BLE001 - degrade to technical, never blank a card
            logger.warning("IT glance failed for %s; using technical signal: %s", ticker, exc)
    return TechnicalEngine().generate(df, ticker, profile)


@st.cache_data(ttl=300, show_spinner=False)
def _snapshot(ticker: str, token: str, params_version: str) -> Dict[str, Any]:
    """Return a lightweight price + single-signal snapshot for one instrument.

    Cached for 5 minutes per (ticker, token, params_version) so the home board
    loads once and survives navigation. ``params_version`` is a fingerprint of
    the active sector overrides — it is unused inside the function and exists
    only to bust the cache when those overrides change. Never raises — failures
    land in the ``error`` field.
    """
    snap: Dict[str, Any] = {
        "ticker": ticker,
        "name": instrument_display_name(ticker),
        "is_index": is_index(ticker),
        "sector": get_sector(ticker),
        "ltp": None,
        "change_pct": None,
        "signal": None,
        "confidence": None,
        "error": None,
    }
    if not token:
        snap["error"] = "No Upstox token"
        return snap
    try:
        provider = UpstoxProvider(api_token=token)
        res = resolve(ticker)
        key = res.instrument_key if res.ok else None

        quote = provider.fetch_live_quote(ticker, instrument_key=key)
        ltp, open_ = quote.get("ltp"), quote.get("open")
        snap["ltp"] = ltp
        if ltp is not None and open_:
            snap["change_pct"] = (ltp - open_) / open_ * 100.0

        # Sector-adjusted profile: gate and generate both use the effective
        # profile so an override that widens min_bars stays consistent. The
        # fetch still uses the base window (period/interval are never overridden).
        profile = profile_for(ticker, get_timeframe_profile(_GLANCE_KEY))
        fetch = provider.fetch_with_metadata(
            ticker, profile.period, profile.interval, instrument_key=key)
        if fetch.ok and fetch.candle_count >= profile.min_bars:
            result = _glance_signal(fetch.df, ticker, profile, token)
            snap["signal"] = result.signal
            snap["confidence"] = result.confidence
        elif fetch.error:
            snap["error"] = fetch.error
    except Exception as exc:  # noqa: BLE001 — snapshot must never break the grid
        snap["error"] = str(exc)
        logger.warning("Home snapshot failed for %s: %s", ticker, exc)
    return snap


def _price_str(snap: Dict[str, Any]) -> str:
    ltp = snap.get("ltp")
    return f"₹{ltp:,.2f}" if ltp is not None else "—"


def _delta_str(snap: Dict[str, Any]):
    pct = snap.get("change_pct")
    return f"{pct:+.2f}%" if pct is not None else None


def _signal_caption(snap: Dict[str, Any]) -> str:
    sig = snap.get("signal")
    if not sig:
        return ""
    icon = _SIGNAL_ICON.get(sig, "⚪")
    colour = _SIGNAL_COLOUR.get(sig, "#b0bec5")
    conf = snap.get("confidence")
    conf_txt = f" · {conf * 100:.0f}%" if conf is not None else ""
    return (
        f"<span style='color:{colour};font-weight:700;'>{icon} {sig}</span>"
        f"<span style='color:#90a4ae;'>{conf_txt}</span>"
    )


def _render_card(snap: Dict[str, Any]) -> None:
    """Render one clickable instrument card inside the current column."""
    ticker = snap["ticker"]
    with st.container(border=True):
        st.metric(snap["name"], _price_str(snap), delta=_delta_str(snap))
        caption = _signal_caption(snap)
        if caption:
            st.markdown(caption, unsafe_allow_html=True)
        elif snap.get("error"):
            st.caption("⚠️ signal unavailable")
        if st.button("View analysis →", key=f"open_{ticker}", width="stretch"):
            go_to_detail(ticker)


def _render_search() -> None:
    """Render the search box and resolve free-text input via the transformer."""
    with st.form("home_search", clear_on_submit=False):
        cols = st.columns([5, 1])
        with cols[0]:
            query = st.text_input(
                "Search any stock or index",
                placeholder="e.g. Nifty 50, RELIANCE, HDFC Bank",
                label_visibility="collapsed",
            )
        with cols[1]:
            submitted = st.form_submit_button("Search", width="stretch")

    if submitted and query.strip():
        res = resolve(query)
        if res.ok:
            # Resolved cleanly — jump straight to the detail view.
            go_to_detail(res.ticker)
        else:
            # Persist the failure so the suggestion buttons survive the rerun
            # their own click triggers (an unrendered button can't be clicked).
            st.session_state["search_fail"] = res

    fail = st.session_state.get("search_fail")
    if fail is not None:
        st.warning(fail.message)
        if fail.suggestions:
            sugg_cols = st.columns(len(fail.suggestions))
            for col, (ticker, name) in zip(sugg_cols, fail.suggestions):
                with col:
                    if st.button(name, key=f"sugg_{ticker}", width="stretch"):
                        go_to_detail(ticker)


def render_home(token: str) -> None:
    """Render the full home dashboard.

    Args:
        token: Upstox analytics token; an empty string renders the board
            without live prices/signals (search and navigation still work).
    """
    st.title("📈 Stock Dashboard")
    st.caption(
        "Search any NSE or BSE stock or index (by name or symbol), "
        "or pick one from your watchlist below."
    )

    _render_search()
    st.divider()

    # ── Market overview (indices) ────────────────────────────────────────────
    st.subheader("Markets")
    with st.spinner("Loading market overview…"):
        index_snaps = [
            _snapshot(t, token, _OVERRIDES_VERSION) for t in settings.INDEX_TICKERS
        ]
    index_cols = st.columns(len(index_snaps) or 1)
    for col, snap in zip(index_cols, index_snaps):
        with col:
            _render_card(snap)

    st.divider()

    # ── Watchlist grouped by sector ──────────────────────────────────────────
    st.subheader("Your watchlist")
    groups = equities_by_sector()
    with st.spinner("Loading watchlist…"):
        snaps_by_ticker = {
            t: _snapshot(t, token, _OVERRIDES_VERSION)
            for tickers in groups.values()
            for t in tickers
        }

    per_row = 4
    for sector, tickers in groups.items():
        # Single-stock sectors (Energy, Finance, Infrastructure) render as a
        # one-card section for now.
        st.markdown(f"#### {sector}")
        sector_snaps = [snaps_by_ticker[t] for t in tickers]
        for start in range(0, len(sector_snaps), per_row):
            row = sector_snaps[start:start + per_row]
            cols = st.columns(per_row)
            for col, snap in zip(cols, row):
                with col:
                    _render_card(snap)

    st.caption("Data via Upstox · prices/signals cached for 5 min")
