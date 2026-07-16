"""End-to-end navigation & search tests that drive the *real* Streamlit app.

Why this file exists
--------------------
The "search Yes Bank → lands on Nifty 50" bug slipped through because every
existing test (and every manual dry-run) exercised :func:`resolve` in
isolation — and the resolver was *correct*. The defect lived in a UI
invariant: the sidebar quick-select selectbox couldn't represent a ticker
outside the curated watchlist, so it silently re-navigated to the first entry
(``NIFTY 50``).

Unit tests can't catch that class of bug; only *running the app* can. This
module uses Streamlit's :class:`AppTest` to boot ``app.py`` headlessly, offline,
and assert on where navigation actually lands — the same thing you'd check by
hand, but automated and repeatable.

The standardized pattern (reuse it for any new nav/search test)
---------------------------------------------------------------
1. Call :func:`_offline_app` to get a booted ``AppTest`` with:
     * a small injected instrument universe (no network),
     * the Upstox provider stubbed to offline (no live quotes / candles),
     * a fake token so ``main()`` clears the "token not set" gate.
2. Drive it like a user: set widget values / click buttons, then ``at.run()``.
3. Assert on ``at.session_state["view"]`` / ``["active_ticker"]`` — i.e. where
   you ended up — and on ``at.exception`` being empty.

THE core invariant every instrument must satisfy:
    navigating to a resolvable instrument must LAND on that instrument —
    never bounce to another one.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from config.settings import settings
from data import instrument_master as im
from data.instrument_master import InstrumentRecord
from data.upstox_provider import UpstoxFetchResult, UpstoxProvider

# A tiny universe: two curated watchlist names + one that is deliberately NOT in
# INDEX_TICKERS/DEFAULT_TICKERS (YESBANK), which is exactly what tripped the bug.
_UNIVERSE = [
    InstrumentRecord("YESBANK.NS", "YESBANK", "Yes Bank Limited",
                     "NSE_EQ|INE528G01035", "NSE", "equity"),
    InstrumentRecord("TECHM.NS", "TECHM", "Tech Mahindra Limited",
                     "NSE_EQ|INE669C01036", "NSE", "equity"),
    InstrumentRecord("RELIANCE.NS", "RELIANCE", "Reliance Industries",
                     "NSE_EQ|INE002A01018", "NSE", "equity"),
]


@pytest.fixture
def _offline_app(monkeypatch: pytest.MonkeyPatch):
    """Return a factory that boots ``app.py`` fully offline via ``AppTest``.

    Handles the three things that would otherwise make the app hit the network
    or bail at the token gate: injects a fixed universe, stubs the provider, and
    supplies a fake token. Restores global state on teardown.
    """
    im.set_records_for_testing(_UNIVERSE)

    # Provider → offline: a null live quote and an always-"insufficient" fetch.
    # Neither raises, so the detail view renders its "no recommendation" path
    # instead of crashing — enough to exercise navigation.
    monkeypatch.setattr(
        UpstoxProvider, "fetch_live_quote",
        lambda self, ticker, instrument_key=None: {
            "ticker": ticker, "ltp": None, "open": None, "high": None,
            "low": None, "volume": None, "market_cap": None},
    )
    monkeypatch.setattr(
        UpstoxProvider, "fetch_with_metadata",
        lambda self, ticker, period, interval, instrument_key=None:
            UpstoxFetchResult(ticker=ticker, period=period,
                              requested_interval=interval, error="offline test"),
    )

    # Settings is a frozen dataclass; bypass frozen-ness to set a fake token so
    # main() clears the "UPSTOX_ANALYTICS_TOKEN not set" guard. Restored below.
    original_token = settings.UPSTOX_ANALYTICS_TOKEN
    object.__setattr__(settings, "UPSTOX_ANALYTICS_TOKEN", "TESTTOKEN")

    def _boot(view: str = "home", active_ticker: str | None = None) -> AppTest:
        at = AppTest.from_file("app.py", default_timeout=30)
        at.session_state["view"] = view
        if active_ticker is not None:
            at.session_state["active_ticker"] = active_ticker
        at.run()
        return at

    try:
        yield _boot
    finally:
        object.__setattr__(settings, "UPSTOX_ANALYTICS_TOKEN", original_token)
        im.set_records_for_testing([])


# ── The invariant: navigation must land where you asked ──────────────────────

@pytest.mark.parametrize("ticker", [
    "YESBANK.NS",   # out-of-watchlist equity — the original regression
    "TECHM.NS",     # another out-of-watchlist equity
    "RELIANCE.NS",  # in the curated watchlist
    "NIFTY 50",     # an index (first quick-select entry)
    "BANKNIFTY",    # an index that is NOT first
])
def test_detail_view_does_not_bounce(_offline_app, ticker):
    """Opening any instrument's detail view must stay on that instrument.

    Regression guard for the sidebar quick-select bounce: an active ticker that
    the selectbox can't represent used to re-navigate to NIFTY 50.
    """
    at = _offline_app(view="detail", active_ticker=ticker)

    assert not at.exception, f"app raised for {ticker}: {at.exception}"
    assert at.session_state["view"] == "detail"
    assert at.session_state["active_ticker"] == ticker, (
        f"navigation bounced: asked for {ticker}, landed on "
        f"{at.session_state['active_ticker']}"
    )


# ── End-to-end: typing in the home search and submitting ─────────────────────

def test_home_search_navigates_to_searched_stock(_offline_app):
    """Typing 'yes bank' in the home search and submitting lands on Yes Bank.

    This is the exact user flow that was broken end-to-end (search resolved,
    then the sidebar bounced the result to NIFTY 50).
    """
    at = _offline_app(view="home")
    assert not at.exception

    # The home search box (label distinguishes it from the sidebar's box).
    box = next(t for t in at.text_input if "Search any stock" in t.label)
    box.set_value("yes bank")

    # Submit its form (the home form's submit button carries label "Search").
    submit = next(b for b in at.button if b.label == "Search")
    submit.click()
    at.run()

    assert not at.exception
    assert at.session_state["view"] == "detail"
    assert at.session_state["active_ticker"] == "YESBANK.NS"


def test_sidebar_search_navigates_to_searched_stock(_offline_app):
    """The sidebar free-text search must also land on the searched stock."""
    at = _offline_app(view="home")

    box = next(t for t in at.text_input if "search by name" in t.label.lower())
    box.set_value("techm")  # symbol resolves exactly → TECHM.NS

    # Both search forms expose a "Search" button; click the last (sidebar) one.
    [b for b in at.button if b.label == "Search"][-1].click()
    at.run()

    assert not at.exception
    assert at.session_state["view"] == "detail"
    assert at.session_state["active_ticker"] == "TECHM.NS"
