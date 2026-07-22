"""IT signal engine (thin sector declaration).

Mirrors ``banking/signals.py`` and ``fmcg/signals.py``: the composition machinery
lives in :mod:`sectors.signals`; this module only **declares** what is
IT-specific - its metric specs + thresholds, its three macro overlays, and the
overlay order - then calls :func:`sectors.signals.finalize_signal`.

Overlay model - the **first-class voter** model (see
:mod:`recommendations.overlay_voting`):

* **Market, growth & deal votes**: Nifty IT sector regime, relative strength vs
  NIFTY IT, FII/DII flow tilt, and three macro tilts -
    - *USD/INR* direction, **sign-flipped vs FMCG**: a weakening rupee lifts the
      reported (INR) revenue and margins of exporters, so it is a *tailwind*;
    - *US 10Y* yield direction: rising = tighter conditions / client-budget
      headwind;
    - *NASDAQ-100* direction: rising = tech-demand tailwind -
  plus growth & franchise (constant-currency revenue growth, utilization, deal
  TCV, RoE).
* **Margin & delivery-cost pressure** keeps the hybrid **risk-guard**: a
  *deteriorating* read (EBIT-margin contraction or rising attrition) is a one-way
  veto that only caps a BUY to HOLD; an *improving* read is a BUY vote.

The data-source fetchers are bound into this module's namespace (and called by
that local name) so the offline test stubs and monkeypatches take effect.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from config.settings import TimeframeProfile, default_timeframe_profile, settings
from it.data_sources import (
    fetch_fii_dii_flows,
    fetch_nasdaq100,
    fetch_niftyit_candles,
    fetch_us10y_yield,
    fetch_usdinr_rate,
    get_fundamentals,
)
from recommendations.scoring import SignalScorer
from recommendations.technical_engine import TechnicalEngine
from sectors.routing import bare_symbol
from sectors.signals import (  # noqa: F401  (OverlayOutcome re-exported for tests/visuals)
    MacroOverlaySpec,
    OverlayOutcome,
    SectorSignalResult,
    _MetricSpec,
    _score,
    confirm_overlay,
    finalize_signal,
    flows_overlay,
    gate_overlay,
    macro_series_overlay,
    regime_overlay,
    relative_strength_overlay,
)

# Sector bundle alias (identical shape for every sector; kept for readability).
ITSignalResult = SectorSignalResult

# ── Tunable overlay parameters (IT-specific heuristics, kept local) ───────────
# USD/INR: a move of at least this many rupees counts as a trend.
_USDINR_MOVE: float = 0.30
# US 10Y: a move of at least this many percentage points counts as a trend.
_US10Y_MOVE_PP: float = 0.10
# NASDAQ-100: an absolute index-point move of at least this much over the window
# counts as a trend. A pragmatic noise floor for a ~20k-level index; the tilt is
# only a light (0.5-weight) vote.
_NASDAQ_MOVE_PTS: float = 200.0
# Trend classification floor. IT margins/attrition/utilization move in modest
# steps per quarter; sub-floor moves read "stable" and cannot flip the signal.
_TREND_MIN_DELTA: float = 0.30

# Margin & delivery-cost thresholds. EBIT-margin LOW is set BELOW the
# structurally lower-margin majors (Wipro/TechM/LTIM ~15-17%) so a LEVEL read
# only flags genuine collapse; the TREND read catches contraction wherever it
# starts. Attrition HIGH flags an elevated LTM level; the trend catches rises.
_EBIT_MARGIN_LOW: float = 14.0
_ATTRITION_HIGH: float = 18.0

# Growth & franchise thresholds (minimum "strong"/"healthy" for higher-is-better).
_REVENUE_GROWTH_CC_STRONG: float = 4.0   # CC growth has run low single-digit lately
_UTILIZATION_STRONG: float = 85.0
_DEAL_TCV_STRONG: float = 1.0            # USD bn of new-deal TCV in the quarter
_ROE_STRONG: float = 25.0               # IT is a high-RoE sector


# Margin & delivery-cost metric set (drives the risk-guard gate and its panel).
_MARGIN_SPECS = (
    _MetricSpec("EBIT margin", lambda r: r.ebit_margin_pct, False, _EBIT_MARGIN_LOW),
    _MetricSpec("Attrition", lambda r: r.attrition_pct, True, _ATTRITION_HIGH),
)

# Growth, deal-momentum & franchise metric set (confirm/strengthen only).
_GROWTH_SPECS = (
    _MetricSpec("Revenue growth (CC)", lambda r: r.revenue_growth_cc_pct, False, _REVENUE_GROWTH_CC_STRONG),
    _MetricSpec("Utilization", lambda r: r.utilization_pct, False, _UTILIZATION_STRONG),
    _MetricSpec("Deal TCV", lambda r: r.deal_tcv_usd_bn, False, _DEAL_TCV_STRONG),
    _MetricSpec("RoE", lambda r: r.roe_pct, False, _ROE_STRONG),
)

# USD/INR direction - SIGN-FLIPPED vs FMCG: a weakening rupee lifts exporters'
# reported INR revenue/margins (tailwind); a strengthening rupee is a headwind.
_USDINR_SPEC = MacroOverlaySpec(
    name="USD/INR rate", category="usdinr", label="USD/INR",
    keywords=("usdinr", "rate", "value"), threshold=_USDINR_MOVE,
    rising=("bullish", "rupee weakening (export-revenue tailwind)"),
    falling=("bearish", "rupee strengthening (export-revenue headwind)"),
    unit="", change_suffix="", obs_noun="rate observation",
)

# US 10Y direction: rising yields tighten global conditions and crimp client tech
# budgets - a headwind for IT services demand.
_US10Y_SPEC = MacroOverlaySpec(
    name="US 10Y Treasury yield", category="us10y", label="US 10Y",
    keywords=("us10y", "value", "dgs10", "yield", "rate"), threshold=_US10Y_MOVE_PP,
    rising=("bearish", "rising (tighter conditions / client-budget headwind)"),
    falling=("bullish", "falling (easier conditions tailwind)"),
    unit="%", change_suffix="pp", obs_noun="yield observation",
)

# NASDAQ-100 direction: a demand / risk-appetite proxy for the markets IT sells
# into - rising = tailwind, falling = headwind.
_NASDAQ_SPEC = MacroOverlaySpec(
    name="NASDAQ-100 index", category="nasdaq", label="NASDAQ-100",
    keywords=("nasdaq", "close", "value"), threshold=_NASDAQ_MOVE_PTS,
    rising=("bullish", "rising (tech-demand tailwind)"),
    falling=("bearish", "falling (tech-demand headwind)"),
    unit="", change_suffix=" pts", obs_noun="session",
)


# ── Sector-specific overlay wrappers (thin; tests import these) ───────────────

def _margin_overlay(fund) -> OverlayOutcome:
    """Margin & delivery-cost risk-guard overlay (contraction / rising attrition
    vetoes a BUY)."""
    return gate_overlay(
        fund, _MARGIN_SPECS,
        name="Margin & delivery-cost pressure (EBIT margin/attrition)", category="margin_gate",
        noun="Margins & cost", present_noun="margin/cost", min_delta=_TREND_MIN_DELTA,
    )


def _growth_overlay(fund) -> OverlayOutcome:
    """Growth, deal-momentum & franchise confirm overlay (confirm on strength)."""
    return confirm_overlay(
        fund, _GROWTH_SPECS,
        name="Growth & deal momentum (revenue CC/utilization/deal TCV/RoE)", category="growth",
        noun="Growth", present_noun="growth", min_delta=_TREND_MIN_DELTA,
    )


def _usdinr_overlay(fx) -> OverlayOutcome:
    """USD/INR direction tilt (weakening rupee = IT export tailwind; sign-flipped)."""
    return macro_series_overlay(fx, _USDINR_SPEC)


def _us10y_overlay(us10y) -> OverlayOutcome:
    """US 10Y yield-direction tilt (rising = client-budget headwind)."""
    return macro_series_overlay(us10y, _US10Y_SPEC)


def _nasdaq_overlay(nasdaq) -> OverlayOutcome:
    """NASDAQ-100 direction tilt (rising = tech-demand tailwind)."""
    return macro_series_overlay(nasdaq, _NASDAQ_SPEC)


# ── Public API ───────────────────────────────────────────────────────────────

def generate_it_signal(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> ITSignalResult:
    """Compute the IT signal: technical sub-signals + IT overlay votes.

    The overlays are **first-class voters** scored *alongside* the technical
    sub-signals, so strong growth/deal momentum or a bullish regime can lift a
    technically-neutral name to BUY (and weak growth push it to SELL). Margin &
    delivery-cost pressure keeps a hybrid risk-guard: a deteriorating read
    (contracting EBIT margin or rising attrition) can only veto a BUY down to
    HOLD, never manufacture a SELL. ``base_signal`` / ``base_confidence`` on the
    returned bundle remain the pure technical call for the diagnostics.

    Args:
        df: Historical OHLCV DataFrame for *ticker* (length-gated by the caller).
        ticker: App ticker, e.g. ``"TCS.NS"``.
        profile: Timeframe profile; defaults to the short-term profile.
        token: Upstox analytics token, used only to source NIFTY IT candles for
            the regime/relative-strength overlays. An empty token degrades those
            overlays - the technical signal is unaffected.

    Returns:
        An :class:`ITSignalResult` whose ``.result`` is a valid
        :class:`~recommendations.base_engine.RecommendationResult`.

    Raises:
        ValueError: Only if :meth:`TechnicalEngine.build_signals` rejects *df*.
    """
    if profile is None:
        profile = default_timeframe_profile()

    scorer = SignalScorer()
    sub_signals, tech_reasons, indicator_values = TechnicalEngine().build_signals(df, profile)
    base_signal, base_confidence = _score(scorer, sub_signals, profile)

    # Gather sources (each degrades to a recorded skip; none raises). Called by
    # local name so the offline test stubs / monkeypatches take effect.
    it_idx = fetch_niftyit_candles(profile.period, profile.interval, token)
    flows = fetch_fii_dii_flows()
    fx = fetch_usdinr_rate()
    us10y = fetch_us10y_yield()
    nasdaq = fetch_nasdaq100()
    fund = get_fundamentals(bare_symbol(ticker))
    sources = [it_idx, flows, fx, us10y, nasdaq, fund]

    outcomes = [
        regime_overlay(it_idx, profile, name="Nifty IT sector regime", index_label="NIFTY IT"),
        relative_strength_overlay(df, it_idx, profile, index_label="NIFTY IT"),
        flows_overlay(flows),
        _usdinr_overlay(fx),
        _us10y_overlay(us10y),
        _nasdaq_overlay(nasdaq),
        _margin_overlay(fund),
        _growth_overlay(fund),
    ]

    return finalize_signal(
        ticker=ticker, profile=profile, scorer=scorer,
        sub_signals=sub_signals, tech_reasons=tech_reasons, indicator_values=indicator_values,
        base_signal=base_signal, base_confidence=base_confidence,
        outcomes=outcomes, sources=sources,
        vote_weights=settings.OVERLAY_VOTE_WEIGHTS, label="IT",
    )


def signal_for(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> "RecommendationResult":  # noqa: F821 - forward ref (from base_engine, via bundle)
    """Convenience facade returning just the contract object (mirrors
    :meth:`TechnicalEngine.generate`'s signature so dispatch is a one-line swap)."""
    return generate_it_signal(df, ticker, profile, token=token).result
