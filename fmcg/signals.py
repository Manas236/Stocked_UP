"""FMCG signal engine (thin sector declaration).

Mirrors ``banking/signals.py``: the composition machinery lives in
:mod:`sectors.signals`; this module only **declares** what is FMCG-specific -
its metric specs + thresholds, its two macro overlays (CPI inflation, USD/INR),
and the overlay order - then calls :func:`sectors.signals.finalize_signal`.

Overlay model - the **first-class voter** model (see
:mod:`recommendations.overlay_voting`):

* **Market & growth votes**: Nifty FMCG sector regime, relative strength vs
  NIFTY FMCG, FII/DII flow tilt, CPI inflation direction (rising = input-cost +
  rural-demand headwind), USD/INR direction (weakening rupee = imported
  input-cost headwind: palm oil, crude-linked packaging), and growth & franchise
  (volume/revenue growth, RoCE, RoE).
* **Margin pressure** keeps the hybrid **risk-guard**: a *deteriorating*
  (contracting-margin) read is a one-way veto that only caps a BUY to HOLD; an
  *improving* (expanding-margin) read is a BUY vote.

The data-source fetchers are bound into this module's namespace (and called by
that local name) so the offline test stubs and monkeypatches take effect.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from config.settings import TimeframeProfile, default_timeframe_profile, settings
from fmcg.data_sources import (
    fetch_cpi_inflation,
    fetch_fii_dii_flows,
    fetch_niftyfmcg_candles,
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
FMCGSignalResult = SectorSignalResult

# ── Tunable overlay parameters (FMCG-specific heuristics, kept local) ─────────
# CPI: a move of at least this many percentage points counts as a trend.
_CPI_MOVE_PP: float = 0.20
# USD/INR: a move of at least this many rupees counts as a trend.
_USDINR_MOVE: float = 0.30
# Trend classification floor (pp). Wider than banking's because FMCG margins /
# growth rates swing more per quarter than bank NPAs.
_TREND_MIN_DELTA_PP: float = 0.30

# Margin thresholds (minimum "good" level; below = margin-pressure flag).
# Deliberately below the structurally lower-margin franchises (Marico, Tata
# Consumer ~14-16%) so a LEVEL read only flags genuine pressure; the TREND read
# catches contraction wherever it starts from.
_GROSS_MARGIN_LOW: float = 35.0
_EBITDA_MARGIN_LOW: float = 14.0

# Growth & franchise thresholds (minimum "strong" for higher-is-better).
_VOLUME_GROWTH_STRONG: float = 4.0     # sector UVG has run ~4-6% recently
_REVENUE_GROWTH_STRONG: float = 8.0
_ROCE_STRONG: float = 25.0             # FMCG is a high-ROCE sector
_ROE_STRONG: float = 20.0


# Margin metric set (drives the margin-pressure gate and its panel).
_MARGIN_SPECS = (
    _MetricSpec("Gross margin", lambda r: r.gross_margin_pct, False, _GROSS_MARGIN_LOW),
    _MetricSpec("EBITDA margin", lambda r: r.ebitda_margin_pct, False, _EBITDA_MARGIN_LOW),
)

# Growth & franchise metric set (confirm/strengthen only).
_GROWTH_SPECS = (
    _MetricSpec("Volume growth", lambda r: r.volume_growth_pct, False, _VOLUME_GROWTH_STRONG),
    _MetricSpec("Revenue growth", lambda r: r.revenue_growth_yoy_pct, False, _REVENUE_GROWTH_STRONG),
    _MetricSpec("RoCE", lambda r: r.roce_pct, False, _ROCE_STRONG),
    _MetricSpec("RoE", lambda r: r.roe_pct, False, _ROE_STRONG),
)

# CPI direction: rising inflation = input-cost + rural-demand headwind for FMCG.
_CPI_SPEC = MacroOverlaySpec(
    name="CPI inflation", category="cpi", label="CPI",
    keywords=("inflation", "rate", "index", "value"), threshold=_CPI_MOVE_PP,
    rising=("bearish", "rising (input-cost / demand headwind)"),
    falling=("bullish", "moderating (margin / volume tailwind)"),
    unit="", change_suffix="pp", obs_noun="CPI observation",
)

# USD/INR direction: a weakening rupee inflates imported FMCG input costs.
_USDINR_SPEC = MacroOverlaySpec(
    name="USD/INR rate", category="usdinr", label="USD/INR",
    keywords=("usdinr", "rate", "value"), threshold=_USDINR_MOVE,
    rising=("bearish", "rupee weakening (imported input-cost headwind)"),
    falling=("bullish", "rupee strengthening (input-cost tailwind)"),
    unit="", change_suffix="", obs_noun="rate observation",
)


# ── Sector-specific overlay wrappers (thin; tests import these) ───────────────

def _margin_overlay(fund) -> OverlayOutcome:
    """Margin-pressure risk-guard overlay (contracting margin vetoes a BUY)."""
    return gate_overlay(
        fund, _MARGIN_SPECS,
        name="Margin pressure (gross/EBITDA margin)", category="margin_gate",
        noun="Margins", present_noun="margin", min_delta=_TREND_MIN_DELTA_PP,
    )


def _growth_overlay(fund) -> OverlayOutcome:
    """Growth & franchise confirm overlay (confirm on strength, soften on weakness)."""
    return confirm_overlay(
        fund, _GROWTH_SPECS,
        name="Growth & franchise (volume/revenue/RoCE/RoE)", category="growth",
        noun="Growth", present_noun="growth", min_delta=_TREND_MIN_DELTA_PP,
    )


def _cpi_overlay(cpi) -> OverlayOutcome:
    """CPI inflation-direction tilt (rising = FMCG headwind)."""
    return macro_series_overlay(cpi, _CPI_SPEC)


def _usdinr_overlay(fx) -> OverlayOutcome:
    """USD/INR direction tilt (weakening rupee = FMCG headwind)."""
    return macro_series_overlay(fx, _USDINR_SPEC)


# ── Public API ───────────────────────────────────────────────────────────────

def generate_fmcg_signal(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> FMCGSignalResult:
    """Compute the FMCG signal: technical sub-signals + FMCG overlay votes.

    The overlays are **first-class voters** scored *alongside* the technical
    sub-signals, so strong growth or a bullish regime can lift a technically-
    neutral name to BUY (and weak growth push it to SELL). Margin pressure keeps a
    hybrid risk-guard: a deteriorating (contracting) read can only veto a BUY down
    to HOLD, never manufacture a SELL. ``base_signal`` / ``base_confidence`` on
    the returned bundle remain the pure technical call for the diagnostics.

    Args:
        df: Historical OHLCV DataFrame for *ticker* (length-gated by the caller).
        ticker: App ticker, e.g. ``"HINDUNILVR.NS"``.
        profile: Timeframe profile; defaults to the short-term profile.
        token: Upstox analytics token, used only to source NIFTY FMCG candles for
            the regime/relative-strength overlays. An empty token degrades those
            overlays - the technical signal is unaffected.

    Returns:
        A :class:`FMCGSignalResult` whose ``.result`` is a valid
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
    fmcg = fetch_niftyfmcg_candles(profile.period, profile.interval, token)
    flows = fetch_fii_dii_flows()
    cpi = fetch_cpi_inflation()
    fx = fetch_usdinr_rate()
    fund = get_fundamentals(bare_symbol(ticker))
    sources = [fmcg, flows, cpi, fx, fund]

    outcomes = [
        regime_overlay(fmcg, profile, name="Nifty FMCG sector regime", index_label="NIFTY FMCG"),
        relative_strength_overlay(df, fmcg, profile, index_label="NIFTY FMCG"),
        flows_overlay(flows),
        _cpi_overlay(cpi),
        _usdinr_overlay(fx),
        _margin_overlay(fund),
        _growth_overlay(fund),
    ]

    return finalize_signal(
        ticker=ticker, profile=profile, scorer=scorer,
        sub_signals=sub_signals, tech_reasons=tech_reasons, indicator_values=indicator_values,
        base_signal=base_signal, base_confidence=base_confidence,
        outcomes=outcomes, sources=sources,
        vote_weights=settings.OVERLAY_VOTE_WEIGHTS, label="FMCG",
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
    return generate_fmcg_signal(df, ticker, profile, token=token).result
