"""Banking signal engine (thin sector declaration).

The composition machinery - technical sub-signals folded with sector overlays as
first-class weighted votes, the asset-quality risk-veto, the audit trail, and the
:class:`~recommendations.base_engine.RecommendationResult` assembly - lives in
:mod:`sectors.signals`. This module only **declares** what is banking-specific:
its metric specs + thresholds, its macro overlay (10Y G-Sec), and the order in
which the overlays run; then it calls :func:`sectors.signals.finalize_signal`.

Overlay model - the **first-class voter** model (see
:mod:`recommendations.overlay_voting`): each available overlay casts a weighted
vote, so fundamentals and macro context genuinely drive direction rather than
only vetoing the technical call.

* **Market & franchise votes**: Bank Nifty sector regime, relative strength vs
  NIFTY BANK, FII/DII flow tilt, 10Y G-Sec yield direction, and franchise
  strength (RoA/RoE/CASA/CAR/CET1/cost-income/funding).
* **Asset quality** keeps the hybrid **risk-guard**: a *deteriorating* read is a
  one-way veto that only caps a BUY to HOLD; an *improving* read is a BUY vote.

The data-source fetchers are bound into this module's namespace (and called by
that local name) so the offline test stubs and the suite's monkeypatches take
effect - see ``tests/conftest.py`` and ``tests/test_banking_signals.py``.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from banking.data_sources import (
    BankFundamentals,
    fetch_banknifty_candles,
    fetch_fii_dii_flows,
    fetch_gsec_10y_yield,
    get_fundamentals,
)
from banking.routing import bare_symbol
from config.settings import TimeframeProfile, default_timeframe_profile, settings
from recommendations.scoring import SignalScorer
from recommendations.technical_engine import TechnicalEngine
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
BankingSignalResult = SectorSignalResult

# ── Tunable overlay parameters (banking-specific heuristics, kept local) ──────
# 10Y G-Sec: a move of at least this many percentage points counts as a trend.
_GSEC_MOVE_PP: float = 0.10

# Trend classification: a quarter-on-quarter delta smaller than this (pp) is
# "stable" noise, not a move - so noise cannot flip the signal.
_TREND_MIN_DELTA_PP: float = 0.10

# Asset-quality thresholds (max acceptable for lower-is-better metrics; minimum
# acceptable for higher-is-better PCR). Used by the level proxy.
_GNPA_HIGH: float = 5.0
_NNPA_HIGH: float = 1.5
_SLIPPAGE_HIGH: float = 3.0
_PCR_LOW: float = 50.0

# Franchise thresholds (minimum "good" for higher-is-better; maximum "good" for
# lower-is-better cost/income and the credit-deposit growth gap).
_NIM_GOOD: float = 3.0
_ROA_STRONG: float = 1.5
_ROE_STRONG: float = 15.0
_CASA_STRONG: float = 40.0
_CAR_HEALTHY: float = 12.0
_CET1_HEALTHY: float = 11.0
_COST_INCOME_LEAN: float = 50.0
_CREDIT_DEPOSIT_GAP: float = 5.0  # credit growth this far ahead = funding stress


def _credit_deposit_gap(rec: BankFundamentals) -> Optional[float]:
    """Credit-minus-deposit YoY growth gap (funding stress when large)."""
    if rec.credit_growth_yoy_pct is None or rec.deposit_growth_yoy_pct is None:
        return None
    return rec.credit_growth_yoy_pct - rec.deposit_growth_yoy_pct


# Asset-quality metric set (drives both the level proxy and the trend deltas).
_AQ_SPECS = (
    _MetricSpec("GNPA", lambda r: r.gnpa_pct, True, _GNPA_HIGH),
    _MetricSpec("NNPA", lambda r: r.nnpa_pct, True, _NNPA_HIGH),
    _MetricSpec("Slippage", lambda r: r.slippage_rate_pct, True, _SLIPPAGE_HIGH),
    _MetricSpec("PCR", lambda r: r.pcr_pct, False, _PCR_LOW),
)

# Franchise metric set (includes NIM, so "NIM trend" is captured here).
_FR_SPECS = (
    _MetricSpec("NIM", lambda r: r.nim_pct, False, _NIM_GOOD),
    _MetricSpec("RoA", lambda r: r.roa_pct, False, _ROA_STRONG),
    _MetricSpec("RoE", lambda r: r.roe_pct, False, _ROE_STRONG),
    _MetricSpec("CASA", lambda r: r.casa_ratio_pct, False, _CASA_STRONG),
    _MetricSpec("CAR", lambda r: r.car_pct, False, _CAR_HEALTHY),
    _MetricSpec("CET1", lambda r: r.cet1_pct, False, _CET1_HEALTHY),
    _MetricSpec("Cost/Income", lambda r: r.cost_to_income_pct, True, _COST_INCOME_LEAN),
    _MetricSpec("Credit-Deposit gap", _credit_deposit_gap, True, _CREDIT_DEPOSIT_GAP),
)

# 10Y G-Sec direction: rising yields = NIM/MTM headwind for banks.
_GSEC_SPEC = MacroOverlaySpec(
    name="10Y G-Sec yield", category="gsec", label="10Y G-Sec",
    keywords=("yield", "value", "rate", "price"), threshold=_GSEC_MOVE_PP,
    rising=("bearish", "rising (NIM/MTM headwind)"),
    falling=("bullish", "falling (tailwind)"),
    unit="%", change_suffix="pp", obs_noun="yield observation",
)


# ── Sector-specific overlay wrappers (thin; tests import these) ───────────────

def _asset_quality_overlay(fund) -> OverlayOutcome:
    """Asset-quality risk-guard overlay (deteriorating vetoes a BUY)."""
    return gate_overlay(
        fund, _AQ_SPECS,
        name="Asset quality (GNPA/NNPA/slippage/PCR)", category="asset_quality_gate",
        noun="Asset-quality", present_noun="asset-quality", min_delta=_TREND_MIN_DELTA_PP,
    )


def _franchise_overlay(fund) -> OverlayOutcome:
    """Franchise-strength confirm overlay (confirm on strength, soften on weakness)."""
    return confirm_overlay(
        fund, _FR_SPECS,
        name="Franchise strength (NIM/RoA/RoE/CASA/CAR/CET1/cost-income)", category="franchise",
        noun="Franchise", present_noun="franchise", min_delta=_TREND_MIN_DELTA_PP,
    )


def _gsec_overlay(gsec) -> OverlayOutcome:
    """10Y G-Sec yield-direction tilt (rising = headwind for banks)."""
    return macro_series_overlay(gsec, _GSEC_SPEC)


# ── Public API ───────────────────────────────────────────────────────────────

def generate_banking_signal(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> BankingSignalResult:
    """Compute the banking signal: technical sub-signals + banking overlay votes.

    The overlays are **first-class voters**: each available overlay casts a
    weighted vote (see :mod:`recommendations.overlay_voting`) scored *alongside*
    the technical sub-signals, so a strong franchise or bullish regime can lift a
    technically-neutral bank to BUY (and a weak one push it to SELL). Asset
    quality keeps a hybrid risk-guard: a deteriorating read can only veto a BUY
    down to HOLD, never manufacture a SELL. ``base_signal`` / ``base_confidence``
    on the returned bundle remain the pure technical call for the diagnostics.

    Args:
        df: Historical OHLCV DataFrame for *ticker* (length-gated by the caller).
        ticker: App ticker, e.g. ``"HDFCBANK.NS"``.
        profile: Timeframe profile; defaults to the short-term profile.
        token: Upstox analytics token, used only to source NIFTY BANK candles for
            the regime/relative-strength overlays. An empty token degrades those
            overlays - the technical signal is unaffected.

    Returns:
        A :class:`BankingSignalResult` whose ``.result`` is a valid
        :class:`~recommendations.base_engine.RecommendationResult`.

    Raises:
        ValueError: Only if :meth:`TechnicalEngine.build_signals` rejects *df* -
            identical to the generic path. The overlay layer never raises.
    """
    if profile is None:
        profile = default_timeframe_profile()

    scorer = SignalScorer()
    sub_signals, tech_reasons, indicator_values = TechnicalEngine().build_signals(df, profile)
    base_signal, base_confidence = _score(scorer, sub_signals, profile)

    # Gather sources (each degrades to a recorded skip; none raises). Called by
    # local name so the offline test stubs / monkeypatches take effect.
    bn = fetch_banknifty_candles(profile.period, profile.interval, token)
    flows = fetch_fii_dii_flows()
    gsec = fetch_gsec_10y_yield()
    fund = get_fundamentals(bare_symbol(ticker))
    sources = [bn, flows, gsec, fund]

    outcomes = [
        regime_overlay(bn, profile, name="Bank Nifty sector regime", index_label="NIFTY BANK"),
        relative_strength_overlay(df, bn, profile, index_label="NIFTY BANK"),
        flows_overlay(flows),
        _gsec_overlay(gsec),
        _asset_quality_overlay(fund),
        _franchise_overlay(fund),
    ]

    return finalize_signal(
        ticker=ticker, profile=profile, scorer=scorer,
        sub_signals=sub_signals, tech_reasons=tech_reasons, indicator_values=indicator_values,
        base_signal=base_signal, base_confidence=base_confidence,
        outcomes=outcomes, sources=sources,
        vote_weights=settings.OVERLAY_VOTE_WEIGHTS, label="Banking",
    )


def signal_for(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> "RecommendationResult":  # noqa: F821 - forward ref (from base_engine, via bundle)
    """Convenience facade returning just the contract object.

    This is what the home-board glance card and the detail view call; it mirrors
    :meth:`TechnicalEngine.generate`'s ``(df, ticker, profile)`` signature so the
    dispatch branch is a one-line swap.
    """
    return generate_banking_signal(df, ticker, profile, token=token).result
