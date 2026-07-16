"""FMCG signal engine: base technical signal + FMCG overlays.

This module composes - it does **not** reimplement. It runs the existing
:class:`~recommendations.technical_engine.TechnicalEngine` to get the pure
technical call, then applies FMCG-specific overlays that can *adjust* that
call, and returns the EXACT same contract object
(:class:`~recommendations.base_engine.RecommendationResult`), so FMCG
instruments list, sort, and search on the home board with no change to the
board itself. The structure mirrors ``banking/signals.py`` one-for-one.

Overlay model (deliberately transparent - readability over cleverness):

* **Hard gates** can only downgrade a ``BUY`` to ``HOLD`` (never manufacture a
  ``SELL``, never upgrade into a risk):
    - *Nifty FMCG sector regime*: don't fire a BUY into a bearish sector regime.
    - *Margin pressure*: a technical BUY on a company whose gross/EBITDA
      margins are contracting (input-cost squeeze) downgrades to HOLD.
* **Soft tilts** nudge the *confidence in the stated call* up or down:
    - *Relative strength* vs NIFTY FMCG (leading/lagging the sector).
    - *FII/DII* net-flow tilt (market-wide risk appetite).
    - *CPI inflation* direction (rising = input-cost + rural-demand headwind).
    - *USD/INR* direction (weakening rupee = imported input-cost headwind:
      palm oil, crude-linked packaging).
* **Growth & franchise** (volume growth / revenue growth / RoCE / RoE)
  confirms or strengthens an existing directional call; it does not, by
  itself, flip a HOLD.

Data trust: fundamental overlays consume a metric **only** when its row is
``verified`` *and* the metric is present. Unverified (seed) rows and blank
cells fall through to the pure technical signal, exactly like missing market
data. Every overlay records whether it was *available* and whether it was
*applied*, with the reason, so the call is fully auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, Tuple

import pandas as pd

from banking.routing import bare_symbol
from config.settings import TimeframeProfile, default_timeframe_profile
from fmcg.data_sources import (
    FMCGFundamentals,
    SourceResult,
    fetch_cpi_inflation,
    fetch_fii_dii_flows,
    fetch_niftyfmcg_candles,
    fetch_usdinr_rate,
    fundamentals_mode,
    get_fundamentals,
)
from indicators.trend import calculate_sma
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Tunable overlay parameters (FMCG-specific heuristics, kept local) ─────────
# Confidence nudges applied by soft overlays, and the strengthen/confirm nudge.
_TILT_DELTA: float = 0.05
_FRANCHISE_DELTA: float = 0.07

# Relative strength: outperformance of the stock/NIFTY-FMCG ratio over a window.
_RS_LOOKBACK: int = 20
_RS_THRESHOLD: float = 0.02  # ±2% over the window counts as leading/lagging

# CPI: a move of at least this many percentage points counts as a trend.
_CPI_MOVE_PP: float = 0.20

# USD/INR: a move of at least this many rupees counts as a trend.
_USDINR_MOVE: float = 0.30

# Trend classification: a quarter-on-quarter delta smaller than this (in
# percentage points) is "stable" noise, not a move. Wider than banking's floor
# because FMCG margins/growth rates swing more per quarter than bank NPAs.
_TREND_MIN_DELTA_PP: float = 0.30

# Margin thresholds (minimum "good" level; below = margin pressure flag).
# Deliberately set below the structurally lower-margin franchises (Marico,
# Tata Consumer ~14-16%) so a LEVEL read only flags genuine pressure; the
# TREND read catches contraction wherever it starts from.
_GROSS_MARGIN_LOW: float = 35.0
_EBITDA_MARGIN_LOW: float = 14.0

# Growth & franchise thresholds (minimum "strong" for higher-is-better).
_VOLUME_GROWTH_STRONG: float = 4.0     # sector UVG has run ~4-6% recently
_REVENUE_GROWTH_STRONG: float = 8.0
_ROCE_STRONG: float = 25.0             # FMCG is a high-ROCE sector
_ROE_STRONG: float = 20.0


@dataclass(frozen=True)
class _MetricSpec:
    """One fundamentals metric: how to read it and which direction is good.

    Attributes:
        label: Display label, e.g. ``"EBITDA margin"``.
        getter: Pulls the metric off a :class:`FMCGFundamentals` (``None`` when
            absent).
        lower_is_better: ``True`` when a lower value is healthier; ``False``
            otherwise (every current FMCG spec is higher-is-better).
        threshold: The "good" cutoff for the level proxy (minimum acceptable
            when higher-is-better).
    """

    label: str
    getter: Callable[[FMCGFundamentals], Optional[float]]
    lower_is_better: bool
    threshold: float


# Margin metric set (drives the margin-pressure gate and its panel).
_MARGIN_SPECS: Tuple[_MetricSpec, ...] = (
    _MetricSpec("Gross margin", lambda r: r.gross_margin_pct, False, _GROSS_MARGIN_LOW),
    _MetricSpec("EBITDA margin", lambda r: r.ebitda_margin_pct, False, _EBITDA_MARGIN_LOW),
)

# Growth & franchise metric set (confirm/strengthen only).
_GROWTH_SPECS: Tuple[_MetricSpec, ...] = (
    _MetricSpec("Volume growth", lambda r: r.volume_growth_pct, False, _VOLUME_GROWTH_STRONG),
    _MetricSpec("Revenue growth", lambda r: r.revenue_growth_yoy_pct, False, _REVENUE_GROWTH_STRONG),
    _MetricSpec("RoCE", lambda r: r.roce_pct, False, _ROCE_STRONG),
    _MetricSpec("RoE", lambda r: r.roe_pct, False, _ROE_STRONG),
)


def _is_good(spec: _MetricSpec, value: float) -> bool:
    """Whether *value* clears the metric's level threshold in the healthy direction."""
    return value <= spec.threshold if spec.lower_is_better else value >= spec.threshold


def _classify_trend(spec: _MetricSpec, latest: float, prior: float) -> str:
    """Classify a quarter-on-quarter move as improving/deteriorating/stable.

    Sub-threshold moves are "stable" (noise); otherwise the SIGN of the delta,
    read against the metric's good direction, decides improving vs deteriorating.
    """
    delta = latest - prior
    if abs(delta) < _TREND_MIN_DELTA_PP:
        return "stable"
    improving = (delta < 0) if spec.lower_is_better else (delta > 0)
    return "improving" if improving else "deteriorating"


# ── Outcome records (audit trail for reasons + diagnostics) ──────────────────

@dataclass
class OverlayOutcome:
    """The result of evaluating one overlay against the available data.

    Attributes:
        name: Human-readable overlay label (also shown in diagnostics).
        category: Machine key the pipeline switches on - one of
            ``"regime_gate"``, ``"margin_gate"``, ``"relative_strength"``,
            ``"flows"``, ``"cpi"``, ``"usdinr"``, ``"growth"``.
        available: ``True`` when real (and, for fundamentals, verified) data was
            obtained; ``False`` when the overlay was skipped.
        hint: The finding - ``"bullish"``/``"bearish"``/``"neutral"`` for market
            overlays, ``"deteriorating"``/``"improving"``/``"stable"`` for
            margins, ``"strong"``/``"weak"``/``"neutral"`` for growth, ``"na"``
            when unavailable.
        detail: One-line human explanation, including raw values or the reason
            the overlay was skipped.
        raw: Raw value(s) behind the finding, for diagnostics (or ``None``).
        applied: Set by the pipeline - ``True`` iff this overlay actually changed
            the signal or confidence.
    """

    name: str
    category: str
    available: bool
    hint: str
    detail: str
    raw: Optional[Any] = None
    applied: bool = False


@dataclass
class FMCGSignalResult:
    """Rich FMCG-signal output: the contract object plus its full audit trail.

    The home board and detail view consume :attr:`result` (a plain
    :class:`RecommendationResult`). The remaining fields feed the FMCG
    diagnostics (base-vs-final signal, each overlay applied/skipped + why, each
    source used/skipped + freshness).
    """

    result: RecommendationResult
    base_signal: str
    base_confidence: float
    overlays: List[OverlayOutcome]
    sources: List[SourceResult]


def _clamp(value: float) -> float:
    """Clamp *value* into the contract-valid confidence range ``[0.0, 1.0]``."""
    return max(0.0, min(1.0, float(value)))


# ── Market-context overlays ──────────────────────────────────────────────────

def _regime_overlay(fmcg: SourceResult, profile: TimeframeProfile) -> OverlayOutcome:
    """Classify the NIFTY FMCG sector regime from its candles (BUY-only gate)."""
    name = "Nifty FMCG sector regime"
    cat = "regime_gate"
    if not fmcg.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {fmcg.reason}")
    df = fmcg.data
    if df is None or len(df) < profile.sma_long:
        have = 0 if df is None else len(df)
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {have} NIFTY FMCG bars (need {profile.sma_long}).",
        )
    sma_short = calculate_sma(df, profile.sma_short).iloc[-1]
    sma_long = calculate_sma(df, profile.sma_long).iloc[-1]
    close = float(df["close"].iloc[-1])
    if pd.isna(sma_short) or pd.isna(sma_long):
        return OverlayOutcome(name, cat, False, "na", "Skipped - SMAs undefined on last bar.")

    if close > sma_long and sma_short > sma_long:
        hint = "bullish"
    elif close < sma_long and sma_short < sma_long:
        hint = "bearish"
    else:
        hint = "neutral"
    detail = (
        f"NIFTY FMCG {close:,.0f} vs SMA{profile.sma_long} {sma_long:,.0f}; "
        f"SMA{profile.sma_short} {sma_short:,.0f} -> {hint} regime."
    )
    return OverlayOutcome(
        name, cat, True, hint, detail,
        raw={"close": close, "sma_short": float(sma_short), "sma_long": float(sma_long)},
    )


def _relative_strength_overlay(
    stock_df: pd.DataFrame, fmcg: SourceResult, profile: TimeframeProfile
) -> OverlayOutcome:
    """Measure the stock's strength vs NIFTY FMCG via their price ratio (tilt)."""
    name = "Relative strength vs NIFTY FMCG"
    cat = "relative_strength"
    if not fmcg.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {fmcg.reason}")
    fmcg_df = fmcg.data
    if fmcg_df is None:
        return OverlayOutcome(name, cat, False, "na", "Skipped - no NIFTY FMCG candles.")

    joined = pd.concat(
        [stock_df["close"].rename("stock"), fmcg_df["close"].rename("fmcg")], axis=1
    ).dropna()
    if len(joined) <= _RS_LOOKBACK:
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {len(joined)} aligned bars (need >{_RS_LOOKBACK}).",
        )
    ratio = joined["stock"] / joined["fmcg"]
    change = float(ratio.iloc[-1] / ratio.iloc[-1 - _RS_LOOKBACK] - 1.0)
    if change > _RS_THRESHOLD:
        hint, word = "bullish", "leading"
    elif change < -_RS_THRESHOLD:
        hint, word = "bearish", "lagging"
    else:
        hint, word = "neutral", "in line with"
    detail = f"Stock/NIFTY FMCG ratio {change:+.1%} over {_RS_LOOKBACK} bars -> {word} the sector."
    return OverlayOutcome(name, cat, True, hint, detail, raw=change)


def _safe_net_flow(df: Optional[pd.DataFrame]) -> Optional[float]:
    """Best-effort net (FII+DII) figure from an unknown-schema flows frame."""
    if df is None or not hasattr(df, "columns") or df.empty:
        return None
    net_cols = [c for c in df.columns if "net" in str(c).lower()]
    if not net_cols:
        return None
    try:
        return float(df[net_cols].apply(pd.to_numeric, errors="coerce").sum().sum())
    except Exception:  # noqa: BLE001 - unknown schema -> degrade
        return None


def _flows_overlay(flows: SourceResult) -> OverlayOutcome:
    """Tilt from recent FII/DII net cash-market flows."""
    name = "FII/DII net flows"
    cat = "flows"
    if not flows.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {flows.reason}")
    net = _safe_net_flow(flows.data)
    if net is None:
        return OverlayOutcome(name, cat, False, "na", "Skipped - unrecognised FII/DII schema.")
    hint = "bullish" if net > 0 else "bearish" if net < 0 else "neutral"
    detail = f"Net FII+DII {net:+,.0f} over recent sessions -> {hint} flow tilt."
    return OverlayOutcome(name, cat, True, hint, detail, raw=net)


def _coerce_numeric_series(data: Any, keywords: Tuple[str, ...]) -> Optional[pd.Series]:
    """Best-effort numeric series from an unknown-schema payload.

    Prefers a column whose name contains one of *keywords*; falls back to the
    last column of a DataFrame. A Series passes through as numeric.
    """
    if isinstance(data, pd.Series):
        return pd.to_numeric(data, errors="coerce").dropna()
    if isinstance(data, pd.DataFrame) and not data.empty:
        candidates = [c for c in data.columns if any(
            k in str(c).lower() for k in keywords)]
        col = candidates[0] if candidates else data.columns[-1]
        return pd.to_numeric(data[col], errors="coerce").dropna()
    return None


def _cpi_overlay(cpi: SourceResult) -> OverlayOutcome:
    """Tilt from the CPI inflation direction (rising = FMCG headwind).

    Rising inflation squeezes gross margins (input costs) and rural demand;
    moderating inflation is a volume-recovery tailwind.
    """
    name = "CPI inflation"
    cat = "cpi"
    if not cpi.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {cpi.reason}")
    series = _coerce_numeric_series(cpi.data, ("inflation", "rate", "index", "value"))
    if series is None or len(series) < 2:
        have = 0 if series is None else len(series)
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {have} CPI observation(s); direction needs 2+.",
        )
    change = float(series.iloc[-1] - series.iloc[0])
    if change > _CPI_MOVE_PP:
        hint, word = "bearish", "rising (input-cost / demand headwind)"
    elif change < -_CPI_MOVE_PP:
        hint, word = "bullish", "moderating (margin / volume tailwind)"
    else:
        hint, word = "neutral", "broadly flat"
    detail = f"CPI {series.iloc[0]:.2f}->{series.iloc[-1]:.2f} ({change:+.2f}pp) -> {word}."
    return OverlayOutcome(name, cat, True, hint, detail, raw=change)


def _usdinr_overlay(fx: SourceResult) -> OverlayOutcome:
    """Tilt from the USD/INR direction (weakening rupee = FMCG headwind).

    Palm oil and crude-linked packaging are dollar-priced; a depreciating
    rupee raises input costs, an appreciating one relieves them.
    """
    name = "USD/INR rate"
    cat = "usdinr"
    if not fx.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {fx.reason}")
    series = _coerce_numeric_series(fx.data, ("usdinr", "rate", "value"))
    if series is None or len(series) == 0:
        return OverlayOutcome(name, cat, False, "na", "Skipped - could not read rate series.")
    if len(series) < 2:
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only 1 rate observation on file ({series.iloc[-1]:.2f}); "
            "direction needs 2+ sessions (history accumulates daily).",
        )
    change = float(series.iloc[-1] - series.iloc[0])
    if change > _USDINR_MOVE:
        hint, word = "bearish", "rupee weakening (imported input-cost headwind)"
    elif change < -_USDINR_MOVE:
        hint, word = "bullish", "rupee strengthening (input-cost tailwind)"
    else:
        hint, word = "neutral", "broadly flat"
    detail = f"USD/INR {series.iloc[0]:.2f}->{series.iloc[-1]:.2f} ({change:+.2f}) -> {word}."
    return OverlayOutcome(name, cat, True, hint, detail, raw=change)


# ── Fundamental overlays (verified-gated; trend deltas when history allows) ──

def _trend_moves(
    specs: Tuple[_MetricSpec, ...], latest: FMCGFundamentals, prior: FMCGFundamentals
) -> List[Tuple[str, float, float, float, str]]:
    """Per-metric ``(label, prior, latest, delta, classification)`` for every
    metric present in BOTH quarters."""
    moves: List[Tuple[str, float, float, float, str]] = []
    for spec in specs:
        latest_v, prior_v = spec.getter(latest), spec.getter(prior)
        if latest_v is None or prior_v is None:
            continue
        moves.append(
            (spec.label, prior_v, latest_v, latest_v - prior_v, _classify_trend(spec, latest_v, prior_v))
        )
    return moves


def _margin_overlay(fund: SourceResult) -> OverlayOutcome:
    """Margin-pressure overlay: a deteriorating read VETOes a BUY; improving may
    confirm/strengthen (never create a BUY - enforced in the pipeline).

    Uses a true latest-vs-prior trend when >=2 close verified quarters exist;
    otherwise a level proxy, which can only flag pressure (a single level
    cannot claim "improving").
    """
    name = "Margin pressure (gross/EBITDA margin)"
    cat = "margin_gate"
    if not fund.ok or not fund.data:
        return OverlayOutcome(name, cat, False, "na", f"Skipped: {fund.reason or 'no verified fundamentals'}")
    history: List[FMCGFundamentals] = fund.data
    latest = history[-1]
    present = [s for s in _MARGIN_SPECS if s.getter(latest) is not None]
    if not present:
        return OverlayOutcome(name, cat, False, "na", "Skipped: no verified margin metrics present.")

    mode, label_note = fundamentals_mode(history)
    raw: dict = {"mode": mode, "label_note": label_note, "latest": latest, "history": history}

    if mode == "trend":
        moves = _trend_moves(_MARGIN_SPECS, latest, history[-2])
        if moves:
            classes = [m[4] for m in moves]
            hint = "deteriorating" if "deteriorating" in classes else (
                "improving" if "improving" in classes else "stable")
            summary = ", ".join(f"{lab} {pv:.2f}->{lv:.2f} ({cls})" for lab, pv, lv, _, cls in moves)
            raw["moves"] = moves
            detail = f"Margins {label_note}: {summary} -> {hint}."
            return OverlayOutcome(name, cat, True, hint, detail, raw=raw)
        # No metric present in both quarters -> read the latest as a level.
        mode, label_note = "level", "levels (no comparable metrics across quarters)"
        raw["mode"], raw["label_note"] = mode, label_note

    # Level / level_gap: a level can only flag pressure, never "improving".
    levels = [(s.label, s.getter(latest), not _is_good(s, s.getter(latest))) for s in present]
    flagged = [lab for lab, _, bad in levels if bad]
    hint = "deteriorating" if flagged else "stable"
    summary = ", ".join(f"{lab}={val:.2f}" for lab, val, _ in levels)
    raw["levels"] = levels
    detail = f"Margins {label_note}: {summary}" + (
        f" -> flags: {', '.join(flagged)}." if flagged else " -> within thresholds.")
    return OverlayOutcome(name, cat, True, hint, detail, raw=raw)


def _growth_overlay(fund: SourceResult) -> OverlayOutcome:
    """Growth & franchise overlay: confirm/strengthen on strength, soften on
    weakness; never creates or upgrades a BUY (enforced in the pipeline).

    Trend mode reads net improving-vs-deteriorating across metrics (volume/
    revenue growth, RoCE, RoE); level mode scores how many metrics are healthy
    (verdict needs >=2 metrics, else neutral).
    """
    name = "Growth & franchise (volume/revenue/RoCE/RoE)"
    cat = "growth"
    if not fund.ok or not fund.data:
        return OverlayOutcome(name, cat, False, "na", f"Skipped: {fund.reason or 'no verified fundamentals'}")
    history: List[FMCGFundamentals] = fund.data
    latest = history[-1]
    present = [s for s in _GROWTH_SPECS if s.getter(latest) is not None]
    if not present:
        return OverlayOutcome(name, cat, False, "na", "Skipped: no verified growth metrics present.")

    mode, label_note = fundamentals_mode(history)
    raw: dict = {"mode": mode, "label_note": label_note, "latest": latest, "history": history}

    if mode == "trend":
        moves = _trend_moves(_GROWTH_SPECS, latest, history[-2])
        if moves:
            classes = [m[4] for m in moves]
            net = classes.count("improving") - classes.count("deteriorating")
            hint = "improving" if net > 0 else "deteriorating" if net < 0 else "stable"
            summary = ", ".join(f"{lab} {pv:.2f}->{lv:.2f} ({cls})" for lab, pv, lv, _, cls in moves)
            raw["moves"] = moves
            detail = f"Growth {label_note}: {summary} -> {hint}."
            return OverlayOutcome(name, cat, True, hint, detail, raw=raw)
        mode, label_note = "level", "levels (no comparable metrics across quarters)"
        raw["mode"], raw["label_note"] = mode, label_note

    # Level / level_gap: healthy-ratio verdict (needs >=2 metrics for a call).
    levels = [(s.label, s.getter(latest), _is_good(s, s.getter(latest))) for s in present]
    good = sum(1 for _, _, ok in levels if ok)
    if len(levels) < 2:
        hint = "neutral"
    else:
        ratio = good / len(levels)
        hint = "strong" if ratio >= 0.6 else "weak" if ratio <= 0.4 else "neutral"
    summary = ", ".join(f"{lab}={val:.2f}" for lab, val, _ in levels)
    raw["levels"] = levels
    detail = f"Growth {label_note} ({good}/{len(levels)} healthy): {summary} -> {hint}."
    return OverlayOutcome(name, cat, True, hint, detail, raw=raw)


# ── Pipeline: apply overlay effects to the base call ─────────────────────────

def _tilt_for(signal: str, hint: str) -> float:
    """Confidence delta for a soft tilt, relative to the stated direction.

    A bullish tilt raises confidence in a BUY and lowers it in a SELL (and vice
    versa). Tilts never touch a HOLD's confidence - HOLD carries no direction to
    reinforce, and a tilt must not fabricate one.
    """
    if signal == "BUY":
        return _TILT_DELTA if hint == "bullish" else -_TILT_DELTA
    if signal == "SELL":
        return -_TILT_DELTA if hint == "bullish" else _TILT_DELTA
    return 0.0


def _growth_delta(signal: str, hint: str) -> float:
    """Confidence delta for growth strength, relative to the stated direction."""
    if signal == "HOLD":
        return 0.0
    sign = 1.0 if hint == "strong" else -1.0
    if signal == "SELL":
        sign = -sign  # strong growth contradicts a SELL
    return sign * _FRANCHISE_DELTA


def _apply_overlays(
    base_signal: str, base_confidence: float, outcomes: List[OverlayOutcome]
) -> Tuple[str, float, List[str]]:
    """Fold overlay outcomes into a final ``(signal, confidence, applied_notes)``.

    Order is deliberate and conservative: hard gates first (BUY->HOLD only), then
    soft tilts, then growth strengthen - so a gated stock never has its
    suppressed direction revived by a later tilt. Each overlay that actually
    moves the call is marked ``applied`` and contributes a note.
    """
    signal = base_signal
    confidence = base_confidence
    notes: List[str] = []

    # 1. Hard gates - can only downgrade a BUY to HOLD.
    for o in outcomes:
        if not o.available:
            continue
        is_bad = (o.category == "regime_gate" and o.hint == "bearish") or (
            o.category == "margin_gate" and o.hint == "deteriorating"
        )
        if is_bad and signal == "BUY":
            signal = "HOLD"
            o.applied = True
            notes.append(f"Downgraded BUY->HOLD - {o.detail}")

    # 2. Soft tilts - adjust confidence in the (possibly downgraded) direction.
    for o in outcomes:
        if o.available and o.category in ("relative_strength", "flows", "cpi", "usdinr") \
                and o.hint in ("bullish", "bearish"):
            delta = _tilt_for(signal, o.hint)
            if delta != 0.0:
                confidence += delta
                o.applied = True
                notes.append(f"{o.name}: {o.detail}")

    # 3. Confirm/strengthen an existing directional call from the fundamentals:
    #    strong/improving growth, or an IMPROVING margin trend. These only
    #    adjust confidence in the stated direction; they never create or
    #    upgrade a BUY (``_growth_delta`` returns 0 on a HOLD base).
    for o in outcomes:
        if not o.available:
            continue
        if o.category == "growth":
            if o.hint in ("strong", "improving"):
                delta = _growth_delta(signal, "strong")
            elif o.hint in ("weak", "deteriorating"):
                delta = _growth_delta(signal, "weak")
            else:
                delta = 0.0
        elif o.category == "margin_gate" and o.hint == "improving":
            delta = _growth_delta(signal, "strong")
        else:
            delta = 0.0
        if delta != 0.0:
            confidence += delta
            o.applied = True
            notes.append(f"{o.name}: {o.detail}")

    return signal, _clamp(confidence), notes


def _build_reasons(
    base: RecommendationResult, outcomes: List[OverlayOutcome], applied_notes: List[str]
) -> List[str]:
    """Compose the final reasons list: technical reasons + overlay audit trail."""
    applied = sum(1 for o in outcomes if o.applied)
    skipped = sum(1 for o in outcomes if not o.available)
    reasons: List[str] = list(base.reasons)
    reasons.append(
        f"- FMCG overlays: {applied} applied, "
        f"{len(outcomes) - skipped - applied} available-but-neutral, {skipped} unavailable -"
    )
    reasons.extend(applied_notes)
    for o in outcomes:
        if not o.applied:
            status = "no effect" if o.available else "unavailable"
            reasons.append(f"{o.name} [{status}]: {o.detail}")
    return reasons


# ── Public API ───────────────────────────────────────────────────────────────

def generate_fmcg_signal(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> FMCGSignalResult:
    """Compute the FMCG signal: base technical call + FMCG overlays.

    Args:
        df: Historical OHLCV DataFrame for *ticker* (already gated for length by
            the caller, exactly as for :meth:`TechnicalEngine.generate`).
        ticker: App ticker, e.g. ``"HINDUNILVR.NS"``.
        profile: Timeframe profile; defaults to the short-term profile.
        token: Upstox analytics token, used only to source NIFTY FMCG candles
            for the regime/relative-strength overlays. An empty token degrades
            those overlays to placeholders - the technical signal is unaffected.

    Returns:
        A :class:`FMCGSignalResult` whose ``.result`` is a valid
        :class:`RecommendationResult` (the home-board / detail-view contract).

    Raises:
        ValueError: Only if the base :class:`TechnicalEngine` rejects *df*
            (invalid or shorter than ``profile.min_bars``) - identical to the
            generic path. The overlay layer itself never raises.
    """
    if profile is None:
        profile = default_timeframe_profile()

    base = TechnicalEngine().generate(df, ticker, profile)

    # Gather sources (each degrades to a recorded skip; none raises).
    fmcg = fetch_niftyfmcg_candles(profile.period, profile.interval, token)
    flows = fetch_fii_dii_flows()
    cpi = fetch_cpi_inflation()
    fx = fetch_usdinr_rate()
    fund = get_fundamentals(bare_symbol(ticker))
    sources = [fmcg, flows, cpi, fx, fund]

    outcomes = [
        _regime_overlay(fmcg, profile),
        _relative_strength_overlay(df, fmcg, profile),
        _flows_overlay(flows),
        _cpi_overlay(cpi),
        _usdinr_overlay(fx),
        _margin_overlay(fund),
        _growth_overlay(fund),
    ]

    signal, confidence, applied_notes = _apply_overlays(base.signal, base.confidence, outcomes)
    reasons = _build_reasons(base, outcomes, applied_notes)

    result = RecommendationResult(
        ticker=ticker,
        signal=signal,
        confidence=_clamp(confidence),
        reasons=reasons,
        indicator_values=dict(base.indicator_values),
        generated_at=datetime.now(timezone.utc).replace(tzinfo=None),
        timeframe=profile.label,
    )
    logger.info(
        "FMCG signal for %s [%s]: base=%s(%.2f) -> final=%s(%.2f); %d/%d overlays applied.",
        ticker, profile.label, base.signal, base.confidence,
        signal, result.confidence, sum(o.applied for o in outcomes), len(outcomes),
    )
    return FMCGSignalResult(
        result=result,
        base_signal=base.signal,
        base_confidence=base.confidence,
        overlays=outcomes,
        sources=sources,
    )


def signal_for(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> RecommendationResult:
    """Convenience facade returning just the contract object.

    This is what the home-board glance card and the detail view call; it mirrors
    :meth:`TechnicalEngine.generate`'s ``(df, ticker, profile)`` signature so the
    dispatch branch is a one-line swap.
    """
    return generate_fmcg_signal(df, ticker, profile, token=token).result
