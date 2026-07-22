"""Sector-agnostic signal engine: the overlay records, the generic overlay
builders (regime / relative-strength / flows / macro-series / fundamental
gate+confirm), and the pure vote-folding pipeline.

A sector's ``signals`` module stays a **thin declaration**: it names its metric
specs + thresholds, binds its own (patchable) data-source fetchers, wraps the
fundamental/macro overlays with those specs, and calls :func:`finalize_signal`.
The composition rule (overlays as first-class weighted votes, with the
asset-quality/margin *gate* keeping a one-way risk-veto) lives here, identically
for every sector - see :mod:`recommendations.overlay_voting`.

Every overlay returns the EXACT same :class:`OverlayOutcome` shape, and
:func:`finalize_signal` returns a :class:`SectorSignalResult` whose ``.result``
is a plain :class:`~recommendations.base_engine.RecommendationResult`, so sector
instruments list, sort, and search on the home board with no change to the board.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, Tuple

import pandas as pd

from config.settings import TimeframeProfile
from indicators.trend import calculate_sma
from recommendations.base_engine import RecommendationResult
from recommendations.overlay_voting import apply_risk_veto, build_votes
from recommendations.scoring import SignalScorer
from utils.logger import get_logger

logger = get_logger(__name__)

# Relative strength: outperformance of the stock/sector-index ratio over a window.
_RS_LOOKBACK: int = 20
_RS_THRESHOLD: float = 0.02  # ±2% over the window counts as leading/lagging


# ── Metric spec + trend classification (fundamentals overlays) ───────────────

@dataclass(frozen=True)
class _MetricSpec:
    """One fundamentals metric: how to read it and which direction is good.

    Attributes:
        label: Display label, e.g. ``"GNPA"`` / ``"EBITDA margin"``.
        getter: Pulls the metric off a sector fundamentals record (``None`` when
            absent), allowing derived metrics (e.g. a credit-deposit gap).
        lower_is_better: ``True`` when a lower value is healthier; ``False``
            otherwise.
        threshold: The "good" cutoff for the level proxy (max acceptable when
            ``lower_is_better``, minimum acceptable otherwise).
    """

    label: str
    getter: Callable[[Any], Optional[float]]
    lower_is_better: bool
    threshold: float


def _is_good(spec: _MetricSpec, value: float) -> bool:
    """Whether *value* clears the metric's level threshold in the healthy direction."""
    return value <= spec.threshold if spec.lower_is_better else value >= spec.threshold


def _classify_trend(spec: _MetricSpec, latest: float, prior: float, min_delta: float) -> str:
    """Classify a quarter-on-quarter move as improving/deteriorating/stable.

    Sub-threshold moves (|delta| < *min_delta*) are "stable" noise; otherwise the
    SIGN of the delta, read against the metric's good direction, decides
    improving vs deteriorating (direction-over-magnitude rule).
    """
    delta = latest - prior
    if abs(delta) < min_delta:
        return "stable"
    improving = (delta < 0) if spec.lower_is_better else (delta > 0)
    return "improving" if improving else "deteriorating"


def _trend_moves(
    specs: Tuple[_MetricSpec, ...], latest: Any, prior: Any, min_delta: float
) -> List[Tuple[str, float, float, float, str]]:
    """Per-metric ``(label, prior, latest, delta, classification)`` for every
    metric present in BOTH quarters."""
    moves: List[Tuple[str, float, float, float, str]] = []
    for spec in specs:
        latest_v, prior_v = spec.getter(latest), spec.getter(prior)
        if latest_v is None or prior_v is None:
            continue
        moves.append(
            (spec.label, prior_v, latest_v, latest_v - prior_v,
             _classify_trend(spec, latest_v, prior_v, min_delta))
        )
    return moves


# ── Outcome records (audit trail for reasons + diagnostics) ──────────────────

@dataclass
class OverlayOutcome:
    """The result of evaluating one overlay against the available data.

    Attributes:
        name: Human-readable overlay label (also shown in diagnostics).
        category: Machine key the pipeline/panels switch on, e.g. ``"regime_gate"``,
            ``"relative_strength"``, ``"flows"``, a macro category (``"gsec"`` /
            ``"cpi"`` / ``"usdinr"`` / ``"us10y"`` / ``"nasdaq"``), the risk-guard
            gate (``"asset_quality_gate"`` / ``"margin_gate"``), or the confirm
            overlay (``"franchise"`` / ``"growth"``).
        available: ``True`` when real (and, for fundamentals, verified) data was
            obtained; ``False`` when the overlay was skipped.
        hint: The finding - ``"bullish"``/``"bearish"``/``"neutral"`` for market
            overlays, ``"deteriorating"``/``"improving"``/``"stable"`` for gate
            overlays, ``"strong"``/``"weak"``/``"neutral"`` for confirm overlays,
            ``"na"`` when unavailable.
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
class SectorSignalResult:
    """Rich sector-signal output: the contract object plus its full audit trail.

    The home board and detail view consume :attr:`result` (a plain
    :class:`RecommendationResult`). The remaining fields feed the sector
    diagnostics (base-vs-final signal, each overlay applied/skipped + why, each
    source used/skipped + freshness). Each sector aliases this (e.g.
    ``BankingSignalResult``) for readability at its call sites.
    """

    result: RecommendationResult
    base_signal: str
    base_confidence: float
    overlays: List[OverlayOutcome]
    sources: List[Any]


def _clamp(value: float) -> float:
    """Clamp *value* into the contract-valid confidence range ``[0.0, 1.0]``."""
    return max(0.0, min(1.0, float(value)))


# ── Market-context overlays (generic) ────────────────────────────────────────

def regime_overlay(
    candles: Any, profile: TimeframeProfile, *, name: str, index_label: str
) -> OverlayOutcome:
    """Classify the sector index regime from its candles (BUY-only gate).

    Args:
        candles: The index-candles :class:`SourceResult`.
        profile: Timeframe profile (SMA look-backs).
        name: Overlay label, e.g. ``"Bank Nifty sector regime"``.
        index_label: Index name shown in the detail line, e.g. ``"NIFTY BANK"``.
    """
    cat = "regime_gate"
    if not candles.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {candles.reason}")
    df = candles.data
    if df is None or len(df) < profile.sma_long:
        have = 0 if df is None else len(df)
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {have} {index_label} bars (need {profile.sma_long}).",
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
        f"{index_label} {close:,.0f} vs SMA{profile.sma_long} {sma_long:,.0f}; "
        f"SMA{profile.sma_short} {sma_short:,.0f} -> {hint} regime."
    )
    return OverlayOutcome(
        name, cat, True, hint, detail,
        raw={"close": close, "sma_short": float(sma_short), "sma_long": float(sma_long)},
    )


def relative_strength_overlay(
    stock_df: pd.DataFrame, candles: Any, profile: TimeframeProfile, *, index_label: str
) -> OverlayOutcome:
    """Measure the stock's strength vs the sector index via their price ratio."""
    name = f"Relative strength vs {index_label}"
    cat = "relative_strength"
    if not candles.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {candles.reason}")
    idx_df = candles.data
    if idx_df is None:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - no {index_label} candles.")

    joined = pd.concat(
        [stock_df["close"].rename("stock"), idx_df["close"].rename("idx")], axis=1
    ).dropna()
    if len(joined) <= _RS_LOOKBACK:
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {len(joined)} aligned bars (need >{_RS_LOOKBACK}).",
        )
    ratio = joined["stock"] / joined["idx"]
    change = float(ratio.iloc[-1] / ratio.iloc[-1 - _RS_LOOKBACK] - 1.0)
    if change > _RS_THRESHOLD:
        hint, word = "bullish", "leading"
    elif change < -_RS_THRESHOLD:
        hint, word = "bearish", "lagging"
    else:
        hint, word = "neutral", "in line with"
    detail = f"Stock/{index_label} ratio {change:+.1%} over {_RS_LOOKBACK} bars -> {word} the sector."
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


def flows_overlay(flows: Any) -> OverlayOutcome:
    """Tilt from recent FII/DII net cash-market flows (market-wide)."""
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
        candidates = [c for c in data.columns if any(k in str(c).lower() for k in keywords)]
        col = candidates[0] if candidates else data.columns[-1]
        return pd.to_numeric(data[col], errors="coerce").dropna()
    return None


@dataclass(frozen=True)
class MacroOverlaySpec:
    """Declarative spec for a macro-series tilt overlay (gsec / cpi / usdinr /...).

    A macro overlay reads a numeric series, compares its endpoints against a
    threshold, and maps the move to a directional hint with sector wording. The
    only per-sector variation is the sign mapping (crucially, a rising USD/INR is
    a *headwind* for FMCG but a *tailwind* for IT) and the display strings - all
    captured here.

    Attributes:
        name: Source/overlay label, e.g. ``"10Y G-Sec yield"``.
        category: Machine key, e.g. ``"gsec"`` / ``"cpi"`` / ``"usdinr"``.
        label: Short prefix in the detail line, e.g. ``"10Y G-Sec"`` / ``"CPI"``.
        keywords: Column-name hints for :func:`_coerce_numeric_series`.
        threshold: Minimum absolute endpoint move that counts as a trend.
        rising / falling: ``(hint, word)`` for a move above / below the threshold.
        flat_word: Wording for a sub-threshold (neutral) move.
        unit: Appended after each value in the detail line (e.g. ``"%"``).
        change_suffix: Appended after the change value (e.g. ``"pp"``).
        obs_noun: Noun for the "needs 2+ observations" skip message.
    """

    name: str
    category: str
    label: str
    keywords: Tuple[str, ...]
    threshold: float
    rising: Tuple[str, str]
    falling: Tuple[str, str]
    flat_word: str = "broadly flat"
    unit: str = ""
    change_suffix: str = "pp"
    obs_noun: str = "observation"


def macro_series_overlay(src: Any, spec: MacroOverlaySpec) -> OverlayOutcome:
    """Directional tilt from a macro series, per *spec* (see :class:`MacroOverlaySpec`)."""
    name, cat = spec.name, spec.category
    if not src.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {src.reason}")
    series = _coerce_numeric_series(src.data, spec.keywords)
    if series is None or len(series) == 0:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - could not read {spec.label} series.")
    if len(series) < 2:
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {len(series)} {spec.obs_noun} on file "
            f"({series.iloc[-1]:.2f}{spec.unit}); direction needs 2+ sessions "
            "(history accumulates daily).",
        )
    change = float(series.iloc[-1] - series.iloc[0])
    if change > spec.threshold:
        hint, word = spec.rising
    elif change < -spec.threshold:
        hint, word = spec.falling
    else:
        hint, word = "neutral", spec.flat_word
    detail = (
        f"{spec.label} {series.iloc[0]:.2f}->{series.iloc[-1]:.2f}{spec.unit} "
        f"({change:+.2f}{spec.change_suffix}) -> {word}."
    )
    return OverlayOutcome(name, cat, True, hint, detail, raw=change)


# ── Fundamental overlays (verified-gated; trend deltas when history allows) ──

def gate_overlay(
    fund: Any, specs: Tuple[_MetricSpec, ...], *,
    name: str, category: str, noun: str, present_noun: str, min_delta: float,
) -> OverlayOutcome:
    """Risk-guard overlay (asset-quality / margin): a *deteriorating* read VETOes
    a BUY; *improving* may confirm/strengthen (never creates a BUY - enforced in
    the pipeline).

    Uses a true latest-vs-prior trend when >=2 close verified quarters exist;
    otherwise a level proxy, which can only flag deterioration (a single level
    cannot claim "improving").
    """
    if not fund.ok or not fund.data:
        return OverlayOutcome(name, category, False, "na",
                              f"Skipped: {fund.reason or 'no verified fundamentals'}")
    history = fund.data
    latest = history[-1]
    present = [s for s in specs if s.getter(latest) is not None]
    if not present:
        return OverlayOutcome(name, category, False, "na",
                              f"Skipped: no verified {present_noun} metrics present.")

    mode, label_note = fundamentals_mode(history)
    raw: dict = {"mode": mode, "label_note": label_note, "latest": latest, "history": history}

    if mode == "trend":
        moves = _trend_moves(specs, latest, history[-2], min_delta)
        if moves:
            classes = [m[4] for m in moves]
            hint = "deteriorating" if "deteriorating" in classes else (
                "improving" if "improving" in classes else "stable")
            summary = ", ".join(f"{lab} {pv:.2f}->{lv:.2f} ({cls})" for lab, pv, lv, _, cls in moves)
            raw["moves"] = moves
            detail = f"{noun} {label_note}: {summary} -> {hint}."
            return OverlayOutcome(name, category, True, hint, detail, raw=raw)
        # No metric present in both quarters -> read the latest as a level.
        mode, label_note = "level", "levels (no comparable metrics across quarters)"
        raw["mode"], raw["label_note"] = mode, label_note

    # Level / level_gap: a level can only flag deterioration, never "improving".
    levels = [(s.label, s.getter(latest), not _is_good(s, s.getter(latest))) for s in present]
    flagged = [lab for lab, _, bad in levels if bad]
    hint = "deteriorating" if flagged else "stable"
    summary = ", ".join(f"{lab}={val:.2f}" for lab, val, _ in levels)
    raw["levels"] = levels
    detail = f"{noun} {label_note}: {summary}" + (
        f" -> flags: {', '.join(flagged)}." if flagged else " -> within thresholds.")
    return OverlayOutcome(name, category, True, hint, detail, raw=raw)


def confirm_overlay(
    fund: Any, specs: Tuple[_MetricSpec, ...], *,
    name: str, category: str, noun: str, present_noun: str, min_delta: float,
) -> OverlayOutcome:
    """Confirm/strengthen overlay (franchise / growth): confirm on strength,
    soften on weakness; never creates or upgrades a BUY (enforced in the pipeline).

    Trend mode reads net improving-vs-deteriorating across metrics; level mode
    scores how many metrics are healthy (verdict needs >=2 metrics, else neutral).
    """
    if not fund.ok or not fund.data:
        return OverlayOutcome(name, category, False, "na",
                              f"Skipped: {fund.reason or 'no verified fundamentals'}")
    history = fund.data
    latest = history[-1]
    present = [s for s in specs if s.getter(latest) is not None]
    if not present:
        return OverlayOutcome(name, category, False, "na",
                              f"Skipped: no verified {present_noun} metrics present.")

    mode, label_note = fundamentals_mode(history)
    raw: dict = {"mode": mode, "label_note": label_note, "latest": latest, "history": history}

    if mode == "trend":
        moves = _trend_moves(specs, latest, history[-2], min_delta)
        if moves:
            classes = [m[4] for m in moves]
            net = classes.count("improving") - classes.count("deteriorating")
            hint = "improving" if net > 0 else "deteriorating" if net < 0 else "stable"
            summary = ", ".join(f"{lab} {pv:.2f}->{lv:.2f} ({cls})" for lab, pv, lv, _, cls in moves)
            raw["moves"] = moves
            detail = f"{noun} {label_note}: {summary} -> {hint}."
            return OverlayOutcome(name, category, True, hint, detail, raw=raw)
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
    detail = f"{noun} {label_note} ({good}/{len(levels)} healthy): {summary} -> {hint}."
    return OverlayOutcome(name, category, True, hint, detail, raw=raw)


# ── Pipeline: fold overlay votes into the scorer (pure; no fetches) ──────────

def _score(scorer: SignalScorer, signals: List[Tuple[str, float]],
           profile: TimeframeProfile) -> Tuple[str, float]:
    """Score *signals* at the profile's HOLD threshold; empty => HOLD/0.0."""
    if not signals:
        return "HOLD", 0.0
    return scorer.score_signals(signals, hold_threshold=profile.hold_confidence)


def _build_reasons(
    tech_reasons: List[str], outcomes: List[OverlayOutcome],
    applied_notes: List[str], label: str,
) -> List[str]:
    """Compose the final reasons list: technical reasons + overlay audit trail."""
    applied = sum(1 for o in outcomes if o.applied)
    skipped = sum(1 for o in outcomes if not o.available)
    reasons: List[str] = list(tech_reasons)
    reasons.append(
        f"- {label} overlays: {applied} applied, "
        f"{len(outcomes) - skipped - applied} available-but-neutral, {skipped} unavailable -"
    )
    reasons.extend(applied_notes)
    for o in outcomes:
        if not o.applied:
            status = "no effect" if o.available else "unavailable"
            reasons.append(f"{o.name} [{status}]: {o.detail}")
    return reasons


def finalize_signal(
    *, ticker: str, profile: TimeframeProfile, scorer: SignalScorer,
    sub_signals: List[Tuple[str, float]], tech_reasons: List[str],
    indicator_values: dict, base_signal: str, base_confidence: float,
    outcomes: List[OverlayOutcome], sources: List[Any],
    vote_weights: dict, label: str,
) -> SectorSignalResult:
    """Fold overlay votes into the scorer, apply the risk veto, and assemble the
    :class:`SectorSignalResult`. Pure: no data-source fetches happen here, so the
    sector's (patchable) fetchers stay in the sector namespace.
    """
    votes, vetoes, applied_notes = build_votes(outcomes, vote_weights)
    signal, confidence = _score(scorer, sub_signals + votes, profile)
    signal, veto_notes = apply_risk_veto(signal, vetoes)
    applied_notes = veto_notes + applied_notes

    reasons = _build_reasons(tech_reasons, outcomes, applied_notes, label)
    result = RecommendationResult(
        ticker=ticker,
        signal=signal,
        confidence=_clamp(confidence),
        reasons=reasons,
        indicator_values=dict(indicator_values),
        generated_at=datetime.now(timezone.utc).replace(tzinfo=None),
        timeframe=profile.label,
    )
    logger.info(
        "%s signal for %s [%s]: base=%s(%.2f) -> final=%s(%.2f); %d/%d overlays applied.",
        label, ticker, profile.label, base_signal, base_confidence,
        signal, result.confidence, sum(o.applied for o in outcomes), len(outcomes),
    )
    return SectorSignalResult(
        result=result,
        base_signal=base_signal,
        base_confidence=base_confidence,
        overlays=outcomes,
        sources=sources,
    )


# ``fundamentals_mode`` is imported from the data-source core so the overlay
# builders here and the panel builders in ``sectors.visuals`` share one impl.
from sectors.data_sources import fundamentals_mode  # noqa: E402
