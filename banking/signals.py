"""Banking signal engine: base technical signal + banking overlays.

This module composes - it does **not** reimplement. It runs the existing
:class:`~recommendations.technical_engine.TechnicalEngine` to get the pure
technical call, then applies banking-specific overlays that can *adjust* that
call, and returns the EXACT same contract object
(:class:`~recommendations.base_engine.RecommendationResult`). Because the shape
is identical, banking instruments list, sort, and search on the home board with
no change to the board itself.

Overlay model (deliberately transparent - readability over cleverness):

* **Hard gates** can only downgrade a ``BUY`` to ``HOLD`` (never manufacture a
  ``SELL``, never upgrade into a risk):
    - *Bank Nifty sector regime*: don't fire a BUY into a bearish sector regime.
    - *Asset quality*: a technical BUY on a bank with deteriorating asset
      quality (high GNPA/NNPA/slippage or thin PCR) downgrades to HOLD.
* **Soft tilts** nudge the *confidence in the stated call* up or down:
    - *Relative strength* vs NIFTY BANK (leading/lagging the sector).
    - *FII/DII* net-flow tilt.
    - *10Y G-Sec* yield direction (rising = NIM/MTM headwind).
* **Franchise strength** (RoA/RoE/CASA/CAR/CET1/cost-income/funding) confirms or
  strengthens an existing directional call; it does not, by itself, flip HOLD.

Data trust: fundamental overlays consume a metric **only** when its row is
``verified`` *and* the metric is present. Unverified (seed) rows and blank cells
fall through to the pure technical signal, exactly like missing market data.
Every overlay records whether it was *available* and whether it was *applied*,
with the reason, so the call is fully auditable (see :class:`OverlayOutcome`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, List, Optional, Tuple

import pandas as pd

from banking.data_sources import (
    BankFundamentals,
    SourceResult,
    fetch_banknifty_candles,
    fetch_fii_dii_flows,
    fetch_gsec_10y_yield,
    fundamentals_mode,
    get_fundamentals,
)
from banking.routing import bare_symbol
from config.settings import TimeframeProfile, default_timeframe_profile
from indicators.trend import calculate_sma
from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Tunable overlay parameters (banking-specific heuristics, kept local) ──────
# Confidence nudges applied by soft overlays, and the strengthen/confirm nudge.
_TILT_DELTA: float = 0.05
_FRANCHISE_DELTA: float = 0.07

# Relative strength: outperformance of the stock/NIFTY-BANK ratio over a window.
_RS_LOOKBACK: int = 20
_RS_THRESHOLD: float = 0.02  # ±2% over the window counts as leading/lagging

# 10Y G-Sec: a move of at least this many percentage points counts as a trend.
_GSEC_MOVE_PP: float = 0.10

# Trend classification: a quarter-on-quarter delta smaller than this (in
# percentage points) is "stable" noise, not a move - so noise cannot flip the
# signal (direction-over-magnitude rule). One global floor, like the tunables
# above; not authoritative.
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
_CREDIT_DEPOSIT_GAP: float = 5.0  # credit growth running this far ahead = funding stress


@dataclass(frozen=True)
class _MetricSpec:
    """One fundamentals metric: how to read it and which direction is good.

    Attributes:
        label: Display label, e.g. ``"GNPA"``.
        getter: Pulls the metric off a :class:`BankFundamentals` (``None`` when
            absent), allowing derived metrics like the credit-deposit gap.
        lower_is_better: ``True`` when a lower value is healthier (GNPA, NNPA,
            slippage, cost/income, funding gap); ``False`` otherwise.
        threshold: The "good" cutoff for the level proxy (max acceptable when
            ``lower_is_better``, minimum acceptable otherwise).
    """

    label: str
    getter: Callable[[BankFundamentals], Optional[float]]
    lower_is_better: bool
    threshold: float


def _credit_deposit_gap(rec: BankFundamentals) -> Optional[float]:
    """Credit-minus-deposit YoY growth gap (funding stress when large)."""
    if rec.credit_growth_yoy_pct is None or rec.deposit_growth_yoy_pct is None:
        return None
    return rec.credit_growth_yoy_pct - rec.deposit_growth_yoy_pct


# Asset-quality metric set (drives both the level proxy and the trend deltas).
_AQ_SPECS: Tuple[_MetricSpec, ...] = (
    _MetricSpec("GNPA", lambda r: r.gnpa_pct, True, _GNPA_HIGH),
    _MetricSpec("NNPA", lambda r: r.nnpa_pct, True, _NNPA_HIGH),
    _MetricSpec("Slippage", lambda r: r.slippage_rate_pct, True, _SLIPPAGE_HIGH),
    _MetricSpec("PCR", lambda r: r.pcr_pct, False, _PCR_LOW),
)

# Franchise metric set (includes NIM, so "NIM trend" is captured here).
_FR_SPECS: Tuple[_MetricSpec, ...] = (
    _MetricSpec("NIM", lambda r: r.nim_pct, False, _NIM_GOOD),
    _MetricSpec("RoA", lambda r: r.roa_pct, False, _ROA_STRONG),
    _MetricSpec("RoE", lambda r: r.roe_pct, False, _ROE_STRONG),
    _MetricSpec("CASA", lambda r: r.casa_ratio_pct, False, _CASA_STRONG),
    _MetricSpec("CAR", lambda r: r.car_pct, False, _CAR_HEALTHY),
    _MetricSpec("CET1", lambda r: r.cet1_pct, False, _CET1_HEALTHY),
    _MetricSpec("Cost/Income", lambda r: r.cost_to_income_pct, True, _COST_INCOME_LEAN),
    _MetricSpec("Credit-Deposit gap", _credit_deposit_gap, True, _CREDIT_DEPOSIT_GAP),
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
            ``"regime_gate"``, ``"asset_quality_gate"``, ``"relative_strength"``,
            ``"flows"``, ``"gsec"``, ``"franchise"``.
        available: ``True`` when real (and, for fundamentals, verified) data was
            obtained; ``False`` when the overlay was skipped.
        hint: The finding, e.g. ``"bullish"``/``"bearish"``/``"neutral"`` for
            market overlays, ``"deteriorating"``/``"stable"`` for asset quality,
            ``"strong"``/``"weak"``/``"neutral"`` for franchise, ``"na"`` when
            unavailable.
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
class BankingSignalResult:
    """Rich banking-signal output: the contract object plus its full audit trail.

    The home board and detail view consume :attr:`result` (a plain
    :class:`RecommendationResult`). The remaining fields feed the banking
    diagnostics (base-vs-final signal, each overlay applied/skipped + why, each
    source used/skipped + freshness).

    Attributes:
        result: The contract object, with banking overlays already applied.
        base_signal: The pure technical signal before any overlay.
        base_confidence: The pure technical confidence before any overlay.
        overlays: Every overlay's outcome (applied and skipped alike).
        sources: Every data source's :class:`SourceResult` envelope.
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

def _regime_overlay(bn: SourceResult, profile: TimeframeProfile) -> OverlayOutcome:
    """Classify the NIFTY BANK sector regime from its candles (BUY-only gate)."""
    name = "Bank Nifty sector regime"
    cat = "regime_gate"
    if not bn.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {bn.reason}")
    df = bn.data
    if df is None or len(df) < profile.sma_long:
        have = 0 if df is None else len(df)
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {have} NIFTY BANK bars (need {profile.sma_long}).",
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
        f"NIFTY BANK {close:,.0f} vs SMA{profile.sma_long} {sma_long:,.0f}; "
        f"SMA{profile.sma_short} {sma_short:,.0f} -> {hint} regime."
    )
    return OverlayOutcome(
        name, cat, True, hint, detail,
        raw={"close": close, "sma_short": float(sma_short), "sma_long": float(sma_long)},
    )


def _relative_strength_overlay(
    stock_df: pd.DataFrame, bn: SourceResult, profile: TimeframeProfile
) -> OverlayOutcome:
    """Measure the stock's strength vs NIFTY BANK via their price ratio (tilt)."""
    name = "Relative strength vs NIFTY BANK"
    cat = "relative_strength"
    if not bn.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {bn.reason}")
    bn_df = bn.data
    if bn_df is None:
        return OverlayOutcome(name, cat, False, "na", "Skipped - no NIFTY BANK candles.")

    joined = pd.concat(
        [stock_df["close"].rename("stock"), bn_df["close"].rename("bn")], axis=1
    ).dropna()
    if len(joined) <= _RS_LOOKBACK:
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only {len(joined)} aligned bars (need >{_RS_LOOKBACK}).",
        )
    ratio = joined["stock"] / joined["bn"]
    change = float(ratio.iloc[-1] / ratio.iloc[-1 - _RS_LOOKBACK] - 1.0)
    if change > _RS_THRESHOLD:
        hint, word = "bullish", "leading"
    elif change < -_RS_THRESHOLD:
        hint, word = "bearish", "lagging"
    else:
        hint, word = "neutral", "in line with"
    detail = f"Stock/NIFTY BANK ratio {change:+.1%} over {_RS_LOOKBACK} bars -> {word} the sector."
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


def _coerce_yield_series(data: Any) -> Optional[pd.Series]:
    """Best-effort yield series from an unknown-schema G-Sec payload."""
    if isinstance(data, pd.Series):
        return pd.to_numeric(data, errors="coerce").dropna()
    if isinstance(data, pd.DataFrame) and not data.empty:
        candidates = [c for c in data.columns if any(
            k in str(c).lower() for k in ("yield", "value", "rate", "price"))]
        col = candidates[0] if candidates else data.columns[-1]
        return pd.to_numeric(data[col], errors="coerce").dropna()
    return None


def _gsec_overlay(gsec: SourceResult) -> OverlayOutcome:
    """Tilt from the 10Y G-Sec yield direction (rising = headwind for banks)."""
    name = "10Y G-Sec yield"
    cat = "gsec"
    if not gsec.ok:
        return OverlayOutcome(name, cat, False, "na", f"Skipped - {gsec.reason}")
    series = _coerce_yield_series(gsec.data)
    if series is None or len(series) == 0:
        return OverlayOutcome(name, cat, False, "na", "Skipped - could not read yield series.")
    if len(series) < 2:
        return OverlayOutcome(
            name, cat, False, "na",
            f"Skipped - only 1 yield observation on file ({series.iloc[-1]:.2f}%); "
            "direction needs 2+ sessions (history accumulates daily).",
        )
    change = float(series.iloc[-1] - series.iloc[0])
    if change > _GSEC_MOVE_PP:
        hint, word = "bearish", "rising (NIM/MTM headwind)"
    elif change < -_GSEC_MOVE_PP:
        hint, word = "bullish", "falling (tailwind)"
    else:
        hint, word = "neutral", "broadly flat"
    detail = f"10Y G-Sec {series.iloc[0]:.2f}->{series.iloc[-1]:.2f}% ({change:+.2f}pp) -> {word}."
    return OverlayOutcome(name, cat, True, hint, detail, raw=change)


# ── Fundamental overlays (verified-gated; trend deltas when history allows) ──

def _trend_moves(
    specs: Tuple[_MetricSpec, ...], latest: BankFundamentals, prior: BankFundamentals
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


def _asset_quality_overlay(fund: SourceResult) -> OverlayOutcome:
    """Asset-quality overlay: a deteriorating read VETOes a BUY; improving may
    confirm/strengthen (never create a BUY - enforced in the pipeline).

    Uses a true latest-vs-prior trend when >=2 close verified quarters exist;
    otherwise a level proxy, which can only flag deterioration (a single level
    cannot claim "improving").
    """
    name = "Asset quality (GNPA/NNPA/slippage/PCR)"
    cat = "asset_quality_gate"
    if not fund.ok or not fund.data:
        return OverlayOutcome(name, cat, False, "na", f"Skipped: {fund.reason or 'no verified fundamentals'}")
    history: List[BankFundamentals] = fund.data
    latest = history[-1]
    present = [s for s in _AQ_SPECS if s.getter(latest) is not None]
    if not present:
        return OverlayOutcome(name, cat, False, "na", "Skipped: no verified asset-quality metrics present.")

    mode, label_note = fundamentals_mode(history)
    raw: dict = {"mode": mode, "label_note": label_note, "latest": latest, "history": history}

    if mode == "trend":
        moves = _trend_moves(_AQ_SPECS, latest, history[-2])
        if moves:
            classes = [m[4] for m in moves]
            hint = "deteriorating" if "deteriorating" in classes else (
                "improving" if "improving" in classes else "stable")
            summary = ", ".join(f"{lab} {pv:.2f}->{lv:.2f} ({cls})" for lab, pv, lv, _, cls in moves)
            raw["moves"] = moves
            detail = f"Asset-quality {label_note}: {summary} -> {hint}."
            return OverlayOutcome(name, cat, True, hint, detail, raw=raw)
        # No metric present in both quarters -> read the latest as a level.
        mode, label_note = "level", "levels (no comparable metrics across quarters)"
        raw["mode"], raw["label_note"] = mode, label_note

    # Level / level_gap: a level can only flag deterioration, never "improving".
    levels = [(s.label, s.getter(latest), not _is_good(s, s.getter(latest))) for s in present]
    flagged = [lab for lab, _, bad in levels if bad]
    hint = "deteriorating" if flagged else "stable"
    summary = ", ".join(f"{lab}={val:.2f}" for lab, val, _ in levels)
    raw["levels"] = levels
    detail = f"Asset-quality {label_note}: {summary}" + (
        f" -> flags: {', '.join(flagged)}." if flagged else " -> within thresholds.")
    return OverlayOutcome(name, cat, True, hint, detail, raw=raw)


def _franchise_overlay(fund: SourceResult) -> OverlayOutcome:
    """Franchise overlay: confirm/strengthen on strength, soften on weakness;
    never creates or upgrades a BUY (enforced in the pipeline).

    Trend mode reads net improving-vs-deteriorating across metrics (NIM/RoA/RoE/
    CASA/CAR/CET1/cost-income/funding-gap); level mode scores how many metrics
    are healthy (verdict needs >=2 metrics, else neutral).
    """
    name = "Franchise strength (NIM/RoA/RoE/CASA/CAR/CET1/cost-income)"
    cat = "franchise"
    if not fund.ok or not fund.data:
        return OverlayOutcome(name, cat, False, "na", f"Skipped: {fund.reason or 'no verified fundamentals'}")
    history: List[BankFundamentals] = fund.data
    latest = history[-1]
    present = [s for s in _FR_SPECS if s.getter(latest) is not None]
    if not present:
        return OverlayOutcome(name, cat, False, "na", "Skipped: no verified franchise metrics present.")

    mode, label_note = fundamentals_mode(history)
    raw: dict = {"mode": mode, "label_note": label_note, "latest": latest, "history": history}

    if mode == "trend":
        moves = _trend_moves(_FR_SPECS, latest, history[-2])
        if moves:
            classes = [m[4] for m in moves]
            net = classes.count("improving") - classes.count("deteriorating")
            hint = "improving" if net > 0 else "deteriorating" if net < 0 else "stable"
            summary = ", ".join(f"{lab} {pv:.2f}->{lv:.2f} ({cls})" for lab, pv, lv, _, cls in moves)
            raw["moves"] = moves
            detail = f"Franchise {label_note}: {summary} -> {hint}."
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
    detail = f"Franchise {label_note} ({good}/{len(levels)} healthy): {summary} -> {hint}."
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


def _franchise_delta(signal: str, hint: str) -> float:
    """Confidence delta for franchise strength, relative to the stated direction."""
    if signal == "HOLD":
        return 0.0
    sign = 1.0 if hint == "strong" else -1.0
    if signal == "SELL":
        sign = -sign  # a strong franchise contradicts a SELL
    return sign * _FRANCHISE_DELTA


def _apply_overlays(
    base_signal: str, base_confidence: float, outcomes: List[OverlayOutcome]
) -> Tuple[str, float, List[str]]:
    """Fold overlay outcomes into a final ``(signal, confidence, applied_notes)``.

    Order is deliberate and conservative: hard gates first (BUY->HOLD only), then
    soft tilts, then franchise strengthen - so a gated stock never has its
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
            o.category == "asset_quality_gate" and o.hint == "deteriorating"
        )
        if is_bad and signal == "BUY":
            signal = "HOLD"
            o.applied = True
            notes.append(f"Downgraded BUY->HOLD - {o.detail}")

    # 2. Soft tilts - adjust confidence in the (possibly downgraded) direction.
    for o in outcomes:
        if o.available and o.category in ("relative_strength", "flows", "gsec") and o.hint in ("bullish", "bearish"):
            delta = _tilt_for(signal, o.hint)
            if delta != 0.0:
                confidence += delta
                o.applied = True
                notes.append(f"{o.name}: {o.detail}")

    # 3. Confirm/strengthen an existing directional call from the fundamentals:
    #    a strong/improving franchise, or an IMPROVING asset-quality trend. These
    #    only adjust confidence in the stated direction; they never create or
    #    upgrade a BUY (``_franchise_delta`` returns 0 on a HOLD base).
    for o in outcomes:
        if not o.available:
            continue
        if o.category == "franchise":
            if o.hint in ("strong", "improving"):
                delta = _franchise_delta(signal, "strong")
            elif o.hint in ("weak", "deteriorating"):
                delta = _franchise_delta(signal, "weak")
            else:
                delta = 0.0
        elif o.category == "asset_quality_gate" and o.hint == "improving":
            delta = _franchise_delta(signal, "strong")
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
        f"- Banking overlays: {applied} applied, "
        f"{len(outcomes) - skipped - applied} available-but-neutral, {skipped} unavailable -"
    )
    reasons.extend(applied_notes)
    for o in outcomes:
        if not o.applied:
            status = "no effect" if o.available else "unavailable"
            reasons.append(f"{o.name} [{status}]: {o.detail}")
    return reasons


# ── Public API ───────────────────────────────────────────────────────────────

def generate_banking_signal(
    df: pd.DataFrame,
    ticker: str,
    profile: Optional[TimeframeProfile] = None,
    *,
    token: str = "",
) -> BankingSignalResult:
    """Compute the banking signal: base technical call + banking overlays.

    Args:
        df: Historical OHLCV DataFrame for *ticker* (already gated for length by
            the caller, exactly as for :meth:`TechnicalEngine.generate`).
        ticker: App ticker, e.g. ``"HDFCBANK.NS"``.
        profile: Timeframe profile; defaults to the short-term profile.
        token: Upstox analytics token, used only to source NIFTY BANK candles
            for the regime/relative-strength overlays. An empty token degrades
            those overlays to placeholders - the technical signal is unaffected.

    Returns:
        A :class:`BankingSignalResult` whose ``.result`` is a valid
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
    bn = fetch_banknifty_candles(profile.period, profile.interval, token)
    flows = fetch_fii_dii_flows()
    gsec = fetch_gsec_10y_yield()
    fund = get_fundamentals(bare_symbol(ticker))
    sources = [bn, flows, gsec, fund]

    outcomes = [
        _regime_overlay(bn, profile),
        _relative_strength_overlay(df, bn, profile),
        _flows_overlay(flows),
        _gsec_overlay(gsec),
        _asset_quality_overlay(fund),
        _franchise_overlay(fund),
    ]

    signal, confidence, applied_notes = _apply_overlays(base.signal, base.confidence, outcomes)
    reasons = _build_reasons(base, outcomes, applied_notes)

    result = RecommendationResult(
        ticker=ticker,
        signal=signal,
        confidence=_clamp(confidence),
        reasons=reasons,
        indicator_values=dict(base.indicator_values),
        generated_at=datetime.utcnow(),
        timeframe=profile.label,
    )
    logger.info(
        "Banking signal for %s [%s]: base=%s(%.2f) -> final=%s(%.2f); %d/%d overlays applied.",
        ticker, profile.label, base.signal, base.confidence,
        signal, result.confidence, sum(o.applied for o in outcomes), len(outcomes),
    )
    return BankingSignalResult(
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
    return generate_banking_signal(df, ticker, profile, token=token).result
