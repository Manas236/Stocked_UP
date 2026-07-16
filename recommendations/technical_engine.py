"""Technical analysis recommendation engine.

Computes a full suite of technical indicators on historical OHLCV data,
generates individual directional sub-signals, aggregates them through
``SignalScorer``, and returns a ``RecommendationResult``.

The engine is *timeframe-aware*: every ``generate`` call is parameterised by
a :class:`~config.settings.TimeframeProfile` that selects the indicator
look-back periods, band settings, and consensus threshold appropriate to a
given horizon (intraday, short term, long term). Running the same engine with
the three configured profiles yields three independent recommendations.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional, Tuple

import pandas as pd

from config.settings import TimeframeProfile, default_timeframe_profile, settings
from indicators.momentum import calculate_rsi
from indicators.trend import calculate_ema, calculate_macd, calculate_sma
from indicators.volatility import calculate_bollinger_bands
from recommendations.base_engine import BaseRecommendationEngine, RecommendationResult
from recommendations.scoring import SignalScorer
from utils.logger import get_logger
from utils.validators import validate_dataframe

logger = get_logger(__name__)


class TechnicalEngine(BaseRecommendationEngine):
    """Recommendation engine driven entirely by technical indicators.

    Sub-signals (all weighted equally at 1.0):

    +-----------------+-----------------------------+-----------------------------+
    | Indicator       | Bullish condition           | Bearish condition           |
    +=================+=============================+=============================+
    | RSI             | RSI < rsi_oversold          | RSI > rsi_overbought        |
    +-----------------+-----------------------------+-----------------------------+
    | SMA crossover   | SMA_short > SMA_long        | SMA_short < SMA_long        |
    +-----------------+-----------------------------+-----------------------------+
    | EMA crossover   | EMA_short > EMA_long        | EMA_short < EMA_long        |
    +-----------------+-----------------------------+-----------------------------+
    | MACD histogram  | histogram > 0               | histogram < 0               |
    +-----------------+-----------------------------+-----------------------------+
    | Bollinger Bands | close < bb_lower            | close > bb_upper            |
    +-----------------+-----------------------------+-----------------------------+

    The concrete look-back periods, thresholds, and HOLD cutoff used for each
    of those conditions come from the supplied ``TimeframeProfile``. All
    signals are passed to ``SignalScorer`` for aggregation.
    """

    def __init__(self) -> None:
        self._scorer = SignalScorer()

    def build_signals(
        self,
        df: pd.DataFrame,
        profile: Optional[TimeframeProfile] = None,
    ) -> Tuple[List[Tuple[str, float]], List[str], dict]:
        """Compute indicators and return the raw weighted sub-signals.

        This is the shared core of the technical read: it validates *df*,
        computes every indicator for *profile*, and turns the latest readings
        into a list of ``(signal, weight)`` sub-signals plus their human reasons
        and the indicator snapshot. It stops short of aggregation so callers can
        fold in extra votes (e.g. sector overlays) *before* scoring — see the
        banking/FMCG signal modules, which append their overlay votes to this
        list and score the combined set.

        Per-indicator weights come from
        ``settings.TECHNICAL_SIGNAL_WEIGHTS``: RSI and Bollinger Bands are
        down-weighted because they read HOLD most of the time and would
        otherwise pin the aggregate at HOLD.

        Args:
            df: Historical OHLCV DataFrame with at least ``profile.min_bars``
                rows.
            profile: Timeframe profile; defaults to the short-term profile.

        Returns:
            ``(sub_signals, reasons, indicator_values)``.

        Raises:
            ValueError: If *df* is invalid or too short for the profile.
        """
        if profile is None:
            profile = default_timeframe_profile()

        if not validate_dataframe(df):
            raise ValueError(f"Invalid DataFrame supplied.")
        if len(df) < profile.min_bars:
            raise ValueError(
                f"DataFrame has only {len(df)} rows; at least {profile.min_bars} "
                f"required for the {profile.label} profile (SMA_{profile.sma_long})."
            )

        weights = settings.TECHNICAL_SIGNAL_WEIGHTS

        # ── Compute indicators ───────────────────────────────────────────────
        rsi = calculate_rsi(df, profile.rsi_period)
        sma_short = calculate_sma(df, profile.sma_short)
        sma_long = calculate_sma(df, profile.sma_long)
        ema_short = calculate_ema(df, profile.ema_short)
        ema_long = calculate_ema(df, profile.ema_long)
        macd_df = calculate_macd(
            df, profile.macd_fast, profile.macd_slow, profile.macd_signal
        )
        bb_df = calculate_bollinger_bands(df, profile.bb_period, std_dev=profile.bb_std)

        # ── Snapshot latest values ───────────────────────────────────────────
        last_close = float(df["close"].iloc[-1])
        last_rsi = float(rsi.iloc[-1]) if not rsi.empty else float("nan")
        last_sma_short = float(sma_short.iloc[-1]) if not sma_short.empty else float("nan")
        last_sma_long = float(sma_long.iloc[-1]) if not sma_long.empty else float("nan")
        last_ema_short = float(ema_short.iloc[-1]) if not ema_short.empty else float("nan")
        last_ema_long = float(ema_long.iloc[-1]) if not ema_long.empty else float("nan")
        last_macd_hist = float(macd_df["macd_histogram"].iloc[-1]) if not macd_df.empty else float("nan")
        last_macd = float(macd_df["macd"].iloc[-1]) if not macd_df.empty else float("nan")
        last_macd_sig = float(macd_df["macd_signal"].iloc[-1]) if not macd_df.empty else float("nan")
        last_bb_upper = float(bb_df["bb_upper"].iloc[-1]) if not bb_df.empty else float("nan")
        last_bb_lower = float(bb_df["bb_lower"].iloc[-1]) if not bb_df.empty else float("nan")
        last_bb_middle = float(bb_df["bb_middle"].iloc[-1]) if not bb_df.empty else float("nan")

        indicator_values = {
            f"RSI_{profile.rsi_period}": round(last_rsi, 2),
            f"SMA_{profile.sma_short}": round(last_sma_short, 2),
            f"SMA_{profile.sma_long}": round(last_sma_long, 2),
            f"EMA_{profile.ema_short}": round(last_ema_short, 2),
            f"EMA_{profile.ema_long}": round(last_ema_long, 2),
            "MACD": round(last_macd, 4),
            "MACD_Signal": round(last_macd_sig, 4),
            "MACD_Histogram": round(last_macd_hist, 4),
            "BB_Upper": round(last_bb_upper, 2),
            "BB_Middle": round(last_bb_middle, 2),
            "BB_Lower": round(last_bb_lower, 2),
            "Close": round(last_close, 2),
        }

        # ── Generate sub-signals ─────────────────────────────────────────────
        sub_signals: List[Tuple[str, float]] = []
        reasons: List[str] = []

        # RSI
        if not pd.isna(last_rsi):
            if last_rsi < profile.rsi_oversold:
                sub_signals.append(("BUY", weights["rsi"]))
                reasons.append(f"RSI oversold at {last_rsi:.1f} (< {profile.rsi_oversold:.0f})")
            elif last_rsi > profile.rsi_overbought:
                sub_signals.append(("SELL", weights["rsi"]))
                reasons.append(f"RSI overbought at {last_rsi:.1f} (> {profile.rsi_overbought:.0f})")
            else:
                sub_signals.append(("HOLD", weights["rsi"]))
                reasons.append(f"RSI neutral at {last_rsi:.1f}")

        # SMA crossover
        if not (pd.isna(last_sma_short) or pd.isna(last_sma_long)):
            if last_sma_short > last_sma_long:
                sub_signals.append(("BUY", weights["sma"]))
                reasons.append(
                    f"SMA{profile.sma_short} ({last_sma_short:.2f}) "
                    f"above SMA{profile.sma_long} ({last_sma_long:.2f})"
                )
            elif last_sma_short < last_sma_long:
                sub_signals.append(("SELL", weights["sma"]))
                reasons.append(
                    f"SMA{profile.sma_short} ({last_sma_short:.2f}) "
                    f"below SMA{profile.sma_long} ({last_sma_long:.2f})"
                )
            else:
                sub_signals.append(("HOLD", weights["sma"]))
                reasons.append("SMA crossover neutral")

        # EMA crossover
        if not (pd.isna(last_ema_short) or pd.isna(last_ema_long)):
            if last_ema_short > last_ema_long:
                sub_signals.append(("BUY", weights["ema"]))
                reasons.append(
                    f"EMA{profile.ema_short} ({last_ema_short:.2f}) "
                    f"above EMA{profile.ema_long} ({last_ema_long:.2f})"
                )
            elif last_ema_short < last_ema_long:
                sub_signals.append(("SELL", weights["ema"]))
                reasons.append(
                    f"EMA{profile.ema_short} ({last_ema_short:.2f}) "
                    f"below EMA{profile.ema_long} ({last_ema_long:.2f})"
                )
            else:
                sub_signals.append(("HOLD", weights["ema"]))
                reasons.append("EMA crossover neutral")

        # MACD histogram
        if not pd.isna(last_macd_hist):
            if last_macd_hist > 0:
                sub_signals.append(("BUY", weights["macd"]))
                reasons.append(f"MACD histogram positive ({last_macd_hist:.4f})")
            elif last_macd_hist < 0:
                sub_signals.append(("SELL", weights["macd"]))
                reasons.append(f"MACD histogram negative ({last_macd_hist:.4f})")
            else:
                sub_signals.append(("HOLD", weights["macd"]))
                reasons.append("MACD histogram at zero")

        # Bollinger Bands
        if not (pd.isna(last_bb_upper) or pd.isna(last_bb_lower)):
            if last_close < last_bb_lower:
                sub_signals.append(("BUY", weights["bollinger"]))
                reasons.append(
                    f"Price ({last_close:.2f}) below lower Bollinger Band ({last_bb_lower:.2f})"
                )
            elif last_close > last_bb_upper:
                sub_signals.append(("SELL", weights["bollinger"]))
                reasons.append(
                    f"Price ({last_close:.2f}) above upper Bollinger Band ({last_bb_upper:.2f})"
                )
            else:
                sub_signals.append(("HOLD", weights["bollinger"]))
                reasons.append("Price within Bollinger Bands")

        return sub_signals, reasons, indicator_values

    def generate(
        self,
        df: pd.DataFrame,
        ticker: str,
        profile: Optional[TimeframeProfile] = None,
    ) -> RecommendationResult:
        """Compute indicators and produce a recommendation for *ticker*.

        Aggregates the technical sub-signals from :meth:`build_signals` through
        ``SignalScorer`` using the profile's HOLD threshold. This is the pure
        technical path (no sector overlays); the banking/FMCG modules build on
        :meth:`build_signals` directly so they can fold overlay votes in before
        scoring.

        Args:
            df: Historical OHLCV DataFrame. Must have at least
                ``profile.min_bars`` rows so the long SMA is defined on the
                last row.
            ticker: Exchange-qualified symbol, e.g. ``"RELIANCE.NS"``.
            profile: Timeframe profile selecting indicator periods and
                thresholds. Defaults to the short-term profile, preserving
                the engine's historical single-horizon behaviour.

        Returns:
            A fully populated ``RecommendationResult`` tagged with the
            profile's timeframe label.

        Raises:
            ValueError: If *df* is invalid or too short for the profile.
        """
        if profile is None:
            profile = default_timeframe_profile()

        logger.info(
            "Generating %s recommendation for %s (%d rows)",
            profile.label,
            ticker,
            len(df),
        )

        sub_signals, reasons, indicator_values = self.build_signals(df, profile)

        if not sub_signals:
            logger.warning("No sub-signals generated for %s; defaulting to HOLD.", ticker)
            final_signal, confidence = "HOLD", 0.0
        else:
            final_signal, confidence = self._scorer.score_signals(
                sub_signals, hold_threshold=profile.hold_confidence
            )

        logger.info(
            "Recommendation for %s [%s]: %s (confidence=%.2f)",
            ticker,
            profile.label,
            final_signal,
            confidence,
        )

        return RecommendationResult(
            ticker=ticker,
            signal=final_signal,
            confidence=round(confidence, 4),
            reasons=reasons,
            indicator_values=indicator_values,
            generated_at=datetime.utcnow(),
            timeframe=profile.label,
        )
