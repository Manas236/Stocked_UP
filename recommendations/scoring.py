"""Signal aggregation and scoring logic.

``SignalScorer`` takes a list of weighted sub-signals and produces a single
aggregated signal and confidence score using a weighted majority vote.

Scoring formula
---------------
Given a list of ``(signal, weight)`` tuples where signal is one of
``"BUY"``, ``"SELL"``, or ``"HOLD"``:

1. Sum weights for each signal direction::

       weighted_buy  = Σ weight  for all (signal, weight) where signal == "BUY"
       weighted_sell = Σ weight  for all (signal, weight) where signal == "SELL"
       total_weight  = Σ weight  for all (signal, weight)

2. Compute directional confidence::

       confidence = max(weighted_buy, weighted_sell) / total_weight

3. Apply HOLD threshold::

       if confidence < hold_threshold → final_signal = "HOLD"
       elif weighted_buy > weighted_sell → final_signal = "BUY"
       else → final_signal = "SELL"

HOLD sub-signals contribute to the denominator (total_weight) but not
to either directional bucket, which naturally dilutes confidence.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_HOLD_THRESHOLD: float = settings.RECOMMENDATION_THRESHOLDS["hold_confidence"]


class SignalScorer:
    """Aggregates weighted sub-signals into a single recommendation.

    The scorer is stateless; all logic lives in ``score_signals``.
    """

    def score_signals(
        self,
        signals: List[Tuple[str, float]],
        hold_threshold: Optional[float] = None,
    ) -> Tuple[str, float]:
        """Aggregate a list of weighted sub-signals.

        Args:
            signals: A list of ``(signal, weight)`` pairs where ``signal``
                is one of ``"BUY"``, ``"SELL"``, or ``"HOLD"`` and
                ``weight`` is a non-negative float representing the
                relative importance of that sub-signal.
            hold_threshold: Minimum directional confidence required to leave
                the HOLD zone. When ``None``, falls back to the global
                ``RECOMMENDATION_THRESHOLDS["hold_confidence"]``. Each
                timeframe profile passes its own value so longer horizons can
                demand stronger consensus.

        Returns:
            A tuple ``(final_signal, confidence)`` where ``final_signal``
            is one of ``"BUY"``, ``"SELL"``, ``"HOLD"`` and ``confidence``
            is a float in [0.0, 1.0].

        Raises:
            ValueError: If *signals* is empty or contains an unknown signal
                label.
        """
        threshold = _HOLD_THRESHOLD if hold_threshold is None else hold_threshold

        if not signals:
            raise ValueError("signals list must not be empty.")

        valid_labels = {"BUY", "SELL", "HOLD"}
        for label, weight in signals:
            if label not in valid_labels:
                raise ValueError(
                    f"Unknown signal label '{label}'. Must be one of {valid_labels}."
                )
            if weight < 0:
                raise ValueError(f"Signal weight must be non-negative, got {weight}.")

        total_weight = sum(w for _, w in signals)
        if total_weight == 0:
            logger.warning("All signal weights are zero; defaulting to HOLD.")
            return ("HOLD", 0.0)

        weighted_buy = sum(w for s, w in signals if s == "BUY")
        weighted_sell = sum(w for s, w in signals if s == "SELL")

        confidence = max(weighted_buy, weighted_sell) / total_weight

        logger.debug(
            "Scoring: buy=%.3f sell=%.3f total=%.3f confidence=%.3f",
            weighted_buy,
            weighted_sell,
            total_weight,
            confidence,
        )

        if confidence < threshold:
            return ("HOLD", confidence)

        final_signal = "BUY" if weighted_buy >= weighted_sell else "SELL"
        return (final_signal, confidence)
