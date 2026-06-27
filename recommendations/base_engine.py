"""Abstract base class for recommendation engines and shared result type.

``RecommendationResult`` is the single data contract shared by every engine
implementation and every UI component. Import it from here or from the
``recommendations`` package root.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List

import pandas as pd


@dataclass
class RecommendationResult:
    """Structured output from any recommendation engine.

    Attributes:
        ticker: The ticker symbol for which the recommendation was generated.
        signal: One of ``"BUY"``, ``"SELL"``, or ``"HOLD"``.
        confidence: Numeric confidence in the signal, in the range [0.0, 1.0].
        reasons: Human-readable list of contributing factors, e.g.
            ``["RSI oversold at 28.4", "SMA crossover bullish"]``.
        indicator_values: Raw snapshot of the indicator readings used, keyed
            by indicator name, e.g. ``{"RSI_14": 28.4, "SMA_20": 2341.5}``.
        generated_at: UTC timestamp at which the result was produced.
        timeframe: Human-readable analysis horizon this result belongs to,
            e.g. ``"Intraday"``, ``"Short term"``, ``"Long term"``. Empty
            string when the result is not horizon-specific.
    """

    ticker: str
    signal: str
    confidence: float
    reasons: List[str] = field(default_factory=list)
    indicator_values: Dict[str, float] = field(default_factory=dict)
    generated_at: datetime = field(default_factory=datetime.utcnow)
    timeframe: str = ""

    def __post_init__(self) -> None:
        if self.signal not in {"BUY", "SELL", "HOLD"}:
            raise ValueError(
                f"signal must be one of 'BUY', 'SELL', 'HOLD'; got '{self.signal}'"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0.0, 1.0]; got {self.confidence}"
            )


class BaseRecommendationEngine(ABC):
    """Interface contract for all recommendation engines.

    Subclasses receive a populated OHLCV DataFrame and must return a fully
    populated ``RecommendationResult``. All computation (indicator
    calculation, scoring) happens inside ``generate``; callers only deal
    with the result.
    """

    @abstractmethod
    def generate(self, df: pd.DataFrame, ticker: str) -> RecommendationResult:
        """Analyse *df* and produce a recommendation for *ticker*.

        Args:
            df: Historical OHLCV DataFrame with a ``DatetimeIndex`` and
                lowercase columns ``open``, ``high``, ``low``, ``close``,
                ``volume``. Must contain enough bars for the longest
                indicator look-back period.
            ticker: Exchange-qualified symbol identifying the instrument.

        Returns:
            A fully populated ``RecommendationResult``.

        Raises:
            ValueError: If *df* is unsuitable for analysis (too short, bad
                columns, etc.).
            RuntimeError: For unexpected computation errors.
        """
