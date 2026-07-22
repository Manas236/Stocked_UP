"""Recommendations package — re-exports engine and result type."""

from recommendations.base_engine import RecommendationResult
from recommendations.plain_language import (
    plain_language_consensus,
    plain_language_summary,
)
from recommendations.technical_engine import TechnicalEngine

__all__ = [
    "TechnicalEngine",
    "RecommendationResult",
    "plain_language_summary",
    "plain_language_consensus",
]
