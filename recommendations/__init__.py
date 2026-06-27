"""Recommendations package — re-exports engine and result type."""

from recommendations.base_engine import RecommendationResult
from recommendations.technical_engine import TechnicalEngine

__all__ = ["TechnicalEngine", "RecommendationResult"]
