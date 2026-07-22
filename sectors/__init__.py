"""Sector-common core shared by every sector module (banking/, fmcg/, it/...).

This package holds the sector-agnostic machinery that used to live inside
``banking/`` and was imported from there by ``fmcg/`` — the standard
:class:`~sectors.data_sources.SourceResult` envelope and its graceful-degradation
helpers, the CSV fundamentals store, the market-wide FII/DII fetcher, the generic
signal-overlay pipeline, and the generic detail-view panel builders.

A concrete sector module is now a **thin declaration**: it names its index, its
fundamentals dataclass + metric specs, and its sector-specific macro overlays,
then delegates the heavy lifting here. Banking is no longer the de-facto base
(the lopsided dependency that motivated this extraction at the third sector).
"""
