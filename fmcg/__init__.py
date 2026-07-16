"""Self-contained FMCG module for the stock dashboard.

This package adds FMCG-specific signal overlays and an FMCG detail view
*without* touching the existing engine or any other-sector view, mirroring the
``banking/`` package one-for-one. The only edits to existing code are the
flag-gated dispatch branches that route FMCG instruments here.

Market-wide plumbing (the ``SourceResult`` envelope, the FII/DII fetcher and
its history, ``bare_symbol``) is reused from the banking package rather than
copied; when a third sector module appears these belong in a sector-common
module.

Public surface (kept small so the dispatch sites import exactly what they need):

* :data:`FMCG_MODULE_ENABLED` — the master on/off flag (re-exported from
  :mod:`config.settings`).
* :func:`is_fmcg_symbol` — the routing rule (symbol ∈ fundamentals cache).
* :func:`bare_symbol` — ticker → cache-symbol helper.
"""

from __future__ import annotations

from config.settings import FMCG_MODULE_ENABLED
from fmcg.routing import bare_symbol, is_fmcg_symbol

__all__ = [
    "FMCG_MODULE_ENABLED",
    "is_fmcg_symbol",
    "bare_symbol",
]
