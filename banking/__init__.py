"""Self-contained banking module for the stock dashboard.

This package adds banking-specific signal overlays and a banking detail view
*without* touching the existing engine or any other-sector view. The only edits
to existing code are the flag-gated dispatch branches that route banking
instruments here (added in a later step).

Public surface (kept small so the dispatch sites import exactly what they need):

* :data:`BANKING_MODULE_ENABLED` — the master on/off flag (re-exported from
  :mod:`config.settings`).
* :func:`is_banking_symbol` — the routing rule (symbol ∈ fundamentals cache).
* :func:`bare_symbol` — ticker → cache-symbol helper.

``banking.signals`` (signal overlays) and ``banking.visuals`` (detail panels)
are added in subsequent steps and will be re-exported here when present.
"""

from __future__ import annotations

from config.settings import BANKING_MODULE_ENABLED
from banking.routing import bare_symbol, is_banking_symbol

__all__ = [
    "BANKING_MODULE_ENABLED",
    "is_banking_symbol",
    "bare_symbol",
]
