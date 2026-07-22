"""Self-contained IT sector module (third sector).

Mirrors ``banking/`` and ``fmcg/`` as a **thin declaration** over the
sector-common core in :mod:`sectors`: it names its fundamentals record, its
metric specs + thresholds, its three macro overlays, and its data sources, then
lets ``sectors.signals`` do the composition. Gated by
``config.settings.IT_MODULE_ENABLED`` at the dispatch sites.
"""
