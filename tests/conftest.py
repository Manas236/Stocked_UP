"""Shared pytest setup.

Disables the instrument-master network download for the whole suite so tests
stay fast and fully offline. Tests that need a universe inject one explicitly
via ``instrument_master.set_records_for_testing``.
"""

from __future__ import annotations

import os

import pytest

os.environ["UPSTOX_INSTRUMENTS_DISABLE"] = "1"

# Force an empty Upstox token for the whole suite. Importing ``app`` runs
# ``main()`` at module scope; with a real token that would fire live API calls
# for the watchlist. Empty => ``main()`` returns at the no-token guard, so the
# suite stays fully offline. Tests that exercise providers pass explicit tokens.
os.environ["UPSTOX_ANALYTICS_TOKEN"] = ""


@pytest.fixture(autouse=True)
def _offline_banking_sources(monkeypatch: pytest.MonkeyPatch):
    """Degrade the live NSE/RBI banking fetchers to skips for the whole suite.

    These sources hit real public APIs at runtime; in tests they must behave
    like the no-network case (a recorded skip). Tests exercising the
    overlay/panel success paths inject ``SourceResult`` envelopes directly.
    Patched in both ``banking.data_sources`` and ``banking.signals`` (the
    latter binds the names at import).
    """
    from banking.data_sources import SourceResult

    def _skip(name: str):
        def _fetch(*args, **kwargs) -> SourceResult:
            return SourceResult(name=name, ok=False, reason="offline test stub")

        return _fetch

    for module in ("banking.data_sources", "banking.signals"):
        for func, source_name in (
            ("fetch_fii_dii_flows", "FII/DII net flows"),
            ("fetch_banknifty_pcr", "Bank Nifty F&O PCR"),
            ("fetch_gsec_10y_yield", "10Y G-Sec yield"),
            ("fetch_policy_rates", "RBI policy rates (repo/CRR)"),
        ):
            monkeypatch.setattr(f"{module}.{func}", _skip(source_name), raising=False)
