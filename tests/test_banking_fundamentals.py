"""Tests for the multi-quarter fundamentals layer (banking/data_sources.py).

Covers the Step-3.5 history additions against a temporary CSV:

* ``load_fundamentals`` picks the latest row per symbol by as-of date,
  regardless of verified status (the degraded single-row view).
* ``load_fundamentals_history`` returns verified rows only, sorted ascending,
  excluding unverified/seed quarters.
* ``banking_universe`` still includes every symbol on file.
* ``get_fundamentals`` exposes the verified history (or degrades with a reason).
* ``fundamentals_mode`` classifies trend / level / level-gap correctly.
"""

from __future__ import annotations

import pytest

import banking.data_sources as ds
from banking.data_sources import (
    BankFundamentals,
    banking_universe,
    fundamentals_mode,
    get_fundamentals,
    load_fundamentals,
    load_fundamentals_history,
)

_COLS = [
    "symbol", "as_of_date", "nim_pct", "casa_ratio_pct", "deposit_growth_yoy_pct",
    "credit_growth_yoy_pct", "gnpa_pct", "nnpa_pct", "slippage_rate_pct", "pcr_pct",
    "roa_pct", "roe_pct", "car_pct", "cet1_pct", "cost_to_income_pct",
    "repo_linked_loan_share_pct", "verified",
]


def _row(**values) -> str:
    return ",".join(str(values.get(col, "")) for col in _COLS)


# HDFCBANK: 2 verified quarters between two unverified ones (incl. the newest).
# TESTBANK: a single verified quarter.
_CSV = "\n".join([
    "# temp fixture",
    ",".join(_COLS),
    _row(symbol="HDFCBANK", as_of_date="2024-09-30", gnpa_pct=3.0, verified="false"),
    _row(symbol="HDFCBANK", as_of_date="2024-12-31", gnpa_pct=3.2, verified="true"),
    _row(symbol="HDFCBANK", as_of_date="2025-03-31", gnpa_pct=3.4, verified="true"),
    _row(symbol="HDFCBANK", as_of_date="2025-06-30", gnpa_pct=3.5, verified="false"),
    _row(symbol="TESTBANK", as_of_date="2025-03-31", gnpa_pct=2.0, verified="true"),
    "",
])


@pytest.fixture()
def temp_cache(tmp_path):
    """Point the loader at a temp CSV; restore + reload the real one on teardown."""
    real_path = ds.FUNDAMENTALS_PATH
    csv_path = tmp_path / "fundamentals_cache.csv"
    csv_path.write_text(_CSV, encoding="utf-8")
    ds.FUNDAMENTALS_PATH = csv_path
    ds._load_all_rows(force_reload=True)
    try:
        yield
    finally:
        ds.FUNDAMENTALS_PATH = real_path
        ds._load_all_rows(force_reload=True)


def _rec(as_of: str, *, verified: bool = True) -> BankFundamentals:
    """Minimal BankFundamentals for fundamentals_mode tests."""
    return BankFundamentals(
        symbol="X", as_of_date=as_of, verified=verified,
        nim_pct=None, casa_ratio_pct=None, deposit_growth_yoy_pct=None,
        credit_growth_yoy_pct=None, gnpa_pct=3.0, nnpa_pct=None, slippage_rate_pct=None,
        pcr_pct=None, roa_pct=None, roe_pct=None, car_pct=None, cet1_pct=None,
        cost_to_income_pct=None, repo_linked_loan_share_pct=None,
    )


# ── Loaders ──────────────────────────────────────────────────────────────────

def test_load_fundamentals_picks_latest_any_verified(temp_cache) -> None:
    latest = load_fundamentals()
    assert set(latest) == {"HDFCBANK", "TESTBANK"}
    # Newest HDFCBANK row is the unverified 2025-06-30 one — still the latest.
    assert latest["HDFCBANK"].as_of_date == "2025-06-30"
    assert latest["HDFCBANK"].verified is False


def test_history_is_verified_only_and_sorted(temp_cache) -> None:
    history = load_fundamentals_history()
    hdfc = history["HDFCBANK"]
    assert [r.as_of_date for r in hdfc] == ["2024-12-31", "2025-03-31"]  # unverified excluded, ascending
    assert all(r.verified for r in hdfc)
    assert [r.as_of_date for r in history["TESTBANK"]] == ["2025-03-31"]


def test_banking_universe_includes_all_symbols(temp_cache) -> None:
    assert banking_universe() == frozenset({"HDFCBANK", "TESTBANK"})


def test_get_fundamentals_exposes_verified_history(temp_cache) -> None:
    res = get_fundamentals("HDFCBANK")
    assert res.ok is True
    assert [r.as_of_date for r in res.data] == ["2024-12-31", "2025-03-31"]
    assert res.as_of == "2025-03-31"  # latest VERIFIED quarter

    assert get_fundamentals("UNKNOWN").ok is False


def test_get_fundamentals_degrades_when_no_verified(temp_cache, tmp_path) -> None:
    # A symbol present but entirely unverified degrades with a reason.
    csv_path = tmp_path / "only_unverified.csv"
    csv_path.write_text(
        "\n".join([",".join(_COLS), _row(symbol="ONLYSEED", as_of_date="2025-03-31", verified="false"), ""]),
        encoding="utf-8",
    )
    ds.FUNDAMENTALS_PATH = csv_path
    ds._load_all_rows(force_reload=True)
    res = get_fundamentals("ONLYSEED")
    assert res.ok is False and res.data is None
    assert "verified" in (res.reason or "").lower()


# ── fundamentals_mode ────────────────────────────────────────────────────────

def test_mode_trend_for_close_quarters() -> None:
    mode, note = fundamentals_mode([_rec("2024-12-31"), _rec("2025-03-31")])
    assert mode == "trend" and "trend" in note


def test_mode_level_gap_for_distant_quarters() -> None:
    mode, note = fundamentals_mode([_rec("2023-03-31"), _rec("2025-03-31")])
    assert mode == "level_gap" and "history gap" in note


def test_mode_level_for_single_quarter() -> None:
    mode, note = fundamentals_mode([_rec("2025-03-31")])
    assert mode == "level" and "trend needs >=2" in note
