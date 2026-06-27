"""Tests for provider normalisation and Upstox-only diagnostic fetching.

This build runs Upstox-only (no Yahoo Finance fallback). These tests cover:

* Shared OHLCV normalisation (schema, sorting, tz, NaN, de-dup).
* The Upstox provider honours the requested interval (the original bug) and
  maps it to the correct V3 ``unit/multiplier``.
* ``fetch_with_metadata`` captures the endpoint, params, status, raw candle
  count, and any error **without raising** — the diagnostic backbone.
* ``fetch_historical`` (the contract wrapper) raises on failure.
* The engine is deterministic for identical frames (provider-agnostic).

All tests are offline; HTTP is monkeypatched.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import pytest

from config.settings import get_timeframe_profile, settings
from data.base_provider import BaseDataProvider
from data.upstox_provider import UpstoxFetchResult, UpstoxProvider
from recommendations.technical_engine import TechnicalEngine


# ── Helpers ─────────────────────────────────────────────────────────────────


def _make_df(n: int, *, tz: Optional[str] = None, freq: str = "D",
             shuffle: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed=11)
    close = 500.0 + np.cumsum(rng.normal(0.4, 7, n))
    idx = pd.date_range("2023-01-01", periods=n, freq=freq, tz=tz)
    df = pd.DataFrame(
        {
            "open": close + rng.normal(0, 3, n),
            "high": close + rng.uniform(2, 10, n),
            "low": close - rng.uniform(2, 10, n),
            "close": close,
            "volume": rng.integers(50_000, 500_000, n).astype(float),
        },
        index=idx,
    )
    if shuffle:
        df = df.sample(frac=1.0, random_state=3)
    return df


class _FakeResponse:
    def __init__(self, candles: Optional[list] = None, status_code: int = 200,
                 text: str = "") -> None:
        self._candles = candles if candles is not None else []
        self.status_code = status_code
        self.text = text

    def json(self) -> dict:
        return {"data": {"candles": self._candles}}


def _daily_candles(n: int) -> list:
    base = pd.Timestamp("2024-01-01T00:00:00+05:30")
    out = []
    for i in range(n):
        ts = (base + pd.Timedelta(days=i)).isoformat()
        out.append([ts, 100 + i, 105 + i, 95 + i, 102 + i, 1000 * (i + 1), 0])
    return out


def _patch_get(monkeypatch, *, candles=None, status_code=200, text="", raise_exc=None):
    import data.upstox_provider as up

    captured = {}

    def fake_get(url, headers=None, timeout=None, params=None):  # noqa: ANN001
        captured["url"] = url
        captured["headers"] = headers
        if raise_exc is not None:
            raise raise_exc
        return _FakeResponse(candles=candles, status_code=status_code, text=text)

    monkeypatch.setattr(up.requests, "get", fake_get)
    return captured


# ── normalize_ohlcv ─────────────────────────────────────────────────────────


def test_normalize_makes_index_tz_naive_and_sorted() -> None:
    df = _make_df(20, tz="Asia/Kolkata", shuffle=True)
    out = BaseDataProvider.normalize_ohlcv(df)
    assert out.index.tz is None
    assert out.index.is_monotonic_increasing


def test_normalize_enforces_column_order() -> None:
    df = _make_df(10)[["volume", "close", "open", "high", "low"]]
    out = BaseDataProvider.normalize_ohlcv(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]


def test_normalize_drops_nan_ohlc_rows() -> None:
    df = _make_df(10)
    df.iloc[3, df.columns.get_loc("close")] = np.nan
    out = BaseDataProvider.normalize_ohlcv(df)
    assert len(out) == 9
    assert not out["close"].isna().any()


def test_normalize_dedupes_index() -> None:
    df = _make_df(10)
    dup = pd.concat([df, df.iloc[[5]]])
    out = BaseDataProvider.normalize_ohlcv(dup)
    assert out.index.is_unique


# ── Upstox interval mapping (the original bug) ──────────────────────────────


@pytest.mark.parametrize(
    "interval,unit,mult",
    [
        ("30m", "minutes", 30),
        ("1d", "days", 1),
        ("1wk", "weeks", 1),
        ("1mo", "months", 1),
    ],
)
def test_upstox_honours_interval(monkeypatch, interval, unit, mult) -> None:
    captured = _patch_get(monkeypatch, candles=_daily_candles(3))
    provider = UpstoxProvider(api_token="dummy-token")

    res = provider.fetch_with_metadata("RELIANCE.NS", "6mo", interval)

    assert f"/{unit}/{mult}/" in captured["url"]
    assert res.unit == unit
    assert res.multiplier == mult


def test_all_profile_intervals_are_mappable_for_upstox() -> None:
    """Every profile interval must have an Upstox mapping (no silent daily)."""
    for profile in settings.TIMEFRAME_PROFILES:
        assert profile.interval in settings.UPSTOX_INTERVAL_MAP, (
            f"{profile.label} interval {profile.interval} missing from "
            "UPSTOX_INTERVAL_MAP — Upstox would silently substitute daily bars."
        )


# ── fetch_with_metadata: success path + diagnostics ─────────────────────────


def test_metadata_success_populates_diagnostics(monkeypatch) -> None:
    _patch_get(monkeypatch, candles=_daily_candles(40))
    provider = UpstoxProvider(api_token="dummy-token")

    res = provider.fetch_with_metadata("RELIANCE.NS", "6mo", "1d")

    assert res.ok
    assert res.http_status == 200
    assert res.raw_candle_count == 40
    assert res.candle_count == 40
    assert res.error is None
    assert res.first_date is not None and res.last_date is not None
    assert res.first_date < res.last_date
    assert res.detected_interval == "~1d"
    assert res.endpoint_url and "RELIANCE" not in res.endpoint_url  # uses instrument key
    params = res.request_params()
    assert params["unit"] == "days" and params["multiplier"] == 1
    assert params["from_date"] and params["to_date"]


def test_metadata_detects_weekly_interval(monkeypatch) -> None:
    base = pd.Timestamp("2024-01-01T00:00:00+05:30")
    weekly = [
        [(base + pd.Timedelta(weeks=i)).isoformat(), 100, 105, 95, 102, 1000, 0]
        for i in range(12)
    ]
    _patch_get(monkeypatch, candles=weekly)
    provider = UpstoxProvider(api_token="dummy-token")

    res = provider.fetch_with_metadata("RELIANCE.NS", "2y", "1wk")
    assert res.detected_interval == "~1wk"


# ── fetch_with_metadata: failures captured without raising ──────────────────


def test_metadata_non_200_records_error(monkeypatch) -> None:
    _patch_get(monkeypatch, status_code=401, text="unauthorized")
    provider = UpstoxProvider(api_token="dummy-token")

    res = provider.fetch_with_metadata("RELIANCE.NS", "6mo", "1d")

    assert not res.ok
    assert res.http_status == 401
    assert "401" in (res.error or "")
    assert res.endpoint_url is not None  # request was attempted


def test_metadata_empty_candles_records_error(monkeypatch) -> None:
    _patch_get(monkeypatch, candles=[])
    provider = UpstoxProvider(api_token="dummy-token")

    res = provider.fetch_with_metadata("RELIANCE.NS", "1mo", "30m")

    assert not res.ok
    assert res.raw_candle_count == 0
    assert "0 candles" in (res.error or "")


def test_metadata_unmapped_instrument_records_error(monkeypatch) -> None:
    _patch_get(monkeypatch, candles=_daily_candles(5))
    provider = UpstoxProvider(api_token="dummy-token")

    res = provider.fetch_with_metadata("NOTREAL.NS", "6mo", "1d")

    assert not res.ok
    assert res.endpoint_url is None  # never made the request
    assert "NOTREAL.NS" in (res.error or "")


def test_metadata_connection_error_records_error(monkeypatch) -> None:
    import data.upstox_provider as up

    _patch_get(monkeypatch, raise_exc=up.requests.exceptions.ConnectionError("boom"))
    provider = UpstoxProvider(api_token="dummy-token")

    res = provider.fetch_with_metadata("RELIANCE.NS", "6mo", "1d")

    assert not res.ok
    assert "Connection error" in (res.error or "")


# ── fetch_historical wrapper raises on failure ──────────────────────────────


def test_fetch_historical_raises_on_failure(monkeypatch) -> None:
    _patch_get(monkeypatch, status_code=500, text="server error")
    provider = UpstoxProvider(api_token="dummy-token")

    with pytest.raises(RuntimeError):
        provider.fetch_historical("RELIANCE.NS", "6mo", "1d")


def test_fetch_historical_returns_df_on_success(monkeypatch) -> None:
    _patch_get(monkeypatch, candles=_daily_candles(30))
    provider = UpstoxProvider(api_token="dummy-token")

    df = provider.fetch_historical("RELIANCE.NS", "6mo", "1d")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.tz is None


# ── Engine determinism (provider-agnostic) ──────────────────────────────────


def test_engine_is_deterministic_for_identical_frames() -> None:
    profile = get_timeframe_profile("short")
    df = _make_df(150)
    engine = TechnicalEngine()

    r1 = engine.generate(df.copy(), "X.NS", profile)
    r2 = engine.generate(df.copy(), "X.NS", profile)

    assert r1.signal == r2.signal
    assert r1.confidence == pytest.approx(r2.confidence)


# ── UpstoxFetchResult helpers on synthetic frames ───────────────────────────


def test_fetch_result_counts_and_dates() -> None:
    df = _make_df(12)
    res = UpstoxFetchResult(
        ticker="X.NS", period="6mo", requested_interval="1d", df=df
    )
    assert res.ok
    assert res.candle_count == 12
    assert res.first_date == df.index[0]
    assert res.last_date == df.index[-1]
