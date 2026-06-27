# Stock Recommendation Dashboard

## 1. Project Overview

A modular, production-minded stock recommendation dashboard built with **Streamlit** and powered by technical analysis on historical NSE market data. This build runs in **Upstox-only diagnostic mode** (no Yahoo Finance fallback — see [§4.2](#42-upstox-only-diagnostic-mode-no-fallback)).

**What it does today:**
- Fetches historical OHLCV data for NSE-listed stocks from **Upstox** (V3 historical-candle API), honouring the requested interval per timeframe.
- Computes RSI, SMA, EMA, MACD, Bollinger Bands, ATR, and Stochastic indicators.
- Produces **three independent BUY / SELL / HOLD recommendations** — one each for the **Intraday**, **Short term**, and **Long term** horizons — each with its own confidence score. See [§4.1 Timeframe profiles](#41-timeframe-profiles).
- Surfaces full per-timeframe fetch diagnostics (endpoint, params, candle counts, date range, errors) so you can verify Upstox returns the expected history.
- Renders interactive Plotly charts (candlestick + overlays, RSI, MACD, Volume) in a dark-themed Streamlit UI for the selected horizon.

**What it does NOT do yet (see Roadmap):**
- Live real-time data streaming from a broker.
- Fundamental analysis (P/E, earnings, balance-sheet metrics).
- News/sentiment analysis.
- AI/LLM-based recommendations.
- Portfolio tracking and P&L accounting.
- Price and signal alerting.

---

## 2. Architecture

```
stock-dashboard/
├── app.py                        Entry point — orchestrates sidebar → fetch → engine → render
├── config/
│   └── settings.py               Single source of truth for all constants and env-overrides
├── data/
│   ├── base_provider.py          ABC + shared normalize_ohlcv() every provider funnels through
│   ├── upstox_provider.py        Upstox V3/V2 implementation + fetch_with_metadata() diagnostics
│   └── yfinance_provider.py      Yahoo Finance implementation (not used in Upstox-only mode)
├── indicators/
│   ├── trend.py                  SMA, EMA, MACD
│   ├── momentum.py               RSI, Stochastic
│   └── volatility.py             Bollinger Bands, ATR
├── recommendations/
│   ├── base_engine.py            ABC + RecommendationResult dataclass
│   ├── scoring.py                Weighted majority-vote signal aggregator
│   └── technical_engine.py       TechnicalEngine — wires indicators → scorer → result
├── ui/
│   ├── charts.py                 Pure Plotly figure builders (no Streamlit calls)
│   ├── components.py             Streamlit-rendering helpers (cards, tables, banners)
│   └── sidebar.py                Sidebar controls → returns config dict
└── tests/
    ├── test_indicators.py        Synthetic-data tests for every indicator function
    └── test_recommendations.py   Tests for TechnicalEngine and SignalScorer
```

---

## 3. Quickstart

```bash
# 1. Clone the repository
git clone <repo-url>
cd stock-dashboard

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure environment
cp .env.example .env
# Edit .env with your values

# 5. Run the dashboard
streamlit run app.py
```

The dashboard opens at `http://localhost:8501` in your browser.

---

## 4. Configuration

All runtime configuration lives in `config/settings.py` and can be overridden with environment variables placed in a `.env` file (see `.env.example`).

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Python logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `UPSTOX_ANALYTICS_TOKEN` | *(empty)* | Upstox broker API token. Only needed when the Upstox provider is implemented. |

All other constants (ticker list, indicator periods, thresholds) are edited directly in `config/settings.py`.

### 4.1 Timeframe profiles

The dashboard evaluates every instrument across three horizons. Each is a
`TimeframeProfile` in `config/settings.py` (`TIMEFRAME_PROFILES`) that fully
specifies the data window, bar interval, indicator look-back periods, and the
consensus strength (`hold_confidence`) required before the aggregate leaves the
HOLD zone. Longer horizons use longer look-backs and demand stronger consensus,
so they flip far less often than the intraday read.

| Profile | Data fetched | RSI | SMA | EMA | MACD | HOLD cutoff |
|---|---|---|---|---|---|---|
| **Intraday** | 1mo of 30-min bars | 9 | 10 / 30 | 9 / 21 | 6 / 13 / 5 | 0.60 |
| **Short term** | 6mo of daily bars | 14 | 20 / 50 | 12 / 26 | 12 / 26 / 9 | 0.55 |
| **Long term** | 2y of weekly bars | 14 | 10 / 40 | 12 / 26 | 12 / 26 / 9 | 0.60 |

To tune a horizon, edit the matching `TimeframeProfile` — no code changes are
required. The engine reads every period and threshold from the profile. The
sidebar's **Chart timeframe** control only chooses which horizon's data series
feeds the charts; all three recommendation cards always render.

### 4.2 Upstox-only diagnostic mode (no fallback)

This build fetches **every timeframe from Upstox only**. There is no Yahoo
Finance fallback: if Upstox cannot serve a timeframe, the failure is shown in
the UI rather than masked by silently switching providers. The objective is to
diagnose whether Upstox returns the expected historical data for each horizon.

**Correct interval per timeframe.** Each profile defines a single `interval`
(e.g. `1wk` for Long term). The Upstox provider maps it to the correct V3
`unit/multiplier` (`1wk → weeks/1`, `30m → minutes/30`, `1d → days/1`,
`1mo → months/1`) via `UPSTOX_INTERVAL_MAP`. Previously Upstox ignored the
interval and always returned daily candles, which made the Long-term and
Intraday horizons wrong — that bug is fixed.

**Per-timeframe diagnostics.** Every card shows the provider used, the interval
requested vs the interval actually returned (inferred from candle spacing), the
candle count (normalised, raw, and an approximate expected count), and the
first/last candle dates. When data is insufficient the card shows
**bars received vs minimum required** instead of falling back.

**Debug panel.** Toggle *Diagnostics → Show debug panel* in the sidebar to see,
per timeframe: the exact endpoint URL called, the request parameters
(`instrument_key`, `unit`, `multiplier`, `from_date`, `to_date`), the raw
response metadata (HTTP status, raw candle count, detected interval), and any
error message. `UpstoxProvider.fetch_with_metadata()` returns all of this in an
`UpstoxFetchResult` and never raises.

> **Upstox limitations to watch while diagnosing:**
> - **Intraday history.** Your Upstox plan/endpoint may serve less `30m` history
>   than the Intraday profile needs; the card will show *bars received < minimum
>   required* rather than falling back.
> - **Instrument coverage.** Only tickers mapped in `UPSTOX_INSTRUMENT_KEYS` can
>   be fetched; others show an instrument-resolution error.
> - **Unadjusted prices.** Upstox returns raw (unadjusted) prices, so indicator
>   readings won't match adjusted sources around corporate-action dates.

---

## 5. Adding a New Data Provider

1. **Create your provider file** in `data/`, e.g. `data/zerodha_provider.py`.

2. **Subclass `BaseDataProvider`** from `data/base_provider.py`:

   ```python
   from data.base_provider import BaseDataProvider

   class ZerodhaProvider(BaseDataProvider):
       def fetch_historical(self, ticker, period, interval):
           # Call Zerodha Kite API here
           # Return pd.DataFrame with DatetimeIndex and lowercase OHLCV columns
           ...

       def fetch_live_quote(self, ticker):
           # Return dict: ticker, ltp, open, high, low, volume, market_cap
           ...

       def get_provider_name(self):
           return "Zerodha"
   ```

3. **Register the provider** in `data/__init__.py`:

   ```python
   from data.zerodha_provider import ZerodhaProvider
   __all__ = ["YFinanceProvider", "UpstoxProvider", "ZerodhaProvider"]
   ```

4. **Wire it into `app.py`**: replace `YFinanceProvider()` with `ZerodhaProvider()`, or add a sidebar selector to let users switch providers.

5. **Add any new environment variables** to `.env.example` and read them in `config/settings.py`.

---

## 6. Adding a New Indicator

1. **Choose the right module** in `indicators/` — `trend.py`, `momentum.py`, or `volatility.py` — or create a new one.

2. **Write the function** following the existing pattern:

   ```python
   def calculate_my_indicator(df: pd.DataFrame, period: int) -> pd.Series:
       """Docstring here."""
       if not validate_dataframe(df):
           raise ValueError("Invalid DataFrame.")
       return ta.some_function(df["close"], length=period)
   ```

3. **Re-export** from `indicators/__init__.py`:

   ```python
   from indicators.my_module import calculate_my_indicator
   ```

4. **Add tests** to `tests/test_indicators.py` using the `ohlcv_df` fixture.

5. **Use the indicator** in `recommendations/technical_engine.py` inside `generate()`, then add a sub-signal rule and a reason string.

---

## 7. Adding a New Recommendation Engine

1. **Create `recommendations/my_engine.py`** and subclass `BaseRecommendationEngine`:

   ```python
   from recommendations.base_engine import BaseRecommendationEngine, RecommendationResult

   class FundamentalEngine(BaseRecommendationEngine):
       def generate(self, df, ticker):
           # Your logic here
           return RecommendationResult(
               ticker=ticker,
               signal="BUY",
               confidence=0.75,
               reasons=["P/E below sector average"],
               indicator_values={"PE_ratio": 12.3},
           )
   ```

2. **Re-export** from `recommendations/__init__.py`.

3. **Instantiate** the engine in `app.py` (or add a sidebar selector) and pass its `result` to the UI components — they only depend on `RecommendationResult`, which is engine-agnostic.

---

## 8. Upstox Live Data Integration

`data/upstox_provider.py` is a working implementation against the Upstox V3
historical-candle and V2 market-quote REST endpoints (Bearer Analytics Token).
It:
- Subclasses `BaseDataProvider` and satisfies the interface contract.
- Reads `UPSTOX_ANALYTICS_TOKEN` from the environment.
- Maps the requested interval to the correct V3 `unit/multiplier` via
  `settings.UPSTOX_INTERVAL_MAP` and the date range via `settings.PERIOD_TO_DAYS`.
- Normalises its output through `BaseDataProvider.normalize_ohlcv`.

To use it:
1. Set `UPSTOX_ANALYTICS_TOKEN` in your `.env`.
2. Map any tickers you need in `UPSTOX_INSTRUMENT_KEYS` (`config/settings.py`).
3. Run the app. This build is Upstox-only — every timeframe is fetched from
   Upstox with no fallback. Use the per-timeframe debug panel (sidebar →
   Diagnostics) to inspect the exact request/response for each horizon.

---

## 9. Roadmap

- **Fundamental analysis** — P/E ratio, earnings growth, debt ratios via financial data APIs.
- **News / sentiment analysis** — integrate a news API and run NLP sentiment scoring.
- **AI recommendations** — LLM-powered narrative explanations on top of the scored signals.
- **Portfolio tracking** — record trades, compute P&L, plot equity curves.
- **Alerts** — email/SMS/webhook notifications when a ticker crosses a signal threshold.
- **Multi-ticker screener** — batch-scan a watchlist and surface the top opportunities.
- **Upstox live data** — complete the `UpstoxProvider` stub for real-time quotes and intraday bars.

---

## 10. Running Tests

```bash
pytest tests/ -v
```

All tests use synthetic OHLCV data — no network access is required. The suite covers every indicator function and the full `TechnicalEngine` / `SignalScorer` logic, including edge cases.
