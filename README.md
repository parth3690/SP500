# S&P 500 Alpha Analyzer

A local full-stack market research app for finding, ranking, and reviewing equity alpha candidates. The app combines S&P 500 dashboards, alpha scoring, institutional-style trade gates, market condition signals, ticker-level research, option idea helpers, and forward-performance journaling.

This project is a research and decision-support tool. It is not financial advice, a broker, or an execution system.

## Evidence Workspace

The default screen is now **Today**, backed by stored data and an immutable shadow journal.
This is an evidence-research implementation, not a validated trading system. Stock-specific
**LONG SETUP / WATCH / WAIT / AVOID / DATA BLOCKED** decisions replace the blanket no-trade display.
Qualifying setups include paper entry/stop/target scenarios. Live trade approval is still withheld
while validation, dated events and executable quotes are incomplete.

| Page | Current behavior |
| --- | --- |
| Today | Stock-specific trend/risk decisions, risk-adjusted 63-session relative strength vs SPY, historical setup diagnostics after costs, paper entry plans, filters and lineage. Evaluate setups reuses stored data without a provider fetch. |
| Data Health | Refresh current S&P 500 or up to 100 custom stocks; inspect completeness, gaps, invalid bars, stale data and command history. |
| Model Health | Forward results isolated to the current policy version (new setups use 21 sessions); run 25 baseline/horizon diagnostics with explicit costs; inspect and export immutable reports. |
| Portfolio & Journal | Server-side shadow observations, planned entry/maturity, realized net excess versus SPY, thesis notes and forecast lineage. No broker positions. |
| Research | Existing ticker charts and fundamentals plus the same stock decision, passed/failed checks, paper scenario, diagnostic and data timestamp shown on Today. |

Data uses append-only SQLite price revisions, pinned snapshots, forecast/outcome records, experiment
parameters and graph edges. New read endpoints make no upstream market-data calls. A refresh runs
in a background job, scores matured observations, and records new eligible shadow hypotheses.
While Today or a ticker research page is open, a small POST freshness check loads missing completed-session
data and recomputes decisions when necessary. It preserves the active custom universe or S&P membership
mode, shares one job across browser windows, pauses polling in hidden tabs, and backs off 15 minutes after
failed or delayed-data attempts. An empty store still requires a universe to be selected in Data Health.
The refresh icon fetches market data, not merely cached results. Evaluate setups also refreshes stale
prices before analysis. Manual refresh can retry immediately; genuine quality failures remain blocked.
No nightly schedule or model retraining has been enabled. Missing prices never become zero returns.

Diagnostics are fixed-rule, non-overlapping, next-open-to-Hth-close comparisons. Current-universe
survivorship bias remains; DSR/PBO/purged model validation and calibration are **not implemented**.
All reports are INCONCLUSIVE, and the final two-year holdout is excluded. No calibrated probability,
expected return, validated option recommendation or broker execution is available in the new path.

Read the [audit](docs/AUDIT.md), [architecture](docs/ARCHITECTURE.md), and [decisions](docs/DECISIONS.md)
for measured findings, migration status and outstanding phases.

### Evidence commands

Run from `backend` after installing `requirements.txt`:

```bash
.venv/bin/python -m app.evidence_worker refresh --tickers AAPL,MSFT,NVDA
.venv/bin/python -m app.evidence_worker analyze
.venv/bin/python -m app.evidence_worker validate
.venv/bin/python -m app.evidence_worker learn-forward
.venv/bin/python -m app.evidence_worker audit
```

Omit `--tickers` on refresh for the current S&P 500. That universe is **not** historical membership.
The local database defaults to `backend/data/evidence.sqlite3` (gitignored); `EVIDENCE_DB_PATH`
overrides it. Back up this file for journals and immutable experiment history.

New endpoints: `GET /api/v1/evidence`, `POST /api/v1/evidence/commands`, `POST /api/v1/evidence/sync`,
`GET/POST /api/v1/evidence/journal`, `GET /api/v1/evidence/ticker/{ticker}`,
`GET /api/v1/evidence/trials/{id}`, and `GET /api/v1/evidence/lineage/{id}`.
Append `?format=markdown` to a trial URL for a Markdown report; JSON is the default.

### Decision policy

`relative-trend-setups-v1` is a fixed, long-only research rule, not an LLM prediction or calibrated alpha model.
It requires price >= $5, 20-session average dollar volume >= $5m, annualized 63-session volatility <= 80%,
daily ATR <= 6%, positive 12-1 momentum and 63-session relative strength vs SPY, price above a rising
50-day average with the 50-day above the 200-day, and extension <= 2.5 ATR above the 20-day average.
A bearish SPY regime pauses new long setups. Weak price/liquidity/risk readings are AVOID, not short-sale advice.
Eligible stocks rank by 63-session excess return divided by annualized volatility (10% denominator floor).

Per-stock historical diagnostics apply the same technical rule on a fixed non-overlapping 21-session grid,
enter at the next adjusted open and exit at the 21st adjusted close, deducting 25 bps round-trip costs.
The reserved holdout is removed before eligibility/return calculations. Fewer than 20 observations is
UNPROVEN; SUPPORTIVE requires positive net return and positive excess in both chronological halves;
WEAK evidence (nonpositive overall net return or excess with >=20 observations) downgrades a current setup
to WATCH. These are descriptive research labels, not significance tests or model promotion.

Paper targets are 1R/2R scenarios after estimated costs, calculated from the entry ceiling and an ATR-based
stop, not predicted prices. Skip an open outside the entry range and verify fresh quotes/earnings separately.
Stop execution can differ from its reference price, especially across gaps. See [FINRA stop-order risks](https://www.finra.org/investors/insights/stop-orders-factors-consider-during-volatile-markets).
Diagnostics and forward observations measure unconditional next-open/horizon-close direction, **not** the
conditional entry/stop/target scenario, broker fills, or realized portfolio performance.

Assessments are immutable and versioned. Stale data blocks decisions and removes entry plans at read time.
Refresh recomputes the policy; Evaluate setups reuses fresh data or first refreshes a stale active universe. Up to 20 qualifying setups per
session are recorded as new-policy shadow observations, without backdating or mixing old-policy performance.
No probabilities, historical membership verification, automatic live orders or options quotes are fabricated.

## Legacy Market Tools

These existing pages remain in the **Market tools** menu during migration. Their scores, targets,
confidence fields and option ideas are unvalidated heuristics, not model approvals. Their local
watchlists and browser journals are preserved and have not been imported as forward predictions.

| Page | Purpose |
|------|---------|
| Agent Bot | AI-style briefing that turns alpha candidates into BUY, SELL, WATCH, and AVOID recommendations with tracking and forward-return journaling. |
| Institutional Scanner | Alpha ranking, sampled historical returns, assumption-based stress scenarios and a heuristic trade gate. Extreme-option alert is disabled. |
| NYSE SMID Agent | Institutional scanner workflow for NYSE small/mid-cap names or a custom ticker set. |
| Alpha Candidates | Main ranked alpha table for S&P 500 or custom watchlists, including trade plans, signal backtests, relative strength, risk filters, options filters, and ask-style analysis. |
| S&P 500 Dashboard | Market dashboard for movers, sector strength, heatmap, RSI groups, 200 DMA / 200 weekly MA watch, crossovers, and valuation columns. |
| Market Indicators | Macro/market-risk conditions board with auto-fetched public signals, manual proprietary inputs, source links, import/export, and force refresh. |
| US Multibagger Scanner | Single-ticker checklist for multibagger-style fundamentals and quality criteria. |
| Research Page | Deep ticker research at `/research/{ticker}` with price chart, indicators, fundamentals, quant strategies, option ideas, and data-quality notes. |

## Legacy Features

### Alpha Candidates

- Unified ranked alpha score using momentum, trend, relative strength, volatility, drawdown, beta, factor exposure, regime fit, catalyst proxies, and revision proxies.
- Risk-adjusted ranking with `balanced`, `aggressive`, and `defensive` modes.
- Regime-aware filtering with `auto`, `risk_on`, `neutral`, and `risk_off` modes.
- Relative strength versus SPY and sector.
- Per-signal lightweight backtests with horizon, sample size, win rate, average return, benchmark return, and alpha return.
- BUY, SELL, WATCH, and AVOID trade plans with entry, buy-below/sell-above, stop, target 1, target 2, risk/reward, confidence, and rationale.
- Option suggestion fields including strategy, direction, strike, expiry, DTE, IV proxy, IV gate, category, and rules.
- Option scanner filters for 30 DTE time-decay ideas and 50+ IV proxy premium ideas.
- Institutional ownership and institutional transaction filters, using available enrichment data.
- Multiple local watchlists, up to 100 tickers per list, scanned through the same alpha-candidate pipeline.
- Watchlist journal stored locally in the browser with thesis, invalidation, entry, and live return tracking.
- Ask-style analysis panel powered by the currently loaded candidate data.

### Agent Bot

- Runs on the full S&P 500 or a watchlist.
- Produces a briefing with top BUY, SELL, WATCH, and AVOID names.
- Uses the same alpha candidate engine, trade plans, signal backtests, catalysts, and risk filters.
- Saves recommendations to a local journal.
- Tracks open recommendations against current prices.
- Calculates forward returns over 1W, 1M, 3M, and 6M windows when enough time has passed.
- Shows alerts for target, stop, and recommendation-state changes.

### Institutional Scanner

- Uses the alpha candidate engine, then adds stricter institutional validation.
- Walk-forward validation on 20-day forward returns.
- Bull, base, bear, and high-volatility scenario simulation.
- Transaction-cost and slippage assumptions.
- Heuristic strength score from backtest quality, simulation survival, alpha score, and risk profile; not calibrated confidence.
- TAKE/PASS trade gate.
- Extreme-option return alert is disabled because a defensible probability model is unavailable.
- Candidate cards show backtest, simulation, confidence, gate reasons, signals, and trade plan.

### NYSE SMID Agent

- Scans a curated NYSE small/mid-cap universe or a supplied ticker list.
- Uses the same institutional scanner structure as the S&P 500 scanner.
- Supports limit, minimum score, risk mode, regime mode, and force refresh.
- Useful for extending the alpha workflow beyond large-cap S&P 500 names.

### S&P 500 Dashboard

- Date-range presets and custom date ranges.
- Gainers and losers by selected range.
- Full S&P 500 table with search, sorting, current price, range return, trailing P/E, forward P/E, and valuation source.
- Sector summary and sector return comparison.
- Heatmap view for broad market structure.
- CSV export for movers.
- Auto-refresh controls and force-refresh button.
- RSI sections:
  - Weekly oversold
  - Weekly overbought
  - Daily oversold
  - Daily overbought
- LEAPS radar based on oversold/overbought signals.
- Golden/death cross detection using 50 DMA and 200 DMA.
- 200 DMA / 200 weekly MA section with crossed-below, below, near, and reclaimed categories.

### Market Indicators

- Fetches public data for signals that can be loaded programmatically.
- Uses FRED API when `FRED_API_KEY` is configured, with public CSV fallback where available.
- Uses Yahoo/FMP-style price proxies for market technical signals when available.
- Includes manual inputs for proprietary or paywalled indicators:
  - Conference Board consumer confidence
  - Conference Board net percent stocks higher
  - Sell-side indicator
  - Long-term growth 5-year z-score
  - M&A 10-year z-score
  - Credit stress indicator
- Shows source links for manual data points so they can be opened and updated.
- Supports inline edits, manual state overrides, custom indicator rows, JSON export, and JSON import.
- Summarizes coverage, triggered conditions, and risk level after refresh.

### Research Page

- Works for any ticker supported by the backend data providers, not only S&P 500 constituents.
- Candlestick chart with volume.
- SMA 50 and SMA 200 overlays.
- Optional EMA overlays.
- Bollinger Bands.
- Fibonacci retracement levels.
- RSI and MACD panels.
- Editable date range with 1M, 3M, 6M, 1Y, 2Y, 5Y, and custom range.
- Live quote support through Financial Modeling Prep when `FMP_API_KEY` is set.
- Data quality block showing whether the page is complete or degraded.
- Fundamentals:
  - Trailing P/E
  - Forward P/E
  - Market cap
  - Beta
  - 52-week range
  - Dividend yield
- Quant strategy signals:
  - Time-Series Trend Following
  - Multi-Factor Equity Model
  - Cross-Sectional Momentum
  - Statistical Arbitrage
  - Bollinger Band Squeeze
  - Stochastic Oscillator
  - ADX Trend Strength
  - OBV Volume Trend
  - Machine Learning Alpha composite
- Option suggestion card using RSI/factor context.
- LEAPS suggestion card using RSI/factor context.
- Stored forecast-evidence panel replaces the removed six-formula screening checklist.

### Multibagger Scanner

- Single-ticker scanner for quality and growth characteristics.
- Optional deep mode.
- Reports pass/fail/skip for each criterion.
- Shows available fundamentals such as market cap, P/E, PEG, ROE, ROIC, debt/equity, insider ownership, revenue growth, earnings growth, operating margin, price/sales, and EV/EBITDA.
- Provides green/fail/skipped summaries to show data gaps clearly.

## Data Accuracy Notes

- Price data primarily comes from Yahoo Finance through `yfinance`.
- Optional Financial Modeling Prep support can improve live quote and fundamentals coverage when `FMP_API_KEY` is configured.
- Market condition data uses FRED where possible and manual values for proprietary indicators that are not freely fetchable.
- Backtests are research-grade checks, not audited institutional backtests. They are useful for signal sanity checks, but point-in-time fundamentals, survivorship-bias-free historical universes, corporate action treatment, and execution-quality assumptions should be improved before relying on results for capital allocation.
- The app exposes data-quality and coverage metadata where possible so missing or degraded inputs are visible instead of silently filled.

## Improvement Charter

Future rebuild work is guided by `AGENTS.md`. That file turns the master prompt into a repo-level operating charter and adds a lightweight graph engineering layer for:

- data lineage
- feature dependency tracking
- signal and forecast traceability
- validation history
- portfolio/risk links
- forward-learning feedback loops

The intended direction is to make every recommendation traceable from data source to feature, model, validation report, signal ledger entry, and realized outcome.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.9+, FastAPI, Pandas, NumPy, yfinance |
| Frontend | Next.js 14, React 18, TypeScript, Tailwind CSS |
| Charts | Plotly.js on the research page, Recharts on dashboard views |
| Data access | Yahoo Finance, optional Financial Modeling Prep, FRED/public CSV fallbacks |
| Caching | In-memory TTL caches via `cachetools` |
| Persistence | Browser localStorage for watchlists, agent history, and forward journals |

## Repo Layout

```text
backend/
  app/
    main.py                       FastAPI routes and endpoint orchestration
    models.py                     Pydantic response/request models
    services/
      alpha.py                    Alpha scoring, trade plans, signal backtests
      agent_bot.py                AI-style recommendations and journals
      institutional_scanner.py    Institutional validation, simulation, trade gates
      nyse_smid_agent.py          NYSE SMID scanning universe
      research.py                 Ticker research payloads
      market_conditions.py        Market indicator fetch/manual logic
      movers.py                   S&P movers
      rsi_scan.py                 RSI scanners
      weekly_ma_scan.py           200 DMA / 200 weekly MA scanner
      crossovers.py               Golden/death cross scanner
      valuations.py               P/E and valuation enrichment
      prices.py                   Shared price downloads and validation
      sp500.py                    Constituents
      fmp.py                      Financial Modeling Prep integration
  tests/                          Backend regression tests

frontend/
  src/
    app/
      page.tsx                    Main tabbed app shell
      research/[ticker]/page.tsx  Deep ticker research page
    components/                   Dashboard, scanner, bot, indicator UI components
    lib/
      api.ts                      Typed API client
      types.ts                    Frontend response types
      alphaAsk.ts                 Ask-style analysis over loaded alpha rows
      optionSuggestions.ts        Option and LEAPS suggestion helpers
      screening.ts                Volatility/path screening helpers
      marketConditions.ts         Market indicator seed definitions
      date.ts                     Date utilities
      format.ts                   Number and price formatting
```

## Local Development

### Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Use port `8001` instead if `8000` is already taken:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

By default the frontend runs at [http://localhost:3000](http://localhost:3000). If you use backend port `8001`, set this in `frontend/.env.local`:

```env
NEXT_PUBLIC_API_BASE_URL=http://localhost:8001
```

If port `3000` is busy, run the frontend on `3001`:

```bash
npm run dev -- -p 3001
```

## Environment Variables

### Backend: `backend/.env`

| Variable | Default | Description |
|----------|---------|-------------|
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins. |
| `DEFAULT_RANGE_DAYS` | `30` | Default date range for movers. |
| `MAX_RANGE_DAYS` | `366` | Maximum allowed movers date range. |
| `CONSTITUENTS_TTL_SECONDS` | `86400` | S&P 500 constituents cache TTL. |
| `MOVERS_TTL_SECONDS` | `900` | Movers cache TTL. |
| `FMP_API_KEY` | empty | Financial Modeling Prep key for live quote/fundamental enrichment. |
| `FMP_API_BASE` | `https://financialmodelingprep.com/stable` | Override for the FMP base URL. |
| `FRED_API_KEY` | empty | FRED key for market indicator data. |
| `MARKET_cb_consumer_confidence` | empty | Manual market indicator override. |
| `MARKET_cb_net_pct_stocks_higher` | empty | Manual market indicator override. |
| `MARKET_sell_side_indicator` | empty | Manual market indicator override. |
| `MARKET_ltg_5yr_z` | empty | Manual market indicator override. |
| `MARKET_mna_10yr_z` | empty | Manual market indicator override. |
| `MARKET_credit_stress_indicator` | empty | Manual market indicator override. |

### Frontend: `frontend/.env.local`

| Variable | Example | Description |
|----------|---------|-------------|
| `NEXT_PUBLIC_API_BASE_URL` | `http://localhost:8000` | Backend API URL used by the browser app. |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Backend health check. |
| `GET` | `/api/constituents` | S&P 500 constituents. |
| `GET` | `/api/movers` | S&P movers with date range, limit, include-all, and refresh options. |
| `GET` | `/api/movers.csv` | CSV export for movers. |
| `GET` | `/api/crossovers` | Golden/death cross scanner. |
| `GET` | `/api/weekly-ma-watch` | 200 DMA / 200 weekly MA scanner. |
| `GET` | `/api/rsi-oversold` | Weekly RSI oversold scanner. |
| `GET` | `/api/rsi-overbought` | Weekly RSI overbought scanner. |
| `GET` | `/api/rsi-daily-oversold` | Daily RSI oversold scanner. |
| `GET` | `/api/rsi-daily-overbought` | Daily RSI overbought scanner. |
| `GET` | `/api/research/{ticker}` | Deep ticker research payload. |
| `GET` | `/api/move-finder` | Move-finder endpoint for large move setups. |
| `GET` | `/api/alpha-candidates` | Ranked S&P 500 alpha candidates. |
| `POST` | `/api/alpha-watchlist` | Ranked alpha candidates for a supplied watchlist of up to 100 tickers. |
| `GET` | `/api/institutional-scanner` | Institutional scanner for S&P 500 or NYSE SMID universe. |
| `GET` | `/api/nyse-smid-agent` | NYSE SMID institutional agent endpoint. |
| `POST` | `/api/agent-bot/run` | Agent Bot recommendations, tracking, alerts, and forward journal. |
| `GET` | `/api/multibagger/{ticker}` | Multibagger checklist for one ticker. |
| `GET` | `/api/market-conditions/fetch` | Market indicator fetch and manual-value status. |

## Testing

### Nightly Regression Suite

```bash
backend/.venv/bin/python scripts/nightly.py
```

Runs backend regressions, an isolated production build, and desktop/mobile browser workflows. Reports and failure traces are saved under `.nightly-reports/`; production data and running servers are untouched. See [Nightly Testing](docs/NIGHTLY_TESTING.md) for setup, coverage limits, and the bounded nightly repair policy.

### Backend

```bash
cd backend
.venv/bin/python -m unittest discover -s tests -v
```

### Frontend

```bash
cd frontend
npm run lint
npm run build
```

## Suggested Backtest Roadmap

The current app includes signal-level and institutional-style validation. A true portfolio backtest can be added as a dedicated Backtest Lab without making the app heavy:

1. Define a strategy contract: universe, rebalance cadence, holding period, score threshold, top N, risk mode, regime mode, transaction cost, slippage, and benchmark.
2. Build a daily feature matrix using only data available at each signal date.
3. Rank the universe on each rebalance date, then enter at the next tradable price.
4. Track portfolio equity, positions, turnover, cash, sector exposure, beta, and drawdown.
5. Compare against SPY, sector-neutral ranking, and equal-weight S&P 500 baselines.
6. Report CAGR, volatility, Sharpe, Sortino, max drawdown, hit rate, average win/loss, alpha/beta, information ratio, exposure, and sample count.
7. Cache backtest results by config and data version so the UI stays fast.

## Deployment

The app can be deployed with a split frontend/backend setup:

- Backend: Render, Railway, Fly.io, or another Python/FastAPI host.
- Frontend: Vercel, Netlify, or another Next.js host.

For hosted deployments, set `ALLOWED_ORIGINS` on the backend to the frontend URL and set `NEXT_PUBLIC_API_BASE_URL` on the frontend to the backend URL.
