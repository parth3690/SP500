# Alpha Market Research

A local full-stack market research app for finding, ranking, and reviewing equity alpha candidates. It combines S&P 500 and Nasdaq-100 dashboards, custom lists, stock research, alerts, and forward-performance journaling.

This project is a research and decision-support tool. It is not financial advice, a broker, or an execution system.

## Verified data coverage (2026-10-20)

The README was reconciled with the implemented source paths on October 20, 2026. For all
modules, original gaps, public sources, FMP fallbacks, access checks, dates and remaining limits,
see [Data Coverage](docs/DATA_COVERAGE.md). That report distinguishes working adapters from
sources actually reachable with this checkout's configuration.

New on-demand terminal data paths provide SEC-first quarterly statement evidence with FMP
fallback, FMP earnings/current estimates, SEC/FMP insider disclosures, public US macro series,
corporate actions, and FINRA reported short-sale volume. The evidence pipeline also has a bounded
adjusted FMP EOD fallback when Yahoo history fails. Each dataset has source/date/version receipts;
current fundamentals, estimates, macro revisions and disclosures remain display-only. FINRA
aggregates are separate context and do not replace licensed block tape or show net direction.

Bounded AAPL checks confirmed existing FMP access to quarterly statements, earnings, annual
estimates, insider search and raw/adjusted daily prices. All five public FRED series, AAPL corporate actions and the exact-session FINRA file were reachable. The full AAPL company and insider capture paths were also checked. SEC
contact identity is not configured, so direct SEC statement/insider/archive collection is implemented
but not claimed connected. Configure a real `SEC_USER_AGENT` to enable direct requests; upstream
access can still fail. No purchase or paid plan change is required by the app.

On **2026-10-20**, active snapshot `9d5f0bcca803e12b47dbb02c` has **488 of 503 stocks**
passing unchanged quality checks, plus SPY (97.0% overall). The stale October 16 active snapshot
was replaced without changing market scope. FMP repaired four histories during normal refresh and
36 more in an explicit targeted job that checked all 51 remaining failures against public/FMP data.
The remaining 15 are four short histories, ten large-move review flags and one extensive
invalid/gappy history; source/candidate receipts show the exact dates and failures. These are dated
snapshot results, not a guarantee of future coverage. Live approval remains NO TRADE.


Options dealer ownership, historical executable chains, original publication-time statement/
estimate histories, calibrated probabilities, authenticated broker positions and actual fills remain
unavailable. They cannot be supplied by substituting a current FMP observation.

## Evidence Workspace

The primary navigation has four entries:

1. **Markets**: S&P 500 (SPY) at `/` and Nasdaq-100 (QQQ) at `/nasdaq`, with a full searchable
   constituent table (50 rows per page), trailing/forward P/E, movers, heatmap, sector summaries,
   daily/weekly RSI, crossovers, 200 DMA and 200-week moving-average scans.
2. **Custom Lists** at `/lists`: multiple browser-saved lists, up to 100 stocks each, with the
   same dashboard, Alpha Rankings and Alerts tabs. All Journal opens the existing global shadow
   journal, not a filtered portfolio for the selected list. List selection and tabs are URL-addressable.
3. **Stock Research** at `/research`: direct ticker entry and company lookup in either index
   directory; any provider-supported ticker can open `/research/{ticker}`. The **Fund Filings**
   subtab at `/research/funds` contains the 25-manager 13F shortlist plus VARA as a reference.
4. **Research Terminal** at `/terminal`: a shared-data workspace with Market & Ranks, Ticker,
   History Lab, Options, Disclosures, Workspace & Alerts, and Journal & Health sections. Every section has
   an expandable Info receipt with the actual method, inputs, interpretation and limitations.

**Today**, the full-market **Alpha Candidates**, the global **Portfolio & Journal**, and other
existing tools remain under **More > Market tools**. **Model Health** and **Data Health** remain
under **More > System reports**. Old home-view links continue to work; `/alerts` redirects to
`/lists?tab=alerts`. Existing browser watchlists and alert histories are preserved.

### Research Terminal

The terminal reads the existing evidence snapshot and setup engine, not a second scoring model.
It supports active-universe or browser-watchlist subsets, pinned stored snapshots, ticker search,
adjusted-price charts, on-demand current fundamentals, and ticker-filtered journal notes. Daily
data only; SPY is the benchmark. Refresh uses the existing shared evidence pipeline and changes
the active universe used by Today. Previous immutable snapshots remain selectable. A ticker not
loaded in the selected universe has an explicit single-ticker-plus-SPY load action.

History Lab supports stored studies for 43 independently defined setup rules, with configurable windows,
thresholds, minimum gaps, cross-asset targets, 5/21/63-session horizons and costs. Each rule has its
own formula, event/state semantics and example. It displays next-open/forward-close returns,
unconditional comparison, sample/overlap/missing counts, matched historical paths, complete-month
or half-month seasonality, annual paths and a deterministic 1,000-path block-bootstrap illustration.
The final holdout is excluded before calculations. Studies have lineage and JSON export; they are
descriptive research records, not original forecasts, purged out-of-sample validation, or calibrated
probabilities. The bootstrap does not predict today's stock price.

Market adds cached daily breadth, sector rotation and exact-session macro price ratios when present.
Ticker adds SEC/FMP/Yahoo captured quarterly statements with field-level source/units/filing dates, nine shared fundamental screens, FMP/provider earnings dates, current annual estimates and estimate capture changes. Original publication times remain unknown; none enters historical forecasts. On-demand corporate actions and FINRA off-exchange short-sale volume provide separate dated context. Market adds public FRED US balance-sheet and rate observations; no global-liquidity or crash-model claim.

Options provides explicit public-chain capture, OI/IV surfaces, capture changes, comparisons, archives
and high-IV credit/low-IV debit condition screens. Quote/OI/spot clocks and dealer ownership are not
inferred; every contract remains ineligible for trading. Disclosures reuse 13F and add a labeled,
manual Form 4 XML receipt workflow plus on-demand SEC collection and dated FMP insider fallback. Manual/provider links remain explicitly unverified when not directly downloaded from SEC. Workspace adds server-revisioned lists, pins, backup/restore
and deduplicated saved-data alerts with explicit acknowledgement. Existing browser lists are preserved.

Licensed TRF tape, executable historical options/Greeks, point-in-time statements/membership,
intraday profiles, calibrated probabilities and model promotion remain genuine input/evidence gates.
See the exhaustive [Research Terminal coverage matrix](docs/RESEARCH_TERMINAL.md) and preserved
[reference research](docs/research/2026-10-18/AION_FEATURE_CATALOG.md) for working, substituted and blocked modes.

### Fund Filings

`/research/funds` provides manager search, recent reporting periods and filing dates, original SEC
links, top-five position weights, a paginated holdings table, separate non-option/call/put values,
and a $10B-$40B filter over loaded, reconciled reports. Manager CIKs are fixed identities; the
user-provided size, style and top-holding claims are not seeded as verified data.

Selection loads the manager on demand; reads thereafter use persisted filings. Refresh checks SEC
again. There is no automatic scan of all 26 managers. The newest **reporting period** sorts first,
so a late amendment to an older quarter does not become the default. Up to 16 filings are retained
in the selector; immutable earlier source/report records remain in the evidence store.

For automated holdings downloads, configure `SEC_USER_AGENT` in `backend/.env` with an application
name and a real contact email, then restart the backend. The SEC receives that header with requests.
An identifying header does not guarantee archive access. A denied or failed download is shown as
unavailable, never replaced by guessed holdings. Filing dates can remain available independently.
The upload control accepts a SEC **complete-submission `.txt`** (cover and information-table XML,
20 MiB maximum), available through the Full submission link. Imports are explicitly unauthenticated
and cannot overwrite an SEC-downloaded report. An ordinary spreadsheet or holdings-only XML is not
accepted because the manager, accession, dates and summary cannot be reconciled.

13F is delayed disclosure, not current positioning or AUM. Options use underlying-security values,
not option premiums; shorts and written options are excluded. Amendments remain separate, without
inferring purchases or sales. Pre-January 3, 2023 filings use thousands; later submissions use dollars.
Weights and size eligibility are withheld when line counts or totals fail reconciliation. CUSIPs
are displayed as filed; ticker mappings, option strikes, expirations and trading signals are not guessed.
See the [SEC Form 13F FAQ](https://www.sec.gov/rules-regulations/staff-guidance/division-investment-management-frequently-asked-questions/frequently-asked-questions-about-form-13f)
and [SEC access policy](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data).

### Market universes and limits

The Nasdaq view covers the **Nasdaq-100**, not every Nasdaq-listed stock or the Nasdaq Composite.
Current membership is fetched from the public Wikipedia constituent table and cached for 24 hours
(configurable with `CONSTITUENTS_TTL_SECONDS`). It is not an exchange-certified historical membership feed.
Nasdaq sectors use the source's **ICB** classification; S&P uses **GICS**. Custom symbols without
available S&P company/sector metadata remain explicitly unknown. No sector mapping is invented.
Membership failures never fall back to another index or a fixed sample of stocks.

The existing dashboard endpoints accept `market=sp500|nasdaq100|custom`; custom requires
`tickers=AAPL,MSFT,...` (1-100 symbols). Every result cache includes the market and membership
fingerprint, and shared price caches require the exact ticker universe. Refresh All Data refreshes
membership before recalculating all seven views. CSV exports retain the selected universe.
No new market endpoints, quant engines, runtime dependencies, or background scans were added.
Components outside the selected view are lazy-loaded.

Range returns describe today's members, not historical index membership, weighted index/ETF
performance, or a survivorship-free backtest. Prices are provider daily closes, not executable quotes;
valuations are current display-only snapshots. Existing dashboard coverage gates and per-scan missing
data states remain active. Nasdaq/custom dashboards do not alter the evidence engine's separate active
universe or certify the legacy alpha heuristics.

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
| Custom Lists > Alerts (`/lists?tab=alerts`) | Shared Alpha watchlists, per-list Fibonacci / confirmed MACD divergence / trailing P/E and P/S rules, explicit unavailable conditions, price chart, provenance and acknowledged alert history. |

### Watchlist alerts

`POST /api/watchlist-alerts/scan` accepts up to 100 symbols; the page scans ten at a time.
Data is cached for 15 minutes. Force refresh bypasses both price and fundamental caches.
Optional polling runs every 15 minutes only while the page is open and visible. There are no
closed-browser, email, push or broker alerts. Watchlists, rules and the last 250 alert observations
are browser-local; raw alert inputs, evaluations, rule versions and lineage persist in the evidence SQLite store.

- Fibonacci uses the previous 63, 126 or 252 completed **closing** prices, from high (0%) to low
  (100%). Select 23.6%, 38.2%, 50%, 61.8% or 78.6%, a proximity tolerance, or a close crossing.
  The latest tested bar cannot move its own anchors. This is a rolling high-to-low range, not a manually selected swing.
- MACD uses the shared 12/26/9 implementation. Regular bullish divergence is a lower price low
  with a higher MACD line; bearish is a higher price high with a lower MACD line. The last two
  same-type closing-price pivots must be at least five sessions apart, each confirmed by three
  strictly lower/higher neighboring closes on either side. Search window: 63 sessions after a
  35-session warmup. Alerts expire after the selected confirmation-age window (default five sessions).
- P/E and P/S use positive provider-reported TTM ratios with inclusive above/below thresholds.
  Missing, nonfinite and nonpositive ratios are unavailable, never zero or cheap. Retrieval time
  and per-field source are retained; underlying report timestamps are not supplied, so these are
  current display-only snapshots, not historical backtest features.
- Technical checks require complete, current completed-session OHLCV/adjusted-close history.
  Stale/gapped data cannot trigger technical alerts. Adjusted closes are rescaled to the latest raw
  close for dollar levels; dividends can affect historical levels. No intraday touches are inferred.
- Recent alerts record one observation per symbol, rule version, condition and session/day, not
  repeated notifications every refresh. These conditions have no validated predictive edge.

Indicator references: [Fibonacci retracement](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/fibonacci-retracement)
and [MACD](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/macd).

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
.venv/bin/python -m app.evidence_worker repair-data
.venv/bin/python -m app.evidence_worker analyze
.venv/bin/python -m app.evidence_worker validate
.venv/bin/python -m app.evidence_worker learn-forward
.venv/bin/python -m app.evidence_worker audit
```

`repair-data` always preserves the active snapshot's universe and metadata. It retries only failed
histories, public first then FMP, with a default 60-symbol work limit (API maximum 100), a ten-minute
fetch-work deadline and a ten-minute job cooldown. Data Health exposes the action, Info explanation
and dated per-ticker source/candidate receipts. No failed series becomes eligible unless every
existing quality check passes. The CLI loads `backend/.env`, matching the API's source setup.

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

Markets, Custom Lists, Stock Research and Research Terminal are primary. Other scanners and full-market Alpha Candidates
remain under **More > Market tools** during migration. Their scores, targets,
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

- Uses the alpha candidate engine, then adds heuristic historical checks and assumed stress scenarios.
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

### Shared Market Dashboard

- Date-range presets and custom date ranges.
- Gainers and losers by selected range.
- Full selected-universe table (S&P 500, Nasdaq-100 or custom list) with search, sorting, daily close, range return, trailing P/E, forward P/E, and valuation source.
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
| Persistence | Append-only SQLite price revisions, snapshots, sources, studies, forecasts, outcomes, lineage and server workspace; browser localStorage for legacy lists/history |

## Repo Layout

```text
backend/
  app/
    main.py                       FastAPI routes and endpoint orchestration
    models.py                     Pydantic response/request models
    services/
      alpha.py                    Alpha scoring, trade plans, signal backtests
      agent_bot.py                AI-style recommendations and journals
      institutional_scanner.py    Heuristic scanner checks, simulation, trade gates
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
cp .env.example .env  # first setup only; preserve existing private configuration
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

The active local preview checked on 2026-10-20 is [http://127.0.0.1:3002/terminal](http://127.0.0.1:3002/terminal), using an explicit API base of `http://127.0.0.1:8002`. The private frontend API base now matches port 8002 for subsequent restarts. See [activation details](docs/DATA_COVERAGE.md#local-activation-and-verification). These are current preview ports, separate from first-setup defaults below.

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
| `CONSTITUENTS_TTL_SECONDS` | `86400` | Current index constituents cache TTL. |
| `MOVERS_TTL_SECONDS` | `900` | Movers cache TTL. |
| `FMP_API_KEY` | empty | Existing FMP key for quote/ratios, statements, earnings/estimates, disclosures, actions and price fallback. Per-endpoint entitlement required. |
| `FMP_API_BASE` | `https://financialmodelingprep.com/stable` | Override for existing legacy FMP adapters. New dated captures use the allowlisted official stable host. |
| `FRED_API_KEY` | empty | FRED key for market indicators and official API fallback after public macro CSV failure. |
| `SEC_USER_AGENT` | `AlphaMarketResearch/1.0` | Real app/contact identity for direct 13F, quarterly facts and Form 4 collection. Not configured in the checked environment; no fabricated contact. |
| `FMP_EVIDENCE_FALLBACK_MAX_TICKERS` | `5` | Residual evidence symbols using paired raw/adjusted FMP EOD; clamped 0–20, zero disables. |
| `EVIDENCE_DB_PATH` | `backend/data/evidence.sqlite3` | Local append-only source/price/journal/workspace SQLite. |
| `PRELOAD_DASHBOARD` | `false` | Startup full-index preload; leave off for bounded on-demand use. |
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
| `GET` | `/api/constituents` | Selected-universe constituents; defaults to S&P 500. Supports explicit membership refresh. |
| `GET` | `/api/movers` | Selected-universe movers with date range, limit, include-all, and refresh options. |
| `GET` | `/api/movers.csv` | CSV export for movers. |
| `GET` | `/api/crossovers` | Golden/death cross scanner. |
| `GET` | `/api/weekly-ma-watch` | 200 DMA / 200 weekly MA scanner. |
| `GET` | `/api/rsi-oversold` | Weekly RSI oversold scanner. |
| `GET` | `/api/rsi-overbought` | Weekly RSI overbought scanner. |
| `GET` | `/api/rsi-daily-oversold` | Daily RSI oversold scanner. |
| `GET` | `/api/rsi-daily-overbought` | Daily RSI overbought scanner. |
| `GET` | `/api/research/{ticker}` | Deep ticker research payload. |
| `GET` | `/api/funds` | Manager catalog and stored latest-filing summaries; no upstream calls. |
| `GET` | `/api/funds/{cik}` | Stored manager detail; optional `accession` selection. |
| `POST` | `/api/funds/{cik}/refresh` | Refresh SEC index and selected/default recent filing. Body: optional `accession`. |
| `POST` | `/api/funds/{cik}/import` | Validate and store a complete SEC submission supplied as `content`. |
| `GET` | `/api/v1/terminal` | Stored context, canonical ranks, sector receipts, health, methods; optional `dataVersion` and ticker subset. |
| `GET` | `/api/v1/terminal/ticker/{ticker}` | Pinned daily chart, guarded setup and stored fundamentals; requires `dataVersion`. |
| `POST` | `/api/v1/terminal/fundamentals/{ticker}` | Fetch and persist current display-only valuation fields. |
| `POST` | `/api/v1/terminal/studies` | Compute/store a versioned pre-holdout study; parameters include data version, ticker, horizon, rule, threshold and cost. |
| `GET` | `/api/v1/terminal/studies/{id}` | Retrieve the original immutable study. |
| `GET/POST` | `/api/v1/terminal/company/{ticker}` | Read or explicitly capture quarterly statements, earnings and current estimates, with per-field provenance. |
| `GET` | `/api/v1/terminal/company/boards` | Read nine shared screens over stored company captures. |
| `GET/POST` | `/api/v1/terminal/macro` | Read or capture dated public FRED US context. |
| `GET/POST` | `/api/v1/terminal/actions/{ticker}` | Read or capture provider dividend and split events. |
| `GET/POST` | `/api/v1/terminal/activity/{ticker}` | Read or capture exact-session FINRA reported short-sale volume; POST accepts explicit `?session=YYYY-MM-DD`. |
| `GET` | `/api/v1/terminal/insiders` | Stored SEC/provider/manual receipts and dated collection attempts. |
| `POST` | `/api/v1/terminal/insiders/{ticker}/refresh` | Bounded SEC collection with FMP fallback; no scheduled feed. |
| `POST` | `/api/v1/terminal/insiders/import` | Separately labeled manual XML receipt import. |
| `GET` | `/api/v1/terminal/market` | Stored daily breadth/rotation reconstruction and exact-session ratios. |
| `GET/POST` | `/api/v1/terminal/options/{ticker}` | Read or capture public-chain research; trading eligibility remains false. |
| `GET` | `/api/v1/terminal/options/compare` | Compare up to four stored ticker captures with separate clocks. |
| `GET/POST` | `/api/v1/terminal/workspace` | Read or revision-check/save server lists and pins. |
| `GET` | `/api/v1/terminal/events` | Read saved condition observations without marking seen. |
| `POST` | `/api/v1/terminal/events/scan` | Evaluate stored data and append deduplicated condition events. |
| `POST` | `/api/v1/terminal/events/seen` | Explicitly acknowledge event IDs. |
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

The current app includes descriptive signal diagnostics and legacy heuristic scanner checks; these do not establish institutional or calibrated validation. A true portfolio backtest can be added as a dedicated Backtest Lab without making the app heavy:

1. Define a strategy contract: universe, rebalance cadence, holding period, score threshold, top N, risk mode, regime mode, transaction cost, slippage, and benchmark.
2. Build a daily feature matrix using only data available at each signal date.
3. Rank the universe on each rebalance date, then enter at the next tradable price.
4. Track portfolio equity, positions, turnover, cash, sector exposure, beta, and drawdown.
5. Compare against SPY, sector-neutral ranking, and equal-weight S&P 500 baselines.
6. Report CAGR, volatility, Sharpe, Sortino, max drawdown, hit rate, average win/loss, alpha/beta, information ratio, exposure, and sample count.
7. Cache backtest results by config and data version so the UI stays fast.

## Deployment

The current app is a single-user local service. Authentication and access controls are required before exposing mutable journal, import, workspace and refresh APIs online. A hosting split would use:

- Backend: Render, Railway, Fly.io, or another Python/FastAPI host.
- Frontend: Vercel, Netlify, or another Next.js host.

For hosted deployments, set `ALLOWED_ORIGINS` on the backend to the frontend URL and set `NEXT_PUBLIC_API_BASE_URL` on the frontend to the backend URL.

### Legacy research and SEC continuity

The top-level **Legacy** tab (`/legacy`) links the earlier scanners, dashboards, manual market inputs, ticker options/LEAPS, lists, alerts and journals without replacing their stores or calculations. SEC Fund Filings is prominent there and remains at `/research/funds`: 26 managers, accession selection, original SEC/full-submission links, reconciliation, instrument filters, refresh and complete-submission import. Actual local SEC holdings access still requires a real contact email in `SEC_USER_AGENT`; do not infer holdings from a filing index. The recovered six-method screening guide records its unsupported historical labels rather than fabricate calibrated results. The existing FMP Move Finder now has an explicit manual UI entry and visible provider errors. See [Legacy feature audit](docs/LEGACY_FEATURE_AUDIT.md) for historical comparisons, endpoint continuity, dependencies and validation.
