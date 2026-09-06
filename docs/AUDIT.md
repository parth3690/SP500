# Evidence rebuild audit

Date: 2026-09-06. Baseline: the user's dirty working tree, not Git HEAD.
Branch: `codex/evidence-foundation`. Existing uncommitted work was preserved.

## Decisions carried forward

- Continue the authorized rebuild with a runnable research foundation; retain legacy pages during migration.
- End-of-day, long-only shadow observations. Broker, capital, account/tax rules and drawdown limits are unspecified.
- Use the existing Yahoo downloader as a clearly identified fallback. No paid data or broker orders.
- Reserve history from 2024-09-06 onward in the local store. Diagnostic return calculations exclude that interval.
- Do not claim a validated forecast, calibrated probability, or approved trade. All new decisions are NO TRADE.

## Claims versus code

| Claim or hypothesis | Actual evidence | Verdict |
| --- | --- | --- |
| Extreme option-return probability | `institutional_scanner._detect_convexity_alert` returns no alert; metadata disables it | Already fixed before this work; README was stale |
| Overlapping institutional samples | Loop advances 20 observations for a 20-day return; current minimum is 12, not the prompt's 20 | Overlap concern partly refuted; small sample and same-close entry remain |
| Calibrated confidence | `_compute_confidence` says it is a ranking heuristic; no reliability curve or Brier report | Not calibrated |
| Scenario validation | Normal draws around a stressed estimated backtest alpha distribution | Assumption stress test, not independent validation |
| No lookahead | Scores use historical slices, but entry uses the same close used to decide | Unexecutable close assumption; no untouched holdout or trial accounting |
| Bias-free universe | `sp500.py` fetches current constituents; no dated membership intervals | Survivorship bias confirmed |
| Adjusted history | Shared Yahoo fetch sets `auto_adjust=False`, then extracts `Close` | Old return calculations are not total-return/split-safe series |
| Nine independent models | All consume overlapping price/volume indicators; ML Alpha is a hand-weighted formula | No trained ML model or independence evidence |
| Six-formula screening | Bayes row is an RSI threshold; Markowitz row is a beta threshold; Ito/BS always need review | Removed from research page, including its suggestion logic |
| Option selection from actual IV | TypeScript helpers accept an annualized realized-volatility proxy and construct strikes/expiries | Not a chain-backed options engine |
| Live accuracy | Agent/watchlist histories arrive from browser state; no immutable prediction record | New server ledger added; old histories remain unmigrated |
| One source of truth | `screening.ts`, `optionSuggestions.ts`, and backend scoring overlap | New path computes on backend; legacy consolidation still required |

## Inventory and disposition

| Module(s) | Disposition and reason |
| --- | --- |
| `main.py`, `models.py` | KEEP during migration. 19 legacy endpoints; response contracts already have 62 regression tests. |
| `prices.py`, `cache.py`, `fmp.py` | MERGE around stored ingestion. Bounded Yahoo process isolation is useful; price fallback and TTL cache logic still serve legacy pages. |
| `sp500.py` | REWRITE historical-universe support. Current membership remains useful for today's display, not historical selection. |
| `indicators.py` | KEEP reusable vectorized indicator calculations as features. |
| `alpha.py` | MERGE feature/scoring logic into one validated ranking path. Its expected-return/confidence formula is not a measured forecast. |
| `institutional_scanner.py` | REWRITE validation and promotion checks. Keep its regression tests; scenario survival cannot establish an edge. |
| `nyse_smid_agent.py` | MERGE into a saved-universe view once universe/fundamental timestamps are available. |
| `agent_bot.py` | MERGE into stored forecasts, journal and data-backed summaries. Existing local history has no immutable creation guarantee. |
| `research.py` | KEEP chart/indicator/fundamental display; migrate heuristic outputs to features. Current fundamentals must remain display-only. |
| `movers.py`, `crossovers.py`, `rsi_scan.py`, `weekly_ma_scan.py` | MERGE into saved feature views. Retain existing UI until replacement coverage is tested. |
| `valuations.py` | KEEP display-only current valuations with provenance. Do not feed historical models without filing availability dates. |
| `market_conditions.py` | KEEP source coverage and manual input states; use dated stored observations before using macro in models. |
| `move_finder.py`, `multibagger.py` | REVIEW/CONSOLIDATE current descriptive screens; predictive utility has not been established. |
| `screening.ts`, `optionSuggestions.ts`, research option helpers | REWRITE in one backend options service after chain snapshots exist. The removed six-formula checklist depended on these heuristics, not on validation. |
| React tables, Recharts, Plotly charts | KEEP display coverage. Choose one charting library during cutover; deleting Plotly now would remove functioning candlesticks. |
| Standalone HTML and root scanner scripts | RETIRE only after confirming external users; they are outside the main Next/FastAPI route graph. |

Legacy API inventory: health, constituents, movers, movers.csv, crossovers, weekly-ma-watch,
four RSI scans, research/{ticker}, move-finder, alpha-candidates, alpha-watchlist,
institutional-scanner, nyse-smid-agent, agent-bot/run, multibagger/{ticker}, market-conditions/fetch.
Startup optionally preloads dashboard data; it is disabled by default. No nightly scheduler existed.

## Data flow and duplication

Before: browser -> FastAPI -> TTL cache miss -> Yahoo/FMP/FRED -> service math -> JSON ->
additional TypeScript option/screening math -> chart/table. Alpha, agent and institutional services
already share some `_score_core` calculations; they are not five entirely separate implementations.

After (new path): refresh command -> durable job -> bounded batch downloader -> exchange-session/
OHLCV checks -> immutable price revisions + snapshot -> shared features -> stored observations ->
forecast ledger -> mature outcomes. Read endpoints query local storage only. Legacy requests still
call third parties and are visibly separated under Market tools.

Measured directional overlap: 120 monthly decision observations across AAPL and MSFT, all before
the reserved holdout, encoded BUY=1 / SELL=-1 / NEUTRAL=0. Largest correlations:

| Pair | Pearson correlation |
| --- | ---: |
| Stat-arb / OBV | -0.761 |
| Stat-arb / ADX | -0.742 |
| Trend / ADX | +0.708 |
| Stat-arb / Stochastic | +0.674 |

This sample supports substantial shared exposure and opposing rules, not the claim that all nine
outputs are identical. It does not establish predictive value or justify deleting all nine blindly.

## Reproduction and runtime

Real Yahoo snapshot `984965d3d3b5e2bc31b46ddd`, completed session 2026-09-04:
10 explicitly selected stocks plus SPY; 22,132 bars, 11/11 ready, no detected gaps/invalid rows/outliers.
This was a smoke-test universe, not a representative historical S&P backtest.

| Reproduction | AAPL | MSFT |
| --- | ---: | ---: |
| Raw latest close | 319.970001 | 499.700012 |
| Adjusted close 2025-09-04 | 238.897491 | 503.824707 |
| Adjusted close 2026-08-06 | 312.140808 | 498.920746 |
| 12-1 momentum = end/start - 1 | 30.658889% | -0.973347% |

These manually calculated ratios match the persisted feature values. A separate call to the
configured FMP quote provider returned AAPL 319.97 and MSFT 499.70, both timestamped
1788552001 (2026-09-04 close), matching the stored raw prices to the cent. This checks two
latest prices, not the complete historical adjustment series.

- First real ingestion: 2.39 s; 50 new shadow observations (10 stocks x 5 horizons), zero outcomes yet.
- 25 baseline/horizon diagnostics: 13.03 s; all INCONCLUSIVE; final holdout excluded.
- Top-K=10 on a 10-stock universe holds every stock, so ranking baselines have identical portfolios.
  This diagnostic is plumbing verification, not evidence that four strategies have the same edge.
- Local overview: 89.48 ms first measured call, then 15.09-34.86 ms; one HTTP read measured 21.5 ms.
- Audit process peak RSS: 112.6 MiB including loaded bars and legacy feature-correlation work.
- New page loads: zero upstream market-data calls. Ingestion uses one batch per 50 symbols.
- Full current-universe run: 503 stocks plus SPY, 990,612 bars in 50.07 s. 479/504 (95.0%)
  passed all checks; 478 stock observations were published. 25 symbols were withheld for gaps,
  invalid rows, short histories or adjusted moves over 50% requiring review. These moves may be
  legitimate; they have not been independently adjudicated.
- Full-universe 25 diagnostics: 12.99 s, 50 total registered trials across the smoke and full snapshots.
  Combined ingestion/diagnostics approximately 63 s on this machine. No prediction was promoted.
- A repeat 10-stock refresh created zero duplicate forecasts. Total current shadow ledger: 150 observations.
- Full-dataset HTTP overview read: 58.2 ms. Cold/warm legacy page fanout and full-run peak RSS are
  still unmeasured; macOS denied the timing utility's system counter access.

## Tests and remaining risk

62 pre-existing backend tests passed before editing. Added tests cover exchange holidays/early
closes, timestamp-aligned entry, future-feature invariance, holdout exclusion, cost subtraction,
missing bars, split basis, immutable revisions, repeated capture/scoring, clustered outcomes,
job collisions, failed downloads and offline API reads. Browser checks cover the new views,
journal dialog, lineage, a real diagnostic chart and mobile overflow.

Final verification: 83 backend tests passed, production frontend build/typecheck passed,
desktop/mobile browser checks reported zero JavaScript errors and no page overflow. AAPL's
research page loaded successfully with all three Plotly charts. `git diff --check` passed.

Dependency inventory: FastAPI/Uvicorn, NumPy/pandas, yfinance, cachetools, httpx, lxml, dateutil,
dotenv; Next/React, clsx, critters, Recharts. Added pandas-market-calendars (and its calendar
dependencies) plus lucide-react. No database server or ML runtime was added. SQLite is standard-library.

`npm audit` initially reported 15 vulnerable dependency nodes (13 high). Compatible updates reduced
this to five high nodes: Next, its nested PostCSS, glob, and two ESLint-chain dependents. Resolving
the remainder requires a reviewed framework/tooling migration; this preview is local, not deployment-ready.
The Python 3.9 environment also emits the pre-existing LibreSSL/urllib3 compatibility warning.

Not completed: independently checked historical constituents/delistings, point-in-time fundamentals,
options/event ingestion, purged model validation and multiple-testing statistics, calibration,
model promotion, portfolio sizing, broker fills, paper-trading duration, and complete legacy cutover.
