# Legacy feature continuity audit

Audit date: November 6, 2026 (America/Chicago). Baseline: `4bbda34`, the last broad-dashboard commit before the evidence rebuild; inspected earlier app-route history back to `d4ce0f2`, including `fdfe49f` (Move Finder), `0045bb4` / `c8a07c2` (six-method guide), `0e92915` (Institutional), and `4bbda34` (NYSE SMID). Migration checkpoints: `bf3b8a0`, `811c743`, `8f991b1`; current committed baseline `6dcf9bf`. Existing uncommitted ticker-indicator/chart work was preserved.

## Findings and scope

The migration did not delete a historical app route or backend service file in the available Git history. `git log --all --diff-filter=D -- frontend/src backend/app` returned no deletions. This does not prove every behavior survived: component diffs show a removed screening guide, renamed claims, consolidated candidate cards and navigation changes. Every historical main API operation remains registered (table below). Historical pages initially lived inside a single home-page tab switch, so route count alone understates lost discoverability.

The home tab bar previously exposed Agent Bot, Institutional, NYSE SMID, Alpha, S&P dashboard, Indicators and Multibagger. They now remain runnable via `/?view=...`; most became More-menu options. SEC fund filings were added at `8f991b1`, rather than removed by AION-inspired terminal work, and remain under Stock Research → Fund Filings. Legacy is now a top-level destination at `/legacy`, with direct links and per-workflow method/source/freshness/limitation/validation details. No copied proprietary AION model is represented as Alpha evidence.

## Before/after capability map

| Capability | Evidence | Finding / action | Current usable destination |
|---|---|---|---|
| Alpha score, ranks, relative strength, filters, regime/risk, signal backtests, options, Ask Alpha | `4bbda34` and current `components/AlphaCandidates.tsx`, `services/alpha.py`, `lib/alphaAsk.ts` | Retained; top-level discoverability restored in Legacy | `/?view=alpha` |
| Alpha lists | component diff and `lib/watchlists.ts` | Merged storage helper; original `alpha-stock-lists-v1` retained; no data migration/reset | `/lists`, Alpha |
| Agent recommendations, alerts, tracking, forward journal | `components/AgentBot.tsx` unchanged since historical feature work | Retained; separate browser journal, not falsely merged with ledger | `/?view=agent` |
| Institutional backtests, stress simulations, gates, convexity | `components/InstitutionalScanner.tsx`, `InstitutionalCandidateCard.tsx`, backend scanner | Retained; duplicate cards consolidated; unsupported confidence wording corrected | `/?view=institutional` |
| NYSE SMID | same shared candidate card and `services/nyse_smid_agent.py` | Retained; scan is on demand, not auto-download | `/?view=nyse_smid` |
| Movers/date filters/sector tables/heatmap/CSV | current `Dashboard.tsx`, `MoversTable.tsx`, market API | Retained; one shared dashboard expanded to Nasdaq/custom scope | `/?view=sp500`, `/nasdaq`, `/lists` |
| Daily/weekly RSI, golden/death crosses, 200-day/200-week watches | `OversoldTable`, `OverboughtTable`, `CrossoverTable`, `WeeklyMaWatchTable`, corresponding APIs | Retained; moving-average alignment is not mislabeled as a fresh crossing | dashboard destinations above |
| Public conditions and proprietary manual inputs | `components/MarketIndicators.tsx`, `lib/marketConditions.ts` | Retained; separate from dated Terminal FRED sources | `/?view=indicators` |
| Ticker charts, custom dates, fundamentals, nine technical rules, options/LEAPS | diff `4bbda34..HEAD` for `app/research/[ticker]/page.tsx` | Retained; misleading IV/model labels corrected, not removed numerical functionality | `/research`, `/research/AAPL` |
| Six-method Quantitative Stock Screening | final component removed from ticker page between baseline and current | Historical guide restored at Legacy and linked from ticker page. Former composite live Pass/Fail/next-move output remains unavailable pending valid backend implementation; exact reasons below | `/legacy#screening-guide` |
| Explosive Move Finder | service/API introduced `fdfe49f`; no historical frontend caller found by `git log --all -S move-finder -- frontend` | Existing backend-only workflow exposed via manual Legacy scan. Missing FMP key / provider failures now return safe explicit errors, rather than an empty-success market conclusion | `/legacy#move-finder` |
| Multibagger quality/growth checklist | `components/MultibaggerScanner.tsx`, backend service | Retained | `/?view=multibagger` |
| SEC manager/13F catalog, periods and holdings | `fund_catalog.py`, `fund_filings.py`, `funds_api.py`, `research/funds/page.tsx`, tests | Retained; prominent direct Legacy access | `/research/funds` |
| Custom lists, quote/indicator alerts, acknowledgement receipts | `watchlists.ts`, `WatchlistAlerts.tsx`, `alerts_api.py` | Retained canonical flows linked; Terminal workspace/events and Agent journals remain distinct stores | `/lists`, `/alerts` |
| Today, Portfolio/Journal, Model/Data Health | `EvidenceWorkspace.tsx`, evidence backend | Retained; linked as current equivalents with lineage / NO TRADE gates | `/?view=today`, `journal`, `models`, `data` |
| Terminal ranks, market/sector context, ticker, History Lab, options, disclosures, desk/events, journal/health | `ResearchTerminal.tsx`, `TerminalModules.tsx`, terminal API/services | Retained; no new ranking/quant engine created | `/terminal` |

## Removed guide: recovery versus unsupported calculation

The former six-method table advertised Bayesian posterior, GBM, Itô/Greeks, Black-Scholes/IV rank, Markowitz correlation/Sharpe, and Monte Carlo probabilities. Inspection of `4bbda34:frontend/src/app/research/[ticker]/page.tsx` shows Bayes used RSI thresholds; Markowitz used beta; Itô and Black-Scholes always returned Review. GBM/Monte Carlo came from the existing client-side heuristic `lib/screening.ts`. Thus restoring the original headings and Pass/Fail as if they were calibrated results would manufacture evidence. Legacy preserves all six historical rules, identifies these mismatches, and links to current ticker/History Lab/option evidence. A numerical composite requires a backend implementation with true inputs and validation; it is visibly documented as unavailable, not silently omitted. Existing option heuristics and the shared legacy volatility helper are preserved; no new TypeScript quant logic was added.

## SEC continuity and actual local availability

Verified read-only local API on November 6: `/api/funds` returns 26 managers. `/api/funds/0002045724` lists seven filings and selected accession `0000935836-26-000418`; holdings are not loaded. Stored SEC index check is October 18, not fresh November evidence. The local response reports `contactConfigured=false` and explains the real `SEC_USER_AGENT` contact requirement. No identity was invented, no configuration credential printed, and no claim was made to have re-downloaded or authenticated the ambient SEC accession page.

The preserved UI supports manager/group/size search, accession/period selection, filing-index and full-submission source links, SEC download, bounded complete-submission import, holdings search, calls/puts/non-option filters, pagination, top weights, cover reconciliation and provenance. Live archive retrieval is blocked locally by missing contact configuration. Import remains possible from a real user-supplied complete filing; it is labeled user import, never SEC-authenticated. Refresh failures retain prior good reports. Backend tests verify identity/accession/period checks, amendment selection, aggregation, units, immutable hashes/lineage, mismatching index withholding, bounded documents and per-manager write locks. Existing browser tests verify load, options separation, reconciliation, filter, provenance, imports and error retention.

## API continuity inventory

These historical main-app operations all remain registered. Added funds/evidence/terminal/alerts routers are inventoried from current sources below; no new endpoint was required for Legacy.

| Method | Historical/current path | Handler |
|---|---|---|
| GET | `/health` | `health` |
| GET | `/api/constituents` | `constituents` |
| GET | `/api/movers` | `movers` |
| GET | `/api/crossovers` | `crossovers` |
| GET | `/api/weekly-ma-watch` | `weekly_ma_watch` |
| GET | `/api/rsi-oversold` | `rsi_oversold` |
| GET | `/api/rsi-overbought` | `rsi_overbought` |
| GET | `/api/rsi-daily-oversold` | `rsi_daily_oversold` |
| GET | `/api/rsi-daily-overbought` | `rsi_daily_overbought` |
| GET | `/api/research/{ticker}` | `research` |
| GET | `/api/movers.csv` | `movers_csv` |
| GET | `/api/move-finder` | `move_finder` |
| GET | `/api/alpha-candidates` | `alpha_candidates` |
| POST | `/api/alpha-watchlist` | `alpha_watchlist` |
| GET | `/api/institutional-scanner` | `institutional_scanner` |
| GET | `/api/nyse-smid-agent` | `nyse_smid_agent` |
| POST | `/api/agent-bot/run` | `agent_bot_run` |
| GET | `/api/multibagger/{ticker}` | `multibagger_scan` |
| GET | `/api/market-conditions/fetch` | `market_conditions_fetch` |

### `funds_api.py`

- `GET /api/funds` → `catalog`
- `GET /api/funds/{cik}` → `detail`
- `POST /api/funds/{cik}/refresh` → `refresh`
- `POST /api/funds/{cik}/import` → `import_report`

### `alerts_api.py`

- `POST /api/watchlist-alerts/scan` → `scan`

### `evidence_api.py`

- `POST /api/v1/evidence/commands` → `command`
- `POST /api/v1/evidence/sync` → `sync_evidence`
- `GET /api/v1/evidence` → `evidence_overview`
- `GET /api/v1/evidence/journal` → `journal`
- `POST /api/v1/evidence/journal` → `add_note`
- `GET /api/v1/evidence/lineage/{record_id}` → `lineage`
- `GET /api/v1/evidence/trials/{trial_id}` → `trial`
- `GET /api/v1/evidence/ticker/{ticker}` → `ticker_evidence`

### `terminal_api.py`

- `GET /api/v1/terminal` → `context`
- `GET /api/v1/terminal/ticker/{ticker}` → `ticker_detail`
- `POST /api/v1/terminal/fundamentals/{ticker}` → `refresh_fundamentals`
- `POST /api/v1/terminal/studies` → `run_study`
- `GET /api/v1/terminal/studies/{study_id}` → `get_study`
- `GET /api/v1/terminal/market` → `market`
- `GET /api/v1/terminal/company/boards` → `company_boards`
- `GET /api/v1/terminal/company/{ticker}` → `company`
- `POST /api/v1/terminal/company/{ticker}` → `company_refresh`
- `GET /api/v1/terminal/options/compare` → `options_compare`
- `GET /api/v1/terminal/options/{ticker}` → `options`
- `POST /api/v1/terminal/options/{ticker}` → `options_refresh`
- `GET /api/v1/terminal/workspace` → `workspace`
- `POST /api/v1/terminal/workspace` → `save_workspace`
- `GET /api/v1/terminal/events` → `events`
- `POST /api/v1/terminal/events/scan` → `events_scan`
- `POST /api/v1/terminal/events/seen` → `events_seen`
- `GET /api/v1/terminal/insiders` → `insiders`
- `POST /api/v1/terminal/insiders/import` → `import_insiders`
- `POST /api/v1/terminal/insiders/{ticker}/refresh` → `refresh_insiders`
- `GET /api/v1/terminal/macro` → `macro_evidence`
- `POST /api/v1/terminal/macro` → `refresh_macro`
- `GET /api/v1/terminal/activity/{ticker}` → `public_activity`
- `POST /api/v1/terminal/activity/{ticker}` → `refresh_public_activity`
- `GET /api/v1/terminal/actions/{ticker}` → `public_actions`
- `POST /api/v1/terminal/actions/{ticker}` → `refresh_public_actions`

## Data flow and persistence

Legacy is a navigation/reference hub and an explicit manual caller of the existing move-finder endpoint. All linked tools keep their existing data flow: provider adapters → cached backend services → current API → existing UI. SEC index/archive → bounded parser → immutable fund reports/lineage in EvidenceStore → funds API → original fund UI. The evidence pipeline remains ingestion → snapshots/QC → backend features/studies/validation → ledger/outcomes → API/UI. Browser-local stock lists and Agent journals retain their keys; Terminal workspace and evidence ledger remain separate. Opening Legacy alone performs no provider scans, SEC downloads, data repairs or mutation.

## Architecture size and completeness criteria

One new page (`/legacy`), one navigation-only feature catalog and one small manual Move Finder component; zero added endpoints, dependencies, ranking engines or option engines. No existing route/page/service removed. Shared scanner-card and list helpers remain canonical. Main-app HTTP operation count stays 19 (including `/health`; lifecycle hooks are excluded). New backend behavior is safe explicit error reporting for the existing FMP gainers endpoint.

Completeness means: every charter workflow mapped above; historical app/service deletions checked; historical main API set preserved; actual deleted guide documented and recoverable as reference; all original home tools directly reachable; SEC catalog/detail/source/refresh/import flows retained; mobile/desktop Legacy discoverability and SEC navigation tested; current Terminal and pre-existing uncommitted chart work preserved. It does not mean validating profitable models, unlocking paid endpoints, inventing missing SEC identity, implementing proprietary AION internals or silently reinstating false probabilities.

## Verification

Live data checks above are read-only; automated SEC writes use synthetic isolated fixtures, never the user's live ledger.

- Full isolated run `.nightly-reports/20261107T004627Z-618da6`: 213 backend tests and 8 runner tests passed; production frontend build and diff hygiene passed. Broad browser run: 74/76 passed; only the two desktop/mobile versions of the new alert-selector assertion failed. Both were corrected and passed in the focused run below. Across the broad run and corrected rerun, all 76 distinct browser cases have passing evidence; the initial failed run is retained for traceability.
- Final focused run `.nightly-reports/legacy-final-verification`: production build passed; all 12 desktop/mobile Legacy and fund cases passed (no skips or flaky cases). This includes prominent navigation, catalog count, selected accession, SEC original/full-submission URLs, refresh/import availability, non-AUM labeling, parser reconciliation, holdings filters and provenance, manager/period switching, refresh failure retention, blocked identity, invalid/valid submission import and persistence. The move-finder test proves no scan on hub load and a visible safe missing-provider error.
- The first broad-run version of the new move-finder assertion matched both the application alert and Next.js route announcer. It was corrected to scope the alert to main content; no implementation defect was found. The final focused run includes the corrected assertion and stronger SEC checks.
- Local `/legacy` returned HTTP 200 and was opened in the in-app browser; desktop preview saved to ignored `.nightly-reports/legacy-preview.png`. Both local preview ports 3002/8002 remained available. No live ledger refresh/import, credential edits, commits, pushes or deployments were performed by this task.

## Full-history and current file census

Parsed route decorators at all 19 revisions of `backend/app/main.py` across all local Git refs: 19 unique operations, 0 missing from current registration. This includes early revisions, not just the migration baseline. `git log --all -- frontend/src/app` reviewed page additions and home-tab history.

Current page files:

- `frontend/src/app/alerts/page.tsx`
- `frontend/src/app/legacy/page.tsx`
- `frontend/src/app/lists/page.tsx`
- `frontend/src/app/nasdaq/page.tsx`
- `frontend/src/app/page.tsx`
- `frontend/src/app/research/[ticker]/page.tsx`
- `frontend/src/app/research/funds/page.tsx`
- `frontend/src/app/research/page.tsx`
- `frontend/src/app/terminal/page.tsx`

Current service files (all inventoried, not claims of execution/validation):

- `backend/app/services/__init__.py`
- `backend/app/services/agent_bot.py`
- `backend/app/services/alpha.py`
- `backend/app/services/cache.py`
- `backend/app/services/crossovers.py`
- `backend/app/services/evidence_data.py`
- `backend/app/services/evidence_decisions.py`
- `backend/app/services/evidence_repair.py`
- `backend/app/services/evidence_research.py`
- `backend/app/services/evidence_store.py`
- `backend/app/services/fmp.py`
- `backend/app/services/fund_catalog.py`
- `backend/app/services/fund_filings.py`
- `backend/app/services/indicators.py`
- `backend/app/services/institutional_scanner.py`
- `backend/app/services/market_conditions.py`
- `backend/app/services/move_finder.py`
- `backend/app/services/movers.py`
- `backend/app/services/multibagger.py`
- `backend/app/services/nasdaq.py`
- `backend/app/services/nyse_smid_agent.py`
- `backend/app/services/prices.py`
- `backend/app/services/public_evidence.py`
- `backend/app/services/research.py`
- `backend/app/services/rsi_scan.py`
- `backend/app/services/sp500.py`
- `backend/app/services/terminal.py`
- `backend/app/services/terminal_company.py`
- `backend/app/services/terminal_insiders.py`
- `backend/app/services/terminal_lab.py`
- `backend/app/services/terminal_market.py`
- `backend/app/services/terminal_methods.py`
- `backend/app/services/terminal_options.py`
- `backend/app/services/terminal_rules.py`
- `backend/app/services/terminal_workspace.py`
- `backend/app/services/valuations.py`
- `backend/app/services/watchlist_alerts.py`
- `backend/app/services/weekly_ma_scan.py`
