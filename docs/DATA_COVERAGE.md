# Data coverage and access evidence

Reviewed 2026-10-20. This inventory covers primary pages, legacy tools and the independent
terminal. “Implemented” means a code path exists; “connected” below requires the bounded live
check. No access result is a promise about future provider uptime, other symbols or plan entitlements.
No paid subscription, vendor credential or sample market value was created.

## Access checked in this checkout

Checks used existing backend configuration without printing credentials. Raw captures, successful
observations and failed attempts persist locally in SQLite when refreshed in the app. Development
readiness checks use a temporary store; sanitized summaries are under the ignored
`.nightly-reports/data-coverage/`. Source check date: **2026-10-20**.

| Dataset | Bounded check | Status | Limits |
| --- | --- | --- | --- |
| SEC direct statements / insider / 13F archives | Configuration check | Contact not configured | `SEC_USER_AGENT` needs app name + real contact email. No identity invented; direct archive collection not claimed connected. |
| FMP quarterly income, cash flow, balance sheet | AAPL, two records per endpoint | HTTP 200, expected stable schema | Existing key works for those requests; coverage by ticker/period may differ. |
| FMP earnings / annual analyst estimates | AAPL, two records | HTTP 200 | Current estimates and dates; original dissemination clocks/revision history unknown. |
| FMP insider search | AAPL, two transactions | HTTP 200 | Provider-reported disclosure; SEC link not independently downloaded. Derivative classification unknown. |
| FMP non-split and dividend-adjusted daily prices | AAPL, 2026-10-15 through 2026-10-19 | HTTP 200, three rows each | Actual schema `adjOpen/adjHigh/adjLow/adjClose/volume`; raw vs adjusted datasets have separate meanings. Not executable quotes. |
| Public FRED CSV | WALCL, bounded recent window | Retrieved | Observation date and units retained. Latest revisions, not publication-time vintages. |
| Complete AAPL company capture | Live local API | 16 periods (latest 2026-06-27), 40 earnings events, 5 estimate periods | Partial status reflects unknown original publication clock and unavailable SEC identity, despite successful FMP rows. |
| All five public FRED series | Live local API | Retrieved | WALCL/TGA observation 2026-10-14; RRP/spread 2026-10-20; 10Y yield 2026-10-19. Dates differ intentionally. |
| FINRA consolidated file | AAPL, exact 2026-10-20 session | Valid matching row retrieved | Same-day publication may lag the market close; requested session never changes silently. An earlier session can be explicitly requested. |
| Company actions | Live local API, AAPL | 97 provider event records | Yahoo public path succeeded; FMP fallback implemented/fixture-tested, not needed by this live capture. |
| Insider collector | Live local API, AAPL | 100 FMP provider receipts | Direct SEC unavailable without contact. Incomplete first-page disclosures, no historical predictive use. |

## Whole-app gap inventory and decisions

| Original gap / module | Public source → FMP path | Current implementation / remaining limitation | Evidence date |
| --- | --- | --- | --- |
| Markets, Alpha, research daily bars and valuation columns | Yahoo daily prices/current company info → existing FMP EOD and ratio/quote adapters | Existing bounded retries/fallbacks retained. Current ratios are display-only. Index membership remains current Wikipedia, GICS vs ICB explicit. No invented constituent list on failure. | 2026-10-20 code review |
| Evidence/Today/Data Health daily-bar gaps | Yahoo adjusted OHLCV → new matched FMP non-split raw + dividend-adjusted EOD | At most five residual symbols by default, configurable 0–20; whole series replacement after quality checks, never partial return-leg stitching. Exact ticker/session joins. Snapshot and raw-capture lineage. Price gaps, outliers, stale SPY still block decisions. | 2026-10-20 schema check |
| Ticker terminal quarterly statements / nine boards | SEC companyfacts → FMP quarterly statements → Yahoo empty-family fallback | New per-field period/unit/currency/filing/source/capture evidence. US-GAAP USD direct 60–120-day durations; no YTD-to-quarter relabeling, no guessed Q4. Unknown/mixed currencies and nonconsecutive quarters cannot be aggregated. Full failed refresh preserves prior report and records attempt. EPS split normalization still unverified. | 2026-10-20 |
| Earnings and revision proxies in terminal / existing research | Yahoo public event dates when FMP empty; FMP earnings and annual estimates | Captured actual/estimated EPS, provider update date, current fiscal-year consensus. Capture changes require identical event dates. No original announcement/revision-time history or calibrated earnings strategy. | 2026-10-20 |
| Corporate action evidence | Yahoo actions first → FMP dividend/split families if empty | New dated display-only action viewer; no price rewriting or option deliverable approval. Units shown, dividend currency unconfirmed. Future scheduled dates are not completed payments. | 2026-10-20 |
| Insider receipts | SEC ticker/CIK → recent submissions → max five complete Form 4 archives; FMP insider search if none succeeds | New on-demand collector, safe bounded XML parsing, issuer check, SEC acceptance metadata where supplied, source hashes. Manual XML stays unauthenticated. FMP dates/links clearly provider-reported, incomplete history and derivative classification unknown. No scheduled background feed. | 2026-10-20 |
| 13F Fund Filings | SEC recent submissions + complete submissions, existing manual import | Reconciled real holdings only; contact gate remains. FMP company-level institutional percentages do not replace full manager reports or validate original 13F totals. No invented CUSIP-to-ticker or option strike mapping. | 2026-10-20 |
| Off-exchange blocks / leaderboard | FINRA consolidated TRF/ADF daily short-sale volume as **separate context** | New exact-completed-session aggregate view. A missing/unpublished file stays missing, including close-to-6pm-ET publication lag. Exempt volume already included. **Not** individual prints, blocks, short interest, net direction, unusualness or dealer ownership. Paid tape remains unavailable. | 2026-10-20 official docs |
| Global liquidity / macro risk | Public FRED CSV → configured official FRED API if CSV fails | New dated US Fed assets, TGA, reverse repo, 10Y yield and curve spread. Units/frequencies differ; never added as global liquidity. Current revisions display-only. No crash model fabricated. | 2026-10-20 |
| Legacy Market Indicators public conditions | Existing public FRED/API/CSV, public valuation source and Yahoo/FMP proxies | Existing yield curve, SLOOS, CPI/valuation, high-yield spread, Sahm and technical price conditions retained. Coverage summary is a heuristic, not calibrated confidence. | 2026-10-20 code review |
| Legacy proprietary Market Indicators | Manual authoritative source inputs | Conference Board confidence/equity expectations, sell-side allocation, LTG/M&A z-scores and proprietary stress index remain manual. Public FRED/credit conditions are separate named alternatives, not equivalent substitutions. FMP does not establish proprietary formula rights/history. | 2026-10-20 |
| Option chains / OI / IV surfaces | Existing Yahoo public chain captures | Explicit capture/archive/conditions work when Yahoo returns contracts. Source last-trade time is not quote time, OI date unknown; no official FMP stable chain endpoint established by reviewed docs. No bypass/scraping of private feeds. | 2026-10-20 docs review |
| Greeks / GEX / VEX / CEX / magnets / dealer positions | No sufficient authenticated public/FMP dataset | Remain unavailable. Modeled Greeks need matched quote/spot/event clocks and contract conventions; OI cannot reveal dealer ownership or sign. No synthetic dealer positioning. | 2026-10-20 |
| IV rank/percentile, bleed, historical option backtests | Forward public captures only | Need adequate dated comparable IV/quotes/spot/OI history, adjusted contract deliverables, costs and outcomes. A new current capture cannot reconstruct that history. All options remain ineligible / NO TRADE. | 2026-10-20 |
| Intraday profiles / tape / VWAP microstructure | No entitled dated intraday engine | Daily chart cannot produce intraday volume profiles. FMP offers entitlement-dependent intraday bars, but bars alone do not provide trade tape or validate a new intraday strategy; not integrated as a false substitute. | 2026-10-20 |
| Relative strength / breadth / rotation / macro price ratios | Shared adjusted price snapshot | Exact-session data required, no ETF/index substitutions. Equal-weight, current-member reconstruction, not weighted historical index or frozen past forecast. Missing loaded pair remains explicitly missing. | 2026-10-20 |
| History Lab / pattern matching / seasonality | Shared historical prices, fixed rules and pre-holdout studies | Descriptive next-open returns after assumed costs, baseline and overlap counts. Small samples/gaps/constant paths remain gated. Not purged model selection, calibration, original predictions or market-edge proof. | 2026-10-20 |
| Today/Research paper scenarios and legacy scanner forecasts | Existing backend fixed-rule diagnostics / unvalidated legacy heuristics | Data access cannot create calibrated probabilities, expected returns, DSR/PBO or final holdout evidence. New path retains cost gates, quality checks, abstention and explicit paper-only plans. Legacy scores/confidence remain labeled unvalidated. | 2026-10-20 |
| Journal/Model Health outcomes | Immutable forward records + matured realized prices | No backdated forecasts. Missing maturity sessions remain pending/unscored; no invented trades or forecasts for alternate vendor horizons. Final holdout remains reserved. | 2026-10-20 |
| Actual portfolio sizing / fills / broker exposure | No verified positions/account/fill feed | User workspace lists and journal are not broker holdings. Public/FMP market data cannot supply personal positions, risk budget or fills. No orders or position sizes fabricated. | 2026-10-20 |
| Alerts / custom lists / terminal workspace | Shared fresh prices + current stored fundamentals | Backend rules and source quality retained; no current fundamentals in historical decisions. Browser vs server lists are explicit. No closed-browser email/push service or authenticated multi-user hosting. | 2026-10-20 |
| Multibagger / agent catalysts / institutional ownership | Existing Yahoo/FMP fundamentals, estimates and 13F aggregates | Missing/nonpositive inputs remain absent; ownership quarter/capture dates are not transaction dates. Proprietary catalyst timing, institutional intent and confidence cannot be inferred from current aggregates. | 2026-10-20 |

## Contracts and storage

- Source captures: `public_capture`, append-only content/version, allowlisted URL/parameters,
  `createdAt` (request/check start), `ingestedAt` (end), `availableAt=null`; SEC acceptance metadata is stored separately and does not establish exact public dissemination time. API keys never enter URLs saved to records or error text. Source values
  are normalized with finite-number checks. Provider errors are sanitized and dated.
- Company fields: `periodEnd`, optional `periodStart`, source `filedDate`, provider accepted metadata,
  `unit`, `currency`, `observedAt` (source retrieval/check), source URL and raw capture version.
  These are current/restated records, **historicalUseAllowed=false** even if filed date exists.
- Daily prices are the exception: explicitly identified revised historical EOD raw/adjusted series
  may pass existing session/OHLCV/coverage tests into pinned historical price snapshots. This does
  not certify point-in-time first-published prices, membership or fundamentals.
- New source reads do not fetch upstream data. POST refreshes are serialized by the terminal
  provider lock; source HTTP traffic is bounded, cached (six hours statements; one hour FRED/FINRA;
  15 minutes EOD), retried once for network/5xx only, with 10-minute failure/rate/access backoff.
  Auth/entitlement failures are not bypassed. Existing SEC requests share their existing throttle.
- New macro, actions and FINRA modules have backend-defined Info methods, numerical examples,
  dates, source links, assumptions and limitations. Company receipts show per-field evidence;
  insider collection distinguishes direct SEC, FMP provider, and manual receipt authenticity.
- These paths add no runtime dependency, order execution or model promotion. Local data remains
  in ignored SQLite; no source content/credentials are seeded into Git.

## Primary source references

- [SEC data APIs and XBRL unit/duration semantics](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
- [SEC fair access](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)
- [FMP stable endpoint directory, parameters and schemas](https://site.financialmodelingprep.com/developer/docs)
- [FRED WALCL source, units and observation frequency](https://fred.stlouisfed.org/series/WALCL)
- [FINRA daily files, format and posting window](https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files)
- [FINRA field layout (short exempt is a subset)](https://www.finra.org/sites/default/files/DailyShortSaleVolumeFileLayout.pdf)
- [Cboe quote-table access notice](https://www.cboe.com/delayed_quotes/PRO/quote_table)
- [FINRA short-sale volume vs short interest](https://www.finra.org/investors/insights/short-interest)

## Local activation and verification

The Alpha backend was restarted on `http://127.0.0.1:8002` for this implementation; the existing
frontend at `http://127.0.0.1:3002/terminal` runs with that explicit API base. The frontend process overrides its API base with
`NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8002`. The same base URL was aligned in the private
`frontend/.env.local` for subsequent restarts; other private settings were preserved and none
were copied to documentation or source. Default documented
first-setup ports remain frontend 3000 / backend 8000. Source capture POSTs returned HTTP 200;
missing source access is represented inside their payload and is not a claim of all-source coverage.

A necessary active-universe price refresh was subsequently completed using existing Yahoo batch limits and the five-symbol FMP fallback cap. No trading action, commit or push was performed.

The initial broad-market snapshot was dated 2026-10-16. A necessary active-universe refresh
completed in 74.85 seconds, preserving current S&P 500 scope and repairing four histories through
the standard five-symbol automatic fallback. It initially produced 452 ready stocks plus SPY.

An explicit targeted `repair-data` job then checked **all 51 failed symbols**, public Yahoo first
then entitled FMP, without re-downloading the other 452 stocks or changing membership/settings.
It completed in **96.04 seconds**, repaired **36** whole histories through FMP, and activated
snapshot **`9d5f0bcca803e12b47dbb02c` as of 2026-10-20**. All 504 requested instruments have stored
series; **489 pass** (488/503 stocks plus SPY), **97.0%** overall. No attempt was skipped or stopped
by the work limit, rate limit or entitlement failure. These are dated snapshot results, not permanent
coverage guarantees. Original snapshots and all failed candidate checks remain immutable.

The default automatic fallback's five-symbol limit is a safety setting, not an external blocker.
The separate targeted repair operation has an explicit default 60-symbol / API maximum 100-symbol
work limit, ten-minute fetch-work deadline (bounded in-flight requests can finish later), provider
backoff and a ten-minute job cooldown. It preserves the active scope and adopts only whole series
that pass every original check. It never manufactures data, fills returns across providers, or
changes thresholds. Data Health now exposes the action, learning Info and dated source/candidate
receipts, including successful transport with failed quality checks. No new HTTP endpoint or
runtime dependency was required; the existing command contract was extended.

### Exact remaining 15 histories (2026-10-20)

| Primary constraint | Count | Symbols / observed evidence | Repair feasibility after both providers |
| --- | --- | --- | --- |
| Adjusted daily moves above 50%, flagged for review | 10 | APA, BE, CVNA, ECHO, GL, MRNA, OXY, PCG, HOOD, TRGP. Both source histories retain the flag; PCG has two flagged moves, the others one. | Data exists; current unchanged QC requires review, not an untested API fallback. No price jump was deleted, rescaled or waived just to raise coverage. |
| Fewer than 253 usable observations | 4 | FDXF 102; HONA 89; Q 247; VYLR 14. Same usable counts from Yahoo and FMP. | Cannot establish the required baseline with these histories; no predecessor, alternate listing or pre-listing series substituted. |
| Extensive invalid/gappy OHLCV | 1 | FERG: selected Yahoo history has 328 invalid rows / 327 missing sessions; FMP candidate has 327 invalid rows / 326 missing sessions. | FMP improves one row but still fails full quality; original remains selected and gated. No interpolation or venue substitution. |

The primary groups above are disjoint. GL also has one invalid/missing latest Yahoo row (selected
as-of 2026-10-19); its FMP candidate reaches 2026-10-20 with 2,009 usable rows but still has the
large-move flag. The UI repair receipt explicitly shows that available dated alternative and why
it was not adopted as a whole eligible history. This is not described as unavailable FMP access.

Sanitized per-ticker original/public/FMP checks and source IDs are retained in
`.nightly-reports/data-coverage/targeted-repair-results.json`, `price_repair_attempt` records, graph
edges and the Data Health receipts. All 51 candidates had successful source retrieval; 15 failed
quality/history checks, with zero unattempted symbols. The active UI shows snapshot and expected
session both October 20; the stale-snapshot gate is resolved. NO TRADE remains because live
calibration/executable quote/event/risk eligibility is not established. No final holdout evaluation
or model promotion was run.

## Regression verification (2026-10-20)

- Full isolated nightly pass after targeted repair: **209 backend tests, 72 desktop/mobile browser
  cases, eight runner tests, production build and diff hygiene**. Report:
  `.nightly-reports/20261020T213817Z-06c2b9/`.
- Final safe-receipt UI rerun: **28 source/repair backend tests, ten desktop/mobile source/repair
  browser cases and production build passed**. This includes one new receipt-metadata test,
  bringing distinct backend coverage to **210**. Report:
  `.nightly-reports/data-coverage/final-verification/`.
- The date-only regression preserves `2026-11-02 (time unknown)` rather than displaying the
  previous local evening. Source acceptance metadata stays separate from unknown dissemination
  time. Live UI independently confirmed the corrected date and active October 20 snapshot.
- Synthetic regression evidence and live source/repair results are separate. Neither establishes
  a predictive edge, calibrated probability, executable quote or portfolio return.
