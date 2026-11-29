# Evidence architecture

## Working implementation

```mermaid
flowchart LR
    C[UI or CLI command] --> J[Durable job record]
    J --> I[Bounded daily-bar ingestion]
    I --> Q[Exchange sessions and OHLCV checks]
    Q --> S[SQLite revisions and pinned snapshots]
    S --> F[One new baseline feature library]
    F --> O[Stored ranked observations]
    O --> L[Immutable shadow ledger]
    S --> V[Baseline diagnostics outside holdout]
    V --> T[Trial registry]
    L --> R[Score exact entry and exit sessions]
    S --> R
    R --> H[Model Health and Journal]
    L --> G[Lineage edges]
    T --> G
    S --> API[Local read endpoints]
    O --> API
    H --> API
    G --> API
```

## Ownership

| File | Responsibility |
| --- | --- |
| `evidence_store.py` | SQLite transactions, append-only records/revisions, indexed graph edges, jobs |
| `evidence_data.py` | Completed sessions, provider normalization, quality checks, versioned ingestion/readback |
| `evidence_research.py` | Causal baseline features, diagnostics, shadow capture, forward outcomes, grouped metrics |
| `evidence_api.py` | Versioned API, input validation, job dispatch, notes and local read views |
| `evidence_worker.py` | Same command pipeline for a terminal or an external scheduler |
| `EvidenceWorkspace.tsx` | Today, Data Health, Model Health and Journal; presentation only |
| `TickerEvidence.tsx` | Research-page evidence and explicit abstention |

## Storage and graph

`records` contains immutable snapshots, forecasts, outcomes, experiments, notes and command attempts.
`bar_revisions` stores only new/corrected rows and tombstones for vanished bars. A snapshot pins the
maximum revision ID and requested date bounds, so later vendor adjustments never overwrite an old
experiment. Initial-preview `bars` rows remain readable for the observations already recorded.
Unchanged refreshes reuse snapshots; an active-snapshot pointer allows reselecting an existing universe.

`edges` implements data, feature, signal, validation and feedback lineage with indexed SQL adjacency
queries. No graph database is needed. Forecast -> feature values -> dataset -> provider/quality;
forecast -> model/horizon/benchmark/cost model; forecast -> outcome -> outcome dataset;
forecast -> journal note; experiment -> data version/feature version. Queries have bounded depth/size.
Portfolio/execution graph nodes will be added only when those entities exist.

## Timestamp and return contract

- Price rows are daily exchange sessions, positive finite OHLCV, adjusted close required.
- Expected last session accounts for US holidays and early closes, plus 15 minutes publication time.
- Normalized data does not fill missing prices; those gaps are visible and prevent eligibility.
- Baseline features use adjusted closes, with explicit feature and data versions.
- Live shadow entry is the first session whose open is strictly after the actual creation timestamp.
- H sessions means entry at that open, exit at the Hth session close. Same rule in diagnostics.
- Returns use consistent adjusted open/close ratios; visible prices are raw recorded open/close.
- Default round-trip costs: 10 bps spread + 10 bps slippage + 5 bps fees. These are assumptions,
  not measured fills. Diagnostic costs are configurable and part of experiment identity.
- SPY uses the same entry/exit sessions. A missing exact stock/benchmark session blocks scoring.
- Forecast creation and scoring are idempotent. A later refresh cannot revise a forecast/outcome.
- Model-health hit-rate intervals use non-overlapping entry-date blocks, not individual ticker counts.
  Serial dependence between blocks can still make these intervals optimistic; no calibration claim is made.

## Validation boundary

The initial engine compares fixed rules at H={1,5,10,21,63}: no position, 12-1 momentum,
1-month reversal, 52-week-high proximity and volatility-scaled 63-session trend. It rebalances
equal-weight top-K portfolios at non-overlapping horizons, computes gross/net/benchmark returns,
and retains the full periods and parameters in an immutable report.

This is a diagnostic engine, not the master prompt's completed Phase 3. There is no fitted model,
purged CV report, CPCV, DSR, PBO, SPA, calibrated interval, or promotion override. Those fields are
unavailable and every verdict is INCONCLUSIVE. Current-universe bias remains explicit.
No endpoint can consume the reserved final holdout or approve a model/order in this release.

## Delivery and migration

The main navigation has four entries: Markets (S&P 500 and Nasdaq-100 tabs), Custom Lists,
Stock Research, and the requested Research Terminal. Today, full-market Alpha Candidates and the other research tools remain under More;
Model Health and Data Health are secondary home views. List dashboards, rankings and alerts share
one browser watchlist selection. All Journal is explicitly the global ledger. Ticker research remains
at `/research/{ticker}`. Old home-view links work and `/alerts` redirects into Custom Lists.
The six-formula checklist and its decision logic have been deleted. Browser watchlists/journals are
not automatically imported as live predictions.

### Shared market dashboard (2026-10-14)

`Dashboard.tsx` renders S&P 500, Nasdaq-100 and custom lists through the same seven backend
calculations. `market` and optional `tickers` scope existing endpoints, including CSV and directory.
Membership fingerprints isolate result caches; exact canonical ticker sets isolate shared price frames
and refresh deduplication. Changing lists or markets unmounts and cancels the prior dashboard requests.
No new quant library, endpoint or dependency was added for market selection. Views lazy-load existing
components and do not run the other markets in the background.

`nasdaq.py` validates the public current-membership table (100-110 securities, complete rows, no
duplicate canonical ticker). It uses ICB labels rather than relabeling them GICS. Membership failures
are 503, not fallback S&P data. Constituents are not point-in-time historical membership. The public
source is a fallback, not an exchange-certified feed. These dashboard scopes are independent of the
evidence engine's stored active universe; no new forecast or predictive claim is generated by this view.

The following measurements describe the earlier evidence-workspace migration, not the current tree:

| Measurement | Before this work | First implementation |
| --- | ---: | ---: |
| Production source LOC in measured app/service/component/lib scope | 17,838 | 19,940 (including formatted new UI) |
| API endpoints excluding auto docs | 19 | 26 |
| New production services/router/worker modules | 0 | 5 |
| Main workspace views | 7 legacy + research | 4 evidence + research; 7 legacy under menu |
| Durable datasets/forecasts/trials | 0 | SQLite |
| Direct backend requirement lines | 10 | 11 |
| Direct frontend runtime dependencies | 7 | 8 |
| Upstream calls for new read views | N/A | 0 |

This transition grows the codebase by about 2,100 lines. It is not the final slim-down; deleting
the old request-time scanners before equivalent stored features are tested would lose functionality.
Future pruning is gated by coverage and predictive-evidence results, not by an arbitrary line target.

The local database is 144 MiB after the full eight-year snapshot and two diagnostic runs.
The production build reports 90.3 kB first-load JavaScript for the home route and 114 kB for
research. Evidence views and the chart library are lazy-loaded. The eight-year bootstrap is
measured; a 20-year point-in-time backfill remains a later data milestone.

## Added research surfaces

### Fund filing disclosure layer (2026-10-15)

`fund_catalog.py` identifies 26 user-selected managers by CIK. `fund_filings.py` reads SEC submission
metadata and full submission documents on explicit refresh/first selection. It validates manager,
accession, dates, XML, units and cover totals, then aggregates disclosure rows by CUSIP, share class,
option side and share/principal unit. Calculations stay in the backend; the frontend only formats,
filters and paginates the stored results.

The existing SQLite evidence store holds immutable `fund_source` and `fund_report` records, with
`parsed_from` and `fetched_from`/`imported_for` graph edges. Settings contain recent-filing indexes and
active report pointers. Identical source content and parser version reuse the same record. Imported
submissions are labeled unauthenticated and cannot downgrade an SEC-downloaded accession.

Four API routes and one research subpage are added, with zero runtime dependencies or main-nav entries.
Catalog/detail GETs perform no upstream IO. A selected manager's refresh performs one index request,
up to two older-index requests if needed, and one complete-submission request, serialized below three
requests/second. Per-manager write locks prevent overlaps; archive denial backs off for ten minutes.
Documents are capped at 20 MiB. No all-manager background download or forecast is created.

SEC archive availability remains an external dependency. Missing contact configuration or archive
denial yields explicit partial availability (metadata only), while an existing dated report remains
visible with the failure. Complete-submission imports provide a transparent, manually sourced fallback.

### Research Terminal (2026-10-19)

`terminal_api.py` exposes 26 HTTP operations after the dated-source extension. `terminal.py` composes existing snapshots, decisions, model health,
indicators and the fundamentals adapter. It does not introduce another ingestion/ranking engine.
`terminal_methods.py` is a versioned explanation registry for eighteen method families and a glossary;
`terminal_rules.py` adds 43 rule-specific formulas, examples and parameter definitions.
The terminal is one route with seven internal sections; charts are lazy-loaded, and inactive ticker,
fundamental, disclosure and journal sections do not fetch data. There are no new runtime dependencies.

Context and ticker GETs are local reads with pinned `dataVersion`. A watchlist is a subset of that
snapshot, never an automatic fallback universe. The existing evidence command handles explicit refresh,
including single-ticker-plus-SPY loads. It updates the global active snapshot; older immutable snapshots
remain available. Existing journal GET now accepts a server-side ticker filter without changing note
or forecast storage. An unrecorded LONG SETUP is downgraded to WATCH in the terminal, with no plan.

New immutable kinds: `terminal_fundamentals`, `terminal_study_request`, `terminal_study_failure`,
`terminal_study`. Study identity pins data/method/holdout/rule/horizon/threshold/cost; graph edges link
the result to data and method. Studies are never inserted into `forecast` or counted as forward outcomes.
Current fundamentals retain retrieval time and field-level sources where available; publication time is
unknown and historical use is prohibited. No options quotes or public-tape entitlements are assumed.

`terminal_market` uses the same decision features for cached daily breadth/rotation, with bounded
history reads. `terminal_lab` supplies pre-holdout shape matches, calendar summaries and a rule feed.
`terminal_options` stores public research captures in `terminal_chain` with unknown quote/OI clocks;
book/surface/change/compare/archive/premium views all use this record. No signed dealer model is inferred.
`terminal_company` stores quarterly/earnings captures and capture comparisons, with nine screens over
the same records. Publication time and confirmed currency are unavailable, so these are display-only.
`terminal_workspace` keeps revisioned lists/pins in append-only records plus a mutable pointer, with
transactional conflict checks. Existing alert formulas emit deduplicated immutable observations;
explicit read markers are separate records. `terminal_insiders` accepts labeled manual Form 4 XML,
retains source hashes/raw XML and excludes unverified availability from historical use. No TRF tape.

The full source catalog, endpoint boundaries and 43-rule matrix are maintained in
`docs/RESEARCH_TERMINAL.md`; original research notes live under `docs/research/2026-10-18`.

The small historical-study layer uses shared indicators and adjusted OHLCV. It excludes the holdout
before indicator/label/bootstrap construction, aligns next-open to horizon-close on exchange sessions,
thins overlapping events and charges configurable costs. The unconditional comparison uses fixed
non-overlapping windows. Bootstrap uses NumPy resampling and linear quantiles over contiguous 5-session
return blocks, fixed seed, 1,000 paths and starting value 100. Bands describe simulated spread only.
These are descriptive trials, not purged CV, calibrated intervals, independent samples or promoted models.

## Next work, in dependency order

1. Verify historical membership against two dated sources, account for removed/delisted securities,
   and establish a supported Python/framework runtime. Backfill a representative universe.
2. Add dated corporate actions, point-in-time fundamentals/sectors/macro/events, licensed quote/OI
   clocks and historical options. Public captures already persist but do not meet those guarantees.
3. Add the proven purged-CV/statistical libraries after runtime compatibility review; implement
   baselines/model bake-off, trial-count-corrected tests, calibration and leakage adversarial tests.
4. Publish forecast distributions and allow promotion only after the complete checks pass.
5. Implement options/risk constraints and configure a paper broker once the account constraints are known.
6. Compare forward outcomes/fills, add drift/demotion policies, then consolidate the legacy screens.

Reference APIs reviewed: [purgedcv](https://github.com/eslazarev/purged-cross-validation),
[exchange_calendars](https://github.com/gerrymanoim/exchange_calendars), and
[yfinance download](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html).

## Dated public evidence extension (2026-10-20)

`public_evidence.py` is the shared bounded source-capture layer for allowlisted SEC companyfacts,
FMP quarterly statements/earnings/estimates/insider disclosures/actions/raw+adjusted prices,
FRED public CSV/API, and FINRA daily short-sale aggregates. It appends `public_capture` records
and source/failed-check edges to the existing SQLite store. Company, macro, corporate-action,
short-volume and insider report records link back to captures. SEC requests reuse the existing
fair-access lock; keys are server-managed and excluded from saved URLs/errors.

All new current/restated disclosures and macro/fundamental observations are explicitly display-only.
The exception is revised historical EOD prices: a bounded residual fallback joins FMP non-split raw
and dividend-adjusted observations on exact symbol/session, then passes the existing quality gates
before replacing a whole Yahoo series. Default cap is five symbols per evidence refresh (two
requests each); no cross-provider return-leg stitching or unadjusted-close-as-adjusted assumption.

Terminal GETs for `/macro`, `/activity/{ticker}`, `/actions/{ticker}` and `/insiders` read stored
records only. Explicit POSTs capture data; `/insiders/{ticker}/refresh` tries direct SEC then FMP.
Company GET/POST and shared boards reuse the extended field provenance contract. New UI Info
methods live in `terminal_methods.py`; source timestamps and access failures are displayed beside
values. `docs/DATA_COVERAGE.md` inventories primary and legacy source gaps and actual live access.
The terminal now has 26 HTTP operations. No runtime dependency or graph server was added.


### Targeted failed-history repair

`evidence_repair.py` reuses the same immutable snapshot persistence and normalization checks as
normal ingestion. The existing evidence command contract adds `repair-data` / `repairLimit`:
public retries only failed symbols (25-symbol batches), then paired FMP raw/dividend-adjusted
whole-series candidates, default maximum 60 failed symbols / absolute API limit 100. A ten-minute
fetch-work deadline, provider backoffs and job cooldown bound work. Ready histories, membership,
scope, benchmark, old price revisions, journal and risk/calibration gates are preserved.

`price_repair_attempt` records pin original/candidate quality and adoption. New snapshots link
back to their original dataset and source captures. The evidence GET expands only safe receipt
metadata for Data Health; raw response bodies and credentials are excluded. The CLI reads the
same backend dotenv configuration as the API. Data Health supplies the action and learning Info.

## Legacy preservation (November 6, 2026)

`/legacy` is a top-level navigation/reference hub over existing canonical workflows; `lib/legacy.ts` contains descriptions and links, not quant logic. SEC filings remain in the funds API/service and immutable EvidenceStore reports. Legacy Move Finder calls the existing backend API only on explicit scan. Historical scanner pages, browser list/journal stores and Terminal/evidence flows remain separate and runnable. One page and one small manual component added; no dependencies, endpoints or ranking engines added. See [continuity audit](LEGACY_FEATURE_AUDIT.md).
