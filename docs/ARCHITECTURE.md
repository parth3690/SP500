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

The main navigation now prioritizes Today, Journal, Model Health and Data Health. Ticker research
remains at `/research/{ticker}`. The seven old screens remain under Market tools and are marked
as unvalidated legacy research. The six-formula checklist and its decision logic have been deleted.
The old localStorage watchlists/journals are untouched and not automatically imported as live predictions.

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

## Next work, in dependency order

1. Verify historical membership against two dated sources, account for removed/delisted securities,
   and establish a supported Python/framework runtime. Backfill a representative universe.
2. Add dated corporate actions, fundamentals, sectors, macro and events; persist options chains.
3. Add the proven purged-CV/statistical libraries after runtime compatibility review; implement
   baselines/model bake-off, trial-count-corrected tests, calibration and leakage adversarial tests.
4. Publish forecast distributions and allow promotion only after the complete checks pass.
5. Implement options/risk constraints and configure a paper broker once the account constraints are known.
6. Compare forward outcomes/fills, add drift/demotion policies, then consolidate the legacy screens.

Reference APIs reviewed: [purgedcv](https://github.com/eslazarev/purged-cross-validation),
[exchange_calendars](https://github.com/gerrymanoim/exchange_calendars), and
[yfinance download](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html).
