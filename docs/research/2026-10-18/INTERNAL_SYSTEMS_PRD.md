# Alpha internal research system product requirements

Draft for one retail trader. Build an independently implemented, evidence-driven research workflow informed by observed platform functionality, rather than a replica of proprietary scoring. Current Alpha repository implementation has not been audited; all implementation gaps and effort estimates remain provisional. Functional discovery is tracked separately in AION_COVERAGE.md.

## Product outcome

The trader can identify a small set of validated opportunities, understand their data and model evidence, assess costs and portfolio risk, and learn from outcomes. Every feature must improve a measured forecast, reduce measured risk/cost, improve traceability, or shorten the decision workflow without contradictory signals. No qualifying opportunity means NO TRADE. A large catalog of indicators is not success.

## Five user surfaces

| Surface | Main decision | Required contents |
|---|---|---|
| Today | Is there an actionable opportunity under today's risk budget? | Eligible signals, horizon, expected net excess return, reason codes, market context, freshness, risk budget and NO TRADE |
| Ticker | What supports or contradicts this idea? | Forecast distribution, evidence and baselines, calibrated probability when eligible, data health, company/earnings, options/risk tabs and historic cases |
| Portfolio and Journal | What risk is already held and what happened? | Ideas/positions, estimated and actual costs, factor/sector exposure, decisions, realized outcomes and notes |
| Model Health | Should these forecasts still be trusted? | Frozen forward ledger, reliability, Brier score, calibration, discrimination, IC, net excess return, drift and promotion/retirement history |
| Data Health | Can the input support this decision? | Source/field freshness, coverage, quality failures, adjustments, ingestion status and lineage |

## Shared backend architecture

Keep FastAPI and Next.js. Compute quant logic in backend services: ingestion → versioned storage → feature registry/graph → labels → models → validation → signal ledger → risk/portfolio → scoring → API → UI. Start with DuckDB/Parquet or SQLite/DuckDB where appropriate; no graph database, streaming bus or separate scanner microservices initially. Use scheduled jobs with explicit dependency manifests, immutable run IDs, trading calendars, idempotent writes and retry/backoff. Frontend manages interaction state and renders backend results.

One feature library, ranking engine, options engine, validation engine and signal ledger serve all pages. Separate data/event time, observation time, availability time, ingestion time and displayed as-of time. Join only information available at the decision time. Snapshot sector/universe membership and weights as effective-dated records. Pin all output lineage to raw payload checksum, source, adjustment policy, feature/model/calibration/cost versions and validation report.

Store graph edges as from_type, from_id, relation, to_type, to_id, as_of and metadata in append-only tables. Support lineage, feature dependency/duplication, signal production, validation/promotion, portfolio risk and feedback graphs. Every displayed forecast must answer which input/run/model produced it and which realization scored it.

## Prioritized functional requirements

### P0 reliable data and research contracts

Ingest adjusted daily OHLCV with raw-price retention, splits/dividends, trading calendar, symbol history and benchmark/sector series. Add point-in-time membership where licensed; otherwise label current-universe analyses and prohibit unqualified historical strategy claims. Capture source rights, latency, historical depth, corrections, retention and rate limits. Fundamentals require report-period and publication/availability timestamps; latest fundamentals are display-only until point-in-time history exists. Missing price, stale benchmark, incomplete adjustment or entitlement failure becomes an explicit unavailable reason, never zero or a silently retained current value.

Acceptance: fixture histories covering splits, delisting, holidays and missing bars reproduce returns; no future-availability record can enter historical features; all displayed series carry provenance and quality status; rerunning a pinned manifest yields identical dataset and features.

### P0 immutable forecasts and evaluation

Create ledger record before showing any recommendation: signal_id, ticker, created_at, model_version, feature_version, data_version, horizon_days, action, probability, expected_excess_return, entry_price, benchmark_price, cost_estimate, regime, risk_mode and status. Add decision/entry times, probability eligibility, report IDs, universe version, reason codes and forecast quantiles. Probability is null until an out-of-sample calibration artifact supports its specific model/horizon/cohort. Store historical recomputations as separate research artifacts; never overwrite original forecasts.

Score at 1/5/10/21/63 sessions with realized stock/SPY/sector return, MAE/MFE, net return, hit/miss and calibration bucket. Pending, suspended, delisted and invalidated outcomes remain visible; no deletion of losers. Define next-tradable-price entry and consistent benchmark timing before evaluation. Reconcile actual fills separately from forecast outcomes.

Acceptance: replay cannot change frozen prediction; scoring is idempotent; future horizon is pending rather than zero; identical signal repeated on refresh is not double-counted; revised source data preserves original score plus revision audit.

### P0 leak-safe validation and trading gates

Compare historical base rate, cash/NO TRADE, benchmark and simple momentum/logistic baselines before complex models. Use rolling or anchored walk-forward splits, purging and embargo for overlapping labels, independently fitted transforms per fold, grouped/blocked uncertainty estimates and effective independent sample size. Record every trial and failed experiment. Reserve final holdout for one serious evaluation. Evaluate sample-size stability, sector/regime breakdown, discrimination, proper scoring, reliability and economic performance.

Costs include bid/ask spread, slippage, commissions/fees, turnover and, when relevant, borrow/funding. Options require executable bid/ask assumptions, contract multiplier, liquidity, exercise/assignment, early exercise/dividend, expiry and roll costs. Do not report mid-price option marks as tradable profits. Show cost stress scenarios and gross/net separately.

NO TRADE gates: bad data, insufficient out-of-sample evidence, unsupported probability, stale model, insufficient independent sample, net expected edge below hurdle, risk breach or unavailable executable instrument. All gates return machine-readable reason and user-readable explanation. Hurdles are pre-registered per experiment, not tuned after viewing holdout.

Acceptance: adversarial leakage tests fail when features are shifted forward; model promotion requires baseline comparison and costs; UI cannot render an unsupported probability or recommendation; signal/model demotion stops new actionable output while preserving history.

### P1 market context and discovery

Consolidate macro ratios, liquidity, breadth, stress/extremes, trend/momentum and regime into a context section. Profiles explicitly distinguish equal-weight and cap-weighted baskets. Relative strength supports global and sector ranking, accelerating/decelerating changes, sector participation/rank flow, constituent receipts, historical dates and ticker search. Use one feature registry to identify duplicated information across indicators, consensus, ranks and cones. Context does not become an actionable signal until incremental net predictive or risk benefit is shown.

Acceptance: every sector move links to members causing it; historical membership policy is stated; rank percentiles are not labeled probabilities; changing a horizon/profile refreshes all dependent cards consistently; unavailable intraday profiles are disabled with reasons.

### P1 ticker evidence and fundamentals

One ticker workspace combines ranking history, price/volume, forecast and baseline distributions, quarterly/TTM statements, valuation, leverage, cash flow and earnings events. Distinguish reported historical data from current estimates. Growth/value/margin/turnaround boards are filters of the same company table, not separate engines. Machine news tone is optional and explicitly unreviewed; add only if it improves measurable workflow.

Acceptance: fiscal quarters/half-years and same-period growth align; restatements retain availability history; missing estimates do not silently fall back without labeling; historical forecasts do not use current statements.

### P2 options research and premium conditions

Provide book, strike/expiry surface, flow/change, comparison and historical snapshot views inside Ticker. Model GEX/VEX/CEX as explicitly assumed dealer-position estimates. Show OI date, quote time, spot time, contract filters, sign convention and no-flip/unavailable states. Distinguish gamma regime from directional forecast. Rich/cheap screens expose delta, expiry, OI, spread, IV/RV, provisional IV rank, earnings and underlying deterioration. Show multiple structures only after executable costs and maximum risk are available. Reference-strike holding statistics must never be presented as win rate or option P&L.

Acceptance: complete archived input recreates exposure; compare up to four instruments from consistent timestamps; stale chains cannot produce actionable output; absent IV history is provisional; cheap/rich rankings say which conditions failed; cash-index/ETF and adjusted-contract differences are explicit.

### P2 analogue and rule research

Offer configurable technical events, fixed-rule signal records, matched-path views, cross-asset follow-through and seasonality inside the evidence workspace. Parameter search is registered as trials; show baseline uplift, full distribution, count, overlap-adjusted sample, uncertainty and pending outcomes. Separate event occurrences from independent episodes and tradeable strategies. Cash indexes show changes, not investment returns. No occurrence count or hit rate becomes a forecast without forward validation.

Acceptance: event definitions/version are displayed; ongoing states versus first-crossing events differ; no volume scan on a no-volume index; cross-asset join reports unmatched dates; selection filters and excluded years remain in export manifest; fewer than an agreed independent sample does not support precise certainty.

### P2 flow and disclosures

Use entitled off-exchange prints and public SEC Form 4 disclosures as evidence, with TRF venue limitations, size/notional floor, stock-relative baseline, delay, report/transaction dates, role filters and rejected-filing QC. Do not infer buy/sell from anonymous prints or equate financing purchases with open-market discretionary buys.

Acceptance: every row links to receipt/filing; baseline history begins when available; unusualness reports sample size; rejected and missing records are counted; historical models use filing availability time.

### P1 workflow, alerts and preferences

Server-persisted watchlist and journal; optional configurable Today cards after the five-page core works. Saved views and filters sync with revisioned backup/export. Alerts are event records emitted from immutable forecast/model state transitions, not rewritten retrospective history. Read/unread updates are explicit, idempotent and separate from reading data. Notifications opt-in, throttled and deduplicated; no trading action attached. Export exact inputs/versions with any image or table.

Acceptance: read-only fetch does not clear unread status; no duplicate alert per transition; retention/recovery works across devices; card components reuse canonical backend payload; no settings mutation on navigation.

## Feature decision matrix

| Function family | Internal decision | Evidence needed before promotion |
|---|---|---|
| Data quality/lineage | Build first | Reproducibility and failure visibility |
| Forecast ledger/scoring/health | Build first | Frozen outcomes and calibration |
| Rank/breadth/sector flow | Merge into discovery | Incremental benefit versus simple momentum |
| Many indicator cards/consensus | Consolidate as features | Dependence analysis and out-of-sample uplift |
| Tail-risk/regime/macro | Research then gate | Drawdown/cost benefit across regimes |
| Fundamentals/earnings | Build evidence layer | Point-in-time availability for predictive use |
| Simulation cones | Defer actionable use | Empirical quantile coverage and baseline score |
| Options exposure/premium | Conditional on licensed data | Executable costs, assumptions and stability |
| Analogues/fractals/seasonality/Quant | Research workspace | Multiplicity/overlap-adjusted uplift |
| Blocks/insiders | Optional context | Data rights, delay and incremental value |
| Custom desk | Defer | Workflow speed without duplication |
| Alerts/watchlist/journal | Build shared workflow | Immutable transitions and persistence |
| Separate copycat scanners | Avoid | Consolidate into shared engines |

## Source and operating dependencies

Prepare source-selection records for prices/corporate actions/delistings; point-in-time fundamentals/estimates/earnings; options chain/OI/Greeks/history; TRF prints; SEC filings; macro/liquidity releases; and news. Each record needs provider, provenance, personal-use/derived-data permissions, storage/redistribution rights, history, latency, failure policy and actual quote. No monthly dollar budget is invented here; cost estimate is blocked until provider selection. AION access is reference research, not permission to copy its data or proprietary algorithms.

Daily first; intraday is a later budget/evidence decision. Measure ingestion completion, stale data, run duration, row coverage, API latency, failures, storage, provider spend and endpoint/page/dependency counts. Establish measured service objectives after initial benchmark; avoid fabricated runtime promises. Release using feature flags and shadow results, preserve old runnable flows until replacement passes contract and user acceptance checks.

## Completion conditions

New recommendations have lineage, frozen forecasts and validated probability eligibility; expected returns have explicit net-of-cost versions; every model has baseline and validation report; failed experiments are retained; models can be demoted automatically; user can select NO TRADE; outcomes can be reproduced from pinned inputs; documentation matches actual delivered behavior. Repository audit must reconcile this plan with existing code before implementation scope is finalized.

## Requirement identifiers and portfolio controls

| ID | Requirement | Priority | Dependency | Testable acceptance |
|---|---|---|---|---|
| DATA01 | Effective-dated prices/actions/calendar/universe | P0 | Source rights | No future availability in historical query; split/delisting fixtures reproduce |
| DATA02 | Independent source clocks/QC/partial-data states | P0 | DATA01 | Every field-group has source/as-of/freshness; missing field cannot become zero |
| LINE01 | Reproducible runs and typed graph lineage | P0 | DATA01 | Every forecast resolves to inputs/model/report/cost; pinned replay matches |
| LEDG01 | Append-only forecast before display | P0 | LINE01 | Refresh idempotent; old forecasts immutable; recomputations separate |
| COST01 | Versioned executable cost assumptions | P0 | DATA01 | Gross/net reconcile under spread/slippage/fees and stress; missing cost blocks action |
| VAL01 | Purged/embargoed walk-forward baseline evaluation | P0 | DATA01/COST01 | Train-only transforms; overlap-aware uncertainty; all trials retained |
| CAL01 | Cohort/horizon calibration eligibility | P0 | VAL01 | Unsupported probability null; reliability/proper scores and report linked |
| SCORE01 | Mature outcomes/MAE/MFE/benchmarks | P0 | LEDG01 | Pending stays pending; score once; corrections append |
| GATE01 | NO TRADE and promotion/demotion | P0 | VAL01/CAL01/COST01 | Every rejection has reason; failed gates cannot produce active idea |
| RISK01 | Portfolio budget and scenario sizing | P1 | GATE01 | All budget limits enforced before proposed sizing; no execution |
| DISC01 | Unified rank/sector/breadth context | P1 | DATA01/LINE01 | Same rank definition across pages; today's-member histories labeled |
| TICK01 | Consolidated ticker fundamentals/earnings/evidence | P1 | DATA01 | Availability dates and quarter conventions explicit |
| OPT01 | Options snapshots and condition receipts | P2 | Entitled chains/COST01 | OI/quote/spot times separate; no spread means research-only |
| HIST01 | Analogues/seasonality/rules research | P2 | VAL01 | Baseline, overlap, sample/trial count and pending states always visible |
| FLOW01 | TRF/disclosure context | P2 | Entitled tape/SEC | No inferred direction; filing available-at and rejected QC retained |
| WORK01 | Synced journal/watchlist/event alerts | P1 | LEDG01 | Reading does not mark seen; opt-in notifications; deduplication |
| OPS01 | Instrumented jobs/latency/recovery | P0 | All vertical slice services | Failures observable; no silent stale fallback; tested restore |

RISK01 calculates research sizing from user-configured equity, cash, maximum gross/net exposure, per-idea risk, sector/factor concentration, correlated clusters and liquidity participation limits. Start with conservative capped equal-risk or volatility sizing; do not add unconstrained portfolio optimizers. Do not use Kelly sizing based on uncalibrated probabilities. A proposed quantity is the minimum allowed by the risk budget, liquidity and instrument constraints, rounded down; if none is feasible, return NO TRADE with the limiting constraint. Risk thresholds are user policy, not inferred from vendor posture labels.

For stocks, show notional, volatility contribution, factor/sector loading, gap-risk scenarios and liquidity days-to-exit. Stress historical and hypothetical joint shocks, not just individual stop distances; stops do not cap gap losses. For options, show contractual maximum loss where bounded, premium at risk, delta-equivalent exposure, gamma/vega/theta, expiry/assignment/dividend risks, concentrated expiry buckets and liquidity cost. Undefined-risk structures remain unavailable in the first release. Reconcile positions/fills manually or through a read-only broker import before sizing; stale positions block portfolio-aware action. Never place orders in this project scope.

Acceptance tests include two positively correlated ideas breaching aggregate risk despite passing individual limits; a gap exceeding stop distance; illiquid contract and missing spread; option multiplier/adjusted contract; cash exhaustion; expired idea; partial fill; stale portfolio; and rounded size becoming zero. Every scenario returns the binding limit and input versions.

## Proposed data contracts

Illustrative records below are internal designs, not observed vendor schemas or actual trading advice. Decimal returns use fractions, monetary fields carry currency, times are UTC instants with venue calendar IDs. All primary IDs are opaque internal keys; examples use readable labels. SQL tables may normalize nested objects.

```json
{
  "data_snapshot": {
    "snapshot_id": "prices-run-example", "source_id": "licensed-provider",
    "dataset": "daily_adjusted_bars", "instrument_id": "equity-example",
    "event_session": "2026-10-16", "available_at": "2026-10-16T20:15:00Z",
    "ingested_at": "2026-10-16T20:16:00Z", "source_as_of": "2026-10-16T20:00:00Z",
    "calendar_id": "XNYS", "adjustment_version": "actions-v1",
    "universe_version": "membership-v1", "payload_hash": "checksum",
    "quality_status": "usable", "quality_failures": [], "license_policy_id": "personal-research"
  },
  "feature": {
    "feature_id": "momentum-21-example", "feature_version": "v1",
    "instrument_id": "equity-example", "decision_at": "2026-10-16T21:00:00Z",
    "name": "return_21_sessions", "value": 0.02, "unit": "fraction",
    "lag_sessions": 1, "lookback_sessions": 21,
    "snapshot_ids": ["prices-run-example"], "transform_fit_id": "fold-2-fit",
    "availability_check": "passed", "missing_reason": null
  },
  "forecast": {
    "signal_id": "forecast-example", "ticker": "EXAMPLE", "instrument_id": "equity-example",
    "created_at": "2026-10-16T21:00:00Z", "decision_at": "2026-10-16T21:00:00Z",
    "model_version": "baseline-v1", "feature_version": "v1", "data_version": "prices-run-example",
    "horizon_days": 21, "horizon_unit": "trading_sessions", "action": "NO_TRADE",
    "probability": null, "probability_status": "uncalibrated", "calibration_report_id": null,
    "expected_excess_return": 0.002, "entry_price": null, "benchmark_price": null,
    "entry_policy_id": "next-open-v1", "benchmark_id": "SPY",
    "cost_estimate": 0.003, "cost_model_id": "stock-cost-v1",
    "regime": "unknown", "risk_mode": "research", "status": "pending_entry",
    "validation_report_id": "validation-example", "gate_reasons": ["NET_EDGE_BELOW_HURDLE"]
  },
  "validation": {
    "report_id": "validation-example", "trial_id": "trial-example", "model_version": "baseline-v1",
    "dataset_manifest_id": "manifest-example", "split_policy_id": "purged-embargo-v1",
    "training_end": "2025-12-31", "validation_start": "2026-02-01", "validation_end": "2026-06-30",
    "purge_sessions": 21, "embargo_sessions": 21, "raw_n": 1000, "effective_n": 80,
    "metrics": {"auc": null, "brier": null, "net_excess_return": null},
    "metric_status": "example_unmeasured", "baseline_report_ids": ["base-rate-example"],
    "cost_model_id": "stock-cost-v1", "holdout_status": "unopened", "promotion": "research_only"
  },
  "calibration": {
    "report_id": "calibration-example", "model_version": "baseline-v1", "horizon_sessions": 21,
    "cohort": "declared-universe", "fit_split_id": "calibration-fit-example",
    "evaluation_split_id": "calibration-test-example", "method": "isotonic",
    "raw_n": 0, "effective_n": 0, "reliability_bins": [], "brier": null, "log_loss": null,
    "calibration_error": null, "uncertainty_method": "block-bootstrap", "eligible": false,
    "ineligible_reasons": ["INSUFFICIENT_INDEPENDENT_OUTCOMES"]
  },
  "cost": {
    "cost_model_id": "stock-cost-v1", "instrument_type": "equity", "currency": "USD",
    "spread_bps": 4, "slippage_bps_each_side": 5, "commission_per_order": 0,
    "fees_policy": "venue-specific-v1", "borrow_policy": "not-shortable-in-v1",
    "quote_snapshot_id": "quote-example", "assumption_status": "illustrative_not_approved",
    "stress_multipliers": [1, 2, 3], "missing_inputs": []
  },
  "scored_outcome": {
    "outcome_id": "outcome-example", "signal_id": "forecast-example", "revision": 1,
    "horizon_sessions": 21, "status": "pending", "entry_fill_basis": "next_open",
    "realized_stock_return": null, "realized_excess_spy": null,
    "realized_excess_sector": null, "max_adverse_excursion": null,
    "max_favorable_excursion": null, "hit": null, "net_return": null,
    "calibration_bucket": null, "outcome_snapshot_ids": [], "scored_at": null
  },
  "graph_edge": {
    "from_type": "forecast", "from_id": "forecast-example", "relation": "produced_by",
    "to_type": "model", "to_id": "baseline-v1", "as_of": "2026-10-16T21:00:00Z",
    "metadata": {"run_id": "run-example", "immutable": true}
  }
}
```

Forecast probability eligibility is a runtime contract, not a UI label alone. Validate record types and referential integrity at write time. Reject a non-null probability without eligible calibration report; reject decisions whose feature availability exceeds decision time. Data repairs append new snapshots and invalidation edges; original records remain retrievable. Authentication secrets belong in secret storage, never payloads, logs or research artifacts.

## Proposed API and error semantics

| Endpoint | Result | Contract |
|---|---|---|
| GET /v1/today?universe=...&horizon=21 | Ranked eligible ideas and NO TRADE reasons | Frozen signal IDs, field-group clocks, risk/gate state and version IDs |
| GET /v1/tickers/{id}/evidence | Forecast/rank/fundamental/options/analogue evidence | Explicit distinct source timestamps and missing reasons |
| GET /v1/forecasts/{signal_id} | Original immutable forecast | Recomputations linked separately; never substituted |
| GET /v1/forecasts/{signal_id}/outcomes | Pending/mature/revised realized outcomes | Session calendar and entry/exit policy |
| GET /v1/validation/{report_id} | Split/baseline/cost/sample evidence | Trial manifest, leakage checks, calibration relation |
| GET /v1/lineage?type=forecast&id=... | Typed nodes and edges | Pinned versions, bounded traversal and pagination |
| GET /v1/health/data | Source/job/coverage/freshness | Per-dataset last success and errors |
| GET /v1/health/models | Calibration/drift/forward scores | Current eligibility, demotions and independent samples |
| POST /v1/research/experiments | Registered research job | 202 accepted plus job ID; idempotency key required |
| GET /v1/jobs/{id} | Queued/running/succeeded/failed | Failure reasons and last completed artifact |
| POST /v1/risk/preview | Nonexecuting sizing/scenario preview | Portfolio/input versions and binding risk limits |
| GET /v1/alerts | Cursor-paginated immutable events | Does not mark seen |
| POST /v1/alerts/seen | Explicit read-marker update | Idempotent event IDs; no notification side effect |
| PUT /v1/watchlist | Revision-guarded saved list | Conflict returns 409; no silent overwrite |

Successful partial data returns 200 with per-section status usable/stale/unavailable, not fabricated values. Valid research with failed trade gates returns NO TRADE, not server error. Unknown instrument/report returns 404; invalid horizon or malformed parameters 422; inaccessible source entitlement 403; conflicting revision 409; rate limit 429 with retry guidance; upstream unavailable 503 with retryable status. Every response includes schema_version, generated_at, request_id, provenance and warnings. Errors share code, user_message, retryable and detail_reference; secrets/raw provider payloads are excluded. Cached stale values must have stale=true and are not eligible for action. Async status is distinct from empty results.

## Dependency map and backlog sizing

Sizes are relative engineering scope, not time estimates: S bounded single-contract/component work; M one service with meaningful fixtures; L several services and migration; XL an entitlement plus research program. Re-estimate after repository inventory.

| Work package | Size | Depends on | Release priority |
|---|---|---|---|
| Repository/module audit and decision registry | M | Access to owning Alpha checkout | P0 |
| Source contracts/rights and daily adapter | M | Provider selection | P0 |
| Snapshot/QC/universe/calendar storage | L | Source contracts | P0 |
| Feature registry/graph and replay | M | Versioned storage | P0 |
| Ledger + outcome scorer | L | Prices/calendar/lineage | P0 |
| Cost engine + baseline backtester | L | Tradable prices/quotes | P0 |
| Validation/calibration/trial registry | L | Baselines/labels/costs | P0 |
| Trade gates + Model/Data Health | M | Ledger/validation/QC | P0 |
| Today/Ticker core contracts/UI | L | Eligible backend payloads | P1 |
| Portfolio/risk/journal | L | Ledger/costs/positions | P1 |
| Rankings/breadth/rotation consolidation | M | Shared features/universe | P1 |
| Fundamentals/earnings availability | L | Licensed historical statements | P1 |
| Watchlist/alerts/persistence | M | Canonical events/storage | P1 |
| Options exposure/archive/premium study | XL | Chain rights/history/costs | P2 conditional |
| Analogues/seasonality/Quant study | L | Trial framework/adjusted history | P2 conditional |
| Blocks/insider research | L | Tape rights/SEC adapter | P2 conditional |
| Custom cards and export quality | M | Core pages stable | P3 |

Critical path: rights → data/QC → features/labels → cost-aware baseline/validation → frozen eligible forecast → sizing/workflow → scored outcomes → promotion. Independent historical descriptive views can ship with clear labels while actionable gates stay closed.

## Proposed measurable success criteria

These are proposed targets to ratify after baseline measurement, not claims about current Alpha or guaranteed model performance. Contract integrity targets: 100% displayed new recommendations already persisted; 100% actionable records link data/feature/model/validation/cost versions; zero unsupported non-null probabilities; zero next-price/lookahead violations in adversarial fixtures; 100% gates exposed with reason codes. Scoring target: every mature eligible record scored within one completed scoring cycle, with unresolved source exceptions separately counted.

Workflow study: compare one fixed five-ticker research task before/after consolidation; target at least 30% lower median completion time with no increase in missed freshness/earnings/risk issues. Product page target is five primary pages; endpoint/dependency counts tracked against audit, not blindly minimized. Economic promotion targets must be preregistered by horizon/universe after costs and independent-sample analysis; do not set a universal hit-rate promise. A model that fails the chosen hurdle produces NO TRADE.

Initial operational proposals: cached Today/Ticker API p95 below 500 ms on declared hardware/universe; visible saved-state conflict/recovery; daily pipeline complete before declared research cutoff; source outages reflected by the next health check; no silent job failure; restore drill recreates ledger and manifests without losing committed forecasts. Benchmark and adjust targets with explicit rationale, then enforce them in release checks. Retain stale states separately from normal market-closed data and from provider outage.

## Evidence to requirement mapping

| Observed capability or limitation | Evidence surface | Internal requirement |
|---|---|---|
| Mixed profile/timeframes and disabled weighted intraday | [Dashboard](https://aionanalytics.com/terminal.html), [Profiles guide](https://aionanalytics.com/guide.html#profiles) | DATA02/DISC01 context-atomic payloads and explicit unsupported states |
| Refit histories differ from original readings | Dashboard forecast/crash/statistical/consensus history, [Alerts](https://aionanalytics.com/alerts.html) | LEDG01 immutable forecasts, WORK01 immutable events |
| AUC shown without outcome calibration | [System Status guide](https://aionanalytics.com/guide.html#system-status), [Terms methodology](https://aionanalytics.com/terms.html#methodology) | VAL01/CAL01 proper scoring and eligibility |
| Six ranking/rotation lenses reuse momentum | [Index](https://aionanalytics.com/leaderboard.html), [Index guide](https://aionanalytics.com/guide.html#aion-index) | DISC01 shared registry, dependence analysis |
| Simulated percentages explicitly uncalibrated | [AAPL Simulation](https://aionanalytics.com/simulations.html?ticker=AAPL), [Terms probabilities](https://aionanalytics.com/terms.html#probabilistic-outputs) | CAL01 null unsupported probability, HIST01 baseline interval coverage |
| Archived dealer data and partial missing price bars | [Options](https://aionanalytics.com/options.html), [Options guide](https://aionanalytics.com/guide.html#options-heatmaps) | OPT01 source clocks, assumptions, archive reproducibility |
| OI pass but spread unavailable; cheap target unscored | [Premium Conditions](https://aionanalytics.com/premium_conditions.html), [Premium guide](https://aionanalytics.com/guide.html#premium-conditions) | COST01/OPT01 execution-cost gate and honest outcome definitions |
| Overlap, pending outcomes, small samples | [Analogues](https://aionanalytics.com/scanner.html), [Quant](https://aionanalytics.com/quant.html) | HIST01/VAL01 trials, independent samples, baseline uplift |
| Fiscal and earnings timing mismatches possible | [Fundamentals](https://aionanalytics.com/fundamentals.html) | TICK01 publication time, calendar/session policy |
| TRF non-directional and thin baseline fallback | [Blocks](https://aionanalytics.com/darkblocks.html), [Blocks guide](https://aionanalytics.com/guide.html#off-exchange-blocks) | FLOW01 no inferred direction, source receipt and fallback sample |
| Browser-local desk/watchlist can disappear | [Desk](https://aionanalytics.com/desk.html), [Watchlist](https://aionanalytics.com/watchlist.html) | WORK01 server persistence/versioned recovery |

All mappings are product design conclusions. They are not evidence that an identically named Alpha implementation is absent; the repository audit remains outstanding.
