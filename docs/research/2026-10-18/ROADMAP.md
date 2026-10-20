# Alpha delivery roadmap

Gate-based sequence for one trader. Dates and effort depend on repository audit and provider entitlements; current Alpha implementation has not been audited and gap mapping is provisional.

| Stage | Deliverables | Exit gate |
|---|---|---|
| 0 Inventory and rights | Audit endpoints/services/pages/data flows, duplicate quant logic, existing ledger/tests; source rights and spend; architecture and decisions | Every existing module has KEEP/MERGE/REWRITE/DELETE decision and measured evidence; no duplicate replacement work |
| 1 Reliable daily data | Versioned OHLCV/actions/calendars/universes, quality checks, provenance graph, replay manifests, Data Health | Split/delisting/missing data fixtures pass; historical availability is enforced; pinned replay deterministic |
| 2 Frozen forecast loop | Ledger, entry/benchmark/cost policies, 1/5/10/21/63-session scoring, pending/revision states, baseline health | Every shown idea stored first; mature outcomes score once; original forecast cannot be rewritten |
| 3 Validation and gates | Purged/embargoed walk-forward engine, trial registry, proper scores/calibration, baseline/cost stress, promotion/demotion | Candidate beats preregistered baseline criteria net of costs or stays research-only/NO TRADE |
| 4 Core workflow | Today, Ticker, Portfolio and Journal, Model Health; shared profile/timeframe, ranks and basic fundamentals | User can complete one idea-to-outcome workflow; consistent timestamps, explanation and risk reasons; old app remains runnable |
| 5 Conditional research modules | Options book/surface/archive/compare, premium screens, analogue/cross-asset/seasonality/rules, flow/disclosures | Data rights funded; costs and samples explicit; independent incremental value demonstrated before actionable promotion |
| 6 Simplification and shadow rollout | Merge scanner duplicates, retire unsupported signals, optional synced desk and alerts, performance benchmarking | Forward shadow results agree with ledger; rollback tested; page/endpoint/dependency counts reduced where possible |

## Work packages

First implement contracts and a vertical slice on a small declared universe, one horizon and simple baseline. Extend horizons and universe only after availability, costs and scoring are correct. Fit probability calibrators only on training/validation portions; evaluate final holdout once. Require a calibration report per horizon/cohort rather than assuming one transfers.

Run red-team reviews before each promotion: next-price alignment, survivorship, current fundamentals, corporate actions, overlap, small independent sample, revisions, multiple trials, spread/slippage and options exercise costs. Save the test and resulting number, not just a checklist tick.

Measure forward shadow forecasts across complete horizons. No arbitrary calendar wait replaces enough independent outcomes. Declare sample requirements and uncertainty limits before collecting results. On decay, demote the model and preserve prior forecasts. Retire a feature when it duplicates a stronger feature or fails incremental validation; record why.

## Open decisions

Actual provider entitlements/budget; preferred tradable universe and primary horizon; long-only versus short/options research scope; benchmark/sector mapping; risk budget and costs from the trader's venue; availability of historical options and delisted names; existing Alpha implementation audit. These decisions refine execution, but do not block building data/ledger/evaluation contracts.
