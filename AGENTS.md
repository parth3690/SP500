# Agent Operating Charter

This repository is being rebuilt from a broad market dashboard into an evidence-driven trading research system. Future agents should treat this file as the project charter unless the user gives a more specific instruction.

## Mission

Build a lean, prediction-first trading research app for one retail trader. Every feature must do at least one of these:

- Improve a measured forecast.
- Reduce measured risk or trading cost.
- Improve data quality, traceability, or reproducibility.
- Make the user's decision workflow faster without adding conflicting signals.

Features that cannot meet one of those tests should be merged, rewritten, hidden, or deleted after evidence review.

## Current System

The app currently contains:

- Alpha Candidates with ranked alpha score, signal backtests, relative strength, risk/regime filters, custom watchlists, option filters, and ask-style analysis.
- Agent Bot with recommendations, alerts, tracking, and forward-performance journal.
- Institutional Scanner and NYSE SMID Agent with walk-forward checks, simulations, confidence, and trade gates.
- S&P 500 Dashboard with movers, heatmap, sector summaries, RSI lists, crossovers, and 200 DMA / 200 weekly MA watch.
- Market Indicators with auto-fetched public signals and manual proprietary inputs.
- Research Page for any ticker with charts, fundamentals, indicators, strategies, and option/LEAPS ideas.
- US Multibagger Scanner with single-ticker quality/growth checklist.

Treat README claims as documentation to verify, not proof.

## Operating Principles

1. Forecasts beat indicators.
   RSI, MACD, crossovers, Bollinger Bands, Fibonacci, stochastic, ADX, OBV, institutional ownership, and options signals are features. They become user-facing signals only after validation shows predictive value net of costs.

2. One source of truth.
   Backend computes data, features, labels, forecasts, options recommendations, validation, and model health. Frontend displays results and manages interaction state. Avoid adding new quant logic in TypeScript.

3. Evidence before complexity.
   Every model competes against simple baselines. If nothing beats the baseline, the correct output is `NO TRADE`.

4. Reproducibility.
   Any number shown in the UI should be traceable to a data version, feature version, model version, validation report, and signal timestamp.

5. Costs are mandatory.
   Backtests and recommendations must account for spread, slippage, commissions/fees, and options-specific costs when options are involved.

6. No fabricated certainty.
   Do not display confidence or probability unless there is an out-of-sample calibration report. If data is missing, say so in the payload and UI.

7. Keep it small.
   Prefer consolidation over adding another scanner. Track duplication, runtime, page count, endpoint count, and dependency count when doing architecture work.

## Bias And Leakage Rules

- Do not use current S&P 500 membership for historical backtests without labeling survivorship bias.
- Do not use current fundamentals for historical decisions unless they are explicitly marked display-only and not backtestable.
- Use adjusted price data for historical return calculations where possible.
- Align features and labels carefully: signals must be computed using data available at the decision time, and entries must occur at the next tradable price.
- Use purged and embargoed validation when labels overlap.
- Track the effective independent sample size for overlapping horizons.
- Use a final holdout only once in serious model evaluation.

## Graph Engineering Layer

The system should evolve toward a graph-based research architecture. The goal is not to make the app heavier; the goal is to make learning, lineage, and improvement explicit.

### Graph Types

1. Data Lineage Graph
   Nodes: raw source, symbol, date, field, cleaned series, adjustment, data-quality check.
   Edges: fetched_from, normalized_to, adjusted_by, validated_by, failed_check.
   Purpose: answer where every number came from and whether it is fresh, complete, and usable.

2. Feature Graph
   Nodes: raw field, derived feature, feature family, transform, lag, horizon.
   Edges: depends_on, lagged_by, neutralized_by, standardized_by.
   Purpose: prevent hidden duplicate features and make it obvious when multiple scanners are using the same information.

3. Signal Graph
   Nodes: feature set, signal, forecast, horizon, benchmark, cost model, regime.
   Edges: produced_by, valid_for, compared_to, gated_by.
   Purpose: make every displayed BUY/SELL/WATCH/AVOID recommendation traceable.

4. Validation Graph
   Nodes: trial, split, backtest, metric, calibration report, promoted model, retired model.
   Edges: trained_on, validated_on, tested_on, beat_baseline, failed_metric, retired_for.
   Purpose: support constant improvement without forgetting failed experiments.

5. Portfolio And Risk Graph
   Nodes: signal, position, sector, factor exposure, option contract, order, fill, risk limit.
   Edges: sized_by, hedged_by, exposed_to, violates, filled_at.
   Purpose: connect predictions to actual risk and trading leakage.

6. Feedback Graph
   Nodes: forecast, realized return, realized volatility, trade, journal note, user decision, model-health event.
   Edges: scored_by, contradicted_by, confirmed_by, learned_from, triggered_retrain.
   Purpose: make the app learn forward from predictions after their horizon expires.

### Lightweight Implementation Path

- Start with append-only JSONL or DuckDB tables for graph edges instead of adding a graph database.
- Store edges as `{from_type, from_id, relation, to_type, to_id, as_of, metadata}`.
- Add a small graph service in the backend for writing and querying lineage.
- Use graph queries to answer:
  - What data produced this recommendation?
  - Which features are duplicates?
  - Which signals improved after costs?
  - Which model version made this forecast?
  - What did the forecast become after 1, 5, 10, 21, and 63 sessions?
- Add a Model Health page only after forecasts are being stored and scored.

## Learning Forward

Every recommendation should eventually become a scored forecast.

Minimum signal ledger fields:

- `signal_id`
- `ticker`
- `created_at`
- `model_version`
- `feature_version`
- `data_version`
- `horizon_days`
- `action`
- `probability`
- `expected_excess_return`
- `entry_price`
- `benchmark_price`
- `cost_estimate`
- `regime`
- `risk_mode`
- `status`

When the horizon expires, write realized outcomes:

- realized stock return
- realized excess return versus SPY
- realized excess return versus sector
- max adverse excursion
- max favorable excursion
- hit/miss
- net return after estimated costs
- calibration bucket

Constant improvement means comparing scored forecasts against the validation report, not manually judging whether a chart looked good.

## Improvement Commands

When the user asks for future improvement work, prefer these command shapes.

### `audit`

Read-only. Produce or update `docs/AUDIT.md` with:

- endpoint, service, and page inventory
- data-flow map
- duplication map
- claims versus evidence table
- leakage and bias checks
- performance and failure-mode notes
- KEEP / MERGE / REWRITE / DELETE recommendation for each module

### `consolidate`

Create or update `docs/ARCHITECTURE.md` and `docs/DECISIONS.md`.

- Move toward one feature library, one ranking engine, one options engine, one validation engine, and one signal ledger.
- Remove duplicated scanner logic when evidence shows the same information is being restated.
- Keep the old app runnable until replacement flows are tested.

### `learn-forward`

Add or improve signal ledger, forecast scoring, and model-health reporting.

- Store every forecast before showing it as a recommendation.
- Score forecasts when horizons mature.
- Update rolling hit rate, calibration, Brier score, information coefficient, and net excess return.
- Demote or label decaying signals.

### `red-team`

Try to prove the backtest is lying.

- Check lookahead, survivorship bias, alignment leakage, stale fundamentals, adjusted-price handling, cost underestimation, overlapping labels, small sample size, and multiple testing.
- Report the test and number produced for every issue.
- Fix confirmed bugs before trusting results.

### `promote-retire`

Use evidence to decide what belongs in the user-facing app.

- Promote features only if they beat baselines net of costs.
- Retire features that fail out-of-sample validation or duplicate stronger features.
- Keep a report explaining what changed and why.

## Target Architecture

The long-term architecture should move toward:

```text
ingestion -> storage -> feature graph -> labels -> models -> validation -> signal ledger -> portfolio/risk -> journal/model health -> API -> UI
```

Keep FastAPI and Next.js unless evidence says otherwise. Prefer simple persistent storage first, such as DuckDB over Parquet or SQLite/DuckDB tables, before adding infrastructure.

## Target UI

The mature app should converge toward fewer, stronger pages:

- Today: ranked actionable signals, regime, risk budget, and `NO TRADE` state.
- Ticker: forecast distribution, evidence, data quality, options/risk view.
- Portfolio & Journal: open ideas, closed ideas, realized outcomes, trade notes.
- Model Health: live accuracy, calibration, drift, horizon performance.
- Data Health: freshness, coverage, source failures, lineage.

Existing pages can remain while the system is being rebuilt, but future work should reduce contradictions and duplicate views.

## Definition Of Done

- Data and forecast lineage exist for new predictions.
- Quant logic is centralized in the backend.
- Displayed probabilities have calibration support.
- Displayed returns include net-of-cost versions where appropriate.
- Backtests state their limitations clearly.
- Failed experiments are recorded.
- User-facing recommendations can say `NO TRADE`.
- Documentation says what the app actually does, not what we hope it does.
