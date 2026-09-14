# Rebuild decisions

## ADR 001: SQLite first

Use standard-library SQLite in WAL mode with one active writer job. It supports transactional
snapshots, immutable journals and indexed graph queries with no new service. Price corrections
append revisions; snapshot IDs pin the exact revision boundary. Move bulk option history to
partitioned Parquet/DuckDB after actual volume justifies it. Do not copy full daily history per refresh.

## ADR 002: Separate approved signals from research

Live trade approval remains NO TRADE until a validated model exists. Stock-level research setup
classifications are separate from that authorization (ADR 008). Baseline observations
are long-only shadow hypotheses, with no manufactured probability or expected return. The old
screens remain available, clearly labeled. Removing the misleading six-formula checklist is justified
directly by its implementation, without pretending a predictive test was run for formulas it never used.

## ADR 003: Exchange sessions, not weekdays or calendar-day offsets

Use pandas-market-calendars/NYSE, including holidays and early closes. Capture time determines
the next eligible open. Missing entry/exit/session prices block scoring. No as-of price substitution
or calendar-day approximation. Exact future dates are resolved through the calendar library.

## ADR 004: Freeze history before validation

The store initializes a two-year holdout start once. Normal commands cannot move or consume it.
Baseline diagnostics truncate history before feature/return computation. Today may show current
observations; this does not make the old legacy backtests compliant with the reserved holdout.
Past legacy runs cannot be retroactively made unseen.

## ADR 005: Commands share one pipeline

UI and CLI invoke the same refresh, analyze, validate, learn-forward and audit functions. HTTP returns 202
after durable job creation; provider calls occur in background work. Reads use only storage. Jobs
are serialized across processes through SQLite, with a one-hour stale lease for interrupted work.
There is no automatic nightly schedule in this release; the CLI is ready for one. Live capture and
scoring occur on refresh, and scoring can also be invoked explicitly without a new provider fetch.

## ADR 006: Costs, independence and model evidence

Round-trip spread/slippage/fees default to 25 bps total and are disclosed as estimates. No account
capital, tax status, borrow or fill data was supplied. Report gross and net diagnostic returns;
do not imply portfolio capacity or trade execution. Date-group/thin forward samples so correlated
stocks and overlapping horizons do not inflate the independent-block count. DSR/PBO/calibration
remain null until correctly implemented; missing tests cannot be bypassed for promotion.

## ADR 007: Runtime and deployment scope

Keep the existing FastAPI/Next app runnable while migrating. Add one calendar dependency and
one icon package. Apply compatible dependency fixes; major Next/ESLint updates are separate
tested work because the current versions have remaining reported vulnerabilities. Bind the preview
to localhost and do not deploy it. No broker credentials, orders, paid subscriptions or scheduling
decisions were inferred from the prompt's unfilled placeholders.

## ADR 008: Stock-specific research decisions (2026-09-08)

- Replace the hard-coded no-trade display with a backend-owned fixed-rule setup assessment. Keep live authorization distinct from paper research.
- Use relative strength scaled by volatility for ranking rather than adding correlated indicators into an invented confidence percentage.
- Version and persist every assessment and diagnostic with dataset/lineage links. Analyze stored data on command; do not fetch market data on reads.
- Exclude the reserved holdout before historical eligibility and return calculations. Label historical setup results as descriptive and biased, never as calibrated forecasts.
- Keep scenario risk levels distinct from unconditional forward direction outcomes. The proposed entry band/stops/targets have not been execution-backtested.
- Withhold stale/bad-data scenarios; do not substitute options when chain/forecast inputs are missing.
- Isolate new-policy forward metrics from the previous momentum baseline. Retain all earlier ledger records.
