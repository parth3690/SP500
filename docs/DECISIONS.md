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

## ADR 009: Three primary pages, shared market views (2026-10-14)

- Group S&P 500 and Nasdaq-100 under Markets; expose Custom Lists and Stock Research as the other two primary pages. Keep older tools and reports reachable under More.
- Use Nasdaq-100/QQQ scope, explicitly not all Nasdaq listings or the Nasdaq Composite. Source current membership from the public constituent table; display its ICB classification and source limitation.
- Reuse dashboard calculations and APIs across universes. Cache identities include membership, and raw price reuse requires the same symbols. Never substitute another universe when data fails.
- Put list dashboards, rankings and alerts behind one list selection. Retain the existing browser storage key, empty lists, 100-symbol cap and per-list alert history. The journal remains global and labeled accordingly.
- Keep the evidence engine's active universe independent. Indicator views are descriptive, not new forecasts, and current-membership range returns are not historical index backtests.
- Add no runtime dependencies, new market endpoints, or automatic background scans. Preserve existing routes while testing the consolidated workflows on desktop and mobile.

## ADR 010: Source-backed 13F research, not copy-trading signals (2026-10-15)

- Add Fund Filings under Stock Research, keeping three primary navigation entries. Use the user's 25-manager shortlist plus VARA, but do not publish their unverified figures as data.
- Treat a CIK as a reporting-manager identity, not a specific vehicle or investment style. Load report values from complete SEC submissions with cover-page reconciliation and stored source lineage.
- Preserve non-option, call and put positions separately; option reported value is not premium, true exposure or capital at risk. Avoid invented ticker/CUSIP mappings and contract details.
- Display amendments and notices separately. Additional-holdings amendments are not eligible for the whole-report size filter. Do not infer quarter-over-quarter transactions without a complete, comparable reporting basis.
- Keep a failed refresh visible, retaining previously loaded reports with their original timestamps. Imports are unauthenticated and cannot overwrite SEC downloads. Reject conflicting metadata rather than silently trusting an imported cover.
- Use on-demand requests, an identifying SEC contact header, serialized fair-access throttling, bounded documents and archive-error backoff. Never bypass an upstream access denial or seed sample holdings into live storage.

## ADR 011: Independent research terminal over shared evidence (2026-10-19)

- Add the explicitly requested Research Terminal top-level entry. Keep existing Markets, Lists, Research and all legacy routes runnable. Six internal sections consolidate the reference platform's many modes rather than copying its page/score count.
- Reuse stored price snapshots, existing relative-strength ranks/setup checks, shared indicators, fundamentals adapter, 13F store, journal, health and refresh jobs. Do not consume AION credentials, vendor outputs or proprietary models.
- Put source/method/interpretation/validation/dependency Info in every module. Explain adjusted chart prices versus raw daily header prices, unknown fundamental publication times and fixed 21-session paper policy versus configurable historical-study horizons.
- Build an independent descriptive History Lab first: five first-entry rules, next-open outcomes, assumed costs, baseline comparison, non-overlap counts, complete-month seasonality and NumPy block-bootstrap illustration. Exclude holdout before labels/fitting, preserve failed requests and pin reproducible artifacts. No claimed probability or forecast from historical occurrence rates or simulated quantiles.
- Keep immutable forecast/outcome records separate from recalculated studies. Do not expose an uncaptured paper setup as a recorded idea. No model promotion, trading execution or vendor-replica scoring is authorized by this feature.
- Expose concrete unavailable states for option chains/Greeks, IV history, TRF prints, Form 4, historical statements/estimates and intraday feeds. These require source rights, accurate clocks, cost models and validation, not placeholder numbers.
- Extend the existing journal endpoint with a ticker filter; add five terminal endpoints, one route and zero dependencies. Current browser watchlists remain local, not falsely described as server-synced portfolios.

## ADR 012: Complete independent terminal workflows without invented entitlements (2026-10-19)

- Expand the existing route to seven internal sections, 19 HTTP operations, and no runtime dependencies. Keep all existing routes and servers intact; use separate loopback preview ports when a running backend cannot reload.
- Implement 43 independent causal setup definitions with explicit parameters, formulas, examples and event/state policy. This is not a reproduction of undisclosed vendor formulas. All rules remain descriptive research features.
- Add exact-session cross-asset outcomes, conservative non-overlapping normalized path matching, calendar exclusions/half-months/annual paths and a fixed-rule feed. Exclude the reserved holdout before any fit/selection/labels and retain trial manifests and failures. No simulated spread or occurrence rate becomes a probability.
- Reuse canonical features for breadth/rotation; bound historical reads and cache immutable reconstructions. Do not reconstruct weighted history without effective weights/membership.
- Add explicit public-chain captures and quarterly provider captures on command. Separate capture time, unknown source availability and last trade time. Never turn OI differences into signed dealer flow. Record earnings estimate capture changes without claiming announcement-time revision history.
- High-IV credit/low-IV debit filters and simple bounded payoff scenarios are research only. Unknown quote/OI/spot clocks, adjustment/event data, costs and calibration block all trading eligibility. No naked-call risk suggestion.
- Persist personal workspace revisions transactionally and preserve browser lists unless explicitly copied. Deduplicate condition observations from existing alert functions; acknowledgement is a separate idempotent action and reading does not mark seen.
- Keep manual Form 4 XML clearly unauthenticated. Reject entities/DTD/oversize/malformed inputs and retain raw source hashes. Missing SEC contact/access and licensed TRF tape remain explicit external gates.
- Preserve the five credential-free reference documents and maintain an exhaustive module/rule/desk coverage matrix. Do not describe source-dependent or evidence-blocked functionality as fully live or validated.

## ADR 013: Dated public evidence and explicit FMP fallbacks (2026-10-20)

- Resolve whole-app source gaps through shared backend captures before adding scores. Official SEC quarterly facts precede compatible FMP fields; FMP earnings/current estimates and insider disclosures extend coverage. Yahoo remains a last empty-family company fallback and first corporate-action source.
- New captures preserve safe source URLs, units/currency, event/period/filing metadata, retrieval/ingestion dates, raw versions, failed attempts and graph edges. Current/restated statements, estimates, macro observations and disclosures remain display-only even when a filing date exists.
- Keep SEC contact identity honest and share fair-access limits. Only allowlisted sources; bounded bodies, one transient retry, caching and access/rate backoff. Never save API keys to source URLs/errors. Endpoint entitlements can differ; one endpoint denial is not evidence every FMP dataset is unavailable.
- Add exact-session FINRA short-sale aggregates as a separately labeled public context, not licensed blocks or inferred direction. Add US FRED balance-sheet/rate context without inventing a global liquidity formula. Backend Info explains methods, date semantics, examples and limits.
- Evidence prices may use a bounded whole-series FMP raw/dividend-adjusted fallback only after exact-symbol/session joins and existing quality checks. Current fundamentals never enter that historical pipeline. No executable options quotes, dealer positions, calibrated probabilities or personal holdings are manufactured.
- Preserve previous usable company captures after a wholly failed refresh; show the new dated failure. GET routes stay offline; POST fetches are explicit. No background scans, orders, runtime dependency, push, commit or paid-plan change is part of this work.
- Keep an app-wide original-gap → source/fallback → implemented/connected status → date → limitations matrix in `docs/DATA_COVERAGE.md` and reconcile README claims with it.

- Follow-up repair evidence on 2026-10-20: add a separate explicit bounded failed-history job,
  rather than treating the normal five-symbol fallback default as an external access barrier.
  Preserve active membership/scope, original revisions and all QC thresholds. Checking all 51
  failures public-first/FMP-second repaired 36 and raised ready stocks from 452 to 488; the
  remaining 15 are documented source-corroborated history/QC limits. Safe dated candidate receipts
  explain successful retrieval without falsely implying that every series passed validation.

## November 6, 2026 — Preserve older research in Legacy

The user explicitly requested a top-level Legacy tab and preservation of SEC fund research and old features. Restore discoverability rather than duplicate services: link canonical scanners, dashboard scopes, research, lists/alerts, journals and evidence reports. Expose the extant backend-only Move Finder on demand; provider failures must not masquerade as no candidates. Recover the removed six-method guide with exact historical-rule explanations, while withholding unsupported posterior/IV/portfolio/composite conclusions. Prior Bayes and Markowitz implementations were RSI and beta proxies; the Itô/Black-Scholes guide always returned Review. Restoring those as true calibrated outputs would violate evidence requirements. SEC contact/access limits remain explicit; no made-up identity or live ledger changes. Existing uncommitted historical indicator charts are preserved.
