# Master prompt implementation status

This release starts the full rebuild. It does not claim all nine phases are complete.

| Phase | Implemented now | Still required |
| --- | --- | --- |
| 0 Audit | Code inventory, claim review, duplicate-direction sample, two reproduced features, two-provider quote check, new-path runtime/coverage and tests | Full legacy request fanout/memory profiling; representative historical model evidence |
| 1 Architecture | Ownership map, decisions, before/after counts, separate evidence workflow, first removal | Full scanner/options/chart consolidation |
| 2 Data | Durable adjusted-price snapshots/revisions, exchange calendar, bulk ingestion, integrity checks, Data Health | Independently verified historical membership/delistings, corporate actions, dated fundamentals, options chains, event/macro storage, scheduled ingestion |
| 3 Validation | Five fixed baselines x five horizons, next-open entries, costs, non-overlap, immutable trial reports, reserved holdout, JSON/Markdown | Purged CV/CPCV, trained-model leakage adversarial tests, IC, calibration, DSR/PBO/SPA, capacity and tax/borrow models |
| 4 Prediction | Shared causal features; stock-specific long/watch/wait/avoid/data-blocked research decisions, risk-adjusted relative-strength rank, paper risk scenarios, per-stock pre-holdout diagnostics | Fitted/calibrated models, champion/challenger, promotion criteria and final holdout evaluation; research setup labels are not live approval |
| 5 Options | Explicit no-trade response when chain/forecast inputs are missing | Dated chains, IV/greeks/liquidity, structure selection, event-risk modeling and tests |
| 6 Portfolio/risk | No execution path; costs disclosed | User account constraints, sizing, factor/sector limits, drawdown controls, execution checks |
| 7 Forward learning | Immutable capture, exact-session outcome scoring, net excess/MAE/MFE, server notes, grouped forward health and graph lineage | Broker fills/NBBO, live probability calibration, drift/demotion, paper-trading track record and history migration |
| 8 Delivery | Working local preview, tests/build/browser checks, documentation, legacy tools retained under one menu | Framework migration, deployed auth, CI/containers, full cutover and measured code reduction |

No models have been promoted. The local ledger contains newly recorded shadow hypotheses,
not historical signals relabeled as live trades. Nothing has matured at initial delivery.

Preview used for verification: frontend `http://127.0.0.1:3002`, API `http://127.0.0.1:8002`.
Existing servers on 3001/8001 were preserved. The new frontend was launched with
`NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8002` and a separate `NEXT_DIST_DIR` to avoid
concurrent Next build-cache corruption. No deployment, GitHub push or live trading occurred.

## Decision policy update (2026-09-08)

Removed unconditional NO TRADE display literals from Today and Ticker. A stored, versioned backend
policy now evaluates trend, SPY-relative strength, regime, volatility, liquidity and extension per ticker.
The live-approval field remains explicitly separate and withheld. No model was promoted.
Policy diagnostics exclude the final holdout, are current-universe biased, and do not simulate scenario fills.
Read APIs remain offline; analysis runs in the existing bounded background-job workflow and adds no dependency.
The new forward series is isolated from the old momentum baseline by policy version.

Verification: 96 backend tests and production build passed. Initial stored-universe evaluation took 10.97s
for 503 stocks (September 4 completed-session data), producing 101 LONG SETUP, 228 WATCH, 149 AVOID,
25 DATA BLOCKED and 0 WAIT decisions. These counts describe policy classifications, not validated trades.
Desktop/mobile Today, decision filtering, assessment dialogs and the CRL research page passed browser
checks with zero page errors or document overflow. Fixed the research date-control overflow found in
that check. The scanner sends compact summaries (~382 KB including existing health/trial data), with full
assessment details loaded on demand from the existing ticker endpoint; no new dependencies were added.

## Freshness recovery (2026-09-09)

The September 4 snapshot became stale after later sessions completed, blocking all 503 decisions.
Refreshing through September 9 restored 478 eligible assessments: 80 LONG SETUP, 219 WATCH and
179 AVOID; 25 genuine data-quality/short-history blocks remain. The refresh took 54.71s and scored
30 matured shadow observations. Existing history was retained.

Today and Ticker now check freshness while visible and on resume. POST sync queues one serialized
refresh/analysis job when needed, with provider backoff; GET endpoints remain provider-free. Manual
refresh preserves the active universe, and analyze repairs stale input data before recomputing decisions.
No threshold was relaxed, no stale prices were relabeled current, and no model promotion occurred.
