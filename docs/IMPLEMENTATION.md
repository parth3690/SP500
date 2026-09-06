# Master prompt implementation status

This release starts the full rebuild. It does not claim all nine phases are complete.

| Phase | Implemented now | Still required |
| --- | --- | --- |
| 0 Audit | Code inventory, claim review, duplicate-direction sample, two reproduced features, two-provider quote check, new-path runtime/coverage and tests | Full legacy request fanout/memory profiling; representative historical model evidence |
| 1 Architecture | Ownership map, decisions, before/after counts, separate evidence workflow, first removal | Full scanner/options/chart consolidation |
| 2 Data | Durable adjusted-price snapshots/revisions, exchange calendar, bulk ingestion, integrity checks, Data Health | Independently verified historical membership/delistings, corporate actions, dated fundamentals, options chains, event/macro storage, scheduled ingestion |
| 3 Validation | Five fixed baselines x five horizons, next-open entries, costs, non-overlap, immutable trial reports, reserved holdout, JSON/Markdown | Purged CV/CPCV, trained-model leakage adversarial tests, IC, calibration, DSR/PBO/SPA, capacity and tax/borrow models |
| 4 Prediction | Shared causal features and ranked research observations; explicit NO TRADE | Fitted/calibrated models, champion/challenger, promotion criteria and final holdout evaluation |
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
