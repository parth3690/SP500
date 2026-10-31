# Nightly Regression And Repair

## Run

From the repository root:

```bash
backend/.venv/bin/python scripts/nightly.py
```

Or run `npm run test:nightly` in `frontend`. Requires Node.js 20 or newer, the backend virtual environment, and frontend dependencies (`npm ci`). The runner uses installed Google Chrome on macOS; elsewhere install Chromium with `npx playwright install chromium` in `frontend`. `ALPHA_BROWSER_CHANNEL` can select another installed Playwright browser channel.

The command exits nonzero for failures, blocked browser checks, missing prerequisites, or overlapping runs. It does not repair code itself: the scheduled Codex task reads its report and performs bounded, verified repairs.

## Coverage

- Backend unit/integration tests: price basis and data quality, decisions, costs and leakage checks, validation, immutable evidence storage, API freshness/retry behavior, legacy scanner logic.
- Runner regression tests: environment isolation, failure propagation, timeout cleanup, blocked-stage reporting, scoped macOS sleep prevention and cleanup.
- Production Next.js build with TypeScript/lint checks, plus `git diff --check`.
- Fund filings: SEC-shaped synthetic submissions, dollar-unit cutoff, option separation, reconciliation, imported-source identity, failures/lineage and desktop/mobile filing workflows.
- Research Terminal: pinned context and price basis, pre-holdout next-open studies, costs, deterministic bootstrap, causal rules, journal filtering, Info panels, charts/exports, missing data and shared refresh. Fake daily providers include the real adapter's prior-close buffer so weekend-start tests are stable.
- Targeted repair: work limits, deadline/cooldown, failed-only public/FMP retries, exact scope preservation, whole-series quality gates, immutable prior revisions, safe dated receipt metadata, and Data Health repair workflow.
- Public source evidence: allowlisted/secret-safe source receipts, cache/retry/denial behavior, SEC duration and filing clocks, FMP issuer/currency gates, whole-series adjusted price fallback, FINRA exact sessions and exempt subset, macro units and retained stale observations, corporate actions, insider provider authenticity, and desktop/mobile source/date/failure/Info views. Date-only earnings must not shift across timezones. Live readiness checks remain separate from synthetic regression evidence.
- Extended Terminal: all 43 rule definitions and gap/causality tests, exact-session cross-asset labels, matched paths before query, rotation using canonical ranks, option captures/unknown clocks/spreads/archive/premium scenarios, quarterly screens, workspace revision conflicts, deduplicated explicit-read alerts and entity-safe unverified Form 4 imports. Browser fixtures replace every new provider fetch; no real company/option data is requested by the suite.
- Playwright on desktop (1440x1000) and mobile (390x844): automatic stale-session refresh, custom-universe preservation, failed-feed backoff, explicit empty states, decisions/filters/manual refresh, entry-plan consistency, lineage, journal note persistence, model-report charts, data-quality warnings, research price/chart consistency, chart rendering, and horizontal overflow.

The API fixture uses the real FastAPI routes, calculations, SQLite store, and decision engine with deterministic synthetic market adapters. Browser requests outside the two temporary servers are blocked. A test-only local copy of the existing Plotly renderer verifies charts without relying on the CDN. These development dependencies are not imported into the app bundle.

This suite does not prove live vendor quote accuracy, future investment performance, external CDN uptime, or every legacy page interaction. Legitimately missing data must stay missing/blocked. Add focused coverage when a new defect is discovered.

## Isolation And Reports

The runner disables dotenv, removes inherited provider credentials, overrides `EVIDENCE_DB_PATH`, uses fresh temporary databases, and builds a temporary frontend copy on dynamically allocated loopback ports. It never starts against `backend/data/evidence.sqlite3`, refreshes the live universe, or stops an existing server. Only its own child process groups are terminated. A file lock prevents overlapping runs.

Reports remain in ignored `.nightly-reports/<timestamp-id>/`: `summary.json`, `summary.md`, stage/server logs, browser JSON/JUnit results, desktop/mobile screenshots, and failure traces. `.nightly-reports/latest.md` and `latest.json` point to the latest result. Reports are local; they are not automatically uploaded. Old reports may be removed manually when no run is active.

## Nightly Repair Policy

The scheduled task runs at 02:00 America/Chicago in this existing Codex task. Local scheduling requires the computer awake and Codex desktop running to start a run. On macOS, the runner uses a temporary `caffeinate -i -s` assertion, bound to its own PID, to prevent idle sleep and AC-powered system sleep during testing. It releases the assertion on completion or failure, does not wake the display, and does not change power settings. It cannot wake a sleeping computer to start a scheduled run. Its permissions still apply; a nightly repair cannot bypass approval restrictions.

1. Read `AGENTS.md`, this document, current worktree changes, and the previous report. Run the full suite.
2. Separate reproducible code regressions from missing tools, permission issues, unavailable services, or legitimate financial/data-quality gates.
3. For a confirmed bug, add a regression test, make the smallest scoped correction, and rerun the targeted tests plus the full suite. Limit each nightly run to two repair/verification cycles.
4. Preserve existing user changes and all production ledgers. Never fabricate data, loosen risk/calibration/freshness gates to make tests pass, access live trading, deploy, commit, or push without a separate user request. Do not perform broad dependency upgrades automatically.
5. Record findings, fixes, remaining failures, and test evidence in the run's `repair-notes.md`. Stop and report when a safe fix needs user input or exceeds the bounded attempts.
6. Keep clean, unchanged nights quiet. Notify on a confirmed fix, meaningful new failure, or required action.

Scheduled repair is best effort, not a guarantee that every bug can be detected or automatically fixed. Extend deterministic tests alongside each verified fix.

## Known Dependency Risk

The 2026-09-09 npm audit reports five affected packages (one critical and four high), inherited from the existing Next.js 14 / lint dependency tree. These are not fixed by adding test tooling. A separately reviewed framework migration is required; do not run `npm audit fix --force` during nightly repair. Keep this local research server loopback-only pending that work. Dependency advisories are not part of the deterministic offline pass/fail result; run `npm audit` separately when network access is available.
