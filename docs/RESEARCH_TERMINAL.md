> Source coverage update, 2026-10-20: see [Data Coverage](DATA_COVERAGE.md) for the
> whole-app inventory and live access checks. Company statements now use SEC/FMP/Yahoo
> field-level provenance; earnings/current estimates have a dated FMP path. Insider receipts
> support on-demand SEC collection with FMP fallback. New US FRED context, corporate actions
> and exact-session FINRA short-sale aggregates are separate display-only evidence modules.
> SEC identity is not configured in the checked local environment; FMP fallbacks were checked.
> Licensed blocks, historical executable options, publication-time fundamentals and calibrated
> forecasts remain blocked. There is no scheduled automatic feed.

# Research Terminal: Implementation And Coverage

Updated October 19, 2026. Independent Alpha implementation at `/terminal`; seven internal sections,
four primary app navigation entries, 19 terminal HTTP operations, zero new runtime dependencies.
Reference artifacts are preserved in [research/2026-10-18](research/2026-10-18/AION_FEATURE_CATALOG.md).
They document observed functionality, not licensed data, proprietary formulas, or proof of alpha.

## Status Vocabulary

- **Working**: a backend-to-UI workflow implemented and exercised with deterministic fixtures.
- **Research substitute**: a working independent definition, not vendor fidelity or a validated forecast.
- **Input/evidence blocked**: a specified source, time history, entitlement or validation artifact is absent.
- **Consolidated**: several reference views share one Alpha payload/workflow, not separate scanners.

Live provider success is not implied by fixture tests. Missing fields stay null with reasons.

## Actual Code Audit

| Existing component | Verified behavior | Decision |
|---|---|---|
| evidence_data / evidence_store | Adjusted OHLCV, revisions, source snapshots, calendar QC, append-only records/edges | REUSE; add optional bounded history read for rotation |
| evidence_decisions | 63-session excess/volatility ranks, setup checks, fixed 21-session paper plan | REUSE; identical rank key, forecast-ledger guard |
| evidence_research | Pre-holdout diagnostics, forecast capture/scoring, policy health | REUSE; not represented as purged OOS calibration |
| indicators | Shared SMA/RSI/MACD/Bollinger implementations | REUSE across all 43 rules |
| research fundamental adapter | Current ratios, partial source attribution | REUSE, display only |
| watchlist_alerts | Fibonacci, confirmed MACD divergence, ratio checks with stale/missing gates | REUSE in server-stored condition observations |
| fund_filings | Source-backed 13F with reconciliation/import labels | REUSE, links rather than duplicate holdings logic |
| Legacy scanners | Overlapping heuristics/probabilities | PRESERVE routes; do not promote their claims in Terminal |
| Browser lists | Existing local lists, maximum 100 names each | PRESERVE; explicit import/copy to revisioned server workspace |

## Exhaustive Module/Mode Matrix

| Reference module or mode family | Status | Delivered behavior / precise boundary |
|---|---|---|
| Dashboard index/profile/timeframe | Consolidated | Active stored universe, saved/server or local lists, pinned snapshot, ticker and context-preserving links. Daily only. Intraday and cap-weighted historical baskets need licensed bars/effective weights. |
| Trend / momentum / market internals | Working | Canonical regime/checks, above-SMA50/200 breadth, advances/declines and evaluated denominators. Not independent model votes. |
| Forecast 3/10/20, crash risk, consensus, model velocity | Input/evidence blocked | No eligible calibrated model or immutable forecasts for those vendor concepts. Existing 21-session paper policy and health remain separate; no fake vote/probability blend. |
| Volatility envelope / stress / extremes | Consolidated | Stored historical distributions, realized volatility and rule conditions. No calibrated tail-risk score or copied percentile composite. |
| Macro regime / global liquidity / omen | Partial | QQQ/SPY, HYG/IEF, GLD/SPY ratios when both exact-session series exist. Dated public FRED US balance-sheet/rate observations are available separately with units and source clocks. Global release-vintage liquidity and independently validated omen model remain absent. |
| Index Rankings | Working | Canonical excess/volatility ranking and local scope order. |
| Index Sectors | Working | Equal-weight sector excess, membership receipts and daily participation. |
| Sector Visuals / Sector Index | Working | 5/10/20/63-session reconstructed sector ranks, member rank changes and drilldown. Current-membership limitation explicit. |
| Global Index / Search | Consolidated | Shared ranked table, filters, ticker search and pinned history; no separate opaque score. |
| Probabilistic Outlook | Input/evidence blocked | No calibrated forward distribution. Historical return distributions are clearly descriptive. |
| Raw Monte Carlo | Research substitute | Deterministic 1,000-path, five-session block bootstrap from 100 using pre-holdout returns; not GBM/vendor model or price target. |
| Blended Magnets | Input/evidence blocked | No licensed dated dealer exposure or validated blending model; no inferred magnet/pin. |
| Historical Paths | Working | Complete pre-holdout years normalized to first adjusted open, gross path overlays; sample/exclusion manifest. |
| Analogues: all 43 setups | Research substitute | Independent causal formulas, parameters, event/state semantics, examples and tests listed below. No vendor fidelity claimed. |
| Fractals | Research substitute | RMS distance of standardized log-return windows; up to 20 non-overlapping matched paths; continuations end before the query begins. Not fractal-dimension estimation. |
| Cross Asset | Working | Trigger and outcome symbols separated; exact-session next-open target/SPY outcomes and missing-target count. No nearest-date fill. Cash-index return proxies not silently substituted. |
| Seasonality | Working | Complete months or half-months, mean/median, sample count, odd/even/excluded-year filters and complete-year overlays. No future full-year direction conditioning. |
| Quant | Working | Versioned default-rule firing feed across all 43 rules for the chosen pre-holdout ticker history; no forecast meaning. |
| Single Company | Working, provider-dependent | SEC-first/FMP-fallback quarterly statements with per-field units/currency/filing/source dates, current ratios, original-publication warnings and immutable captures. Current restated data is never a historical model input. |
| Leaders & Value: all nine boards | Working, provider-dependent | Revenue/net-income/operating-income/EPS/operating-cash-flow growth; margin, turnaround, positive trailing PE<20, acceleration. Quarter or TTM; missing/gappy/nonpositive bases withheld. First 100 selected names, stored data only. |
| Earnings Calendar | Working, provider-dependent | Ticker and selected-universe provider dates/actuals/estimates plus exact-event estimate capture changes. Timing unconfirmed; not original announcement/revision availability history. |
| Options Book | Working, research only | Explicit on-demand public capture, up to four nearest-30-day expiries within 180 days, OI sums and coverage. No executable order book/dealer inventory. |
| Options Surface | Working, partial inputs | Strike/DTE/OI scatter, IV/OI/bid/ask table and filters. Greeks/GEX/VEX/CEX/signed exposure unavailable. |
| Options Flow | Research substitute | Exact-contract OI differences between stored captures, not trade prints, aggressor direction or dealer positioning velocity. |
| Options Compare | Working | Up to four saved tickers, each with independent clocks; no false synchronized snapshot. |
| Options Archive | Working | Immutable forward-collected captures, explicit archived state and return to latest. No purchased/backfilled chain history. |
| Premium Boards / Lookup / rich-cheap dimensions | Research substitute | High-IV credit or low-IV debit condition receipts, puts/calls, configurable DTE/IV/OI/spread/fee. Bid-side credit, ask-side debit, bounded long-option and cash-secured-put scenarios. Not fair-value rich/cheap or expected return. |
| IV rank/percentile, bleed, reference-strike record, multi-leg target room | Input/evidence blocked | Dated quote/spot/OI history, verified deliverables, event/assignment inputs and net option outcomes absent. No IV-rank percentiles, win rates or time-value claims invented. |
| Off-exchange Daily Leaderboard / ticker receipts | Input blocked | No licensed TRF prints, venue/reporting timestamps or historical baseline. No synthetic blocks or inferred buy/sell direction. |
| Insider Buys | Working on-demand SEC/FMP path plus manual receipts | Bounded Form 4 XML import, source URL/hash, owner/role search, code-P acquisition filter, dates/notional, rejection/derivative counts. Direct SEC download and acceptance metadata distinguish verified archives from provider/manual filing-date claims. FMP derivative classification remains unknown. On-demand SEC collection requires configuration/access; dated FMP fallback is implemented. No scheduled feed. |
| Corporate actions | Working, provider-dependent | Dated Yahoo dividend/split observations, FMP fallback by family, event/source/capture clocks. Display only; no deliverable or adjustment approval. |
| FINRA aggregate context | Working, public-source-dependent | Exact-session short-sale and total reported volume, exempt subset, source/check dates; explicit prior-session selection. Separate from blocks, positions and direction. |
| Fund disclosures | Working, SEC-dependent | Existing 25-manager + VARA 13F page, source links, reconciliation, positions and security/option separation. |
| Desk / Watchlist | Consolidated | Server-revisioned lists (30 lists, 100 symbols each), pinned section shortcuts, explicit browser import/copy, export/restore staging and 409 conflict guard. No duplicate 28-card engine. |
| Alerts | Working | Explicit saved-data scans, deduplicated immutable condition observations, kind/unread filters, explicit idempotent acknowledgement. No auto-read mutation, push or trading actions. |
| Guide / Info / glossary | Working | Shared Info fields plus rule-specific formulas/examples, actual source receipts, caveats and learning links. Reference legal/account/settings actions intentionally excluded. |
| Model Health / Data Health / Journal | Consolidated | Existing immutable forecast/outcome/notes APIs, policy-wide health, selected data quality; no fabricated calibration/promotion. |
| Portfolio sizing / actual fills | Input/evidence blocked | No verified positions, equity/risk policy, fills or executable quotes. Existing journal is not a broker portfolio. |

## Reference Desk Catalog Mapping

All 28 visible reference titles map to the families above. The advertised 29th title was not
identified in discovery and is not invented here.

- Dashboard ten: Model Consensus, Directional Forecasts and Model Velocity remain evidence-blocked;
  Market Internals, Market Extremes, RS Leaders & Laggards and Index Spot consolidate into daily
  market/ticker/history; Global Liquidity, Macro Regime and Breadth Omen Watch use the explicit
  partial/blocked source boundaries above.
- Index four: Global RS Ranking, Sectors Accelerating and Sectors Decelerating consolidate into
  shared ranks/rotation. Probabilism Index is not copied; no calibrated probability blend exists.
- Options seven: Exposure Ladder, Compare Ladders, Level Map, Key Levels & Regime Reads,
  Gamma/Vanna Confluence, Positioning Velocity and Node Velocity require missing dated Greeks
  and assumptions. Actual OI surfaces, capture changes and comparisons are independent substitutes,
  never relabeled as dealer exposure.
- Monte Carlo Outlook maps to descriptive block bootstrap. Reporting Today and Growth Board map
  to captured earnings and the nine shared screens. Flagged Block Activity remains tape-blocked;
  Insider Buying has the labeled XML receipt path. Latest Rule Firings and Alert Stream are working.

## All 43 Independent Rule Definitions

Source of truth: `backend/app/services/terminal_rules.py`, version `alpha-setup-rules-v1`.
Every rule is working descriptive research, not a vendor implementation or validated trade signal.
Window is in exchange sessions; threshold units follow the exact formula (percent, RSI points or
multiple). Event means first episode entry unless an explicit crossing; state/each retain qualifying
dates before outcome-window thinning. All rules require complete causal warm-up and suppress gaps.

| # | Alpha rule ID / title | Defaults | Policy | Actual formula |
|---|---|---|---|---|
| 1 | `up_run` / Consecutive up days | N=5; threshold=1; controls: window, threshold | event | First session with N consecutive positive close returns and cumulative gain >= threshold%. |
| 2 | `down_run` / Consecutive down days | N=5; threshold=1; controls: window, threshold | event | First session with N consecutive negative close returns and cumulative loss >= threshold%. |
| 3 | `higher_highs` / Consecutive higher highs | N=5; threshold=5; controls: window | event | First session with N consecutive higher adjusted highs. |
| 4 | `lower_lows` / Consecutive lower lows | N=5; threshold=5; controls: window | event | First session with N consecutive lower adjusted lows. |
| 5 | `rsi_oversold` / RSI enters oversold | N=5; threshold=30; controls: threshold | event | First entry of Wilder RSI14 below threshold. |
| 6 | `rsi_overbought` / RSI enters overbought | N=5; threshold=70; controls: threshold | event | First entry of Wilder RSI14 above threshold. |
| 7 | `drop_5` / N-session drop | N=5; threshold=5; controls: window, threshold | event | First entry of close/close[N sessions ago]-1 <= -threshold%. |
| 8 | `rally` / N-session rally | N=5; threshold=5; controls: window, threshold | event | First entry of close/close[N sessions ago]-1 >= threshold%. |
| 9 | `macd_cross` / MACD bullish cross | N=5; threshold=5; controls: none | event | EMA12(close)-EMA26(close) crosses above its EMA9 signal. |
| 10 | `macd_bear` / MACD bearish cross | N=5; threshold=5; controls: none | event | EMA12(close)-EMA26(close) crosses below its EMA9 signal. |
| 11 | `death_cross` / Death cross | N=5; threshold=5; controls: none | event | SMA50 crosses below SMA200. |
| 12 | `golden_cross` / Golden cross | N=5; threshold=5; controls: none | event | SMA50 crosses above SMA200. |
| 13 | `reclaim_200` / Price reclaims SMA 200 | N=5; threshold=5; controls: none | event | Adjusted close crosses above SMA200. |
| 14 | `below_cross_200` / Price crosses below SMA 200 | N=5; threshold=5; controls: none | event | Adjusted close crosses below SMA200. |
| 15 | `above_cross_50` / Price crosses above SMA 50 | N=5; threshold=5; controls: none | event | Adjusted close crosses above SMA50. |
| 16 | `below_cross_50` / Price crosses below SMA 50 | N=5; threshold=5; controls: none | event | Adjusted close crosses below SMA50. |
| 17 | `reclaim_after` / Reclaims 200 after N below | N=5; threshold=5; controls: window | event | Close crosses above SMA200 after N immediately preceding sessions strictly below SMA200. |
| 18 | `below_200` / Below SMA 200 state | N=5; threshold=5; controls: none | state | Every session with close below SMA200; gap thinning is applied separately. |
| 19 | `break_after` / Breaks 200 after N above | N=5; threshold=5; controls: window | event | Close crosses below SMA200 after N immediately preceding sessions strictly above SMA200. |
| 20 | `stretch_up` / Stretched above SMA 20 | N=5; threshold=5; controls: threshold | event | First entry at least threshold% above SMA20. |
| 21 | `stretch_down` / Stretched below SMA 20 | N=5; threshold=5; controls: threshold | event | First entry at least threshold% below SMA20. |
| 22 | `bb_upper` / Above upper Bollinger band | N=5; threshold=5; controls: none | event | First entry above SMA20 + 2 population standard deviations of 20 closes. |
| 23 | `bb_lower` / Below lower Bollinger band | N=5; threshold=5; controls: none | event | First entry below SMA20 - 2 population standard deviations of 20 closes. |
| 24 | `near_high` / Near 52-week high | N=5; threshold=1; controls: threshold | event | First entry within threshold% below trailing 252-session maximum close. |
| 25 | `drawdown_52` / Drawdown from 52-week high | N=5; threshold=20; controls: threshold | event | First entry at least threshold% below trailing 252-session maximum close. |
| 26 | `near_low` / Near 52-week low | N=5; threshold=1; controls: threshold | event | First entry within threshold% above trailing 252-session minimum close. |
| 27 | `inside_day` / Inside day | N=5; threshold=5; controls: none | each | High <= previous high and low >= previous low; at least one inequality strict. |
| 28 | `wide_range` / Wide range day | N=20; threshold=2; controls: window, threshold | event | True range >= threshold times mean true range over preceding N sessions. |
| 29 | `tight_break` / Breaks tight close band | N=5; threshold=2; controls: window, threshold | event | Prior N closes span <= threshold% of their minimum; today's close exits that prior band. |
| 30 | `tight_state` / Inside tight close band | N=5; threshold=2; controls: window, threshold | state | Every session where N-close maximum/minimum-1 <= threshold%. |
| 31 | `first_high` / First 52-week high in a while | N=63; threshold=5; controls: window | event | Close exceeds prior 252 closes; no such record in preceding N sessions. |
| 32 | `first_low` / First 52-week low in a while | N=63; threshold=5; controls: window | event | Close falls below prior 252 closes; no such record in preceding N sessions. |
| 33 | `record_drawdown` / Drawdown from record close | N=5; threshold=20; controls: threshold | event | First entry at least threshold% below expanding maximum close on this file. |
| 34 | `record_below` / Below record close state | N=5; threshold=20; controls: threshold | state | Every session at least threshold% below expanding maximum close on this file. |
| 35 | `largest_range` / Largest range in a while | N=63; threshold=5; controls: window | each | True range exceeds every true range in preceding N sessions. |
| 36 | `volume_spike` / Volume spike | N=20; threshold=2; controls: window, threshold | event | Volume >= threshold times mean volume over preceding N sessions; positive volume required. |
| 37 | `gap_down` / Gap down | N=5; threshold=2; controls: threshold | each | Adjusted open / previous adjusted close - 1 <= -threshold%. |
| 38 | `gap_up` / Gap up | N=5; threshold=2; controls: threshold | each | Adjusted open / previous adjusted close - 1 >= threshold%. |
| 39 | `vol_spike` / Realized volatility spike | N=63; threshold=1.5; controls: window, threshold | event | 20-session sample standard deviation of returns >= threshold times mean of its preceding N readings. |
| 40 | `rsi_thrust` / RSI thrust | N=10; threshold=5; controls: window | event | RSI14 crosses above 60 with an RSI14 below 30 in the preceding N sessions. |
| 41 | `bb_thrust` / Bollinger thrust | N=10; threshold=5; controls: window | event | Close crosses above SMA20 after a close below lower Bollinger band within preceding N sessions. |
| 42 | `v_recovery` / V-recovery | N=20; threshold=10; controls: window, threshold | event | Close first recovers its level N sessions ago after an intervening close drawdown >= threshold%. |
| 43 | `snapback` / Snapback from drawdown | N=20; threshold=10; controls: window, threshold | event | First entry with close >= threshold% above trailing N-close minimum and that trough >=20% below expanding record. |

Each registry record also contains its own numerical/behavioral example and limitations, returned
by the API and rendered in the selected rule's Info panel. This registry, not the external catalog,
defines the method.

## Contracts And Safeguards

- Snapshot/ticker reads use existing evidence versions. Forecast-ledger guard withholds an uncaptured
  LONG SETUP's plan. Opening Terminal does not backfill forecasts.
- Study request identity pins dataset, source/target, rule/version, threshold/window, horizon,
  min gap, costs, holdout, matching mode and calendar filters. Requests, failures and results are
  separate append-only record kinds; JSON exports retain the full manifest.
- Holdout is removed before indicators, labels, matching and bootstrap. Entry is next adjusted open,
  exit is adjusted close at signal+horizon. The same entry/exit sessions apply to SPY. Net returns
  subtract round-trip bps/10000; no modeled stops, target fills, short borrow or executable P&L.
- Thinning uses max(horizon,minGap); pattern candidates also separate the match window and continuation.
  Missing/pending/skipped counts stay visible. Effective independent N and inferential confidence
  intervals remain unknown. Count, hit rate, AUC and simulated spread are not calibration.
- Historical return histograms include costs; matched/annual/bootstrap paths are explicitly gross
  normalized illustrations. Calendar filters are in the manifest. Fixed-rule feed uses default
  definitions on the pre-holdout history, not user-tuned thresholds or live forecasts.
- Company statements and ratio sources have separate capture clocks; available-at is unknown.
  Adjacent fiscal-period gaps invalidate growth comparisons. No causal earnings-revision claim.
- Option quote/OI/spot clocks remain null even if lastTradeDate exists. Captures are never live quotes.
  No dealer ownership/sign, probability, IV rank or actionable eligibility is inferred. Multiplier
  scenarios assume provider-labeled REGULAR means standard 100-share delivery; adjustment verification
  remains a gate. Fees are assumptions, not a complete execution-cost model.
- Workspace writes use transaction-protected optimistic revisions. All prior versions remain stored.
  Browser lists are only replaced on explicit Copy/Import actions. Read-only event requests never
  acknowledge alerts. Notifications are disabled.
- Form 4 XML is size bounded, entity/DTD disabled, hashed and retained; manual claims never become
  verified filing clocks. No automatic SEC-access bypass.
- Latest ratios/statements/chains are fetched only on command. Rotation uses bounded historical reads
  and cached immutable results. No 500-symbol automatic chain/fundamental download.

## API / Storage Inventory

Existing five operations retained: context GET, ticker GET, fundamental refresh POST, study POST,
stored-study GET. Fourteen added operations: market GET; company boards GET, company GET/POST;
options compare GET, options GET/POST; workspace GET/POST; events GET, scan POST, seen POST;
insiders GET, import POST. No extra top-level page and no dependency upgrade.

Shared EvidenceStore record kinds add market reconstructions, company captures, chains, workspace
revisions, alert observations/seen markers, manual Form 4 and source XML records. Graph edges link
data, source, methods, prior captures and alert results. Production financial records are not migrated.

## Validation And Genuine Remaining Work

Backend tests cover all 43 causal definitions/gaps, exact target/benchmark timing, holdout mutations,
cost changes, state/event distinctions, matches before query, source clocks, invalid spreads,
immutable archive identity, missing fundamentals, revision conflicts, alert deduplication/acknowledgement
and unsafe XML. Desktop/mobile tests cover controls, charts, selected context, Info, studies, options
views, statements, saved lists, backups, alerts and the existing app. Run the complete suite with
`backend/.venv/bin/python scripts/nightly.py`; reports are isolated synthetic evidence.

No paid feeds, orders, external accounts, deployment, commit or push are part of this work. Full
vendor feature parity is neither claimed nor scientifically justified. Remaining promotion requires
independent purged/embargoed out-of-sample evaluation, baseline/cost comparisons, calibrated forward
outcomes, point-in-time membership and appropriately licensed/date-stamped sources.

The ticker chart now has a descriptive indicator table directly below it: Wilder RSI14, MACD12/26/9 (line, signal, histogram), and ticker trading liquidity measured as 20-session average raw close times reported volume. All calculations run on the backend over the full stored history before the chart window is selected. Liquidity requires 20 positive-volume observations in the last 20 sessions; MACD requires at least 34 rows. Missing values remain unavailable. The receipt includes session, data snapshot, and indicator formula version. Dollar volume is a trading-liquidity proxy, not a global monetary liquidity index or an executable spread/depth estimate.

Historical liquidity, MACD, and RSI panels sit below the ticker price chart and above the latest-value table. They share the price chart history selector and synchronized session tooltips. MACD includes signal and histogram with a zero reference; RSI uses a fixed 0–100 scale and 30/70 references. The backend computes the series before slicing the selected window, preserving indicator warmup and missing-value gaps.

The ticker price chart also plots a pink **200-week MA** (simple, not weighted). `indicators.py` computes the mean of 200 completed exchange-week adjusted closes using the NYSE calendar, before chart-window slicing. It updates only on the actual last session of a week (including Thursday when Friday is a holiday); the partial current week never enters early. A missing or invalid weekly closing observation invalidates the rolling window rather than substituting an earlier day. The tracker shows the adjusted level, adjusted-price percentage distance, and completed week date; raw header prices are deliberately not mixed into this comparison. Requires roughly four years of usable weekly history; insufficient history remains unavailable. Indicator version is ticker-indicators-v2, with snapshot/session lineage and no trade recommendation.

User chart rules (`chart-user-rules-v1`): BUY condition is latest adjusted close <= completed 200-week SMA. SELL condition is latest adjusted close >= low + 2.618*(high-low). Automatic anchors use the selected chart window: lowest valid adjusted close, then highest subsequent confirmed peak (three observed sessions on each side). With no confirmed rising swing, the sell level is unavailable. The latest upswing does not move an unconfirmed peak/target upward. Range changes and newly confirmed higher peaks can change this current reference. Anchor dates/values are displayed. The dashed Fib line extends the chart domain and is explicitly a current reference, not a historical-known target or backtest. These descriptive user rules retain the backend NO TRADE action and snapshot/session lineage; they do not place trades or claim calibration/cost-adjusted returns.

The separate Stock Research page (`/research/{ticker}`) now also plots the pink 200-week MA and displays the latest chart-basis level. Its shared backend weekly helper uses completed NYSE weeks. Price fetching includes 1,600 calendar days of warmup before the display start. Adjusted weekly averages are rescaled to each raw candle price basis where Adj Close exists; otherwise a raw-close fallback is explicitly labeled. The research cache version was changed so older payloads cannot hide the new field.
