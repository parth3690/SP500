# AION visible feature catalog

October 18, 2026. Definitions below describe visible UI and built-in Guide claims, not audited algorithms or independent predictive evidence. Exact undisclosed feature transformations, fitting procedures, selection thresholds and model formulas remain unavailable. Do not infer them from familiar names. No proprietary implementation was extracted. [Coverage](AION_COVERAGE.md) records exercised versus observed controls.

## Analogue setup catalog

The [Analogues](https://aionanalytics.com/scanner.html) selector visibly lists 43 setups. [Guide](https://aionanalytics.com/guide.html#index-analogues) explains their meaning. Shared inputs are the chosen name's daily history, adjustable setup dials where applicable, and minimum trading-day gap between matches. Outputs are dates/counts, realized forward horizons, pending windows and descriptive statistics; not executable strategies or calibrated forecasts. The live common minimum-gap control was five sessions. UI dials retain state, so observed values are not asserted as factory defaults. Selecting a rule without running a new scan does not validate its statistics.

| # | Visible setup name | Documented condition and parameter meaning |
|---|---|---|
| 1 | Consecutive up days | A run of positive daily returns; minimum run length and optional gain dial. UI labels Min days/Min gain percent observed on initial selected rule |
| 2 | Consecutive down days | A run of negative daily returns; run length; full exact implementation unavailable |
| 3 | Consecutive higher highs | Daily high exceeds prior high over a stated run; run length |
| 4 | Consecutive lower lows | Daily low below prior low over a stated run; run length |
| 5 | RSI oversold | RSI below threshold; live dial labeled RSI BELOW; observed value 25. RSI period/smoothing and crossing versus state implementation not established |
| 6 | RSI overbought | RSI above threshold; Guide uses conventional overbought context; exact implementation unavailable |
| 7 | N-day drop | Cumulative decline over a window; live labels WINDOW and MIN DROP percent, observed 5 and 8 |
| 8 | N-day rally | Cumulative gain over a window exceeding a threshold; window and percentage |
| 9 | MACD bullish cross | MACD crosses above its signal line; exact spans/smoothing unavailable |
| 10 | MACD bearish cross | MACD crosses below signal; exact spans/smoothing unavailable |
| 11 | Death cross (50 below 200) | 50-day SMA crosses below 200-day SMA |
| 12 | Golden cross (50 above 200) | 50-day SMA crosses above 200-day SMA |
| 13 | Price crosses above 200d | Price crosses above 200-day SMA |
| 14 | Price crosses below 200d | Price crosses below 200-day SMA |
| 15 | Price crosses above 50d | Price crosses above 50-day SMA |
| 16 | Price crosses below 50d | Price crosses below 50-day SMA |
| 17 | Reclaims 200d after N days below | Reclaim event after a qualifying prior run below; N is duration |
| 18 | Below 200d SMA | Ongoing below-average state; do not conflate with first-cross event |
| 19 | Breaks below 200d after N days above | Break event after qualifying run above; N is duration |
| 20 | Stretched above 20d SMA | Positive distance from 20-day mean exceeds threshold; distance percentage |
| 21 | Stretched below 20d SMA | Negative distance from 20-day mean exceeds threshold; distance percentage |
| 22 | Above upper Bollinger band | Price above upper volatility band; Guide describes two standard deviations, exact price/window implementation unavailable |
| 23 | Below lower Bollinger band | Price below lower volatility band; same caveat |
| 24 | Near 52-week high | Distance below trailing annual high within tolerance |
| 25 | Drawdown from 52-week high | Decline from annual peak reaches threshold; exact repeated-event policy unavailable |
| 26 | Near 52-week low | Distance from trailing annual low within tolerance |
| 27 | Inside day | Today's high and low contained inside prior day's range |
| 28 | Wide range day | Daily range unusually large versus recent average; range multiple/lookback as configured, exact formula unavailable |
| 29 | Tight close band | A run of closes inside a narrow band, dated on first break above/below it. Live labels MIN DAYS and BAND percent |
| 30 | Inside a tight close band | Every ongoing session with a qualifying close band still holding; length/width rather than breakout event |
| 31 | First 52-week high in a while | Annual record close after a period with no such record; prior absence duration |
| 32 | First 52-week low in a while | Annual low close after a period with none; prior absence duration |
| 33 | Drawdown from the record close | First close a chosen share below highest close on file, once per episode |
| 34 | Below the record close | Every session at least chosen share below record; state version of prior event |
| 35 | Largest daily range in a while | Range wider than every range in lookback, measured from prior close where gapped; lookback duration |
| 36 | Volume spike | Volume above historical average by multiple; disabled for no-volume series such as VIX |
| 37 | Gap down | Open below prior close beyond percentage threshold |
| 38 | Gap up | Open above prior close beyond percentage threshold |
| 39 | Realized volatility spike | Short realized volatility rises relative to its own average; exact estimator/windows unavailable |
| 40 | RSI thrust (Zweig-style) | RSI moves from oversold to strong momentum within bounded window; Guide describes below 30 then above 60, not verified as immutable defaults |
| 41 | Bollinger thrust (lower band to above 20d) | Moves from below lower band back above 20-day average |
| 42 | V-recovery (drop then full recovery) | Significant drop followed by complete recovery within a chosen window; duration and drawdown parameters |
| 43 | Snapback from drawdown | A defined recovery after deep drawdown; percentage and window parameters, exact formula unavailable |

Forty-three rule outputs were not all run. All names were read from live menu; rule meaning from Guide. Representative oscillator, cumulative-return and close-band parameter controls were selected and read. No undocumented parameter ranges/defaults or profitability claims are implied. Dated-condition footnotes distinguish first events from states; setup detection chips run the selected condition, not automatically its event analogue. Minimum gap does not make overlapping forward windows independent.

Additional analysis modes share these scans: Fractals overlays recent matching paths/continuations; Cross Asset joins instance dates to another series and compares baseline; Seasonality groups complete years/months/half-months, with cycle/even-odd/prior-year/exclusion/mean-median filters; Quant records fixed rule markers and cross-sectional firing breadth. Selecting full-year up/down histories is hindsight descriptive filtering, not a historically available forecast feature.

## Statistical and consensus components

[Dashboard](https://aionanalytics.com/terminal.html) daily consensus comprises eight votes: 3-day directional forecast, 10-day forecast, 20-day forecast, crash model, Price Trend, Market Breadth, Volatility Envelope, Momentum Strength. The directional/statistical bullish threshold is above 50 percent; crash contributes bullish at 15 percent or below. Daily verdict is two-thirds or more bullish, neutral at half, bearish below half. These votes share input information and are not independent confirmations. Intraday uses four statistical votes only, not eight ML votes.

| Component | Visible input concept | Output | Limitation |
|---|---|---|---|
| Price Trend | Price versus moving averages | Regime, historical mean return, share positive | Exact lookbacks/transforms/regime-fit rule unavailable |
| Market Breadth | Participation across basket members | Same three fields | Universe/weights and sample dependence affect history |
| Volatility Envelope | Position in price volatility range | Same three fields | Regime is a historical classification, not calibrated certainty |
| Momentum Strength | Rate of change/directional persistence | Same three fields | Correlates with Trend and relative strength |
| Forecast horizons | Vendor ML ensemble over price/volume/breadth/volatility | 3/10/20-session directional readings | Forecast histories re-score; no calibration report established |
| Crash model | Drawdown-condition features | 20-session tail-risk reading and risk scale | Event definition/cost-aware hedge value not established |

Statistical daily horizon is labeled roughly 10–30 trading days; 1H is 10–30 hourly bars, roughly 1.5–4.5 sessions; 4H roughly 6–18 sessions. Exact annualization/session conversion follows vendor files and was not audited. Retired second statistical model before September 10, 2026 explains older nine-vote histories. Signal count must be versioned. System Status publishes AUC; AUC is not a probability calibration certificate.

Per-ticker Simulation includes five statistical components (adding Trend and Momentum as a separate field), while Probabilism Index adds relative-strength information as a sixth score. This is distinct from Dashboard four-stat/eight-vote roster. Exact implementation unavailable; internal design should track component identity and dependency rather than copy opaque blends.

## Profile catalog

Live Dashboard dropdown groups Index and Sector profiles. All profiles use independent basket context per vendor Guide; today's basket can be applied historically. Weighted broad indices are daily-only in observed UI; equal-weight baskets count constituents equally. Membership counts vary by page/time and must not be treated as permanent.

Index group: HIGH BETA, NDX (EQUAL WEIGHT), NDX (WEIGHTED), SPX (EQUAL WEIGHT), SPX (WEIGHTED), INVERSE BETA, INDEXES.

Sector group: AI INFRA, BIOTECH, BOOMER, CHINA, CRYPTO, CYBER, DATA CENTER, DEFENSE, DRONES, ENERGY, EV / AUTONOMY, FINTECH, GAMING, GLP-1, MAG7, MATERIALS, MEMORY, METALS, NUCLEAR, PHOTONICS, QUANTUM, ROBOTICS, SEMIS, SOFTWARE, SOLAR, SPACE, STORAGE, STREAMING.

These labels include themes, styles, leveraged/inverse products and overlapping memberships rather than a clean mutually exclusive economic-sector taxonomy. Global ranking universes, profile counts and distinct company counts therefore differ. Guide explains only a subset of current profiles in detail. No undocumented membership construction or rebalance rule inferred.

## Fundamental board catalog

[Fundamentals](https://aionanalytics.com/fundamentals.html) live board selector contains nine screens. Shared growth view compares latest four filed quarters to preceding four on TTM mode; Quarter compares latest quarter with preceding quarter and is seasonal. Vendor excludes gappy/unstable filings, one-time-item quarters and market values below 100 million dollars; precise QC rules unavailable. Visible current/prior values permit auditing percentages, but sign/zero-denominator handling must not be assumed from labels.

| Board | Visible definition/output | Formula availability |
|---|---|---|
| Revenue growth | Revenue current TTM versus preceding TTM, or quarterly mode; percent growth and both bases | Growth relation stated; exact sign/zero safeguards unavailable |
| Net income growth | Same comparison for net income | Exact inclusion/sign safeguards unavailable |
| Operating income growth | Same for operating income | Exact inclusion/sign safeguards unavailable |
| Earnings per share growth | Same for diluted EPS | Split/share-count/recast safeguards unavailable |
| Cash flow growth | Operating cash flow, not free cash flow | Exact TTM assembly/restatement policy unavailable |
| Margin expansion | Current operating margin, year-ago margin, percentage-point change | Current minus prior margin visible; exact revenue/operating income mapping unavailable |
| Turnarounds | Current/prior net income and absolute dollar swing | Observed nonpositive prior to positive current examples; full eligibility rule not explicitly disclosed |
| Value under 20 times earnings | Forward mode ranks price versus next-fiscal-year consensus earnings; trailing mode uses positive reported TTM earnings; under 20 times, market value above 100 million | Current live description excludes missing estimates from Forward; differs from marketing's fallback claim. Loss-makers excluded |
| Accelerating growth | Positive revenue growth increasing in each of last four readings; displays four year-over-year values and pickup | Rank by latest-minus-oldest growth reading, percentage points; exact restatement/QC handling unavailable |

Revenue, Margin, Turnarounds, Value and Accelerating Growth boards were opened separately; remaining four selector options were enumerated as the same data-family screen, not independently verified datasets. Current Value screen has Forward/Trailing controls rather than silently mixing denominator types.

## My Desk card catalog

[Desk](https://aionanalytics.com/desk.html) advertises 29 cards from eight sections. Full picker was scrolled and searched. **Twenty-eight visible titles were enumerated**, across eight sections below. A 29th is not identifiable in the visible picker; do not invent it or count the header as proof. Card creation was not submitted.

| Section | Visible card names | Parameters |
|---|---|---|
| Dashboard (10) | Model Consensus; Directional Forecasts; Market Internals; Market Extremes; RS Leaders & Laggards; Global Liquidity; Macro Regime; Breadth Omen Watch; Index Spot; Model Velocity | Profile where appropriate |
| AION Index (4) | Global RS Ranking; Probabilism Index; Sectors Accelerating; Sectors Decelerating | Canonical board context |
| Options (7) | Exposure Ladder; Compare Ladders; Level Map; Key Levels & Regime Reads; Gamma / Vanna Confluence; Positioning Velocity; Node Velocity | Ticker, surface where appropriate; saved comparison set |
| Simulations (1) | Monte Carlo Outlook | Ticker |
| Fundamentals (2) | Reporting Today; Growth Board | Board selector |
| Off-Exchange Blocks (2) | Flagged Block Activity; Insider Buying | Canonical feed |
| Quant (1) | Latest Rule Firings | Canonical rule feed |
| Alerts (1) | Alert Stream | Canonical event stream |

Cards reuse source-page data/cadence by vendor description. Browser-local persistence, named layouts, duplicate/retarget/share/import/recovery are workflow features, not separately validated models. The guide's older 19-card count disagrees with both current advertised 29 and enumerated 28.

## Premium screen depth check

Calls, Aggressive, Short, Far, OI above 500 and every-condition filters were exercised. Header confirmed call side and aggressive mode; short lens loaded 14-day contracts and explained faster decay/ten-session movement window; far loaded 91-day examples. Combining OI and all conditions yielded one large-cap name and an explicit zero-of-tier result for small/mid caps. Aggressive surfaces earnings names with flags rather than excluding them and can admit zero-OI contracts; it is a relaxed screen, not improved evidence.

Build Detail revealed actual expiry policies beyond rounded dial labels: Near is 21–49 days nearest 35; Short nearest 14 within 7–20, never widened; Far farthest within 60–95, widened once to 28–95 if needed. These are vendor-visible rules, not a proposed internal policy. All IV-history names were currently provisional according to Build Detail; before 60 sessions, IV condition compares implied to realized alone. A filter may pass despite unavailable spread because liquidity uses OI only. Initial rich/puts/standard/near/Any filters were restored after exploration.

## Internal design implication

Treat these capabilities as reusable data/features/evidence views. A signal requires independent point-in-time validation, executable cost assumptions, honest independent samples, calibration eligibility and immutable forward scoring. Do not reproduce proprietary parameters or call a visual concentration score a probability. Current Alpha code remains unaudited; mappings in PRD are proposed requirements, not confirmed missing implementations.
