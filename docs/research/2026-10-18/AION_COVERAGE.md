# AION link census and functional coverage

Status: discovered route and mode census completed; control-level limitations are explicit. T = exercised and resulting output observed; O = live control observed, not exercised; D = built-in guide only; S = intentionally unexecuted side effect; B = attempted but provider blocked. Modes can have mixed coverage. No claim that unknown routes are exhausted.

| Internal route | State | Mode/control matrix and remaining work |
|---|---|---|
| [Dashboard](https://aionanalytics.com/terminal.html) | T/O | T daily High Beta and weighted NDX cards; T profile, 1H/4H/1D, membership, breadth expansion; O image/cone controls; T forecast/crash/statistical/consensus/extremes/liquidity histories; initial provider timeout recovered; weighted NDX intraday disabled |
| [Guide](https://aionanalytics.com/guide.html) | T | Read all rendered sections: overview, forecast, crash, statistical models, consensus, extremes, internals, macro, omen, status, liquidity, RS, Index, simulations, analogues, Quant, options, premium, fundamentals, blocks, cone, PI, profiles, Desk, Watchlist, Alerts, reading, glossary |
| [AION Index](https://aionanalytics.com/leaderboard.html) | T/O/D | T Search AAPL/detail/history/link; T Rankings, Sectors, Sector Visuals, Sector Index, Global Index; O Index timeframe switches/compare-all/score-price toggles; all six modes opened and outputs inspected |
| [Simulations](https://aionanalytics.com/simulations.html) | T/O/D | T AAPL Probabilistic Outlook/PI; T Blended Magnets, Raw Monte Carlo/backtest, Historical Paths AAPL/ticker selection; O universe/history/horizon controls and individual year-highlight selections |
| [Analogues](https://aionanalytics.com/scanner.html) | T/O/D | T loaded SPX scan/results/current chips; T setup selector and representative parameter labels; O parameter edits/minimum-gap/Scan; T Fractals, Cross Asset, Seasonality, Quant; O remaining filters |
| [Quant](https://aionanalytics.com/quant.html) | T/O | Rule chips, chart range, breadth overlays, daily feed, percentile tint, older days; page opened; representative output read |
| [Options](https://aionanalytics.com/options.html) | T/O/D | T SPY Book; T Surface/Flow/Compare/Archive and archived selection/Return to Live; O expiry-scope toggle; O exact strike/expiry inputs; D clamping definitions |
| [Premium Conditions](https://aionanalytics.com/premium_conditions.html) | T/O/D | T default rich puts standard near board; T Cheap/BAC expanded structures/AAPL Lookup; T Calls/Aggressive/Short/Far/OI>500/All conditions/build detail; O other numeric filter alternatives |
| [Fundamentals](https://aionanalytics.com/fundamentals.html) | T/O | T AAPL Single Company; T Leaders & Value/Earnings Calendar; T Revenue/Margin/Turnarounds/Value/Accelerating Growth board outputs; O net-income/operating-income/EPS/cash-flow alternate datasets, history depth/news links |
| [Off-Exchange Blocks](https://aionanalytics.com/darkblocks.html) | T/O | T leaderboard → RSPS ticker receipts/history and Insider Buys; O role/ticker filters and external filing destinations |
| [My Desk](https://aionanalytics.com/desk.html) | T/S | Empty page and Add Card picker/search inspected. Add/arrange/duplicate/import/reset/settings/share are unexecuted side effects |
| [Watchlist](https://aionanalytics.com/watchlist.html) | T/S | Empty page inspected; starring/removing deliberately not performed |
| [Alerts](https://aionanalytics.com/alerts.html) | T/O/S | Page and All/Risk category filters opened; 208-event stream read. Ordinary navigation may clear unread badge. Profile filter observed; notifications unexecuted |
| [Terms](https://aionanalytics.com/terms.html) | T | 27-section page opened/read; no agreement acceptance |
| [VIX analogue link](https://aionanalytics.com/scanner.html?ticker=VIX) | O/D | Internal ticker-link class; VIX cash-index special case guide-only |
| [AAPL simulation](https://aionanalytics.com/simulations.html?ticker=AAPL) | T | Cross-page query route exercised |

## Guide anchor census (all read as one rendered page)

[Overview](https://aionanalytics.com/guide.html#overview), [AI Forecast](https://aionanalytics.com/guide.html#ai-forecast), [Crash](https://aionanalytics.com/guide.html#crash-detection), [Statistics](https://aionanalytics.com/guide.html#stat-models), [Consensus](https://aionanalytics.com/guide.html#consensus), [Extremes](https://aionanalytics.com/guide.html#market-extremes), [Internals](https://aionanalytics.com/guide.html#market-internals), [Macro](https://aionanalytics.com/guide.html#macro-regime), [Omen](https://aionanalytics.com/guide.html#breadth-omen), [Status](https://aionanalytics.com/guide.html#system-status), [Liquidity](https://aionanalytics.com/guide.html#global-liquidity), [RS](https://aionanalytics.com/guide.html#relative-strength), [Index](https://aionanalytics.com/guide.html#aion-index), [Simulations](https://aionanalytics.com/guide.html#monte-carlo), [Analogues](https://aionanalytics.com/guide.html#index-analogues), [Quant](https://aionanalytics.com/guide.html#quant), [Options](https://aionanalytics.com/guide.html#options-heatmaps), [Premium](https://aionanalytics.com/guide.html#premium-conditions), [Fundamentals](https://aionanalytics.com/guide.html#fundamentals), [Blocks](https://aionanalytics.com/guide.html#off-exchange-blocks), [Outlook](https://aionanalytics.com/guide.html#predictive-outlook), [PI](https://aionanalytics.com/guide.html#probabilism-index), [Profiles](https://aionanalytics.com/guide.html#profiles), [Desk](https://aionanalytics.com/guide.html#my-desk), [Watchlist](https://aionanalytics.com/guide.html#watchlist), [Alerts](https://aionanalytics.com/guide.html#alerts), [Reading](https://aionanalytics.com/guide.html#reading), [Glossary](https://aionanalytics.com/guide.html#glossary).

## External-link classes

TradingView ticker charts observed, not opened. News publisher stories observed, not opened. SEC filing links observed in live Insider Buys; external destinations not opened. Community checkout observed, not opened because outside research functionality and may create payment/account flow. Settings menu inspected; subscription purchase/manage, support mail, setting changes and logout unexecuted. No outbound communication, payments or authentication changes.


## Closure statistics and scope

Fourteen unique internal research/help route classes opened, plus the initial public sign-in and linked alternate-subdomain sign-in entry point. Twenty-eight primary page-mode classes opened: Index (6), Simulation (4), Options (5), Analogues and Quant (5), Premium Boards and Lookup (2), Fundamentals (3), Blocks (3). Dashboard added three timeframe classes (1H/4H/1D). Premium rich/cheap is a nested screen dimension, both exercised, not another independent algorithm count. All 28 visible Guide jump destinations were read in its rendered body, including the glossary and reading framework; its own headline section count is 25. Terms has 27 visible sections.

No newly discovered research route remained in header/footer/Guide/representative crosslinks at closure. Remaining unexercised classes: individual parameter permutations, all 43 analogue scans as separate algorithms, all nine financial boards as independent datasets, every hover tooltip, chart pan/zoom/colour variation, export/clipboard actions, populated Watchlist and mounted Desk behavior, external news/SEC/TradingView destinations, account/password/subscription/community/payment functions. These are enumerated, not claimed tested. Live macro/omen History/Methodology text was not operable via accessibility click; Guide/Terms supplied corresponding documentation. The earlier connection timeout was recovered; no connection blocker remains.

### Additional destinations and exclusions

[Public entry](https://aionanalytics.com/) T; [alternate entry](https://ai.aionanalytics.com/) T login landing only, no credentials submitted. Settings menu T read-only, all toggles/account actions S. External chart/news/filing links are outbound evidence conveniences, not new internal functional routes. Community and purchase links deliberately unopened. Terms anchors remain legal sections, not additional application modes.


## Final depth check

Premium Calls/Aggressive/Short/Far and representative OI/condition filters were exercised; Build Detail read and initial rich-put-standard-near/Any filters restored. Fundamental margin, turnaround, value and acceleration boards were separately inspected. Feature catalog in AION_FEATURE_CATALOG.md enumerates 43 setup names, parameter semantics available from Guide/UI, statistical/consensus components, profiles, nine boards and all 28 visible desk-card titles against the live advertised count of 29. The missing advertised card cannot be identified from the visible picker; it is a documented discrepancy, not an invented entry.
