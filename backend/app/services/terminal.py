from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

from . import research
from .evidence_data import completed_session, load_bars, schedule
from .evidence_decisions import DECISION_VERSION, current_decisions
from .evidence_research import COSTS, model_health
from .evidence_store import EvidenceStore, identity, utc_now
from .indicators import compute_macd_series, compute_rsi_series, compute_sma_series, compute_weekly_sma_series, chart_strategy_levels
from .terminal_methods import GLOSSARY, METHODS, VERSION
from .terminal_rules import CATALOG, RULES, evaluate as evaluate_rule
from .terminal_lab import calendar_views, pattern_matches, rule_feed

STUDY_VERSION = "terminal-historical-study-v2"


def frozen_decision_ids(store: EvidenceStore) -> set:
    with store.connect() as db:
        return {row[0] for row in db.execute("SELECT json_extract(payload, '$.decisionId') FROM records WHERE kind='forecast'") if row[0]}


def ledger_guard(row: dict, recorded: set) -> dict:
    if row["action"] != "LONG SETUP" or row["decisionId"] in recorded:
        return row
    return {**row, "action": "WATCH", "plan": None,
            "reason": "Setup has no matching frozen forecast. Refresh/evaluate the shared pipeline before treating it as a recorded paper idea."}


def number(value):
    try:
        return round(float(value), 6) if np.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def context(store: EvidenceStore, snapshot: Optional[dict], tickers: Optional[list[str]] = None) -> dict:
    expected = completed_session()
    decisions = current_decisions(store, snapshot, expected)
    recorded = frozen_decision_ids(store)
    universe = (tickers if tickers is not None else snapshot["universe"]) if snapshot else (tickers or [])
    selected = set(universe)
    rows = [ledger_guard(row, recorded) for row in decisions["rows"] if row["ticker"] in selected]
    rows.sort(key=lambda row: (row["strengthRank"] is None, row["strengthRank"] or 0, row["ticker"]))
    # Preserve the existing rank key, with a local order for the selected subset.
    ranks = [{**{key: row[key] for key in ("ticker", "name", "sector", "price", "asOf", "strengthRank", "relativeStrengthPct", "volatilityPct", "action", "reason")},
              "scopeRank": i + 1 if row["strengthRank"] is not None else None} for i, row in enumerate(rows)]
    quality = [q for q in snapshot["symbols"] if q["ticker"] in selected] if snapshot else []
    missing = sorted(selected - {q["ticker"] for q in quality})
    quality.extend({"ticker": ticker, "status": "missing", "asOf": None, "rows": 0, "issues": ["Not in this snapshot"]} for ticker in missing)
    sectors = []
    for name in sorted({row["sector"] for row in rows}):
        members = [row for row in rows if row["sector"] == name]
        valid = [row for row in members if row["relativeStrengthPct"] is not None and row["action"] != "DATA BLOCKED"]
        sectors.append({"sector": name, "members": [row["ticker"] for row in members], "evaluated": len(valid),
                        "meanExcessPct": number(np.mean([row["relativeStrengthPct"] for row in valid])) if valid else None})
    valid = [row for row in rows if row["action"] != "DATA BLOCKED" and row["checks"]]
    trend = sum(any(c["key"] == "trend" and c["passed"] for c in row["checks"]) for row in valid)
    return {"schemaVersion": VERSION, "generatedAt": utc_now(), "snapshot": snapshot, "expectedSession": expected,
            "universe": universe, "ranks": ranks, "sectors": sectors, "quality": quality,
            "regime": decisions["regime"], "trendParticipationPct": number(100 * trend / len(valid)) if valid else None,
            "evaluated": len(valid), "requested": len(universe), "missing": missing,
            "status": "empty" if not snapshot or not universe else "stale" if snapshot["asOf"] != expected else "partial" if missing or len(valid) != len(universe) else "ready",
            "tradeAction": "NO TRADE", "probability": None, "reasons": decisions["liveBlockers"],
            "modelHealth": model_health(store, DECISION_VERSION), "methods": METHODS, "glossary": GLOSSARY,
            "costs": COSTS, "holdoutStart": store.setting("holdout_start"), "holdoutTouched": False,
            "studyCount": store.count("terminal_study"), "rules": CATALOG, "jobs": store.jobs(),
            "snapshots": [{k: s[k] for k in ("id", "asOf", "createdAt", "scope", "coveragePct")} for s in store.list("snapshot", 20)]}


def fundamentals(store: EvidenceStore, ticker: str) -> Optional[dict]:
    with store.connect() as db:
        pointer = db.execute("SELECT value FROM settings WHERE key=?", (f"terminal-fundamentals:{ticker}",)).fetchone()
    report = store.get("terminal_fundamentals", pointer[0]) if pointer else None
    if report:
        report["stale"] = datetime.fromisoformat(report["createdAt"]) < datetime.now(timezone.utc) - timedelta(days=1)
    return report


def refresh_fundamentals(store: EvidenceStore, ticker: str) -> dict:
    raw = research.fetch_ticker_info(ticker)
    fields = {}
    for key in ("trailingPE", "forwardPE", "priceToSales", "marketCap", "beta"):
        value = number(raw.get(key))
        if key != "beta" and value is not None and value <= 0:
            value = None
        fields[key] = {"value": value, "source": raw.get("fieldSources", {}).get(key) or "Yahoo/FMP adapter; field attribution unavailable",
                       "sourceAsOf": None, "availableAt": None}
    created = utc_now()
    key = identity([ticker, fields, created])
    result = {"id": key, "ticker": ticker, "createdAt": created, "fields": fields, "stale": False,
              "status": "partial" if any(field["value"] is None for field in fields.values()) else "available",
              "displayOnly": True, "publicationTimeKnown": False}
    if all(field["value"] is None for field in fields.values()):
        result["status"] = "unavailable"
    with store.connect() as db:
        store.insert(db, "terminal_fundamentals", result)
        store.edge(db, "terminal_fundamentals", key, "fetched_from", "source", "research_fundamentals_adapter", {"retrievedAt": created})
        db.execute("INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (f"terminal-fundamentals:{ticker}", key))
    return result


def ticker_detail(store: EvidenceStore, snapshot: dict, ticker: str, lookback: int) -> dict:
    frame = load_bars(store, snapshot["id"], ticker).get(ticker)
    quality = next((q for q in snapshot["symbols"] if q["ticker"] == ticker), None)
    decisions = current_decisions(store, snapshot, completed_session())
    decision = next((r for r in decisions["rows"] if r["ticker"] == ticker), None)
    if decision:
        decision = ledger_guard(decision, frozen_decision_ids(store))
    chart = []
    chart_rules = chart_strategy_levels(pd.Series(dtype=float), pd.Series(dtype=float), lookback)
    indicators = {"version": "ticker-indicators-v2", "weeklySma200": None, "weeklySma200DistancePct": None, "weeklySma200AsOf": None, "asOf": None, "rsi": None, "macd": None, "signal": None, "histogram": None, "liquidityDollarVolume20": None}
    if frame is not None and not frame.empty:
        close = frame["adj_close"]
        series = pd.DataFrame({"close": close, "sma50": compute_sma_series(close, 50),
                               "sma200": compute_sma_series(close, 200), "rsi": compute_rsi_series(close)})
        # Include future sessions through week-end so a partial week cannot enter the average.
        calendar = schedule(close.index[0].date().isoformat(),
                            (close.index[-1] + pd.Timedelta(days=7)).date().isoformat()).index
        series["weeklySma200"] = compute_weekly_sma_series(close, calendar)
        chart_rules = chart_strategy_levels(close, series["weeklySma200"], lookback)
        level = number(series["weeklySma200"].iloc[-1])
        week_ends = pd.Series(calendar, index=calendar).groupby(calendar.to_period("W-FRI")).last()
        completed_ends = week_ends[week_ends <= close.index[-1]]
        indicators.update({"weeklySma200": level,
                           "weeklySma200DistancePct": number((close.iloc[-1] / level - 1) * 100) if level else None,
                           "weeklySma200AsOf": completed_ends.iloc[-1].date().isoformat() if level and len(completed_ends) else None})
        macd = compute_macd_series(close)
        valid_volume = frame["volume"].where(frame["volume"] > 0)
        dollar_volume = frame["close"].where(frame["close"] > 0) * valid_volume
        indicators.update({"asOf": frame.index[-1].date().isoformat(),
                           "rsi": number(series["rsi"].iloc[-1]),
                           "macd": number(macd["macdLine"].iloc[-1]) if len(close) >= 34 else None,
                           "signal": number(macd["signalLine"].iloc[-1]) if len(close) >= 34 else None,
                           "histogram": number(macd["histogram"].iloc[-1]) if len(close) >= 34 else None,
                           "liquidityDollarVolume20": number(dollar_volume.rolling(20, min_periods=20).mean().iloc[-1])})
        series["liquidityDollarVolume20"] = dollar_volume.rolling(20, min_periods=20).mean()
        for column, source in (("macd", "macdLine"), ("signal", "signalLine"), ("histogram", "histogram")):
            series[column] = macd[source].copy()
            series.loc[series.index[:33], column] = float("nan")
        chart = [{"session": day.date().isoformat(), **{key: number(value) for key, value in row.items()}}
                 for day, row in series.tail(lookback).iterrows()]
    return {"ticker": ticker, "dataVersion": snapshot["id"], "asOf": quality.get("asOf") if quality else None,
            "status": "unavailable" if not chart else "stale" if snapshot["asOf"] != completed_session() else quality["status"],
            "price": number(frame["close"].iloc[-1]) if frame is not None and len(frame) else None,
            "chart": chart, "chartRules": chart_rules, "indicators": indicators, "decision": decision, "quality": quality, "fundamentals": fundamentals(store, ticker),
            "tradeAction": "NO TRADE", "probability": None,
            "options": {"status": "unavailable", "contracts": [], "probability": None,
                        "missing": METHODS["options"]["dependencies"], "realizedVolatilityPct": decision["volatilityPct"] if decision and decision["action"] != "DATA BLOCKED" else None}}


def rule_events(close: pd.Series, rule: str, threshold: float) -> pd.Series:
    if rule == "rsi_oversold":
        state = compute_rsi_series(close) < threshold
    elif rule == "rsi_overbought":
        state = compute_rsi_series(close) > threshold
    elif rule == "macd_cross":
        macd = compute_macd_series(close)
        state = macd["macdLine"] > macd["signalLine"]
    elif rule == "reclaim_200":
        average = compute_sma_series(close, 200)
        return (close > average) & (close.shift() <= average.shift())
    elif rule == "drop_5":
        state = close.pct_change(5, fill_method=None) <= -threshold / 100
    else:
        raise ValueError("Unknown rule")
    return state & ~state.shift(1, fill_value=False)


def summarize_periods(rows: list[dict]) -> dict:
    if not rows:
        return {"samples": 0, "grossMeanPct": None, "netMeanPct": None, "netMedianPct": None, "netExcessPct": None, "histogram": []}
    values = np.asarray([row["netPct"] for row in rows])
    counts, edges = np.histogram(values, bins=min(12, max(3, int(np.sqrt(len(values))))))
    return {"samples": len(rows), "grossMeanPct": number(np.mean([row["grossPct"] for row in rows])),
            "netMeanPct": number(values.mean()), "netMedianPct": number(np.median(values)),
            "netExcessPct": number(np.mean([row["netExcessPct"] for row in rows])),
            "histogram": [{"low": number(edges[i]), "high": number(edges[i + 1]), "count": int(n)} for i, n in enumerate(counts)]}


def study(store: EvidenceStore, snapshot: dict, ticker: str, horizon: int, rule: str, threshold: float, cost_bps: float,
          window: int = 5, min_gap: int = 5, target_ticker: Optional[str] = None, mode: str = "rules",
          excluded_years: Optional[list[int]] = None, parity: str = "all", grouping: str = "month") -> dict:
    cutoff = store.setting("holdout_start")
    target_ticker = target_ticker or ticker
    excluded_years = sorted(set(excluded_years or []))
    params = {"dataVersion": snapshot["id"], "ticker": ticker, "horizon": horizon, "rule": rule,
              "threshold": threshold, "costBps": cost_bps, "holdoutStart": cutoff, "version": STUDY_VERSION,
              "window": window, "minGap": min_gap, "targetTicker": target_ticker, "mode": mode,
              "excludedYears": excluded_years, "parity": parity, "grouping": grouping}
    key = identity(params)
    existing = store.get("terminal_study", key)
    if existing:
        return existing
    store.put("terminal_study_request", {"id": key, "createdAt": utc_now(), "params": params})
    try:
        frame = load_bars(store, snapshot["id"], ticker).get(ticker)
        spy = load_bars(store, snapshot["id"], "SPY").get("SPY")
        target = load_bars(store, snapshot["id"], target_ticker).get(target_ticker)
        if frame is None or spy is None or target is None:
            raise ValueError("Stored trigger, target and SPY history are required. Refresh this universe first.")
        # Slice before indicators, label construction and bootstrap fitting; holdout never enters the study.
        end = min(pd.Timestamp(cutoff) - pd.Timedelta(days=1), frame.index[-1], spy.index[-1])
        start = max(frame.index[0], spy.index[0])
        if end <= start:
            raise ValueError("No pre-holdout history is available")
        days = schedule(start.date().isoformat(), end.date().isoformat()).index
        trigger, stock, market = frame.reindex(days), target.reindex(days), spy.reindex(days)
        if len(stock) < 253 + horizon:
            raise ValueError("At least 253 plus horizon sessions before the reserved holdout are required")
        events = evaluate_rule(trigger, rule, window, threshold)
        matches = None
        if mode == "patterns":
            events, matches = pattern_matches(trigger, window, horizon, min_gap, excluded_years)
        event_rows, base_rows = [], []
        raw_events, pending, skipped, overlap, eligible = 0, 0, 0, 0, -1

        def outcome(i):
            path, bench = stock.iloc[i + 1:i + horizon + 1], market.iloc[i + 1:i + horizon + 1]
            if any(d.year in excluded_years for d in days[i:i+horizon+1]) or (parity != "all" and days[i].year % 2 != (1 if parity == "odd" else 0)):
                return None
            if len(path) != horizon or path[["adj_open", "adj_close"]].isna().any().any() or bench[["adj_open", "adj_close"]].isna().any().any():
                return None
            gross = float(path["adj_close"].iloc[-1] / path["adj_open"].iloc[0] - 1) * 100
            benchmark = float(bench["adj_close"].iloc[-1] / bench["adj_open"].iloc[0] - 1) * 100
            return {"signalSession": days[i].date().isoformat(), "entrySession": days[i + 1].date().isoformat(),
                    "exitSession": days[i + horizon].date().isoformat(), "grossPct": number(gross),
                    "netPct": number(gross - cost_bps / 100), "benchmarkPct": number(benchmark),
                    "netExcessPct": number(gross - cost_bps / 100 - benchmark)}

        for i in range(252, len(days)):
            if (i - 252) % horizon == 0 and i + horizon < len(days):
                row = outcome(i)
                if row:
                    base_rows.append(row)
            if not events.iloc[i]:
                continue
            raw_events += 1
            if i + horizon >= len(days):
                pending += 1
                continue
            if i < eligible:
                overlap += 1
                continue
            if trigger["adj_close"].iloc[i - 252:i + 1].isna().any():
                skipped += 1
                continue
            row = outcome(i)
            if row is None:
                skipped += 1
                continue
            event_rows.append(row)
            eligible = i + max(horizon, min_gap)
        base, conditional = summarize_periods(base_rows), summarize_periods(event_rows)
        months, years, calendar_periods = calendar_views(stock, cost_bps, excluded_years, parity, grouping)
        daily_series = stock["adj_close"].pct_change(fill_method=None)
        excluded = pd.Series([d.year in excluded_years or (parity != "all" and d.year % 2 != (1 if parity == "odd" else 0)) for d in days], index=days)
        daily_series.loc[excluded | excluded.shift(fill_value=True)] = np.nan
        daily = daily_series.to_numpy()
        blocks = np.asarray([daily[i:i + 5] for i in range(1, len(daily) - 4) if np.isfinite(daily[i:i + 5]).all()])
        cone = []
        if len(blocks) >= 60:
            seed = identity([ticker, cutoff, horizon, STUDY_VERSION])
            rng = np.random.default_rng(int(seed[:8], 16))
            draws = blocks[rng.integers(len(blocks), size=(1000, int(np.ceil(horizon / 5))))].reshape(1000, -1)[:, :horizon]
            paths = np.concatenate([np.ones((1000, 1)), np.cumprod(1 + draws, axis=1)], axis=1) * 100
            quantiles = np.quantile(paths, [.1, .25, .5, .75, .9], axis=0)
            cone = [{"session": i, **{name: number(quantiles[j, i]) for j, name in enumerate(("p10", "p25", "p50", "p75", "p90"))}} for i in range(horizon + 1)]
        result = {"id": key, "createdAt": utc_now(), "params": params, "status": "descriptive_only", "tradeAction": "NO TRADE",
                  "probability": None, "calibration": None, "independentSampleSize": None, "holdoutTouched": False,
                  "rangeStart": days[0].date().isoformat(), "rangeEnd": days[-1].date().isoformat(),
                  "baseline": base, "conditional": conditional, "rawEvents": raw_events, "pending": pending,
                  "skipped": skipped, "overlapRemoved": overlap, "periods": event_rows, "seasonality": months,
                  "ruleDefinition": RULES[rule], "matches": matches, "historicalYears": years, "calendarPeriods": calendar_periods,
                  "quant": rule_feed(trigger), "uncertainty": "Effective independence and inferential confidence intervals unavailable; descriptive dispersion only",
                  "matchedPaths": [{"signalSession": row["signalSession"], "values": [100.0] + [number(v) for v in stock.loc[row["entrySession"]:row["exitSession"], "adj_close"] / stock.loc[row["entrySession"], "adj_open"] * 100]} for row in event_rows[-20:]],
                  "targetMissingSessions": int(stock["adj_close"].isna().sum()),
                  "upliftPct": number(conditional["netMeanPct"] - base["netMeanPct"]) if event_rows and base_rows else None,
                  "bootstrap": {"paths": 1000 if cone else 0, "blockSessions": 5, "sourceBlocks": len(blocks), "startingValue": 100, "cone": cone},
                  "limitations": ["Pre-holdout descriptive study, not purged OOS validation or a trading strategy",
                                  "Current-universe survivorship and parameter-search bias remain",
                                  "Non-overlapping observations are not necessarily independent",
                                  "Costs are assumptions; spread, gaps, borrow and market impact may be larger",
                                  "Bootstrap spread is not calibrated prediction coverage; no future probability is supplied"]}
        with store.connect() as db:
            store.insert(db, "terminal_study", result)
            store.edge(db, "terminal_study", key, "derived_from", "dataset", snapshot["id"], params)
            store.edge(db, "terminal_study", key, "computed_by", "method", STUDY_VERSION, {"holdoutStart": cutoff})
        return store.get("terminal_study", key)
    except ValueError as exc:
        store.put("terminal_study_failure", {"id": key, "createdAt": utc_now(), "params": params, "reason": str(exc)})
        raise
    except Exception:
        store.put("terminal_study_failure", {"id": key, "createdAt": utc_now(), "params": params, "reason": "Study computation failed; no result published"})
        raise
