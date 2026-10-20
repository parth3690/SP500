"""Daily condition alerts, not forecasts or trade recommendations."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from cachetools import TTLCache

from .cache import cache_get, cache_set
from .evidence_data import SOURCE, _extract, completed_session, normalize_bars
from .evidence_store import EvidenceStore, identity, utc_now
from .indicators import compute_macd_series
from .prices import _download_raw_chunk
from .research import compute_fibonacci, fetch_ticker_info

VERSION = "watchlist-conditions-v1"
INPUT_CACHE: TTLCache = TTLCache(maxsize=256, ttl=900)
FUNDAMENTAL_CACHE: TTLCache = TTLCache(maxsize=256, ttl=900)


def positive(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) and result > 0 else None
    except (TypeError, ValueError):
        return None


def fetch_fundamentals(ticker: str, refresh: bool = False) -> dict:
    cached = None if refresh else cache_get(FUNDAMENTAL_CACHE, ticker)
    if cached is not None:
        return cached
    try:
        info = fetch_ticker_info(ticker)
    except Exception:
        info = {}
    result = {"trailingPE": positive(info.get("trailingPE")), "priceToSales": positive(info.get("priceToSales")),
              "sources": {k: info.get("fieldSources", {}).get(k) or info.get("source")
                          for k in ("trailingPE", "priceToSales")}, "retrievedAt": utc_now(),
              "period": "TTM", "reportedAsOf": None}
    if result["trailingPE"] is not None or result["priceToSales"] is not None:
        cache_set(FUNDAMENTAL_CACHE, ticker, result)
    return result


def fibonacci_alert(close: pd.Series, rule: dict) -> dict:
    lookback = rule["lookback"]
    if len(close) < lookback + 1:
        return {"status": "unavailable", "reason": f"Need {lookback + 1} completed closes"}
    # Freeze anchors before the tested bar: rolling anchors cannot manufacture a crossing.
    anchors = close.iloc[-lookback - 1:-1]
    fib = compute_fibonacci(anchors)
    if fib["high"] <= fib["low"]:
        return {"status": "unavailable", "reason": "No usable high-low range"}
    price, previous = float(close.iloc[-1]), float(close.iloc[-2])
    levels = []
    for percent in dict.fromkeys(rule["levels"]):
        value = fib[f"level_{int(round(percent * 10))}"]
        distance = (price / value - 1) * 100
        mode = rule["mode"]
        matched = (abs(distance) <= rule["tolerancePct"] if mode == "near" else
                   previous <= value < price if mode == "cross_above" else previous >= value > price)
        levels.append({"percent": percent, "price": value, "distancePct": round(distance, 3), "matched": matched})
    nearest = min(levels, key=lambda level: abs(level["distancePct"]))
    return {"status": "triggered" if any(level["matched"] for level in levels) else "clear",
            "reason": f"Nearest selected level: {nearest['percent']:g}% at ${nearest['price']:.2f}",
            "levels": levels, "high": fib["high"], "low": fib["low"],
            "highDate": anchors.idxmax().date().isoformat(), "lowDate": anchors.idxmin().date().isoformat(),
            "windowStart": anchors.index[0].date().isoformat(), "windowEnd": anchors.index[-1].date().isoformat()}


def confirmed_divergences(close: pd.Series, macd: pd.Series, width: int = 3) -> list[dict]:
    """Regular divergence at the last two confirmed price pivots of each type."""
    found = []
    for direction in ("bullish", "bearish"):
        pivots = []
        for i in range(max(35, len(close) - 63), len(close) - width):
            value = close.iloc[i]
            neighbors = pd.concat([close.iloc[i - width:i], close.iloc[i + 1:i + width + 1]])
            if (value < neighbors.min() if direction == "bullish" else value > neighbors.max()):
                pivots.append(i)
        if len(pivots) < 2:
            continue
        a, b = pivots[-2:]
        if b - a < 5:
            continue
        divergent = (close.iloc[b] < close.iloc[a] and macd.iloc[b] > macd.iloc[a] if direction == "bullish"
                     else close.iloc[b] > close.iloc[a] and macd.iloc[b] < macd.iloc[a])
        if divergent:
            found.append({"direction": direction, "firstPivot": close.index[a].date().isoformat(),
                          "secondPivot": close.index[b].date().isoformat(),
                          "confirmedAt": close.index[b + width].date().isoformat(),
                          "ageSessions": len(close) - 1 - (b + width),
                          "firstPrice": round(float(close.iloc[a]), 4), "secondPrice": round(float(close.iloc[b]), 4),
                          "firstMacd": round(float(macd.iloc[a]), 4), "secondMacd": round(float(macd.iloc[b]), 4)})
    return found


def macd_alert(close: pd.Series, rule: dict) -> dict:
    if len(close) < 60:
        return {"status": "unavailable", "reason": "Need at least 60 completed closes"}
    indicators = compute_macd_series(close)
    events = [event for event in confirmed_divergences(close, indicators["macdLine"])
              if event["ageSessions"] < rule["recentSessions"] and
              rule["direction"] in ("both", event["direction"])]
    histogram = indicators["histogram"]
    trend = "rising" if histogram.iloc[-1] > histogram.iloc[-2] else "falling" if histogram.iloc[-1] < histogram.iloc[-2] else "flat"
    return {"status": "triggered" if events else "clear", "events": events,
            "reason": ", ".join(f"{e['direction'].title()} divergence confirmed {e['confirmedAt']}" for e in events)
                      if events else "No recent confirmed divergence",
            "line": round(float(indicators["macdLine"].iloc[-1]), 4),
            "signal": round(float(indicators["signalLine"].iloc[-1]), 4),
            "histogram": round(float(histogram.iloc[-1]), 4), "trend": trend}


def ratio_alert(fundamentals: dict, field: str, rule: dict, now: datetime) -> dict:
    value = positive(fundamentals.get(field))
    result = {"value": value, "source": fundamentals.get("sources", {}).get(field),
              "retrievedAt": fundamentals.get("retrievedAt"), "reportedAsOf": None, "period": "TTM"}
    try:
        age = (now - datetime.fromisoformat(fundamentals["retrievedAt"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        age = float("inf")
    if value is None or not result["source"]:
        return {**result, "status": "unavailable", "reason": "Positive TTM ratio unavailable; negative/zero ratios are not cheap valuations"}
    if age < 0 or age > 86400:
        return {**result, "status": "unavailable", "reason": "Fundamental snapshot is stale or undated"}
    matched = value <= rule["threshold"] if rule["operator"] == "below" else value >= rule["threshold"]
    return {**result, "status": "triggered" if matched else "clear",
            "reason": f"{value:.2f}x; threshold {'<=' if rule['operator'] == 'below' else '>='} {rule['threshold']:g}x"}


def evaluate(ticker: str, frame: pd.DataFrame, fundamentals: dict, rules: dict,
             expected: str, now: datetime) -> tuple[dict, dict]:
    clean, quality = normalize_bars(frame, expected, min_rows=2)
    prices = pd.Series(dtype=float)
    if not clean.empty:
        # Normalize adjusted history to the last raw close for dollar-level comparability.
        prices = clean["Adj Close"] * (clean["Close"].iloc[-1] / clean["Adj Close"].iloc[-1])
    checks = {}
    for kind, rule in rules.items():
        if not rule["enabled"]:
            checks[kind] = {"status": "disabled", "reason": "Rule disabled"}
        elif kind in ("fibonacci", "macd"):
            if quality["status"] != "ready":
                checks[kind] = {"status": "unavailable", "reason": "; ".join(quality["issues"])}
            else:
                checks[kind] = fibonacci_alert(prices, rule) if kind == "fibonacci" else macd_alert(prices, rule)
        else:
            checks[kind] = ratio_alert(fundamentals, "trailingPE" if kind == "pe" else "priceToSales", rule, now)
    # Immutable inputs make the displayed values and alert decisions reproducible.
    inputs = {"ticker": ticker, "source": SOURCE, "expectedSession": expected, "quality": quality,
              "fundamentals": fundamentals, "bars": [[day.date().isoformat(), *map(float, values)]
                  for day, values in zip(clean.index, clean.to_numpy())]}
    inputs["id"] = identity(inputs)
    result = {"ticker": ticker, "price": round(float(prices.iloc[-1]), 4) if len(prices) else None,
              "priceAsOf": quality["asOf"], "quality": quality, "checks": checks,
              "dataVersion": inputs["id"], "featureVersion": VERSION,
              "series": [{"date": day.date().isoformat(), "close": round(float(value), 4)}
                         for day, value in prices.iloc[-127:].items()]}
    result["id"] = identity({"data": inputs["id"], "rules": rules, "version": VERSION, "checks": checks})
    result["createdAt"] = now.isoformat()
    return result, inputs


def scan_alerts(tickers: list[str], rules: dict, *, refresh: bool = False,
                store: EvidenceStore | None = None) -> dict:
    store = store or EvidenceStore()
    expected = completed_session()
    frames = {}
    needs_prices = rules["fibonacci"]["enabled"] or rules["macd"]["enabled"]
    needs_ratios = rules["pe"]["enabled"] or rules["ps"]["enabled"]
    missing = []
    if needs_prices:
        for ticker in tickers:
            cached = None if refresh else cache_get(INPUT_CACHE, (ticker, expected))
            if cached is None:
                missing.append(ticker)
            else:
                frames[ticker] = cached
        start = (pd.Timestamp(expected) - pd.Timedelta(days=540)).date().isoformat()
        end = (pd.Timestamp(expected) + pd.Timedelta(days=1)).date().isoformat()
        for offset in range(0, len(missing), 10):
            batch = missing[offset:offset + 10]
            try:
                raw = _download_raw_chunk(batch, start, end)
                if len(batch) > 1 and not isinstance(raw.columns, pd.MultiIndex):
                    raw = pd.DataFrame()
            except Exception:
                raw = pd.DataFrame()
            for ticker in batch:
                frame = _extract(raw, ticker)
                frames[ticker] = frame
                if not frame.empty:
                    cache_set(INPUT_CACHE, (ticker, expected), frame)
    fundamentals = {}
    if needs_ratios:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {ticker: pool.submit(fetch_fundamentals, ticker, refresh) for ticker in tickers}
            fundamentals = {ticker: future.result() for ticker, future in futures.items()}
    results = []
    now = datetime.now(timezone.utc)
    rule_id = identity(rules)
    with store.connect() as db:
        store.insert(db, "alert_rules", {"id": rule_id, "rules": rules})
        for ticker in tickers:
            result, inputs = evaluate(ticker, frames.get(ticker, pd.DataFrame()), fundamentals.get(ticker, {}), rules, expected, now)
            # Price history is content-addressed separately from changing retrieval times.
            prices = {key: value for key, value in inputs.items() if key not in ("fundamentals", "id")}
            prices["id"] = identity(prices)
            ratios = {"ticker": ticker, **inputs["fundamentals"]}
            ratios["id"] = identity(ratios)
            store.insert(db, "alert_prices", prices)
            store.insert(db, "alert_fundamentals", ratios)
            store.insert(db, "alert_input", {"id": inputs["id"], "priceVersion": prices["id"], "fundamentalVersion": ratios["id"]})
            store.insert(db, "alert_evaluation", {key: value for key, value in result.items() if key != "series"})
            store.edge(db, "alert", result["id"], "depends_on", "alert_input", inputs["id"])
            store.edge(db, "alert", result["id"], "evaluated_by", "alert_rules", rule_id, {"featureVersion": VERSION})
            store.edge(db, "alert_input", inputs["id"], "fetched_from", "alert_prices", prices["id"], {"source": SOURCE})
            store.edge(db, "alert_input", inputs["id"], "fetched_from", "alert_fundamentals", ratios["id"])
            results.append(result)
    return {"rows": results, "expectedSession": expected, "scannedAt": utc_now(), "ruleVersion": rule_id,
            "priceBasis": "Completed daily adjusted closes, rescaled to latest raw close; not live quotes",
            "limitations": ["Condition alerts only; predictive value has not been validated",
                            "Fundamental ratios are provider TTM snapshots; underlying report date is unavailable",
                            "Daily closes do not detect intraday touches; dividend adjustments affect historical levels"]}
