from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .evidence_data import completed_session, forecast_sessions, load_bars, schedule
from .evidence_store import EvidenceStore, identity, utc_now

FEATURE_VERSION = "price-features-v1"
MODEL_VERSION = "momentum-shadow-v1"
VALIDATION_VERSION = "nonoverlapping-baselines-v1"
HORIZONS = (1, 5, 10, 21, 63)
BASELINES = {
    "zero": "No position",
    "momentum_12_1": "12-1 momentum",
    "reversal_21": "1-month reversal",
    "high_252": "52-week closing high",
    "trend_63_vol": "Volatility-scaled trend",
}
COSTS = {"spreadBps": 10.0, "slippageBps": 10.0, "feesBps": 5.0}


def features(bars: pd.DataFrame) -> pd.DataFrame:
    close = bars["adj_close"]
    returns = close.pct_change(fill_method=None)
    volatility = returns.rolling(63, min_periods=63).std() * np.sqrt(252)
    return pd.DataFrame({
        "momentum_12_1": close.shift(21) / close.shift(252) - 1,
        "reversal_21": -(close / close.shift(21) - 1),
        "high_252": close / close.rolling(252, min_periods=252).max() - 1,
        "trend_63_vol": (close / close.shift(63) - 1) / volatility.where(volatility > 0),
    }).replace([np.inf, -np.inf], np.nan)


def wilson(hits: int, n: int) -> list[float] | None:
    if not n:
        return None
    z = 1.959963984540054
    p = hits / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [round(100 * max(0, center - half), 2), round(100 * min(1, center + half), 2)]


def metrics(stock: list[float], benchmark: list[float], costs: float, horizon: int) -> dict[str, Any]:
    gross, spy = np.asarray(stock, dtype=float), np.asarray(benchmark, dtype=float)
    net = gross - costs
    excess = net - spy
    n = len(net)
    if not n:
        return {"samples": 0, "grossReturnPct": None, "netReturnPct": None, "netExcessPct": None,
                "hitRatePct": None, "hitRateInterval": None, "netSharpe": None, "maxDrawdownPct": None}
    equity = np.r_[1.0, np.cumprod(1 + net)]
    drawdown = equity / np.maximum.accumulate(equity) - 1
    deviation = float(np.std(net, ddof=1)) if n > 1 else 0
    return {
        "samples": n, "grossReturnPct": round(float(gross.mean() * 100), 4),
        "netReturnPct": round(float(net.mean() * 100), 4),
        "netExcessPct": round(float(excess.mean() * 100), 4),
        "hitRatePct": round(float((excess > 0).mean() * 100), 2),
        "hitRateInterval": wilson(int((excess > 0).sum()), n),
        "netSharpe": round(float(net.mean() / deviation * np.sqrt(252 / horizon)), 3) if deviation > 0 else None,
        "maxDrawdownPct": round(float(drawdown.min() * 100), 2),
    }


def snapshot_observations(store: EvidenceStore, snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    bars = load_bars(store, snapshot["id"])
    metadata = {m["ticker"]: m for m in snapshot.get("members", [])}
    quality = {s["ticker"]: s for s in snapshot["symbols"]}
    rows = []
    for ticker in snapshot["universe"]:
        frame = bars.get(ticker)
        if frame is None or quality[ticker]["status"] != "ready":
            continue
        values = features(frame).iloc[-1]
        if values.isna().any():
            continue
        rows.append({
            "ticker": ticker, "name": metadata.get(ticker, {}).get("name", ticker),
            "sector": metadata.get(ticker, {}).get("sector", "Unclassified"),
            "price": float(frame["close"].iloc[-1]), "asOf": frame.index[-1].date().isoformat(),
            "features": {k: round(float(v), 6) for k, v in values.items()},
            "dataVersion": snapshot["id"], "featureVersion": FEATURE_VERSION,
            "action": "NO TRADE", "reason": "Baseline research only; model promotion requirements are unmet",
        })
    rows.sort(key=lambda r: (-r["features"]["momentum_12_1"], r["ticker"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def capture_forecasts(store: EvidenceStore, snapshot: dict[str, Any], rows: list[dict[str, Any]]) -> int:
    # No historical backfilling: creation time determines the first tradable open.
    if snapshot["asOf"] != completed_session() or snapshot["coveragePct"] < 90:
        return 0
    benchmark_ready = any(s["ticker"] == "SPY" and s["status"] == "ready" for s in snapshot["symbols"])
    if not benchmark_ready:
        return 0
    created = utc_now()
    count = 0
    with store.connect() as db:
        for row in rows[:20]:
            for horizon in HORIZONS:
                # Revisions and repeated refreshes cannot create extra observations for the same decision.
                key = identity([MODEL_VERSION, row["ticker"], snapshot["asOf"], horizon])
                entry, exit_ = forecast_sessions(created, horizon)
                item = {
                    "id": key, "createdAt": created, "ticker": row["ticker"], "asOf": snapshot["asOf"],
                    "modelVersion": MODEL_VERSION, "featureVersion": FEATURE_VERSION,
                    "dataVersion": snapshot["id"], "horizonDays": horizon,
                    "action": "NO TRADE", "researchDirection": "LONG", "mode": "shadow",
                    "probability": None, "expectedExcessReturn": None, "calibrationReport": None,
                    "entrySession": entry, "exitSession": exit_, "costs": COSTS,
                    "benchmark": "SPY", "features": row["features"], "rank": row["rank"],
                    "status": "pending", "reason": row["reason"],
                    "universe": snapshot["scope"], "universeVersion": identity(snapshot["universe"]),
                }
                if not store.insert(db, "forecast", item):
                    continue
                count += 1
                feature_id = identity([FEATURE_VERSION, snapshot["id"], row["ticker"], row["asOf"]])
                store.edge(db, "forecast", key, "produced_by", "model", MODEL_VERSION)
                store.edge(db, "forecast", key, "depends_on", "features", feature_id, row["features"])
                store.edge(db, "features", feature_id, "derived_from", "dataset", snapshot["id"])
                store.edge(db, "forecast", key, "valid_for", "horizon", str(horizon), {"unit": "sessions"})
                store.edge(db, "forecast", key, "compared_to", "benchmark", "SPY")
                store.edge(db, "forecast", key, "costed_by", "cost_model", identity(COSTS), COSTS)
    return count


def score_forward(store: EvidenceStore, snapshot: dict[str, Any]) -> dict[str, Any]:
    frames = load_bars(store, snapshot["id"])
    spy = frames.get("SPY")
    qualities = {q["ticker"]: q for q in snapshot["symbols"]}
    scored = {o["forecastId"] for o in store.list("outcome", 1000000)}
    result: dict[str, Any] = {"scored": 0, "pending": 0, "blocked": 0, "blockedReasons": []}
    for forecast in store.list("forecast", 1000000):
        if forecast["id"] in scored:
            continue
        if forecast["exitSession"] > min(snapshot["asOf"], completed_session()):
            result["pending"] += 1
            continue
        frame = frames.get(forecast["ticker"])
        dates = schedule(forecast["entrySession"], forecast["exitSession"]).index
        questionable = any(qualities.get(t, {}).get("outliers", 0) or qualities.get(t, {}).get("duplicates", 0)
                           for t in (forecast["ticker"], "SPY"))
        if questionable:
            result["blocked"] += 1
            result["blockedReasons"].append(f"{forecast['ticker']}: stock or benchmark history has unresolved quality findings")
            continue
        if frame is None or spy is None or not dates.isin(frame.index).all() or not dates.isin(spy.index).all():
            result["blocked"] += 1
            result["blockedReasons"].append(f"{forecast['ticker']}: exact stock/benchmark sessions are missing")
            continue
        stock_path, spy_path = frame.loc[dates], spy.loc[dates]
        entry = float(stock_path["adj_open"].iloc[0])
        gross = float(stock_path["adj_close"].iloc[-1]) / entry - 1
        bench = float(spy_path["adj_close"].iloc[-1] / spy_path["adj_open"].iloc[0] - 1)
        cost = sum(forecast["costs"].values()) / 10000
        outcome = {
            "id": forecast["id"], "forecastId": forecast["id"], "createdAt": utc_now(),
            "ticker": forecast["ticker"], "horizonDays": forecast["horizonDays"],
            "entrySession": forecast["entrySession"], "exitSession": forecast["exitSession"],
            "entryPrice": float(stock_path["open"].iloc[0]), "exitPrice": float(stock_path["close"].iloc[-1]),
            "grossReturnPct": round(gross * 100, 6), "benchmarkReturnPct": round(bench * 100, 6),
            "netReturnPct": round((gross - cost) * 100, 6), "netExcessPct": round((gross - cost - bench) * 100, 6),
            "maePct": round(min(0.0, float(stock_path["adj_low"].min()) / entry - 1) * 100, 6),
            "mfePct": round(max(0.0, float(stock_path["adj_high"].max()) / entry - 1) * 100, 6),
            "hit": bool(gross - cost - bench > 0), "outcomeDataVersion": snapshot["id"],
            "sectorExcessPct": None, "probability": None,
            "costBps": sum(forecast["costs"].values()), "mode": "shadow",
        }
        with store.connect() as db:
            if store.insert(db, "outcome", outcome):
                result["scored"] += 1
                store.edge(db, "forecast", forecast["id"], "scored_by", "outcome", f"outcome:{forecast['id']}", outcome)
                store.edge(db, "outcome", f"outcome:{forecast['id']}", "measured_with", "dataset", snapshot["id"])
    result["blockedReasons"] = list(dict.fromkeys(result["blockedReasons"]))[:20]
    return result


def validate_baselines(store: EvidenceStore, snapshot: dict[str, Any], costs: dict[str, float],
                       top_k: int = 10) -> dict[str, Any]:
    cutoff = store.setting("holdout_start")
    # Exclude the holdout before any feature or return calculation.
    bars = {t: f.loc[f.index < pd.Timestamp(cutoff)] for t, f in load_bars(store, snapshot["id"]).items()}
    spy = bars.get("SPY")
    if spy is None or len(spy) < 505:
        raise ValueError("At least two years of benchmark history before the reserved holdout are required")
    days = schedule(spy.index[0].date().isoformat(), spy.index[-1].date().isoformat()).index
    bars = {t: f.reindex(days) for t, f in bars.items()}
    spy = bars["SPY"]
    feature_frames = {t: features(bars[t]) for t in snapshot["universe"] if t in bars}
    matrices = {key: pd.DataFrame({t: frame[key] for t, frame in feature_frames.items()}, index=days)
                for key in BASELINES if key != "zero"}
    cost = sum(costs.values()) / 10000
    reports = []
    for horizon in HORIZONS:
        for baseline, label in BASELINES.items():
            params = {"horizonDays": horizon, "baseline": baseline, "topK": top_k, "costs": costs,
                      "holdoutStart": cutoff, "dataVersion": snapshot["id"], "featureVersion": FEATURE_VERSION,
                      "validationVersion": VALIDATION_VERSION}
            key = identity(params)
            existing = store.get("trial", key)
            if existing:
                reports.append(existing)
                continue
            periods = []
            for i in range(252, len(days) - horizon, horizon):
                entry_day, exit_day = days[i + 1], days[i + horizon]
                market_path = spy.loc[entry_day:exit_day]
                if market_path.isna().any().any():
                    continue
                market_return = float(market_path["adj_close"].iloc[-1] / market_path["adj_open"].iloc[0] - 1)
                selected: list[str] = []
                values: list[float] = []
                if baseline != "zero":
                    scores = matrices[baseline].iloc[i].dropna().sort_values(ascending=False, kind="stable")
                    selected = scores.head(top_k).index.tolist()
                    for ticker in selected:
                        path = bars[ticker].loc[entry_day:exit_day]
                        if path.isna().any().any():
                            break
                        values.append(float(path["adj_close"].iloc[-1] / path["adj_open"].iloc[0] - 1))
                    # Missing future bars invalidate a period; never select replacements using future availability.
                    if not selected or len(values) != len(selected):
                        continue
                gross = float(np.mean(values)) if values else 0.0
                periods.append({"decisionSession": days[i].date().isoformat(), "entrySession": entry_day.date().isoformat(),
                                "exitSession": exit_day.date().isoformat(), "tickers": selected,
                                "gross": gross, "benchmark": market_return, "net": gross - (cost if selected else 0)})
            report = {
                "id": key, "createdAt": utc_now(), "name": label, "params": params, "verdict": "INCONCLUSIVE",
                "metrics": metrics([p["gross"] for p in periods], [p["benchmark"] for p in periods],
                                   0 if baseline == "zero" else cost, horizon),
                "periods": periods, "holdoutTouched": False, "purgedCV": None, "calibration": None,
                "deflatedSharpe": None, "pbo": None, "realityCheck": None,
                "limitations": ["Current-universe survivorship bias; historical membership is unverified",
                                "Fixed-rule diagnostic, not a fitted or calibrated predictive model",
                                "Non-overlapping portfolios may still be serially dependent",
                                "No cash yield, borrow, tax, capacity or delisting-return model",
                                "Multiple-testing adjustment and promotion tests are not yet available",
                                "Skipped periods with missing outcome data can bias diagnostics"],
            }
            with store.connect() as db:
                store.insert(db, "trial", report)
                store.edge(db, "trial", key, "tested_on", "dataset", snapshot["id"], {"before": cutoff})
                store.edge(db, "trial", key, "uses_features", "feature_version", FEATURE_VERSION)
            reports.append(report)
    return {"trials": len(reports), "registryCount": store.count("trial"), "holdoutStart": cutoff,
            "holdoutTouched": False, "verdict": "INCONCLUSIVE"}


def model_health(store: EvidenceStore, model_version: str = MODEL_VERSION) -> dict[str, Any]:
    forecasts = store.list("forecast", 1000000)
    selected = [f for f in forecasts if f.get("modelVersion", MODEL_VERSION) == model_version]
    ids = {f["id"] for f in selected}
    outcomes = [o for o in store.list("outcome", 1000000) if o["forecastId"] in ids]
    by_horizon = []
    for horizon in HORIZONS:
        rows = [o for o in outcomes if o["horizonDays"] == horizon]
        # Cluster by entry date, then thin overlapping horizons. Tickers are not independent trials.
        groups: dict[str, list] = {}
        for row in rows:
            groups.setdefault(row["entrySession"], []).append(row)
        blocks, eligible = [], ""
        for day, group in sorted(groups.items()):
            if day <= eligible:
                continue
            blocks.append(float(np.mean([o["netExcessPct"] for o in group])))
            eligible = max(o["exitSession"] for o in group)
        hits = sum(v > 0 for v in blocks)
        by_horizon.append({"horizonDays": horizon, "scored": len(rows), "independentBlocks": len(blocks),
                           "netExcessPct": round(float(np.mean(blocks)), 4) if blocks else None,
                           "hitRatePct": round(100 * hits / len(blocks), 2) if blocks else None,
                           "hitRateInterval": wilson(hits, len(blocks)), "brierScore": None, "calibration": None})
    return {"forecastCount": len(selected), "scoredCount": len(outcomes),
            "pendingCount": len(selected) - len(outcomes), "horizons": by_horizon,
            "modelVersion": model_version, "allModelForecastCount": len(forecasts),
            "promotedModels": 0, "status": "collecting_evidence", "mode": "shadow",
            "note": "Forward results are grouped by policy version. Shadow direction outcomes are not trades or stop/target fills. Probabilities and calibration remain unavailable."}
