from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .evidence_data import completed_session, forecast_sessions, load_bars, schedule
from .evidence_research import COSTS, features, metrics
from .evidence_store import EvidenceStore, identity, utc_now

DECISION_VERSION = "relative-trend-setups-v1"
HORIZON = 21
RULES = {"minimumPrice": 5.0, "minimumDollarVolume": 5_000_000.0,
         "maximumVolatility": 0.8, "maximumAtrPct": 0.06, "maximumExtensionAtr": 2.5,
         "stopAtr": 2.0, "minimumStopPct": 0.02, "horizonDays": HORIZON}
ACTIONS = ("LONG SETUP", "WATCH", "WAIT", "AVOID", "DATA BLOCKED")
LIVE_BLOCKERS = ["Policy is not validated for live trading",
                 "Dated earnings/event checks and executable quotes are unavailable"]


def decision_key(snapshot_id: str) -> str:
    return identity([DECISION_VERSION, snapshot_id, RULES, COSTS])


def decision_features(frame: pd.DataFrame, spy: pd.DataFrame) -> pd.DataFrame:
    """Only trailing observations; callers align to exchange sessions without filling."""
    close = frame["adj_close"]
    market = spy["adj_close"].reindex(frame.index)
    sma20, sma50, sma200 = (close.rolling(n, min_periods=n).mean() for n in (20, 50, 200))
    true_range = pd.concat([frame["adj_high"] - frame["adj_low"],
                            (frame["adj_high"] - close.shift()).abs(),
                            (frame["adj_low"] - close.shift()).abs()], axis=1).max(axis=1, skipna=False)
    atr = true_range.rolling(14, min_periods=14).mean()
    out = features(frame)
    out["relative63"] = close / close.shift(63) - market / market.shift(63)
    out["volatility63"] = close.pct_change(fill_method=None).rolling(63, min_periods=63).std() * np.sqrt(252)
    out["dollarVolume20"] = (frame["close"] * frame["volume"]).rolling(20, min_periods=20).mean()
    out["atrPct"] = atr / close
    out["extensionAtr"] = (close - sma20) / atr.where(atr > 0)
    out["above50"] = (close > sma50).where(sma50.notna())
    out["above200"] = (close > sma200).where(sma200.notna())
    out["trendAligned"] = ((close > sma50) & (sma50 > sma200) & (sma50 > sma50.shift(20))).where(sma200.notna())
    market50, market200 = market.rolling(50, min_periods=50).mean(), market.rolling(200, min_periods=200).mean()
    out["marketRiskOff"] = ((market < market200) & (market50 < market200)).where(market200.notna())
    out["marketRiskOn"] = ((market > market200) & (market50 >= market200)).where(market200.notna())
    out["price"] = frame["close"]
    return out.replace([np.inf, -np.inf], np.nan)


def classify(values: pd.Series) -> tuple[str, list[dict], str]:
    if values.isna().any():
        return "DATA BLOCKED", [], "Required trailing stock or SPY observations are incomplete"
    checks = [
        {"key": "liquidity", "label": "Price >= $5 and 20-session dollar volume >= $5m",
         "passed": bool(values["price"] >= RULES["minimumPrice"] and values["dollarVolume20"] >= RULES["minimumDollarVolume"])},
        {"key": "risk", "label": "Annualized volatility <= 80% and daily ATR <= 6%",
         "passed": bool(0 < values["atrPct"] <= RULES["maximumAtrPct"] and values["volatility63"] <= RULES["maximumVolatility"])},
        {"key": "regime", "label": "SPY is not in a falling long-term trend", "passed": not bool(values["marketRiskOff"])},
        {"key": "trend", "label": "Above rising 50-day average, with 50-day above 200-day", "passed": bool(values["trendAligned"])},
        {"key": "strength", "label": "Positive 12-1 momentum and 63-session outperformance vs SPY",
         "passed": bool(values["momentum_12_1"] > 0 and values["relative63"] > 0)},
        {"key": "extension", "label": "No more than 2.5 ATR above the 20-day average",
         "passed": bool(values["extensionAtr"] <= RULES["maximumExtensionAtr"])},
    ]
    passed = {c["key"]: c["passed"] for c in checks}
    if not passed["liquidity"]:
        return "AVOID", checks, "Price or liquidity is below the research policy minimum"
    if not passed["risk"]:
        return "AVOID", checks, "Volatility or stop-distance risk exceeds the research policy limit"
    if not values["above200"] and values["relative63"] <= 0:
        return "AVOID", checks, "Below the 200-day average and underperforming SPY; not a short-sale signal"
    if not passed["regime"]:
        return "WAIT", checks, "SPY is below a declining long-term trend; new long setups are paused"
    if not passed["trend"] or not passed["strength"]:
        return "WATCH", checks, "Trend and relative strength are not yet aligned"
    if not passed["extension"]:
        return "WATCH", checks, "Uptrend is extended; wait for price to move closer to the 20-day average"
    return "LONG SETUP", checks, "Trend, relative strength, liquidity and risk checks align for paper research"


def risk_plan(values: pd.Series) -> dict:
    price = float(values["price"])
    atr = price * float(values["atrPct"])
    low, high = round(price - 0.25 * atr, 2), round(price + 0.25 * atr, 2)
    stop = round(price - max(RULES["stopAtr"] * atr, RULES["minimumStopPct"] * price), 2)
    cost = high * sum(COSTS.values()) / 10000
    risk = high - stop + cost
    target1, target2 = round(high + risk + cost, 2), round(high + 2 * risk + cost, 2)
    return {"referencePrice": price, "entryLow": low, "entryHigh": high, "stop": stop,
            "target1": target1, "target2": target2, "riskPct": round(100 * risk / high, 2),
            "netRewardRisk": round((target2 - high - cost) / risk, 2), "costBps": sum(COSTS.values()),
            "horizonDays": HORIZON, "mode": "paper_scenario",
            "conditions": ["Recheck next-session quote and earnings before considering an entry",
                           "Skip if the next open is outside the entry range; do not chase",
                           "Targets are risk multiples, not predicted prices; gaps can exceed the stop",
                           "Historical diagnostics measure fixed-horizon returns, not this stop/target scenario"]}


def setup_history(frame: pd.DataFrame, spy: pd.DataFrame, cutoff: str) -> dict:
    # Reserve the holdout before computing eligibility or labels. No tuning/selection on holdout returns.
    market = spy.loc[spy.index < pd.Timestamp(cutoff)]
    if market.empty:
        return {"status": "UNPROVEN", "samples": 0, "netReturnPct": None, "netExcessPct": None,
                "hitRatePct": None, "hitRateInterval": None, "skipped": 0, "holdoutTouched": False}
    days = schedule(market.index[0].date().isoformat(), market.index[-1].date().isoformat()).index
    stock, market = frame.loc[frame.index < pd.Timestamp(cutoff)].reindex(days), market.reindex(days)
    indicators = decision_features(stock, market)
    gross, benchmark = [], []
    skipped = 0
    for i in range(252, len(days) - HORIZON, HORIZON):
        if classify(indicators.iloc[i])[0] != "LONG SETUP":
            continue
        path, market_path = stock.iloc[i + 1:i + HORIZON + 1], market.iloc[i + 1:i + HORIZON + 1]
        if path.isna().any().any() or market_path.isna().any().any():
            skipped += 1
            continue
        gross.append(float(path["adj_close"].iloc[-1] / path["adj_open"].iloc[0] - 1))
        benchmark.append(float(market_path["adj_close"].iloc[-1] / market_path["adj_open"].iloc[0] - 1))
    cost = sum(COSTS.values()) / 10000
    result = metrics(gross, benchmark, cost, HORIZON)
    excess = np.asarray(gross) - cost - np.asarray(benchmark)
    halves = [float(v.mean() * 100) for v in np.array_split(excess, 2)] if len(excess) >= 2 else []
    status = "UNPROVEN" if len(gross) < 20 else (
        "SUPPORTIVE" if result["netReturnPct"] > 0 and min(halves) > 0 else
        "WEAK" if result["netReturnPct"] <= 0 or result["netExcessPct"] <= 0 else "MIXED")
    return {**result, "status": status, "halfExcessPct": halves, "skipped": skipped,
            "horizonDays": HORIZON, "holdoutTouched": False, "holdoutStart": cutoff,
            "costBps": sum(COSTS.values()), "method": "Fixed-rule, non-overlapping next-open/21-session-close diagnostic",
            "limitations": ["Current-universe survivorship bias; not an out-of-sample model validation",
                            "Small and serially dependent samples; multiple testing is unadjusted",
                            "Missing future paths are skipped and may bias results",
                            "No stop/target fills, event filters or live execution costs are simulated"]}


def evaluate_decisions(store: EvidenceStore, snapshot: dict) -> dict:
    key = decision_key(snapshot["id"])
    existing = store.get("decisions", key)
    if existing:
        return existing
    frames = load_bars(store, snapshot["id"])
    spy = frames.get("SPY")
    quality = {q["ticker"]: q for q in snapshot["symbols"]}
    metadata = {m["ticker"]: m for m in snapshot.get("members", [])}
    benchmark_ready = spy is not None and quality.get("SPY", {}).get("status") == "ready"
    cutoff = store.setting("holdout_start")
    rows = []
    regime = "unknown"
    for ticker in snapshot["universe"]:
        frame = frames.get(ticker)
        row: dict[str, Any] = {"ticker": ticker, "name": metadata.get(ticker, {}).get("name", ticker),
            "sector": metadata.get(ticker, {}).get("sector", "Unclassified"), "asOf": quality.get(ticker, {}).get("asOf"),
            "price": float(frame["close"].iloc[-1]) if frame is not None and len(frame) else None,
            "dataVersion": snapshot["id"], "decisionVersion": DECISION_VERSION, "decisionId": identity([key, ticker]),
            "action": "DATA BLOCKED", "tradeAction": "NO TRADE", "liveEligible": False,
            "probability": None, "checks": [], "plan": None, "history": None, "strengthRank": None,
            "relativeStrengthPct": None, "volatilityPct": None, "atrPct": None, "features": None,
            "liveBlockers": LIVE_BLOCKERS, "rankValue": -1e9,
            "reason": "; ".join(quality.get(ticker, {}).get("issues", [])) or "Required price history is missing"}
        if frame is not None and quality.get(ticker, {}).get("status") == "ready" and benchmark_ready:
            days = schedule(frame.index[0].date().isoformat(), snapshot["asOf"]).index
            values = decision_features(frame.reindex(days), spy).iloc[-1]
            row["action"], row["checks"], row["reason"] = classify(values)
            if row["action"] != "DATA BLOCKED":
                row.update(relativeStrengthPct=round(float(values["relative63"]) * 100, 4),
                           volatilityPct=round(float(values["volatility63"]) * 100, 2),
                           atrPct=round(float(values["atrPct"]) * 100, 2),
                           features={k: float(values[k]) for k in ("momentum_12_1", "reversal_21", "high_252", "trend_63_vol")},
                           rankValue=float(values["relative63"] / max(values["volatility63"], 0.1)),
                           history=setup_history(frame, spy, cutoff))
                regime = "risk_off" if values["marketRiskOff"] else "risk_on" if values["marketRiskOn"] else "mixed"
                if row["action"] == "LONG SETUP":
                    if row["history"]["status"] == "WEAK":
                        row.update(action="WATCH", reason="Current setup aligns, but its historical diagnostic is negative after costs")
                    else:
                        row["plan"] = risk_plan(values)
        elif not benchmark_ready:
            row["reason"] = "SPY benchmark data failed quality checks; relative strength and regime are unavailable"
        rows.append(row)
    ranked = sorted([r for r in rows if r["relativeStrengthPct"] is not None], key=lambda r: (-r["rankValue"], r["ticker"]))
    for rank, row in enumerate(ranked, 1):
        row["strengthRank"] = rank
    rows.sort(key=lambda r: (ACTIONS.index(r["action"]), -r["rankValue"], r["ticker"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
        del row["rankValue"]
    result = {"id": key, "createdAt": utc_now(), "dataVersion": snapshot["id"], "version": DECISION_VERSION,
              "rows": rows, "regime": regime, "rules": RULES, "costs": COSTS, "holdoutStart": cutoff}
    with store.connect() as db:
        store.insert(db, "decisions", result)
        for row in rows:
            store.edge(db, "decision", row["decisionId"], "evaluated_by", "policy", DECISION_VERSION, RULES)
            store.edge(db, "decision", row["decisionId"], "derived_from", "dataset", snapshot["id"])
            store.edge(db, "decision", row["decisionId"], "supported_by", "diagnostic", identity([key, row["ticker"], "history"]), row["history"] or {})
    return result


def current_decisions(store: EvidenceStore, snapshot: dict | None, expected: str) -> dict:
    assessment = store.get("decisions", decision_key(snapshot["id"])) if snapshot else None
    rows = []
    stale = snapshot is not None and snapshot["asOf"] != expected
    for stored in assessment["rows"] if assessment else []:
        row = dict(stored)
        if stale:
            row.update(action="DATA BLOCKED", plan=None, reason=f"Stale prices: expected completed session {expected}; refresh data")
        rows.append(row)
    return {"rows": rows, "status": "stale" if stale else "ready" if assessment else "not_evaluated",
            "counts": {a: sum(r["action"] == a for r in rows) for a in ACTIONS},
            "regime": assessment["regime"] if assessment and not stale else "unknown", "version": DECISION_VERSION,
            "evaluatedAt": assessment["createdAt"] if assessment else None, "liveEligible": False,
            "liveBlockers": LIVE_BLOCKERS, "rules": RULES}


def capture_setups(store: EvidenceStore, snapshot: dict, assessment: dict) -> int:
    if snapshot["asOf"] != completed_session() or snapshot["coveragePct"] < 90:
        return 0
    created = utc_now()
    entry, exit_ = forecast_sessions(created, HORIZON)
    count = 0
    with store.connect() as db:
        for row in [r for r in assessment["rows"] if r["action"] == "LONG SETUP"][:20]:
            key = identity([DECISION_VERSION, row["ticker"], snapshot["asOf"], HORIZON])
            forecast = {"id": key, "createdAt": created, "ticker": row["ticker"], "asOf": snapshot["asOf"],
                        "modelVersion": DECISION_VERSION, "featureVersion": DECISION_VERSION,
                        "dataVersion": snapshot["id"], "horizonDays": HORIZON, "action": "LONG SETUP",
                        "researchDirection": "LONG", "mode": "shadow", "probability": None,
                        "expectedExcessReturn": None, "calibrationReport": None,
                        "entrySession": entry, "exitSession": exit_, "costs": COSTS, "benchmark": "SPY",
                        "features": row["features"], "rank": row["rank"], "status": "pending",
                        "reason": row["reason"], "decisionId": row["decisionId"],
                        "scoringMethod": "Unconditional next-open to horizon-close direction only; scenario stops/targets are not fills"}
            if store.insert(db, "forecast", forecast):
                count += 1
                store.edge(db, "forecast", key, "generated_from", "decision", row["decisionId"])
    return count
