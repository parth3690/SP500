"""Bounded historical path, calendar and fixed-rule views over pre-holdout data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evidence_data import schedule
from .terminal_rules import CATALOG, evaluate


def value(number):
    return round(float(number), 6) if np.isfinite(number) else None


def pattern_matches(frame, window, horizon, minimum_gap, excluded_years):
    close = frame["adj_close"]
    returns = np.log(close).diff()
    query = returns.iloc[-window:]
    empty = pd.Series(False, index=close.index)
    if query.isna().any() or query.std(ddof=0) <= 1e-12 or any(d.year in excluded_years for d in query.index):
        return empty, {"status": "unavailable", "reason": "Query path is missing, constant or excluded", "matches": []}
    normalized = (query.to_numpy() - query.mean()) / query.std(ddof=0)
    candidates = []
    # A candidate's continuation must end before the query window begins.
    for i in range(max(252, window), len(close) - window - horizon):
        path = returns.iloc[i-window+1:i+1]
        if path.isna().any() or path.std(ddof=0) <= 1e-12 or any(d.year in excluded_years for d in path.index):
            continue
        distance = np.sqrt(np.mean(((path.to_numpy()-path.mean())/path.std(ddof=0)-normalized)**2))
        candidates.append((float(distance), i))
    selected = []
    for distance, i in sorted(candidates):
        if all(abs(i-other) >= max(window+horizon, minimum_gap) for _, other in selected):
            selected.append((distance, i))
        if len(selected) == 20:
            break
    for _, i in selected:
        empty.iloc[i] = True
    return empty, {"status": "descriptive_only", "queryStart": query.index[0].date().isoformat(),
                   "queryEnd": query.index[-1].date().isoformat(), "method": "RMS distance between z-scored daily log-return paths",
                   "candidateCount": len(candidates), "matches": [{"signalSession": close.index[i].date().isoformat(), "distance": value(distance)} for distance, i in selected]}


def calendar_views(frame, cost_bps, excluded_years, parity, grouping):
    monthly = []
    all_periods = []
    for period, part in frame.groupby(frame.index.to_period("M")):
        if period.year in excluded_years or (parity != "all" and period.year % 2 != (1 if parity == "odd" else 0)):
            continue
        expected = schedule(period.start_time.date().isoformat(), period.end_time.date().isoformat()).index
        if not part.index.equals(expected) or part[["adj_open", "adj_close"]].isna().any().any():
            continue
        sections = [(0, part)] if grouping == "month" else [(1, part[part.index.day <= 15]), (2, part[part.index.day > 15])]
        for half, section in sections:
            if section.empty:
                continue
            net = float(section.adj_close.iloc[-1] / section.adj_open.iloc[0] - 1) * 100 - cost_bps/100
            all_periods.append({"year": period.year, "month": period.month, "half": half, "netPct": value(net)})
    for month in range(1, 13):
        for half in ([0] if grouping == "month" else [1, 2]):
            values = [row["netPct"] for row in all_periods if row["month"] == month and row["half"] == half]
            monthly.append({"month": month, "half": half, "samples": len(values),
                            "netMeanPct": value(np.mean(values)) if values else None,
                            "netMedianPct": value(np.median(values)) if values else None})
    years = []
    for year, part in frame.groupby(frame.index.year):
        if year in excluded_years or (parity != "all" and year % 2 != (1 if parity == "odd" else 0)):
            continue
        expected = schedule(f"{year}-01-01", f"{year}-12-31").index
        if not part.index.equals(expected) or part[["adj_open", "adj_close"]].isna().any().any():
            continue
        years.append({"year": int(year), "sessions": len(part), "path": [value(v) for v in part.adj_close / part.adj_open.iloc[0] * 100]})
    return monthly, years, all_periods


def rule_feed(frame):
    rows, latest = [], []
    for spec in CATALOG:
        fired = evaluate(frame, spec["id"], spec["window"], spec["threshold"])
        dates = fired[fired].index
        rows.extend({"session": date.date().isoformat(), "rule": spec["id"], "title": spec["title"]} for date in dates[-10:])
        latest.append({"rule": spec["id"], "active": bool(fired.iloc[-1]), "lastOccurrence": dates[-1].date().isoformat() if len(dates) else None})
    return {"asOf": frame.index[-1].date().isoformat(), "rows": sorted(rows, key=lambda row: (row["session"], row["rule"]), reverse=True)[:150], "rules": latest}
