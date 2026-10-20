"""Daily descriptive breadth/rotation using the canonical decision features."""
import numpy as np
import pandas as pd

from .evidence_data import load_bars, schedule, completed_session
from .evidence_decisions import decision_features
from .evidence_store import identity, utc_now

VERSION = "terminal-market-context-v1"


def finite(value):
    return round(float(value), 6) if np.isfinite(value) else None


def overview(store, snapshot, tickers=None, span=20):
    universe = list(snapshot["universe"] if tickers is None else tickers)
    params = {"dataVersion": snapshot["id"], "tickers": universe, "span": span, "version": VERSION}
    key = identity(params)
    cached = store.get("terminal_market", key)
    if cached:
        return {**cached, "stale": snapshot["asOf"] != completed_session()}
    start = (pd.Timestamp(snapshot["asOf"])-pd.Timedelta(days=2*(span+280))).date().isoformat()
    frames = load_bars(store, snapshot["id"], start=start)
    spy = frames.get("SPY")
    if spy is None:
        raise ValueError("SPY history is absent")
    dates = schedule(spy.index[0].date().isoformat(), snapshot["asOf"]).index
    spy = spy.reindex(dates)
    members = {m["ticker"]: m for m in snapshot["members"]}
    daily = {d: [] for d in dates[-span-1:]}
    for ticker in universe:
        frame = frames.get(ticker)
        if frame is None:
            continue
        frame = frame.reindex(dates)
        features = decision_features(frame, spy)
        close = frame.adj_close
        daily_return = close.pct_change(fill_method=None)
        for d in daily:
            f = features.loc[d]
            if f.isna().any():
                continue
            daily[d].append({"ticker": ticker, "sector": members.get(ticker, {}).get("sector", "Unclassified"),
                             "rankKey": float(f.relative63 / max(f.volatility63, .1)),
                             "excessPct": finite(f.relative63*100), "above50": bool(f.above50), "above200": bool(f.above200),
                             "changePct": finite(daily_return.loc[d]*100), "volatilityPct": finite(f.volatility63*100)})
    history, sector_paths, ranks_by_date = [], {}, {}
    for d, rows in daily.items():
        ranked = sorted(rows, key=lambda row: (-row["rankKey"], row["ticker"]))
        ranks_by_date[d] = {r["ticker"]: i+1 for i, r in enumerate(ranked)}
        n = len(rows)
        history.append({"session": d.date().isoformat(), "evaluated": n, "requested": len(universe),
                        "above50Pct": finite(sum(r["above50"] for r in rows)/n*100) if n else None,
                        "above200Pct": finite(sum(r["above200"] for r in rows)/n*100) if n else None,
                        "advances": sum(r["changePct"] is not None and r["changePct"] > 0 for r in rows),
                        "declines": sum(r["changePct"] is not None and r["changePct"] < 0 for r in rows)})
        sectors = []
        for sector in sorted({r["sector"] for r in rows}):
            group = [r for r in rows if r["sector"] == sector]
            sectors.append({"sector": sector, "meanExcessPct": finite(np.mean([r["excessPct"] for r in group])),
                            "evaluated": len(group), "members": [r["ticker"] for r in group]})
        for rank, sector in enumerate(sorted(sectors, key=lambda row: (-row["meanExcessPct"], row["sector"])), 1):
            sector_paths.setdefault(sector["sector"], []).append({**sector, "rank": rank, "session": d.date().isoformat()})
    start, end = list(daily)[0], list(daily)[-1]
    movers = []
    for row in daily[end]:
        old = ranks_by_date[start].get(row["ticker"])
        rank = ranks_by_date[end][row["ticker"]]
        movers.append({**row, "rank": rank, "priorRank": old, "rankChange": old-rank if old is not None else None})
    ratios = []
    for numerator, denominator in [("QQQ", "SPY"), ("HYG", "IEF"), ("GLD", "SPY")]:
        a, b = frames.get(numerator), frames.get(denominator)
        ratio = None
        if a is not None and b is not None and end in a.index and end in b.index:
            ratio = finite(a.loc[end, "adj_close"] / b.loc[end, "adj_close"])
        ratios.append({"pair": f"{numerator}/{denominator}", "value": ratio, "asOf": end.date().isoformat() if ratio is not None else None,
                       "reason": None if ratio is not None else "Both instruments with matching stored daily sessions are required"})
    result = {"id": key, "createdAt": utc_now(), "params": params, "history": history,
              "rotation": sorted(movers, key=lambda r: (r["rankChange"] is None, -(r["rankChange"] or 0), r["ticker"])),
              "sectors": [{"sector": name, "history": rows, "current": rows[-1]} for name, rows in sector_paths.items()],
              "ratios": ratios, "status": "descriptive_only", "probability": None, "tradeAction": "NO TRADE",
              "limitations": ["Current snapshot membership, not point-in-time membership", "Historical rank recomputation, not frozen forecasts",
                              "Equal-weight participation; no market-cap index reconstruction", "Global liquidity releases and calibrated tail-risk models unavailable"]}
    with store.connect() as db:
        store.insert(db, "terminal_market", result)
        store.edge(db, "terminal_market", key, "derived_from", "dataset", snapshot["id"], params)
    return {**result, "stale": snapshot["asOf"] != completed_session()}
