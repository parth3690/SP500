"""Display-only quarterly records; no current statements enter historical forecasts."""
import json
from datetime import datetime, timezone

from .evidence_store import identity, utc_now
from .terminal_options import numeric

VERSION = "terminal-company-v2"
FIELDS = {"revenue": "Total Revenue", "netIncome": "Net Income", "operatingIncome": "Operating Income", "eps": "Diluted EPS",
          "operatingCashFlow": "Operating Cash Flow", "freeCashFlow": "Free Cash Flow", "cash": "Cash And Cash Equivalents", "debt": "Total Debt"}


def signed(value):
    try:
        import math
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def fetch_yahoo_company(ticker):
    import yfinance as yf
    stock = yf.Ticker(ticker)
    frames, failures = [], []
    for name in ("quarterly_income_stmt", "quarterly_cashflow", "quarterly_balance_sheet"):
        try:
            frames.append(getattr(stock, name))
        except Exception:
            failures.append(name + " unavailable")
    periods = {}
    for table in frames:
        if table is None or table.empty:
            continue
        for period in table.columns:
            day = period.date().isoformat()
            row = periods.setdefault(day, {"periodEnd": day, "availableAt": None, "fields": {k: None for k in FIELDS}})
            for key, label in FIELDS.items():
                if label in table.index:
                    row["fields"][key] = signed(table.at[label, period])
    earnings = []
    try:
        dates = stock.get_earnings_dates(limit=12)
        if dates is not None:
            for timestamp, row in dates.iterrows():
                earnings.append({"providerTime": timestamp.isoformat(), "epsEstimate": signed(row.get("EPS Estimate")),
                                 "epsActual": signed(row.get("Reported EPS")), "surprisePct": signed(row.get("Surprise(%)")),
                                 "timeConfirmed": False, "availableAt": None})
    except Exception:
        failures.append("Earnings calendar unavailable")
    return sorted(periods.values(), key=lambda row: row["periodEnd"], reverse=True), earnings, failures



def fetch_company(ticker, store=None):
    from .evidence_store import EvidenceStore
    from .public_evidence import company_sources
    periods, earnings, sources, estimates = company_sources(store or EvidenceStore(), ticker)
    failures = [f"{s['provider']} {s['endpoint']}: {s['reason']} (checked {s['createdAt']})" for s in sources if s['reason']]
    # Yahoo is the last public fallback. Do not merge unknown Yahoo units into SEC/FMP periods.
    if not periods or not earnings:
        try:
            public_periods, public_earnings, public_failures = fetch_yahoo_company(ticker)
            from .public_evidence import receipt
            observed = utc_now()
            yahoo = {"key": identity(["yahoo-company",ticker,VERSION]), "createdAt": observed, "ingestedAt": observed,
                     "provider": "yahoo", "endpoint": "quarterly-company", "sourceUrl": f'https://finance.yahoo.com/quote/{ticker}/financials/',
                     "availableAt": None, "displayOnly": True, "historicalUseAllowed": False,
                     "status": "ready" if public_periods or public_earnings else "unavailable", "reason": None if public_periods or public_earnings else "No quarterly records or events returned",
                     "data": {"periods": public_periods, "earnings": public_earnings}, "version": VERSION}
            yahoo["id"] = identity(yahoo)
            (store or EvidenceStore()).put("public_capture", yahoo)
            sources.append(receipt(yahoo))
            if not periods:
                periods = public_periods
                for row in periods:
                    row['currency'] = None
                    row['fieldEvidence'] = {k: {'source': 'Yahoo Finance', 'sourceUrl': f'https://finance.yahoo.com/quote/{ticker}/financials/', 'observedAt': observed, 'dataVersion': yahoo['id'], 'availableAt': None, 'unit': None, 'historicalUseAllowed': False} for k,v in row['fields'].items() if v is not None}
            if not earnings:
                earnings = [{**e, 'source': 'Yahoo Finance', 'sourceUrl': f'https://finance.yahoo.com/quote/{ticker}/analysis/'} for e in public_earnings]
            failures.extend(public_failures)
        except Exception:
            failures.append('Yahoo company fallback unavailable')
    for row in periods:
        row['fields'] = {k: row['fields'].get(k) for k in FIELDS}
    return periods, earnings, failures, sources, estimates


def latest(store, ticker):
    with store.connect() as db:
        row = db.execute("SELECT payload FROM records WHERE kind='terminal_company' AND json_extract(payload,'$.ticker')=? ORDER BY created_at DESC, rowid DESC LIMIT 1", (ticker,)).fetchone()
    result = json.loads(row[0]) if row else None
    if result:
        attempt = store.list("terminal_company_attempt", 100)
        result["latestAttempt"] = next((a for a in attempt if a["ticker"] == ticker), None)
        result["stale"] = (datetime.now(timezone.utc)-datetime.fromisoformat(result["createdAt"])).total_seconds() > 86400
    return result


def refresh(store, ticker):
    previous = latest(store, ticker)
    fetched = fetch_company(ticker, store)
    periods, earnings, failures = fetched[:3]
    sources, estimates = fetched[3:] if len(fetched) > 3 else ([], None)
    prior_events = {e["providerTime"]: e for e in previous["earnings"]} if previous else {}
    for event in earnings:
        prior = prior_events.get(event["providerTime"])
        event["estimateCaptureChange"] = event["epsEstimate"]-prior["epsEstimate"] if prior and event["epsEstimate"] is not None and prior["epsEstimate"] is not None else None
    result = {"ticker": ticker, "createdAt": utc_now(), "version": VERSION, "periods": periods, "earnings": earnings,
              "failures": failures, "displayOnly": True, "publicationTimeKnown": False,
              "source": "; ".join(sorted({e.get("source", "Yahoo Finance") for p in periods for e in p.get("fieldEvidence", {}).values()} | {e.get("source", "Yahoo Finance") for e in earnings})) or "Yahoo Finance via yfinance",
              "sources": sources, "estimates": estimates["data"] if estimates else [],
              "estimateSource": {k:v for k,v in estimates.items() if k != "data"} if estimates else None,
              "historicalUseAllowed": False,
              "currency": next(iter({p.get("currency") for p in periods})) if len({p.get("currency") for p in periods}) == 1 else None, "status": "unavailable" if not periods and not earnings else "partial"}
    attempt = {"ticker": ticker, "createdAt": result["createdAt"], "failures": failures, "sources": sources, "status": result["status"]}
    attempt["id"] = identity(attempt)
    store.put("terminal_company_attempt", attempt)
    if previous and not periods and not earnings:
        return {**previous, "latestAttempt": attempt}
    result["priorCapture"] = previous["id"] if previous else None
    result["id"] = identity(result)
    with store.connect() as db:
        store.insert(db, "terminal_company", result)
        store.edge(db, "terminal_company", result["id"], "fetched_from", "source", "company_providers", {"retrievedAt": result["createdAt"]})
        for source in sources:
            store.edge(db, "terminal_company", result["id"], "derived_from", "public_capture", source["id"])
        if previous:
            store.edge(db, "terminal_company", result["id"], "compared_to", "terminal_company", previous["id"])
    return {**result, "stale": False}


def boards(store, tickers, mode="quarter"):
    rows, calendar = [], []
    for ticker in tickers:
        report = latest(store, ticker)
        if report:
            calendar.extend({**event, "ticker": ticker, "dataVersion": report["id"], "capturedAt": report["createdAt"]} for event in report["earnings"])
        periods = report["periods"] if report else []
        block = 4 if mode == "ttm" else 1
        def aggregate(key, offset):
            part = periods[offset:offset+block]
            if len(part) != block or any(p["fields"].get(key) is None for p in part):
                return None
            # Quarterly spacing guards against annual/half-year/gappy input being labeled TTM.
            from datetime import date
            if any(not 60 <= (date.fromisoformat(a["periodEnd"])-date.fromisoformat(b["periodEnd"])).days <= 120 for a, b in zip(part, part[1:])):
                return None
            return sum(p["fields"][key] for p in part)
        from datetime import date
        contiguous = all(60 <= (date.fromisoformat(a["periodEnd"])-date.fromisoformat(b["periodEnd"])).days <= 120 for a,b in zip(periods,periods[1:]))
        if not contiguous or len({p.get("currency") for p in periods}) > 1:
            # A missing quarter invalidates comparisons, including across adjacent block boundaries.
            periods = []
        current = {k: aggregate(k, 0) for k in FIELDS}
        previous = {k: aggregate(k, block) for k in FIELDS}
        metrics = {}
        for key in ("revenue", "netIncome", "operatingIncome", "eps", "operatingCashFlow"):
            a, b = current[key], previous[key]
            metrics[key] = (a/b-1)*100 if a is not None and b is not None and b > 0 else None
        margin = lambda values: values["operatingIncome"] / values["revenue"]*100 if values["operatingIncome"] is not None and values["revenue"] is not None and values["revenue"] > 0 else None
        a, b = margin(current), margin(previous)
        metrics["margin"] = a-b if a is not None and b is not None else None
        metrics["turnaround"] = current["netIncome"]-previous["netIncome"] if current["netIncome"] is not None and previous["netIncome"] is not None and current["netIncome"] > 0 >= previous["netIncome"] else None
        rates = []
        for offset in range(4):
            a, b = aggregate("revenue", offset), aggregate("revenue", offset+4)
            rates.append((a/b-1)*100 if a is not None and b is not None and b > 0 else None)
        metrics["acceleration"] = rates[0]-rates[-1] if all(v is not None and v > 0 for v in rates) and all(a > b for a, b in zip(rates, rates[1:])) else None
        with store.connect() as db:
            pointer = db.execute("SELECT value FROM settings WHERE key=?", (f"terminal-fundamentals:{ticker}",)).fetchone()
        valuation = store.get("terminal_fundamentals", pointer[0]) if pointer else None
        pe = valuation["fields"]["trailingPE"]["value"] if valuation else None
        metrics["value"] = pe if pe is not None and 0 < pe < 20 else None
        rows.append({"ticker": ticker, "metrics": metrics, "current": current, "prior": previous, "growthReadings": rates,
                     "periodEnd": periods[0]["periodEnd"] if periods else None, "dataVersion": report["id"] if report else None,
                     "valuationVersion": valuation["id"] if valuation else None, "stale": report["stale"] if report else True,
                     "reason": "Needs consecutive reported periods and positive comparison bases; losses/missing values are not zero growth"})
    return {"mode": mode, "rows": rows, "calendar": sorted(calendar, key=lambda e:e["providerTime"]), "displayOnly": True, "probability": None, "tradeAction": "NO TRADE"}
