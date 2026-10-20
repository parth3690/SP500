"""Versioned public-chain research. No dealer ownership or executable quote is inferred."""
from datetime import date, datetime, timezone
import json
import math

from .evidence_store import identity, utc_now

VERSION = "terminal-options-v1"


def numeric(v, positive=False):
    try:
        value = float(v)
        return value if math.isfinite(value) and (value > 0 if positive else value >= 0) else None
    except (TypeError, ValueError):
        return None


def fetch_chain(ticker):
    import yfinance as yf
    instrument = yf.Ticker(ticker)
    today = datetime.now(timezone.utc).date()
    expiries = sorted([e for e in instrument.options if 0 < (date.fromisoformat(e)-today).days <= 180],
                      key=lambda e: (abs((date.fromisoformat(e)-today).days-30), e))[:4]
    rows, failures = [], []
    for expiry in sorted(expiries):
        try:
            chain = instrument.option_chain(expiry)
            for side, table in [("call", chain.calls), ("put", chain.puts)]:
                for row in table.to_dict("records"):
                    rows.append({**row, "expiry": expiry, "side": side})
        except Exception:
            failures.append(f"Expiry {expiry} unavailable")
    if not rows:
        raise ValueError("No option contracts returned by the public provider. No chain or entitlement is assumed.")
    return rows, failures


def refresh(store, ticker):
    raw, failures = fetch_chain(ticker)
    if len(raw) > 20000:
        raise ValueError("Chain exceeds the 20,000-contract safety limit; no truncated capture stored")
    rows, rejected = [], 0
    captured = utc_now()
    identifiers = [r.get("contractSymbol") for r in raw]
    from collections import Counter
    counts = Counter(identifiers)
    for item in raw:
        strike = numeric(item.get("strike"), True)
        contract = item.get("contractSymbol")
        try:
            expiry = date.fromisoformat(item["expiry"])
        except (ValueError, KeyError, TypeError):
            rejected += 1
            continue
        if strike is None or not isinstance(contract, str) or not contract or counts[contract] != 1 or item.get("side") not in ("call", "put"):
            rejected += 1
            continue
        bid, ask = numeric(item.get("bid")), numeric(item.get("ask"))
        valid = bid is not None and ask is not None and 0 < bid <= ask
        mark = (bid+ask)/2 if valid else None
        traded = item.get("lastTradeDate")
        try:
            traded = traded.isoformat() if hasattr(traded, "isoformat") else datetime.fromisoformat(traded).isoformat() if traded else None
        except (ValueError, TypeError):
            traded = None
        iv = numeric(item.get("impliedVolatility"), True)
        rows.append({"contract": contract, "side": item["side"], "expiry": expiry.isoformat(), "strike": strike,
                     "bid": bid, "ask": ask, "mark": mark, "spreadPct": (ask-bid)/mark*100 if mark else None,
                     "ivPct": iv*100 if iv is not None else None, "openInterest": numeric(item.get("openInterest")),
                     "volume": numeric(item.get("volume")), "multiplier": 100 if item.get("contractSize") == "REGULAR" else None,
                     "lastTradeAt": traded, "quoteAt": None, "oiAsOf": None, "greeks": None})
    result = {"id": identity([ticker, rows, captured, VERSION]), "createdAt": captured, "ticker": ticker, "version": VERSION,
              "source": "Yahoo Finance via existing yfinance dependency; public fallback, delayed/unknown quote age",
              "contracts": rows, "rejected": rejected, "failures": failures, "status": "partial" if failures or rejected else "research_only",
              "quoteAt": None, "oiAsOf": None, "spotAt": None, "spot": None, "probability": None,
              "tradeAction": "NO TRADE", "missing": ["Timestamped executable bid/ask and underlying spot", "OI observation date and dealer ownership/sign",
                  "Greeks, contract adjustment and exercise/dividend verification", "Dated earnings and 60-session IV history", "Licensed historical chains and net-of-cost OOS validation"]}
    with store.connect() as db:
        store.insert(db, "terminal_chain", result)
        store.edge(db, "terminal_chain", result["id"], "fetched_from", "source", "yahoo_options", {"retrievedAt": captured})
    return result


def snapshots(store, ticker):
    with store.connect() as db:
        rows = db.execute("SELECT payload FROM records WHERE kind='terminal_chain' AND json_extract(payload,'$.ticker')=? ORDER BY created_at DESC, rowid DESC LIMIT 40", (ticker,)).fetchall()
    return [json.loads(row[0]) for row in rows]


def view(store, ticker, snapshot_id=None, side="put", dte=30, min_iv=50, min_oi=100, max_spread=10, fee=1, lens="credit"):
    history = snapshots(store, ticker)
    current = store.get("terminal_chain", snapshot_id) if snapshot_id else (history[0] if history else None)
    if snapshot_id and (current is None or current["ticker"] != ticker):
        raise ValueError("Option snapshot does not belong to this ticker")
    if not current:
        return {"status": "unavailable", "snapshot": None, "archive": [], "book": [], "surface": [], "flow": [], "premium": [], "tradeAction": "NO TRADE",
                "reason": "No stored chain. Fetch public research data explicitly; executable quotes, Greeks and dealer positions remain separate dependencies."}
    asof = datetime.fromisoformat(current["createdAt"]).date()
    contracts = [{**row, "dte": (date.fromisoformat(row["expiry"])-asof).days} for row in current["contracts"]]
    book = []
    for expiry in sorted({row["expiry"] for row in contracts}):
        group = [row for row in contracts if row["expiry"] == expiry]
        book.append({"expiry": expiry, "contracts": len(group), "oiKnown": sum(r["openInterest"] is not None for r in group),
                     "callOI": sum(r["openInterest"] for r in group if r["side"] == "call" and r["openInterest"] is not None),
                     "putOI": sum(r["openInterest"] for r in group if r["side"] == "put" and r["openInterest"] is not None)})
    older = next((s for s in history if s["createdAt"] < current["createdAt"]), None)
    previous = {r["contract"]: r for r in older["contracts"]} if older else {}
    flow, premium = [], []
    for row in contracts:
        prior = previous.get(row["contract"])
        if prior and prior["openInterest"] is not None and row["openInterest"] is not None:
            flow.append({"contract": row["contract"], "oiChange": row["openInterest"]-prior["openInterest"], "from": older["createdAt"], "to": current["createdAt"]})
        if row["side"] != side or abs(row["dte"]-dte) > 10:
            continue
        checks = {"iv": row["ivPct"] is not None and (row["ivPct"] >= min_iv if lens == "credit" else row["ivPct"] <= min_iv),
                  "openInterest": row["openInterest"] is not None and row["openInterest"] >= min_oi,
                  "spread": row["spreadPct"] is not None and row["spreadPct"] <= max_spread,
                  "standardContract": row["multiplier"] == 100}
        credit = row["bid"]*100-fee if row["bid"] is not None and row["multiplier"] == 100 else None
        debit = row["ask"]*100+fee if row["ask"] is not None and row["multiplier"] == 100 else None
        premium.append({**row, "checks": checks, "matches": all(checks.values()), "creditAfterFee": credit,
                        "lens": lens, "debitAfterFee": debit, "longOptionMaxLoss": debit,
                        "longOptionBreakeven": row["strike"]+(debit/100 if side == "call" else -debit/100) if debit is not None else None,
                        "cashSecuredPutMaxLoss": row["strike"]*100-credit if side == "put" and credit is not None else None,
                        "breakeven": row["strike"]-credit/100 if side == "put" and credit is not None else None,
                        "ivRank": None, "eligible": False, "reason": "Research conditions only: quote time, earnings/assignment, and validation gates are unverified"})
    return {"status": current["status"], "snapshot": current, "archived": snapshot_id is not None,
            "stale": (datetime.now(timezone.utc)-datetime.fromisoformat(current["createdAt"])).total_seconds() > 86400,
            "archive": [{"id": s["id"], "createdAt": s["createdAt"], "contracts": len(s["contracts"])} for s in history],
            "book": book, "surface": contracts, "flow": sorted(flow, key=lambda r: -abs(r["oiChange"])),
            "premium": sorted(premium, key=lambda r: (not r["matches"], abs(r["dte"]-dte), r["strike"])), "tradeAction": "NO TRADE"}
