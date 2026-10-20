"""Revision-guarded personal research workspace and immutable condition events."""
import json
from datetime import datetime, timezone

import pandas as pd

from .evidence_store import identity, utc_now
from .evidence_data import completed_session, load_bars
from .watchlist_alerts import evaluate


def workspace(store):
    with store.connect() as db:
        pointer = db.execute("SELECT value FROM settings WHERE key='terminal-workspace'").fetchone()
    return store.get("terminal_workspace", pointer[0]) if pointer else {"id": None, "revision": 0, "lists": [], "pins": [], "createdAt": None}


def save_workspace(store, revision, lists, pins):
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        pointer = db.execute("SELECT value FROM settings WHERE key='terminal-workspace'").fetchone()
        previous = json.loads(db.execute("SELECT payload FROM records WHERE kind='terminal_workspace' AND id=?", (pointer[0],)).fetchone()[0]) if pointer else None
        if revision != (previous["revision"] if previous else 0):
            raise ValueError("Workspace changed in another tab. Reload before saving; no changes overwritten.")
        result = {"revision": revision+1, "lists": lists, "pins": pins, "createdAt": utc_now()}
        result["id"] = identity(result)
        store.insert(db, "terminal_workspace", result)
        if previous:
            store.edge(db, "terminal_workspace", result["id"], "supersedes", "terminal_workspace", previous["id"])
        db.execute("INSERT INTO settings VALUES ('terminal-workspace', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (result["id"],))
    return result


def events(store):
    with store.connect() as db:
        seen = {row[0] for row in db.execute("SELECT json_extract(payload, '$.eventId') FROM records WHERE kind='terminal_alert_seen'")}
    return [{**row, "seen": row["id"] in seen} for row in store.list("terminal_alert", 250)]


def scan(store, snapshot, tickers, rules):
    rows, emitted = [], 0
    now = datetime.now(timezone.utc)
    for ticker in tickers:
        frame = load_bars(store, snapshot["id"], ticker).get(ticker)
        raw = frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "adj_close": "Adj Close", "volume": "Volume"}) if frame is not None else pd.DataFrame()
        with store.connect() as db:
            pointer = db.execute("SELECT value FROM settings WHERE key=?", (f"terminal-fundamentals:{ticker}",)).fetchone()
        report = store.get("terminal_fundamentals", pointer[0]) if pointer else None
        fundamentals = {"retrievedAt": report["createdAt"], "sources": {k: v["source"] for k, v in report["fields"].items()}, **{k: v["value"] for k, v in report["fields"].items()}} if report else {}
        row, inputs = evaluate(ticker, raw, fundamentals, rules, completed_session(), now)
        rows.append(row)
        with store.connect() as db:
            store.insert(db, "watchlist_alert_inputs", {**inputs, "createdAt": utc_now()})
            store.insert(db, "watchlist_alert_result", row)
            for kind, check in row["checks"].items():
                if check["status"] != "triggered":
                    continue
                # One immutable condition observation per rule, symbol and source session/retrieval.
                source_time = fundamentals.get("retrievedAt") if kind in ("pe", "ps") else row["priceAsOf"]
                event = {"id": identity([ticker, kind, source_time, rules[kind], row["featureVersion"]]), "ticker": ticker,
                         "kind": kind, "reason": check["reason"], "createdAt": utc_now(), "asOf": source_time,
                         "dataVersion": snapshot["id"], "resultId": row["id"], "rules": rules[kind], "type": "condition_observation"}
                emitted += int(store.insert(db, "terminal_alert", event))
                store.edge(db, "terminal_alert", event["id"], "derived_from", "watchlist_alert_result", row["id"])
                store.edge(db, "watchlist_alert_result", row["id"], "derived_from", "dataset", snapshot["id"])
    return {"rows": rows, "newEvents": emitted, "events": events(store), "notificationsEnabled": False}
