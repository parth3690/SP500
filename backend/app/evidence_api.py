from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from .services.evidence_data import completed_session, ingest, load_bars
from .services.options_play import evaluate_options_play, unavailable_options_play
from .services.evidence_decisions import DECISION_VERSION, capture_setups, current_decisions, decision_key, evaluate_decisions
from .services.evidence_research import (
    COSTS, capture_forecasts, model_health, score_forward, snapshot_observations, validate_baselines,
)
from .services.evidence_store import EvidenceStore, utc_now

router = APIRouter(prefix="/api/v1/evidence", tags=["Evidence"])


class CommandRequest(BaseModel):
    command: Literal["refresh", "repair-data", "analyze", "validate", "learn-forward", "audit"]
    tickers: list[str] = Field(default_factory=list, max_length=100)
    useActiveUniverse: bool = False
    repairLimit: int = Field(default=60, ge=1, le=100)
    topK: int = Field(default=10, ge=1, le=100)
    spreadBps: float = Field(default=COSTS["spreadBps"], ge=0, le=500, allow_inf_nan=False)
    slippageBps: float = Field(default=COSTS["slippageBps"], ge=0, le=500, allow_inf_nan=False)
    feesBps: float = Field(default=COSTS["feesBps"], ge=0, le=500, allow_inf_nan=False)

    @field_validator("tickers")
    @classmethod
    def symbols(cls, values: list[str]) -> list[str]:
        clean = list(dict.fromkeys(v.strip().upper().replace(".", "-") for v in values))
        if any(not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", t) for t in clean):
            raise ValueError("Use US stock tickers, for example AAPL or BRK.B")
        return clean


class JournalRequest(BaseModel):
    forecastId: str = Field(min_length=1, max_length=64)
    note: str = Field(min_length=1, max_length=2000)
    decision: Literal["watch", "paper", "skip"] = "watch"

    @field_validator("note")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A journal note is required")
        return value.strip()


def latest_snapshot(store: EvidenceStore) -> Optional[dict]:
    with store.connect() as db:
        active = db.execute("SELECT value FROM settings WHERE key='active_snapshot'").fetchone()
    if active:
        return store.get("snapshot", active[0])
    rows = store.list("snapshot", 1)
    return rows[0] if rows else None


def needs_refresh(snapshot: dict, expected: str) -> bool:
    benchmark = next((q for q in snapshot["symbols"] if q["ticker"] == "SPY"), {})
    return snapshot["asOf"] != expected or benchmark.get("asOf") != expected


def run_command(store: EvidenceStore, job_id: str, request: CommandRequest) -> None:
    start = time.monotonic()
    store.job_update(job_id, "running", "Starting " + request.command)
    try:
        snapshot = latest_snapshot(store)
        refresh = request.command == "refresh" or (
            request.command == "analyze" and snapshot is not None and needs_refresh(snapshot, completed_session()))
        repair = request.command == "repair-data"
        if refresh or repair:
            tickers = request.tickers
            if request.useActiveUniverse or request.command == "analyze":
                tickers = snapshot["universe"] if snapshot and snapshot["scope"] == "custom_current_universe" else []
            if repair:
                from .services.evidence_repair import repair_prices
                snapshot = repair_prices(store, snapshot, request.repairLimit, progress=lambda text: store.job_update(job_id, "running", text))
            else:
                snapshot = ingest(store, tickers, progress=lambda text: store.job_update(job_id, "running", text))
            store.job_update(job_id, "running", "Computing stored observations and forward outcomes")
            rows = snapshot_observations(store, snapshot)
            store.put("observations", {"id": snapshot["id"], "createdAt": utc_now(), "rows": rows})
            scoring = score_forward(store, snapshot)
            captured = capture_forecasts(store, snapshot, rows)
            store.job_update(job_id, "running", "Evaluating stock-specific setups and historical evidence")
            assessment = evaluate_decisions(store, snapshot)
            setups = capture_setups(store, snapshot, assessment)
            with store.connect() as db:
                db.execute("INSERT INTO settings VALUES ('active_snapshot', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (snapshot["id"],))
            result = {"dataVersion": snapshot["id"], "coveragePct": snapshot["coveragePct"],
                      "repair": snapshot.get("repair") if repair else None,
                      "observations": len(rows), "forecastsRecorded": captured, "setupsRecorded": setups, **scoring}
        elif snapshot is None:
            raise ValueError("No stored market data. Refresh the universe first.")
        elif request.command == "learn-forward":
            result = score_forward(store, snapshot)
        elif request.command == "analyze":
            store.job_update(job_id, "running", "Evaluating trend, risk, SPY relative strength and pre-holdout diagnostics")
            assessment = evaluate_decisions(store, snapshot)
            result = {"dataVersion": snapshot["id"], "decisionVersion": DECISION_VERSION,
                      "setupsRecorded": capture_setups(store, snapshot, assessment),
                      "decisions": current_decisions(store, snapshot, completed_session())["counts"]}
        elif request.command == "validate":
            store.job_update(job_id, "running", "Evaluating 25 baseline/horizon combinations outside the holdout")
            result = validate_baselines(store, snapshot, {
                "spreadBps": request.spreadBps, "slippageBps": request.slippageBps, "feesBps": request.feesBps,
            }, request.topK)
        else:
            result = {"dataVersion": snapshot["id"], "coveragePct": snapshot["coveragePct"],
                      "stale": snapshot["asOf"] != completed_session(), "membershipVerified": False,
                      "holdoutStart": store.setting("holdout_start"), "holdoutTouched": False,
                      "trialCount": store.count("trial"), "modelHealth": model_health(store),
                      "limitations": snapshot["limitations"]}
        result["runtimeSeconds"] = round(time.monotonic() - start, 2)
        # Every command result is retained, including data-health audits.
        store.put("command", {"id": job_id, "createdAt": utc_now(), "command": request.command, "result": result})
        store.job_update(job_id, "completed", f"{request.command} completed", result)
    except Exception as exc:
        # Do not include raw provider URLs, which could contain credentials.
        message = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: command failed; previous stored results remain available"
        store.job_update(job_id, "failed", message[:1000], {"runtimeSeconds": round(time.monotonic() - start, 2)})


def create_job(store: EvidenceStore, request: CommandRequest) -> str:
    if request.command == "repair-data":
        recent = next((j for j in store.jobs() if j['command'] == 'repair-data' and j['status'] in ('completed','failed')), None)
        if recent and (datetime.now(timezone.utc)-datetime.fromisoformat(recent['updated_at'])).total_seconds() < 600:
            raise HTTPException(429, "Targeted repair cooldown: wait ten minutes before another repair job")
    key = uuid4().hex
    with store.connect() as db:
        # Bounded fetches finish well inside this lease. Recover work interrupted by a process restart.
        db.execute("UPDATE jobs SET status='failed', detail='Interrupted job lease expired' "
                   "WHERE status IN ('queued','running') AND julianday(updated_at) < julianday('now', '-1 hour')")
        try:
            db.execute("INSERT INTO jobs VALUES (?, ?, 'queued', ?, ?, ?, NULL)",
                       (key, request.command, utc_now(), utc_now(), "Queued"))
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="An evidence job is already running") from exc
        store.insert(db, "attempt", {"id": key, "createdAt": utc_now(), "params": request.model_dump()})
    return key


@router.post("/commands", status_code=202)
def command(request: CommandRequest, background: BackgroundTasks) -> dict:
    store = EvidenceStore()
    key = create_job(store, request)
    background.add_task(run_command, store, key, request)
    return {"id": key, "status": "queued"}


@router.post("/sync")
def sync_evidence(background: BackgroundTasks) -> dict:
    """Ensure freshness while the app is open, with one writer and bounded provider retries."""
    store = EvidenceStore()
    snapshot = latest_snapshot(store)
    expected = completed_session()
    now = datetime.now(timezone.utc)
    jobs = store.jobs()
    base = {"dataVersion": snapshot["id"] if snapshot else None, "expectedSession": expected,
            "asOf": snapshot["asOf"] if snapshot else None, "retryAfterSeconds": 60,
            "jobRevision": f"{jobs[0]['id']}:{jobs[0]['status']}" if jobs else "none"}
    active = next((j for j in jobs if j["status"] in ("queued", "running")
                   and datetime.fromisoformat(j["updated_at"]) > now - timedelta(hours=1)), None)
    if active:
        return {**base, "status": "running", "id": active["id"], "detail": active["detail"], "retryAfterSeconds": 2}
    if snapshot is None:
        return {**base, "status": "empty", "detail": "Select a universe in Data Health to begin"}
    refresh = needs_refresh(snapshot, expected)
    with store.connect() as db:
        missing_assessment = db.execute("SELECT 1 FROM records WHERE kind='decisions' AND id=?",
                                        (decision_key(snapshot["id"]),)).fetchone() is None
    if not refresh and not missing_assessment:
        return {**base, "status": "current", "detail": "Latest completed-session decisions are loaded"}
    # Multiple tabs, failed providers and delayed EOD bars must not launch repeated bulk downloads.
    recent = next((j for j in jobs if j["command"] in ("refresh", "analyze") and j["status"] in ("completed", "failed")
                   and datetime.fromisoformat(j["updated_at"]) > now - timedelta(minutes=15)
                   and (j["status"] == "failed" or refresh)), None)
    if recent:
        remaining = max(1, int((datetime.fromisoformat(recent["updated_at"]) + timedelta(minutes=15) - now).total_seconds()))
        return {**base, "status": "cooldown", "retryAfterSeconds": remaining,
                "detail": "Latest-session data is still unavailable after the last attempt. Automatic retry is paused; manual refresh is available."}
    request = CommandRequest(command="refresh" if refresh else "analyze", useActiveUniverse=True)
    try:
        key = create_job(store, request)
    except HTTPException as exc:
        if exc.status_code != 409:
            raise
        return {**base, "status": "running", "detail": "Another window is updating evidence", "retryAfterSeconds": 2}
    background.add_task(run_command, store, key, request)
    return {**base, "id": key, "status": "running", "detail": "Refreshing prices and decisions" if refresh else "Evaluating stored prices",
            "retryAfterSeconds": 2}


def overview(store: EvidenceStore) -> dict:
    snapshot = latest_snapshot(store)
    expected = completed_session()
    data_health = {"status": "empty", "expectedSession": expected, "snapshot": None}
    if snapshot:
        stale = snapshot["asOf"] != expected
        data_health = {"status": "stale" if stale else snapshot["status"], "expectedSession": expected, "snapshot": snapshot}
        if snapshot.get("repair"):
            from .services.evidence_repair import repair_receipts
            data_health["repairReceipts"] = repair_receipts(store, snapshot)
    decisions = current_decisions(store, snapshot, expected)
    # Keep the scanner payload small; full checks and scenarios are available on the ticker endpoint.
    today = []
    for row in decisions["rows"]:
        summary = {k: row[k] for k in ("ticker", "name", "sector", "price", "rank", "asOf", "dataVersion",
                                      "action", "reason", "decisionId", "relativeStrengthPct")}
        summary["history"] = {k: row["history"][k] for k in ("status", "samples", "netExcessPct")} if row["history"] else None
        summary["plan"] = {k: row["plan"][k] for k in ("entryLow", "entryHigh", "stop", "target2")} if row["plan"] else None
        today.append(summary)
    trials = store.list("trial", 100)
    datasets: dict[str, dict] = {}
    trials_brief = []
    for trial in trials:
        version = trial["params"]["dataVersion"]
        if version not in datasets:
            source = store.get("snapshot", version) or {}
            datasets[version] = {"universeSize": len(source.get("universe", [])), "scope": source.get("scope"),
                                 "asOf": source.get("asOf"), "id": version}
        trials_brief.append({**{k: v for k, v in trial.items() if k != "periods"}, "dataset": datasets[version]})
    return {
        "asOf": utc_now(), "action": "PAPER RESEARCH", "tradeAction": "NO TRADE", "mode": "research",
        "reasons": decisions["liveBlockers"], "decisions": {k: v for k, v in decisions.items() if k != "rows"},
        "today": today, "dataHealth": data_health, "modelHealth": model_health(store, DECISION_VERSION),
        "jobs": store.jobs(), "trials": trials_brief, "trialCount": store.count("trial"),
        "holdoutStart": store.setting("holdout_start"), "holdoutTouched": False,
        "costAssumptions": COSTS,
    }


@router.get("")
def evidence_overview() -> dict:
    return overview(EvidenceStore())


@router.get("/journal")
def journal(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0), ticker: Optional[str] = Query(None, pattern=r"^[A-Za-z][A-Za-z0-9.-]{0,9}$")) -> dict:
    store = EvidenceStore()
    ticker = ticker.upper().replace(".", "-") if ticker else None
    clause = " AND json_extract(payload, '$.ticker')=?" if ticker else ""
    values = (ticker,) if ticker else ()
    with store.connect() as db:
        records = db.execute("SELECT payload FROM records WHERE kind='forecast'" + clause + " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                             (*values, limit, offset)).fetchall()
        total = db.execute("SELECT COUNT(*) FROM records WHERE kind='forecast'" + clause, values).fetchone()[0]
    forecasts = [json.loads(r[0]) for r in records]
    notes = store.list("note", 100000)
    return {"total": total, "rows": [
        {**f, "outcome": store.get("outcome", f["id"]), "notes": [n for n in notes if n["forecastId"] == f["id"]]}
        for f in forecasts
    ]}


@router.post("/journal", status_code=201)
def add_note(request: JournalRequest) -> dict:
    store = EvidenceStore()
    if store.get("forecast", request.forecastId) is None:
        raise HTTPException(status_code=404, detail="Forecast does not exist")
    note = {"id": uuid4().hex, "createdAt": utc_now(), **request.model_dump()}
    with store.connect() as db:
        store.insert(db, "note", note)
        store.edge(db, "forecast", request.forecastId, "journaled_as", "note", note["id"], note)
    return note


@router.get("/lineage/{record_id}")
def lineage(record_id: str) -> dict:
    edges = EvidenceStore().lineage(record_id)
    if not edges:
        raise HTTPException(status_code=404, detail="No lineage found for this record")
    return {"id": record_id, "edges": edges}


@router.get("/trials/{trial_id}")
def trial(trial_id: str, format: Literal["json", "markdown"] = "json") -> Any:
    store = EvidenceStore()
    result = store.get("trial", trial_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Experiment does not exist")
    source = store.get("snapshot", result["params"]["dataVersion"]) or {}
    report = {**result, "dataset": {"universeSize": len(source.get("universe", [])), "scope": source.get("scope"),
                                    "asOf": source.get("asOf"), "id": source.get("id")}}
    if format == "markdown":
        lines = [f"# {report['name']} / {report['params']['horizonDays']} sessions", "",
                 f"Verdict: {report['verdict']}. Final holdout excluded.", "",
                 f"Data version: {report['params']['dataVersion']}",
                 f"Feature version: {report['params']['featureVersion']}",
                 f"Universe: {report['dataset']['universeSize']} stocks ({report['dataset']['scope']})",
                 f"Top K: {report['params']['topK']}; round-trip costs: {sum(report['params']['costs'].values())} bps", "",
                 "| Metric | Value |", "| --- | --- |"]
        lines += [f"| {key} | {value if value is not None else 'Unavailable'} |" for key, value in report["metrics"].items()]
        lines += ["", "## Limitations", "", *[f"- {text}" for text in report["limitations"]]]
        return PlainTextResponse("\n".join(lines), media_type="text/markdown", headers={
            "Content-Disposition": f'attachment; filename="experiment-{trial_id}.md"',
        })
    return report


@router.get("/ticker/{ticker}")
def ticker_evidence(ticker: str) -> dict:
    ticker = ticker.upper().replace(".", "-")
    store = EvidenceStore()
    snapshot = latest_snapshot(store)
    decisions = current_decisions(store, snapshot, completed_session())
    row = next((r for r in decisions["rows"] if r["ticker"] == ticker), None)
    quality = next((q for q in snapshot["symbols"] if q["ticker"] == ticker), None) if snapshot else None
    stale = snapshot is None or snapshot["asOf"] != completed_session()
    reason = row["reason"] if row else "No decision available for this ticker; load its universe and evaluate setups"
    return {"ticker": ticker, "action": row["action"] if row else "DATA BLOCKED", "tradeAction": "NO TRADE",
            "observation": row, "dataQuality": quality,
            "stale": stale, "probability": None, "calibration": None,
            "reasons": [reason, *decisions["liveBlockers"]],
            "options": {"action": "NO TRADE", "contracts": [], "missing": ["Chain quotes", "Greeks", "Liquidity", "Forecast distribution"]}}


@router.get("/options-play/{ticker}")
def options_play(ticker: str) -> dict:
    """Five option horizons for one stored ticker, each with an 80 accuracy gate."""
    ticker = ticker.upper().replace(".", "-")
    if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", ticker):
        raise HTTPException(400, "Use a US ticker such as AAPL")
    store = EvidenceStore()
    snapshot = latest_snapshot(store)
    frame = load_bars(store, snapshot["id"], ticker).get(ticker) if snapshot else None
    if frame is None or frame.empty:
        return unavailable_options_play(
            ticker,
            "No stored daily bars for this ticker. Load its universe in Data Health before scoring option horizons.",
        )
    return evaluate_options_play(frame, ticker)
