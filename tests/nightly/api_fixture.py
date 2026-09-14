"""Real API/quant code with synthetic adapters. Only runnable in an isolated nightly directory."""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ["ALPHA_NIGHTLY_WORK"]).resolve()
if not (WORK / ".alpha-nightly").is_file() or os.environ.get("PYTHON_DOTENV_DISABLED") != "1":
    raise RuntimeError("Nightly fixture requires an isolated marked directory and disabled dotenv")
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np
import pandas as pd
import uvicorn
from fastapi import HTTPException
from pydantic import BaseModel

import app.evidence_api as api
import app.main as main
import app.services.research as research
from app.models import Constituent
from app.services.evidence_data import completed_session, ingest, schedule
from app.services.evidence_decisions import evaluate_decisions, capture_setups
from app.services.evidence_research import COSTS, validate_baselines
from app.services.evidence_store import EvidenceStore

EXPECTED = completed_session()
START = (pd.Timestamp(EXPECTED) - pd.DateOffset(years=8)).date().isoformat()
DAYS = schedule(START, EXPECTED).index
FRAMES = {}
for ticker, slope in [("AAPL", .0006), ("MSFT", -.0002), ("SPY", .0001)]:
    n = np.arange(len(DAYS))
    price = 40 * np.exp(n * slope + np.sin(n / 15) * .01)
    FRAMES[ticker] = pd.DataFrame({"Open": price * .998, "High": price * 1.01,
        "Low": price * .99, "Close": price, "Adj Close": price,
        "Volume": np.full(len(n), 2_000_000.)}, index=DAYS)
    FRAMES[ticker].attrs["priceSource"] = "Synthetic nightly fixture"

STATE = {"fail": False, "degraded": False}
ORIGINAL_INGEST = api.ingest


def provider(symbols, start, end):
    if STATE["fail"]:
        raise ValueError("Synthetic provider failure")
    frames = {t: FRAMES[t].loc[start:end].copy() for t in symbols if t in FRAMES}
    if STATE["degraded"] and "MSFT" in frames:
        frames["MSFT"] = frames["MSFT"].drop(DAYS[-5], errors="ignore")
    return pd.concat(frames, axis=1)


def fixture_ingest(store, tickers, **kwargs):
    time.sleep(.3)
    return ORIGINAL_INGEST(store, tickers or ["AAPL", "MSFT"], provider=provider, **kwargs)


api.ingest = fixture_ingest
main.get_sp500_constituents_cached = lambda **_: [
    Constituent(ticker=t, yahooTicker=t, companyName=f"Synthetic {t}", sector="Information Technology")
    for t in ("AAPL", "MSFT")]
main.fetch_fmp_quote = lambda *a, **k: None
research.fetch_fmp_quote = lambda *a, **k: None
research.fetch_ticker_info = lambda *a, **k: {"trailingPE": 20., "forwardPE": 18., "marketCap": 1e10,
    "beta": 1., "dividendYield": .01, "source": "Synthetic nightly fixture"}
research.fetch_single_ticker_ohlcv = lambda ticker, start, end: FRAMES[ticker].loc[:str(end)].copy()


class Scenario(BaseModel):
    mode: str = "fresh"


@main.app.post("/__test__/scenario")
def reset_scenario(request: Scenario):
    if request.mode not in ("fresh", "stale", "failed", "empty", "degraded"):
        raise HTTPException(422, "Unknown test scenario")
    # Every test gets a new database. No ledger deletion or production-store mutation.
    os.environ["EVIDENCE_DB_PATH"] = str(WORK / f"fixture-{uuid4().hex}.sqlite3")
    store = EvidenceStore()
    STATE["fail"] = False
    STATE["degraded"] = request.mode == "degraded"
    if request.mode == "empty":
        return {"mode": "empty", "expectedSession": EXPECTED}
    now = None
    if request.mode in ("stale", "failed"):
        now = datetime.combine(DAYS[-3].date(), datetime.min.time(), timezone.utc) + timedelta(hours=23)
    snapshot = ingest(store, ["AAPL", "MSFT"], provider=provider, now=now)
    assessment = evaluate_decisions(store, snapshot)
    capture_setups(store, snapshot, assessment)
    with store.connect() as db:
        db.execute("INSERT INTO settings VALUES ('active_snapshot', ?)", (snapshot["id"],))
    if request.mode == "fresh":
        validate_baselines(store, snapshot, COSTS, top_k=1)
    STATE["fail"] = request.mode == "failed"
    return {"mode": request.mode, "expectedSession": EXPECTED, "dataVersion": snapshot["id"]}


if __name__ == "__main__":
    reset_scenario(Scenario(mode="empty"))
    uvicorn.run(main.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
