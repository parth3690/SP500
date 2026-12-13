import re
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .evidence_api import latest_snapshot
from .services.evidence_store import EvidenceStore
from .services import terminal
from .services.terminal_rules import RULES
from .services import terminal_market, terminal_options, terminal_company, terminal_workspace
from .services import terminal_insiders, public_evidence
from .alerts_api import AlertRules
from .services.evidence_store import identity, utc_now
from threading import Lock

router = APIRouter(prefix="/api/v1/terminal", tags=["Research Terminal"])
_PROVIDER_LOCK = Lock()


def valid_symbol(value):
    normalized = value.upper().replace(".", "-")
    if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", normalized):
        raise HTTPException(422, "Invalid ticker")
    return normalized


def symbols(value, maximum=100):
    result = list(dict.fromkeys(valid_symbol(v.strip()) for v in value.split(",") if v.strip()))
    if len(result) > maximum:
        raise HTTPException(422, f"Use at most {maximum} symbols")
    return result


def provider_refresh(function, ticker):
    if not _PROVIDER_LOCK.acquire(blocking=False):
        raise HTTPException(409, "A terminal provider refresh is already running")
    try:
        return function(EvidenceStore(), valid_symbol(ticker))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, "Provider data unavailable. Existing snapshots preserved; no values fabricated.") from exc
    finally:
        _PROVIDER_LOCK.release()


class StudyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataVersion: str = Field(pattern=r"^[a-f0-9]{24}$")
    ticker: str = Field(pattern=r"^[A-Z][A-Z0-9.-]{0,9}$")
    horizon: Literal[5, 21, 63] = 21
    rule: str = "rsi_oversold"
    threshold: float = Field(default=30, gt=0, le=1000, allow_inf_nan=False)
    costBps: float = Field(default=25, ge=0, le=500, allow_inf_nan=False)
    window: int = Field(default=5, ge=2, le=252)
    minGap: int = Field(default=5, ge=1, le=504)
    targetTicker: Optional[str] = Field(default=None, pattern=r"^[A-Z][A-Z0-9.-]{0,9}$")
    mode: Literal["rules", "patterns"] = "rules"
    excludedYears: list[int] = Field(default_factory=list, max_length=50)
    parity: Literal["all", "odd", "even"] = "all"
    grouping: Literal["month", "half_month"] = "month"

    @field_validator("rule")
    @classmethod
    def known_rule(cls, value):
        if value not in RULES:
            raise ValueError("Unknown setup rule")
        return value

    @field_validator("excludedYears")
    @classmethod
    def valid_years(cls, values):
        if any(not 1900 <= year <= 2100 for year in values):
            raise ValueError("Excluded years must be between 1900 and 2100")
        return sorted(set(values))

    @field_validator("ticker")
    @classmethod
    def normalize(cls, ticker):
        return ticker.replace(".", "-")


def snapshot_for(store, version):
    snapshot = store.get("snapshot", version) if version else latest_snapshot(store)
    if version and not snapshot:
        raise HTTPException(404, "Stored data version not found")
    return snapshot


@router.get("")
def context(dataVersion: Optional[str] = Query(None, pattern=r"^[a-f0-9]{24}$"), tickers: Optional[str] = Query(None, max_length=1200)):
    store = EvidenceStore()
    selected = None
    if tickers is not None:
        selected = list(dict.fromkeys(t.strip().upper().replace(".", "-") for t in tickers.split(",") if t.strip()))
        if len(selected) > 100 or any(not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", t) for t in selected):
            raise HTTPException(422, "Use at most 100 valid stock tickers")
    return terminal.context(store, snapshot_for(store, dataVersion), selected)


@router.get("/ticker/{ticker}")
def ticker_detail(ticker: str, dataVersion: str = Query(..., pattern=r"^[a-f0-9]{24}$"), lookback: int = Query(252)):
    ticker = ticker.upper().replace(".", "-")
    if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", ticker) or lookback not in (126, 252, 756):
        raise HTTPException(422, "Invalid ticker or lookback; use 126, 252 or 756 sessions")
    store = EvidenceStore()
    return terminal.ticker_detail(store, snapshot_for(store, dataVersion), ticker, lookback)


@router.post("/fundamentals/{ticker}")
def refresh_fundamentals(ticker: str):
    ticker = ticker.upper().replace(".", "-")
    if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", ticker):
        raise HTTPException(422, "Invalid ticker")
    try:
        return terminal.refresh_fundamentals(EvidenceStore(), ticker)
    except Exception as exc:
        raise HTTPException(503, "Fundamental provider unavailable; no values were fabricated") from exc


@router.post("/studies")
def run_study(request: StudyRequest):
    store = EvidenceStore()
    try:
        return terminal.study(store, snapshot_for(store, request.dataVersion), request.ticker,
                              request.horizon, request.rule, request.threshold, request.costBps, request.window,
                              request.minGap, request.targetTicker.replace(".", "-") if request.targetTicker else None,
                              request.mode, request.excludedYears, request.parity, request.grouping)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/studies/{study_id}")
def get_study(study_id: str):
    result = EvidenceStore().get("terminal_study", study_id)
    if result is None:
        raise HTTPException(404, "Study not found")
    return result


@router.get("/market")
def market(dataVersion: str = Query(..., pattern=r"^[a-f0-9]{24}$"), tickers: Optional[str] = Query(None, max_length=1200), span: int = Query(20)):
    if span not in (5, 10, 20, 63):
        raise HTTPException(422, "Invalid span; use 5, 10, 20 or 63 sessions")
    store = EvidenceStore()
    try:
        return terminal_market.overview(store, snapshot_for(store, dataVersion), symbols(tickers) if tickers is not None else None, span)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/company/boards")
def company_boards(tickers: str = Query(..., max_length=1200), mode: Literal["quarter", "ttm"] = "quarter"):
    return terminal_company.boards(EvidenceStore(), symbols(tickers), mode)


@router.get("/company/{ticker}")
def company(ticker: str):
    return {"report": terminal_company.latest(EvidenceStore(), valid_symbol(ticker))}


@router.post("/company/{ticker}")
def company_refresh(ticker: str):
    return provider_refresh(terminal_company.refresh, ticker)


@router.get("/options/compare")
def options_compare(tickers: str = Query(..., max_length=50)):
    store = EvidenceStore()
    return {"rows": [{"ticker": ticker, **terminal_options.view(store, ticker)} for ticker in symbols(tickers, 4)], "synchronized": False,
            "reason": "Each capture retains its own timestamp; no common executable market instant is inferred"}


@router.get("/options/{ticker}")
def options(ticker: str, snapshotId: Optional[str] = Query(None, pattern=r"^[a-f0-9]{24}$"), side: Literal["call", "put"] = "put",
            dte: int = Query(30, ge=7, le=170), minIV: float = Query(50, ge=0, le=1000), minOI: int = Query(100, ge=0, le=10000000),
            maxSpread: float = Query(10, gt=0, le=200), fee: float = Query(1, ge=0, le=100), lens: Literal["credit", "debit"] = "credit"):
    try:
        return terminal_options.view(EvidenceStore(), valid_symbol(ticker), snapshotId, side, dte, minIV, minOI, maxSpread, fee, lens)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/options/{ticker}")
def options_refresh(ticker: str):
    return provider_refresh(terminal_options.refresh, ticker)


class WorkspaceList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=80)
    tickers: list[str] = Field(max_length=100)

    @field_validator("tickers")
    @classmethod
    def clean_symbols(cls, values):
        return list(dict.fromkeys(valid_symbol(v) for v in values))


class WorkspaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=0)
    lists: list[WorkspaceList] = Field(max_length=30)
    pins: list[Literal["market", "ticker", "history", "options", "disclosures", "journal"]] = Field(default_factory=list, max_length=6)

    @field_validator("lists")
    @classmethod
    def unique_ids(cls, values):
        if len({item.id for item in values}) != len(values):
            raise ValueError("List IDs must be unique")
        return values


@router.get("/workspace")
def workspace():
    return terminal_workspace.workspace(EvidenceStore())


@router.post("/workspace")
def save_workspace(request: WorkspaceRequest):
    try:
        return terminal_workspace.save_workspace(EvidenceStore(), request.revision, [item.model_dump() for item in request.lists], list(dict.fromkeys(request.pins)))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


class WorkspaceScan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataVersion: str = Field(pattern=r"^[a-f0-9]{24}$")
    tickers: list[str] = Field(min_length=1, max_length=100)
    rules: AlertRules = Field(default_factory=AlertRules)

    @field_validator("tickers")
    @classmethod
    def clean_symbols(cls, values):
        return list(dict.fromkeys(valid_symbol(v) for v in values))


@router.get("/events")
def events():
    return {"events": terminal_workspace.events(EvidenceStore()), "notificationsEnabled": False}


@router.post("/events/scan")
def events_scan(request: WorkspaceScan):
    store = EvidenceStore()
    return terminal_workspace.scan(store, snapshot_for(store, request.dataVersion), request.tickers, request.rules.model_dump())


class SeenRequest(BaseModel):
    ids: list[str] = Field(max_length=250)


@router.post("/events/seen")
def events_seen(request: SeenRequest):
    store = EvidenceStore()
    for event_id in set(request.ids):
        if store.get("terminal_alert", event_id):
            store.put("terminal_alert_seen", {"id": identity([event_id, "seen"]), "eventId": event_id, "createdAt": utc_now()})
    return {"events": terminal_workspace.events(store)}


class InsiderImport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    xml: str = Field(min_length=1, max_length=1000000)
    sourceUrl: str = Field(max_length=500)
    filedDate: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


@router.get("/insiders")
def insiders():
    return {"reports": EvidenceStore().list("terminal_form4", 100), "automaticFeed": False, "refreshSupported": True, "attempts": EvidenceStore().list("terminal_insider_refresh", 25),
            "dependency": "On-demand SEC collection with SEC_USER_AGENT; dated FMP fallback. No background feed or trade-intent inference."}


@router.post("/insiders/import")
def import_insiders(request: InsiderImport):
    try:
        return terminal_insiders.parse_and_store(EvidenceStore(), request.xml, request.sourceUrl, request.filedDate)
    except Exception as exc:
        raise HTTPException(422, "Invalid Form 4 XML, SEC source URL, or claimed filing date; import withheld") from exc


@router.post("/insiders/{ticker}/refresh")
def refresh_insiders(ticker: str):
    return provider_refresh(terminal_insiders.refresh, ticker)


@router.get("/macro")
def macro_evidence():
    rows = EvidenceStore().list("terminal_macro", 1)
    return {"report": rows[0] if rows else None}


@router.post("/macro")
def refresh_macro():
    return provider_refresh(lambda store, _: public_evidence.macro_refresh(store), "SPY")


@router.get("/activity/{ticker}")
def public_activity(ticker: str):
    return {"report": public_evidence.ticker_latest(EvidenceStore(), "terminal_short_volume", valid_symbol(ticker))}


@router.post("/activity/{ticker}")
def refresh_public_activity(ticker: str, session: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$")):
    return provider_refresh(lambda store, symbol: public_evidence.short_volume_refresh(store, symbol, session), ticker)


@router.get("/actions/{ticker}")
def public_actions(ticker: str):
    return {"report": public_evidence.ticker_latest(EvidenceStore(), "terminal_actions", valid_symbol(ticker))}


@router.post("/actions/{ticker}")
def refresh_public_actions(ticker: str):
    return provider_refresh(public_evidence.actions_refresh, ticker)
