from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from .services.fund_catalog import find_fund
from .services.fund_filings import FUND_LOCKS, MAX_DOCUMENT_BYTES, fund_catalog, fund_detail, refresh_fund, import_filing

router = APIRouter(prefix="/api/funds", tags=["Fund filings"])


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accession: Optional[str] = Field(default=None, pattern=r"^\d{10}-\d{2}-\d{6}$")


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=50, max_length=MAX_DOCUMENT_BYTES)


def manager(cik: str):
    try:
        return find_fund(cik)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("")
def catalog():
    return fund_catalog()


@router.get("/{cik}")
def detail(cik: str, accession: Optional[str] = Query(None, pattern=r"^\d{10}-\d{2}-\d{6}$")):
    manager(cik)
    try:
        return fund_detail(cik, accession)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


def write(cik: str, action):
    fund = manager(cik)
    lock = FUND_LOCKS[fund["cik"]]
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "This manager is already loading. Try again when it finishes.")
    try:
        return action()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        lock.release()


@router.post("/{cik}/refresh")
def refresh(cik: str, request: RefreshRequest):
    return write(cik, lambda: refresh_fund(cik, request.accession))


@router.post("/{cik}/import")
def import_report(cik: str, request: ImportRequest):
    return write(cik, lambda: import_filing(cik, request.content))
