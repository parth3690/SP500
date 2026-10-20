from __future__ import annotations

from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .services.sp500 import normalize_user_ticker, normalize_yahoo_ticker
from .services.watchlist_alerts import scan_alerts


class FibRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    lookback: Literal[63, 126, 252] = 126
    levels: list[Literal[23.6, 38.2, 50.0, 61.8, 78.6]] = Field(default_factory=lambda: [38.2, 50.0, 61.8], min_length=1, max_length=5)
    tolerancePct: float = Field(default=1.0, ge=0.1, le=10, allow_inf_nan=False)
    mode: Literal["near", "cross_above", "cross_below"] = "near"


class MacdRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    direction: Literal["both", "bullish", "bearish"] = "both"
    recentSessions: int = Field(default=5, ge=1, le=20)


class RatioRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    operator: Literal["below", "above"] = "below"
    threshold: float = Field(default=25, gt=0, le=10000, allow_inf_nan=False)


class AlertRules(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fibonacci: FibRule = Field(default_factory=FibRule)
    macd: MacdRule = Field(default_factory=MacdRule)
    pe: RatioRule = Field(default_factory=RatioRule)
    ps: RatioRule = Field(default_factory=lambda: RatioRule(threshold=5))


class AlertScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tickers: list[str] = Field(min_length=1, max_length=100)
    rules: AlertRules = Field(default_factory=AlertRules)
    refresh: bool = False

    @field_validator("tickers")
    @classmethod
    def valid_tickers(cls, values: list[str]) -> list[str]:
        normalized = [normalize_user_ticker(t) for t in values]
        if not all(normalized):
            raise ValueError("Invalid ticker; use letters, numbers, dots or hyphens")
        return list(dict.fromkeys(normalize_yahoo_ticker(t) for t in normalized))


router = APIRouter(prefix="/api/watchlist-alerts", tags=["Watchlist alerts"])
_SCAN_LOCK = Lock()


@router.post("/scan")
def scan(request: AlertScanRequest):
    # Bound provider traffic across tabs; each scan already batches its symbols.
    if not _SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "An alert scan is already running. Try again when it finishes.")
    try:
        return scan_alerts(request.tickers, request.rules.model_dump(), refresh=request.refresh)
    finally:
        _SCAN_LOCK.release()
