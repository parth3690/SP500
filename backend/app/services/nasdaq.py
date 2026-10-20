from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
from threading import Lock

import httpx
import pandas as pd
from ..models import Constituent
from .cache import CONSTITUENTS_CACHE, cache_get, cache_set
from .sp500 import normalize_user_ticker, normalize_yahoo_ticker

NASDAQ_MEMBERS_URL = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
_LOCK = Lock()


def parse_nasdaq_members(tables: list[pd.DataFrame]) -> list[Constituent]:
    for frame in tables:
        columns = {str(column).split("[")[0].strip(): column for column in frame.columns}
        if not {"Ticker", "Company"}.issubset(columns):
            continue
        industry = columns.get("ICB Industry")
        if industry is None:
            continue
        members = []
        seen = set()
        for row in frame.to_dict(orient="records"):
            ticker = normalize_user_ticker(str(row[columns["Ticker"]]).split("[")[0])
            name, sector = row[columns["Company"]], row[industry]
            if not ticker or pd.isna(row[columns["Ticker"]]) or pd.isna(name) or pd.isna(sector) or not str(name).strip() or not str(sector).strip():
                raise ValueError("Nasdaq-100 constituent row is incomplete")
            symbol = normalize_yahoo_ticker(ticker)
            if symbol in seen:
                raise ValueError("Duplicate Nasdaq-100 constituent")
            seen.add(symbol)
            members.append(Constituent(ticker=ticker, yahooTicker=symbol, companyName=str(name), sector=str(sector)))
        # Multiple share classes and temporary corporate-action additions are allowed.
        if not 100 <= len(members) <= 110:
            raise ValueError("Nasdaq-100 membership is incomplete or has an unexpected size")
        return members
    raise ValueError("Nasdaq-100 constituent table not found")


def get_nasdaq100_constituents_cached(*, refresh: bool = False) -> list[Constituent]:
    with _LOCK:
        snapshot = None if refresh else cache_get(CONSTITUENTS_CACHE, "nasdaq100_snapshot")
        if snapshot is None:
            response = httpx.get(NASDAQ_MEMBERS_URL, timeout=15, follow_redirects=True,
                                 headers={"User-Agent": "alpha-market-research/1.0"})
            response.raise_for_status()
            members = parse_nasdaq_members(pd.read_html(StringIO(response.text)))
            snapshot = {"members": members, "retrievedAt": datetime.now(timezone.utc).isoformat()}
            cache_set(CONSTITUENTS_CACHE, "nasdaq100_snapshot", snapshot)
        return snapshot["members"]
