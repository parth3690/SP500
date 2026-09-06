from __future__ import annotations

import math
import os
import re
from io import StringIO
from typing import Iterable

import httpx
import pandas as pd

from ..models import Constituent
from .cache import CONSTITUENTS_CACHE, cache_get, cache_set

WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_USER_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.-]{0,19}$")


def normalize_yahoo_ticker(ticker: str) -> str:
    # Wikipedia uses dots for some share classes (e.g., BRK.B). Yahoo uses dashes.
    return ticker.strip().upper().replace(".", "-")


def normalize_user_ticker(ticker: str) -> str:
    """Return a clean display ticker, or an empty string for invalid input."""
    display = str(ticker or "").strip().upper()
    return display if _USER_TICKER_RE.fullmatch(display) else ""


def _find_constituents_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    for table in tables:
        cols = {str(c).strip() for c in table.columns}
        if {"Symbol", "Security"}.issubset(cols) and any("GICS" in c for c in cols):
            return table
    raise ValueError("Unable to locate S&P 500 constituents table on Wikipedia page.")


def fetch_sp500_constituents() -> list[Constituent]:
    resp = httpx.get(
        WIKIPEDIA_SP500_URL,
        timeout=httpx.Timeout(15.0),
        headers={"User-Agent": "sp500-movers-analyzer/1.0"},
        follow_redirects=True,
    )
    resp.raise_for_status()

    tables = pd.read_html(StringIO(resp.text))
    df = _find_constituents_table(tables)

    df = df.rename(
        columns={
            "Symbol": "ticker",
            "Security": "companyName",
            "GICS Sector": "sector",
            "GICS Sub-Industry": "subIndustry",
        }
    )
    required = ["ticker", "companyName", "sector"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing expected column '{col}' from constituents table.")

    constituents: list[Constituent] = []
    for row in df.to_dict(orient="records"):
        ticker = str(row["ticker"]).strip().upper()
        if not ticker:
            continue
        sub = row.get("subIndustry")
        constituents.append(
            Constituent(
                ticker=ticker,
                yahooTicker=normalize_yahoo_ticker(ticker),
                companyName=str(row.get("companyName", "")).strip(),
                sector=str(row.get("sector", "")).strip(),
                subIndustry=None if sub is None or pd.isna(sub) else str(sub).strip(),
            )
        )

    # De-duplicate by Wikipedia ticker while keeping stable order.
    seen: set[str] = set()
    out: list[Constituent] = []
    for c in constituents:
        if c.ticker in seen:
            continue
        seen.add(c.ticker)
        out.append(c)

    return out


def get_sp500_constituents_cached(*, refresh: bool = False) -> list[Constituent]:
    key = "sp500_constituents"
    if not refresh:
        cached = cache_get(CONSTITUENTS_CACHE, key)
        if cached is not None:
            return cached

    constituents = fetch_sp500_constituents()
    cache_set(CONSTITUENTS_CACHE, key, constituents)
    return constituents


def get_yahoo_tickers(constituents: Iterable[Constituent]) -> list[str]:
    return [c.yahooTicker for c in constituents]


def fetch_nyse_smid_constituents(
    *,
    min_market_cap: float = 100e6,
    max_market_cap: float = 2e9,
    min_price: float = 2.0,
    min_dollar_volume: float = 1e6,
) -> list[Constituent]:
    """
    Fetch liquid NYSE-listed common stocks with market cap between $100M and $2B.
    
    Filters:
    - Exchange: NYSE (not Nasdaq, not AMEX)
    - Market cap: $100M <= cap <= $2B
    - Price: >= $2.00 (liquidity filter)
    - Reported average/current dollar volume: >= $1M
    - Excludes: ETFs, funds, ADRs, preferreds, warrants
    
    Uses FMP if API key is set, otherwise returns empty with warning.
    """
    api_key = os.getenv("FMP_API_KEY", "").strip()
    if api_key:
        return _fetch_nyse_smid_from_fmp(
            min_market_cap, max_market_cap, min_price, min_dollar_volume
        )
    return []


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_nyse_smid_rows(
    data: object,
    *,
    min_market_cap: float,
    max_market_cap: float,
    min_price: float,
    min_dollar_volume: float,
) -> list[Constituent]:
    """Validate FMP screener rows before admitting them to the trading universe."""
    if not isinstance(data, list):
        return []

    constituents: list[Constituent] = []
    seen: set[str] = set()
    for row in data:
        if not isinstance(row, dict):
            continue

        ticker = normalize_user_ticker(str(row.get("symbol") or ""))
        if not ticker or ticker in seen:
            continue

        exchange = str(row.get("exchangeShortName") or row.get("exchange") or "").strip().upper()
        if exchange not in {"NYSE", "NEW YORK STOCK EXCHANGE"}:
            continue

        market_cap = _finite_number(row.get("marketCap"))
        price = _finite_number(row.get("price"))
        volume = _finite_number(
            row.get("avgVolume")
            or row.get("averageVolume")
            or row.get("volume")
        )
        if market_cap is None or not (min_market_cap <= market_cap <= max_market_cap):
            continue
        if price is None or price < min_price:
            continue
        if volume is None or volume <= 0 or price * volume < min_dollar_volume:
            continue
        if row.get("isEtf") is True or row.get("isFund") is True:
            continue
        if row.get("isActivelyTrading") is False:
            continue
        if any(marker in ticker for marker in ("-P", ".P", "-W", ".W")):
            continue

        company_name = str(row.get("companyName") or row.get("name") or ticker).strip()
        name_lower = company_name.lower()
        if any(
            keyword in name_lower
            for keyword in ("etf", " fund", " adr", "depositary", "preferred", "warrant")
        ):
            continue

        sector = str(row.get("sector") or "Unknown").strip() or "Unknown"
        if sector.lower() in {"fund", "etf"}:
            continue
        industry = str(row.get("industry") or "").strip()
        constituents.append(
            Constituent(
                ticker=ticker,
                yahooTicker=normalize_yahoo_ticker(ticker),
                companyName=company_name,
                sector=sector,
                subIndustry=industry or None,
            )
        )
        seen.add(ticker)
    return constituents


def _fetch_nyse_smid_from_fmp(
    min_market_cap: float,
    max_market_cap: float,
    min_price: float,
    min_dollar_volume: float,
) -> list[Constituent]:
    """Fetch NYSE SMID stocks using FMP stock screener."""
    api_key = os.getenv("FMP_API_KEY", "").strip()
    base = os.getenv("FMP_API_BASE", "https://financialmodelingprep.com/stable").rstrip("/")
    
    try:
        # FMP stock screener endpoint
        resp = httpx.get(
            f"{base}/stock-screener",
            params={
                "exchange": "NYSE",
                "limit": 5000,
                "apikey": api_key,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[NYSE SMID] FMP stock screener failed: {e}")
        return []
    
    constituents = _parse_nyse_smid_rows(
        data,
        min_market_cap=min_market_cap,
        max_market_cap=max_market_cap,
        min_price=min_price,
        min_dollar_volume=min_dollar_volume,
    )
    print(f"[NYSE SMID] Found {len(constituents)} liquid common stocks after validation")
    return constituents


def get_nyse_smid_constituents_cached(*, refresh: bool = False) -> list[Constituent]:
    """Get cached NYSE SMID constituents ($100M-$2B market cap)."""
    key = "nyse_smid_constituents"
    if not refresh:
        cached = cache_get(CONSTITUENTS_CACHE, key)
        if cached is not None:
            return cached
    
    constituents = fetch_nyse_smid_constituents()
    if constituents:
        cache_set(CONSTITUENTS_CACHE, key, constituents)
    return constituents
