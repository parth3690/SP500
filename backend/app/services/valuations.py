from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
from typing import Any, Optional

import pandas as pd

from .cache import VALUATION_CACHE, cache_get, cache_set
from .sp500 import normalize_yahoo_ticker


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None or pd.isna(v):
            return None
        out = float(v)
        if out <= 0:
            return None
        return round(out, 2)
    except (TypeError, ValueError):
        return None


def _fetch_one(ticker: str) -> dict[str, Any]:
    cached = cache_get(VALUATION_CACHE, ticker)
    if cached is not None:
        return cached

    trailing_pe = None
    forward_pe = None
    fetched = False
    try:
        import yfinance as yf

        info = yf.Ticker(normalize_yahoo_ticker(ticker)).info or {}
        fetched = bool(info)
        trailing_pe = _safe_float(info.get("trailingPE"))
        forward_pe = _safe_float(info.get("forwardPE"))
    except Exception:
        pass

    payload = {
        "trailingPE": trailing_pe,
        "forwardPE": forward_pe,
        "valuationSource": "Yahoo Finance" if fetched else None,
        "valuationAsOf": datetime.now(timezone.utc).isoformat() if fetched else None,
    }
    if fetched:
        cache_set(VALUATION_CACHE, ticker, payload)
    return payload


def _parse_screener_quotes(
    quotes: list[dict[str, Any]],
    requested_by_yahoo: dict[str, str],
    fetched_at: str,
) -> dict[str, dict[str, Any]]:
    """Map Yahoo screener rows back to the app's display tickers exactly."""
    out: dict[str, dict[str, Any]] = {}
    for quote in quotes:
        symbol = str(quote.get("symbol") or "").strip().upper()
        ticker = requested_by_yahoo.get(symbol)
        if ticker is None:
            continue
        out[ticker] = {
            "trailingPE": _safe_float(quote.get("trailingPE")),
            "forwardPE": _safe_float(quote.get("forwardPE")),
            "valuationSource": "Yahoo Finance Screener",
            "valuationAsOf": fetched_at,
        }
    return out


def _fetch_bulk_screener(tickers: list[str]) -> tuple[dict[str, dict[str, Any]], bool]:
    """Fetch S&P-scale valuation fields in bounded Yahoo screener pages."""
    import yfinance as yf

    requested_by_yahoo = {normalize_yahoo_ticker(ticker).upper(): ticker for ticker in tickers}
    remaining = set(requested_by_yahoo)
    fetched_at = datetime.now(timezone.utc).isoformat()
    out: dict[str, dict[str, Any]] = {}
    page_size = 250
    max_pages = max(1, min(12, int(os.getenv("YAHOO_VALUATION_MAX_PAGES", "9"))))
    query = yf.EquityQuery(
        "and",
        [
            yf.EquityQuery("eq", ["region", "us"]),
            yf.EquityQuery("is-in", ["exchange", "NMS", "NYQ"]),
            yf.EquityQuery("gt", ["intradaymarketcap", 2_000_000_000]),
        ],
    )

    try:
        for page in range(max_pages):
            response = yf.screen(
                query,
                offset=page * page_size,
                size=page_size,
                sortField="intradaymarketcap",
                sortAsc=False,
            )
            quotes = response.get("quotes") if isinstance(response, dict) else None
            if not isinstance(quotes, list) or not quotes:
                return out, False
            parsed = _parse_screener_quotes(
                [row for row in quotes if isinstance(row, dict)],
                requested_by_yahoo,
                fetched_at,
            )
            out.update(parsed)
            remaining.difference_update(normalize_yahoo_ticker(ticker).upper() for ticker in parsed)
            if not remaining:
                return out, True
            total = response.get("total")
            if isinstance(total, int) and (page + 1) * page_size >= total:
                return out, True
    except Exception:
        return out, False
    return out, False


def fetch_pe_metrics(tickers: list[str], *, max_workers: int = 8) -> dict[str, dict[str, Any]]:
    unique = list(dict.fromkeys([t.strip().upper() for t in tickers if t and t.strip()]))
    if not unique:
        return {}

    out: dict[str, dict[str, Any]] = {}
    missing = [t for t in unique if cache_get(VALUATION_CACHE, t) is None]

    for ticker in unique:
        cached = cache_get(VALUATION_CACHE, ticker)
        if cached is not None:
            out[ticker] = cached

    if len(missing) > 20:
        fetched, complete = _fetch_bulk_screener(missing)
        out.update(fetched)
        for ticker, payload in fetched.items():
            cache_set(VALUATION_CACHE, ticker, payload)

        unmatched = [ticker for ticker in missing if ticker not in fetched]
        if complete and 0 < len(unmatched) <= 20:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(unmatched))) as pool:
                futures = {pool.submit(_fetch_one, ticker): ticker for ticker in unmatched}
                for future in as_completed(futures):
                    ticker = futures[future]
                    payload = future.result()
                    fetched[ticker] = payload
                    out[ticker] = payload

        # A completed universe scan also establishes that unmatched tickers do
        # not currently have meaningful P/E values. Cache that honest absence
        # so every dashboard refresh does not repeat the same provider work.
        if complete:
            fetched_at = datetime.now(timezone.utc).isoformat()
            for ticker in missing:
                if fetched.get(ticker, {}).get("valuationSource") is not None:
                    continue
                payload = {
                    "trailingPE": None,
                    "forwardPE": None,
                    "valuationSource": "Yahoo Finance Screener",
                    "valuationAsOf": fetched_at,
                }
                cache_set(VALUATION_CACHE, ticker, payload)
                out[ticker] = payload
    elif missing:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(missing))) as pool:
            futures = {pool.submit(_fetch_one, ticker): ticker for ticker in missing}
            for future in as_completed(futures):
                ticker = futures[future]
                out[ticker] = future.result()

    return out


def attach_pe_metrics(rows: list[dict[str, Any]], metrics: dict[str, dict[str, Any]]) -> None:
    for row in rows:
        ticker = str(row.get("ticker", "")).upper()
        vals = metrics.get(ticker) or {}
        row["trailingPE"] = vals.get("trailingPE")
        row["forwardPE"] = vals.get("forwardPE")
        row["valuationSource"] = vals.get("valuationSource")
        row["valuationAsOf"] = vals.get("valuationAsOf")
