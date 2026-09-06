"""
NYSE SMID Agent - Institutional scanner for small-mid cap NYSE stocks.

Reuses the existing S&P 500 data pipeline (constituents, prices, FMP, alpha engine)
to scan individual stocks in the NYSE $100M-$2B universe.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from .alpha import alpha_universe_tickers
from .cache import INSTITUTIONAL_SCANNER_CACHE, cache_get, cache_set
from .institutional_scanner import (
    INSTITUTIONAL_SCANNER_VERSION,
    scan_institutional_grade,
)
from .prices import fetch_close_prices, price_history_coverage
from .sp500 import get_nyse_smid_constituents_cached, normalize_user_ticker


def run_nyse_smid_agent(
    tickers: list[str] | None = None,
    *,
    limit: int = 20,
    min_score: float = 65.0,
    risk_mode: str = "balanced",
    regime: str = "auto",
    refresh: bool = False,
) -> dict[str, Any]:
    """
    Run institutional scanner on NYSE $100M-$2B universe.
    
    Reuses the existing S&P 500 data stack:
    - Constituents from FMP (NYSE listings + market cap filter)
    - Prices from fetch_close_prices (shared Yahoo/FMP pipeline)
    - Alpha engine (compute_alpha_candidates)
    - Institutional gate (backtest + simulation + confidence)
    
    Parameters
    ----------
    tickers: Optional list of specific tickers to scan within the universe.
             If None, scans the entire NYSE SMID universe.
    limit: Maximum number of candidates to return
    min_score: Minimum alpha score threshold
    risk_mode: "balanced" | "aggressive" | "defensive"
    regime: "auto" | "risk_on" | "neutral" | "risk_off"
    refresh: Force refresh of cached data
    
    Returns
    -------
    dict with candidates, convexityAlerts, marketRegime, and meta
    """
    warnings: list[str] = []
    end_date = date.today()
    start_date = end_date - timedelta(days=760)

    # Load NYSE SMID constituents (uses FMP via existing helpers)
    try:
        all_constituents = get_nyse_smid_constituents_cached(refresh=refresh)
    except Exception as exc:
        return _empty_response(
            error="NYSE SMID universe could not be loaded. FMP_API_KEY may be required.",
            warnings=[str(exc)],
        )

    if not all_constituents:
        return _empty_response(
            error="NYSE SMID universe is empty. FMP_API_KEY required for NYSE listings.",
            warnings=["Set FMP_API_KEY in environment to enable NYSE SMID scanning."],
        )

    # Filter to specific tickers if provided
    if tickers:
        clean_tickers = [ticker for raw in tickers if (ticker := normalize_user_ticker(raw))]
        clean_tickers = list(dict.fromkeys(clean_tickers))
        
        if not clean_tickers:
            return _empty_response(
                error="No valid tickers provided.",
                warnings=["Provide valid NYSE ticker symbols."],
            )
        
        # Filter constituents to requested tickers
        ticker_set = set(clean_tickers)
        constituents_list = [c for c in all_constituents if c.ticker in ticker_set]
        
        if not constituents_list:
            return _empty_response(
                error="None of the provided tickers are in the NYSE SMID universe ($100M-$2B).",
                warnings=[f"Requested: {', '.join(clean_tickers)}"],
            )
    else:
        constituents_list = all_constituents

    # Fetch prices (reuses existing fetch_close_prices from S&P 500 stack)
    price_tickers = alpha_universe_tickers(constituents_list)
    price_cache_key = (
        "nyse_smid_prices",
        tuple(price_tickers),
        start_date.isoformat(),
        end_date.isoformat(),
    )
    close_prices = None if refresh else cache_get(INSTITUTIONAL_SCANNER_CACHE, price_cache_key)
    
    if close_prices is None:
        try:
            close_prices = fetch_close_prices(price_tickers, start_date, end_date)
        except Exception as exc:
            return _empty_response(
                error="Price data fetch failed.",
                warnings=[str(exc)],
            )
        
        coverage = price_history_coverage(
            close_prices,
            [constituent.yahooTicker for constituent in constituents_list],
            min_rows=260,
        )
        if not close_prices.empty and coverage["coveragePct"] >= 80.0:
            cache_set(INSTITUTIONAL_SCANNER_CACHE, price_cache_key, close_prices)

    if close_prices.empty or "SPY" not in close_prices.columns:
        return _empty_response(
            error="Price data unavailable or SPY benchmark missing.",
            warnings=["Cannot run institutional scanner without price history."],
        )

    coverage = price_history_coverage(
        close_prices,
        [constituent.yahooTicker for constituent in constituents_list],
        min_rows=260,
    )
    if coverage["coveragePct"] < 80.0:
        return _empty_response(
            error=(
                f"Only {coverage['coveragePct']}% of requested NYSE SMID stocks have "
                "enough history; the partial scan was withheld."
            ),
            warnings=warnings,
            meta=coverage,
        )

    try:
        payload = scan_institutional_grade(
            constituents_list,
            close_prices,
            limit=limit,
            min_score=min_score,
            risk_mode=risk_mode,
            regime_override=regime,
        )
    except Exception as exc:
        return _empty_response(
            error="Institutional scan failed.",
            warnings=[*warnings, str(exc)],
            meta=coverage,
        )

    payload["meta"] = {
        **payload.get("meta", {}),
        **coverage,
        "universe": "NYSE SMID ($100M-$2B)",
        "universeType": "nyse_smid",
        "warnings": [*payload.get("meta", {}).get("warnings", []), *warnings],
    }
    return payload


def _empty_response(
    *,
    error: str,
    warnings: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return empty response with error/warnings."""
    return {
        "asOf": datetime.now(timezone.utc).isoformat(),
        "marketRegime": {
            "state": "unknown",
            "spyTrend": "unknown",
            "spyDrawdownPct": None,
            "effectiveState": "unknown",
            "riskMode": "balanced",
        },
        "candidates": [],
        "convexityAlerts": [],
        "meta": {
            "universe": "NYSE SMID ($100M-$2B)",
            "universeType": "nyse_smid",
            "status": "error",
            "error": error,
            "warnings": warnings or [],
            "scannerVersion": INSTITUTIONAL_SCANNER_VERSION,
            "total": 0,
            "eligible": 0,
            "computed": 0,
            "returned": 0,
            **(meta or {}),
        },
    }
