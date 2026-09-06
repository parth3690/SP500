from __future__ import annotations

import os
import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.models import Constituent
from app.services.nyse_smid_agent import run_nyse_smid_agent
from app.services.sp500 import _parse_nyse_smid_rows, fetch_nyse_smid_constituents


def _constituent(ticker: str, sector: str = "Information Technology") -> Constituent:
    return Constituent(
        ticker=ticker,
        companyName=f"{ticker} Corporation",
        yahooTicker=ticker,
        sector=sector,
    )


def _prices(*tickers: str, rows: int = 300) -> pd.DataFrame:
    index = pd.bdate_range(end=date.today(), periods=rows)
    values = {"SPY": np.linspace(100.0, 120.0, rows)}
    for position, ticker in enumerate(tickers, start=1):
        values[ticker] = np.linspace(40.0 + position, 70.0 + position, rows)
    frame = pd.DataFrame(values, index=index)
    frame.attrs["priceAsOf"] = index[-1].date().isoformat()
    return frame


def _scanner_payload() -> dict:
    return {
        "asOf": "2026-09-04T12:00:00+00:00",
        "marketRegime": {
            "state": "neutral",
            "spyTrend": "neutral",
            "spyDrawdownPct": 0.0,
            "effectiveState": "neutral",
            "riskMode": "balanced",
        },
        "candidates": [],
        "convexityAlerts": [],
        "meta": {
            "status": "no_candidates",
            "total": 1,
            "eligible": 1,
            "computed": 1,
            "returned": 0,
        },
    }


class NyseSmidUniverseTests(unittest.TestCase):
    def test_parser_enforces_exchange_cap_liquidity_and_security_type(self) -> None:
        rows = [
            {
                "symbol": "GOOD",
                "companyName": "Good Corporation",
                "exchangeShortName": "NYSE",
                "marketCap": 500e6,
                "price": 10.0,
                "avgVolume": 200_000,
                "sector": "Industrials",
            },
            {
                "symbol": "REIT",
                "companyName": "Valid Realty Trust",
                "exchangeShortName": "NYSE",
                "marketCap": 700e6,
                "price": 20.0,
                "avgVolume": 100_000,
                "sector": "Real Estate",
            },
            {
                "symbol": "ILLIQUID",
                "companyName": "Illiquid Corporation",
                "exchangeShortName": "NYSE",
                "marketCap": 500e6,
                "price": 5.0,
                "avgVolume": 10_000,
                "sector": "Industrials",
            },
            {
                "symbol": "BIG",
                "companyName": "Big Corporation",
                "exchangeShortName": "NYSE",
                "marketCap": 5e9,
                "price": 50.0,
                "avgVolume": 1_000_000,
                "sector": "Industrials",
            },
            {
                "symbol": "OTC",
                "companyName": "Wrong Exchange",
                "exchangeShortName": "NASDAQ",
                "marketCap": 500e6,
                "price": 10.0,
                "avgVolume": 200_000,
                "sector": "Industrials",
            },
            {
                "symbol": "FUND",
                "companyName": "Example Fund",
                "exchangeShortName": "NYSE",
                "marketCap": 500e6,
                "price": 10.0,
                "avgVolume": 200_000,
                "sector": "Fund",
                "isFund": True,
            },
            {
                "symbol": "ADR",
                "companyName": "Example ADR",
                "exchangeShortName": "NYSE",
                "marketCap": 500e6,
                "price": 10.0,
                "avgVolume": 200_000,
                "sector": "Industrials",
            },
        ]

        parsed = _parse_nyse_smid_rows(
            rows,
            min_market_cap=100e6,
            max_market_cap=2e9,
            min_price=2.0,
            min_dollar_volume=1e6,
        )

        self.assertEqual({row.ticker for row in parsed}, {"GOOD", "REIT"})

    def test_missing_fmp_key_returns_no_fake_universe(self) -> None:
        with patch.dict(os.environ, {"FMP_API_KEY": ""}):
            self.assertEqual(fetch_nyse_smid_constituents(), [])


class NyseSmidAgentTests(unittest.TestCase):
    def test_agent_delegates_to_shared_institutional_scanner(self) -> None:
        constituent = _constituent("TEST")
        prices = _prices("TEST")
        with (
            patch(
                "app.services.nyse_smid_agent.get_nyse_smid_constituents_cached",
                return_value=[constituent],
            ),
            patch("app.services.nyse_smid_agent.cache_get", return_value=None),
            patch("app.services.nyse_smid_agent.cache_set"),
            patch("app.services.nyse_smid_agent.fetch_close_prices", return_value=prices),
            patch(
                "app.services.nyse_smid_agent.scan_institutional_grade",
                return_value=_scanner_payload(),
            ) as scanner,
        ):
            result = run_nyse_smid_agent(tickers=["TEST"])

        scanner.assert_called_once()
        self.assertEqual(scanner.call_args.args[0], [constituent])
        self.assertEqual(result["meta"]["universeType"], "nyse_smid")
        self.assertEqual(result["meta"]["coveragePct"], 100.0)

    def test_price_cache_key_isolated_by_requested_tickers(self) -> None:
        constituents = [_constituent("AAA"), _constituent("BBB")]

        def fetched(tickers: list[str], *_args) -> pd.DataFrame:
            requested_stocks = [ticker for ticker in tickers if ticker in {"AAA", "BBB"}]
            return _prices(*requested_stocks)

        with (
            patch(
                "app.services.nyse_smid_agent.get_nyse_smid_constituents_cached",
                return_value=constituents,
            ),
            patch("app.services.nyse_smid_agent.cache_get", return_value=None),
            patch("app.services.nyse_smid_agent.cache_set") as cache_set,
            patch("app.services.nyse_smid_agent.fetch_close_prices", side_effect=fetched),
            patch(
                "app.services.nyse_smid_agent.scan_institutional_grade",
                return_value=_scanner_payload(),
            ),
        ):
            run_nyse_smid_agent(tickers=["AAA"])
            run_nyse_smid_agent(tickers=["BBB"])

        cache_keys = [call.args[1] for call in cache_set.call_args_list]
        self.assertEqual(len(cache_keys), 2)
        self.assertNotEqual(cache_keys[0], cache_keys[1])
        self.assertIn("AAA", cache_keys[0][1])
        self.assertIn("BBB", cache_keys[1][1])

    def test_partial_price_history_is_withheld(self) -> None:
        constituents = [_constituent("AAA"), _constituent("BBB")]
        prices = _prices("AAA")
        with (
            patch(
                "app.services.nyse_smid_agent.get_nyse_smid_constituents_cached",
                return_value=constituents,
            ),
            patch("app.services.nyse_smid_agent.cache_get", return_value=None),
            patch("app.services.nyse_smid_agent.cache_set"),
            patch("app.services.nyse_smid_agent.fetch_close_prices", return_value=prices),
            patch("app.services.nyse_smid_agent.scan_institutional_grade") as scanner,
        ):
            result = run_nyse_smid_agent()

        scanner.assert_not_called()
        self.assertEqual(result["meta"]["status"], "error")
        self.assertEqual(result["meta"]["coveragePct"], 50.0)
        self.assertIn("partial scan was withheld", result["meta"]["error"])

    def test_invalid_or_out_of_universe_tickers_abstain(self) -> None:
        with patch(
            "app.services.nyse_smid_agent.get_nyse_smid_constituents_cached",
            return_value=[_constituent("AAA")],
        ):
            invalid = run_nyse_smid_agent(tickers=["not valid!"])
            absent = run_nyse_smid_agent(tickers=["BBB"])

        self.assertEqual(invalid["meta"]["status"], "error")
        self.assertEqual(absent["meta"]["status"], "error")


if __name__ == "__main__":
    unittest.main()
