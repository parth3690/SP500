from datetime import date, timedelta
import csv
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app.main as main
from app.models import Constituent
from app.services import nasdaq
from app.services.cache import clear_all_caches, price_cache_get, price_cache_set


def members(symbols, sector="Technology"):
    return [Constituent(ticker=symbol, yahooTicker=symbol, companyName=f"Synthetic {symbol}", sector=sector)
            for symbol in symbols]


class NasdaqMembershipTests(unittest.TestCase):
    def setUp(self):
        clear_all_caches()
        self.table = pd.DataFrame({"Ticker": [f"T{i}" for i in range(101)],
            "Company": [f"Company {i}" for i in range(101)], "ICB Industry[1]": ["Technology"] * 101})

    def test_parser_preserves_share_classes_and_industry(self):
        self.table.loc[0, "Ticker"] = "CLASS.B"
        result = nasdaq.parse_nasdaq_members([pd.DataFrame({"Noise": [1]}), self.table])
        self.assertEqual(len(result), 101)
        self.assertEqual(result[0].yahooTicker, "CLASS-B")
        self.assertEqual(result[0].sector, "Technology")

    def test_rejects_incomplete_or_unexpected_membership(self):
        for frame in [self.table.iloc[:99], pd.concat([self.table, self.table.iloc[:10]], ignore_index=True), pd.DataFrame({"Ticker": ["AAPL"]})]:
            with self.subTest(rows=len(frame)), self.assertRaises(ValueError):
                nasdaq.parse_nasdaq_members([frame])

    def test_rejects_duplicates_invalid_and_missing_fields(self):
        for column, value in [("Ticker", "T1"), ("Ticker", None), ("Ticker", "bad symbol!"),
                              ("Company", ""), ("ICB Industry[1]", np.nan)]:
            frame = self.table.copy()
            frame.loc[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                nasdaq.parse_nasdaq_members([frame])

    def test_membership_cache_and_force_refresh_do_not_fabricate_fallback(self):
        with patch.object(nasdaq.httpx, "get") as get, patch.object(nasdaq.pd, "read_html", return_value=[self.table]):
            get.return_value.text = "fixture"
            initial = nasdaq.get_nasdaq100_constituents_cached()
            self.assertIs(nasdaq.get_nasdaq100_constituents_cached(), initial)
            self.assertEqual(get.call_count, 1)
            nasdaq.get_nasdaq100_constituents_cached(refresh=True)
            self.assertEqual(get.call_count, 2)
            get.side_effect = RuntimeError("Provider unavailable")
            with self.assertRaises(RuntimeError):
                nasdaq.get_nasdaq100_constituents_cached(refresh=True)


class MarketEndpointTests(unittest.TestCase):
    def setUp(self):
        clear_all_caches()
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)
        index = pd.bdate_range(date.today() - timedelta(days=8 * 366), date.today())
        self.prices = pd.DataFrame({symbol: 100 * np.exp(np.arange(len(index)) * slope)
            for symbol, slope in [("AAPL", .0006), ("MSFT", -.0002), ("NVDA", .0003)]}, index=index)
        for name, value in [("get_sp500_constituents_cached", members(["AAPL", "MSFT"], "Information Technology")),
                            ("get_nasdaq100_constituents_cached", members(["MSFT", "NVDA"])),
                            ("fetch_pe_metrics", {})]:
            mock = patch.object(main, name, return_value=value)
            self.addCleanup(mock.stop)
            setattr(self, name, mock.start())
        mock = patch.object(main, "fetch_close_prices", side_effect=lambda symbols, start, end:
            self.prices.loc[str(start - timedelta(days=7)):str(end), [symbol for symbol in symbols if symbol in self.prices]])
        self.addCleanup(mock.stop)
        self.fetch = mock.start()

    def test_movers_switching_universes_never_reuses_wrong_rows(self):
        versions = set()
        for scope, expected in [({"market": "sp500"}, {"AAPL", "MSFT"}),
                                ({"market": "nasdaq100"}, {"MSFT", "NVDA"}),
                                ({"market": "custom", "tickers": "NVDA"}, {"NVDA"}),
                                ({"market": "sp500"}, {"AAPL", "MSFT"})]:
            response = self.client.get("/api/movers", params={**scope, "includeAll": "true"})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual({row["ticker"] for row in result["all"]}, expected)
            self.assertEqual(result["meta"]["market"], scope["market"])
            versions.add(result["meta"]["universeVersion"])
        self.assertEqual(len(versions), 3)
        self.assertEqual(self.fetch.call_count, 3)

    def test_all_technical_scans_respect_universe_and_cache_identity(self):
        for endpoint in ["crossovers", "weekly-ma-watch", "rsi-oversold", "rsi-overbought", "rsi-daily-oversold", "rsi-daily-overbought"]:
            for scope, expected in [({"market": "sp500"}, {"AAPL", "MSFT"}),
                                    ({"market": "nasdaq100"}, {"MSFT", "NVDA"}),
                                    ({"market": "custom", "tickers": "NVDA"}, {"NVDA"})]:
                with self.subTest(endpoint=endpoint, scope=scope):
                    response = self.client.get(f"/api/{endpoint}", params=scope)
                    self.assertEqual(response.status_code, 200, response.text)
                    payload = response.json()
                    self.assertEqual(payload["meta"]["total"], len(expected))
                    self.assertEqual(payload["meta"]["market"], scope["market"])
                    rows = payload.get("stocks", payload.get("nearGoldenCross", []) + payload.get("nearDeathCross", []))
                    self.assertLessEqual({row["ticker"] for row in rows}, expected)

    def test_csv_exports_only_selected_universe(self):
        response = self.client.get("/api/movers.csv", params={"market": "nasdaq100"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("nasdaq100-movers", response.headers["content-disposition"])
        self.assertEqual({row["Ticker"] for row in csv.DictReader(io.StringIO(response.text))}, {"NVDA", "MSFT"})

    def test_weekend_start_uses_previous_close_from_provider_buffer(self):
        saturday = date.today() - timedelta(days=(date.today().weekday() - 5) % 7 + 7)
        response = self.client.get("/api/movers", params={"market": "nasdaq100", "includeAll": "true", "start": saturday.isoformat()})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["all"]), 2)
        self.assertTrue(all(row["pastPriceDate"] < saturday.isoformat() for row in response.json()["all"]))

    def test_membership_refresh_failure_does_not_use_another_market(self):
        self.assertEqual(self.client.get("/api/movers", params={"market": "sp500"}).status_code, 200)
        self.get_nasdaq100_constituents_cached.side_effect = RuntimeError("provider failed")
        response = self.client.get("/api/movers", params={"market": "nasdaq100"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("membership unavailable", response.json()["detail"])
        self.assertEqual(self.fetch.call_count, 1)

    def test_constituent_refresh_propagates_and_custom_never_expands(self):
        response = self.client.get("/api/constituents", params={"market": "nasdaq100", "refresh": "true"})
        self.assertEqual(response.status_code, 200)
        self.get_nasdaq100_constituents_cached.assert_called_with(refresh=True)
        response = self.client.get("/api/constituents", params={"market": "custom", "tickers": "NVDA,NVDA"})
        self.assertEqual([row["ticker"] for row in response.json()], ["NVDA"])
        self.assertEqual(response.json()[0]["sector"], "Unknown")

    def test_invalid_custom_lists_and_unknown_market_are_rejected(self):
        for params in [{"market": "nasdaq"}, {"market": "sp500", "tickers": "AAPL"},
                       {"market": "custom"}, {"market": "custom", "tickers": "AAPL,../../bad"},
                       {"market": "custom", "tickers": ",".join(f"T{i}" for i in range(101))}]:
            with self.subTest(params=params):
                self.assertEqual(self.client.get("/api/movers", params=params).status_code, 422)
        self.fetch.assert_not_called()

    def test_membership_change_invalidates_cached_rows(self):
        first = self.client.get("/api/movers", params={"market": "nasdaq100", "includeAll": "true"}).json()
        self.get_nasdaq100_constituents_cached.return_value = members(["NVDA"])
        second = self.client.get("/api/movers", params={"market": "nasdaq100", "includeAll": "true"}).json()
        self.assertNotEqual(first["meta"]["universeVersion"], second["meta"]["universeVersion"])
        self.assertEqual([row["ticker"] for row in second["all"]], ["NVDA"])

    def test_missing_nasdaq_prices_withhold_result(self):
        self.fetch.side_effect = lambda *args: self.prices[["AAPL"]]
        response = self.client.get("/api/movers", params={"market": "nasdaq100"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("0.0%", response.json()["detail"])


class UniverseCacheTests(unittest.TestCase):
    def setUp(self):
        clear_all_caches()

    def test_wide_price_cache_requires_exact_canonical_universe(self):
        marker = object()
        price_cache_set("2020-01-01", "2026-10-14", marker, ["AAPL", "MSFT"])
        self.assertIs(price_cache_get("2025-01-01", "2026-10-14", ["MSFT", "AAPL", "AAPL"]), marker)
        for scope in [["NVDA", "MSFT"], ["AAPL"], None]:
            self.assertIsNone(price_cache_get("2025-01-01", "2026-10-14", scope))

    def test_refresh_dedup_is_scoped_to_ticker_universe(self):
        start, end = date(2026, 1, 1), date(2026, 10, 1)
        frame = pd.DataFrame({"AAPL": [1., 2.], "NVDA": [3., 4.]}, index=pd.date_range(start, periods=2))
        with patch.object(main, "_LAST_PRICE_REFRESH_AT", None), patch.object(main, "_LAST_PRICE_REFRESH_UNIVERSE", ()), \
                patch.object(main, "fetch_close_prices", return_value=frame) as fetch:
            main._get_shared_price_data(["AAPL"], start, end, refresh=True)
            main._get_shared_price_data(["AAPL"], start, end, refresh=True)
            main._get_shared_price_data(["NVDA"], start, end, refresh=True)
            self.assertEqual(fetch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
