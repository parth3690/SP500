"""Synthetic condition tests; not evidence of profitability."""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.alerts_api import AlertRules, AlertScanRequest
from app.main import app
from app.services.evidence_store import EvidenceStore
from app.services.evidence_data import schedule
from app.services.watchlist_alerts import (
    INPUT_CACHE, FUNDAMENTAL_CACHE, evaluate, fibonacci_alert, confirmed_divergences,
    macd_alert, ratio_alert, scan_alerts, fetch_fundamentals,
)


NOW = datetime(2026, 9, 15, 22, tzinfo=timezone.utc)
EXPECTED = "2026-09-15"


def frame():
    days = schedule("2025-03-01", EXPECTED).index
    price = 100 + np.sin(np.arange(len(days)) / 7) * 15
    return pd.DataFrame({"Open": price, "High": price + 1, "Low": price - 1, "Close": price,
                         "Adj Close": price, "Volume": 1e6}, index=days)


def fundamentals():
    return {"trailingPE": 20, "priceToSales": 4, "retrievedAt": NOW.isoformat(),
            "sources": {"trailingPE": "Synthetic", "priceToSales": "Synthetic"}}


class WatchlistAlertTests(unittest.TestCase):
    def setUp(self):
        INPUT_CACHE.clear()
        FUNDAMENTAL_CACHE.clear()
        self.rules = AlertRules().model_dump()
        self.temp = tempfile.TemporaryDirectory()
        self.store = EvidenceStore(Path(self.temp.name) / "alerts.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_request_normalizes_and_rejects_invalid_or_oversized_inputs(self):
        self.assertEqual(AlertScanRequest(tickers=[" aapl ", "AAPL", "BRK.B", "BRK-B"]).tickers, ["AAPL", "BRK-B"])
        for values in ([], ["AAPL"] * 101, ["../../env"], ["AAPL", "bad ticker"]):
            with self.assertRaises(ValidationError):
                AlertScanRequest(tickers=values)
        for overrides in ({"ps": {"threshold": -1}}, {"pe": {"threshold": float("inf")}},
                          {"fibonacci": {"levels": []}}, {"fibonacci": {"lookback": 5}}, {"macd": {"recentSessions": 0}}):
            with self.assertRaises(ValidationError):
                AlertRules(**overrides)

    def test_ratio_boundaries_nonpositive_and_staleness(self):
        rule = {"threshold": 20, "operator": "below"}
        self.assertEqual(ratio_alert(fundamentals(), "trailingPE", rule, NOW)["status"], "triggered")
        rule["operator"] = "above"
        self.assertEqual(ratio_alert(fundamentals(), "trailingPE", rule, NOW)["status"], "triggered")
        for value in (0, -5, None, float("nan"), float("inf")):
            self.assertEqual(ratio_alert({**fundamentals(), "trailingPE": value}, "trailingPE", rule, NOW)["status"], "unavailable")
        for at in (None, "2020-01-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00"):
            self.assertEqual(ratio_alert({**fundamentals(), "retrievedAt": at}, "trailingPE", rule, NOW)["status"], "unavailable")

    def test_fibonacci_fixed_prior_anchors_and_crossing(self):
        close = pd.Series([100., 200., *([145.] * 61), 155.], index=pd.bdate_range(end=EXPECTED, periods=64))
        rule = {**self.rules["fibonacci"], "lookback": 63, "levels": [50.], "mode": "cross_above"}
        check = fibonacci_alert(close, rule)
        self.assertEqual(check["status"], "triggered")
        self.assertEqual(check["levels"][0]["price"], 150)
        close.iloc[-1] = 400
        self.assertEqual(fibonacci_alert(close, rule)["high"], 200)
        close.iloc[-1] = 144
        self.assertEqual(fibonacci_alert(close, rule)["status"], "clear")
        close.iloc[-2:] = [155, 145]
        rule["mode"] = "cross_below"
        self.assertEqual(fibonacci_alert(close, rule)["status"], "triggered")
        rule["mode"] = "near"
        close.iloc[-1] = 150
        self.assertEqual(fibonacci_alert(close, rule)["status"], "triggered")
        self.assertEqual(fibonacci_alert(close.iloc[:10], rule)["status"], "unavailable")
        self.assertEqual(fibonacci_alert(close * 0 + 100, rule)["status"], "unavailable")

    def test_macd_divergence_is_confirmed_not_a_crossover(self):
        index = pd.bdate_range(end=EXPECTED, periods=64)
        close = pd.Series(100., index=index)
        macd = pd.Series(0., index=index)
        close.iloc[45], close.iloc[60] = 90, 80
        macd.iloc[45], macd.iloc[60] = -3, -1
        self.assertEqual(confirmed_divergences(close.iloc[:-1], macd.iloc[:-1]), [])
        events = confirmed_divergences(close, macd)
        self.assertEqual(events[0]["direction"], "bullish")
        self.assertEqual(events[0]["confirmedAt"], index[-1].date().isoformat())
        self.assertEqual(events[0]["ageSessions"], 0)
        with patch("app.services.watchlist_alerts.compute_macd_series", return_value={"macdLine": macd, "signalLine": macd * 0, "histogram": macd}):
            self.assertEqual(macd_alert(close, self.rules["macd"])["status"], "triggered")
            self.assertEqual(macd_alert(close, {**self.rules["macd"], "direction": "bearish"})["status"], "clear")
        close.iloc[45], close.iloc[60] = 110, 120
        macd.iloc[45], macd.iloc[60] = 3, 1
        self.assertEqual(confirmed_divergences(close, macd)[0]["direction"], "bearish")

    def test_old_divergence_expires_and_flat_macd_has_no_signal(self):
        close = pd.Series(100., index=pd.bdate_range(end=EXPECTED, periods=80))
        self.assertEqual(macd_alert(close, self.rules["macd"])["status"], "clear")
        fake = [{"direction": "bullish", "ageSessions": 5}]
        with patch("app.services.watchlist_alerts.confirmed_divergences", return_value=fake):
            self.assertEqual(macd_alert(close, self.rules["macd"])["status"], "clear")

    def test_stale_and_gap_data_never_trigger_technical_alerts(self):
        for prices in (frame().iloc[:-1], frame().drop(frame().index[-5]), frame().drop(columns=["Adj Close"]), pd.DataFrame()):
            row, _ = evaluate("AAPL", prices, fundamentals(), self.rules, EXPECTED, NOW)
            for kind in ("fibonacci", "macd"):
                self.assertEqual(row["checks"][kind]["status"], "unavailable")
            self.assertEqual(row["checks"]["pe"]["status"], "triggered")
            json.dumps(row, allow_nan=False)

    def test_future_bars_and_splits_do_not_contaminate_levels(self):
        prices = frame()
        split = prices.copy()
        split.loc[split.index[:-30], ["Open", "High", "Low", "Close"]] *= 2
        first, _ = evaluate("AAPL", prices, fundamentals(), self.rules, EXPECTED, NOW)
        second, _ = evaluate("AAPL", split, fundamentals(), self.rules, EXPECTED, NOW)
        self.assertEqual(first["checks"], second["checks"])
        prices.loc[pd.Timestamp("2026-09-16")] = [10000, 10000, 10000, 10000, 10000, 1e6]
        third, _ = evaluate("AAPL", prices, fundamentals(), self.rules, EXPECTED, NOW)
        self.assertEqual(first["checks"], third["checks"])

    def test_per_indicator_history_requirements_and_disabled_rules(self):
        self.rules["pe"]["enabled"] = False
        row, _ = evaluate("AAPL", frame().iloc[-100:], fundamentals(), self.rules, EXPECTED, NOW)
        self.assertEqual(row["checks"]["fibonacci"]["status"], "unavailable")
        self.assertNotEqual(row["checks"]["macd"]["status"], "unavailable")
        self.assertEqual(row["checks"]["pe"]["status"], "disabled")

    def test_cache_refresh_missing_symbol_and_persisted_lineage(self):
        raw = pd.concat({"AAPL": frame()}, axis=1)
        with patch("app.services.watchlist_alerts.completed_session", return_value=EXPECTED), \
             patch("app.services.watchlist_alerts._download_raw_chunk", return_value=raw) as download, \
             patch("app.services.watchlist_alerts.fetch_fundamentals", return_value=fundamentals()):
            first = scan_alerts(["AAPL"], self.rules, store=self.store)
            scan_alerts(["AAPL"], self.rules, store=self.store)
            self.assertEqual(download.call_count, 1)
            scan_alerts(["AAPL"], self.rules, refresh=True, store=self.store)
            self.assertEqual(download.call_count, 2)
            missing = scan_alerts(["MISSING"], self.rules, store=self.store)["rows"][0]
        row = first["rows"][0]
        self.assertEqual(len(self.store.lineage(row["id"])), 4)
        self.assertEqual(self.store.count("alert_prices"), 2)  # One AAPL history and one explicit missing input.
        self.assertIsNotNone(self.store.get("alert_input", row["dataVersion"]))
        self.assertIsNone(missing["price"])
        self.assertEqual(missing["checks"]["macd"]["status"], "unavailable")

    def test_disabled_price_rules_skip_history_and_fundamentals_cache_refreshes(self):
        self.rules["fibonacci"]["enabled"] = self.rules["macd"]["enabled"] = False
        with patch("app.services.watchlist_alerts._download_raw_chunk") as download, \
             patch("app.services.watchlist_alerts.fetch_ticker_info", return_value={"trailingPE": 10, "priceToSales": 2, "source": "Fixture"}) as info:
            scan_alerts(["AAPL"], self.rules, store=self.store)
            self.assertEqual(download.call_count, 0)
            fetch_fundamentals("AAPL")
            self.assertEqual(info.call_count, 1)
            fetch_fundamentals("AAPL", refresh=True)
            self.assertEqual(info.call_count, 2)

    def test_api_uses_normalized_request_and_reports_busy(self):
        with TestClient(app) as client, patch("app.alerts_api.scan_alerts", return_value={"rows": []}) as scan:
            self.assertEqual(client.post("/api/watchlist-alerts/scan", json={"tickers": [" aapl "]}).status_code, 200)
            self.assertEqual(scan.call_args.args[0], ["AAPL"])
            self.assertEqual(client.post("/api/watchlist-alerts/scan", json={"tickers": []}).status_code, 422)
        from app.alerts_api import _SCAN_LOCK
        with _SCAN_LOCK, TestClient(app) as client:
            self.assertEqual(client.post("/api/watchlist-alerts/scan", json={"tickers": ["AAPL"]}).status_code, 409)


if __name__ == "__main__":
    unittest.main()
