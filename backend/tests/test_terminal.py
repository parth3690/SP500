import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services import terminal
from app.services.evidence_data import completed_session, ingest, load_bars, schedule
from app.services.evidence_decisions import evaluate_decisions
from app.services.evidence_store import EvidenceStore


class TerminalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.end = completed_session()
        days = schedule((pd.Timestamp(cls.end) - pd.DateOffset(years=8)).date().isoformat(), cls.end).index
        n = np.arange(len(days))
        cls.frames = {}
        for ticker, slope in [("AAPL", .0003), ("MSFT", -.0001), ("SPY", .0001)]:
            price = 100 * np.exp(n * slope + .12 * np.sin(n / 22))
            cls.frames[ticker] = pd.DataFrame({"Open": price * .998, "High": price * 1.01, "Low": price * .99,
                "Close": price, "Adj Close": price * .8, "Volume": np.full(len(n), 2e6)}, index=days)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = EvidenceStore(Path(self.tmp.name) / "evidence.sqlite3")
        env = patch.dict(os.environ, {"EVIDENCE_DB_PATH": str(self.store.path)})
        env.start(); self.addCleanup(env.stop)
        self.snapshot = ingest(self.store, ["AAPL", "MSFT"], provider=lambda symbols, *args: pd.concat({t: self.frames[t] for t in symbols}, axis=1))
        with self.store.connect() as db:
            db.execute("INSERT INTO settings VALUES ('active_snapshot', ?)", (self.snapshot["id"],))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def run_study(self, **kwargs):
        return terminal.study(self.store, self.snapshot, "AAPL", kwargs.get("horizon", 21), kwargs.get("rule", "rsi_oversold"), kwargs.get("threshold", 30), kwargs.get("cost", 25))

    def test_context_is_read_only_and_missing_scope_does_not_fall_back(self):
        with patch.object(terminal.research, "fetch_ticker_info", side_effect=AssertionError("Unexpected fetch")):
            result = self.client.get("/api/v1/terminal?tickers=NVDA").json()
        self.assertEqual(result["universe"], ["NVDA"])
        self.assertEqual(result["ranks"], [])
        self.assertEqual(result["missing"], ["NVDA"])
        self.assertEqual(result["tradeAction"], "NO TRADE")
        self.assertIsNone(result["probability"])
        self.assertEqual(self.store.count("forecast"), 0)
        self.assertGreaterEqual(len(result["methods"]), 18)
        self.assertEqual(len(result["rules"]), 43)

    def test_ticker_chart_uses_adjusted_prices_but_header_uses_raw_close(self):
        result = self.client.get(f"/api/v1/terminal/ticker/AAPL?dataVersion={self.snapshot['id']}&lookback=126")
        self.assertEqual(result.status_code, 200, result.text)
        payload = result.json()
        self.assertEqual(len(payload["chart"]), 126)
        self.assertAlmostEqual(payload["chart"][-1]["close"], payload["price"] * .8, places=5)
        indicators = payload["indicators"]
        raw = self.frames["AAPL"]["Close"].iloc[-20:]
        self.assertAlmostEqual(indicators["liquidityDollarVolume20"], float(raw.mean() * 2e6), places=5)
        close = self.frames["AAPL"]["Adj Close"]
        macd = terminal.compute_macd_series(close)
        # Each API component is rounded independently from its full-precision series.
        for key, source in (("macd", "macdLine"), ("signal", "signalLine"), ("histogram", "histogram")):
            self.assertEqual(indicators[key], round(float(macd[source].iloc[-1]), 6))
        self.assertEqual(indicators["rsi"], payload["chart"][-1]["rsi"])
        self.assertEqual(indicators["asOf"], payload["chart"][-1]["session"])
        self.assertIsNotNone(indicators["weeklySma200"])
        self.assertEqual(indicators["weeklySma200"], payload["chart"][-1]["weeklySma200"])
        self.assertLessEqual(indicators["weeklySma200AsOf"], payload["chart"][-1]["session"])
        for key in ("rsi", "macd", "signal", "histogram", "liquidityDollarVolume20"):
            self.assertEqual(indicators[key], payload["chart"][-1][key])
        shorter = terminal.ticker_detail(self.store, self.snapshot, "AAPL", 126)
        longer = terminal.ticker_detail(self.store, self.snapshot, "AAPL", 252)
        self.assertEqual(shorter["chart"], longer["chart"][-126:])
        self.assertEqual(payload["options"]["contracts"], [])
        self.assertEqual(payload["options"]["status"], "unavailable")

    def test_ticker_macd_rounds_components_independently(self):
        days = pd.bdate_range("2025-01-02", periods=80)
        n = np.arange(len(days))
        close = pd.Series(100 + n * .01 + np.sin(n), index=days)
        frame = pd.DataFrame({"close": close * 1.25, "adj_close": close, "volume": 2e6})
        with patch.object(terminal, "load_bars", return_value={"AAPL": frame}), \
                patch.object(terminal, "current_decisions", return_value={"rows": []}):
            result = self.client.get(f"/api/v1/terminal/ticker/AAPL?dataVersion={self.snapshot['id']}&lookback=126")
        self.assertEqual(result.status_code, 200, result.text)
        payload = result.json()
        expected = {"macd": .104561, "signal": .089305, "histogram": .015255}
        for key, value in expected.items():
            self.assertEqual(payload["indicators"][key], value)
            self.assertEqual(payload["chart"][-1][key], value)
        self.assertNotEqual(expected["histogram"], round(expected["macd"] - expected["signal"], 6))

    def test_holdout_is_excluded_and_changes_cannot_change_study_results(self):
        original = self.run_study()
        self.assertLess(original["rangeEnd"], self.store.setting("holdout_start"))
        self.assertTrue(all(row["exitSession"] < self.store.setting("holdout_start") for row in original["periods"]))
        frames = load_bars(self.store, self.snapshot["id"])
        for frame in frames.values():
            frame.loc[frame.index >= self.store.setting("holdout_start"), :] *= 100
        second = EvidenceStore(Path(self.tmp.name) / "other.sqlite3")
        with patch.object(terminal, "load_bars", side_effect=lambda *args: {args[2]: frames[args[2]]}):
            changed = terminal.study(second, self.snapshot, "AAPL", 21, "rsi_oversold", 30, 25)
        for key in ("baseline", "conditional", "bootstrap", "seasonality", "periods"):
            self.assertEqual(original[key], changed[key])

    def test_next_open_alignment_costs_and_nonoverlapping_labels(self):
        report = self.run_study()
        self.assertGreater(report["conditional"]["samples"], 5)
        frame = load_bars(self.store, self.snapshot["id"], "AAPL")["AAPL"]
        previous_exit = ""
        for row in report["periods"]:
            self.assertGreater(row["entrySession"], row["signalSession"])
            self.assertGreater(row["entrySession"], previous_exit)
            gross = (frame.loc[row["exitSession"], "adj_close"] / frame.loc[row["entrySession"], "adj_open"] - 1) * 100
            self.assertAlmostEqual(row["grossPct"], gross, places=5)
            self.assertAlmostEqual(row["netPct"], gross - .25, places=5)
            previous_exit = row["exitSession"]
        costly = self.run_study(cost=125)
        self.assertAlmostEqual(report["conditional"]["netMeanPct"] - costly["conditional"]["netMeanPct"], 1, places=5)
        self.assertEqual(report["bootstrap"], costly["bootstrap"])

    def test_studies_are_deterministic_and_separate_from_forecast_ledger(self):
        first = self.run_study()
        self.assertEqual(first, self.run_study())
        self.assertEqual(self.store.count("terminal_study"), 1)
        self.assertEqual(self.store.count("forecast"), 0)
        self.assertEqual(len([edge for edge in self.store.lineage(first["id"]) if edge["from_id"] == first["id"]]), 2)
        self.assertIsNone(first["probability"])
        self.assertIsNone(first["calibration"])
        self.assertFalse(first["holdoutTouched"])
        self.assertEqual(self.client.get(f"/api/v1/terminal/studies/{first['id']}").json()["id"], first["id"])

    def test_rule_events_do_not_repeat_states_and_use_no_future_observations(self):
        close = self.frames["AAPL"]["Adj Close"]
        for rule, threshold in [("rsi_oversold", 30), ("rsi_overbought", 70), ("macd_cross", 30), ("reclaim_200", 30), ("drop_5", 1)]:
            full = terminal.rule_events(close, rule, threshold)
            truncated = terminal.rule_events(close.iloc[:600], rule, threshold)
            pd.testing.assert_series_equal(full.iloc[:600], truncated)
            self.assertFalse((full & full.shift(1, fill_value=False)).any())

    def test_invalid_parameters_and_missing_history_are_explicit(self):
        payload = {"dataVersion": self.snapshot["id"], "ticker": "AAPL"}
        for override in ({"horizon": 2}, {"ticker": "BAD!"}, {"rule": "opaque_ai"}, {"costBps": -1}):
            self.assertEqual(self.client.post("/api/v1/terminal/studies", json={**payload, **override}).status_code, 422)
        self.assertEqual(self.client.get(f"/api/v1/terminal/ticker/BAD!?dataVersion={self.snapshot['id']}").status_code, 422)
        result = self.client.post("/api/v1/terminal/studies", json={**payload, "ticker": "NVDA"})
        self.assertEqual(result.status_code, 422)
        self.assertEqual(self.store.count("terminal_study_failure"), 1)
        self.assertEqual(self.store.count("terminal_study"), 0)

    def test_fundamentals_preserve_missing_fields_and_unknown_publication_times(self):
        with patch.object(terminal.research, "fetch_ticker_info", return_value={"trailingPE": -3, "forwardPE": 20, "marketCap": 1e10, "beta": float("nan")}):
            report = self.client.post("/api/v1/terminal/fundamentals/AAPL").json()
        self.assertIsNone(report["fields"]["trailingPE"]["value"])
        self.assertIsNone(report["fields"]["beta"]["value"])
        self.assertEqual(report["fields"]["forwardPE"]["value"], 20)
        self.assertIsNone(report["fields"]["forwardPE"]["availableAt"])
        self.assertTrue(report["displayOnly"])
        self.assertEqual(terminal.fundamentals(self.store, "AAPL")["id"], report["id"])

    def test_unrecorded_setup_cannot_be_presented_as_a_recommendation(self):
        row = {"action": "LONG SETUP", "decisionId": "uncaptured", "plan": {"target": 100}}
        guarded = terminal.ledger_guard(row, set())
        self.assertEqual(guarded["action"], "WATCH")
        self.assertIsNone(guarded["plan"])
        self.assertEqual(terminal.ledger_guard(row, {"uncaptured"})["action"], "LONG SETUP")

    def test_journal_filter_is_server_side_and_does_not_mutate_records(self):
        for ticker in ("AAPL", "MSFT"):
            self.store.put("forecast", {"id": ticker, "ticker": ticker, "createdAt": "2026-01-01"})
        result = self.client.get("/api/v1/evidence/journal?ticker=AAPL").json()
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["rows"][0]["ticker"], "AAPL")
        self.assertEqual(self.store.count("forecast"), 2)


if __name__ == "__main__":
    unittest.main()
