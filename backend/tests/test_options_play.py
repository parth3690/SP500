"""Synthetic option-horizon tests. These are not live-trading evidence."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services.evidence_research import wilson
from app.services.options_play import GATE_PCT, HORIZONS, MIN_SAMPLES, STRUCTURES, _prepare, _score_structure, evaluate_options_play

HORIZON_IDS = ("0dte", "weekly", "monthly", "longer", "leap")


def price_frame(bars: int, slope: float, open_scale: float = 1.0) -> pd.DataFrame:
    index = pd.bdate_range("2018-01-02", periods=bars)
    close = 100.0 * np.exp(np.arange(bars) * slope)
    return pd.DataFrame({"adj_open": close * open_scale, "adj_close": close}, index=index)


def horizon(report: dict, horizon_id: str) -> dict:
    return next(row for row in report["horizons"] if row["id"] == horizon_id)


class OptionsPlayTests(unittest.TestCase):
    def test_five_horizons_keep_the_gate_closed_without_a_measured_pass(self) -> None:
        with patch("httpx.get", side_effect=AssertionError("network")):
            report = evaluate_options_play(price_frame(500, 0.0), "aapl")
        self.assertEqual([row["id"] for row in report["horizons"]], list(HORIZON_IDS))
        self.assertEqual([row["label"] for row in report["horizons"]], [row["label"] for row in HORIZONS])
        self.assertEqual(report["tradeAction"], "NO TRADE")
        self.assertFalse(report["liveEligible"])
        self.assertIsNone(report["probability"])
        self.assertEqual(report["gatePct"], GATE_PCT)
        zero = horizon(report, "0dte")
        self.assertFalse(zero["scoreable"])
        self.assertIsNone(zero["accuracy"]["accuracyPct"])
        self.assertIsNone(zero["accuracy"]["confidencePct"])
        self.assertEqual(zero["scenarios"], [])
        self.assertIsNone(zero["substitute"])
        weekly = horizon(report, "weekly")
        self.assertIsNone(weekly["selected"])
        self.assertGreaterEqual(weekly["accuracy"]["samples"], MIN_SAMPLES)
        self.assertEqual(weekly["accuracy"]["accuracyPct"], 0.0)
        self.assertLess(weekly["accuracy"]["confidencePct"], GATE_PCT)
        self.assertFalse(any(row["passes"] for item in report["horizons"] for row in item["candidates"]))

    def test_uptrend_keeps_the_primary_call_and_rejects_a_short_sample(self) -> None:
        with patch("httpx.get", side_effect=AssertionError("network")):
            report = evaluate_options_play(price_frame(500, 0.004), "msft")
        weekly = horizon(report, "weekly")
        chosen = weekly["selected"]
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["id"], "atm_call")
        self.assertGreaterEqual(chosen["samples"], MIN_SAMPLES)
        self.assertGreaterEqual(chosen["accuracyPct"], GATE_PCT)
        self.assertGreaterEqual(chosen["confidencePct"], GATE_PCT)
        self.assertEqual(chosen["confidencePct"], wilson(chosen["hits"], chosen["samples"])[0])
        self.assertEqual(len(chosen["history"]), chosen["samples"])
        self.assertEqual(weekly["shownStructure"], "atm_call")
        self.assertEqual({row["name"] for row in weekly["scenarios"]}, {"down 1 model sigma", "unchanged", "up 1 model sigma"})
        self.assertTrue(all(row["probability"] is None and row["kind"] == "scenario" for row in weekly["scenarios"]))
        monthly = horizon(report, "monthly")
        self.assertEqual(monthly["selected"]["id"], "atm_call")
        longer = horizon(report, "longer")
        self.assertIsNone(longer["selected"])
        self.assertGreater(longer["accuracy"]["samples"], 0)
        self.assertLess(longer["accuracy"]["samples"], MIN_SAMPLES)
        self.assertFalse(longer["accuracy"]["passes"])
        zero = horizon(report, "0dte")
        self.assertIsNone(zero["selected"])
        self.assertEqual(zero["substitute"]["horizon"], "weekly")
        self.assertEqual(zero["substitute"]["structure"], "atm_call")
        self.assertIsNone(zero["accuracy"]["accuracyPct"])

    def test_downtrend_replaces_the_call_with_the_first_passing_put(self) -> None:
        report = evaluate_options_play(price_frame(240, -0.004), "nvda")
        weekly = horizon(report, "weekly")
        self.assertFalse(weekly["candidates"][0]["passes"])
        self.assertEqual(weekly["candidates"][0]["id"], "atm_call")
        self.assertEqual(weekly["selected"]["id"], "atm_put")
        self.assertEqual(weekly["selected"]["role"], "alternative")
        self.assertGreaterEqual(weekly["selected"]["accuracyPct"], GATE_PCT)
        self.assertGreaterEqual(weekly["selected"]["confidencePct"], GATE_PCT)
        self.assertEqual(weekly["selected"]["id"], weekly["candidates"][1]["id"])

    def test_raw_opens_are_adjusted_with_each_sessions_close_ratio(self) -> None:
        adjusted = price_frame(240, 0.004, open_scale=0.99)
        factor = pd.Series(np.where(np.arange(len(adjusted)) < 120, 0.5, 1.0), index=adjusted.index)
        raw = pd.DataFrame({
            "Open": adjusted["adj_open"] / factor,
            "Close": adjusted["adj_close"] / factor,
            "Adj Close": adjusted["adj_close"],
        }, index=adjusted.index)
        report = evaluate_options_play(raw, "TEST")
        expected = evaluate_options_play(adjusted, "TEST")
        self.assertEqual(report, expected)
        self.assertEqual(report["priceBasis"], "next adjusted open to adjusted expiry close")

    def test_flat_adjusted_path_does_not_invent_profitable_puts(self) -> None:
        frame = pd.DataFrame({"Open": 100.0, "Close": 100.0, "Adj Close": 50.0},
                             index=pd.bdate_range("2024-01-02", periods=240))
        report = evaluate_options_play(frame, "TEST")
        weekly = horizon(report, "weekly")
        self.assertIsNone(weekly["selected"])
        self.assertEqual(weekly["accuracy"]["accuracyPct"], 0.0)
        self.assertTrue(all(row["hits"] == 0 for row in weekly["candidates"]))
        self.assertEqual(report["tradeAction"], "NO TRADE")

    def test_unalignable_price_bases_return_unavailable(self) -> None:
        for columns in ({"Open": 100.0, "Adj Close": 50.0},
                        {"adj_open": 50.0, "Close": 100.0}):
            with self.subTest(columns=list(columns)):
                frame = pd.DataFrame(columns, index=pd.bdate_range("2024-01-02", periods=240))
                report = evaluate_options_play(frame, "TEST")
                self.assertEqual(report["status"], "unavailable")
                self.assertIn("price basis", report["reason"])
                self.assertEqual(report["tradeAction"], "NO TRADE")
                self.assertFalse(report["liveEligible"])
                self.assertTrue(all(row["accuracy"]["samples"] == 0 for row in report["horizons"]))

    def test_raw_close_uses_raw_open_not_an_unmatched_adjusted_open(self) -> None:
        raw = price_frame(240, 0.004).rename(columns={"adj_open": "Open", "adj_close": "Close"})
        mixed = raw.assign(adj_open=raw["Open"] * 0.5)
        self.assertEqual(evaluate_options_play(mixed, "TEST"), evaluate_options_play(raw, "TEST"))

    def test_perfect_short_history_stays_under_the_confidence_gate(self) -> None:
        report = evaluate_options_play(price_frame(90, 0.004), "amd")
        weekly = horizon(report, "weekly")
        self.assertIsNone(weekly["selected"])
        self.assertEqual(weekly["accuracy"]["accuracyPct"], 100.0)
        self.assertLess(weekly["accuracy"]["samples"], MIN_SAMPLES)
        self.assertLess(weekly["accuracy"]["confidencePct"], GATE_PCT)
        self.assertFalse(weekly["accuracy"]["passes"])

    def test_history_uses_the_next_open_and_ignores_later_prices(self) -> None:
        original = price_frame(220, 0.004, open_scale=0.99)
        report = evaluate_options_play(original, "spy")
        row = horizon(report, "weekly")["selected"]["history"][0]
        self.assertEqual(row["entry"], round(float(original["adj_open"].iloc[21]), 4))
        self.assertNotEqual(row["entry"], round(float(original["adj_close"].iloc[21]), 4))
        self.assertEqual(row["entrySession"], original.index[21].date().isoformat())
        self.assertEqual(row["exitSession"], original.index[25].date().isoformat())
        self.assertGreater(row["debit"], row["premium"])
        close, entry, _basis = _prepare(original)
        call = _score_structure(close, entry, STRUCTURES[0], 5)
        changed = original.copy()
        changed.loc[changed.index[40]:, ["adj_open", "adj_close"]] *= 0.4
        changed_close, changed_entry, _basis = _prepare(changed)
        changed_call = _score_structure(changed_close, changed_entry, STRUCTURES[0], 5)
        self.assertEqual(changed_call["history"][0], call["history"][0])
        sessions = horizon(report, "weekly")["selected"]["history"]
        last_exit = next(i for i, ts in enumerate(original.index) if ts.date().isoformat() == sessions[-1]["exitSession"])
        untouched = original.copy()
        untouched.loc[original.index[last_exit + 1]:, ["adj_open", "adj_close"]] *= 0.4
        self.assertEqual(horizon(evaluate_options_play(untouched, "spy"), "weekly")["selected"]["history"], sessions)
        for earlier, later in zip(sessions, sessions[1:]):
            self.assertGreater(later["entrySession"], earlier["exitSession"])

    def test_missing_bars_and_bad_tickers_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"EVIDENCE_DB_PATH": str(Path(temp) / "empty.sqlite3")}):
            client = TestClient(app)
            missing = client.get("/api/v1/evidence/options-play/AAPL")
            self.assertEqual(missing.status_code, 200)
            body = missing.json()
            self.assertEqual(body["status"], "unavailable")
            self.assertEqual(body["tradeAction"], "NO TRADE")
            self.assertEqual([row["id"] for row in body["horizons"]], list(HORIZON_IDS))
            self.assertTrue(all(row["accuracy"]["accuracyPct"] is None for row in body["horizons"]))
            rejected = client.get("/api/v1/evidence/options-play/not a ticker")
            self.assertEqual(rejected.status_code, 400)

    def test_route_scores_stored_bars_without_a_chain_request(self) -> None:
        frame = price_frame(240, 0.004)
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"EVIDENCE_DB_PATH": str(Path(temp) / "empty.sqlite3")}), \
                patch("app.evidence_api.latest_snapshot", return_value={"id": "snapshot"}), \
                patch("app.evidence_api.load_bars", return_value={"QQQ": frame}) as loaded, \
                patch("httpx.get", side_effect=AssertionError("network")):
            response = TestClient(app).get("/api/v1/evidence/options-play/qqq")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        loaded.assert_called_once()
        self.assertEqual(body["status"], "scored")
        self.assertEqual(body["ticker"], "QQQ")
        self.assertEqual(horizon(body, "weekly")["selected"]["id"], "atm_call")
        self.assertEqual(body["tradeAction"], "NO TRADE")


if __name__ == "__main__":
    unittest.main()
