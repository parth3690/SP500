"""Synthetic policy tests, not evidence of market profitability."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.evidence_api import CommandRequest, create_job, run_command
from app.main import app
from app.services.evidence_data import load_bars
from app.services.evidence_decisions import (
    DECISION_VERSION, capture_setups, classify, current_decisions, decision_features,
    evaluate_decisions, risk_plan, setup_history,
)
from app.services.evidence_research import model_health
from app.services.evidence_store import EvidenceStore
import test_evidence as fixtures


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.EvidenceTests()
        self.fixture.setUp()
        self.fixture.stock = fixtures.synthetic_frame(slope=0.0006)
        self.store = self.fixture.store
        self.snapshot = self.fixture.snapshot()
        self.frames = load_bars(self.store, self.snapshot["id"])

    def tearDown(self):
        self.fixture.tearDown()

    def values(self):
        values = decision_features(self.frames["AAPL"], self.frames["SPY"]).iloc[-1].copy()
        values.update(pd.Series({"price": 100., "momentum_12_1": .15, "relative63": .05,
                                "volatility63": .25, "dollarVolume20": 10_000_000., "atrPct": .025,
                                "extensionAtr": 1., "above50": True, "above200": True,
                                "trendAligned": True, "marketRiskOff": False, "marketRiskOn": True}))
        return values

    def test_qualifying_stock_is_not_forced_to_no_trade(self):
        action, checks, _ = classify(self.values())
        self.assertEqual(action, "LONG SETUP")
        self.assertTrue(all(c["passed"] for c in checks))

    def test_each_gate_produces_a_specific_decision(self):
        for field, value, expected in [("dollarVolume20", 1, "AVOID"), ("price", 4, "AVOID"),
                                       ("volatility63", .9, "AVOID"), ("atrPct", .07, "AVOID"),
                                       ("marketRiskOff", True, "WAIT"), ("trendAligned", False, "WATCH"),
                                       ("relative63", -.1, "WATCH"), ("extensionAtr", 3, "WATCH"),
                                       ("relative63", np.nan, "DATA BLOCKED")]:
            with self.subTest(field=field):
                values = self.values()
                values[field] = value
                self.assertEqual(classify(values)[0], expected)
        values = self.values()
        values["above200"], values["relative63"] = False, -.1
        self.assertIn("not a short", classify(values)[2])

    def test_features_are_causal_and_relative_strength_is_benchmark_adjusted(self):
        stock, spy = self.frames["AAPL"].copy(), self.frames["SPY"].copy()
        before = decision_features(stock, spy)
        expected = stock.adj_close.iloc[-1] / stock.adj_close.iloc[-64] - spy.adj_close.iloc[-1] / spy.adj_close.iloc[-64]
        self.assertAlmostEqual(before.relative63.iloc[-1], expected)
        stock.iloc[500:, stock.columns.get_loc("adj_close")] *= 2
        spy.iloc[500:, spy.columns.get_loc("adj_close")] *= 3
        pd.testing.assert_frame_equal(before.iloc[:500], decision_features(stock, spy).iloc[:500])

    def test_missing_sessions_are_not_filled_in_features(self):
        stock = self.frames["AAPL"].copy()
        stock.iloc[-10] = np.nan
        self.assertEqual(classify(decision_features(stock, self.frames["SPY"]).iloc[-1])[0], "DATA BLOCKED")

    def test_risk_plan_is_raw_price_based_and_cost_adjusted(self):
        plan = risk_plan(self.values())
        self.assertLess(plan["stop"], plan["entryLow"])
        self.assertLess(plan["entryLow"], plan["entryHigh"])
        self.assertGreater(plan["target1"], plan["entryHigh"])
        self.assertGreater(plan["target2"], plan["target1"])
        self.assertAlmostEqual(plan["netRewardRisk"], 2, places=2)
        self.assertEqual(plan["costBps"], 25)
        self.assertEqual(plan["mode"], "paper_scenario")

    def test_split_adjustment_does_not_inflate_atr_or_relative_strength(self):
        stock = self.frames["AAPL"].copy()
        original = decision_features(stock, self.frames["SPY"])
        stock.loc[:, ["adj_open", "adj_high", "adj_low", "adj_close"]] /= 2
        adjusted = decision_features(stock, self.frames["SPY"])
        self.assertAlmostEqual(original.atrPct.iloc[-1], adjusted.atrPct.iloc[-1])
        self.assertAlmostEqual(original.relative63.iloc[-1], adjusted.relative63.iloc[-1])

    def test_holdout_changes_cannot_change_diagnostic(self):
        cutoff = "2024-09-06"
        stock, spy = self.frames["AAPL"].copy(), self.frames["SPY"].copy()
        first = setup_history(stock, spy, cutoff)
        self.assertGreater(first["samples"], 0)
        stock.loc[stock.index >= cutoff, :] *= 10
        spy.loc[spy.index >= cutoff, :] *= 20
        self.assertEqual(first, setup_history(stock, spy, cutoff))
        self.assertAlmostEqual(first["grossReturnPct"] - first["netReturnPct"], .25, places=3)
        self.assertFalse(first["holdoutTouched"])

    def test_evaluation_is_stored_once_with_lineage_and_no_live_approval(self):
        assessment = evaluate_decisions(self.store, self.snapshot)
        self.assertEqual(assessment, evaluate_decisions(self.store, self.snapshot))
        self.assertEqual(self.store.count("decisions"), 1)
        row = assessment["rows"][0]
        self.assertEqual(row["action"], "LONG SETUP")
        self.assertIsNone(row["probability"])
        self.assertFalse(row["liveEligible"])
        self.assertEqual(row["tradeAction"], "NO TRADE")
        self.assertGreaterEqual(len(self.store.lineage(row["decisionId"])), 3)

    def test_stale_snapshot_removes_plans_without_overwriting_history(self):
        assessment = evaluate_decisions(self.store, self.snapshot)
        fresh = current_decisions(self.store, self.snapshot, "2026-09-04")
        self.assertEqual(fresh["counts"]["LONG SETUP"], 1)
        stale = current_decisions(self.store, self.snapshot, "2026-09-08")
        self.assertEqual(stale["counts"]["DATA BLOCKED"], 1)
        self.assertIsNone(stale["rows"][0]["plan"])
        self.assertIsNotNone(assessment["rows"][0]["plan"])

    def test_degraded_stock_or_benchmark_is_visible_and_blocked(self):
        for ticker in ("AAPL", "SPY"):
            with tempfile.TemporaryDirectory() as tmp:
                store = EvidenceStore(Path(tmp) / "test.db")
                snapshot = dict(self.snapshot, id="bad-" + ticker,
                                symbols=[dict(q, status="degraded", issues=["Test gap"]) if q["ticker"] == ticker else q
                                         for q in self.snapshot["symbols"]])
                with patch("app.services.evidence_decisions.load_bars", return_value=self.frames):
                    assessment = evaluate_decisions(store, snapshot)
                self.assertEqual(len(assessment["rows"]), 1)
                self.assertEqual(assessment["rows"][0]["action"], "DATA BLOCKED")

    def test_negative_historical_evidence_downgrades_aligned_setup(self):
        with patch("app.services.evidence_decisions.setup_history", return_value={"status": "WEAK"}):
            row = evaluate_decisions(self.store, self.snapshot)["rows"][0]
        self.assertEqual(row["action"], "WATCH")
        self.assertIsNone(row["plan"])

    def test_capture_is_idempotent_not_backdated_and_version_specific(self):
        assessment = evaluate_decisions(self.store, self.snapshot)
        with patch("app.services.evidence_decisions.completed_session", return_value="2026-09-04"), \
             patch("app.services.evidence_decisions.utc_now", return_value="2026-09-05T12:00:00+00:00"):
            self.assertEqual(capture_setups(self.store, self.snapshot, assessment), 1)
            self.assertEqual(capture_setups(self.store, self.snapshot, assessment), 0)
        forecast = self.store.list("forecast")[0]
        self.assertEqual(forecast["modelVersion"], DECISION_VERSION)
        self.assertEqual(forecast["entrySession"], "2026-09-08")
        self.assertIn("not fills", forecast["scoringMethod"])
        self.assertEqual(model_health(self.store)["forecastCount"], 0)
        self.assertEqual(model_health(self.store, DECISION_VERSION)["forecastCount"], 1)
        with patch("app.services.evidence_decisions.completed_session", return_value="2026-09-08"):
            self.assertEqual(capture_setups(self.store, self.snapshot, assessment), 0)

    def test_analyze_command_and_today_ticker_decisions_agree_without_provider_fetch(self):
        with self.store.connect() as db:
            db.execute("INSERT INTO settings VALUES ('active_snapshot', ?)", (self.snapshot["id"],))
        request = CommandRequest(command="analyze")
        key = create_job(self.store, request)
        with patch("app.evidence_api.ingest", side_effect=AssertionError("Fresh analysis must reuse stored data")), \
             patch("app.evidence_api.completed_session", return_value="2026-09-04"):
            run_command(self.store, key, request)
        self.assertEqual(self.store.jobs()[0]["status"], "completed")
        with patch("app.evidence_api.EvidenceStore", return_value=self.store), \
             patch("app.evidence_api.completed_session", return_value="2026-09-04"):
            client = TestClient(app)
            overview = client.get("/api/v1/evidence").json()
            ticker = client.get("/api/v1/evidence/ticker/AAPL").json()
            summary = overview["today"][0]
            self.assertNotIn("checks", summary)
            self.assertEqual(summary["action"], ticker["action"])
            self.assertEqual(summary["decisionId"], ticker["observation"]["decisionId"])
            self.assertEqual(summary["plan"]["stop"], ticker["observation"]["plan"]["stop"])
            self.assertEqual(ticker["action"], "LONG SETUP")
            self.assertEqual(ticker["options"]["action"], "NO TRADE")


if __name__ == "__main__":
    unittest.main()
