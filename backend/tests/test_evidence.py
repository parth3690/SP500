"""Synthetic fixtures only. These tests are not market-performance evidence."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.evidence_api import CommandRequest, create_job, overview, run_command
from app.main import app
from app.services.evidence_data import completed_session, forecast_sessions, ingest, load_bars, normalize_bars, schedule
from app.services.evidence_research import capture_forecasts, features, metrics, model_health, score_forward, snapshot_observations, validate_baselines, wilson
from app.services.evidence_store import EvidenceStore, utc_now


def synthetic_frame(start="2018-01-01", end="2026-09-15", slope=0.0002):
    days = schedule(start, end).index
    price = 100 * np.exp(np.arange(len(days)) * slope + np.sin(np.arange(len(days)) / 15) * 0.01)
    return pd.DataFrame({"Open": price * 0.998, "High": price * 1.01, "Low": price * 0.99,
                         "Close": price, "Adj Close": price, "Volume": np.full(len(days), 1000000.0)}, index=days)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = EvidenceStore(Path(self.temp.name) / "test.sqlite3")
        self.stock = synthetic_frame()
        self.spy = synthetic_frame(slope=0.0001)

    def tearDown(self):
        self.temp.cleanup()

    def snapshot(self, now="2026-09-05T12:00:00+00:00", stock=None, spy=None):
        def provider(symbols, start, end):
            return pd.concat({"AAPL": self.stock if stock is None else stock,
                              "SPY": self.spy if spy is None else spy}, axis=1)
        return ingest(self.store, ["AAPL"], provider=provider, now=datetime.fromisoformat(now))

    def capture(self, snapshot):
        with patch("app.services.evidence_research.completed_session", return_value="2026-09-04"), \
             patch("app.services.evidence_research.utc_now", return_value="2026-09-05T12:00:00+00:00"):
            return capture_forecasts(self.store, snapshot, snapshot_observations(self.store, snapshot))

    def test_holiday_early_close_and_publication_buffer(self):
        self.assertEqual(completed_session(datetime(2026, 9, 7, 22, tzinfo=timezone.utc)), "2026-09-04")
        self.assertEqual(completed_session(datetime(2025, 11, 28, 18, 10, tzinfo=timezone.utc)), "2025-11-26")
        self.assertEqual(completed_session(datetime(2025, 11, 28, 18, 16, tzinfo=timezone.utc)), "2025-11-28")
        self.assertEqual(forecast_sessions("2026-09-05T12:00:00+00:00", 1), ("2026-09-08", "2026-09-08"))
        self.assertEqual(forecast_sessions("2026-09-08T15:00:00+00:00", 1), ("2026-09-09", "2026-09-09"))

    def test_quality_does_not_fill_gaps_or_admit_invalid_bars(self):
        bad = self.stock.copy().loc[:"2026-09-04"]
        bad = bad.drop(bad.index[-2])
        bad.loc[bad.index[-1], "High"] = 1
        out, quality = normalize_bars(bad, "2026-09-04")
        self.assertEqual(quality["status"], "degraded")
        self.assertEqual(quality["gaps"], 2)
        self.assertEqual(quality["invalidRows"], 1)
        self.assertNotIn(pd.Timestamp("2026-09-04"), out.index)

    def test_duplicate_session_is_visible_and_blocks_readiness(self):
        frame = self.stock.loc[:"2026-09-04"]
        out, quality = normalize_bars(pd.concat([frame, frame.iloc[-1:]]), "2026-09-04")
        self.assertEqual(quality["duplicates"], 1)
        self.assertEqual(quality["status"], "degraded")
        self.assertFalse(out.index.has_duplicates)

    def test_adjusted_close_required_and_future_bar_removed(self):
        out, quality = normalize_bars(self.stock.drop(columns=["Adj Close"]), "2026-09-04")
        self.assertTrue(out.empty)
        self.assertEqual(quality["status"], "missing")
        out, _ = normalize_bars(self.stock, "2026-09-04")
        self.assertEqual(out.index[-1], pd.Timestamp("2026-09-04"))

    def test_snapshot_versions_are_idempotent_and_revision_is_new(self):
        a = self.snapshot()
        b = self.snapshot()
        self.assertEqual(a["id"], b["id"])
        self.assertEqual(self.store.count("snapshot"), 1)
        revised = self.stock.copy()
        revised.loc["2020-01-02", "Adj Close"] *= 0.999
        c = self.snapshot(stock=revised)
        self.assertNotEqual(a["id"], c["id"])
        old = load_bars(self.store, a["id"])["AAPL"]
        self.assertEqual(old.loc["2020-01-02", "adj_close"], self.stock.loc["2020-01-02", "Adj Close"])
        self.assertGreaterEqual(old.index[0], pd.Timestamp(a["priceStart"]))

    def test_revisions_store_only_changed_rows_and_missing_bars_stay_missing(self):
        old = self.snapshot()
        with self.store.connect() as db:
            before = db.execute("SELECT count(*) FROM bar_revisions").fetchone()[0]
        revised = self.stock.copy()
        revised.loc["2020-01-02", "Adj Close"] *= 0.999
        new = self.snapshot(stock=revised)
        with self.store.connect() as db:
            after = db.execute("SELECT count(*) FROM bar_revisions").fetchone()[0]
        self.assertEqual(after - before, 1)
        missing = self.snapshot(stock=revised.drop(pd.Timestamp("2020-01-03")))
        self.assertNotIn(pd.Timestamp("2020-01-03"), load_bars(self.store, missing["id"])["AAPL"].index)
        self.assertIn(pd.Timestamp("2020-01-03"), load_bars(self.store, old["id"])["AAPL"].index)
        self.assertNotEqual(old["id"], new["id"])

    def test_failed_benchmark_fetch_preserves_previous_snapshot(self):
        snapshot = self.snapshot()
        with self.assertRaisesRegex(ValueError, "SPY benchmark"):
            self.snapshot(spy=pd.DataFrame())
        self.assertEqual(self.store.list("snapshot")[0]["id"], snapshot["id"])

    def test_features_do_not_change_when_future_prices_change(self):
        frame = self.stock.rename(columns={"Adj Close": "adj_close"})
        original = features(frame)
        future_changed = frame.copy()
        future_changed.loc[future_changed.index[500]:, "adj_close"] *= 2
        pd.testing.assert_frame_equal(original.iloc[:500], features(future_changed).iloc[:500])
        self.assertAlmostEqual(original["momentum_12_1"].iloc[300], frame["adj_close"].iloc[279] / frame["adj_close"].iloc[48] - 1)

    def test_live_capture_is_immutable_idempotent_and_not_backdated(self):
        snapshot = self.snapshot()
        self.assertEqual(self.capture(snapshot), 5)
        self.assertEqual(self.capture(snapshot), 0)
        forecast = self.store.list("forecast")[0]
        self.assertEqual(forecast["entrySession"], "2026-09-08")
        self.assertIsNone(forecast["probability"])
        self.assertEqual(forecast["action"], "NO TRADE")
        self.assertGreater(len(self.store.lineage(forecast["id"])), 5)
        with self.assertRaises(sqlite3.IntegrityError), self.store.connect() as db:
            db.execute("UPDATE records SET payload='{}' WHERE kind='forecast'")

    def test_stale_or_incomplete_snapshot_does_not_create_forecasts(self):
        snapshot = self.snapshot()
        with patch("app.services.evidence_research.completed_session", return_value="2026-09-08"):
            self.assertEqual(capture_forecasts(self.store, snapshot, snapshot_observations(self.store, snapshot)), 0)
        snapshot["coveragePct"] = 50
        self.assertEqual(self.capture(snapshot), 0)

    def test_forward_scoring_uses_exact_sessions_and_is_idempotent(self):
        before = self.snapshot()
        self.capture(before)
        with patch("app.services.evidence_research.completed_session", return_value="2026-09-04"):
            self.assertEqual(score_forward(self.store, before)["scored"], 0)
        after = self.snapshot(now="2026-09-09T12:00:00+00:00")
        with patch("app.services.evidence_research.completed_session", return_value="2026-09-08"):
            self.assertEqual(score_forward(self.store, after)["scored"], 1)
            self.assertEqual(score_forward(self.store, after)["scored"], 0)
        outcome = self.store.list("outcome")[0]
        day = self.stock.loc["2026-09-08"]
        expected = day["Close"] / day["Open"] - 1
        self.assertAlmostEqual(outcome["netReturnPct"], (expected - 0.0025) * 100, places=5)
        self.assertAlmostEqual(outcome["netExcessPct"], -0.25, places=5)

    def test_missing_entry_session_blocks_scoring_instead_of_sliding_entry(self):
        self.capture(self.snapshot())
        after = self.snapshot(now="2026-09-10T12:00:00+00:00", stock=self.stock.drop(pd.Timestamp("2026-09-08")))
        with patch("app.services.evidence_research.completed_session", return_value="2026-09-09"):
            result = score_forward(self.store, after)
        self.assertEqual(result["scored"], 0)
        self.assertEqual(result["blocked"], 1)

    def test_split_adjustment_uses_same_basis_for_entry_and_exit(self):
        frame = self.stock.copy()
        frame.loc[frame.index >= "2026-09-09", ["Open", "High", "Low", "Close"]] /= 2
        frame["Adj Close"] = self.stock["Close"] / 2
        snapshot = self.snapshot(now="2026-09-10T12:00:00+00:00", stock=frame)
        adjusted = load_bars(self.store, snapshot["id"])["AAPL"]
        computed = adjusted.loc["2026-09-09", "adj_close"] / adjusted.loc["2026-09-08", "adj_open"] - 1
        expected = self.stock.loc["2026-09-09", "Close"] / self.stock.loc["2026-09-08", "Open"] - 1
        self.assertAlmostEqual(computed, expected)

    def test_diagnostics_reserve_holdout_and_register_every_variant_once(self):
        snapshot = self.snapshot()
        result = validate_baselines(self.store, snapshot, {"spreadBps": 10, "slippageBps": 10, "feesBps": 5}, top_k=1)
        self.assertEqual(result["registryCount"], 25)
        validate_baselines(self.store, snapshot, {"spreadBps": 10, "slippageBps": 10, "feesBps": 5}, top_k=1)
        self.assertEqual(self.store.count("trial"), 25)
        for trial in self.store.list("trial"):
            self.assertFalse(trial["holdoutTouched"])
            self.assertEqual(trial["verdict"], "INCONCLUSIVE")
            self.assertIsNone(trial["deflatedSharpe"])
            previous_exit = ""
            for period in trial["periods"]:
                self.assertLess(period["exitSession"], result["holdoutStart"])
                self.assertLess(period["decisionSession"], period["entrySession"])
                self.assertGreater(period["entrySession"], previous_exit)
                previous_exit = period["exitSession"]
        with patch("app.evidence_api.EvidenceStore", return_value=self.store):
            client = TestClient(app)
            report = client.get(f"/api/v1/evidence/trials/{trial['id']}?format=markdown")
            self.assertEqual(report.status_code, 200)
            self.assertIn("INCONCLUSIVE", report.text)
            self.assertIn(snapshot["id"], report.text)
            self.assertTrue(report.headers["content-type"].startswith("text/markdown"))

    def test_metrics_include_first_loss_and_costs(self):
        report = metrics([-0.1, 0.01], [0, 0], 0.0025, 5)
        self.assertEqual(report["maxDrawdownPct"], -10.25)
        self.assertAlmostEqual(report["grossReturnPct"] - report["netReturnPct"], 0.25)
        low, high = wilson(20, 20)
        self.assertLess(low, 100)
        self.assertEqual(high, 100)
        self.assertIsNone(wilson(0, 0))

    def test_health_does_not_treat_tickers_or_overlapping_dates_as_independent(self):
        for key, ticker, entry, exit_ in [("a", "A", "2026-09-01", "2026-09-08"),
                                         ("b", "B", "2026-09-01", "2026-09-08"),
                                         ("c", "A", "2026-09-02", "2026-09-09")]:
            self.store.put("forecast", {"id": key, "createdAt": utc_now()})
            self.store.put("outcome", {"id": key, "forecastId": key, "ticker": ticker, "horizonDays": 5,
                                        "entrySession": entry, "exitSession": exit_, "netExcessPct": 1})
        row = next(h for h in model_health(self.store)["horizons"] if h["horizonDays"] == 5)
        self.assertEqual(row["scored"], 3)
        self.assertEqual(row["independentBlocks"], 1)
        self.assertIsNone(row["brierScore"])

    def test_duplicate_jobs_rejected_and_failure_reported(self):
        request = CommandRequest(command="validate")
        job = create_job(self.store, request)
        with self.assertRaises(HTTPException):
            create_job(self.store, request)
        run_command(self.store, job, request)
        self.assertEqual(self.store.jobs()[0]["status"], "failed")
        self.assertIn("No stored market data", self.store.jobs()[0]["detail"])
        self.assertIsInstance(create_job(self.store, request), str)

    def test_read_service_does_not_request_a_write_lock_during_ingestion(self):
        with self.store.connect() as writer:
            writer.execute("BEGIN IMMEDIATE")
            reader = EvidenceStore(self.store.path)
            self.assertEqual(reader.count("forecast"), 0)

    def test_api_reads_are_offline_and_journal_survives_reopening_store(self):
        snapshot = self.snapshot()
        self.capture(snapshot)
        forecast = self.store.list("forecast")[0]
        with patch("app.evidence_api.EvidenceStore", return_value=self.store), \
             patch("app.evidence_api.ingest", side_effect=AssertionError("Reads must not fetch data")):
            client = TestClient(app)
            for path in ["", "/journal", "/ticker/AAPL", f"/lineage/{forecast['id']}"]:
                response = client.get("/api/v1/evidence" + path)
                self.assertEqual(response.status_code, 200, response.text)
            response = client.post("/api/v1/evidence/journal", json={"forecastId": forecast["id"], "note": "Synthetic test thesis", "decision": "watch"})
            self.assertEqual(response.status_code, 201)
            self.assertEqual(client.post("/api/v1/evidence/journal", json={"forecastId": "missing", "note": "test"}).status_code, 404)
            self.assertEqual(client.post("/api/v1/evidence/journal", json={"forecastId": forecast["id"], "note": " "}).status_code, 422)
        self.assertEqual(EvidenceStore(self.store.path).list("note")[0]["note"], "Synthetic test thesis")

    def test_input_validation(self):
        for values in [{"command": "refresh", "tickers": ["AAPL<script>"]},
                       {"command": "validate", "spreadBps": -1}, {"command": "validate", "feesBps": float("nan")}]:
            with self.assertRaises(ValidationError):
                CommandRequest(**values)

    def test_selected_snapshot_can_return_to_an_existing_universe(self):
        first = self.snapshot()
        revised = self.stock.copy()
        revised.loc["2020-01-02", "Adj Close"] *= 0.999
        second = self.snapshot(stock=revised)
        self.assertNotEqual(first["id"], second["id"])
        with self.store.connect() as db:
            db.execute("INSERT INTO settings VALUES ('active_snapshot', ?)", (first["id"],))
        self.assertEqual(overview(self.store)["dataHealth"]["snapshot"]["id"], first["id"])


if __name__ == "__main__":
    unittest.main()
