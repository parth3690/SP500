"""Freshness recovery uses temporary stores and mocked providers, never live market data."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fastapi import BackgroundTasks

import test_evidence as fixtures
from app.evidence_api import CommandRequest, create_job, latest_snapshot, needs_refresh, run_command, sync_evidence
from app.services.evidence_decisions import evaluate_decisions


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.EvidenceTests()
        self.fixture.setUp()
        self.store = self.fixture.store
        self.snapshot = self.fixture.snapshot()
        self.select(self.snapshot)

    def tearDown(self):
        self.fixture.tearDown()

    def select(self, snapshot):
        with self.store.connect() as db:
            db.execute("INSERT INTO settings VALUES ('active_snapshot', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (snapshot["id"],))

    def sync(self, expected="2026-09-09"):
        background = BackgroundTasks()
        with patch("app.evidence_api.EvidenceStore", return_value=self.store), \
             patch("app.evidence_api.completed_session", return_value=expected):
            result = sync_evidence(background)
        return result, background.tasks

    def test_completed_session_change_and_delayed_benchmark_require_refresh(self):
        self.assertFalse(needs_refresh(self.snapshot, "2026-09-04"))
        self.assertTrue(needs_refresh(self.snapshot, "2026-09-09"))
        delayed = dict(self.snapshot, asOf="2026-09-09")
        self.assertTrue(needs_refresh(delayed, "2026-09-09"))

    def test_current_assessment_does_not_create_a_fetch_or_job(self):
        evaluate_decisions(self.store, self.snapshot)
        result, tasks = self.sync("2026-09-04")
        self.assertEqual(result["status"], "current")
        self.assertEqual(tasks, [])
        self.assertEqual(self.store.jobs(), [])

    def test_stale_snapshot_queues_only_one_job_across_windows(self):
        first, tasks = self.sync()
        second, duplicate_tasks = self.sync()
        self.assertEqual(first["status"], "running")
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(duplicate_tasks, [])
        request = tasks[0].args[-1]
        self.assertEqual(request.command, "refresh")
        self.assertTrue(request.useActiveUniverse)

    def test_missing_assessment_analyzes_fresh_prices_without_fetching(self):
        result, tasks = self.sync("2026-09-04")
        self.assertEqual(result["status"], "running")
        self.assertEqual(tasks[0].args[-1].command, "analyze")

    def test_automatic_retry_is_bounded_but_manual_refresh_is_allowed(self):
        result, _ = self.sync()
        self.store.job_update(result["id"], "failed", "Provider failed")
        retry, tasks = self.sync()
        self.assertEqual(retry["status"], "cooldown")
        self.assertGreater(retry["retryAfterSeconds"], 0)
        self.assertLessEqual(retry["retryAfterSeconds"], 900)
        self.assertEqual(tasks, [])
        manual = create_job(self.store, CommandRequest(command="refresh", useActiveUniverse=True))
        self.assertNotEqual(result["id"], manual)

    def test_delayed_completed_refresh_does_not_loop_on_every_poll(self):
        result, _ = self.sync()
        self.store.job_update(result["id"], "completed", "Feed has not published latest bars")
        retry, tasks = self.sync()
        self.assertEqual(retry["status"], "cooldown")
        self.assertEqual(tasks, [])

    def test_expired_job_is_recovered_instead_of_polling_forever(self):
        first, _ = self.sync()
        old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        with self.store.connect() as db:
            db.execute("UPDATE jobs SET updated_at=? WHERE id=?", (old, first["id"]))
        recovered, tasks = self.sync()
        self.assertNotEqual(first["id"], recovered["id"])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(next(j for j in self.store.jobs() if j["id"] == first["id"])["status"], "failed")

    def test_stale_analyze_fetches_active_custom_universe_and_recomputes(self):
        fresh = self.fixture.snapshot(now="2026-09-10T12:00:00+00:00")
        self.select(self.snapshot)
        request = CommandRequest(command="analyze", tickers=["WRONG"])
        key = create_job(self.store, request)
        with patch("app.evidence_api.ingest", return_value=fresh) as fetch, \
             patch("app.evidence_api.completed_session", return_value="2026-09-09"):
            run_command(self.store, key, request)
        self.assertEqual(fetch.call_args.args[1], ["AAPL"])
        self.assertEqual(latest_snapshot(self.store)["id"], fresh["id"])
        self.assertEqual(self.store.jobs()[0]["status"], "completed")
        self.assertEqual(self.store.count("decisions"), 1)

    def test_active_refresh_preserves_sp500_membership_mode(self):
        full = dict(self.snapshot, id="sp500-mode", scope="current_sp500")
        self.store.put("snapshot", full)
        self.select(full)
        request = CommandRequest(command="refresh", tickers=["WRONG"], useActiveUniverse=True)
        key = create_job(self.store, request)
        with patch("app.evidence_api.ingest", side_effect=ValueError("Synthetic provider failure")) as fetch:
            run_command(self.store, key, request)
        self.assertEqual(fetch.call_args.args[1], [])
        self.assertEqual(latest_snapshot(self.store)["id"], full["id"])
        self.assertEqual(self.store.jobs()[0]["status"], "failed")

    def test_symbol_quality_issues_do_not_cause_repeated_bulk_refreshes(self):
        degraded = dict(self.snapshot, id="degraded-symbol", symbols=[
            dict(q, status="degraded", issues=["Test historical gap"]) if q["ticker"] == "AAPL" else q
            for q in self.snapshot["symbols"]])
        self.store.put("snapshot", degraded)
        self.select(degraded)
        with patch("app.services.evidence_decisions.load_bars", return_value={}):
            evaluate_decisions(self.store, degraded)
        result, tasks = self.sync("2026-09-04")
        self.assertEqual(result["status"], "current")
        self.assertEqual(tasks, [])

    def test_empty_store_does_not_implicitly_fetch_the_whole_index(self):
        with patch("app.evidence_api.latest_snapshot", return_value=None):
            result, tasks = self.sync()
        self.assertEqual(result["status"], "empty")
        self.assertEqual(tasks, [])


if __name__ == "__main__":
    unittest.main()
