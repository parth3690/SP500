import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services import fund_filings as service
from app.services.evidence_store import EvidenceStore
from app.services.fund_catalog import FUNDS
from tests.fund_fixture import submission, sec_fixture

CIK = FUNDS[0]["cik"]


class FilingParserTests(unittest.TestCase):
    def test_dollars_and_options_are_not_multiplied_by_100(self):
        report = service.parse_submission(submission(), CIK)
        self.assertEqual(report["reportedValue"], 12_000_000_000)
        self.assertEqual(report["breakdown"][1]["value"], 3_000_000_000)
        self.assertEqual(report["breakdown"][1]["weightPct"], 25)
        self.assertEqual(report["positionCount"], 3)
        self.assertTrue(report["reconciled"])

    def test_pre_2023_filings_are_in_thousands(self):
        text = submission(filed="20221115", period="20220930", rows=[("OLD UNIT", "111111111", "", 1234, 500)])
        report = service.parse_submission(text, CIK)
        self.assertEqual(report["reportedValue"], 1234000)
        self.assertEqual(report["positions"][0]["amount"], 500)
        self.assertEqual(report["positions"][0]["weightPct"], 100)

    def test_discretion_rows_aggregate_but_options_and_share_classes_remain_separate(self):
        text = submission(rows=[("ISSUER", "111111111", "", 10, 1), ("ISSUER", "111111111", "", 20, 2),
                                ("ISSUER", "111111111", "Call", 30, 3), ("ISSUER", "111111111", "Put", 40, 4)])
        report = service.parse_submission(text, CIK)
        self.assertEqual(report["entryCount"], 4)
        self.assertEqual(report["positionCount"], 3)
        non_option = next(row for row in report["positions"] if row["instrument"] == "NON_OPTION")
        self.assertEqual((non_option["value"], non_option["amount"], non_option["entries"]), (30, 3, 2))
        distinct = text.replace("<titleOfClass>COM</titleOfClass>", "<titleOfClass>CLASS A</titleOfClass>", 1)
        self.assertEqual(service.parse_submission(distinct, CIK)["positionCount"], 4)

    def test_reconciliation_failure_withholds_weights_and_size_classification(self):
        for args in [{"count": 4}, {"total": 1}]:
            report = service.parse_submission(submission(**args), CIK)
            self.assertFalse(report["reconciled"])
            self.assertIsNone(report["comparableValue"])
            self.assertTrue(all(row["weightPct"] is None for row in report["positions"]))
            self.assertIn("Reconciliation failed", " ".join(report["warnings"]))

    def test_amendments_are_not_full_portfolios_unless_restated(self):
        for amendment, full in [("NEW HOLDINGS", False), ("", False), ("RESTATEMENT", True)]:
            report = service.parse_submission(submission(form="13F-HR/A", amendment=amendment), CIK)
            self.assertEqual(report["comparableValue"] is not None, full)
            self.assertIn("shown separately", " ".join(report["warnings"]))

    def test_notice_has_no_invented_holdings(self):
        report = service.parse_submission(submission(form="13F-NT"), CIK)
        self.assertEqual(report["positions"], [])
        self.assertIsNone(report["reportedValue"])

    def test_rejects_wrong_identity_and_mismatched_metadata(self):
        text = submission()
        with self.assertRaisesRegex(ValueError, "different manager"):
            service.parse_submission(text, FUNDS[1]["cik"])
        expected = service.parse_submission(text, CIK)["filing"]
        for field, value in [("accession", f"{CIK}-26-000099"), ("reportDate", "2026-03-31"),
                              ("filedAt", "2026-08-15"), ("form", "13F-HR/A")]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "metadata"):
                service.parse_submission(text, CIK, {**expected, field: value})

    def test_rejects_malformed_or_unsafe_xml_and_invalid_values(self):
        base = submission()
        variants = [base.replace("<value>8000000000</value>", f"<value>{value}</value>")
                    for value in ("", "NaN", "Infinity", "-1", "1.5", "10000000000000000000")]
        variants += [base.replace("<edgarSubmission", "<!DOCTYPE foo [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]><edgarSubmission", 1),
                     base.replace("<cusip>111111111</cusip>", "<cusip>123</cusip>"),
                     base.replace("<putCall>Call</putCall>", "<putCall>Maybe</putCall>"),
                     base.replace("<isAmendment>false", "<isAmendment>true"),
                     base.replace("<sshPrnamtType>SH", "<sshPrnamtType>BAD"), base[:500],
                     submission(filed="20990101"), submission(filed="20260101", period="20260630")]
        for text in variants:
            with self.subTest(text=text[-100:]), self.assertRaises(ValueError):
                service.parse_submission(text, CIK)

    def test_old_quarter_amendment_does_not_displace_new_reporting_period(self):
        newest = service.parse_submission(submission(accession=f"{CIK}-26-000002"), CIK)["filing"]
        amended = service.parse_submission(submission(period="20260331", filed="20260901", form="13F-HR/A"), CIK)["filing"]
        self.assertEqual(service.sorted_filings([amended, newest])[0], newest)


class FilingServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = EvidenceStore(Path(self.tmp.name) / "evidence.sqlite3")
        env = patch.dict(os.environ, {"EVIDENCE_DB_PATH": str(self.store.path), "SEC_USER_AGENT": "SyntheticTest fixture@example.test"})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_catalog_reads_do_not_fetch_and_has_25_plus_reference(self):
        with patch.object(service, "sec_get", side_effect=AssertionError("Unexpected network")):
            data = self.client.get("/api/funds").json()
            self.assertEqual(len(data["funds"]), 26)
            self.assertTrue(all(row["summary"] is None for row in data["funds"]))
            self.assertEqual(self.client.get(f"/api/funds/{CIK}").status_code, 200)
            self.assertEqual(self.client.get("/api/funds/9999999999").status_code, 404)

    def test_refresh_stores_immutable_reports_and_lineage(self):
        with patch.object(service, "sec_get", side_effect=sec_fixture):
            first = service.refresh_fund(CIK, store=self.store)
            again = service.refresh_fund(CIK, store=self.store)
        self.assertIsNone(first["error"])
        self.assertEqual(first["report"]["id"], again["report"]["id"])
        self.assertEqual(first["report"]["createdAt"], again["report"]["createdAt"])
        self.assertEqual(len(self.store.list("fund_report")), 1)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM edges").fetchone()[0], 2)

    def test_failed_archive_retains_cached_report_and_error(self):
        with patch.object(service, "sec_get", side_effect=sec_fixture):
            first = service.refresh_fund(CIK, store=self.store)
        def blocked(url):
            if url.endswith(".txt"):
                raise ValueError("SEC archive unavailable")
            return sec_fixture(url)
        with patch.object(service, "sec_get", side_effect=blocked):
            failed = service.refresh_fund(CIK, store=self.store)
        self.assertEqual(failed["error"], "SEC archive unavailable")
        self.assertEqual(failed["report"]["id"], first["report"]["id"])
        self.assertIsNotNone(failed["checkedAt"])

    def test_invalid_identity_is_not_accepted(self):
        with patch.object(service, "sec_get", return_value=json.dumps({"cik": 1, "name": "Wrong"})):
            failed = service.refresh_fund(CIK, store=self.store)
        self.assertIn("identity", failed["error"])
        self.assertIsNone(failed["report"])

    def test_stored_import_is_withheld_if_official_index_disagrees(self):
        service.import_filing(CIK, submission(), store=self.store)
        with patch.object(service, "sec_get", side_effect=sec_fixture):
            service.refresh_index(self.store, FUNDS[0])
        detail = service.fund_detail(CIK, f"{CIK}-26-000001", store=self.store)
        self.assertIsNone(detail["report"])
        self.assertIn("differs from the SEC filing index", detail["error"])

    def test_complete_report_versions_are_retained_when_source_changes(self):
        text = submission()
        report = service.parse_submission(text, CIK)
        first = service.persist_report(self.store, CIK, report, text, "sec")
        changed = text.replace("<sshPrnamt>1000</sshPrnamt>", "<sshPrnamt>2000</sshPrnamt>")
        second = service.persist_report(self.store, CIK, service.parse_submission(changed, CIK), changed, "sec")
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(len(self.store.list("fund_report")), 2)
        self.assertEqual(service.get_report(self.store, CIK, report["filing"]["accession"])["id"], second["id"])

    def test_new_metadata_survives_first_archive_failure(self):
        def blocked(url):
            if url.endswith(".txt"):
                raise ValueError("SEC archive unavailable")
            return sec_fixture(url)
        with patch.object(service, "sec_get", side_effect=blocked):
            result = self.client.post(f"/api/funds/{CIK}/refresh", json={}).json()
        self.assertEqual(len(result["filings"]), 2)
        self.assertIsNone(result["report"])
        self.assertIn("unavailable", result["error"])

    def test_import_source_is_explicit_and_cannot_replace_sec_report(self):
        imported = service.import_filing(CIK, submission(), store=self.store)
        self.assertEqual(imported["report"]["source"], "import")
        self.assertIn("not independently", " ".join(imported["report"]["warnings"]))
        with patch.object(service, "sec_get", side_effect=sec_fixture):
            service.refresh_fund(CIK, store=self.store)
        content = sec_fixture(service.filing_url(CIK, f"{CIK}-26-000002", text=True))
        response = self.client.post(f"/api/funds/{CIK}/import", json={"content": content})
        self.assertEqual(response.status_code, 422)
        self.assertIn("cannot replace", response.json()["detail"])

    def test_invalid_import_and_unknown_accession_do_not_mutate_store(self):
        response = self.client.post(f"/api/funds/{CIK}/import", json={"content": submission(cik=FUNDS[1]["cik"])})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.store.list("fund_report"), [])
        self.assertEqual(self.client.get(f"/api/funds/{CIK}?accession={CIK}-26-000099").status_code, 404)
        self.assertEqual(self.client.post(f"/api/funds/{CIK}/refresh", json={"accession": "../bad"}).status_code, 422)

    def test_reject_import_outside_recent_window_before_persisting(self):
        rows = [service.parse_submission(submission(accession=f"{CIK}-26-{i:06d}"), CIK)["filing"] for i in range(1, 17)]
        service.save_state(self.store, CIK, {"filings": rows})
        with self.assertRaisesRegex(ValueError, "older than"):
            service.import_filing(CIK, submission(period="20260331", filed="20260515", accession=f"{CIK}-26-000017"), store=self.store)
        self.assertEqual(self.store.list("fund_report"), [])

    def test_per_fund_lock_prevents_overlapping_writes(self):
        lock = service.FUND_LOCKS[CIK]
        with lock:
            self.assertEqual(self.client.post(f"/api/funds/{CIK}/refresh", json={}).status_code, 409)

    def test_contact_and_url_validation_happen_before_network(self):
        with patch.dict(os.environ, {"SEC_USER_AGENT": "Alpha/1.0"}), patch.object(service.httpx, "stream") as stream:
            with self.assertRaisesRegex(ValueError, "SEC_USER_AGENT"):
                service.sec_get(service.filing_url(CIK, f"{CIK}-26-000001", text=True))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                service.sec_get("http://localhost/private")
            stream.assert_not_called()


if __name__ == "__main__":
    unittest.main()
