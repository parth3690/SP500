import copy
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from tests import test_terminal as fixtures
from app.services import terminal, terminal_rules, terminal_options, terminal_company, terminal_market, terminal_workspace, terminal_insiders
from app.services.evidence_data import load_bars
from app.services.evidence_decisions import decision_features
from app.alerts_api import AlertRules


def option_fixture(ticker="AAPL"):
    expiry = (datetime.now(timezone.utc).date()+timedelta(days=30)).isoformat()
    return [{"contractSymbol": f"{ticker}P100", "expiry": expiry, "side": "put", "strike": 100,
             "bid": 2, "ask": 2.1, "impliedVolatility": .6, "openInterest": 500,
             "volume": 20, "contractSize": "REGULAR", "lastTradeDate": datetime.now(timezone.utc)}], []


def company_fixture(ticker="AAPL", store=None):
    periods = []
    for i, end in enumerate(pd.date_range("2022-03-31", periods=12, freq="QE")):
        periods.append({"periodEnd": end.date().isoformat(), "availableAt": None,
                        "fields": {k: float(100+i*i) for k in terminal_company.FIELDS}})
    return list(reversed(periods)), [{"providerTime":"2026-11-01T16:00:00-05:00", "epsEstimate": 2, "epsActual": None, "surprisePct":None, "timeConfirmed":False, "availableAt":None}], []


FORM4 = """<ownershipDocument><documentType>4</documentType><issuer><issuerCik>0000320193</issuerCik><issuerName>Fixture</issuerName><issuerTradingSymbol>AAPL</issuerTradingSymbol></issuer><reportingOwner><reportingOwnerId><rptOwnerName>Fixture Officer</rptOwnerName></reportingOwnerId><reportingOwnerRelationship><isOfficer>1</isOfficer><officerTitle>CFO</officerTitle></reportingOwnerRelationship></reportingOwner><nonDerivativeTable><nonDerivativeTransaction><securityTitle><value>Common</value></securityTitle><transactionDate><value>2026-01-05</value></transactionDate><transactionCoding><transactionCode>P</transactionCode></transactionCoding><transactionAmounts><transactionShares><value>1000</value></transactionShares><transactionPricePerShare><value>20</value></transactionPricePerShare><transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts></nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""


class ExtendedTerminalTests(unittest.TestCase):
    setUpClass = classmethod(fixtures.TerminalTests.setUpClass.__func__)
    setUp = fixtures.TerminalTests.setUp

    def test_all_43_rules_are_causal_documented_and_gap_safe(self):
        frame = load_bars(self.store, self.snapshot["id"], "AAPL")["AAPL"]
        self.assertEqual(len(terminal_rules.CATALOG), 43)
        for rule in terminal_rules.CATALOG:
            with self.subTest(rule=rule["id"]):
                self.assertTrue(rule["formula"] and rule["example"] and rule["limitations"])
                full = terminal_rules.evaluate(frame, rule["id"], rule["window"], rule["threshold"])
                partial = terminal_rules.evaluate(frame.iloc[:900], rule["id"], rule["window"], rule["threshold"])
                pd.testing.assert_series_equal(full.iloc[:900], partial)
                damaged = frame.copy(); damaged.iloc[800, damaged.columns.get_loc("adj_close")] = float("nan")
                damaged_events = terminal_rules.evaluate(damaged, rule["id"], rule["window"], rule["threshold"])
                self.assertFalse(damaged_events.iloc[800:1053].any())
                self.assertFalse(full.iloc[:252].any())

    def test_rule_events_and_states_differ_and_volume_is_not_invented(self):
        frame = load_bars(self.store, self.snapshot["id"], "AAPL")["AAPL"].copy()
        frame["adj_close"] = list(range(1000, 1000+len(frame)))
        events = terminal_rules.evaluate(frame, "rsi_overbought", 5, 70)
        self.assertLessEqual(events.sum(), 1)
        frame["adj_close"] = list(range(len(frame)+1000,1000,-1))
        state = terminal_rules.evaluate(frame, "below_200", 5, 5)
        self.assertTrue(state.iloc[-20:].all())
        frame["volume"] = 0
        self.assertFalse(terminal_rules.evaluate(frame,"volume_spike",20,2).any())

    def test_cross_asset_alignment_gap_and_costs(self):
        report = terminal.study(self.store,self.snapshot,"AAPL",5,"rsi_oversold",30,125,target_ticker="MSFT",min_gap=30)
        target = load_bars(self.store,self.snapshot["id"],"MSFT")["MSFT"]
        self.assertTrue(report["periods"])
        for row in report["periods"]:
            expected = (target.loc[row["exitSession"],"adj_close"]/target.loc[row["entrySession"],"adj_open"]-1)*100
            self.assertAlmostEqual(row["netPct"],expected-1.25,places=5)
        self.assertEqual(self.store.count("forecast"),0)

    def test_pattern_matches_end_before_query_and_exports_keep_filters(self):
        report=terminal.study(self.store,self.snapshot,"AAPL",5,"rsi_oversold",30,25,window=20,mode="patterns",excluded_years=[2020],grouping="half_month")
        self.assertTrue(report["matches"]["matches"])
        for row in report["periods"]:
            self.assertLess(row["exitSession"],report["matches"]["queryStart"])
            self.assertNotEqual(row["entrySession"][:4],"2020")
        self.assertEqual(len(report["seasonality"]),24)
        self.assertEqual(report["params"]["excludedYears"],[2020])
        self.assertFalse(report["holdoutTouched"])
        self.assertEqual(len(report["quant"]["rules"]),43)

    def test_breadth_ranks_reuse_canonical_features(self):
        result=terminal_market.overview(self.store,self.snapshot,["AAPL","MSFT"],5)
        frames=load_bars(self.store,self.snapshot["id"])
        expected={}
        for ticker in ("AAPL","MSFT"):
            f=decision_features(frames[ticker],frames["SPY"]).iloc[-1]
            expected[ticker]=f.relative63/max(f.volatility63,.1)
        self.assertEqual(sorted(result["rotation"],key=lambda r:r["rank"])[0]["ticker"],max(expected,key=expected.get))
        self.assertEqual(result["history"][-1]["evaluated"],2)
        self.assertEqual(result["ratios"][0]["value"],None)
        self.assertEqual(result,terminal_market.overview(self.store,self.snapshot,["AAPL","MSFT"],5))

    def test_breadth_api_accepts_each_supported_query_span(self):
        params = {"dataVersion": self.snapshot["id"], "tickers": "AAPL,MSFT"}
        for span in (5, 10, 20, 63):
            with self.subTest(span=span):
                response = self.client.get("/api/v1/terminal/market", params={**params, "span": str(span)})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["params"]["span"], span)
                self.assertEqual(len(result["history"]), span + 1)
                self.assertEqual(result, terminal_market.overview(self.store, self.snapshot, ["AAPL", "MSFT"], span))
                self.assertEqual(result["tradeAction"], "NO TRADE")
                self.assertIsNone(result["probability"])
        default = self.client.get("/api/v1/terminal/market", params=params)
        self.assertEqual(default.status_code, 200, default.text)
        self.assertEqual(default.json()["params"]["span"], 20)
        self.assertEqual(self.store.count("forecast"), 0)

    def test_breadth_api_rejects_unsupported_query_spans_before_computing(self):
        with patch.object(terminal_market, "overview", side_effect=AssertionError("Invalid span reached computation")):
            for span in ("0", "-1", "6", "21", "64", "20.5", "invalid", ""):
                with self.subTest(span=span):
                    response = self.client.get("/api/v1/terminal/market", params={"dataVersion": self.snapshot["id"], "span": span})
                    self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.store.count("terminal_market"), 0)

    def test_options_book_screen_archive_and_unknown_clocks(self):
        with patch.object(terminal_options,"fetch_chain",side_effect=lambda t:option_fixture(t)):
            first=terminal_options.refresh(self.store,"AAPL")
            second=terminal_options.refresh(self.store,"AAPL")
        result=terminal_options.view(self.store,"AAPL")
        self.assertEqual(result["book"][0]["putOI"],500)
        candidate=result["premium"][0]
        self.assertTrue(candidate["matches"])
        self.assertFalse(candidate["eligible"])
        self.assertEqual(candidate["creditAfterFee"],199)
        self.assertEqual(candidate["cashSecuredPutMaxLoss"],9801)
        self.assertIsNone(candidate["quoteAt"])
        self.assertIsNone(candidate["oiAsOf"])
        self.assertIsNone(candidate["ivRank"])
        self.assertEqual(result["flow"][0]["oiChange"],0)
        self.assertEqual(terminal_options.view(self.store,"AAPL",first["id"])["snapshot"]["id"],first["id"])
        with self.assertRaises(ValueError): terminal_options.view(self.store,"MSFT",second["id"])

    def test_bad_option_spread_and_multiplier_fail_screen(self):
        rows,_=option_fixture(); rows[0].update(bid=3,ask=2,contractSize="UNKNOWN")
        with patch.object(terminal_options,"fetch_chain",return_value=(rows,[])):
            terminal_options.refresh(self.store,"AAPL")
        r=terminal_options.view(self.store,"AAPL")["premium"][0]
        self.assertFalse(r["matches"])
        self.assertIsNone(r["mark"])
        self.assertIsNone(r["cashSecuredPutMaxLoss"])

    def test_option_debit_scenarios_and_duplicate_contract_rejection(self):
        rows,_=option_fixture()
        with patch.object(terminal_options,"fetch_chain",return_value=(rows,[])):
            terminal_options.refresh(self.store,"AAPL")
        candidate=terminal_options.view(self.store,"AAPL",lens="debit",min_iv=70)["premium"][0]
        self.assertTrue(candidate["matches"])
        self.assertEqual(candidate["longOptionMaxLoss"],211)
        self.assertAlmostEqual(candidate["longOptionBreakeven"],97.89)
        with patch.object(terminal_options,"fetch_chain",return_value=(rows+rows,[])):
            duplicate=terminal_options.refresh(self.store,"AAPL")
        self.assertEqual(duplicate["contracts"],[])
        self.assertEqual(duplicate["rejected"],2)

    def test_bounded_price_reads_keep_exact_source_values(self):
        full=load_bars(self.store,self.snapshot["id"],"AAPL")["AAPL"]
        first=full.index[-300].date().isoformat()
        bounded=load_bars(self.store,self.snapshot["id"],"AAPL",start=first)["AAPL"]
        pd.testing.assert_frame_equal(bounded,full.loc[first:])

    def test_company_gaps_and_capture_estimate_revisions(self):
        periods,earnings,failures=company_fixture()
        with patch.object(terminal_company,"fetch_company",return_value=(periods,copy.deepcopy(earnings),failures)):
            original=terminal_company.refresh(self.store,"AAPL")
        changed=copy.deepcopy(earnings);changed[0]["epsEstimate"]=3
        with patch.object(terminal_company,"fetch_company",return_value=(periods[:1]+periods[2:],changed,failures)):
            newer=terminal_company.refresh(self.store,"AAPL")
        self.assertEqual(newer["earnings"][0]["estimateCaptureChange"],1)
        self.assertEqual(newer["priorCapture"],original["id"])
        self.assertIsNone(terminal_company.boards(self.store,["AAPL"],"quarter")["rows"][0]["metrics"]["revenue"])

    def test_company_growth_missing_bases_and_immutable_capture(self):
        with patch.object(terminal_company,"fetch_company",side_effect=company_fixture):
            original=terminal_company.refresh(self.store,"AAPL")
        self.assertTrue(original["displayOnly"])
        self.assertFalse(original["publicationTimeKnown"])
        report=terminal_company.boards(self.store,["AAPL","NVDA"],"ttm")
        self.assertIsNotNone(report["rows"][0]["metrics"]["revenue"])
        self.assertTrue(all(v is None for v in report["rows"][1]["metrics"].values()))
        self.assertIsNone(original["earnings"][0]["epsActual"])

    def test_workspace_conflict_and_revision_history(self):
        lists=[{"id":"test","name":"My research","tickers":["AAPL"]}]
        self.assertEqual(terminal_workspace.workspace(self.store)["revision"],0)
        original=terminal_workspace.save_workspace(self.store,0,lists,["history"])
        changed=terminal_workspace.save_workspace(self.store,1,[],[])
        self.assertEqual(changed["revision"],2)
        with self.assertRaises(ValueError): terminal_workspace.save_workspace(self.store,1,lists,[])
        self.assertEqual(self.store.get("terminal_workspace",original["id"])["lists"],lists)
        response=self.client.post("/api/v1/terminal/workspace",json={"revision":1,"lists":lists,"pins":[]})
        self.assertEqual(response.status_code,409)
        self.assertEqual(self.client.post("/api/v1/terminal/workspace",json={"revision":2,"lists":[{**lists[0],"tickers":["BAD!"]}],"pins":[]}).status_code,422)

    def test_alerts_deduplicate_and_reads_do_not_acknowledge(self):
        with patch.object(terminal.research,"fetch_ticker_info",return_value={"trailingPE":20,"fieldSources":{"trailingPE":"Fixture"}}):
            terminal.refresh_fundamentals(self.store,"AAPL")
        rules=AlertRules().model_dump()
        first=terminal_workspace.scan(self.store,self.snapshot,["AAPL"],rules)
        self.assertGreater(first["newEvents"],0)
        second=terminal_workspace.scan(self.store,self.snapshot,["AAPL"],rules)
        self.assertEqual(second["newEvents"],0)
        events=self.client.get("/api/v1/terminal/events").json()["events"]
        self.assertFalse(any(e["seen"] for e in events))
        self.client.post("/api/v1/terminal/events/seen",json={"ids":[events[0]["id"]]})
        self.assertTrue(self.client.get("/api/v1/terminal/events").json()["events"][0]["seen"])

    def test_form4_unverified_receipt_units_and_unsafe_xml(self):
        url="https://www.sec.gov/Archives/edgar/data/320193/000032019326000001/form4.xml"
        result=terminal_insiders.parse_and_store(self.store,FORM4,url,"2026-01-07")
        self.assertEqual(result["transactions"][0]["notional"],20000)
        self.assertFalse(result["verified"])
        self.assertIsNone(result["availableAt"])
        self.assertTrue(result["owners"][0]["officer"])
        for xml in ("<!DOCTYPE x>"+FORM4, FORM4.replace("<documentType>4", "<documentType>3")):
            with self.assertRaises(ValueError): terminal_insiders.parse_and_store(self.store,xml,url,"2026-01-07")
        self.assertEqual(self.store.count("terminal_form4"),1)

    def test_empty_scope_and_provider_failure_never_fabricate(self):
        self.assertEqual(self.client.get("/api/v1/terminal?tickers=").json()["status"],"empty")
        with patch.object(terminal_options,"fetch_chain",side_effect=RuntimeError("Provider outage")):
            self.assertEqual(self.client.post("/api/v1/terminal/options/AAPL").status_code,503)
        self.assertIsNone(self.client.get("/api/v1/terminal/options/AAPL").json()["snapshot"])
        self.assertEqual(self.client.get("/api/v1/terminal/options/compare?tickers=A,B,C,D,E").status_code,422)


if __name__ == "__main__":
    unittest.main()
