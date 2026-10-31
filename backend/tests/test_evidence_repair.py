import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch
import pandas as pd
from fastapi import HTTPException

from app.services.evidence_store import EvidenceStore,identity,utc_now
from app.services.evidence_data import ingest,load_bars
from app.services.evidence_repair import repair_prices,classify
from app.evidence_api import CommandRequest,create_job
from tests.test_evidence import synthetic_frame


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=EvidenceStore(Path(self.temp.name)/'repair.sqlite3')
        self.frame=synthetic_frame(end='2026-09-04');bad=self.frame.drop(self.frame.index[-2])
        self.bad=bad
        self.snapshot=ingest(self.store,['AAPL','MSFT'],provider=lambda *a:pd.concat({'SPY':self.frame,'AAPL':bad,'MSFT':bad},axis=1),now=datetime(2026,9,5,12,tzinfo=timezone.utc))
    def tearDown(self):self.temp.cleanup()
    def run_repair(self,**kwargs):
        with patch('app.services.evidence_repair.completed_session',return_value='2026-09-04'):
            return repair_prices(self.store,self.snapshot,**kwargs)
    def test_public_repair_only_failed_selected_symbol_preserves_scope_and_original(self):
        calls=[]
        def public(symbols,start,end):calls.append(symbols);return self.frame
        with patch('app.services.evidence_repair.adjusted_price_fallback') as secondary:
            result=self.run_repair(limit=1,public_provider=public,secondary=secondary)
        self.assertEqual(calls,[['AAPL']]);secondary.assert_not_called()
        self.assertEqual(result['universe'],['AAPL','MSFT']);self.assertEqual(result['scope'],self.snapshot['scope'])
        self.assertEqual(result['repair']['repaired'],['AAPL']);self.assertEqual(result['repair']['unattempted'],['MSFT'])
        self.assertEqual(len(load_bars(self.store,self.snapshot['id'],'AAPL')['AAPL']),next(q['rows'] for q in self.snapshot['symbols'] if q['ticker']=='AAPL'))
        self.assertEqual(len(load_bars(self.store,result['id'],'AAPL')['AAPL']),next(q['rows'] for q in self.snapshot['symbols'] if q['ticker']=='SPY'))
        self.assertEqual(result['ready'],2)
    def test_fmp_whole_series_repair_after_public_failure_has_dated_attempts(self):
        def secondary(store,ticker,start,end):
            source={'id':identity(['fixture',ticker]),'createdAt':utc_now(),'sourceUrl':'https://provider.test/prices','status':'ready','provider':'fmp'}
            store.put('public_capture',source)
            return self.frame,[source]
        result=self.run_repair(limit=1,public_provider=lambda *a:pd.DataFrame(),secondary=secondary)
        self.assertEqual(result['repair']['repaired'],['AAPL'])
        row=next(q for q in result['symbols'] if q['ticker']=='AAPL');self.assertTrue(row['source'].startswith('FMP'))
        attempt=self.store.get('price_repair_attempt',result['repair']['attemptIds'][0]);self.assertTrue(attempt['adopted'])
        self.assertEqual(attempt['classification'],['historical_session_gaps'])
    def test_bad_candidates_never_replace_original_or_relax_gate(self):
        result=self.run_repair(limit=1,public_provider=lambda *a:self.bad,secondary=lambda *a:(pd.DataFrame(),[]))
        self.assertFalse(result['repair']['repaired'])
        self.assertEqual(next(q for q in result['symbols'] if q['ticker']=='AAPL'),next(q for q in self.snapshot['symbols'] if q['ticker']=='AAPL'))
        pd.testing.assert_frame_equal(load_bars(self.store,result['id'],'AAPL')['AAPL'],load_bars(self.store,self.snapshot['id'],'AAPL')['AAPL'])
    def test_stale_snapshot_and_invalid_limit_reject_before_network(self):
        with patch('app.services.evidence_repair.completed_session',return_value='2026-09-08'):
            with self.assertRaisesRegex(ValueError,'Refresh the active universe'):repair_prices(self.store,self.snapshot)
        with self.assertRaises(ValueError):self.run_repair(limit=101)
    def test_deadline_records_unattempted_instead_of_extra_requests(self):
        with patch('app.services.evidence_repair.time.monotonic',side_effect=[0,601]):
            result=self.run_repair(public_provider=lambda *a:self.fail('Unexpected provider work'))
        self.assertEqual(result['repair']['attempted'],[]);self.assertEqual(result['repair']['unattempted'],['AAPL','MSFT'])
    def test_repair_job_cooldown_and_bounded_request(self):
        request=CommandRequest(command='repair-data',repairLimit=60)
        key=create_job(self.store,request);self.store.job_update(key,'completed','fixture completion',{})
        with self.assertRaises(HTTPException) as error:create_job(self.store,request)
        self.assertEqual(error.exception.status_code,429)
        self.assertEqual(CommandRequest(command='refresh').repairLimit,60)
    def test_reason_classification_does_not_assert_short_listing_identity(self):
        labels=classify({'issues':['Fewer than 253 observations for baseline features','1 adjusted moves over 50%','Latest completed session 2026-09-04 is missing']})
        self.assertEqual(set(labels),{'insufficient_history','large_adjusted_moves_review','latest_session_missing'})

    def test_repair_receipts_resolve_metadata_without_raw_provider_bodies(self):
        from app.services.evidence_repair import repair_receipts
        result=self.run_repair(limit=1,public_provider=lambda *a:self.frame,secondary=lambda *a:self.fail('Unexpected FMP'))
        receipts=repair_receipts(self.store,result)
        self.assertEqual(len(receipts),1);self.assertEqual(receipts[0]['ticker'],'AAPL')
        source=receipts[0]['sources'][0]
        self.assertEqual(source['provider'],'yahoo');self.assertIsNotNone(source['createdAt'])
        self.assertNotIn('data',source);self.assertNotIn('apikey',source['sourceUrl'])
