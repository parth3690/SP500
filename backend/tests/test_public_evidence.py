"""Provider schema, clock and failure tests. Synthetic values are not investment evidence."""
import copy
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services.evidence_store import EvidenceStore
from app.services import public_evidence as public, terminal_company, terminal_insiders, evidence_data
from tests.test_terminal_extended import FORM4


class PublicEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=EvidenceStore(Path(self.temp.name)/'sources.sqlite3')
        self.env=patch.dict(os.environ,{'FMP_API_KEY':'fixture-private-key','SEC_USER_AGENT':''});self.env.start()
        public._COOLDOWN.clear()
    def tearDown(self):
        self.env.stop();self.temp.cleanup()
    def stream(self,code,data):
        @contextmanager
        def response(*args,**kwargs):
            yield httpx.Response(code,json=data,request=httpx.Request('GET','https://provider.test'))
        return response
    def raw(self,endpoint,data,provider='fmp',reason=None):
        return {'id':public.identity([endpoint,data,reason]),'key':'fixture','createdAt':'2026-10-20T12:00:00+00:00',
                'sourceUrl':'https://provider.test/'+endpoint,'provider':provider,'endpoint':endpoint,
                'status':'ready' if data else 'unavailable','reason':reason,'data':data,'displayOnly':True}
    def test_capture_caches_success_and_never_persists_credentials(self):
        with patch.object(public.httpx,'stream',side_effect=self.stream(200,[{'symbol':'AAPL','date':'2026-06-30'}])) as get:
            first=public.capture(self.store,'fmp','earnings',{'symbol':'AAPL'})
            again=public.capture(self.store,'fmp','earnings',{'symbol':'AAPL'})
        self.assertEqual(get.call_count,1);self.assertEqual(first,again)
        self.assertNotIn('fixture-private-key',json.dumps(self.store.list('public_capture')))
        self.assertNotIn('apikey',first['sourceUrl']);self.assertIsNone(first['availableAt'])
        self.assertFalse(first['historicalUseAllowed'])
    def test_access_denial_is_dated_and_not_retried_or_bypassed(self):
        with patch.object(public.httpx,'stream',side_effect=self.stream(403,{'error':'denied'})) as get:
            first=public.capture(self.store,'fmp','earnings',{'symbol':'AAPL'})
            again=public.capture(self.store,'fmp','earnings',{'symbol':'AAPL'})
        self.assertEqual(get.call_count,1);self.assertEqual(first,again)
        self.assertIn('HTTP 403',first['reason']);self.assertIsNotNone(first['createdAt'])
    def test_server_failure_retries_once_then_caches_reason(self):
        with patch.object(public.httpx,'stream',side_effect=self.stream(503,{})) as get:
            data=public.capture(self.store,'fmp','earnings',{'symbol':'AAPL'})
        self.assertEqual(get.call_count,2);self.assertEqual(data['status'],'unavailable')
    def test_no_key_or_sec_identity_means_no_network(self):
        with patch.dict(os.environ,{'FMP_API_KEY':''}),patch.object(public.httpx,'stream') as get:
            fmp=public.capture(self.store,'fmp','earnings',{'symbol':'AAPL'})
            sec=public.capture(self.store,'sec','tickers')
        get.assert_not_called();self.assertIn('not configured',fmp['reason']);self.assertIn('SEC_USER_AGENT',sec['reason'])
    def test_rejects_non_allowlisted_source_and_secret_parameters(self):
        for provider,endpoint,params in [('fmp','options/imaginary',{}),('sec','facts:../../../env',{}),('fmp','earnings',{'apikey':'private'})]:
            with self.assertRaises(ValueError):public.capture(self.store,provider,endpoint,params)
    def test_sec_facts_exclude_ytd_foreign_units_future_and_keep_filing_date(self):
        fact={'start':'2026-01-01','end':'2026-03-31','filed':'2026-05-01','val':100,'form':'10-Q','accn':'fixture'}
        payload={'facts':{'us-gaap':{'Revenues':{'units':{'USD':[fact,{**fact,'end':'2026-06-30','val':999}], 'EUR':[{**fact,'val':888}]}},
                                  'NetIncomeLoss':{'units':{'USD':[{**fact,'filed':'2099-01-01','val':777}]}}}}}
        source=self.raw('facts',payload,'sec')
        rows=public.sec_periods(payload,source)
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['fields'],{'revenue':100})
        evidence=rows[0]['fieldEvidence']['revenue'];self.assertEqual(evidence['filedDate'],'2026-05-01');self.assertIsNone(evidence['availableAt'])
    def test_company_fmp_rejects_annual_wrong_issuer_and_currency_mix(self):
        income={'date':'2026-06-30','symbol':'AAPL','reportedCurrency':'USD','period':'Q2','revenue':100,'netIncome':20,'epsDiluted':2}
        def capture(store,provider,endpoint,params=None,**kwargs):
            if endpoint=='income-statement':return self.raw(endpoint,[income,{**income,'date':'2026-03-31','period':'FY'}, {**income,'date':'2025-12-31','symbol':'MSFT'}])
            if endpoint=='balance-sheet-statement':return self.raw(endpoint,[{**income,'reportedCurrency':'EUR','totalDebt':999}])
            if endpoint=='cash-flow-statement':return self.raw(endpoint,[{**income,'operatingCashFlow':33}])
            if endpoint=='earnings':return self.raw(endpoint,[{'symbol':'AAPL','date':'2026-07-30','epsEstimated':2,'epsActual':3}])
            return self.raw(endpoint,[])
        with patch.object(public,'resolve_cik',return_value=(None,self.raw('tickers',None,'sec','contact missing'))),patch.object(public,'capture',side_effect=capture):
            periods,events,attempts,estimates=public.company_sources(self.store,'AAPL')
        self.assertEqual(len(periods),1);self.assertEqual(periods[0]['fields']['operatingCashFlow'],33)
        self.assertNotIn('debt',periods[0]['fields']);self.assertEqual(events[0]['surprisePct'],50)
        self.assertFalse(events[0]['timeConfirmed']);self.assertIsNone(events[0]['availableAt'])
    def test_failed_company_refresh_keeps_prior_data_and_failed_attempt(self):
        good=([{'periodEnd':'2026-06-30','fields':{'revenue':100}}],[],[])
        with patch.object(terminal_company,'fetch_company',return_value=good):first=terminal_company.refresh(self.store,'AAPL')
        with patch.object(terminal_company,'fetch_company',return_value=([],[],['upstream failed'])):again=terminal_company.refresh(self.store,'AAPL')
        self.assertEqual(first['id'],again['id']);self.assertEqual(again['latestAttempt']['failures'],['upstream failed'])
        self.assertEqual(terminal_company.latest(self.store,'AAPL')['id'],first['id'])
    def test_finra_exact_session_no_short_exempt_double_count(self):
        text='Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20261019|AAPL|40|5|100|B,Q,N\n20261016|MSFT|99|0|100|Q\n'
        with patch.object(evidence_data,'completed_session',return_value='2026-10-19'),patch.object(public,'capture',return_value=self.raw('2026-10-19',text,'finra')):
            result=public.short_volume_refresh(self.store,'AAPL');absent=public.short_volume_refresh(self.store,'MSFT')
        self.assertEqual(result['row']['shortVolumePct'],40);self.assertIsNone(absent['row']);self.assertEqual(absent['asOf'],'2026-10-19')
        self.assertIsNone(result['probability']);self.assertFalse(result['historicalUseAllowed'])
    def test_macro_preserves_units_observation_date_and_nonfinite_missing(self):
        def capture(store,provider,endpoint,**kwargs):
            return self.raw(endpoint,f'observation_date,{endpoint}\n2026-10-01,42\n2026-10-19,.\n2099-01-01,999\n','fred')
        with patch.object(public,'capture',side_effect=capture):result=public.macro_refresh(self.store)
        self.assertEqual(result['rows'][0]['asOf'],'2026-10-01');self.assertEqual(result['rows'][0]['value'],42)
        self.assertEqual(result['rows'][0]['unit'],'Millions of USD');self.assertEqual(result['rows'][2]['unit'],'Billions of USD')
    def test_fmp_insiders_are_provider_reported_and_do_not_claim_derivative_filter(self):
        row={'symbol':'AAPL','transactionDate':'2026-10-01','filingDate':'2026-10-02','transactionType':'P-Purchase','securitiesTransacted':10,'price':20,
             'reportingName':'Fixture owner','typeOfOwner':'officer: CFO','acquisitionOrDisposition':'A','url':'https://www.sec.gov/Archives/edgar/data/320193/123/filing-index.htm'}
        with patch.object(public,'resolve_cik',return_value=(None,self.raw('tickers',None,'sec','contact missing'))),patch.object(public,'capture',return_value=self.raw('insider-trading/search',[row])):
            result=terminal_insiders.refresh(self.store,'AAPL')
        report=self.store.get('terminal_form4',result['reportIds'][0]);self.assertFalse(report['verified']);self.assertIsNone(report['availableAt'])
        self.assertEqual(report['transactions'][0]['notional'],200);self.assertFalse(report['derivativeClassificationKnown'])
    def test_verified_sec_receipt_keeps_acceptance_separate_from_transaction(self):
        report=terminal_insiders.parse_and_store(self.store,FORM4,'https://www.sec.gov/Archives/edgar/data/320193/123/filing.txt','2026-01-06',verified=True,accepted_at='2026-01-06T21:00:00Z',expected_ticker='AAPL')
        self.assertTrue(report['verified']);self.assertEqual(report['acceptedAt'],'2026-01-06T21:00:00Z');self.assertIsNone(report['availableAt']);self.assertEqual(report['transactions'][0]['date'],'2026-01-05')
        with self.assertRaises(ValueError):terminal_insiders.parse_and_store(self.store,FORM4,'https://www.sec.gov/Archives/edgar/data/320193/123/filing.txt','2026-01-06',expected_ticker='MSFT')
    def test_adjusted_fallback_exact_symbol_dates_and_raw_ratio(self):
        raw=[{'symbol':'AAPL','date':'2026-10-19','adjOpen':100,'adjHigh':102,'adjLow':99,'adjClose':101,'volume':1000}]
        adj=[{**raw[0],'adjClose':50.5},{**raw[0],'symbol':'MSFT','date':'2026-10-16','adjClose':999}]
        with patch.object(public,'capture',side_effect=[self.raw('raw',raw),self.raw('adjusted',adj)]):frame,sources=public.adjusted_price_fallback(self.store,'AAPL','2026-10-01','2026-10-20')
        self.assertEqual(len(frame),1);self.assertEqual(frame.iloc[0]['Close'],101);self.assertEqual(frame.iloc[0]['Adj Close'],50.5)
    def test_new_read_routes_never_call_provider_and_invalid_ticker_rejected(self):
        with patch('app.terminal_api.EvidenceStore',return_value=self.store),patch.object(public,'capture') as get:
            client=TestClient(app)
            for path in ['/macro','/activity/AAPL','/actions/AAPL','/insiders']:
                self.assertEqual(client.get('/api/v1/terminal'+path).status_code,200)
            self.assertEqual(client.post('/api/v1/terminal/insiders/INVALID_TOO_LONG/refresh').status_code,422)
        get.assert_not_called()
    def test_evidence_fallback_replaces_whole_series_and_records_provider(self):
        from tests.test_evidence import synthetic_frame
        frame=synthetic_frame(end='2026-10-19')
        captures=[self.raw('raw',[]),self.raw('adjusted',[])]
        with patch.object(evidence_data,'_download_raw_chunk',return_value=pd.DataFrame()) as primary, \
             patch.object(public,'adjusted_price_fallback',return_value=(frame,captures)) as fallback:
            result=evidence_data.ingest(self.store,['AAPL'],provider=primary,now=pd.Timestamp('2026-10-20T12:00:00Z').to_pydatetime())
        self.assertEqual(fallback.call_count,2)
        self.assertTrue(all('FMP' in r['source'] for r in result['symbols']))
        self.assertEqual(result['status'],'ready');self.assertEqual(len(result['sourceCaptures']),4)
    def test_bad_fmp_fallback_cannot_turn_missing_spy_into_prices(self):
        with patch.object(evidence_data,'_download_raw_chunk',return_value=pd.DataFrame()) as primary, \
             patch.object(public,'adjusted_price_fallback',return_value=(pd.DataFrame(),[])):
            with self.assertRaisesRegex(ValueError,'SPY benchmark data is missing'):
                evidence_data.ingest(self.store,['AAPL'],provider=primary,now=pd.Timestamp('2026-10-20T12:00:00Z').to_pydatetime())
    def test_explicit_finra_session_rejects_weekends_and_future(self):
        with patch.object(evidence_data,'completed_session',return_value='2026-10-19'),patch.object(public,'capture') as get:
            for day in ['2026-10-18','2099-01-01','invalid']:
                with self.assertRaises(ValueError):public.short_volume_refresh(self.store,'AAPL',day)
        get.assert_not_called()
    def test_corporate_actions_public_empty_fills_by_family_from_fmp(self):
        import yfinance
        instrument=unittest.mock.Mock();instrument.actions=pd.DataFrame()
        def capture(store,provider,endpoint,params):
            data=[{'symbol':'AAPL','date':'2020-08-31','numerator':4,'denominator':1}] if endpoint=='splits' else [{'symbol':'AAPL','date':'2026-08-10','dividend':.25}]
            return self.raw(endpoint,data)
        with patch.object(yfinance,'Ticker',return_value=instrument),patch.object(public,'capture',side_effect=capture):result=public.actions_refresh(self.store,'AAPL')
        self.assertEqual(len(result['rows']),2);self.assertEqual(next(r['value'] for r in result['rows'] if r['kind']=='split'),4)
        self.assertFalse(result['historicalUseAllowed']);self.assertEqual(result['sources'][0]['provider'],'yahoo')
    def test_fred_public_failure_falls_back_to_official_keyed_api_with_observation_date(self):
        def capture(store,provider,endpoint,**kwargs):
            return self.raw(endpoint,None,'fred','CSV unavailable') if provider=='fred' else self.raw(endpoint,{'observations':[{'date':'2026-10-19','value':'2.5'}]},'fred_api')
        with patch.object(public,'capture',side_effect=capture):result=public.macro_refresh(self.store)
        self.assertEqual(result['rows'][0]['asOf'],'2026-10-19');self.assertEqual(result['rows'][0]['value'],2.5)
        self.assertEqual(len(result['sources']),10);self.assertIsNone(result['rows'][0]['reason'])
    def test_macro_failed_refresh_keeps_old_observation_with_explicit_stale_reason(self):
        def valid(store,provider,endpoint,**kwargs):return self.raw(endpoint,f'observation_date,{endpoint}\n2026-10-19,42\n','fred')
        with patch.object(public,'capture',side_effect=valid):first=public.macro_refresh(self.store)
        def failed(store,provider,endpoint,**kwargs):return self.raw(endpoint,None,provider,'HTTP 503: provider request failed')
        with patch.object(public,'capture',side_effect=failed):again=public.macro_refresh(self.store)
        self.assertEqual(again['rows'][0]['value'],first['rows'][0]['value'])
        self.assertEqual(again['rows'][0]['observedAt'],first['rows'][0]['observedAt'])
        self.assertTrue(again['rows'][0]['stale']);self.assertIn('Retained previous',again['rows'][0]['reason'])
