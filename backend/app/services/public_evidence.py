"""Bounded, dated display-only provider captures. Never inputs to historical models."""
import csv
import hashlib
import io
import json
import math
import os
import time
from datetime import date, datetime, timezone, timedelta
from threading import Lock
from urllib.parse import urlencode

import httpx

from .evidence_store import identity, utc_now
from . import fund_filings

VERSION = 'public-evidence-v1'
_LOCK = Lock()
_LAST = 0.0
_COOLDOWN = {}
FMP_ENDPOINTS = {'income-statement', 'balance-sheet-statement', 'cash-flow-statement', 'earnings',
                 'analyst-estimates', 'insider-trading/search', 'dividends', 'splits',
                 'historical-price-eod/non-split-adjusted', 'historical-price-eod/dividend-adjusted'}
MACRO = {'WALCL': ('Federal Reserve total assets', 'Millions of USD', 14),
         'WTREGEN': ('Treasury General Account', 'Millions of USD', 14),
         'RRPONTSYD': ('Overnight reverse repo', 'Billions of USD', 7),
         'DGS10': ('10-year Treasury yield', 'Percent', 7),
         'T10Y2Y': ('10-year minus 2-year Treasury spread', 'Percentage points', 7)}


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def day(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except (ValueError, TypeError):
        return None


def latest(store, key):
    with store.connect() as db:
        row = db.execute("SELECT payload FROM records WHERE kind='public_capture' AND json_extract(payload,'$.key')=? ORDER BY created_at DESC,rowid DESC LIMIT 1", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def capture(store, provider, endpoint, params=None, ttl=21600):
    """Allowlisted URLs only; secrets never enter identity, payload, errors or graph."""
    global _LAST
    params = dict(params or {})
    if provider == 'fmp':
        if endpoint not in FMP_ENDPOINTS:
            raise ValueError('Unsupported FMP dataset')
        url = 'https://financialmodelingprep.com/stable/' + endpoint
    elif provider == 'sec':
        if endpoint == 'tickers':
            url = 'https://www.sec.gov/files/company_tickers.json'
        elif endpoint.startswith('facts:') and endpoint[6:].isdigit() and len(endpoint[6:]) == 10:
            url = 'https://data.sec.gov/api/xbrl/companyfacts/CIK' + endpoint[6:] + '.json'
        else:
            raise ValueError('Unsupported SEC dataset')
    elif provider == 'finra' and day(endpoint) == endpoint:
        url = 'https://cdn.finra.org/equity/regsho/daily/CNMSshvol' + endpoint.replace('-', '') + '.txt'
    elif provider == 'fred_api' and endpoint in MACRO:
        url = 'https://api.stlouisfed.org/fred/series/observations'
        params = {'series_id':endpoint,'file_type':'json','observation_start':(datetime.now(timezone.utc).date()-timedelta(days=180)).isoformat()}
    elif provider == 'fred' and endpoint in MACRO:
        url = 'https://fred.stlouisfed.org/graph/fredgraph.csv'
        params = {'id': endpoint, 'cosd': (datetime.now(timezone.utc).date()-timedelta(days=180)).isoformat()}
    else:
        raise ValueError('Unsupported public dataset')
    if any('key' in k.lower() or 'token' in k.lower() for k in params):
        raise ValueError('Credentials are server-managed')
    configured = fund_filings.contact_configured() if provider == 'sec' else bool(os.getenv('FMP_API_KEY','').strip()) if provider == 'fmp' else bool(os.getenv('FRED_API_KEY','').strip()) if provider == 'fred_api' else True
    key = identity([provider, endpoint, params, VERSION, configured])
    previous = latest(store, key)
    if previous:
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(previous['createdAt'])).total_seconds()
        if age < (ttl if previous['status'] == 'ready' else 600):
            return previous
    public_url = url + ('?' + urlencode(params) if params else '')
    result = {'key': key, 'createdAt': utc_now(), 'observedAt': None, 'availableAt': None,
              'provider': provider, 'endpoint': endpoint, 'sourceUrl': public_url, 'version': VERSION,
              'displayOnly': True, 'historicalUseAllowed': False, 'status': 'unavailable', 'reason': None, 'data': None}
    request_params = dict(params)
    if provider == 'fmp':
        api_key = os.getenv('FMP_API_KEY', '').strip()
        if not api_key:
            result['reason'] = 'FMP_API_KEY not configured'
        else:
            request_params['apikey'] = api_key
    if provider == 'fred_api':
        fred_key = os.getenv('FRED_API_KEY','').strip()
        if not fred_key: result['reason'] = 'FRED_API_KEY not configured; public CSV already attempted'
        else: request_params['api_key'] = fred_key
    if provider == 'sec' and not fund_filings.contact_configured():
        result['reason'] = 'SEC_USER_AGENT requires an application name and real contact email'
    if not result['reason']:
        with _LOCK:
            if max(_COOLDOWN.get(provider, 0), _COOLDOWN.get((provider, endpoint), 0)) > time.monotonic():
                result['reason'] = 'Provider access/rate-limit backoff active; retry after 10 minutes'
            else:
                time.sleep(max(0, .35-(time.monotonic()-_LAST)))
                _LAST = time.monotonic()
                for attempt in range(2):
                    try:
                        if provider == 'sec':
                            content = fund_filings.sec_get(url)
                        else:
                            with httpx.stream('GET', url, params=request_params, timeout=15, follow_redirects=False) as response:
                                code = response.status_code
                                if code in (401, 402, 403, 429):
                                    _COOLDOWN[provider if code == 429 else (provider, endpoint)] = time.monotonic()+600
                                    result['reason'] = f'HTTP {code}: credentials, entitlement or rate limit; no access bypass attempted'
                                    break
                                if code >= 500 and attempt == 0:
                                    time.sleep(.5)
                                    continue
                                response.raise_for_status()
                                chunks, size = [], 0
                                for chunk in response.iter_bytes():
                                    size += len(chunk)
                                    if size > 20*1024*1024:
                                        raise ValueError('size')
                                    chunks.append(chunk)
                                content = b''.join(chunks).decode('utf-8-sig')
                        result['contentHash'] = hashlib.sha256(content.encode()).hexdigest()
                        payload = content if provider in ('fred', 'finra') else json.loads(content, parse_constant=lambda _: None)
                        if provider == 'fmp' and (not isinstance(payload, list) or any(not isinstance(r, dict) for r in payload)):
                            result['reason'] = 'Provider returned an error object or unsupported schema'
                        elif not payload:
                            result['reason'] = 'Provider returned no records for this request'
                        else:
                            result.update(data=payload, status='ready', reason=None)
                        break
                    except (httpx.TimeoutException, httpx.NetworkError):
                        result['reason'] = 'Provider timeout/network failure'
                        if attempt == 0:
                            time.sleep(.5)
                            continue
                    except httpx.HTTPStatusError as exc:
                        result['reason'] = f'HTTP {exc.response.status_code}: provider request failed'
                        break
                    except Exception:
                        result['reason'] = 'Provider access, payload or size check failed; inspect source setup'
                        break
    if provider == 'fmp' and endpoint.startswith('historical-price-eod/'):
        result['displayOnly'] = False
        result['historicalUseAllowed'] = True
        result['limitations'] = ['Revised EOD prices, not original published vintages; session/adjustment quality checks required before historical use.']
    result['ingestedAt'] = utc_now()
    result['id'] = identity(result)
    with store.connect() as db:
        store.insert(db, 'public_capture', result)
        store.edge(db, 'public_capture', result['id'], 'fetched_from' if result['data'] is not None else 'failed_check', 'source', public_url,
                   {'checkedAt': result['createdAt'], 'status': result['status'], 'reason': result['reason']})
    return result


def receipt(item):
    return {k: v for k,v in item.items() if k != 'data'}


def resolve_cik(store, ticker):
    item = capture(store, 'sec', 'tickers', ttl=86400)
    rows = item.get('data')
    if isinstance(rows, dict):
        for row in rows.values():
            if str(row.get('ticker', '')).upper().replace('.', '-') == ticker:
                return str(row['cik_str']).zfill(10), item
    return None, item


TAGS = {'revenue': ('RevenueFromContractWithCustomerExcludingAssessedTax', 'Revenues', 'SalesRevenueNet'),
        'netIncome': ('NetIncomeLoss',), 'operatingIncome': ('OperatingIncomeLoss',),
        'eps': ('EarningsPerShareDiluted',), 'operatingCashFlow': ('NetCashProvidedByUsedInOperatingActivities',),
        'cash': ('CashAndCashEquivalentsAtCarryingValue',)}


def sec_periods(payload, source):
    """Direct 60–120-day US-GAAP durations only. Never relabel YTD as quarterly."""
    periods = {}
    facts = payload.get('facts', {}).get('us-gaap', {})
    for field, tags in TAGS.items():
        unit = 'USD/shares' if field == 'eps' else 'USD'
        candidates = []
        for priority, tag in enumerate(tags):
            for value in facts.get(tag, {}).get('units', {}).get(unit, []):
                end, filed, start = day(value.get('end')), day(value.get('filed')), day(value.get('start'))
                if not end or end > datetime.now(timezone.utc).date().isoformat() or not filed or filed > datetime.now(timezone.utc).date().isoformat() or value.get('form') not in ('10-Q','10-K','10-Q/A','10-K/A'):
                    continue
                if field != 'cash' and (not start or not 60 <= (date.fromisoformat(end)-date.fromisoformat(start)).days <= 120):
                    continue
                n = number(value.get('val'))
                if n is not None:
                    candidates.append((filed, -priority, end, n, value, tag))
        for filed, _, end, n, value, tag in sorted(candidates, key=lambda v:(v[0],v[1])):
            row = periods.setdefault(end, {'periodEnd': end, 'availableAt': None, 'currency': 'USD', 'fields': {}, 'fieldEvidence': {}})
            row['fields'][field] = n
            row['fieldEvidence'][field] = {'source': 'SEC companyfacts', 'sourceUrl': source['sourceUrl'], 'dataVersion': source['id'],
                'periodStart': day(value.get('start')), 'periodEnd': end, 'filedDate': filed, 'availableAt': None,
                'accession': value.get('accn'), 'tag': tag, 'unit': unit, 'observedAt': source['createdAt'], 'historicalUseAllowed': False}
    # Instant balance facts alone do not establish a quarterly statement.
    return sorted([p for p in periods.values() if any(k != 'cash' for k in p['fields'])], key=lambda p:p['periodEnd'], reverse=True)[:16]


def company_sources(store, ticker):
    cik, index = resolve_cik(store, ticker)
    attempts, periods = [receipt(index)], []
    if cik:
        facts = capture(store, 'sec', 'facts:'+cik)
        attempts.append(receipt(facts))
        if isinstance(facts['data'], dict) and str(facts['data'].get('cik','')).zfill(10) == cik:
            periods = sec_periods(facts['data'], facts)
    # One currency per period; never combine unknown/different units or issuers.
    mapped = {p['periodEnd']:p for p in periods}
    fields = {'income-statement': {'revenue':'revenue','netIncome':'netIncome','operatingIncome':'operatingIncome','eps':'epsDiluted'},
              'cash-flow-statement': {'operatingCashFlow':'operatingCashFlow','freeCashFlow':'freeCashFlow'},
              'balance-sheet-statement': {'cash':'cashAndCashEquivalents','debt':'totalDebt'}}
    for endpoint, names in fields.items():
        if periods and all(all(p['fields'].get(k) is not None for k in names) for p in periods[:8]):
            continue
        data = capture(store, 'fmp', endpoint, {'symbol':ticker,'period':'quarter','limit':16})
        attempts.append(receipt(data))
        for item in data['data'] or []:
            end = day(item.get('date')); currency = item.get('reportedCurrency')
            if item.get('symbol') != ticker or item.get('period') not in ('Q1','Q2','Q3','Q4') or not end or end > datetime.now(timezone.utc).date().isoformat() or not currency or (day(item.get('filingDate')) and day(item.get('filingDate')) > datetime.now(timezone.utc).date().isoformat()):
                continue
            row = mapped.setdefault(end, {'periodEnd':end,'availableAt':None,'currency':currency,'fields':{},'fieldEvidence':{}})
            if row['currency'] != currency:
                continue
            for key, raw in names.items():
                n = number(item.get(raw))
                if row['fields'].get(key) is None and n is not None:
                    row['fields'][key] = n
                    row['fieldEvidence'][key] = {'source':'FMP '+endpoint,'sourceUrl':data['sourceUrl'],'dataVersion':data['id'],
                        'periodEnd':end,'filedDate':day(item.get('filingDate')),'providerAcceptedAt':item.get('acceptedDate'),
                        'availableAt':None,'unit':currency+'/share' if key=='eps' else currency,'observedAt':data['createdAt'],'historicalUseAllowed':False}
    earnings_capture = capture(store,'fmp','earnings',{'symbol':ticker,'limit':40})
    estimates = capture(store,'fmp','analyst-estimates',{'symbol':ticker,'period':'annual','page':0,'limit':5})
    attempts.extend([receipt(earnings_capture),receipt(estimates)])
    earnings=[]
    for item in earnings_capture['data'] or []:
        when=day(item.get('date'))
        if item.get('symbol') != ticker or not when: continue
        actual, estimate = number(item.get('epsActual')),number(item.get('epsEstimated'))
        earnings.append({'providerTime':when,'epsActual':actual,'epsEstimate':estimate,
            'surprisePct':(actual-estimate)/abs(estimate)*100 if actual is not None and estimate else None,
            'timeConfirmed':False,'availableAt':None,'source':'FMP earnings','sourceUrl':earnings_capture['sourceUrl'],
            'providerUpdatedDate':day(item.get('lastUpdated')),'observedAt':earnings_capture['createdAt']})
    estimates = {**estimates, 'data': [r for r in estimates['data'] or [] if r.get('symbol') == ticker and day(r.get('date'))]}
    return sorted(mapped.values(),key=lambda p:p['periodEnd'],reverse=True)[:16], earnings, attempts, estimates


def macro_refresh(store):
    rows, sources = [], []
    previous = store.list('terminal_macro',1)
    prior = {r['series']:r for r in previous[0]['rows']} if previous else {}
    today = datetime.now(timezone.utc).date()
    for series,(label,unit,max_age) in MACRO.items():
        item=capture(store,'fred',series,ttl=3600)
        sources.append(receipt(item)); observations=[]
        if isinstance(item['data'],str):
            for r in csv.DictReader(io.StringIO(item['data'])):
                d,n=day(r.get('observation_date') or r.get('DATE')),number(r.get(series))
                if d and n is not None and d <= today.isoformat():observations.append({'date':d,'value':n})
        if not observations:
            item=capture(store,'fred_api',series,ttl=3600)
            sources.append(receipt(item))
            if isinstance(item['data'],dict):
                for r in item['data'].get('observations',[]):
                    d,n=day(r.get('date')),number(r.get('value'))
                    if d and n is not None and d <= today.isoformat():observations.append({'date':d,'value':n})
        observations.sort(key=lambda x:x['date'])
        last=observations[-1] if observations else None
        if not last and prior.get(series,{}).get('value') is not None:
            rows.append({**prior[series],'stale':True,'retained':True,'status':'stale',
                         'reason':'Retained previous dated observation; latest check failed: '+(item['reason'] or 'No dated finite observations')})
            continue
        stale=not last or (today-date.fromisoformat(last['date'])).days>max_age
        rows.append({'series':series,'label':label,'unit':unit,'value':last['value'] if last else None,'asOf':last['date'] if last else None,
                     'observedAt':item['createdAt'],'availableAt':None,'sourceUrl':f'https://fred.stlouisfed.org/series/{series}',
                     'dataVersion':item['id'],'stale':stale,'status':'unavailable' if not last else 'stale' if stale else 'display_only',
                     'reason':item['reason'] or ('No dated finite observations' if not last else None),'history':observations})
    result={'createdAt':utc_now(),'version':VERSION,'rows':rows,'sources':sources,'displayOnly':True,'historicalUseAllowed':False,
            'status':'display_only' if all(r['status']=='display_only' for r in rows) else 'partial' if any(r['value'] is not None for r in rows) else 'unavailable',
            'tradeAction':'NO TRADE','probability':None,'limitations':['US series, not global liquidity or a crash forecast. Units/frequencies differ; no synthetic total.',
            'Observation date is not release time. Latest revisions only; no ALFRED vintage reconstruction.']}
    result['id']=identity(result);store.put('terminal_macro',result)
    with store.connect() as db:
        for source in sources:store.edge(db,'terminal_macro',result['id'],'derived_from','public_capture',source['id'])
        for row in rows:
            if row.get('retained'):store.edge(db,'terminal_macro',result['id'],'derived_from','public_capture',row['dataVersion'],{'retained':True})
    return result


def short_volume_refresh(store, ticker, session=None):
    from .evidence_data import completed_session, schedule
    completed = completed_session()
    session = session or completed
    if day(session) != session or session > completed or session < '2018-08-01' or schedule(session,session).empty:
        raise ValueError('Choose a completed exchange session on or after 2018-08-01')
    item = capture(store, 'finra', session, ttl=3600)
    row = None
    if isinstance(item['data'], str):
        for record in csv.DictReader(io.StringIO(item['data']), delimiter='|'):
            if record.get('Symbol') != ticker or record.get('Date') != session.replace('-',''): continue
            short, exempt, total = (number(record.get(k)) for k in ('ShortVolume','ShortExemptVolume','TotalVolume'))
            if short is None or exempt is None or total is None or not 0 <= exempt <= short <= total or total <= 0:continue
            row = {'shortVolume':short,'shortExemptVolume':exempt,'totalVolume':total,'shortVolumePct':short/total*100,
                   'market':record.get('Market'),'session':session}
    result = {'ticker':ticker,'createdAt':utc_now(),'asOf':session,'availableAt':None,'source':receipt(item),'row':row,
              'status':'display_only' if row else 'unavailable','reason':None if row else item['reason'] or 'No matching valid symbol/session row in the FINRA file',
              'displayOnly':True,'historicalUseAllowed':False,'tradeAction':'NO TRADE','probability':None,
              'limitations':['FINRA reported off-exchange short-sale volume only; excludes exchange volume.',
                             'Not blocks, short interest, net buying/selling, dealer positions or unusualness.',
                             'No alternate date or instrument substituted; publication clock unknown.']}
    result['id']=identity(result);store.put('terminal_short_volume',result)
    with store.connect() as db:store.edge(db,'terminal_short_volume',result['id'],'derived_from','public_capture',item['id'])
    return result


def actions_refresh(store, ticker):
    """Dated provider corporate actions; not an option deliverable verification engine."""
    previous = ticker_latest(store, 'terminal_actions', ticker)
    if previous and (datetime.now(timezone.utc)-datetime.fromisoformat(previous['createdAt'])).total_seconds() < 900:
        return previous
    rows, sources, failures = [], [], []
    try:
        import yfinance as yf
        actions = yf.Ticker(ticker).actions
        for timestamp, row in actions.iterrows():
            for kind, field in [('dividend','Dividends'),('split','Stock Splits')]:
                value=number(row.get(field))
                if value is not None and value>0:
                    rows.append({'kind':kind,'date':timestamp.date().isoformat(),'value':value,'unit':'split ratio' if kind=='split' else 'provider dividend currency unconfirmed',
                                 'source':'Yahoo Finance','sourceUrl':f'https://finance.yahoo.com/quote/{ticker}/history/','availableAt':None})
    except Exception:
        failures.append('Yahoo corporate actions unavailable')
    observed=utc_now()
    yahoo={'key':identity(['yahoo-actions',ticker,VERSION]),'createdAt':observed,'ingestedAt':observed,
           'provider':'yahoo','endpoint':'corporate-actions','sourceUrl':f'https://finance.yahoo.com/quote/{ticker}/history/',
           'availableAt':None,'displayOnly':True,'historicalUseAllowed':False,'data':list(rows),'version':VERSION,
           'status':'ready' if rows else 'unavailable','reason':None if rows else 'No public action rows returned'}
    yahoo['id']=identity(yahoo);store.put('public_capture',yahoo);sources.append(receipt(yahoo))
    for row in rows:row.update(observedAt=observed,dataVersion=yahoo['id'])
    for kind, endpoint in [('dividend','dividends'),('split','splits')]:
        if any(r['kind']==kind for r in rows):continue
        data=capture(store,'fmp',endpoint,{'symbol':ticker,'limit':100})
        sources.append(receipt(data))
        for item in data['data'] or []:
            d=day(item.get('date'))
            if item.get('symbol') != ticker or not d:continue
            if kind=='dividend':value=number(item.get('dividend'))
            else:
                numerator,denominator=number(item.get('numerator')),number(item.get('denominator'))
                value=numerator/denominator if numerator is not None and denominator and denominator>0 else None
            if value is None or value<=0:continue
            rows.append({'kind':kind,'date':d,'value':value,'unit':'split ratio' if kind=='split' else 'provider dividend currency unconfirmed',
                         'source':'FMP '+endpoint,'sourceUrl':data['sourceUrl'],'dataVersion':data['id'],'availableAt':None,
                         'observedAt':data['createdAt'],'declarationDate':day(item.get('declarationDate')),'paymentDate':day(item.get('paymentDate'))})
        if data['reason']:failures.append(data['reason'])
    result={'ticker':ticker,'createdAt':utc_now(),'rows':sorted(rows,key=lambda r:r['date'],reverse=True)[:200],
            'sources':sources,'failures':failures,'status':'display_only' if rows else 'unavailable','displayOnly':True,'historicalUseAllowed':False,
            'limitations':['Provider event dates, not original publication times. Historical completeness unverified.',
                           'No automatic price back-adjustment, option deliverable, ex-dividend assignment or event-clearance approval.']}
    result['id']=identity(result);store.put('terminal_actions',result)
    with store.connect() as db:
        for source in sources:store.edge(db,'terminal_actions',result['id'],'derived_from','public_capture',source['id'])
    return result


def ticker_latest(store, kind, ticker):
    with store.connect() as db:
        row=db.execute("SELECT payload FROM records WHERE kind=? AND json_extract(payload,'$.ticker')=? ORDER BY created_at DESC,rowid DESC LIMIT 1",(kind,ticker)).fetchone()
    return json.loads(row[0]) if row else None


def adjusted_price_fallback(store, ticker, start, end):
    import pandas as pd
    # Both raw and adjusted series must identify exactly the same ticker/session.
    raw=capture(store,'fmp','historical-price-eod/non-split-adjusted',{'symbol':ticker,'from':start,'to':end},ttl=900)
    adjusted=capture(store,'fmp','historical-price-eod/dividend-adjusted',{'symbol':ticker,'from':start,'to':end},ttl=900)
    def indexed(item):
        result={}
        for r in item['data'] or []:
            d=day(r.get('date'))
            if r.get('symbol') != ticker or not d or not start <= d < end:continue
            if d in result:raise ValueError('Duplicate price session')
            result[d]=r
        return result
    left,right=indexed(raw),indexed(adjusted)
    rows=[]
    for d in sorted(left.keys() & right.keys()):
        r,a=left[d],right[d]
        rows.append({'Date':d,'Open':number(r.get('adjOpen')),'High':number(r.get('adjHigh')),
                     'Low':number(r.get('adjLow')),'Close':number(r.get('adjClose')),
                     'Adj Close':number(a.get('adjClose')),'Volume':number(r.get('volume'))})
    frame=pd.DataFrame(rows).set_index('Date') if rows else pd.DataFrame()
    if not frame.empty:frame.index=pd.to_datetime(frame.index)
    return frame,[receipt(raw),receipt(adjusted)]
