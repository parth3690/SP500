"""Explicit bounded repair of failed daily histories; preserves scope and immutable originals."""
import time
from datetime import timedelta

import pandas as pd

from .evidence_store import identity, utc_now
from .evidence_data import PRICE_FIELDS, SOURCE, _extract, _download_raw_chunk, completed_session, load_bars, normalize_bars, persist_snapshot
from .public_evidence import adjusted_price_fallback, number, receipt

VERSION = 'daily-source-repair-v1'


def classify(quality):
    issues=quality.get('issues',[])
    result=[]
    if any('Latest completed session' in i for i in issues):result.append('latest_session_missing')
    if any('missing exchange sessions' in i for i in issues):result.append('historical_session_gaps')
    if any('invalid OHLCV' in i for i in issues):result.append('invalid_ohlcv')
    if any('adjusted moves over 50%' in i for i in issues):result.append('large_adjusted_moves_review')
    if any('Fewer than' in i for i in issues):result.append('insufficient_history')
    return result or ['missing_or_other_quality_failure']


def repair_prices(store, snapshot, limit=60, progress=lambda _:None, public_provider=_download_raw_chunk, secondary=adjusted_price_fallback):
    if not snapshot:raise ValueError('Load a price snapshot first')
    expected=completed_session()
    if snapshot['asOf'] != expected:raise ValueError('Refresh the active universe to the completed session before targeted repair')
    if not 1 <= limit <= 100:raise ValueError('Repair work limit must be 1–100 failed symbols')
    deadline=time.monotonic()+600
    health={q['ticker']:dict(q) for q in snapshot['symbols']}
    failed=[q['ticker'] for q in snapshot['symbols'] if q['status'] != 'ready']
    selected=failed[:limit]
    bars=load_bars(store,snapshot['id'])
    mapping={'open':'Open','high':'High','low':'Low','close':'Close','adj_close':'Adj Close','volume':'Volume'}
    frames={ticker:frame[list(mapping)].rename(columns=mapping).copy() for ticker,frame in bars.items()}
    captures=[]
    for key in snapshot.get('sourceCaptures',[]):
        value=store.get('public_capture',key)
        if value:captures.append(receipt(value))
    attempts=[];repaired=[];attempted=[]
    end=(pd.Timestamp(expected)+pd.Timedelta(days=1)).date().isoformat();start=snapshot['priceStart']
    for offset in range(0,len(selected),25):
        if time.monotonic()>=deadline:break
        batch=selected[offset:offset+25]
        progress(f'Targeted public repair {offset+1}–{offset+len(batch)} of {len(selected)} failed symbols')
        try:
            raw=public_provider(batch,start,end)
            if not raw.empty and len(batch)>1 and not isinstance(raw.columns,pd.MultiIndex):raise ValueError('Unlabeled batch')
        except Exception:raw=pd.DataFrame()
        for ticker in batch:
            if time.monotonic()>=deadline:break
            attempted.append(ticker)
            old=health[ticker];candidate=_extract(raw,ticker)
            clean,quality=normalize_bars(candidate,expected,start)
            captured=utc_now()
            # Persist public retry evidence with unknown/nonfinite fields explicitly missing.
            raw_rows=[]
            for timestamp,row in candidate.iterrows():
                raw_rows.append({'session':pd.Timestamp(timestamp).date().isoformat(),**{k:number(row.get(k)) for k in PRICE_FIELDS}})
            source={'key':identity([VERSION,'yahoo',ticker,start,end]),'createdAt':captured,'ingestedAt':captured,
                    'provider':'yahoo','endpoint':'daily-history-repair','sourceUrl':f'https://finance.yahoo.com/quote/{ticker}/history/',
                    'availableAt':None,'status':'ready' if raw_rows else 'unavailable','reason':None if raw_rows else 'Public retry returned no identified history',
                    'historicalUseAllowed':True,'displayOnly':False,'data':raw_rows,'version':VERSION}
            source['id']=identity(source);store.put('public_capture',source);captures.append(receipt(source))
            checks=[{'provider':'yahoo','dataVersion':source['id'],'quality':quality}]
            provider=SOURCE
            if quality['status']!='ready' and time.monotonic()<deadline:
                progress(f'Targeted FMP repair {len(attempted)}/{len(selected)}: {ticker}')
                try:
                    alternative,source_rows=secondary(store,ticker,start,end)
                    captures.extend(source_rows)
                    alternate,alternate_quality=normalize_bars(alternative,expected,start)
                    checks.append({'provider':'fmp','dataVersions':[s['id'] for s in source_rows],'quality':alternate_quality})
                    if alternate_quality['status']=='ready':
                        clean,quality,provider=alternate,alternate_quality,'FMP non-split raw + dividend-adjusted EOD'
                except Exception:
                    checks.append({'provider':'fmp','status':'unavailable','reason':'Dated source or normalization failed; original preserved'})
            adopted=quality['status']=='ready'
            if adopted:
                frames[ticker]=clean;health[ticker]={'ticker':ticker,'source':provider,**quality};repaired.append(ticker)
            attempt={'createdAt':captured,'ticker':ticker,'baseDataVersion':snapshot['id'],'version':VERSION,
                     'originalQuality':old,'classification':classify(old),'checks':checks,'adopted':adopted,
                     'reason':None if adopted else 'Neither provider passed all original quality checks; original series and gates retained'}
            attempt['id']=identity(attempt);store.put('price_repair_attempt',attempt);attempts.append(attempt['id'])
    summary={'version':VERSION,'baseDataVersion':snapshot['id'],'createdAt':utc_now(),'limit':limit,'deadlineSeconds':600,
             'failedBefore':len(failed),'attempted':attempted,'repaired':repaired,'remaining':[t for t in failed if t not in repaired],
             'unattempted':[t for t in failed if t not in attempted],'attemptIds':attempts,'scopeChanged':False,
             'policy':'Public retry then whole-series FMP; adoption only after all original quality checks. No provider cap/access bypass.'}
    result=persist_snapshot(store,frames,[health[q['ticker']] for q in snapshot['symbols']],snapshot['universe'],snapshot.get('members',[]),
                            snapshot['scope'],expected,start,[q['ticker'] for q in snapshot['symbols']],captures,progress,repair=summary)
    with store.connect() as db:
        store.edge(db,'dataset',result['id'],'repaired_from','dataset',snapshot['id'],summary)
        for attempt in attempts:store.edge(db,'dataset',result['id'],'validated_by','price_repair_attempt',attempt)
    return result


def repair_receipts(store, snapshot):
    """Resolve only safe metadata, never raw provider bodies or credentials, for the UI."""
    rows=[]
    for key in (snapshot or {}).get('repair',{}).get('attemptIds',[])[:100]:
        attempt=store.get('price_repair_attempt',key)
        if not attempt:continue
        sources=[]
        for check in attempt['checks']:
            for source_id in ([check['dataVersion']] if check.get('dataVersion') else check.get('dataVersions',[])):
                source=store.get('public_capture',source_id)
                if source:sources.append({k:source.get(k) for k in ('id','provider','endpoint','sourceUrl','createdAt','status','reason')})
        rows.append({**attempt,'sources':sources})
    return rows
