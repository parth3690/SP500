"""Labeled manual Form 4 XML receipts; no inferred trade intent or publication time."""
import hashlib
import re
from datetime import date, datetime, timezone
from lxml import etree

from .evidence_store import identity, utc_now
from .terminal_company import signed


def parse_and_store(store, xml, source_url, filed_date, *, verified=False, accepted_at=None, expected_ticker=None, expected_cik=None):
    raw = xml.encode("utf-8")
    if len(raw) > 1_000_000 or re.search(br"<!\s*(DOCTYPE|ENTITY)", raw, re.I):
        raise ValueError("Use Form 4 XML under 1 MB without document type or entity declarations")
    if not re.fullmatch(r"https://www\.sec\.gov/Archives/edgar/data/\d+/[A-Za-z0-9/._-]+", source_url):
        raise ValueError("A direct SEC Archives filing URL is required")
    filed = date.fromisoformat(filed_date)
    if filed > datetime.now(timezone.utc).date():
        raise ValueError("Claimed filing date is in the future")
    root = etree.fromstring(raw, parser=etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False))
    def text(node, path):
        return node.findtext(path, default="").strip()
    if root.tag != "ownershipDocument" or text(root, "documentType") not in ("4", "4/A"):
        raise ValueError("Only Form 4 or 4/A ownership XML is supported")
    ticker = text(root, "issuer/issuerTradingSymbol").upper().replace(".", "-")
    if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", ticker):
        raise ValueError("Filing has no supported issuer ticker")
    if expected_ticker and ticker != expected_ticker:
        raise ValueError("SEC filing issuer does not match requested ticker")
    if expected_cik and text(root, "issuer/issuerCik").zfill(10) != expected_cik.zfill(10):
        raise ValueError("SEC filing issuer CIK mismatch")
    owners = [{"name": text(n, "reportingOwnerId/rptOwnerName"), "cik": text(n, "reportingOwnerId/rptOwnerCik"),
               "officerTitle": text(n, "reportingOwnerRelationship/officerTitle"),
               "director": text(n, "reportingOwnerRelationship/isDirector") in ("1", "true"),
               "officer": text(n, "reportingOwnerRelationship/isOfficer") in ("1", "true")} for n in root.findall("reportingOwner")]
    transactions, rejected = [], 0
    for node in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        day = text(node, "transactionDate/value")
        try:
            transaction_date = date.fromisoformat(day)
            if transaction_date > filed:
                raise ValueError("Transaction after claimed filing date")
        except ValueError:
            rejected += 1
            continue
        shares, price = signed(text(node, "transactionAmounts/transactionShares/value")), signed(text(node, "transactionAmounts/transactionPricePerShare/value"))
        if shares is None or shares < 0 or (price is not None and price < 0):
            rejected += 1
            continue
        transactions.append({"date": day, "security": text(node, "securityTitle/value"), "code": text(node, "transactionCoding/transactionCode"),
                             "acquiredDisposed": text(node, "transactionAmounts/transactionAcquiredDisposedCode/value"),
                             "shares": shares, "price": price, "notional": shares*price if price is not None else None})
    result = {"ticker": ticker, "issuer": text(root, "issuer/issuerName"), "issuerCik": text(root, "issuer/issuerCik"),
              "form": text(root, "documentType"), "owners": owners, "transactions": transactions, "rejected": rejected,
              "derivativeTransactionsExcluded": len(root.findall("derivativeTable/derivativeTransaction")),
              "sourceUrl": source_url, "claimedFiledDate": filed_date, "acceptedAt": accepted_at if verified else None, "availableAt": None, "verified": verified,
              "displayOnly": True, "historicalUseAllowed": False,
              "source": "SEC verified archive download" if verified else "Manual XML import; URL, filing date and authenticity not independently verified",
              "contentHash": hashlib.sha256(raw).hexdigest(), "createdAt": utc_now(), "version": "form4-sec-v1" if verified else "form4-manual-v1"}
    result["id"] = identity([result["contentHash"], source_url, filed_date, result["version"]])
    with store.connect() as db:
        source_kind = "sec_ownership_source" if verified else "manual_source"
        store.insert(db, source_kind, {"id": result["contentHash"], "createdAt": result["createdAt"], "xml": xml, "verified": verified})
        store.insert(db, "terminal_form4", result)
        store.edge(db, "terminal_form4", result["id"], "fetched_from" if verified else "imported_from", source_kind, result["contentHash"], {"sourceUrl": source_url, "verified": verified})
    return store.get("terminal_form4", result["id"])


def refresh(store, ticker):
    """At most five recent SEC Form 4s; dated FMP disclosures if direct access fails."""
    import json
    from . import fund_filings
    from .public_evidence import resolve_cik, receipt, capture, number, day
    checked = utc_now()
    prior = [r for r in store.list('terminal_insider_refresh', 100) if r['ticker'] == ticker]
    if prior and (datetime.now(timezone.utc)-datetime.fromisoformat(prior[0]['createdAt'])).total_seconds() < 600:
        return prior[0]
    cik, index = resolve_cik(store, ticker)
    sources, reports, failures = [receipt(index)], [], []
    if cik:
        try:
            url = f'https://data.sec.gov/submissions/CIK{cik}.json'
            raw = fund_filings.sec_get(url)
            metadata = json.loads(raw)
            if str(metadata.get('cik','')).zfill(10) != cik:
                raise ValueError('CIK mismatch')
            source_id = fund_filings.source_record(store,url,raw)
            recent = metadata.get('filings',{}).get('recent',{})
            for i,form in [(i,f) for i,f in enumerate(recent.get('form',[])) if f in ('4','4/A')][:5]:
                accession = recent['accessionNumber'][i]
                filed = recent['filingDate'][i]
                source_url = fund_filings.filing_url(cik,accession,text=True)
                text = fund_filings.sec_get(source_url)
                blocks = re.findall(r'<XML>(.*?)</XML>',text,re.S|re.I)
                xml = next((b.strip() for b in blocks if '<ownershipDocument' in b),None)
                if not xml: raise ValueError('No ownership XML')
                accepted = recent.get('acceptanceDateTime',[])
                accepted = accepted[i] if len(accepted)>i else None
                report = parse_and_store(store,xml,source_url,filed,verified=True,accepted_at=accepted,expected_ticker=ticker,expected_cik=cik)
                reports.append(report['id'])
                with store.connect() as db:
                    store.edge(db,'terminal_form4',report['id'],'validated_by','fund_source',source_id,{'accession':accession,'checkedAt':checked})
        except Exception:
            failures.append('Direct SEC collection unavailable or failed issuer/archive validation; no access bypass attempted')
    else:
        failures.append(index['reason'] or 'Ticker has no SEC CIK mapping')
    if not reports:
        data = capture(store,'fmp','insider-trading/search',{'symbol':ticker,'page':0,'limit':100})
        sources.append(receipt(data))
        for item in data['data'] or []:
            transaction, filed = day(item.get('transactionDate')),day(item.get('filingDate'))
            url=item.get('url','')
            shares,price=number(item.get('securitiesTransacted')),number(item.get('price'))
            if item.get('symbol') != ticker or not transaction or not filed or transaction>filed or filed>datetime.now(timezone.utc).date().isoformat() or shares is None or shares<0 or not re.fullmatch(r'https://www\.sec\.gov/Archives/edgar/data/\d+/[A-Za-z0-9/._-]+',url):continue
            report={'ticker':ticker,'issuer':ticker,'issuerCik':item.get('companyCik'),'form':item.get('formType'),
                'owners':[{'name':item.get('reportingName',''),'cik':item.get('reportingCik'),'officerTitle':item.get('typeOfOwner',''),'director':False,'officer':False}],
                'transactions':[{'date':transaction,'security':item.get('securityName'),'code':str(item.get('transactionType','')).split('-')[0],
                    'acquiredDisposed':item.get('acquisitionOrDisposition'),'shares':shares,'price':price if price is not None and price>=0 else None,
                    'notional':shares*price if price is not None and price>=0 else None}],
                'sourceUrl':url,'source':'FMP insider-trading/search; SEC link not independently downloaded',
                'claimedFiledDate':filed,'availableAt':None,'verified':False,'providerVerified':False,
                'createdAt':checked,'rejected':0,'derivativeTransactionsExcluded':0,'derivativeClassificationKnown':False,
                'displayOnly':True,'historicalUseAllowed':False,'version':'form4-fmp-v1','dataVersion':data['id']}
            report['id']=identity([report['version'],item]);store.put('terminal_form4',report);reports.append(report['id'])
            with store.connect() as db:store.edge(db,'terminal_form4',report['id'],'derived_from','public_capture',data['id'])
        if data['reason']:failures.append(data['reason'])
    result={'ticker':ticker,'createdAt':checked,'id':identity([ticker,checked,reports]),'reportIds':reports,'sources':sources,'failures':failures,
            'status':'display_only' if reports else 'unavailable','scope':'At most five recent SEC filings or first 100 FMP transactions; incomplete history',
            'tradeAction':'NO TRADE','historicalUseAllowed':False}
    store.put('terminal_insider_refresh',result)
    return result
