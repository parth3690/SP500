"""Labeled manual Form 4 XML receipts; no inferred trade intent or publication time."""
import hashlib
import re
from datetime import date, datetime, timezone
from lxml import etree

from .evidence_store import identity, utc_now
from .terminal_company import signed


def parse_and_store(store, xml, source_url, filed_date):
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
              "sourceUrl": source_url, "claimedFiledDate": filed_date, "availableAt": None, "verified": False,
              "source": "Manual XML import; URL, filing date and authenticity not independently verified",
              "contentHash": hashlib.sha256(raw).hexdigest(), "createdAt": utc_now(), "version": "form4-manual-v1"}
    result["id"] = identity([result["contentHash"], source_url, filed_date, result["version"]])
    with store.connect() as db:
        store.insert(db, "manual_source", {"id": result["contentHash"], "createdAt": result["createdAt"], "xml": xml, "verified": False})
        store.insert(db, "terminal_form4", result)
        store.edge(db, "terminal_form4", result["id"], "imported_from", "manual_source", result["contentHash"], {"sourceUrl": source_url, "verified": False})
    return store.get("terminal_form4", result["id"])
