from __future__ import annotations

import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from threading import Lock
from typing import Optional

import httpx

from .evidence_store import EvidenceStore, encode, identity, utc_now
from .fund_catalog import FUNDS, find_fund

PARSER_VERSION = "sec-13f-v1"
MAX_DOCUMENT_BYTES = 20 * 1024 * 1024
FORMS = {"13F-HR", "13F-HR/A", "13F-NT", "13F-NT/A"}
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}\Z")
_HTTP_LOCK = Lock()
_LAST_REQUEST = 0.0
_BLOCKED: dict[str, float] = {}
FUND_LOCKS = {fund["cik"]: Lock() for fund in FUNDS}


def sec_agent() -> str:
    agent = os.getenv("SEC_USER_AGENT", "AlphaMarketResearch/1.0").strip()
    if "\r" in agent or "\n" in agent or len(agent) > 250:
        raise ValueError("Invalid SEC_USER_AGENT configuration")
    return agent


def contact_configured() -> bool:
    return bool(re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", sec_agent()))


def sec_get(url: str) -> str:
    """Only fixed SEC endpoints; serial traffic capped below the SEC fair-access limit."""
    global _LAST_REQUEST
    if not re.fullmatch(r"https://(?:data\.sec\.gov/submissions/[A-Za-z0-9.-]+\.json|data\.sec\.gov/api/xbrl/companyfacts/CIK\d{10}\.json|www\.sec\.gov/files/company_tickers\.json|www\.sec\.gov/Archives/edgar/data/\d+/\d+/[A-Za-z0-9.-]+\.(?:txt|xml))", url):
        raise ValueError("Unsupported SEC document URL")
    agent = sec_agent()
    archive = "/Archives/" in url
    if archive and not contact_configured():
        raise ValueError("Set SEC_USER_AGENT in backend/.env to an app name and your contact email, then restart the backend. Filing dates remain available; holdings are not loaded.")
    with _HTTP_LOCK:
        if archive and _BLOCKED.get(agent, 0) > time.monotonic():
            raise ValueError("SEC archive access is temporarily blocked. Wait 10 minutes before retrying, or import the SEC complete-submission file.")
        time.sleep(max(0, .35 - (time.monotonic() - _LAST_REQUEST)))
        _LAST_REQUEST = time.monotonic()
        try:
            with httpx.stream("GET", url, headers={"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}, timeout=20) as response:
                if response.status_code in (403, 429):
                    if archive:
                        _BLOCKED[agent] = time.monotonic() + 600
                    raise ValueError("SEC declined automated access. Check SEC_USER_AGENT and retry after 10 minutes, or import the SEC complete-submission file.")
                response.raise_for_status()
                chunks, size = [], 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > MAX_DOCUMENT_BYTES:
                        raise ValueError("SEC document exceeds the 20 MiB import limit")
                    chunks.append(chunk)
            return b"".join(chunks).decode("utf-8-sig")
        except (httpx.HTTPError, UnicodeError) as exc:
            raise ValueError("SEC data is unavailable or malformed. No replacement holdings were generated.") from exc


def filing_url(cik: str, accession: str, *, text: bool = False) -> str:
    if not ACCESSION.fullmatch(accession):
        raise ValueError("Invalid SEC accession")
    base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
    return f"{base}/{accession}.txt" if text else f"{base}/{accession}-index.html"


def iso_date(value: str) -> str:
    for fmt in ("%Y-%m-%d", "%m-%d-%Y", "%Y%m%d"):
        try:
            result = datetime.strptime(value.strip(), fmt).date()
            if result > date.today():
                raise ValueError("Filing contains a future date")
            return result.isoformat()
        except ValueError:
            continue
    raise ValueError("Filing has an invalid date")


def filing_rows(columns: dict, cik: str) -> list[dict]:
    forms = columns.get("form", [])
    required = ("accessionNumber", "filingDate", "reportDate")
    if not isinstance(forms, list) or any(len(columns.get(field, [])) != len(forms) for field in required):
        raise ValueError("SEC submission columns are incomplete")
    rows = []
    for i, form in enumerate(forms):
        if form not in FORMS:
            continue
        accession = columns["accessionNumber"][i]
        rows.append({"accession": accession, "form": form, "filedAt": iso_date(columns["filingDate"][i]),
                     "reportDate": iso_date(columns["reportDate"][i]), "url": filing_url(cik, accession),
                     "submissionUrl": filing_url(cik, accession, text=True)})
    return rows


def sorted_filings(rows: list[dict]) -> list[dict]:
    unique = {row["accession"]: row for row in rows}
    # A late amendment to an older quarter must not displace the newest reporting period.
    return sorted(unique.values(), key=lambda row: (row["reportDate"], row["filedAt"], row["accession"]), reverse=True)[:16]


def same_filing(actual: dict, expected: dict) -> bool:
    return all(actual.get(key) == expected.get(key) for key in ("accession", "form", "filedAt", "reportDate"))


def read_state(store: EvidenceStore, cik: str) -> dict:
    with store.connect() as db:
        row = db.execute("SELECT value FROM settings WHERE key=?", (f"fund:{cik}",)).fetchone()
    return json.loads(row[0]) if row else {"filings": [], "checkedAt": None, "lastAttemptAt": None, "error": None, "summary": None}


def save_state(store: EvidenceStore, cik: str, state: dict):
    with store.connect() as db:
        db.execute("INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (f"fund:{cik}", encode(state)))


def source_record(store: EvidenceStore, url: str, content: str, source: str = "sec") -> str:
    key = identity([url, source, hashlib.sha256(content.encode()).hexdigest()])
    store.put("fund_source", {"id": key, "createdAt": utc_now(), "url": url, "source": source, "content": content})
    return key


def refresh_index(store: EvidenceStore, fund: dict) -> dict:
    text = sec_get(fund["identitySource"])
    data = json.loads(text)
    if str(data.get("cik", "")).zfill(10) != fund["cik"] or not data.get("name"):
        raise ValueError("SEC manager identity did not match the requested CIK")
    source = source_record(store, fund["identitySource"], text)
    rows = filing_rows(data.get("filings", {}).get("recent", {}), fund["cik"])
    for file in data.get("filings", {}).get("files", [])[:2]:
        if len(rows) >= 8:
            break
        name = file.get("name", "")
        if not re.fullmatch(r"CIK" + fund["cik"] + r"-submissions-\d+\.json", name):
            continue
        url = f"https://data.sec.gov/submissions/{name}"
        older = sec_get(url)
        source_record(store, url, older)
        rows.extend(filing_rows(json.loads(older), fund["cik"]))
    state = read_state(store, fund["cik"])
    previous = state.get("filings", [{}])[0].get("accession") if state.get("filings") else None
    state.update(filings=sorted_filings(rows), legalName=data["name"], checkedAt=utc_now(), indexSource=source)
    latest = state["filings"][0]["accession"] if state["filings"] else None
    if previous != latest or (state.get("summary") and state["filings"] and
                              not same_filing(state["summary"]["filing"], state["filings"][0])):
        state["summary"] = None
    save_state(store, fund["cik"], state)
    return state


def xml_root(text: str) -> ET.Element:
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise ValueError("XML entities and document types are not supported")
    try:
        root = ET.fromstring(text.strip())
    except ET.ParseError as exc:
        raise ValueError("Invalid SEC XML document") from exc
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    return root


def field(root: ET.Element, path: str, default: str = "") -> str:
    return (root.findtext(path) or default).strip()


def integer(text: str) -> int:
    try:
        number = Decimal(text.replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError("Missing or invalid numeric filing field") from exc
    if not number.is_finite() or number < 0 or number != number.to_integral_value() or number > 10**18:
        raise ValueError("Non-finite, negative or fractional filing value")
    return int(number)


def parse_submission(content: str, cik: str, expected: Optional[dict] = None) -> dict:
    if len(content.encode()) > MAX_DOCUMENT_BYTES:
        raise ValueError("Submission exceeds 20 MiB")
    header = content.split("<DOCUMENT>", 1)[0]
    def header_value(label):
        match = re.search(r"(?mi)^\s*" + re.escape(label) + r":\s*([^\r\n]+)", header)
        if not match:
            raise ValueError(f"SEC complete submission is missing {label}")
        return match.group(1).strip()
    accession = header_value("ACCESSION NUMBER")
    if header_value("CENTRAL INDEX KEY").zfill(10) != cik:
        raise ValueError("Submission belongs to a different manager CIK")
    form = header_value("CONFORMED SUBMISSION TYPE")
    if form not in FORMS:
        raise ValueError("This is not a supported Form 13F submission")
    filing = {"accession": accession, "form": form, "filedAt": iso_date(header_value("FILED AS OF DATE")),
              "reportDate": iso_date(header_value("CONFORMED PERIOD OF REPORT")),
              "url": filing_url(cik, accession), "submissionUrl": filing_url(cik, accession, text=True)}
    if filing["reportDate"] > filing["filedAt"]:
        raise ValueError("Reporting period ends after the filing date")
    if expected and not same_filing(filing, expected):
        raise ValueError("Submission does not match SEC filing metadata")
    documents = []
    for block in re.findall(r"<DOCUMENT>(.*?)</DOCUMENT>", content, re.S | re.I):
        match = re.search(r"<XML>(.*?)</XML>", block, re.S | re.I)
        if match:
            documents.append(xml_root(match.group(1)))
    cover = next((root for root in documents if root.tag == "edgarSubmission"), None)
    tables = [root for root in documents if root.tag == "informationTable"]
    if cover is None:
        raise ValueError("Complete submission has no XML cover page")
    if iso_date(field(cover, ".//reportCalendarOrQuarter")) != filing["reportDate"]:
        raise ValueError("Cover page quarter differs from filing metadata")
    manager = field(cover, ".//filingManager/name")
    if not manager:
        raise ValueError("Cover page manager name is missing")
    cover_cik = field(cover, ".//credentials/cik")
    if cover_cik and cover_cik.zfill(10) != cik:
        raise ValueError("Cover page CIK does not match submission")
    amendment = field(cover, ".//amendmentInfo/amendmentType")
    if not amendment:
        amendment = field(cover, ".//amendmentType")
    is_amendment = form.endswith("/A")
    declared_amendment = field(cover, ".//isAmendment").lower()
    if declared_amendment and (declared_amendment in ("true", "1")) != is_amendment:
        raise ValueError("Cover page amendment flag differs from filing form")
    report_type = field(cover, ".//reportType")
    warnings = ["Quarter-end disclosed holdings, not current trades or AUM. Shorts and written options are not reported. Option values represent underlying securities, not option premiums or capital at risk."]
    if is_amendment:
        warnings.append(f"Amendment: {amendment or 'unspecified'}. This filing is shown separately; amendments are not combined with earlier reports.")
    if "COMBINATION" in report_type:
        warnings.append("Combination report: some holdings are reported by another manager. This is not the entire manager portfolio.")
    if field(cover, ".//isConfidentialOmitted").lower() in ("true", "1"):
        warnings.append("The filer indicates confidential holdings were omitted.")
    if form.startswith("13F-NT"):
        return {"filing": filing, "legalName": manager, "positions": [], "topPositions": [], "breakdown": [],
                "reportedValue": None, "tableValue": None, "entryCount": 0, "positionCount": 0,
                "reconciled": False, "comparableValue": None, "amendmentType": amendment, "reportType": report_type,
                "warnings": warnings + ["Notice filing: holdings are reported by another manager; no holdings table is available."]}
    if not tables:
        raise ValueError("No XML information table; holdings are unavailable")
    # Form 13F changed from thousands to dollars for filings submitted from January 3, 2023.
    multiplier = 1000 if filing["filedAt"] < "2023-01-03" else 1
    total = integer(field(cover, ".//tableValueTotal")) * multiplier
    expected_count = integer(field(cover, ".//tableEntryTotal"))
    grouped, entries = {}, 0
    for table in tables:
        for row in table.findall("infoTable"):
            issuer, title, cusip = field(row, "nameOfIssuer"), field(row, "titleOfClass"), field(row, "cusip")
            if not issuer or not title or not re.fullmatch(r"[A-Za-z0-9*@#]{9}", cusip):
                raise ValueError("Information table contains an incomplete security identity")
            instrument = field(row, "putCall").upper() or "NON_OPTION"
            unit = field(row, "shrsOrPrnAmt/sshPrnamtType").upper()
            if instrument not in ("CALL", "PUT", "NON_OPTION") or unit not in ("SH", "PRN"):
                raise ValueError("Unknown option or share/principal type")
            value = integer(field(row, "value")) * multiplier
            amount = integer(field(row, "shrsOrPrnAmt/sshPrnamt"))
            key = (cusip, title, instrument, unit)
            position = grouped.setdefault(key, {"id": identity(key), "issuer": issuer, "title": title, "cusip": cusip,
                "instrument": instrument, "unit": unit, "amount": 0, "value": 0, "entries": 0})
            position["value"] += value
            position["amount"] += amount
            position["entries"] += 1
            entries += 1
    positions = sorted(grouped.values(), key=lambda row: (-row["value"], row["cusip"], row["instrument"]))
    table_total = sum(row["value"] for row in positions)
    reconciled = entries == expected_count and abs(total - table_total) <= max(1, entries / 2) * multiplier
    if not reconciled:
        warnings.append(f"Reconciliation failed: parsed {entries}/{expected_count} entries; table total {table_total:,} versus cover total {total:,}. Weights and size filters are withheld.")
    for position in positions:
        position["weightPct"] = round(position["value"] / total * 100, 4) if reconciled and total > 0 else None
    breakdown = []
    for instrument in ("NON_OPTION", "CALL", "PUT"):
        value = sum(row["value"] for row in positions if row["instrument"] == instrument)
        breakdown.append({"instrument": instrument, "value": value,
                          "weightPct": round(value / total * 100, 4) if reconciled and total > 0 else None})
    full_report = not is_amendment or amendment.upper() == "RESTATEMENT"
    return {"filing": filing, "legalName": manager, "positions": positions, "topPositions": positions[:5],
            "breakdown": breakdown, "reportedValue": total, "tableValue": table_total,
            "entryCount": entries, "expectedEntryCount": expected_count, "positionCount": len(positions),
            "reconciled": reconciled, "comparableValue": total if reconciled and full_report else None,
            "amendmentType": amendment, "reportType": report_type, "valueMultiplier": multiplier, "warnings": warnings}


def persist_report(store: EvidenceStore, cik: str, report: dict, content: str, source: str) -> dict:
    source_id = source_record(store, report["filing"]["submissionUrl"], content, source)
    version = identity([cik, source_id, PARSER_VERSION])
    result = {**report, "id": version, "dataVersion": source_id, "parserVersion": PARSER_VERSION,
              "cik": cik, "source": source, "createdAt": utc_now()}
    if source == "import":
        result["warnings"] = [*report["warnings"], "User-imported submission; not independently downloaded or authenticated against SEC."]
    with store.connect() as db:
        store.insert(db, "fund_report", result)
        store.edge(db, "fund_report", version, "parsed_from", "fund_source", source_id, {"parserVersion": PARSER_VERSION})
        store.edge(db, "fund_source", source_id, "fetched_from" if source == "sec" else "imported_for", "sec_url", report["filing"]["submissionUrl"])
        db.execute("INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                   (f"fund-report:{cik}:{report['filing']['accession']}", version))
    return store.get("fund_report", version)


def get_report(store: EvidenceStore, cik: str, accession: str) -> Optional[dict]:
    with store.connect() as db:
        row = db.execute("SELECT value FROM settings WHERE key=?", (f"fund-report:{cik}:{accession}",)).fetchone()
    return store.get("fund_report", row[0]) if row else None


def fund_detail(cik: str, accession: Optional[str] = None, *, store: Optional[EvidenceStore] = None) -> dict:
    fund = find_fund(cik)
    store = store or EvidenceStore()
    state = read_state(store, fund["cik"])
    target = accession or (state["filings"][0]["accession"] if state["filings"] else None)
    if target and target not in {row["accession"] for row in state["filings"]}:
        raise ValueError("Filing is not in this manager's recent filing list")
    report = get_report(store, fund["cik"], target) if target else None
    expected = next((row for row in state["filings"] if row["accession"] == target), None)
    if report and expected and not same_filing(report["filing"], expected):
        report = None
        state["error"] = "Stored submission metadata differs from the SEC filing index. Holdings are withheld until refreshed."
    return {"fund": fund, **state, "report": report, "selectedAccession": target, "contactConfigured": contact_configured()}


def fund_catalog(*, store: Optional[EvidenceStore] = None) -> dict:
    store = store or EvidenceStore()
    return {"funds": [{**fund, **read_state(store, fund["cik"])} for fund in FUNDS], "contactConfigured": contact_configured()}


def refresh_fund(cik: str, accession: Optional[str] = None, *, store: Optional[EvidenceStore] = None) -> dict:
    fund = find_fund(cik)
    store = store or EvidenceStore()
    state = read_state(store, fund["cik"])
    try:
        state = refresh_index(store, fund)
        target = next((row for row in state["filings"] if row["accession"] == accession), None) if accession else next(iter(state["filings"]), None)
        if target is None:
            raise ValueError("No matching recent 13F filing found for this manager")
        content = sec_get(target["submissionUrl"])
        report = persist_report(store, fund["cik"], parse_submission(content, fund["cik"], target), content, "sec")
        if target["accession"] == state["filings"][0]["accession"]:
            state["summary"] = {key: value for key, value in report.items() if key not in ("positions", "warnings")}
        state["error"] = None
    except (ValueError, KeyError, TypeError) as exc:
        state["error"] = str(exc) if isinstance(exc, ValueError) else "SEC response is incomplete; holdings were withheld."
    state["lastAttemptAt"] = utc_now()
    save_state(store, fund["cik"], state)
    # Unknown/stale accession requests must still return the refreshed directory and its error.
    selected = accession if accession in {row["accession"] for row in state["filings"]} else None
    return fund_detail(cik, selected, store=store)


def import_filing(cik: str, content: str, *, store: Optional[EvidenceStore] = None) -> dict:
    fund = find_fund(cik)
    store = store or EvidenceStore()
    report = parse_submission(content, fund["cik"])
    state = read_state(store, fund["cik"])
    expected = next((row for row in state["filings"] if row["accession"] == report["filing"]["accession"]), None)
    if expected:
        report = parse_submission(content, fund["cik"], expected)
    existing = get_report(store, fund["cik"], report["filing"]["accession"])
    if existing and existing["source"] == "sec":
        raise ValueError("This accession already has an SEC-downloaded report. An import cannot replace it.")
    filings = sorted_filings([*state["filings"], report["filing"]])
    if report["filing"]["accession"] not in {row["accession"] for row in filings}:
        raise ValueError("This filing is older than the 16 recent filings retained in this view")
    result = persist_report(store, fund["cik"], report, content, "import")
    state["filings"] = filings
    if state["filings"][0]["accession"] == report["filing"]["accession"]:
        state["summary"] = {key: value for key, value in result.items() if key not in ("positions", "warnings")}
    save_state(store, fund["cik"], state)
    return fund_detail(cik, report["filing"]["accession"], store=store)
