"""Synthetic SEC-shaped submissions shared by parser tests and isolated browser tests."""
import json
import re
from xml.sax.saxutils import escape

from app.services.fund_catalog import find_fund


def submission(cik="0002045724", accession=None, filed="20260814", period="20260630",
               form="13F-HR", amendment="", rows=None, total=None, count=None):
    accession = accession or f"{cik}-26-000001"
    if rows is None:
        rows = [("SYNTHETIC ALPHA CORP", "111111111", "", 8_000_000_000, 1000),
                ("SYNTHETIC BETA INC", "222222222", "Call", 3_000_000_000, 300),
                ("SYNTHETIC ALPHA CORP", "111111111", "Put", 1_000_000_000, 100)]
    total = sum(row[3] for row in rows) if total is None else total
    count = len(rows) if count is None else count
    date = f"{period[4:6]}-{period[6:8]}-{period[:4]}"
    info = "".join(f"""<infoTable><nameOfIssuer>{escape(name)}</nameOfIssuer><titleOfClass>COM</titleOfClass>
        <cusip>{cusip}</cusip><value>{value}</value><shrsOrPrnAmt><sshPrnamt>{shares}</sshPrnamt>
        <sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>{f'<putCall>{option}</putCall>' if option else ''}
        <investmentDiscretion>SOLE</investmentDiscretion></infoTable>""" for name, cusip, option, value, shares in rows)
    return f"""<SEC-DOCUMENT>{accession}.txt
<SEC-HEADER>
ACCESSION NUMBER: {accession}
CONFORMED SUBMISSION TYPE: {form}
CONFORMED PERIOD OF REPORT: {period}
FILED AS OF DATE: {filed}
FILER:
  COMPANY DATA:
    CENTRAL INDEX KEY: {cik}
</SEC-HEADER>
<DOCUMENT><TYPE>{form}
<TEXT><XML>
<edgarSubmission xmlns="http://www.sec.gov/edgar/thirteenffiler"><headerData><filerInfo><filer>
<credentials><cik>{cik}</cik></credentials></filer></filerInfo></headerData><formData><coverPage>
<reportCalendarOrQuarter>{date}</reportCalendarOrQuarter><isAmendment>{str(form.endswith('/A')).lower()}</isAmendment>
<amendmentInfo><amendmentType>{amendment}</amendmentType></amendmentInfo>
<filingManager><name>Synthetic Manager {cik}</name></filingManager><reportType>13F HOLDINGS REPORT</reportType></coverPage>
<summaryPage><tableEntryTotal>{count}</tableEntryTotal><tableValueTotal>{total}</tableValueTotal></summaryPage>
</formData></edgarSubmission>
</XML></TEXT></DOCUMENT>
<DOCUMENT><TYPE>INFORMATION TABLE
<TEXT><XML><informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">{info}</informationTable></XML></TEXT></DOCUMENT>
</SEC-DOCUMENT>"""


def sec_fixture(url):
    match = re.search(r"CIK(\d{10})\.json", url)
    if match:
        cik = match.group(1)
        fund = find_fund(cik)
        return json.dumps({"cik": int(cik), "name": fund["legalName"], "filings": {"recent": {
            "accessionNumber": [f"{cik}-26-000002", f"{cik}-26-000001"],
            "form": ["13F-HR", "13F-HR"], "filingDate": ["2026-08-14", "2026-05-15"],
            "reportDate": ["2026-06-30", "2026-03-31"],
        }, "files": []}})
    match = re.search(r"/(\d{10}-26-\d{6})\.txt", url)
    if not match:
        raise ValueError("Unrecognized synthetic SEC URL")
    accession = match.group(1)
    cik = accession[:10]
    latest = accession.endswith("000002")
    rows = None
    if cik == "0001963565":
        rows = [("SYNTHETIC REFERENCE CALL", "333333333", "Call", 41_000_000_000, 1000)]
    return submission(cik, accession=accession, period="20260630" if latest else "20260331",
                      filed="20260814" if latest else "20260515", rows=rows)
