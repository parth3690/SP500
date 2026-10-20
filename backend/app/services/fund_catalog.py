"""User-selected managers; identities checked against SEC filings, not size/style claims."""

# Display aliases are the user's shortlist. CIKs identify reporting managers, not individual funds.
_MANAGERS = [
    ("2045724", "Situational Awareness", "Situational Awareness LP"),
    ("1777813", "Atreides", "Atreides Management, LP"),
    ("1387322", "Whale Rock", "Whale Rock Capital Management LLC"),
    ("1525234", "Jericho Capital", "Jericho Capital Asset Management L.P."),
    ("1697748", "ARK Invest", "ARK Investment Management LLC"),
    ("1167483", "Tiger Global", "TIGER GLOBAL MANAGEMENT LLC"),
    ("1747057", "D1 Capital", "D1 Capital Partners L.P."),
    ("1061165", "Lone Pine", "LONE PINE CAPITAL LLC"),
    ("1798849", "Durable Capital", "Durable Capital Partners LP"),
    ("1020066", "Sands Capital", "SANDS CAPITAL MANAGEMENT, LLC"),
    ("3520", "Fred Alger", "FRED ALGER MANAGEMENT, LLC"),
    ("934639", "Maverick", "MAVERICK CAPITAL LTD"),
    ("1103804", "Viking Global", "VIKING GLOBAL INVESTORS LP"),
    ("1784547", "Woodline", "Woodline Partners LP"),
    ("1609098", "Darsana", "Darsana Capital Partners LP"),
    ("351173", "Frontier Capital", "FRONTIER CAPITAL MANAGEMENT CO LLC"),
    ("1503174", "SRS", "SRS Investment Management, LLC"),
    ("1581811", "Egerton", "Egerton Capital (UK) LLP"),
    ("1393825", "Hudson Bay", "Hudson Bay Capital Management LP"),
    ("1665241", "Schonfeld", "Schonfeld Strategic Advisors LLC"),
    ("1736225", "ExodusPoint", "ExodusPoint Capital Management, LP"),
    ("1350694", "Bridgewater", "Bridgewater Associates, LP"),
    ("1791786", "Elliott", "Elliott Investment Management L.P."),
    ("909661", "Farallon", "FARALLON CAPITAL MANAGEMENT, L.L.C."),
    ("1054587", "Sculptor", "Sculptor Capital LP"),
    ("1963565", "VARA", "Value Aligned Research Advisors, LLC"),
]

FUNDS = [{"cik": cik.zfill(10), "name": name, "legalName": legal,
          "group": "reference" if index == 25 else "focus" if index < 12 else "broader",
          "secUrl": f"https://www.sec.gov/edgar/browse/?CIK={int(cik)}&owner=exclude",
          "identitySource": f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"}
         for index, (cik, name, legal) in enumerate(_MANAGERS)]


def find_fund(cik: str) -> dict:
    if not cik.isdigit() or len(cik) > 10:
        raise ValueError("Unknown manager CIK")
    return next((fund for fund in FUNDS if fund["cik"] == cik.zfill(10)), None) or _unknown()


def _unknown():
    raise ValueError("Unknown manager CIK")
