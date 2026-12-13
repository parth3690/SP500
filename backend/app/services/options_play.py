"""Historical option-structure test for one ticker.

Each horizon gets one primary structure and a fixed menu of alternatives.
A structure is eligible only when at least 20 non-overlapping samples have
both a hit rate and a Wilson lower bound of at least 80%. Anything below
that gate, including a horizon daily bars cannot score, stays unselected.

Premiums are a Black-Scholes research model with a realized-volatility floor.
They are not historical or live option quotes. Live trading stays NO TRADE.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from .evidence_research import wilson

GATE_PCT = 80.0
MIN_SAMPLES = 20
VOL_LOOKBACK = 21
VOL_FLOOR = 0.10
VOL_CAP = 1.50
ENTRY_SPREAD = 0.10
HORIZONS = (
    {"id": "0dte", "label": "0DTE", "holdingSessions": 0, "scoreable": False},
    {"id": "weekly", "label": "1 week", "holdingSessions": 5, "scoreable": True},
    {"id": "monthly", "label": "1 month", "holdingSessions": 21, "scoreable": True},
    {"id": "longer", "label": "1 longer term", "holdingSessions": 63, "scoreable": True},
    {"id": "leap", "label": "1 LEAP", "holdingSessions": 252, "scoreable": True},
)
STRUCTURES = (
    {"id": "atm_call", "side": "call", "moneyness": 0.0, "role": "primary"},
    {"id": "atm_put", "side": "put", "moneyness": 0.0, "role": "alternative"},
    {"id": "otm_call", "side": "call", "moneyness": 0.05, "role": "alternative"},
    {"id": "otm_put", "side": "put", "moneyness": -0.05, "role": "alternative"},
)
CONFIDENCE_DEFINITION = (
    "Wilson 95% lower bound of the historical hit rate, in percent. "
    "It is not a calibrated probability of profit."
)
LIMITATIONS = [
    "Premiums use a zero-rate Black-Scholes model and a 10% realized-volatility floor, then a 10% entry-spread load. They are not quotes.",
    "The hit rate is in-sample on one price path. Searching the menu and reporting the first structure above 80 does not survive multiple-testing correction.",
    "0DTE cannot be scored from daily bars. No intraday path is invented.",
    "No contract symbol, bid, or ask is attached. Live approval stays NO TRADE.",
]


def _column(frame: pd.DataFrame, *names: str) -> Optional[pd.Series]:
    lookup = {str(column).lower().replace(" ", "_"): column for column in frame.columns}
    for name in names:
        if name in frame.columns:
            return frame[name].astype(float)
        key = name.lower().replace(" ", "_")
        if key in lookup:
            return frame[lookup[key]].astype(float)
    return None


def _day(value: Any) -> str:
    if hasattr(value, "date"):
        return value.date().isoformat()
    return str(value)[:10]


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _bs_price(spot: float, strike: float, vol: float, years: float, side: str) -> float:
    if spot <= 0 or strike <= 0 or years <= 0 or vol <= 0:
        return max(spot - strike, 0.0) if side == "call" else max(strike - spot, 0.0)
    sigma = vol * math.sqrt(years)
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * years) / sigma
    d2 = d1 - sigma
    if side == "call":
        return spot * _norm_cdf(d1) - strike * _norm_cdf(d2)
    return strike * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def _intrinsic(side: str, spot: float, strike: float) -> float:
    return max(spot - strike, 0.0) if side == "call" else max(strike - spot, 0.0)


def _realized_vol(close: pd.Series, end: int) -> Optional[float]:
    window = close.iloc[end - VOL_LOOKBACK + 1: end + 1]
    returns = np.log(window / window.shift(1)).dropna()
    if len(returns) < VOL_LOOKBACK - 1:
        return None
    vol = float(returns.std(ddof=1) * math.sqrt(252.0))
    if not math.isfinite(vol):
        return None
    return min(VOL_CAP, max(VOL_FLOOR, vol))


def _counter(hits: int, samples: int) -> dict[str, Any]:
    if samples <= 0:
        return {"samples": 0, "hits": 0, "accuracyPct": None, "confidencePct": None, "passes": False}
    accuracy = round(100.0 * hits / samples, 2)
    confidence = wilson(hits, samples)[0]
    return {
        "samples": samples,
        "hits": hits,
        "accuracyPct": accuracy,
        "confidencePct": confidence,
        "passes": samples >= MIN_SAMPLES and accuracy >= GATE_PCT and confidence >= GATE_PCT,
    }


def _score_structure(close: pd.Series, entry: pd.Series, spec: dict[str, Any], holding: int) -> dict[str, Any]:
    history: list[dict[str, Any]] = []
    decision = VOL_LOOKBACK - 1
    while decision + holding < len(close):
        vol = _realized_vol(close, decision)
        entry_index = decision + 1
        exit_index = entry_index + holding - 1
        entry_price = float(entry.iloc[entry_index])
        exit_price = float(close.iloc[exit_index])
        if vol is None or entry_price <= 0 or exit_price <= 0:
            decision = exit_index
            continue
        strike = entry_price * (1.0 + float(spec["moneyness"]))
        years = holding / 252.0
        premium = _bs_price(entry_price, strike, vol, years, spec["side"])
        if not math.isfinite(premium) or premium < 0:
            decision = exit_index
            continue
        debit = premium * (1.0 + ENTRY_SPREAD)
        value = _intrinsic(spec["side"], exit_price, strike)
        net = value - debit
        history.append({
            "entrySession": _day(close.index[entry_index]),
            "exitSession": _day(close.index[exit_index]),
            "entry": round(entry_price, 4),
            "strike": round(strike, 4),
            "premium": round(premium, 4),
            "debit": round(debit, 4),
            "exitIntrinsic": round(value, 4),
            "net": round(net, 4),
            "hit": net > 0,
        })
        decision = exit_index
    summary = _counter(sum(1 for row in history if row["hit"]), len(history))
    return {**spec, **summary, "history": history}


def _scenarios(close: pd.Series, spec: dict[str, Any], holding: int) -> list[dict[str, Any]]:
    if holding <= 0 or len(close) < VOL_LOOKBACK:
        return []
    spot = float(close.iloc[-1])
    vol = _realized_vol(close, len(close) - 1)
    if vol is None or spot <= 0:
        return []
    years = holding / 252.0
    strike = spot * (1.0 + float(spec["moneyness"]))
    premium = _bs_price(spot, strike, vol, years, spec["side"])
    debit = premium * (1.0 + ENTRY_SPREAD)
    rows = []
    for name, move in (("down 1 model sigma", -1.0), ("unchanged", 0.0), ("up 1 model sigma", 1.0)):
        future = spot * math.exp(move * vol * math.sqrt(years))
        value = _intrinsic(spec["side"], future, strike)
        rows.append({
            "name": name,
            "underlying": round(future, 4),
            "modelDebit": round(debit, 4),
            "expiryIntrinsic": round(value, 4),
            "net": round(value - debit, 4),
            "kind": "scenario",
            "probability": None,
        })
    return rows


def _accuracy(row: Optional[dict[str, Any]]) -> dict[str, Any]:
    if row is None:
        return {"samples": 0, "hits": 0, "accuracyPct": None, "confidencePct": None, "passes": False}
    return {key: row[key] for key in ("samples", "hits", "accuracyPct", "confidencePct", "passes")}


def _shell(spec: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "id": spec["id"], "label": spec["label"], "holdingSessions": spec["holdingSessions"],
        "scoreable": spec["scoreable"], "shownStructure": None, "selected": None, "bestMeasured": None,
        "accuracy": _accuracy(None), "candidates": [], "scenarios": [], "substitute": None, "reason": reason,
    }


def _prepare(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, str]:
    adjusted_close = _column(frame, "adj_close")
    raw_close = _column(frame, "close")
    close = adjusted_close if adjusted_close is not None else raw_close
    if close is None:
        raise ValueError("A close series is required")
    adjusted_open = _column(frame, "adj_open")
    raw_open = _column(frame, "open")
    if adjusted_close is not None:
        entry = adjusted_open
        if entry is None and raw_open is not None:
            if raw_close is None:
                raise ValueError("Cannot align price basis: raw close is required to adjust raw opens")
            # Use each session's adjustment factor, not a single factor across corporate actions.
            denominator = raw_close.where(np.isfinite(raw_close) & (raw_close > 0))
            entry = raw_open * (adjusted_close / denominator)
        basis = ("next adjusted open to adjusted expiry close" if entry is not None
                 else "next adjusted close to adjusted expiry close")
    else:
        entry = raw_open
        if entry is None and adjusted_open is not None:
            raise ValueError("Cannot align price basis: adjusted opens require adjusted closes or raw opens")
        basis = "next open to expiry close" if entry is not None else "next close to expiry close"
    if entry is None:
        entry = close
    paired = pd.DataFrame({"close": close, "entry": entry}).replace([np.inf, -np.inf], np.nan).dropna()
    paired = paired[(paired["close"] > 0) & (paired["entry"] > 0)]
    return paired["close"], paired["entry"], basis


def _measure(row: dict[str, Any]) -> tuple:
    return (row["confidencePct"] is not None, row["confidencePct"] or -1, row["accuracyPct"] or -1, row["samples"])


def _choose(scored: list[dict[str, Any]]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]], str]:
    eligible = next((row for row in scored if row["passes"]), None)
    best = scored[0] if scored else None
    for row in scored[1:]:
        if best is not None and _measure(row) > _measure(best):
            best = row
    if eligible is not None:
        reason = (
            "Primary structure clears the 80 gate."
            if eligible["role"] == "primary"
            else f"Primary structure is below 80. {eligible['id']} is the first alternative that clears it."
        )
        return eligible, best, reason
    if best is None or best["samples"] == 0:
        return None, best, "No structure has a measured sample. The 80 gate fails closed."
    return None, best, (
        f"Best measured structure {best['id']} has accuracy {best['accuracyPct']} and "
        f"confidence {best['confidencePct']} on {best['samples']} samples. It does not clear 80."
    )


def _public_candidate(row: dict[str, Any], include_history: bool) -> dict[str, Any]:
    payload = {
        "id": row["id"], "role": row["role"], "side": row["side"], "moneyness": row["moneyness"],
        "samples": row["samples"], "hits": row["hits"], "accuracyPct": row["accuracyPct"],
        "confidencePct": row["confidencePct"], "passes": row["passes"],
    }
    if include_history:
        payload["history"] = row["history"]
    return payload


def evaluate_options_play(frame: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Score 0DTE, weekly, monthly, longer-term, and LEAP structures for one series."""
    try:
        close, entry, basis = _prepare(frame)
    except ValueError as error:
        return unavailable_options_play(ticker, str(error))
    horizons = []
    for spec in HORIZONS:
        if not spec["scoreable"]:
            horizons.append(_shell(
                spec,
                "Daily bars do not contain a same-day expiry path. Accuracy and confidence stay blank, so the 80 gate fails closed.",
            ))
            continue
        scored = [_score_structure(close, entry, structure, spec["holdingSessions"]) for structure in STRUCTURES]
        selected, best, reason = _choose(scored)
        focus = selected or best
        horizons.append({
            "id": spec["id"],
            "label": spec["label"],
            "holdingSessions": spec["holdingSessions"],
            "scoreable": True,
            "shownStructure": None if focus is None else focus["id"],
            "selected": None if selected is None else _public_candidate(selected, True),
            "bestMeasured": None if best is None else _public_candidate(best, selected is None),
            "accuracy": _accuracy(focus),
            "candidates": [_public_candidate(row, False) for row in scored],
            "scenarios": [] if focus is None else _scenarios(close, focus, spec["holdingSessions"]),
            "substitute": None,
            "reason": reason,
        })
    passed = {row["id"]: row for row in horizons if row["selected"] is not None}
    zero = horizons[0]
    for candidate_id in ("weekly", "monthly", "longer", "leap"):
        if candidate_id in passed:
            chosen = passed[candidate_id]["selected"]
            zero["substitute"] = {
                "horizon": candidate_id,
                "structure": chosen["id"],
                "reason": "0DTE has no daily-bar accuracy. This longer horizon is the first one that clears 80.",
            }
            break
    return {
        "ticker": ticker.upper(),
        "status": "scored",
        "gatePct": GATE_PCT,
        "minimumSamples": MIN_SAMPLES,
        "confidenceDefinition": CONFIDENCE_DEFINITION,
        "priceBasis": basis,
        "probability": None,
        "tradeAction": "NO TRADE",
        "liveEligible": False,
        "horizons": horizons,
        "limitations": list(LIMITATIONS),
    }


def unavailable_options_play(ticker: str, reason: str) -> dict[str, Any]:
    return {
        "ticker": ticker.upper(),
        "status": "unavailable",
        "gatePct": GATE_PCT,
        "minimumSamples": MIN_SAMPLES,
        "confidenceDefinition": CONFIDENCE_DEFINITION,
        "priceBasis": None,
        "probability": None,
        "tradeAction": "NO TRADE",
        "liveEligible": False,
        "reason": reason,
        "horizons": [_shell(spec, reason) for spec in HORIZONS],
        "limitations": list(LIMITATIONS),
    }
