"""Deterministic accuracy review for calculations and user-facing claims.

The review agent reruns fixed fixtures through the live functions. It does not
fetch market data and it does not decide that a heuristic is "good." A finding
means the labeled result disagrees with the calculation the label describes.

Run from ``backend``:

    .venv/bin/python -m app.accuracy_harness
    .venv/bin/python -m app.accuracy_harness --strict
    .venv/bin/python -m unittest tests.test_accuracy_harness -v
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np
import pandas as pd

from .models import Constituent
from .services.alpha import (
    _annualized_vol,
    _backtest_alpha_signal,
    _candidate_signals,
    _pct,
    _trade_plan,
    compute_alpha_candidates,
)
from .services.indicators import compute_rsi_series
from .services.institutional_scanner import (
    _apply_trade_gate,
    _run_simulation_validation,
    _run_walk_forward_backtest,
)
from .services.market_conditions import _risk_assessment
from .services.terminal_methods import METHODS
from .services.move_finder import _score_move, find_runner_moves
from .services.research import (
    _compute_adx_vec,
    strategy_adx,
    strategy_momentum,
    strategy_multi_factor,
    strategy_stat_arb,
    strategy_stochastic,
)
from .services.rsi_scan import _batch_rsi

ROOT = Path(__file__).resolve().parents[2]
RESEARCH_PAGE = ROOT / "frontend" / "src" / "app" / "research" / "[ticker]" / "page.tsx"


@dataclass(frozen=True)
class Finding:
    id: str
    severity: str
    area: str
    claim: str
    evidence: str
    status: str = "inaccurate"


# Ids the attached unittest expects. Remove one only after its check returns None.
EXPECTED_IDS = (
    "rsi_not_wilder",
    "relative_strength_date_mismatch",
    "walk_forward_uses_decision_close",
    "alpha_backtest_includes_signal_gap",
    "alpha_confidence_percent_has_no_calibration",
    "institutional_gate_uses_gross_alpha",
    "adx_reports_one_bar_dx",
    "stat_arb_claims_pairs_and_history",
    "multi_factor_invents_value_and_flow",
    "cross_sectional_momentum_has_no_peers",
    "move_finder_fills_missing_inputs",
    "ticker_page_claims_probability_and_backtest",
    "market_banner_ignores_coverage_gate",
    "published_surface_counts_are_stale",
)


def _wilder_rsi(prices: list[float], period: int = 14) -> pd.Series:
    """SMA-seeded Wilder RSI. The first value sits on price index ``period``."""
    series = pd.Series(prices, dtype=float)
    delta = series.diff()
    gain = delta.clip(lower=0).fillna(0.0).iloc[1:].to_numpy()
    loss = (-delta).clip(lower=0).fillna(0.0).iloc[1:].to_numpy()
    avg_gain = float(gain[:period].mean())
    avg_loss = float(loss[:period].mean())
    values = [np.nan] * period
    rs = avg_gain / avg_loss if avg_loss else np.inf
    values.append(100.0 - 100.0 / (1.0 + rs))
    for index in range(period, len(gain)):
        avg_gain = (avg_gain * (period - 1) + gain[index]) / period
        avg_loss = (avg_loss * (period - 1) + loss[index]) / period
        rs = avg_gain / avg_loss if avg_loss else np.inf
        values.append(100.0 - 100.0 / (1.0 + rs))
    return pd.Series(values, index=series.index)


def _constituent() -> Constituent:
    return Constituent(
        ticker="AAA",
        yahooTicker="AAA",
        companyName="Accuracy Fixture",
        sector="Information Technology",
    )


def _candidate(stock: pd.Series, spy: pd.Series) -> dict:
    frame = pd.DataFrame({"AAA": stock, "SPY": spy, "XLK": spy})
    rows = compute_alpha_candidates([_constituent()], frame, min_score=0, enrich_top=0)["candidates"]
    if len(rows) != 1:
        raise RuntimeError(f"expected one candidate, got {len(rows)}")
    return rows[0]


def _check_rsi() -> str | None:
    prices = [
        44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
        45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
        46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57,
        43.42, 42.66, 43.13,
    ]
    reference = _wilder_rsi(prices)
    series = pd.Series(prices, dtype=float)
    library = compute_rsi_series(series)
    batch = _batch_rsi(pd.DataFrame({"AAA": series}))["AAA"]
    gap = abs(float(reference.iloc[14]) - float(library.iloc[14]))
    if gap <= 1.0 and np.allclose(library.to_numpy(), batch.to_numpy(), equal_nan=True):
        return None
    return (
        f"SMA-seeded Wilder RSI at the first valid bar is {reference.iloc[14]:.2f}; "
        f"compute_rsi_series returns {library.iloc[14]:.2f} ({gap:.2f} points away). "
        f"The dashboard batch uses the same EWM seed ({batch.iloc[14]:.2f}). "
        "Both comments call this Wilder RSI."
    )


def _check_momentum_window() -> str | None:
    index = pd.bdate_range("2022-01-03", periods=230)
    stock = pd.Series(100.0, index=index)
    stock.iloc[-22] = 50.0
    spy = pd.Series(100.0, index=index)
    labeled = _candidate(stock, spy)["momentum20d"]
    trailing_20 = _pct(stock, 20)
    trailing_21 = _pct(stock, 21)
    if abs(labeled - trailing_20) <= 0.05:
        return None
    return (
        f"momentum20d is {labeled:.2f}. The 20-session return is {trailing_20:.2f} "
        f"and the 21-session return is {trailing_21:.2f}. The label follows the 21-session window."
    )


def _check_volatility_window() -> str | None:
    index = pd.bdate_range("2022-01-03", periods=230)
    stock = pd.Series(100.0, index=index)
    stock.iloc[-22] = 50.0
    returns = stock.pct_change()
    labeled = _candidate(stock, pd.Series(100.0, index=index))["volatility20d"]
    window_20 = _annualized_vol(returns.iloc[-20:]) or 0.0
    window_21 = _annualized_vol(returns.iloc[-21:]) or 0.0
    if abs(labeled - window_20) <= 0.05:
        return None
    return (
        f"volatility20d is {labeled:.2f}. Annualized volatility of the last 20 returns is "
        f"{window_20:.2f}; the last 21 returns are {window_21:.2f}. One older shock is included."
    )


def _check_relative_strength_dates() -> str | None:
    index = pd.bdate_range("2023-01-02", periods=260)
    spy = pd.Series(100.0, index=index)
    spy.iloc[-10:] = 40.0
    stock = pd.Series(110.0, index=index[:-15])
    stock.iloc[:-21] = 100.0
    labeled = _candidate(stock, spy)["rsVsSpy20d"]
    aligned = (_pct(stock, 20) or 0.0) - (_pct(spy.reindex(stock.index).dropna(), 20) or 0.0)
    if abs(labeled - aligned) <= 1.0:
        return None
    return (
        f"The stock's last session is {stock.index[-1].date()} and SPY's is {spy.index[-1].date()}. "
        f"Displayed 20-day relative strength is {labeled:.2f}. The same windows ended on the "
        f"stock's last session produce {aligned:.2f}. SPY's later crash is mixed into the stock's score."
    )


def _check_risk_adjusted_label() -> str | None:
    row = {
        "momentumScore": 50.0, "momentum20d": 0.0, "momentum63d": 0.0,
        "relativeStrengthScore": 50.0, "rsVsSpy20d": 0.0, "rsVsSector20d": 0.0,
        "trendScore": 50.0, "trendState": "flat",
        "riskScore": 90.0, "riskAdjustedScore": 10.0, "volatility20d": 10.0, "betaVsSpy": 1.0,
        "factorScore": 50.0, "factorExposure": "balanced beta",
        "regimeScore": 50.0, "regimeFit": "neutral",
        "catalystScore": 0.0, "catalystNotes": [], "revisionScore": 0.0,
    }
    state = next(item["state"] for item in _candidate_signals(row) if item["id"] == "risk_adjusted")
    if state != "bullish":
        return None
    return (
        "The Risk adjusted signal is bullish from riskScore 90 while riskAdjustedScore is 10. "
        "The signal and its backtest read the raw risk score, not technical score times risk score."
    )


def _check_walk_forward_entry() -> str | None:
    count = 260
    index = pd.bdate_range("2022-01-03", periods=count)
    stock = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.5, count)), index=index)
    spy = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.02, count)), index=index)
    stock.iloc[201:] *= 1.5
    result = _run_walk_forward_backtest(stock, spy, None, risk_mode="balanced", regime="risk_on")
    starts = (200, 220)
    same_close = float(np.mean([(stock.iloc[start + 20] / stock.iloc[start] - 1.0) * 100.0 for start in starts]))
    next_session = float(np.mean([(stock.iloc[start + 21] / stock.iloc[start + 1] - 1.0) * 100.0 for start in starts]))
    if result["sampleSize"] != 2 or abs(result["avgReturn"] - same_close) > 0.05:
        return None
    if result["avgReturn"] - next_session < 10.0:
        return None
    return (
        f"The walk-forward average is {result['avgReturn']:.2f}, matching decision-close windows at "
        f"{same_close:.2f}. The same 20-session hold started the next session averages {next_session:.2f}. "
        "A 50% gap on the session after the first decision is inside the reported return. "
        "The docstring calls this a walk-forward with no lookahead bias."
    )


def _check_alpha_backtest_gap() -> str | None:
    count = 320
    index = pd.bdate_range("2022-01-03", periods=count)
    stock = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.5, count)), index=index)
    spy = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.02, count)), index=index)
    stock.iloc[201:] *= 1.5
    directions = {
        signal: "bullish"
        for signal in (
            "alpha_score", "momentum", "relative_strength", "trend",
            "risk_adjusted", "factor_exposure", "regime_fit",
        )
    }
    rows = _backtest_alpha_signal(
        stock, spy, None, risk_mode="balanced", regime_override="risk_on", signal_directions=directions,
    )
    match = [row for row in rows if row["signal"] == "alpha_score" and row["horizonDays"] == 20]
    if len(match) != 1:
        return None
    row = match[0]
    if row["avgReturn"] < 15.0 or row["medianReturn"] > 6.0:
        return None
    return (
        f"The alpha-score 20-session backtest averages {row['avgReturn']:.2f} while its median is "
        f"{row['medianReturn']:.2f}. One decision-close window contains the 50% gap on the next session, "
        "so that gap raises the published win rate and average. The row has no cost field."
    )


def _check_alpha_confidence_label() -> str | None:
    plan = _trade_plan({
        "currentPrice": 100.0,
        "alphaScore": 75.0,
        "riskScore": 70.0,
        "expectedReturn20d": 6.0,
        "rsVsSpy20d": 5.0,
        "volatility20d": 20.0,
        "betaVsSpy": 1.0,
    })
    page = (ROOT / "frontend" / "src" / "components" / "AlphaCandidates.tsx").read_text()
    if plan["action"] != "BUY" or "calibration" in plan or "% confidence" not in page:
        return None
    return (
        f"The BUY plan's confidence is {plan['confidence']:.0f}, a weighted blend of the alpha score, "
        "risk score, and expected-return term. Alpha Candidates prints that number as percent confidence. "
        "The plan carries no calibration report."
    )


def _check_gross_alpha_gate() -> str | None:
    backtest = {
        "valid": True, "winRate": 70.0, "alphaAvgReturn": 3.10, "sampleSize": 30, "avgReturn": 4.0,
    }
    simulation = {"allScenariosSurvive": True, "scenarios": {}}
    confidence = {"confidence": 80.0, "sampleSize": 30, "trustworthy": True}
    gate = _apply_trade_gate(confidence, backtest, simulation)
    net_alpha = 3.10 - 0.25
    if not gate["gateConditions"]["alphaVsBenchmark"] or net_alpha >= 3.0:
        return None
    return (
        "A 3.10 gross alpha-versus-benchmark passes the 3.00 gate. "
        f"The scanner's own 25 bps round-trip cost would leave {net_alpha:.2f}, below that gate. "
        "Those costs are applied to the normal stress draws, not to this alpha figure."
    )


def _check_bear_stress() -> str | None:
    backtest = {
        "valid": True, "sampleSize": 30, "alphaAvgReturn": -4.0, "alphaStd": 0.01,
        "winRate": 40.0, "avgReturn": -4.0,
    }
    simulation = _run_simulation_validation(
        pd.Series(dtype=float), pd.Series(dtype=float), None, backtest,
        risk_mode="balanced", regime="neutral",
    )
    bear = simulation["scenarios"]["bear"]["avgReturn"]
    base = simulation["scenarios"]["base"]["avgReturn"]
    bull = simulation["scenarios"]["bull"]["avgReturn"]
    if bear < 0 and bear <= base:
        return None
    return (
        f"Historical alpha of -4.00 becomes base {base:.2f}, bear {bear:.2f} (survives="
        f"{simulation['scenarios']['bear']['survives']}), and bull {bull:.2f}. "
        "The bear case multiplies the edge by -0.5, so a loss is reported as a gain. "
        "The bull case multiplies it by 1.5 and makes the same loss worse."
    )


def _check_adx() -> str | None:
    short_index = pd.bdate_range("2024-01-01", periods=10)
    short_close = pd.Series(np.linspace(100.0, 101.0, len(short_index)), index=short_index)
    short_value = _compute_adx_vec(short_close + 1.0, short_close - 1.0, short_close)
    short_text = strategy_adx({"high": short_close + 1.0, "low": short_close - 1.0, "close": short_close})
    index = pd.bdate_range("2024-01-01", periods=40)
    alternating = np.where(np.arange(len(index)) % 2 == 0, 100.0, 103.0)
    alternating[-2:] = [120.0, 140.0]
    close = pd.Series(alternating, index=index)
    high, low = close + 1.5, close - 1.5
    prefixes = [
        _compute_adx_vec(high.iloc[:end], low.iloc[:end], close.iloc[:end])[0]
        for end in range(20, len(index) + 1)
    ]
    reported = prefixes[-1]
    smoothed = float(np.mean(prefixes[-14:]))
    signal = strategy_adx({"high": high, "low": low, "close": close})
    fabricated = short_value == (25.0, 25.0, 25.0) and "borderline trending" in short_text["reasoning"]
    spike = reported > 25.0 and smoothed < 20.0 and signal["signal"] == "BUY"
    if not fabricated and not spike:
        return None
    return (
        f"Ten bars produce ADX/DI {short_value[0]:.1f}/{short_value[1]:.1f}/{short_value[2]:.1f} "
        "and the text calls that borderline trending. On a choppy series with a two-bar spike, "
        f"the reported ADX is {reported:.1f} and the signal is {signal['signal']}. "
        f"The mean of the last 14 one-bar readings is {smoothed:.1f}, which would not clear 25."
    )


def _check_stochastic_cross() -> str | None:
    index = pd.bdate_range("2024-01-01", periods=40)
    close = pd.Series(np.concatenate([np.linspace(80.0, 140.0, 30), np.linspace(140.0, 150.0, 10)]), index=index)
    high, low = close + 1.0, close - 1.0
    highest = high.rolling(14, min_periods=14).max()
    lowest = low.rolling(14, min_periods=14).min()
    percent_k = (close - lowest) / (highest - lowest) * 100.0
    percent_d = percent_k.rolling(3).mean()
    result = strategy_stochastic({"high": high, "low": low, "close": close})
    already_below = float(percent_k.iloc[-2]) <= float(percent_d.iloc[-2])
    still_below = float(percent_k.iloc[-1]) <= float(percent_d.iloc[-1])
    if "has crossed" not in result["reasoning"] or not (already_below and still_below):
        return None
    return (
        f"%K/%D at the prior bar is {percent_k.iloc[-2]:.1f}/{percent_d.iloc[-2]:.1f} and at the last bar "
        f"{percent_k.iloc[-1]:.1f}/{percent_d.iloc[-1]:.1f}. %K was already below %D. "
        f"The {result['signal']} text says a cross occurred."
    )


def _check_stat_arb() -> str | None:
    close = pd.Series([100.0] * 19 + [50.0])
    result = strategy_stat_arb({"close": close, "sma20": close.rolling(20).mean()})
    claims_history = "Historically" in result["reasoning"]
    claims_pairs = "pairs" in result["description"].lower()
    if not claims_history and not claims_pairs:
        return None
    return (
        f"The description says {result['description']!r}, but the function reads one close series. "
        f"Signal {result['signal']} adds: {result['reasoning'][:180]}"
    )


def _check_multi_factor() -> str | None:
    close = pd.Series(np.linspace(100.0, 130.0, 40))
    volume = pd.Series(np.full(40, 1_000_000.0))
    result = strategy_multi_factor({"close": close, "volume": volume})
    claims_value = "value" in result["description"].lower()
    claims_institutions = "institutional" in result["reasoning"].lower()
    if not claims_value and not claims_institutions:
        return None
    return (
        f"Description: {result['description']}. Reasoning: {result['reasoning']} "
        "The inputs are close and volume only. There is no valuation factor and no ownership data."
    )


def _check_cross_sectional() -> str | None:
    close = pd.Series(np.linspace(100.0, 140.0, 80))
    result = strategy_momentum({"close": close, "rsi": pd.Series(np.full(80, 55.0))})
    if result["name"] != "Cross-Sectional Momentum" or "outperforming" not in result["reasoning"]:
        return None
    return (
        f"Name is {result['name']!r}. Reasoning says the stock is outperforming, "
        "but the score is a weighted average of that stock's own 5-, 21-, and 63-session returns. "
        "No second security is passed in."
    )


def _check_move_finder() -> str | None:
    row = {
        "symbol": "AAA", "price": 10, "changePercentage": 20, "volume": 5_000_000,
        "priceAvg50": 9, "priceAvg200": 8, "yearHigh": 12, "yearLow": 6,
        "marketCap": 1_000_000_000, "dayLow": 9.5, "dayHigh": 10.2,
    }
    with patch("app.services.move_finder._fetch_fmp_quote", return_value=None):
        missing = _score_move({**row, "yearHigh": None, "yearLow": None})[1]
    with patch("app.services.move_finder._fetch_fmp_quote", return_value={"volume": 1_000_000, "price": 10}):
        low_volume = _score_move(row)[0]
    with patch("app.services.move_finder._fetch_fmp_quote", return_value={"volume": 100_000_000, "price": 10}):
        high_volume = _score_move(row)[0]
    claims_relative = "relative volume" in inspect.getdoc(find_runner_moves).lower()
    drops_volume = missing["volume"] == 0 and row["volume"] >= 200_000
    fills_range = missing["position52wPct"] == 50.0
    uses_absolute = high_volume > low_volume
    if not (drops_volume or fills_range or (claims_relative and uses_absolute)):
        return None
    return (
        f"A gainer row with volume {row['volume']:,} and no quote is stored as volume {missing['volume']}. "
        f"Missing 52-week high and low become position {missing['position52wPct']:.2f}. "
        f"Absolute quote volume {1_000_000:,} scores {low_volume:.2f} and {100_000_000:,} scores {high_volume:.2f}. "
        "The docstring calls this relative volume; no average-volume input exists."
    )


def _check_market_banner() -> str | None:
    _coverage, api_risk, _confidence = _risk_assessment(3, 2, 15)
    summary = (ROOT / "frontend" / "src" / "lib" / "marketConditions.ts").read_text()
    page = (ROOT / "frontend" / "src" / "components" / "MarketIndicators.tsx").read_text()
    local_risk = "Elevated" if "pct >= 50 ? \"Elevated\"" in summary else ""
    if api_risk != "Unknown" or local_risk != "Elevated":
        return None
    if "value={summary.riskLevel}" not in page or "coverage < 50" in summary:
        return None
    return (
        "With 3 of 15 inputs fetched and 2 of those triggered, the API risk level is Unknown "
        "because coverage is below 50%. The same 2/3 triggered ratio is Elevated in the page's "
        "own summary, and the Overall card renders that local summary."
    )


def _check_published_counts() -> str | None:
    readme = (ROOT / "README.md").read_text()
    architecture = (ROOT / "docs" / "ARCHITECTURE.md").read_text()
    terminal_doc = (ROOT / "docs" / "RESEARCH_TERMINAL.md").read_text()
    navigation = (ROOT / "frontend" / "src" / "lib" / "navigation.ts").read_text()
    routes = (ROOT / "backend" / "app" / "terminal_api.py").read_text()
    primary_nav = navigation.split("export const MARKET_TOOLS", 1)[0]
    nav_count = primary_nav.count('label: "')
    route_count = routes.count("@router.get") + routes.count("@router.post")
    stale: list[str] = []
    if nav_count == 5 and "The primary navigation has four entries" in readme:
        stale.append(f"navigation has {nav_count} entries, including Legacy; README says four")
    if route_count == 26 and "19 terminal HTTP operations" in terminal_doc:
        stale.append(f"terminal API has {route_count} operations; Research Terminal doc says 19")
    if len(METHODS) == 21 and "eighteen method families" in architecture:
        stale.append(f"method registry has {len(METHODS)} families; architecture doc says eighteen")
    if "Machine Learning Alpha composite" in readme:
        stale.append("README lists Machine Learning Alpha; the strategy names itself Feature-Weighted Alpha and is a five-term rule")
    if not stale:
        return None
    return " ".join(sentence[0].upper() + sentence[1:] + "." for sentence in stale)


def _check_ticker_page_claims() -> str | None:
    text = RESEARCH_PAGE.read_text()
    probability = "probability of profit is higher" in text
    backtest = "Use backtest key to filter in backtests." in text
    if not probability and not backtest:
        return None
    return (
        "The ticker research page says RSI option ideas are where probability of profit is higher, "
        "and it tells the reader to use a backtest key to filter in backtests. "
        "The suggestion is a client-side rule on RSI, GBM, or Monte Carlo flags. No probability or backtest is attached."
    )


_CHECKS: tuple[tuple[str, str, str, str, Callable[[], str | None]], ...] = (
    ("rsi_not_wilder", "high", "Indicators", "Shared RSI is Wilder RSI.", _check_rsi),
    ("momentum_window_mislabeled", "high", "Ranking", "momentum20d is a 20-session return.", _check_momentum_window),
    ("volatility_window_mislabeled", "high", "Ranking", "volatility20d uses 20 returns.", _check_volatility_window),
    ("relative_strength_date_mismatch", "high", "Ranking", "Relative strength uses the same end session for the stock and SPY.", _check_relative_strength_dates),
    ("risk_adjusted_ignores_risk_adjusted_score", "medium", "Ranking", "The risk-adjusted signal uses riskAdjustedScore.", _check_risk_adjusted_label),
    ("walk_forward_uses_decision_close", "medium", "Institutional", "Walk-forward return starts after the decision close.", _check_walk_forward_entry),
    ("alpha_backtest_includes_signal_gap", "high", "Ranking", "Alpha signal backtests start after the decision close.", _check_alpha_backtest_gap),
    ("alpha_confidence_percent_has_no_calibration", "medium", "Ranking", "Alpha confidence is a calibrated probability.", _check_alpha_confidence_label),
    ("institutional_gate_uses_gross_alpha", "medium", "Institutional", "The alpha gate uses the scanner's stated round-trip cost.", _check_gross_alpha_gate),
    ("bear_stress_flips_a_losing_edge", "high", "Institutional", "A bear stress makes a losing edge worse, not better.", _check_bear_stress),
    ("adx_reports_one_bar_dx", "high", "Indicators", "ADX is the smoothed average of DX, and short history stays missing.", _check_adx),
    ("stochastic_level_called_a_cross", "medium", "Indicators", "A stochastic cross requires %K to change sides versus %D.", _check_stochastic_cross),
    ("stat_arb_claims_pairs_and_history", "medium", "Research labels", "Statistical arbitrage here is a pairs test with measured reversion.", _check_stat_arb),
    ("multi_factor_invents_value_and_flow", "medium", "Research labels", "The multi-factor model uses a value factor and institutional holdings.", _check_multi_factor),
    ("cross_sectional_momentum_has_no_peers", "medium", "Research labels", "Cross-sectional momentum compares a stock with other stocks.", _check_cross_sectional),
    ("move_finder_fills_missing_inputs", "medium", "Move finder", "Missing volume and 52-week range stay missing, and volume is relative.", _check_move_finder),
    ("ticker_page_claims_probability_and_backtest", "high", "Research labels", "Option copy claims a probability of profit only when one is computed.", _check_ticker_page_claims),
    ("market_banner_ignores_coverage_gate", "medium", "Market indicators", "The market Overall banner uses the API risk level.", _check_market_banner),
    ("published_surface_counts_are_stale", "medium", "Published inventory", "Navigation, terminal route, and method counts match the docs.", _check_published_counts),
)


def review() -> list[Finding]:
    """Return the inaccuracies the current code still produces."""
    findings: list[Finding] = []
    for finding_id, severity, area, claim, check in _CHECKS:
        evidence = check()
        if evidence:
            findings.append(Finding(finding_id, severity, area, claim, evidence))
    return findings


def format_report(findings: list[Finding]) -> str:
    lines = [
        f"Accuracy review: {len(findings)} open inaccuracies.",
        "High means a displayed number or trade label can point the wrong way.",
        "",
    ]
    for finding in findings:
        lines.append(f"[{finding.severity}] {finding.id} · {finding.area}")
        lines.append(f"  Claim: {finding.claim}")
        lines.append(f"  Observed: {finding.evidence}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    findings = review()
    sys.stdout.write(format_report(findings))
    if "--strict" in args:
        return 1 if findings else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
