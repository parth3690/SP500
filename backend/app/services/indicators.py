"""
Shared technical indicator computations (single source of truth for formulas).
Used by research.py for single-ticker indicators; rsi_scan.py uses the same
RSI formula (Wilder EWM, alpha=1/period) in vectorized batch form.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_sma_series(s: pd.Series, period: int) -> pd.Series:
    return s.rolling(window=period, min_periods=period).mean()


def compute_ema_series(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False).mean()


def compute_rsi_series(s: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI: alpha=1/period, RS = avg_gain/avg_loss, RSI = 100 - 100/(1+RS)."""
    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi.iloc[:period] = np.nan
    return rsi


def compute_macd_series(s: pd.Series) -> dict[str, pd.Series]:
    ema12 = s.ewm(span=12, adjust=False).mean()
    ema26 = s.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    histogram = macd_line - signal_line
    return {"macdLine": macd_line, "signalLine": signal_line, "histogram": histogram}


def compute_bollinger_series(
    s: pd.Series, period: int = 20, num_std: float = 2.0
) -> dict[str, pd.Series]:
    middle = s.rolling(window=period, min_periods=period).mean()
    std = s.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return {"upper": upper, "middle": middle, "lower": lower}


def compute_weekly_sma_series(close: pd.Series, sessions: pd.DatetimeIndex, period: int = 200) -> pd.Series:
    """Completed exchange weeks only, available from their actual last session.

    sessions must extend through the end of close's final week. Missing week-end
    closes invalidate the window; do not substitute an earlier session's close.
    """
    if close.empty:
        return pd.Series(index=close.index, dtype=float)
    ends = pd.Series(sessions, index=sessions).groupby(sessions.to_period("W-FRI")).last()
    ends = pd.DatetimeIndex(ends[ends <= close.index[-1]])
    weekly = close.reindex(ends).where(lambda s: np.isfinite(s) & (s > 0))
    average = weekly.rolling(period, min_periods=period).mean()
    return average.reindex(close.index, method="ffill")


def chart_strategy_levels(close: pd.Series, weekly_average: pd.Series, lookback: int) -> dict:
    """User-defined current chart references, not historical signals or forecasts."""
    result = {"version": "chart-user-rules-v1", "buyLevel": None, "buyMet": None,
              "sellLevel": None, "sellMet": None, "swingLow": None, "swingHigh": None,
              "lowSession": None, "highSession": None}
    if close.empty:
        return result
    current = close.iloc[-1]
    weekly = weekly_average.iloc[-1]
    if np.isfinite(current) and current > 0 and np.isfinite(weekly) and weekly > 0:
        result.update(buyLevel=float(weekly), buyMet=bool(current <= weekly))
    window = close.tail(lookback)
    valid = window.where(np.isfinite(window) & (window > 0)).dropna()
    if len(valid) < 2:
        return result
    low_date = valid.idxmin()
    # A confirmed peak needs three observed sessions on each side; the current
    # upswing cannot keep moving the target upward before it can be reached.
    peaks = window.where(window == window.rolling(7, center=True, min_periods=7).max()).dropna()
    following = peaks.loc[peaks.index > low_date]
    if following.empty:
        return result
    high_date = following.idxmax()
    low, high = float(valid.loc[low_date]), float(following.loc[high_date])
    if high <= low:
        return result
    target = low + 2.618 * (high - low)
    result.update(swingLow=low, swingHigh=high, lowSession=low_date.date().isoformat(),
                  highSession=high_date.date().isoformat(), sellLevel=target,
                  sellMet=bool(current >= target) if np.isfinite(current) and current > 0 else None)
    return result
