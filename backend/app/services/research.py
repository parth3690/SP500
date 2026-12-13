from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from .fmp import fetch_fmp_quote, fetch_fmp_research_fundamentals, fmp_symbol, merge_fmp_live_into_research
from .indicators import (
    compute_bollinger_series,
    compute_ema_series,
    compute_macd_series,
    compute_rsi_series,
    compute_sma_series,
    compute_weekly_sma_series,
)
from .prices import fetch_fmp_price_history


# ── Data Fetching ──────────────────────────────────────────────────────────


def _positive_number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _price_candidates_from_quote(quote: Optional[dict[str, Any]]) -> list[float]:
    if not quote:
        return []
    candidates: list[float] = []
    for key in ("price", "previousClose"):
        value = _positive_number(quote.get(key))
        if value is not None:
            candidates.append(value)
    return candidates


def _history_quote_mismatch(history: pd.DataFrame, quote: Optional[dict[str, Any]]) -> bool:
    """
    Catch impossible mixed-source payloads, e.g. a $28 live quote with a $164 daily
    history. Daily bars may be previous close or intraday, so accept either quote
    price or previousClose when available.
    """
    candidates = _price_candidates_from_quote(quote)
    if history.empty or "Close" not in history.columns or not candidates:
        return False
    quote_timestamp = quote.get("timestamp") if quote else None
    if quote_timestamp is not None:
        try:
            quote_date = datetime.fromtimestamp(int(quote_timestamp), tz=timezone.utc).date()
            history_date = pd.Timestamp(history["Close"].dropna().index[-1]).date()
            if quote_date - history_date > timedelta(days=7):
                return True
        except (TypeError, ValueError, OSError, IndexError):
            pass
    close = _positive_number(history["Close"].dropna().iloc[-1])
    if close is None:
        return False
    distance = min(abs(close - candidate) / candidate for candidate in candidates)
    return distance > 0.35


def _trim_history_to_end(history: pd.DataFrame, end_date: date) -> pd.DataFrame:
    """Enforce the requested end date even when a provider returns extra bars."""
    if history is None or history.empty:
        return history
    original_attrs = dict(history.attrs)
    trimmed = history.copy()
    index = pd.to_datetime(trimmed.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)
    trimmed.index = index
    trimmed = trimmed.loc[trimmed.index.normalize() <= pd.Timestamp(end_date)]
    trimmed.attrs.update(original_attrs)
    return trimmed


def _sanitize_fundamentals(fundamentals: dict[str, Any]) -> dict[str, Any]:
    """Normalize valuation fields where non-positive ratios are not meaningful."""
    cleaned = dict(fundamentals)
    for key in ("trailingPE", "forwardPE", "priceToSales"):
        cleaned[key] = _positive_number(cleaned.get(key))
    return cleaned


def fetch_single_ticker_ohlcv(
    yahoo_ticker: str,
    display_start: Optional[date] = None,
    display_end: Optional[date] = None,
    days: int = 365,
) -> pd.DataFrame:
    """Fetch daily OHLCV data for a single ticker via yfinance."""
    import yfinance as yf

    if display_end is None:
        display_end = date.today()
    if display_start is None:
        display_start = display_end - timedelta(days=days)

    fetch_end = display_end + timedelta(days=1)
    fetch_start = display_start - timedelta(days=1600)

    df = pd.DataFrame()
    yahoo_error: Optional[Exception] = None
    try:
        df = yf.download(
            tickers=yahoo_ticker,
            start=fetch_start.isoformat(),
            end=fetch_end.isoformat(),
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
    except Exception as exc:
        yahoo_error = exc

    source = "Yahoo Finance"
    if df is None or df.empty:
        df = fetch_fmp_price_history(yahoo_ticker, fetch_start, fetch_end)
        source = "Financial Modeling Prep"
    if df is None or df.empty:
        detail = f": {yahoo_error}" if yahoo_error else ""
        raise ValueError(f"No data available for {yahoo_ticker} from Yahoo or FMP{detail}")

    if isinstance(df.columns, pd.MultiIndex):
        level0 = df.columns.get_level_values(0).tolist()
        if "Close" in level0:
            df.columns = level0
        else:
            df.columns = df.columns.get_level_values(1).tolist()

    df = df.loc[:, ~df.columns.duplicated()]

    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing {col} column for {yahoo_ticker}")

    result = df[required + (["Adj Close"] if "Adj Close" in df.columns else [])].dropna(subset=["Close"]).sort_index()

    for col in required:
        if isinstance(result[col], pd.DataFrame):
            result[col] = result[col].iloc[:, 0]

    result = _trim_history_to_end(result, display_end)
    if result.empty:
        raise ValueError(f"No data available for {yahoo_ticker} on or before {display_end.isoformat()}")
    result.attrs["source"] = source
    return result


def fetch_ticker_info(yahoo_ticker: str) -> dict[str, Any]:
    """Fetch fundamental data from yfinance."""
    import yfinance as yf

    yahoo_info: dict[str, Any] = {}
    try:
        t = yf.Ticker(yahoo_ticker)
        info = t.info or {}
        yahoo_info = {
            "trailingPE": info.get("trailingPE"),
            "forwardPE": info.get("forwardPE"),
            "priceToSales": info.get("priceToSalesTrailing12Months"),
            "marketCap": info.get("marketCap"),
            "fiftyTwoWeekHigh": info.get("fiftyTwoWeekHigh"),
            "fiftyTwoWeekLow": info.get("fiftyTwoWeekLow"),
            "beta": info.get("beta"),
            "dividendYield": info.get("dividendYield"),
            "source": "Yahoo Finance",
        }
    except Exception:
        pass
    yahoo_info["fieldSources"] = {key: "Yahoo Finance" for key in
        ("trailingPE", "forwardPE", "priceToSales") if yahoo_info.get(key) is not None}
    if all(yahoo_info.get(key) is not None for key in ("trailingPE", "forwardPE", "marketCap", "beta", "priceToSales")):
        return _sanitize_fundamentals(yahoo_info)
    fallback = fetch_fmp_research_fundamentals(yahoo_ticker)
    for key, value in fallback.items():
        if yahoo_info.get(key) is None and value is not None:
            yahoo_info[key] = value
            if key in ("trailingPE", "forwardPE", "priceToSales"):
                yahoo_info["fieldSources"][key] = fallback.get("source")
    return _sanitize_fundamentals(yahoo_info)


# ── Utility ────────────────────────────────────────────────────────────────


def _clean_series(s: pd.Series) -> list:
    """Convert a pandas Series to a list, replacing NaN/Inf with None and rounding."""
    arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
    out: list = [None] * len(arr)
    for i in range(len(arr)):
        v = arr[i]
        if np.isfinite(v):
            out[i] = round(float(v), 4)
    return out


def _clean_list(lst: list) -> list:
    out: list = [None] * len(lst)
    for i, v in enumerate(lst):
        if v is not None:
            try:
                if math.isfinite(v):
                    out[i] = round(float(v), 4)
            except (TypeError, ValueError):
                out[i] = v
    return out


# ── Vectorized Technical Indicators (pandas/numpy) ───────────────────────


def compute_fibonacci(prices: pd.Series) -> dict[str, float]:
    high = float(prices.max())
    low = float(prices.min())
    diff = high - low
    return {
        "high": round(high, 2),
        "low": round(low, 2),
        "level_0": round(high, 2),
        "level_236": round(high - diff * 0.236, 2),
        "level_382": round(high - diff * 0.382, 2),
        "level_500": round(high - diff * 0.500, 2),
        "level_618": round(high - diff * 0.618, 2),
        "level_786": round(high - diff * 0.786, 2),
        "level_1000": round(low, 2),
    }


# ── Precomputed-indicator dict type ────────────────────────────────────────
# Strategies receive this dict so nothing is recomputed.
# Keys:  close (pd.Series), high, low, volume (pd.Series),
#        sma20, sma50, sma200 (pd.Series), rsi (pd.Series),
#        macd (dict of pd.Series), bollinger (dict of pd.Series)


def _volatility_vec(close: pd.Series, period: int = 20) -> float:
    ret = close.iloc[-period:].pct_change().dropna()
    if ret.empty:
        return 0.02
    return float(ret.std())


def strategy_trend_following(ind: dict[str, Any]) -> dict[str, Any]:
    close = ind["close"]
    sma20 = ind["sma20"]
    sma50 = ind["sma50"]
    macd_data = ind["macd"]

    current_price = float(close.iloc[-1])
    sma50_val = float(sma50.iloc[-1]) if pd.notna(sma50.iloc[-1]) else None
    sma20_val = float(sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else None

    if sma50_val is None or sma20_val is None:
        return {
            "name": "Time-Series Trend Following", "icon": "📈",
            "description": "Identifies market trends using moving averages and MACD",
            "signal": "NEUTRAL", "confidence": 30.0, "metrics": {},
            "reasoning": "Insufficient data to compute moving averages.",
        }

    trend_strength = ((current_price - sma50_val) / sma50_val) * 100.0
    histogram = float(macd_data["histogram"].iloc[-1])

    signal, confidence = "NEUTRAL", 30.0
    reasoning = ""
    if sma20_val > sma50_val and histogram > 0:
        signal, confidence = "BUY", min(90.0, 50.0 + abs(trend_strength) * 2.0)
        reasoning = (
            f"BUY because the 20-day SMA (${sma20_val:.2f}) is above the 50-day SMA (${sma50_val:.2f}), "
            f"confirming an uptrend. The MACD histogram is positive ({histogram:.3f}), indicating "
            f"bullish momentum is accelerating. Price is {abs(trend_strength):.1f}% above the 50-day average."
        )
    elif sma20_val < sma50_val and histogram < 0:
        signal, confidence = "SELL", min(90.0, 50.0 + abs(trend_strength) * 2.0)
        reasoning = (
            f"SELL because the 20-day SMA (${sma20_val:.2f}) has crossed below the 50-day SMA (${sma50_val:.2f}), "
            f"confirming a downtrend. The MACD histogram is negative ({histogram:.3f}), indicating "
            f"bearish momentum is increasing. Price is {abs(trend_strength):.1f}% below the 50-day average."
        )
    else:
        parts = []
        if sma20_val > sma50_val:
            parts.append(f"The 20-day SMA (${sma20_val:.2f}) is above the 50-day SMA (${sma50_val:.2f}), suggesting an uptrend")
        else:
            parts.append(f"The 20-day SMA (${sma20_val:.2f}) is below the 50-day SMA (${sma50_val:.2f}), suggesting a downtrend")
        if histogram > 0:
            parts.append(f"but MACD histogram is positive ({histogram:.3f}), hinting at potential reversal upward")
        else:
            parts.append(f"but MACD histogram is negative ({histogram:.3f}), hinting at potential reversal downward")
        reasoning = "NEUTRAL — mixed signals. " + ", ".join(parts) + ". Wait for confirmation before acting."

    return {
        "name": "Time-Series Trend Following", "icon": "📈",
        "description": "Identifies market trends using moving averages and MACD",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "SMA 20": f"${sma20_val:.2f}", "SMA 50": f"${sma50_val:.2f}",
            "MACD": f"{float(macd_data['macdLine'].iloc[-1]):.3f}",
            "Trend Strength": f"{trend_strength:.2f}%",
        },
    }


def strategy_multi_factor(ind: dict[str, Any]) -> dict[str, Any]:
    close = ind["close"]
    volumes = ind["volume"]
    n = len(close)
    current_price = float(close.iloc[-1])
    returns_30d = (current_price - float(close.iloc[-30])) / float(close.iloc[-30]) if n >= 30 else 0.0
    momentum_factor = 1 if returns_30d > 0.05 else (-1 if returns_30d < -0.05 else 0)

    avg_volume = float(volumes.mean()) if len(volumes) > 0 else 1.0
    current_vol = float(volumes.iloc[-1]) if len(volumes) > 0 else 1.0
    volume_ratio = current_vol / avg_volume if avg_volume else 1.0
    quality_factor = 1 if 0.8 < volume_ratio < 1.5 else -1

    vol = _volatility_vec(close)
    low_vol_factor = 1 if vol < 0.02 else (-1 if vol > 0.04 else 0)

    composite = (momentum_factor * 2 + quality_factor + low_vol_factor) / 4.0

    signal = "BUY" if composite > 0.3 else ("SELL" if composite < -0.3 else "NEUTRAL")
    confidence = min(85.0, abs(composite) * 100.0)

    # Build reasoning
    factors = []
    if momentum_factor == 1:
        factors.append(f"30-day return is strong at +{returns_30d*100:.1f}% (bullish momentum)")
    elif momentum_factor == -1:
        factors.append(f"30-day return is weak at {returns_30d*100:.1f}% (bearish momentum)")
    else:
        factors.append(f"30-day return is flat at {returns_30d*100:.1f}% (neutral momentum)")

    if quality_factor == 1:
        factors.append(f"volume ratio ({volume_ratio:.2f}x avg) is healthy, indicating institutional participation")
    else:
        factors.append(f"volume ratio ({volume_ratio:.2f}x avg) is abnormal, suggesting caution")

    if low_vol_factor == 1:
        factors.append(f"daily volatility is low ({vol*100:.2f}%), favorable for stable returns")
    elif low_vol_factor == -1:
        factors.append(f"daily volatility is high ({vol*100:.2f}%), increasing risk")
    else:
        factors.append(f"daily volatility is moderate ({vol*100:.2f}%)")

    reasoning = f"{signal} — composite score is {composite*100:.1f}%. " + ". ".join(f.capitalize() if i == 0 else f for i, f in enumerate(factors)) + "."

    return {
        "name": "Multi-Factor Equity Model", "icon": "⚖️",
        "description": "Combines value, momentum, quality, and low-volatility factors",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "Momentum (30d)": f"{returns_30d * 100:.2f}%",
            "Quality Score": f"{quality_factor * 100}%",
            "Volatility": f"{vol * 100:.2f}%",
            "Composite Score": f"{composite * 100:.1f}%",
        },
    }


def strategy_momentum(ind: dict[str, Any]) -> dict[str, Any]:
    close = ind["close"]
    rsi_s = ind["rsi"]
    n = len(close)
    current_price = float(close.iloc[-1])
    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0

    returns_1w = (current_price - float(close.iloc[-5])) / float(close.iloc[-5]) if n >= 5 else 0.0
    returns_1m = (current_price - float(close.iloc[-21])) / float(close.iloc[-21]) if n >= 21 else 0.0
    returns_3m = (current_price - float(close.iloc[-63])) / float(close.iloc[-63]) if n >= 63 else 0.0

    rs_score = (returns_1w * 0.5 + returns_1m * 0.3 + returns_3m * 0.2) * 100.0

    signal, confidence = "NEUTRAL", 50.0
    reasoning = ""
    if rsi > 70 and rs_score > 10:
        signal, confidence = "SELL", min(80.0, 50.0 + abs(rsi - 70))
        reasoning = (
            f"SELL — RSI is {rsi:.1f} (above 70 = overbought territory), meaning the stock has been "
            f"bought aggressively and is likely overextended. Combined with a relative strength score "
            f"of +{rs_score:.1f}%, the price may be due for a pullback as profit-taking kicks in."
        )
    elif rsi < 30 and rs_score < -10:
        signal, confidence = "BUY", min(80.0, 50.0 + abs(30 - rsi))
        reasoning = (
            f"BUY — RSI is {rsi:.1f} (below 30 = oversold territory), meaning selling pressure has been "
            f"extreme and the stock is likely undervalued short-term. With a relative strength score of "
            f"{rs_score:.1f}%, a bounce-back rally is probable."
        )
    elif rs_score > 5 and rsi > 50:
        signal, confidence = "BUY", 60.0
        reasoning = (
            f"BUY — Moderate bullish momentum. RSI is {rsi:.1f} (above 50 centerline, positive bias) "
            f"and the relative strength score is +{rs_score:.1f}%, showing the stock is outperforming. "
            f"1-week return: {returns_1w*100:+.1f}%, 1-month: {returns_1m*100:+.1f}%."
        )
    elif rs_score < -5 and rsi < 50:
        signal, confidence = "SELL", 60.0
        reasoning = (
            f"SELL — Moderate bearish momentum. RSI is {rsi:.1f} (below 50 centerline, negative bias) "
            f"and the relative strength score is {rs_score:.1f}%, showing the stock is underperforming. "
            f"1-week return: {returns_1w*100:+.1f}%, 1-month: {returns_1m*100:+.1f}%."
        )
    else:
        reasoning = (
            f"NEUTRAL — No clear momentum direction. RSI is {rsi:.1f} (mid-range) and relative strength "
            f"score is {rs_score:+.1f}%. Neither overbought nor oversold. "
            f"1-week: {returns_1w*100:+.1f}%, 1-month: {returns_1m*100:+.1f}%, 3-month: {returns_3m*100:+.1f}%."
        )

    return {
        "name": "Cross-Sectional Momentum", "icon": "🚀",
        "description": "Analyzes relative strength and momentum indicators",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "RSI": f"{rsi:.2f}", "RS Score": f"{rs_score:.2f}%",
            "1W Return": f"{returns_1w * 100:.2f}%",
            "1M Return": f"{returns_1m * 100:.2f}%",
        },
    }


def strategy_stat_arb(ind: dict[str, Any]) -> dict[str, Any]:
    close = ind["close"]
    sma20 = ind["sma20"]
    mean = float(sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else None
    current_price = float(close.iloc[-1])

    if mean is None or mean == 0:
        return {
            "name": "Statistical Arbitrage", "icon": "🎯",
            "description": "Mean reversion and pairs trading opportunities",
            "signal": "NEUTRAL", "confidence": 30.0, "metrics": {},
            "reasoning": "Insufficient data to compute statistical bands.",
        }

    recent = close.iloc[-20:]
    std_dev = float(recent.std(ddof=0))

    if std_dev == 0:
        return {
            "name": "Statistical Arbitrage", "icon": "🎯",
            "description": "Mean reversion and pairs trading opportunities",
            "signal": "NEUTRAL", "confidence": 30.0, "metrics": {},
            "reasoning": "Price volatility is zero — no statistical spread to trade.",
        }

    z_score = (current_price - mean) / std_dev
    upper_band = mean + std_dev * 2
    lower_band = mean - std_dev * 2
    dev_pct = ((current_price - mean) / mean) * 100.0

    signal, confidence = "NEUTRAL", abs(z_score) * 25.0
    reasoning = ""
    if z_score < -2:
        signal, confidence = "BUY", min(85.0, 50.0 + abs(z_score) * 15.0)
        reasoning = (
            f"BUY — Price (${current_price:.2f}) is {abs(dev_pct):.1f}% below the 20-day mean (${mean:.2f}) "
            f"with a z-score of {z_score:.2f}. This is below the lower Bollinger band (${lower_band:.2f}), "
            f"an extreme deviation. Historically, prices tend to revert to the mean from this level."
        )
    elif z_score > 2:
        signal, confidence = "SELL", min(85.0, 50.0 + abs(z_score) * 15.0)
        reasoning = (
            f"SELL — Price (${current_price:.2f}) is {dev_pct:.1f}% above the 20-day mean (${mean:.2f}) "
            f"with a z-score of +{z_score:.2f}. This is above the upper Bollinger band (${upper_band:.2f}), "
            f"an extreme deviation. Mean reversion suggests the price is likely to pull back."
        )
    elif z_score < -1:
        signal, confidence = "BUY", 40.0
        reasoning = (
            f"BUY (weak) — Price is moderately below the mean. Z-score of {z_score:.2f} suggests the stock "
            f"is trading ${abs(current_price - mean):.2f} below its 20-day average of ${mean:.2f}. "
            f"Partial mean reversion opportunity, but not at extreme levels yet."
        )
    elif z_score > 1:
        signal, confidence = "SELL", 40.0
        reasoning = (
            f"SELL (weak) — Price is moderately above the mean. Z-score of +{z_score:.2f} suggests the stock "
            f"is trading ${current_price - mean:.2f} above its 20-day average of ${mean:.2f}. "
            f"Partial overextension, but not at extreme levels yet."
        )
    else:
        reasoning = (
            f"NEUTRAL — Price (${current_price:.2f}) is close to the 20-day mean (${mean:.2f}) with a "
            f"z-score of {z_score:+.2f}. No significant deviation detected. The stock is trading within "
            f"normal statistical bounds (${lower_band:.2f} – ${upper_band:.2f})."
        )

    return {
        "name": "Statistical Arbitrage", "icon": "🎯",
        "description": "Mean reversion and pairs trading opportunities",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "Z-Score": f"{z_score:.2f}",
            "Upper Band": f"${upper_band:.2f}",
            "Lower Band": f"${lower_band:.2f}",
            "Mean Price": f"${mean:.2f}",
        },
    }


def strategy_ml_alpha(ind: dict[str, Any]) -> dict[str, Any]:
    close = ind["close"]
    volumes = ind["volume"]
    rsi_s = ind["rsi"]
    macd_data = ind["macd"]
    rsi = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
    vol = _volatility_vec(close)

    avg_vol = float(volumes.iloc[-20:-1].mean()) if len(volumes) >= 20 else (float(volumes.mean()) if len(volumes) > 0 else 1.0)
    current_vol = float(volumes.iloc[-1]) if len(volumes) > 0 else 0.0
    volume_anomaly = current_vol > avg_vol * 1.5

    momentum = (float(close.iloc[-1]) - float(close.iloc[-5])) / float(close.iloc[-5]) if len(close) >= 5 else 0.0

    # Feature scores
    f_mom = momentum * 0.3
    f_rsi = (1 if rsi < 30 else (-1 if rsi > 70 else 0)) * 0.25
    f_macd = (1 if float(macd_data["histogram"].iloc[-1]) > 0 else -1) * 0.2
    f_vol = (1 if vol < 0.02 else (-1 if vol > 0.04 else 0)) * 0.15
    f_volano = (1 if volume_anomaly else 0) * 0.1

    ml_score = f_mom + f_rsi + f_macd + f_vol + f_volano

    signal = "BUY" if ml_score > 0.3 else ("SELL" if ml_score < -0.3 else "NEUTRAL")
    confidence = min(75.0, abs(ml_score) * 100.0)

    # Build feature-by-feature reasoning
    feature_notes = []
    if momentum > 0:
        feature_notes.append(f"5-day momentum is positive ({momentum*100:+.2f}%) → bullish")
    else:
        feature_notes.append(f"5-day momentum is negative ({momentum*100:+.2f}%) → bearish")

    if rsi < 30:
        feature_notes.append(f"RSI ({rsi:.1f}) signals oversold → bullish")
    elif rsi > 70:
        feature_notes.append(f"RSI ({rsi:.1f}) signals overbought → bearish")
    else:
        feature_notes.append(f"RSI ({rsi:.1f}) is neutral")

    feature_notes.append(f"MACD histogram is {'positive → bullish' if float(macd_data['histogram'].iloc[-1]) > 0 else 'negative → bearish'}")

    if vol < 0.02:
        feature_notes.append(f"low volatility ({vol*100:.2f}%) → favorable")
    elif vol > 0.04:
        feature_notes.append(f"high volatility ({vol*100:.2f}%) → risky")
    else:
        feature_notes.append(f"moderate volatility ({vol*100:.2f}%) → neutral")

    if volume_anomaly:
        feature_notes.append("unusual volume spike detected → heightened activity")

    reasoning = (
        f"{signal} — The rule-based model combines 5 weighted features into a composite score of {ml_score*100:+.1f}%. "
        f"Feature breakdown: {'; '.join(feature_notes)}."
    )

    return {
        "name": "Feature-Weighted Alpha", "icon": "",
        "description": "Rule-based signal score combining five observable features",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "Feature Score": f"{ml_score * 100:.1f}%",
            "Features Evaluated": "5",
            "Momentum": f"{momentum * 100:.2f}%",
            "Volume Anomaly": "Detected" if volume_anomaly else "Normal",
        },
    }


# ── New Strategies ────────────────────────────────────────────────────────


def strategy_bollinger_squeeze(ind: dict[str, Any]) -> dict[str, Any]:
    """Detects Bollinger Band squeeze (low volatility) and breakout direction."""
    bb = ind["bollinger"]
    close = ind["close"]
    current_price = float(close.iloc[-1])

    upper_val = float(bb["upper"].iloc[-1]) if pd.notna(bb["upper"].iloc[-1]) else None
    lower_val = float(bb["lower"].iloc[-1]) if pd.notna(bb["lower"].iloc[-1]) else None
    middle_val = float(bb["middle"].iloc[-1]) if pd.notna(bb["middle"].iloc[-1]) else None

    if upper_val is None or lower_val is None or middle_val is None or middle_val == 0:
        return {
            "name": "Bollinger Band Squeeze", "icon": "🔄",
            "description": "Detects volatility contraction and imminent breakout direction",
            "signal": "NEUTRAL", "confidence": 30.0, "metrics": {},
            "reasoning": "Insufficient data for Bollinger Band calculation.",
        }

    upper = upper_val
    lower = lower_val
    middle = middle_val
    bandwidth = ((upper - lower) / middle) * 100.0

    bw_series = ((bb["upper"] - bb["lower"]) / bb["middle"]).dropna().iloc[-10:] * 100.0
    avg_bw = float(bw_series.mean()) if len(bw_series) > 0 else bandwidth
    is_squeeze = bandwidth < avg_bw * 0.85  # Band narrowing >15% from recent avg

    pct_b = (current_price - lower) / (upper - lower) if (upper - lower) > 0 else 0.5

    signal, confidence = "NEUTRAL", 40.0
    reasoning = ""

    if is_squeeze and pct_b > 0.8:
        signal, confidence = "BUY", min(80.0, 55.0 + (pct_b - 0.8) * 100)
        reasoning = (
            f"BUY — Bollinger Bands are squeezing (bandwidth {bandwidth:.2f}% vs avg {avg_bw:.2f}%), "
            f"indicating a period of low volatility. Price (${current_price:.2f}) is near the upper band "
            f"(%B = {pct_b:.2f}), suggesting the breakout will likely be upward. Volatility expansions "
            f"after squeezes tend to produce strong directional moves."
        )
    elif is_squeeze and pct_b < 0.2:
        signal, confidence = "SELL", min(80.0, 55.0 + (0.2 - pct_b) * 100)
        reasoning = (
            f"SELL — Bollinger Bands are squeezing (bandwidth {bandwidth:.2f}% vs avg {avg_bw:.2f}%), "
            f"indicating a period of low volatility. Price (${current_price:.2f}) is near the lower band "
            f"(%B = {pct_b:.2f}), suggesting the breakout will likely be downward."
        )
    elif pct_b > 1.0:
        signal, confidence = "SELL", 55.0
        reasoning = (
            f"SELL — Price (${current_price:.2f}) has broken above the upper Bollinger Band (${upper:.2f}). "
            f"%B is {pct_b:.2f} (>1.0 = outside upper band). This overextension often precedes a reversion "
            f"back inside the bands."
        )
    elif pct_b < 0.0:
        signal, confidence = "BUY", 55.0
        reasoning = (
            f"BUY — Price (${current_price:.2f}) has broken below the lower Bollinger Band (${lower:.2f}). "
            f"%B is {pct_b:.2f} (<0 = outside lower band). This extreme selling often precedes a bounce "
            f"back inside the bands."
        )
    else:
        squeeze_note = f"Bands are {'squeezing — watch for imminent breakout' if is_squeeze else 'normal width'}."
        reasoning = (
            f"NEUTRAL — Price is within the Bollinger Bands. %B is {pct_b:.2f} "
            f"(0 = lower band, 1 = upper band). Bandwidth is {bandwidth:.2f}%. {squeeze_note}"
        )

    return {
        "name": "Bollinger Band Squeeze", "icon": "🔄",
        "description": "Detects volatility contraction and imminent breakout direction",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "Bandwidth": f"{bandwidth:.2f}%",
            "%B": f"{pct_b:.2f}",
            "Upper Band": f"${upper:.2f}",
            "Lower Band": f"${lower:.2f}",
        },
    }


def _compute_stochastic_vec(high: pd.Series, low: pd.Series, close: pd.Series, k_period: int = 14, d_period: int = 3) -> tuple[float, float]:
    """Vectorized Stochastic Oscillator %K and %D."""
    if len(close) < k_period:
        return float("nan"), float("nan")
    highest = high.rolling(window=k_period, min_periods=k_period).max()
    lowest = low.rolling(window=k_period, min_periods=k_period).min()
    denom = highest - lowest
    pct_k_series = ((close - lowest) / denom.replace(0, np.nan)) * 100.0
    pct_d_series = pct_k_series.rolling(window=d_period).mean()
    return float(pct_k_series.iloc[-1]), float(pct_d_series.iloc[-1])


def strategy_stochastic(ind: dict[str, Any]) -> dict[str, Any]:
    """Stochastic Oscillator strategy — overbought/oversold with %K/%D crossovers."""
    pct_k, pct_d = _compute_stochastic_vec(ind["high"], ind["low"], ind["close"])
    previous_k, previous_d = _compute_stochastic_vec(
        ind["high"].iloc[:-1], ind["low"].iloc[:-1], ind["close"].iloc[:-1]
    )
    current_known = math.isfinite(pct_k) and math.isfinite(pct_d)
    previous_known = math.isfinite(previous_k) and math.isfinite(previous_d)
    crossover = "Unavailable"
    if current_known and previous_known:
        if previous_k <= previous_d and pct_k > pct_d:
            crossover = "Bullish"
        elif previous_k >= previous_d and pct_k < pct_d:
            crossover = "Bearish"
        else:
            crossover = "None"

    signal, confidence = "NEUTRAL", 40.0
    reasoning = ""

    if not current_known:
        confidence = 0.0
        reasoning = (
            "NEUTRAL - Stochastic readings are unavailable because recent price history "
            "is incomplete or its high-low range is zero. No crossover can be confirmed."
        )
    elif pct_k < 20 and pct_d < 20:
        signal, confidence = "BUY", min(80.0, 55.0 + (20 - pct_k))
        if crossover == "Bullish":
            reasoning = (
                f"BUY - Stochastic %K ({pct_k:.1f}) and %D ({pct_d:.1f}) are both below 20 (oversold zone). "
                "%K has crossed above %D on the latest bar."
            )
        else:
            cross_note = ("A prior %K/%D reading is unavailable; no crossover can be confirmed."
                          if crossover == "Unavailable" else "No new bullish crossover on the latest bar.")
            reasoning = (
                f"BUY - Both %K ({pct_k:.1f}) and %D ({pct_d:.1f}) are in oversold territory (<20). "
                f"{cross_note}"
            )
    elif pct_k > 80 and pct_d > 80:
        signal, confidence = "SELL", min(80.0, 55.0 + (pct_k - 80))
        if crossover == "Bearish":
            reasoning = (
                f"SELL - Stochastic %K ({pct_k:.1f}) and %D ({pct_d:.1f}) are both above 80 (overbought zone). "
                "%K has crossed below %D on the latest bar."
            )
        else:
            cross_note = ("A prior %K/%D reading is unavailable; no crossover can be confirmed."
                          if crossover == "Unavailable" else "No new bearish crossover on the latest bar.")
            reasoning = (
                f"SELL - Both %K ({pct_k:.1f}) and %D ({pct_d:.1f}) are in overbought territory (>80). "
                f"{cross_note}"
            )
    else:
        position = "above" if pct_k > pct_d else ("below" if pct_k < pct_d else "equal to")
        reasoning = (
            f"NEUTRAL - %K is {pct_k:.1f} and %D is {pct_d:.1f}. %K is {position} %D. "
            "The readings are not both oversold (<20) or both overbought (>80)."
        )

    return {
        "name": "Stochastic Oscillator", "icon": "📉",
        "description": "Identifies overbought/oversold conditions using %K and %D crossovers",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "%K (14)": f"{pct_k:.1f}" if math.isfinite(pct_k) else "Unavailable",
            "%D (3)": f"{pct_d:.1f}" if math.isfinite(pct_d) else "Unavailable",
            "Zone": ("Overbought" if pct_k > 80 else ("Oversold" if pct_k < 20 else "Neutral")) if current_known else "Unavailable",
            "Crossover": crossover,
        },
    }


def _compute_adx_vec(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> tuple[float, float, float]:
    """Vectorized ADX, +DI, -DI using pandas."""
    if len(close) < period + 1:
        return 25.0, 25.0, 25.0

    h_diff = high.diff()
    l_diff = -low.diff()
    plus_dm = pd.Series(np.where((h_diff > l_diff) & (h_diff > 0), h_diff, 0.0), index=close.index)
    minus_dm = pd.Series(np.where((l_diff > h_diff) & (l_diff > 0), l_diff, 0.0), index=close.index)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Wilder's smoothing
    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    plus_di_smooth = plus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    minus_di_smooth = minus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()

    atr_val = float(atr.iloc[-1])
    plus_di = (float(plus_di_smooth.iloc[-1]) / atr_val * 100) if atr_val != 0 else 0
    minus_di = (float(minus_di_smooth.iloc[-1]) / atr_val * 100) if atr_val != 0 else 0

    dx = abs(plus_di - minus_di) / (plus_di + minus_di) * 100 if (plus_di + minus_di) != 0 else 0
    return dx, plus_di, minus_di


def strategy_adx(ind: dict[str, Any]) -> dict[str, Any]:
    """ADX Trend Strength — measures how strong the current trend is."""
    adx, plus_di, minus_di = _compute_adx_vec(ind["high"], ind["low"], ind["close"])

    signal, confidence = "NEUTRAL", 40.0
    reasoning = ""

    if adx > 25 and plus_di > minus_di:
        signal = "BUY"
        confidence = min(85.0, 45.0 + adx)
        reasoning = (
            f"BUY — ADX is {adx:.1f} (above 25 = trending market), confirming a strong trend is in place. "
            f"+DI ({plus_di:.1f}) is above -DI ({minus_di:.1f}), meaning the trend direction is bullish. "
            f"The combination of strong trend + bullish direction supports buying."
        )
    elif adx > 25 and minus_di > plus_di:
        signal = "SELL"
        confidence = min(85.0, 45.0 + adx)
        reasoning = (
            f"SELL — ADX is {adx:.1f} (above 25 = trending market), confirming a strong trend is in place. "
            f"-DI ({minus_di:.1f}) is above +DI ({plus_di:.1f}), meaning the trend direction is bearish. "
            f"The combination of strong trend + bearish direction supports selling."
        )
    elif adx < 20:
        reasoning = (
            f"NEUTRAL — ADX is {adx:.1f} (below 20 = weak/no trend). The market is ranging, not trending. "
            f"+DI is {plus_di:.1f}, -DI is {minus_di:.1f}. Trend-following strategies are ineffective in "
            f"low-ADX environments. Consider range-bound strategies instead."
        )
    else:
        direction = "bullish" if plus_di > minus_di else "bearish"
        reasoning = (
            f"NEUTRAL — ADX is {adx:.1f} (borderline trending). Direction is mildly {direction} "
            f"(+DI: {plus_di:.1f}, -DI: {minus_di:.1f}). The trend is not strong enough for high-confidence "
            f"entry. Wait for ADX to rise above 25 for confirmation."
        )

    return {
        "name": "ADX Trend Strength", "icon": "💪",
        "description": "Measures trend strength and direction using Average Directional Index",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "ADX": f"{adx:.1f}",
            "+DI": f"{plus_di:.1f}",
            "-DI": f"{minus_di:.1f}",
            "Trend": "Strong" if adx > 25 else ("Weak" if adx < 20 else "Moderate"),
        },
    }


def strategy_obv(ind: dict[str, Any]) -> dict[str, Any]:
    """On-Balance Volume — confirms price trends via volume flow."""
    close = ind["close"]
    volumes = ind["volume"]
    sma20 = ind["sma20"]

    if len(close) < 21 or len(volumes) < 21:
        return {
            "name": "OBV Volume Trend", "icon": "📊",
            "description": "Confirms price trends by analyzing cumulative volume flow",
            "signal": "NEUTRAL", "confidence": 30.0, "metrics": {},
            "reasoning": "Insufficient data for OBV calculation.",
        }

    # Vectorized OBV
    direction = np.sign(close.diff()).fillna(0)
    obv_series = (direction * volumes).cumsum()

    obv_sma_s = obv_series.rolling(window=20, min_periods=20).mean()
    current_obv = float(obv_series.iloc[-1])
    obv_sma_val = float(obv_sma_s.iloc[-1]) if pd.notna(obv_sma_s.iloc[-1]) else None

    sma20_val = float(sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else float(close.iloc[-1])
    price_above_sma = float(close.iloc[-1]) > sma20_val

    obv_10d_change = float(obv_series.iloc[-1] - obv_series.iloc[-10]) if len(obv_series) >= 10 else 0
    obv_rising = obv_10d_change > 0

    signal, confidence = "NEUTRAL", 40.0
    reasoning = ""

    if price_above_sma and obv_rising and obv_sma_val is not None and current_obv > obv_sma_val:
        signal, confidence = "BUY", 65.0
        reasoning = (
            f"BUY — Price is above its 20-day SMA and OBV is rising (10-day OBV change: "
            f"{obv_10d_change/1e6:+.1f}M). OBV is above its own 20-day average, confirming that volume "
            f"is supporting the uptrend. When smart money accumulates shares, OBV rises ahead of price."
        )
    elif not price_above_sma and not obv_rising and obv_sma_val is not None and current_obv < obv_sma_val:
        signal, confidence = "SELL", 65.0
        reasoning = (
            f"SELL — Price is below its 20-day SMA and OBV is falling (10-day OBV change: "
            f"{obv_10d_change/1e6:+.1f}M). OBV is below its own 20-day average, confirming that volume "
            f"is supporting the downtrend. Distribution (selling) is occurring."
        )
    elif price_above_sma and not obv_rising:
        reasoning = (
            f"NEUTRAL (bearish divergence) — Price is above its 20-day SMA but OBV is declining "
            f"(10-day OBV change: {obv_10d_change/1e6:+.1f}M). This divergence warns that the uptrend "
            f"may be losing steam — price is rising but volume isn't confirming."
        )
    elif not price_above_sma and obv_rising:
        reasoning = (
            f"NEUTRAL (bullish divergence) — Price is below its 20-day SMA but OBV is rising "
            f"(10-day OBV change: {obv_10d_change/1e6:+.1f}M). This divergence suggests accumulation — "
            f"smart money may be buying despite the price decline, hinting at a potential reversal."
        )
    else:
        reasoning = (
            f"NEUTRAL — OBV and price trend are inconclusive. 10-day OBV change: "
            f"{obv_10d_change/1e6:+.1f}M. No clear volume-price confirmation in either direction."
        )

    return {
        "name": "OBV Volume Trend", "icon": "📊",
        "description": "Confirms price trends by analyzing cumulative volume flow",
        "signal": signal, "confidence": round(confidence, 1),
        "reasoning": reasoning,
        "metrics": {
            "OBV Trend": "Rising" if obv_rising else "Falling",
            "10d OBV Chg": f"{obv_10d_change/1e6:+.1f}M",
            "Price vs SMA": "Above" if price_above_sma else "Below",
            "Confirmation": "Yes" if (price_above_sma == obv_rising) else "Divergence",
        },
    }


# ── Main Compute ──────────────────────────────────────────────────────────


def compute_research(
    yahoo_ticker: str,
    company_name: str,
    sector: str,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    *,
    include_live_quote: bool = True,
) -> dict[str, Any]:
    """
    Fetch OHLCV data and compute comprehensive technical analysis
    for a single ticker.  All indicators are computed once (vectorized)
    and shared across strategies — zero redundant computation.
    """
    if end_date is None:
        end_date = date.today()
    if start_date is None:
        start_date = end_date - timedelta(days=365)

    fmp_symbol_str = fmp_symbol(yahoo_ticker)
    live_quote: Optional[dict[str, Any]] = None

    # Historical ranges must not be overwritten with today's quote.
    with ThreadPoolExecutor(max_workers=2) as pool:
        ohlcv_future = pool.submit(fetch_single_ticker_ohlcv, yahoo_ticker, start_date, end_date)
        info_future = pool.submit(fetch_ticker_info, yahoo_ticker)
        quote_future = pool.submit(fetch_fmp_quote, fmp_symbol_str) if include_live_quote else None
        df = ohlcv_future.result()
        fundamentals = info_future.result()
        live_quote = quote_future.result() if quote_future is not None else None

    df = _trim_history_to_end(df, end_date)
    if df.empty:
        raise ValueError(f"No price history for {yahoo_ticker} on or before {end_date.isoformat()}")

    if _history_quote_mismatch(df, live_quote):
        fetch_start = start_date - timedelta(days=1600)
        fetch_end = end_date + timedelta(days=1)
        fallback_df = _trim_history_to_end(
            fetch_fmp_price_history(yahoo_ticker, fetch_start, fetch_end),
            end_date,
        )
        if fallback_df.empty or _history_quote_mismatch(fallback_df, live_quote):
            raise ValueError(
                f"Live quote and daily price history disagree for {yahoo_ticker}; "
                "research was withheld to avoid inaccurate signals."
            )
        df = fallback_df

    close = df["Close"]
    open_ = df["Open"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]
    recent_year = close.dropna().iloc[-252:]
    if fundamentals.get("fiftyTwoWeekHigh") is None and not recent_year.empty:
        fundamentals["fiftyTwoWeekHigh"] = float(recent_year.max())
    if fundamentals.get("fiftyTwoWeekLow") is None and not recent_year.empty:
        fundamentals["fiftyTwoWeekLow"] = float(recent_year.min())
    fundamental_keys = (
        "trailingPE",
        "forwardPE",
        "marketCap",
        "fiftyTwoWeekHigh",
        "fiftyTwoWeekLow",
        "beta",
        "dividendYield",
    )
    fundamentals_available = sum(fundamentals.get(key) is not None for key in fundamental_keys)

    # ── Compute ALL indicators ONCE (vectorized) ──────────────────────────
    sma20 = compute_sma_series(close, 20)
    sma50 = compute_sma_series(close, 50)
    sma200 = compute_sma_series(close, 200)
    from .evidence_data import schedule
    calendar = schedule(close.index[0].date().isoformat(),
                        (close.index[-1] + pd.Timedelta(days=7)).date().isoformat()).index
    adjusted = df.get("Adj Close")
    if adjusted is not None:
        weekly_sma200 = compute_weekly_sma_series(adjusted, calendar) * close / adjusted.where(adjusted > 0)
        weekly_basis = "Adjusted weekly closes, rescaled to the raw chart price basis"
    else:
        weekly_sma200 = compute_weekly_sma_series(close, calendar)
        weekly_basis = "Raw weekly closes; adjusted close unavailable from this source"

    rsi = compute_rsi_series(close)
    macd = compute_macd_series(close)
    bollinger = compute_bollinger_series(close)

    # ── Shared indicator dict for all strategies ──────────────────────────
    ind = {
        "close": close, "high": high, "low": low, "volume": volume,
        "sma20": sma20, "sma50": sma50, "sma200": sma200,
        "rsi": rsi, "macd": macd, "bollinger": bollinger,
    }

    # ── Trim to display range ─────────────────────────────────────────────
    start_str = start_date.isoformat()
    mask = df.index >= pd.Timestamp(start_str)
    d = df.loc[mask]
    dates = [ts.strftime("%Y-%m-%d") for ts in d.index]

    d_sma50 = sma50.loc[mask]
    d_sma200 = sma200.loc[mask]
    d_rsi = rsi.loc[mask]
    d_macd_line = macd["macdLine"].loc[mask]
    d_signal_line = macd["signalLine"].loc[mask]
    d_histogram = macd["histogram"].loc[mask]
    d_bb_upper = bollinger["upper"].loc[mask]
    d_bb_middle = bollinger["middle"].loc[mask]
    d_bb_lower = bollinger["lower"].loc[mask]

    # ── Fibonacci on display range ────────────────────────────────────────
    fibonacci = compute_fibonacci(d["Close"])

    # ── Current values ────────────────────────────────────────────────────
    current_price = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else current_price
    change = current_price - prev_close
    change_pct = (change / prev_close) * 100.0 if prev_close != 0 else 0.0

    d_volume = d["Volume"]
    avg_volume = float(d_volume.iloc[-20:].mean()) if len(d_volume) > 0 else 0
    current_volume = float(d_volume.iloc[-1]) if len(d_volume) > 0 else 0

    latest_rsi_val = rsi.dropna()
    latest_rsi = round(float(latest_rsi_val.iloc[-1]), 2) if len(latest_rsi_val) > 0 else None

    # ── Crossover status ──────────────────────────────────────────────────
    dma50_val = float(sma50.iloc[-1]) if pd.notna(sma50.iloc[-1]) else None
    dma200_val = float(sma200.iloc[-1]) if pd.notna(sma200.iloc[-1]) else None
    crossover_signal = "none"
    gap_pct: Optional[float] = None

    if dma50_val is not None and dma200_val is not None and dma200_val != 0:
        gap_pct = ((dma50_val - dma200_val) / dma200_val) * 100.0
        previous_dma50 = _positive_number(sma50.iloc[-2]) if len(sma50) >= 2 else None
        previous_dma200 = _positive_number(sma200.iloc[-2]) if len(sma200) >= 2 else None
        five_day_dma50 = _positive_number(sma50.iloc[-6]) if len(sma50) >= 6 else None
        five_day_dma200 = _positive_number(sma200.iloc[-6]) if len(sma200) >= 6 else None

        if (
            previous_dma50 is not None
            and previous_dma200 is not None
            and previous_dma50 <= previous_dma200
            and dma50_val > dma200_val
        ):
            crossover_signal = "golden_cross"
        elif (
            previous_dma50 is not None
            and previous_dma200 is not None
            and previous_dma50 >= previous_dma200
            and dma50_val < dma200_val
        ):
            crossover_signal = "death_cross"
        elif five_day_dma50 is not None and five_day_dma200 not in (None, 0):
            previous_gap = ((five_day_dma50 - five_day_dma200) / five_day_dma200) * 100.0
            if abs(gap_pct) <= 2.0 and gap_pct < 0 and gap_pct > previous_gap:
                crossover_signal = "near_golden_cross"
            elif abs(gap_pct) <= 2.0 and gap_pct > 0 and gap_pct < previous_gap:
                crossover_signal = "near_death_cross"
            else:
                crossover_signal = "bullish_alignment" if gap_pct > 0 else "bearish_alignment"
        else:
            crossover_signal = "bullish_alignment" if gap_pct > 0 else "bearish_alignment"

    # ── Strategies (all receive pre-computed indicators) ──────────────────
    strategies = [
        strategy_trend_following(ind),
        strategy_multi_factor(ind),
        strategy_momentum(ind),
        strategy_stat_arb(ind),
        strategy_bollinger_squeeze(ind),
        strategy_stochastic(ind),
        strategy_adx(ind),
        strategy_obv(ind),
        strategy_ml_alpha(ind),
    ]

    # ── Serialize volume safely ───────────────────────────────────────────
    vol_arr = d_volume.to_numpy()
    safe_vol = [int(v) if np.isfinite(v) else 0 for v in vol_arr]

    # ── Build response ────────────────────────────────────────────────────
    out: dict[str, Any] = {
        "ticker": yahoo_ticker.replace("-", "."),
        "companyName": company_name,
        "sector": sector,
        "dateRangeStart": start_date.isoformat(),
        "dateRangeEnd": end_date.isoformat(),
        "currentPrice": round(current_price, 2),
        "previousClose": round(prev_close, 2),
        "change": round(change, 2),
        "changePct": round(change_pct, 2),
        "volume": int(current_volume),
        "avgVolume": int(avg_volume),
        "latestRSI": latest_rsi,
        "fundamentals": fundamentals,
        "dataQuality": {
            "status": "complete" if fundamentals_available >= 6 else "degraded",
            "priceSource": df.attrs.get("source", "Unknown"),
            "priceBars": len(d),
            "fundamentalsAvailable": fundamentals_available,
            "fundamentalsTotal": len(fundamental_keys),
        },
        "ohlcv": {
            "dates": dates,
            "open": _clean_series(d["Open"]),
            "high": _clean_series(d["High"]),
            "low": _clean_series(d["Low"]),
            "close": _clean_series(d["Close"]),
            "volume": safe_vol,
        },
        "indicators": {
            "sma50": _clean_series(d_sma50),
            "sma200": _clean_series(d_sma200),
            "weeklySma200": _clean_series(weekly_sma200.loc[mask]),
            "weeklySma200Basis": weekly_basis,
            "rsi": _clean_series(d_rsi),
            "macd": {
                "macdLine": _clean_series(d_macd_line),
                "signalLine": _clean_series(d_signal_line),
                "histogram": _clean_series(d_histogram),
            },
            "bollinger": {
                "upper": _clean_series(d_bb_upper),
                "middle": _clean_series(d_bb_middle),
                "lower": _clean_series(d_bb_lower),
            },
        },
        "fibonacci": fibonacci,
        "crossover": {
            "dma50": round(dma50_val, 2) if dma50_val is not None else None,
            "dma200": round(dma200_val, 2) if dma200_val is not None else None,
            "gapPct": round(gap_pct, 2) if gap_pct is not None else None,
            "signal": crossover_signal,
        },
        "strategies": strategies,
    }

    if include_live_quote:
        merge_fmp_live_into_research(out, fmp_symbol_str=fmp_symbol_str, quote=live_quote)
    return out
