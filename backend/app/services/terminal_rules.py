"""Independent, causal daily setup definitions. These are research features, not forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import compute_bollinger_series, compute_macd_series, compute_rsi_series

VERSION = "alpha-setup-rules-v1"


def rule(key, title, formula, window=5, threshold=5, mode="event", fields="close", parameters="window,threshold"):
    return {"id": key, "title": title, "formula": formula, "window": window, "threshold": threshold,
            "mode": mode, "fields": fields.split(","), "parameters": parameters.split(",") if parameters else [],
            "version": VERSION, "validation": "Unvalidated descriptive condition; not a trading signal"}


CATALOG = [
    rule("up_run", "Consecutive up days", "First session with N consecutive positive close returns and cumulative gain >= threshold%.", threshold=1),
    rule("down_run", "Consecutive down days", "First session with N consecutive negative close returns and cumulative loss >= threshold%.", threshold=1),
    rule("higher_highs", "Consecutive higher highs", "First session with N consecutive higher adjusted highs.", fields="high", parameters="window"),
    rule("lower_lows", "Consecutive lower lows", "First session with N consecutive lower adjusted lows.", fields="low", parameters="window"),
    rule("rsi_oversold", "RSI enters oversold", "First entry of Wilder RSI14 below threshold.", threshold=30, parameters="threshold"),
    rule("rsi_overbought", "RSI enters overbought", "First entry of Wilder RSI14 above threshold.", threshold=70, parameters="threshold"),
    rule("drop_5", "N-session drop", "First entry of close/close[N sessions ago]-1 <= -threshold%.", parameters="window,threshold"),
    rule("rally", "N-session rally", "First entry of close/close[N sessions ago]-1 >= threshold%."),
    rule("macd_cross", "MACD bullish cross", "EMA12(close)-EMA26(close) crosses above its EMA9 signal.", parameters=""),
    rule("macd_bear", "MACD bearish cross", "EMA12(close)-EMA26(close) crosses below its EMA9 signal.", parameters=""),
    rule("death_cross", "Death cross", "SMA50 crosses below SMA200.", parameters=""),
    rule("golden_cross", "Golden cross", "SMA50 crosses above SMA200.", parameters=""),
    rule("reclaim_200", "Price reclaims SMA 200", "Adjusted close crosses above SMA200.", parameters=""),
    rule("below_cross_200", "Price crosses below SMA 200", "Adjusted close crosses below SMA200.", parameters=""),
    rule("above_cross_50", "Price crosses above SMA 50", "Adjusted close crosses above SMA50.", parameters=""),
    rule("below_cross_50", "Price crosses below SMA 50", "Adjusted close crosses below SMA50.", parameters=""),
    rule("reclaim_after", "Reclaims 200 after N below", "Close crosses above SMA200 after N immediately preceding sessions strictly below SMA200.", parameters="window"),
    rule("below_200", "Below SMA 200 state", "Every session with close below SMA200; gap thinning is applied separately.", mode="state", parameters=""),
    rule("break_after", "Breaks 200 after N above", "Close crosses below SMA200 after N immediately preceding sessions strictly above SMA200.", parameters="window"),
    rule("stretch_up", "Stretched above SMA 20", "First entry at least threshold% above SMA20.", parameters="threshold"),
    rule("stretch_down", "Stretched below SMA 20", "First entry at least threshold% below SMA20.", parameters="threshold"),
    rule("bb_upper", "Above upper Bollinger band", "First entry above SMA20 + 2 population standard deviations of 20 closes.", parameters=""),
    rule("bb_lower", "Below lower Bollinger band", "First entry below SMA20 - 2 population standard deviations of 20 closes.", parameters=""),
    rule("near_high", "Near 52-week high", "First entry within threshold% below trailing 252-session maximum close.", threshold=1, parameters="threshold"),
    rule("drawdown_52", "Drawdown from 52-week high", "First entry at least threshold% below trailing 252-session maximum close.", threshold=20, parameters="threshold"),
    rule("near_low", "Near 52-week low", "First entry within threshold% above trailing 252-session minimum close.", threshold=1, parameters="threshold"),
    rule("inside_day", "Inside day", "High <= previous high and low >= previous low; at least one inequality strict.", mode="each", fields="high,low", parameters=""),
    rule("wide_range", "Wide range day", "True range >= threshold times mean true range over preceding N sessions.", window=20, threshold=2, fields="high,low,close"),
    rule("tight_break", "Breaks tight close band", "Prior N closes span <= threshold% of their minimum; today's close exits that prior band.", threshold=2),
    rule("tight_state", "Inside tight close band", "Every session where N-close maximum/minimum-1 <= threshold%.", threshold=2, mode="state"),
    rule("first_high", "First 52-week high in a while", "Close exceeds prior 252 closes; no such record in preceding N sessions.", window=63, parameters="window"),
    rule("first_low", "First 52-week low in a while", "Close falls below prior 252 closes; no such record in preceding N sessions.", window=63, parameters="window"),
    rule("record_drawdown", "Drawdown from record close", "First entry at least threshold% below expanding maximum close on this file.", threshold=20, parameters="threshold"),
    rule("record_below", "Below record close state", "Every session at least threshold% below expanding maximum close on this file.", threshold=20, mode="state", parameters="threshold"),
    rule("largest_range", "Largest range in a while", "True range exceeds every true range in preceding N sessions.", window=63, mode="each", fields="high,low,close", parameters="window"),
    rule("volume_spike", "Volume spike", "Volume >= threshold times mean volume over preceding N sessions; positive volume required.", window=20, threshold=2, fields="volume"),
    rule("gap_down", "Gap down", "Adjusted open / previous adjusted close - 1 <= -threshold%.", threshold=2, mode="each", fields="open,close", parameters="threshold"),
    rule("gap_up", "Gap up", "Adjusted open / previous adjusted close - 1 >= threshold%.", threshold=2, mode="each", fields="open,close", parameters="threshold"),
    rule("vol_spike", "Realized volatility spike", "20-session sample standard deviation of returns >= threshold times mean of its preceding N readings.", window=63, threshold=1.5),
    rule("rsi_thrust", "RSI thrust", "RSI14 crosses above 60 with an RSI14 below 30 in the preceding N sessions.", window=10, parameters="window"),
    rule("bb_thrust", "Bollinger thrust", "Close crosses above SMA20 after a close below lower Bollinger band within preceding N sessions.", window=10, parameters="window"),
    rule("v_recovery", "V-recovery", "Close first recovers its level N sessions ago after an intervening close drawdown >= threshold%.", window=20, threshold=10),
    rule("snapback", "Snapback from drawdown", "First entry with close >= threshold% above trailing N-close minimum and that trough >=20% below expanding record.", window=20, threshold=10),
]
RULES = {item["id"]: item for item in CATALOG}
EXAMPLES = [
    "With N=3 and threshold=1%, 100,101,102,103 gives three gains and +3%.",
    "With N=3 and threshold=1%, 100,99,98,97 gives three losses and -3%.",
    "Highs 100,101,102,103 meet N=3 higher highs regardless of close direction.",
    "Lows 100,99,98,97 meet N=3 lower lows.", "RSI 31 then 29 enters a threshold of 30; RSI 28 tomorrow is not another entry.",
    "RSI 69 then 71 enters a threshold of 70.", "At N=5, close 100 then 94 is a 6% decline and meets a 5% drop.",
    "At N=5, close 100 then 106 is a 6% gain and meets a 5% rally.",
    "MACD -0.2 below signal 0 yesterday, then MACD 0.2 above signal 0.1 today crosses bullish.",
    "MACD 0.2 above signal 0 yesterday, then -0.2 below signal -0.1 crosses bearish.",
    "SMA50 101 to 99 while SMA200 stays 100 is a death cross.",
    "SMA50 99 to 101 while SMA200 stays 100 is a golden cross.",
    "Close 99 to 101 while SMA200 stays 100 is an upward crossing.",
    "Close 101 to 99 while SMA200 stays 100 is a downward crossing.",
    "Close 99 to 101 while SMA50 stays 100 crosses above.", "Close 101 to 99 while SMA50 stays 100 crosses below.",
    "Five sessions below SMA200 followed by a cross above satisfy N=5; four do not.",
    "Close 99 below SMA200=100 is a state on every qualifying session, before gap thinning.",
    "Five sessions above SMA200 followed by a cross below satisfy N=5.",
    "Close 106 with SMA20=100 is 6% above, qualifying for a 5% stretch.",
    "Close 94 with SMA20=100 is 6% below, qualifying for a 5% stretch.",
    "SMA20=100 and population standard deviation=2 set the upper band at 104; 105 is above.",
    "SMA20=100 and population standard deviation=2 set the lower band at 96; 95 is below.",
    "A 99 close is within 1% of a trailing 100 high.", "A close of 80 is 20% below a trailing high of 100.",
    "A 101 close is within 1% of a trailing 100 low.", "High/low 104/96 is inside prior 105/95.",
    "True range 6 versus preceding mean 2 meets a 3x threshold; gap movement counts.",
    "Prior closes confined to 100-101 meet a 2% band; a new close of 102 breaks above.",
    "Closes confined to 100-101 meet a 2% ongoing band.",
    "A new 252-session closing high qualifies only if none occurred in the prior N sessions.",
    "A new 252-session closing low qualifies only if none occurred in the prior N sessions.",
    "A first close at 80 below an on-file record of 100 enters a 20% drawdown episode.",
    "Closes at 80,79,78 below a record of 100 each satisfy the 20% state before thinning.",
    "True range 8 exceeds the previous N-session maximum 7.",
    "Volume 3m versus prior mean 1m meets a 3x threshold, not evidence of buyer intent.",
    "Open 97 after close 100 is a 3% gap down.", "Open 103 after close 100 is a 3% gap up.",
    "20-session volatility 0.02 versus its prior mean 0.01 meets a 2x threshold.",
    "RSI below 30 within N sessions, then crossing from 59 to 61, satisfies the defined thrust.",
    "A lower-band breach within N sessions followed by a cross above SMA20 satisfies this rule.",
    "An N-session starting close 100, intervening trough 85, and recovery to 100 meets a 10% drop/recovery.",
    "On-file record 100, N-session trough 75, then close 83 gives >10% recovery after >20% drawdown.",
]
for item, example in zip(CATALOG, EXAMPLES):
    item["example"] = example
    item["limitations"] = "Daily adjusted prices only; missing sessions suppress conditions. Current universe and parameter search cause selection bias. Minimum gaps do not establish independence. No calibrated probability."


def first(state):
    return state & ~state.shift(1, fill_value=False)


def crossing(left, right, above=True):
    return (left > right) & (left.shift() <= right.shift()) if above else (left < right) & (left.shift() >= right.shift())


def evaluate(frame: pd.DataFrame, key: str, window: int, threshold: float) -> pd.Series:
    if key not in RULES or not 2 <= window <= 252 or not 0 < threshold <= 1000:
        raise ValueError("Invalid rule, window (2-252) or positive threshold (up to 1000)")
    c = frame["adj_close"]
    n, t = window, threshold / 100
    h, l, o = (frame.get(name, pd.Series(np.nan, index=c.index)) for name in ("adj_high", "adj_low", "adj_open"))
    volume = frame.get("volume", pd.Series(np.nan, index=c.index))
    r = c.pct_change(fill_method=None)
    sma20, sma50, sma200 = (c.rolling(k).mean() for k in (20, 50, 200))
    rsi, macd, bb = compute_rsi_series(c), compute_macd_series(c), compute_bollinger_series(c)
    hi, lo, record = c.rolling(252).max(), c.rolling(252).min(), c.expanding(min_periods=252).max()
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1, skipna=False)
    rally = c.pct_change(n, fill_method=None)
    state = pd.Series(False, index=c.index)
    explicit = False
    if key in ("up_run", "down_run", "higher_highs", "lower_lows"):
        direction = {"up_run": r > 0, "down_run": r < 0, "higher_highs": h.diff() > 0, "lower_lows": l.diff() < 0}[key]
        state = direction.rolling(n).sum() == n
        if key in ("up_run", "down_run"):
            state &= rally >= t if key == "up_run" else rally <= -t
    elif key in ("rsi_oversold", "rsi_overbought"):
        state = rsi < threshold if key == "rsi_oversold" else rsi > threshold
    elif key in ("drop_5", "rally"):
        state = rally <= -t if key == "drop_5" else rally >= t
    elif key in ("macd_cross", "macd_bear"):
        state, explicit = crossing(macd["macdLine"], macd["signalLine"], key == "macd_cross"), True
    elif key in ("death_cross", "golden_cross"):
        state, explicit = crossing(sma50, sma200, key == "golden_cross"), True
    elif key in ("reclaim_200", "below_cross_200", "above_cross_50", "below_cross_50", "reclaim_after", "break_after"):
        above = key in ("reclaim_200", "above_cross_50", "reclaim_after")
        avg = sma50 if key.endswith("50") else sma200
        state, explicit = crossing(c, avg, above), True
        if key in ("reclaim_after", "break_after"):
            prior = c < sma200 if above else c > sma200
            state &= prior.shift().rolling(n).sum() == n
    elif key == "below_200": state = c < sma200
    elif key in ("stretch_up", "stretch_down"):
        state = c / sma20 - 1 >= t if key == "stretch_up" else c / sma20 - 1 <= -t
    elif key in ("bb_upper", "bb_lower"):
        state = c > bb["upper"] if key == "bb_upper" else c < bb["lower"]
    elif key == "near_high": state = c / hi - 1 >= -t
    elif key == "drawdown_52": state = c / hi - 1 <= -t
    elif key == "near_low": state = c / lo - 1 <= t
    elif key == "inside_day": state = (h <= h.shift()) & (l >= l.shift()) & ((h < h.shift()) | (l > l.shift()))
    elif key == "wide_range": state = tr >= threshold * tr.shift().rolling(n).mean()
    elif key in ("tight_break", "tight_state"):
        high, low = c.rolling(n).max(), c.rolling(n).min()
        state = high / low - 1 <= t
        if key == "tight_break":
            state, explicit = state.shift(fill_value=False) & ((c > high.shift()) | (c < low.shift())), True
    elif key in ("first_high", "first_low"):
        records = c > hi.shift() if key == "first_high" else c < lo.shift()
        state, explicit = records & (records.shift().rolling(n).sum() == 0), True
    elif key in ("record_drawdown", "record_below"): state = c / record - 1 <= -t
    elif key == "largest_range": state = tr > tr.shift().rolling(n).max()
    elif key == "volume_spike": state = (volume > 0) & (volume.shift().rolling(n).mean() > 0) & (volume >= threshold * volume.shift().rolling(n).mean())
    elif key in ("gap_down", "gap_up"):
        gap = o / c.shift() - 1
        state = gap <= -t if key == "gap_down" else gap >= t
    elif key == "vol_spike":
        vol = r.rolling(20).std(ddof=1)
        state = (vol.shift().rolling(n).mean() > 0) & (vol >= threshold * vol.shift().rolling(n).mean())
    elif key == "rsi_thrust":
        state, explicit = (rsi > 60) & (rsi.shift() <= 60) & ((rsi < 30).shift().rolling(n).sum() > 0), True
    elif key == "bb_thrust":
        state, explicit = crossing(c, sma20) & ((c < bb["lower"]).shift().rolling(n).sum() > 0), True
    elif key == "v_recovery":
        base = c.shift(n)
        state = (c >= base) & (c.shift().rolling(n-1).min() <= base * (1-t))
    elif key == "snapback": state = (c / c.rolling(n).min() - 1 >= t) & (c.rolling(n).min() / record - 1 <= -.2)
    result = state if explicit or RULES[key]["mode"] in ("state", "each") else first(state)
    # Never bridge missing sessions, including the first valid row after a gap.
    required = ["adj_" + field if field != "volume" else field for field in RULES[key]["fields"]]
    valid = frame.reindex(columns=required).notna().all(axis=1)
    warmup = max(253, 253+n if key in ("first_high", "first_low") else n+1)
    valid &= c.notna().rolling(warmup).sum() == warmup
    return (result.fillna(False) & valid).astype(bool)
