from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from .evidence_store import EvidenceStore, encode, identity, utc_now
from .prices import _download_raw_chunk
from .sp500 import get_sp500_constituents_cached, normalize_yahoo_ticker

SOURCE = "Yahoo Finance via yfinance (fallback; broker feed not configured)"
PRICE_FIELDS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


@lru_cache(maxsize=32)
def schedule(start: str, end: str) -> pd.DataFrame:
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)


def completed_session(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    days = schedule((now - timedelta(days=14)).date().isoformat(), now.date().isoformat())
    # Allow publication time after the actual close, including early closes.
    completed = days[days["market_close"] <= pd.Timestamp(now - timedelta(minutes=15))]
    if completed.empty:
        raise ValueError("No completed exchange session is available")
    return completed.index[-1].date().isoformat()


def forecast_sessions(created_at: str, horizon: int) -> tuple[str, str]:
    now = pd.Timestamp(created_at)
    days = schedule(now.date().isoformat(), (now + pd.Timedelta(days=horizon * 3 + 20)).date().isoformat())
    future = days[days["market_open"] > now]
    return future.index[0].date().isoformat(), future.index[horizon - 1].date().isoformat()


def _extract(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in raw.columns.get_level_values(0):
            return raw[ticker].copy()
        if ticker in raw.columns.get_level_values(1):
            return raw.xs(ticker, axis=1, level=1).copy()
        return pd.DataFrame()
    return raw.copy()


def normalize_bars(frame: pd.DataFrame, expected_session: str, start: Optional[str] = None,
                   *, min_rows: int = 253) -> tuple[pd.DataFrame, dict[str, Any]]:
    quality: dict[str, Any] = {"rows": 0, "asOf": None, "status": "missing", "issues": []}
    if frame.empty or not set(PRICE_FIELDS).issubset(frame.columns):
        quality["issues"].append("Complete OHLCV and adjusted close are required")
        return pd.DataFrame(), quality
    out = frame[PRICE_FIELDS].copy()
    idx = pd.to_datetime(out.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out.loc[out.index.notna() & (out.index <= pd.Timestamp(expected_session))]
    if start:
        out = out.loc[out.index >= pd.Timestamp(start)]
    out = out.dropna(how="all")
    duplicates = int(out.index.duplicated().sum())
    out = out.loc[~out.index.duplicated(keep="last")].sort_index().apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(out).all(axis=1) & (out.iloc[:, :5] > 0).all(axis=1) & (out["Volume"] > 0)
    valid &= (out["High"] >= out[["Open", "Low", "Close"]].max(axis=1))
    valid &= (out["Low"] <= out[["Open", "High", "Close"]].min(axis=1))
    invalid = int((~valid).sum())
    out = out[valid]
    if out.empty:
        quality["issues"].append("No valid positive OHLCV observations")
        return out, quality
    sessions = schedule(out.index[0].date().isoformat(), expected_session).index
    unexpected = int((~out.index.isin(sessions)).sum())
    out = out.loc[out.index.isin(sessions)]
    if out.empty:
        quality["issues"].append("No observations fall on exchange sessions")
        return out, quality
    gaps = len(sessions.difference(out.index))
    outliers = int((out["Adj Close"].pct_change(fill_method=None).abs() > 0.5).sum())
    quality.update(rows=len(out), asOf=out.index[-1].date().isoformat(), duplicates=duplicates,
                   invalidRows=invalid, gaps=gaps, outliers=outliers)
    for count, message in [(duplicates, "duplicate sessions"), (invalid, "invalid OHLCV rows"),
                           (gaps, "missing exchange sessions"), (outliers, "adjusted moves over 50%"),
                           (unexpected, "non-session observations")]:
        if count:
            quality["issues"].append(f"{count} {message}")
    if quality["asOf"] != expected_session:
        quality["issues"].append(f"Latest completed session {expected_session} is missing")
    if len(out) < min_rows:
        quality["issues"].append(f"Fewer than {min_rows} observations for baseline features")
    quality["status"] = "ready" if not quality["issues"] else "degraded"
    return out, quality


def ingest(store: EvidenceStore, tickers: list[str], *, progress: Callable[[str], None] = lambda _: None,
           provider: Callable = _download_raw_chunk, now: Optional[datetime] = None) -> dict[str, Any]:
    expected = completed_session(now)
    members: list[dict[str, Any]] = []
    if not tickers:
        members = [{"ticker": c.yahooTicker, "name": c.companyName, "sector": c.sector}
                   for c in get_sp500_constituents_cached(refresh=True)]
        tickers = [c["ticker"] for c in members]
        if len(tickers) < 400:
            raise ValueError("Current S&P 500 membership is incomplete; ingestion withheld")
    scope = "current_sp500" if members else "custom_current_universe"
    tickers = list(dict.fromkeys(normalize_yahoo_ticker(t) for t in tickers))
    universe = [t for t in tickers if t != "SPY"]
    symbols = list(dict.fromkeys(["SPY", *tickers]))
    start = (pd.Timestamp(expected) - pd.DateOffset(years=8)).date().isoformat()
    end = (pd.Timestamp(expected) + pd.Timedelta(days=1)).date().isoformat()
    frames, health = {}, []
    for offset in range(0, len(symbols), 50):
        batch = symbols[offset:offset + 50]
        progress(f"Fetching {offset + 1}-{offset + len(batch)} of {len(symbols)} symbols")
        raw = provider(batch, start, end)
        if len(batch) > 1 and not isinstance(raw.columns, pd.MultiIndex):
            raise ValueError("Multi-symbol response has no ticker labels; snapshot withheld")
        for ticker in batch:
            clean, quality = normalize_bars(_extract(raw, ticker), expected, start)
            health.append({"ticker": ticker, **quality})
            if not clean.empty:
                frames[ticker] = clean
    if "SPY" not in frames:
        raise ValueError("SPY benchmark data is missing. The previous snapshot has been preserved.")
    rows = [(ticker, day.date().isoformat(), *map(float, values))
            for ticker, frame in sorted(frames.items()) for day, values in zip(frame.index, frame.to_numpy())]
    data_version = identity({"source": SOURCE, "universe": universe, "scope": scope, "members": members,
                             "bars": rows, "quality": health, "asOf": expected})
    ready = sum(q["status"] == "ready" for q in health)
    snapshot = {
        "id": data_version, "createdAt": utc_now(), "asOf": expected, "source": SOURCE,
        "scope": scope, "universe": universe, "members": members,
        "requested": len(symbols), "available": len(frames), "ready": ready,
        "coveragePct": round(ready / len(symbols) * 100, 1), "symbols": health,
        "status": "ready" if ready == len(symbols) else "degraded", "barCount": len(rows),
        "membershipVerified": False, "priceStart": start,
        "adjustment": "OHLC scaled by provider adjusted-close / raw-close ratio",
        "limitations": ["Historical index membership has not been verified against dated snapshots",
                        "Current universe selection has survivorship bias",
                        "Corporate action details and point-in-time fundamentals are not stored",
                        "Fallback daily feed; broker quotes and options chains are unavailable"],
    }
    progress(f"Persisting {len(rows):,} verified price rows and quality findings")
    with store.connect() as db:
        existing = db.execute("SELECT 1 FROM records WHERE kind='snapshot' AND id=?", (data_version,)).fetchone()
        if not existing:
            # Store only new or corrected bars. A snapshot pins the last revision ID,
            # retaining reproducibility without copying eight years on every refresh.
            for ticker, frame in sorted(frames.items()):
                previous = {r["session"]: r for r in db.execute(
                    "SELECT b.* FROM bar_revisions b JOIN (SELECT max(id) AS id FROM bar_revisions "
                    "WHERE ticker=? AND session>=? AND session<=? GROUP BY session) p ON b.id=p.id",
                    (ticker, start, expected),
                )}
                current = {day.date().isoformat(): list(map(float, values)) for day, values in zip(frame.index, frame.to_numpy())}
                changes = []
                for day, values in current.items():
                    fingerprint = identity(values)
                    old = previous.get(day)
                    if old is None or old["fingerprint"] != fingerprint or old["deleted"]:
                        changes.append((ticker, day, fingerprint, 0, *values))
                for day, old in previous.items():
                    if day not in current and not old["deleted"]:
                        changes.append((ticker, day, "missing", 1, *([None] * 6)))
                db.executemany("INSERT INTO bar_revisions(ticker,session,fingerprint,deleted,open,high,low,close,adj_close,volume) "
                               "VALUES (?,?,?,?,?,?,?,?,?,?)", changes)
            snapshot["priceRevision"] = db.execute("SELECT coalesce(max(id),0) FROM bar_revisions").fetchone()[0]
            store.insert(db, "snapshot", snapshot)
        store.edge(db, "dataset", data_version, "fetched_from", "source", "yahoo_daily", {"name": SOURCE})
        store.edge(db, "dataset", data_version, "validated_by", "quality", f"quality:{data_version}",
                   {"ready": ready, "requested": len(symbols), "asOf": expected})
    return store.get("snapshot", data_version) or snapshot


def load_bars(store: EvidenceStore, version: str, ticker: Optional[str] = None, start: Optional[str] = None) -> dict[str, pd.DataFrame]:
    snapshot = store.get("snapshot", version)
    if snapshot is None:
        return {}
    with store.connect() as db:
        if "priceRevision" in snapshot:
            tickers = [q["ticker"] for q in snapshot["symbols"] if q["rows"] and (ticker is None or q["ticker"] == ticker)]
            if not tickers:
                return {}
            placeholders = ",".join("?" for _ in tickers)
            query = ("SELECT b.ticker, b.session, b.open, b.high, b.low, b.close, b.adj_close, b.volume "
                     "FROM bar_revisions b JOIN (SELECT max(id) AS id FROM bar_revisions "
                     f"WHERE id<=? AND ticker IN ({placeholders}) AND session>=? AND session<=? "
                     "GROUP BY ticker, session) p ON b.id=p.id WHERE b.deleted=0 ORDER BY b.ticker,b.session")
            first = max(snapshot["priceStart"], start) if start else snapshot["priceStart"]
            data = pd.read_sql_query(query, db, params=(snapshot["priceRevision"], *tickers, first, snapshot["asOf"]))
        else:
            # Compatibility with snapshots written by the initial local preview.
            query = "SELECT ticker,session,open,high,low,close,adj_close,volume FROM bars WHERE version=?"
            args: tuple = (version,)
            if ticker:
                query += " AND ticker=?"
                args += (ticker,)
            if start:
                query += " AND session>=?"
                args += (start,)
            data = pd.read_sql_query(query + " ORDER BY ticker, session", db, params=args)
    if data.empty:
        return {}
    data["session"] = pd.to_datetime(data["session"])
    result = {}
    for symbol, frame in data.groupby("ticker", sort=False):
        frame = frame.set_index("session").drop(columns=["ticker"])
        ratio = frame["adj_close"] / frame["close"]
        for field in ("open", "high", "low"):
            frame[f"adj_{field}"] = frame[field] * ratio
        result[str(symbol)] = frame
    return result
