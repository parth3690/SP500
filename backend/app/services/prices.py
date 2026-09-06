from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import multiprocessing as mp
from threading import Lock
from typing import Any, Iterator

import httpx
import numpy as np
import pandas as pd


# yfinance uses shared module state while assembling multi-symbol downloads.
# Serializing this boundary prevents concurrent API requests from corrupting
# one another's ticker results while still allowing FMP fallbacks in parallel.
_YAHOO_DOWNLOAD_LOCK = Lock()


def _chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _extract_close_prices(download_df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if download_df is None or download_df.empty:
        return pd.DataFrame()

    if isinstance(download_df.columns, pd.MultiIndex):
        level0 = set(download_df.columns.get_level_values(0))
        level1 = set(download_df.columns.get_level_values(1))

        if "Close" in level0:
            close = download_df["Close"]
        elif "Close" in level1:
            close = download_df.xs("Close", axis=1, level=1)
        else:
            raise ValueError("Unexpected yfinance columns; unable to locate Close prices.")
        close.columns = [str(c) for c in close.columns]
        return close

    if "Close" not in download_df.columns:
        return pd.DataFrame()
    ticker = tickers[0] if tickers else "TICKER"
    return download_df[["Close"]].rename(columns={"Close": ticker})


def _yahoo_download_worker(
    connection: Any,
    chunk: list[str],
    start_iso: str,
    end_iso: str,
    request_timeout: float,
    thread_count: int,
) -> None:
    """Run yfinance in an isolated process so a stalled batch can be stopped."""
    import yfinance as yf

    try:
        frame = yf.download(
            tickers=chunk,
            start=start_iso,
            end=end_iso,
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=thread_count,
            progress=False,
            timeout=request_timeout,
        )
        connection.send(("ok", frame))
    except BaseException as exc:
        try:
            connection.send(("error", repr(exc)))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


def _download_raw_chunk(chunk: list[str], start_iso: str, end_iso: str) -> pd.DataFrame:
    """Download one bounded Yahoo batch without overlapping yfinance calls."""
    request_timeout = max(3.0, float(os.getenv("YAHOO_REQUEST_TIMEOUT_SECONDS", "12")))
    batch_timeout = max(request_timeout, float(os.getenv("YAHOO_BATCH_TIMEOUT_SECONDS", "45")))
    thread_count = max(1, min(16, int(os.getenv("YAHOO_DOWNLOAD_THREADS", "8"))))
    context = mp.get_context("spawn")
    receive_connection, send_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_yahoo_download_worker,
        args=(send_connection, chunk, start_iso, end_iso, request_timeout, thread_count),
        daemon=True,
    )
    status: str | None = None
    payload: Any = None

    with _YAHOO_DOWNLOAD_LOCK:
        try:
            process.start()
            send_connection.close()
            if receive_connection.poll(batch_timeout):
                status, payload = receive_connection.recv()
        except (EOFError, OSError, TypeError, ValueError):
            status = None
        finally:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2.0)
            receive_connection.close()

    if status != "ok" or not isinstance(payload, pd.DataFrame):
        return pd.DataFrame()
    return payload


def _download_chunk(chunk: list[str], start_iso: str, end_iso: str) -> pd.DataFrame:
    return _extract_close_prices(_download_raw_chunk(chunk, start_iso, end_iso), chunk)


def fetch_fmp_price_history(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Fetch one ticker's daily OHLCV history from FMP, returning Yahoo-style columns."""
    api_key = os.getenv("FMP_API_KEY", "").strip()
    if not api_key:
        return pd.DataFrame()
    base = os.getenv("FMP_API_BASE", "https://financialmodelingprep.com/stable").rstrip("/")
    try:
        response = httpx.get(
            f"{base}/historical-price-eod/full",
            params={
                "symbol": symbol.strip().upper().replace(".", "-"),
                "from": start.isoformat(),
                "to": end.isoformat(),
                "apikey": api_key,
            },
            timeout=20.0,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return pd.DataFrame()
    if not isinstance(payload, list) or not payload:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict) or not item.get("date"):
            continue
        rows.append(
            {
                "Date": item.get("date"),
                "Open": item.get("open"),
                "High": item.get("high"),
                "Low": item.get("low"),
                "Close": item.get("close"),
                "Volume": item.get("volume"),
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date", "Close"]).set_index("Date").sort_index()
    for column in ("Open", "High", "Low", "Close", "Volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.loc[frame.index.normalize() <= pd.Timestamp(end)]
    frame = frame.loc[frame["Close"].notna() & np.isfinite(frame["Close"]) & (frame["Close"] > 0)]
    frame.attrs["source"] = "Financial Modeling Prep"
    return frame


def _fetch_fmp_close_frame(symbol: str, start: date, end: date) -> pd.DataFrame:
    history = fetch_fmp_price_history(symbol, start, end)
    if history.empty:
        return pd.DataFrame()
    return history[["Close"]].rename(columns={"Close": symbol})


def _normalize_close_frame(frame: pd.DataFrame, end: date) -> pd.DataFrame:
    """Return finite, positive closes no later than the requested end date."""
    if frame is None or frame.empty:
        return pd.DataFrame()

    attrs = dict(frame.attrs)
    out = frame.copy()
    index = pd.to_datetime(out.index, errors="coerce")
    valid_index = ~index.isna()
    out = out.loc[valid_index]
    index = index[valid_index]
    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)
    out.index = index
    out = out.loc[~out.index.duplicated(keep="last")].sort_index()
    out = out.loc[out.index.normalize() <= pd.Timestamp(end)]
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.where(np.isfinite(out) & (out > 0))
    out = out.dropna(axis=1, how="all")
    out = out.dropna(axis=0, how="all")
    out.attrs.update(attrs)
    if not out.empty:
        out.attrs["priceAsOf"] = out.index[-1].date().isoformat()
    return out


def price_history_coverage(
    close_prices: pd.DataFrame,
    tickers: list[str],
    *,
    min_rows: int = 2,
) -> dict[str, Any]:
    """Describe usable history coverage using valid, positive observations only."""
    requested = list(dict.fromkeys(tickers))
    columns = set(getattr(close_prices, "columns", []))
    available: list[str] = []
    for ticker in requested:
        if ticker not in columns:
            continue
        values = pd.to_numeric(close_prices[ticker], errors="coerce")
        usable = values.where(np.isfinite(values) & (values > 0)).dropna()
        if len(usable) >= min_rows:
            available.append(ticker)
    missing = [ticker for ticker in requested if ticker not in available]
    return {
        "requested": len(requested),
        "available": len(available),
        "coveragePct": round(len(available) / len(requested) * 100, 1) if requested else 0.0,
        "missingTickers": missing,
        "priceAsOf": close_prices.attrs.get("priceAsOf") if close_prices is not None else None,
    }


def fetch_close_prices(
    yahoo_tickers: list[str],
    start: date,
    end: date,
    *,
    chunk_size: int = 200,
) -> pd.DataFrame:
    """
    Fetch daily close prices for many tickers via yfinance.

    Yahoo chunks are deliberately sequential because yfinance shares internal
    state across downloads. Secondary-provider fallbacks remain parallel.
    """
    if not yahoo_tickers:
        return pd.DataFrame()

    buffered_start = start - timedelta(days=7)
    buffered_end = end + timedelta(days=1)
    start_iso = buffered_start.isoformat()
    end_iso = buffered_end.isoformat()

    unique = list(dict.fromkeys([t.strip().upper() for t in yahoo_tickers if t and t.strip()]))

    chunks = list(_chunks(unique, chunk_size))

    frames: list[pd.DataFrame] = []
    for chunk in chunks:
        result = _download_chunk(chunk, start_iso, end_iso)
        if not result.empty:
            frames.append(result)

    out = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    if not out.empty:
        out = out.loc[:, ~out.columns.duplicated()]
        out = out.dropna(axis=1, how="all")
    available = set(str(column).upper() for column in out.columns)
    missing = [symbol for symbol in unique if symbol not in available]
    fallback_max = int(os.getenv("FMP_PRICE_FALLBACK_MAX_TICKERS", "100"))
    can_use_fmp_fallback = (
        bool(missing)
        and len(missing) <= fallback_max
        and bool(os.getenv("FMP_API_KEY", "").strip())
    )

    # Broad Yahoo requests can return a partial frame without raising. Retry only
    # the gaps in small batches when no bounded secondary-provider fill is
    # available. Repeating a throttled Yahoo request first only delays a usable
    # high-coverage response.
    retry_size = max(0, int(os.getenv("YAHOO_RETRY_CHUNK_SIZE", "25")))
    retry_passes = max(0, int(os.getenv("YAHOO_RETRY_PASSES", "2")))
    for _ in range(retry_passes):
        if not missing or retry_size <= 0 or can_use_fmp_fallback:
            break
        missing_before = len(missing)
        retry_chunks = list(_chunks(missing, retry_size))
        retry_frames: list[pd.DataFrame] = []
        for chunk in retry_chunks:
            frame = _download_chunk(chunk, start_iso, end_iso)
            if not frame.empty:
                retry_frames.append(frame)
        if not retry_frames:
            break
        out = pd.concat([out, *retry_frames], axis=1)
        out = out.loc[:, ~out.columns.duplicated()].dropna(axis=1, how="all")
        available = set(str(column).upper() for column in out.columns)
        missing = [symbol for symbol in unique if symbol not in available]
        if len(missing) >= missing_before:
            break

    if missing and len(missing) <= fallback_max and os.getenv("FMP_API_KEY", "").strip():
        fallback_frames: list[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=min(6, len(missing))) as pool:
            futures = {
                pool.submit(_fetch_fmp_close_frame, symbol, buffered_start, buffered_end): symbol
                for symbol in missing
            }
            for future in as_completed(futures):
                frame = future.result()
                if not frame.empty:
                    fallback_frames.append(frame)
        if fallback_frames:
            out = pd.concat([out, *fallback_frames], axis=1)

    out = _normalize_close_frame(out, end)
    if out.empty:
        return pd.DataFrame()
    out = out.loc[:, ~out.columns.duplicated()].sort_index()
    available = {
        str(column).upper()
        for column in out.columns
        if not out[column].dropna().empty
    }
    out.attrs["requestedTickers"] = len(unique)
    out.attrs["availableTickers"] = len(available)
    out.attrs["coveragePct"] = round(len(available) / len(unique) * 100, 1)
    out.attrs["missingTickers"] = [symbol for symbol in unique if symbol not in available]
    out.attrs["requestedEnd"] = end.isoformat()
    return out
