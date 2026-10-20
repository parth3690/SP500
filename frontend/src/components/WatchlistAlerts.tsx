"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { Bell, Check, ChevronDown, ChevronUp, RefreshCw, Search, Square, ExternalLink } from "lucide-react";
import { Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { loadStockLists, STOCK_LISTS_KEY, type StockWatchlist } from "@/lib/watchlists";
import { DEFAULT_RULES, KINDS, LABELS, loadAlerts, saveAlerts, scanAlerts,
  type AlertEvent, type AlertKind, type AlertRow, type AlertRules, type Check as AlertCheck } from "@/lib/alerts";

const control = "w-full rounded-md border border-slate-700 bg-slate-900 px-2 py-2 text-sm text-slate-100 disabled:opacity-40";
const money = (value: number | null | undefined) => value == null ? "Unavailable" : `$${value.toFixed(2)}`;
const stamp = (value: string | null | undefined) => value ? new Date(value).toLocaleString() : "Unavailable";
const statusLabel = { triggered: "Active", clear: "Clear", unavailable: "Unavailable", disabled: "Off" };
const statusColor = { triggered: "text-amber-300", clear: "text-emerald-300", unavailable: "text-rose-300", disabled: "text-slate-500" };

function CheckValue({ check, kind }: { check: AlertCheck; kind: AlertKind }) {
  return <div className="min-w-0 py-2">
    <span className="mb-1 block text-xs text-slate-500 lg:hidden">{LABELS[kind]}</span>
    <span className={`text-sm font-medium ${statusColor[check.status]}`}>{statusLabel[check.status]}</span>
    <p className="mt-1 break-words text-xs leading-5 text-slate-400">{check.reason}</p>
    {kind === "macd" && check.trend && <p className="text-xs text-slate-500">Histogram {check.trend}</p>}
  </div>;
}

export default function WatchlistAlerts({ stockList }: { stockList?: StockWatchlist }) {
  const [lists, setLists] = useState<StockWatchlist[]>(stockList ? [stockList] : []);
  const [listId, setListId] = useState(stockList?.id || "");
  const [rules, setRules] = useState<AlertRules>(DEFAULT_RULES);
  const [events, setEvents] = useState<AlertEvent[]>([]);
  const [historyLimit, setHistoryLimit] = useState(30);
  const [rows, setRows] = useState<AlertRow[]>([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [storageError, setStorageError] = useState("");
  const [scannedAt, setScannedAt] = useState("");
  const [expected, setExpected] = useState("");
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState("");
  const [auto, setAuto] = useState(false);
  const request = useRef<AbortController | null>(null);
  const form = useRef<HTMLFormElement>(null);
  const selected = lists.find(list => list.id === listId);
  const tickerKey = selected?.tickers.join(",") || "";

  useEffect(() => {
    const sync = () => {
      const current = stockList ? [stockList] : loadStockLists();
      setLists(current);
      setListId(previous => current.some(list => list.id === previous) ? previous : current[0]?.id || "");
    };
    const storage = (event: StorageEvent) => { if (event.key === STOCK_LISTS_KEY) sync(); };
    sync();
    window.addEventListener("focus", sync);
    window.addEventListener("storage", storage);
    return () => { window.removeEventListener("focus", sync); window.removeEventListener("storage", storage); request.current?.abort(); };
  }, [stockList]);

  useEffect(() => {
    request.current?.abort();
    request.current = null;
    const saved = loadAlerts(listId);
    setRules(saved.rules); setEvents(saved.events); setRows([]); setError(""); setBusy(false);
    setProgress(0); setScannedAt(""); setExpected(""); setExpanded(""); setHistoryLimit(30);
  }, [listId, tickerKey]);

  const persist = useCallback((nextRules: AlertRules, nextEvents: AlertEvent[]) => {
    try { saveAlerts(listId, { rules: nextRules, events: nextEvents }); setStorageError(""); }
    catch { setStorageError("Browser storage is unavailable. Rules and recent alerts will not survive a reload."); }
  }, [listId]);

  function changeRule<K extends AlertKind>(kind: K, patch: Partial<AlertRules[K]>) {
    const next = { ...rules, [kind]: { ...rules[kind], ...patch } };
    setRules(next); setRows([]); setScannedAt(""); setError(""); setProgress(0);
    persist(next, events);
  }

  const runScan = useCallback(async (refresh = false) => {
    if (!tickerKey || request.current || !KINDS.some(kind => rules[kind].enabled) || !form.current?.reportValidity()) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true); setError(""); setRows([]); setProgress(0); setScannedAt("");
    const tickers = tickerKey.split(",");
    let history = loadAlerts(listId).events;
    try {
      for (let offset = 0; offset < tickers.length; offset += 10) {
        const timeout = window.setTimeout(() => controller.abort(), 180_000);
        let response;
        try { response = await scanAlerts(tickers.slice(offset, offset + 10), rules, refresh, controller.signal); }
        finally { window.clearTimeout(timeout); }
        if (controller.signal.aborted || request.current !== controller) return;
        setRows(previous => [...previous, ...response.rows]);
        setProgress(Math.min(offset + 10, tickers.length));
        setScannedAt(response.scannedAt); setExpected(response.expectedSession);
        const newEvents = response.rows.flatMap(row => KINDS.filter(kind => row.checks[kind].status === "triggered").map(kind => ({
          // One observation per rule, symbol and session; rescanning cannot flood the journal.
          id: `${response.ruleVersion}:${row.ticker}:${kind}:${kind === "pe" || kind === "ps" ? response.scannedAt.slice(0, 10) : row.priceAsOf}`,
          ticker: row.ticker, kind, reason: row.checks[kind].reason, at: response.scannedAt,
          dataVersion: row.dataVersion, acknowledged: false,
        })));
        const known = new Set(history.map(event => event.id));
        history = [...newEvents.filter(event => !known.has(event.id)), ...history].slice(0, 250);
        setEvents(history); persist(rules, history);
      }
    } catch (failure) {
      if (request.current === controller) setError(controller.signal.aborted ? "Scan stopped or timed out. Unscanned stocks have not been evaluated."
        : failure instanceof Error ? failure.message : "Scan failed");
    } finally {
      if (request.current === controller) { request.current = null; setBusy(false); }
    }
  }, [tickerKey, listId, rules, persist]);

  useEffect(() => {
    if (!auto) return;
    const interval = window.setInterval(() => { if (!document.hidden) void runScan(true); }, 900_000);
    return () => window.clearInterval(interval);
  }, [auto, runScan]);

  const active = rows.reduce((sum, row) => sum + KINDS.filter(kind => row.checks[kind].status === "triggered").length, 0);
  const missing = rows.reduce((sum, row) => sum + KINDS.filter(kind => row.checks[kind].status === "unavailable").length, 0);
  const visible = rows.filter(row => row.ticker.includes(query.trim().toUpperCase()) &&
    (filter === "all" || KINDS.some(kind => row.checks[kind].status === filter)));

  return <div className="mx-auto max-w-[1500px] px-4 py-7 sm:px-6">
    <header className="flex flex-wrap items-start justify-between gap-4">
      <div><h1 className="flex items-center gap-2 text-2xl font-semibold"><Bell size={23} className="text-amber-300" />Watchlist Alerts</h1>
        <p className="mt-2 text-sm text-slate-400">Daily conditions · Not trade recommendations</p></div>
      {!stockList && <Link href="/lists" className="inline-flex items-center gap-2 text-sm text-sky-300">Manage watchlists <ExternalLink size={14} /></Link>}
    </header>

    <div className="mt-6 flex flex-wrap items-end gap-3 border-y border-slate-800 py-4">
      {!stockList && <label className="min-w-0 flex-1 text-xs text-slate-400 sm:max-w-sm">Watchlist
        <select aria-label="Watchlist" className={`${control} mt-1`} value={listId} onChange={e => setListId(e.target.value)}>
          {lists.map(list => <option key={list.id} value={list.id}>{list.name} ({list.tickers.length})</option>)}
        </select></label>}
      <button disabled={busy || !selected || !KINDS.some(kind => rules[kind].enabled)} onClick={() => void runScan()}
        className="inline-flex items-center gap-2 rounded-md bg-amber-300 px-4 py-2 text-sm font-semibold text-slate-950 disabled:opacity-40">
        <Search size={16} />Scan watchlist</button>
      <button disabled={busy || !selected} onClick={() => void runScan(true)} title="Force refresh all alert data" aria-label="Force refresh all alert data"
        className="rounded-md border border-slate-700 p-2.5 disabled:opacity-40"><RefreshCw size={16} className={busy ? "animate-spin" : ""} /></button>
      {busy && <button onClick={() => request.current?.abort()} title="Stop scan" aria-label="Stop scan" className="p-2"><Square size={16} /></button>}
      <label className="flex items-center gap-2 py-2 text-xs text-slate-400"><input type="checkbox" checked={auto} onChange={e => setAuto(e.target.checked)} />Every 15 min while open</label>
    </div>
    {storageError && <p role="alert" className="py-3 text-sm text-amber-300">{storageError}</p>}

    <form ref={form} onSubmit={e => { e.preventDefault(); void runScan(); }} className="grid gap-6 border-b border-slate-800 py-5 md:grid-cols-2 xl:grid-cols-4">
      <fieldset disabled={busy} className="min-w-0 space-y-3">
        <legend className="mb-3 font-medium"><label className="flex items-center gap-2"><input type="checkbox" disabled={busy} checked={rules.fibonacci.enabled} onChange={e => changeRule("fibonacci", { enabled: e.target.checked })} />Fibonacci levels</label></legend>
        <label className="block text-xs text-slate-400">Anchor window
          <select aria-label="Fibonacci anchor window" className={`${control} mt-1`} value={rules.fibonacci.lookback} onChange={e => changeRule("fibonacci", { lookback: Number(e.target.value) as 63 | 126 | 252 })}>
            {[63, 126, 252].map(n => <option key={n} value={n}>{n} sessions</option>)}</select></label>
        <div className="flex flex-wrap gap-x-3 gap-y-2">{[23.6, 38.2, 50, 61.8, 78.6].map(level => <label key={level} className="flex items-center gap-1 text-xs text-slate-300">
          <input type="checkbox" aria-label={`Fibonacci ${level}%`} checked={rules.fibonacci.levels.includes(level)}
            disabled={rules.fibonacci.levels.length === 1 && rules.fibonacci.levels.includes(level)} onChange={e => changeRule("fibonacci", {
              levels: e.target.checked ? [...rules.fibonacci.levels, level].sort((a, b) => a - b) : rules.fibonacci.levels.filter(value => value !== level),
            })} />{level}%</label>)}</div>
        <label className="block text-xs text-slate-400">Condition
          <select aria-label="Fibonacci condition" className={`${control} mt-1`} value={rules.fibonacci.mode} onChange={e => changeRule("fibonacci", { mode: e.target.value as AlertRules["fibonacci"]["mode"] })}>
            <option value="near">Near level</option><option value="cross_above">Close crosses above</option><option value="cross_below">Close crosses below</option></select></label>
        <label className="block text-xs text-slate-400">Distance (%)<input aria-label="Fibonacci distance percent" className={`${control} mt-1`} type="number" min="0.1" max="10" step="0.1" required
          disabled={rules.fibonacci.mode !== "near"} value={rules.fibonacci.tolerancePct || ""} onChange={e => changeRule("fibonacci", { tolerancePct: Number(e.target.value) })} /></label>
      </fieldset>
      <fieldset disabled={busy} className="min-w-0 space-y-3">
        <legend className="mb-3 font-medium"><label className="flex items-center gap-2"><input type="checkbox" disabled={busy} checked={rules.macd.enabled} onChange={e => changeRule("macd", { enabled: e.target.checked })} />MACD divergence</label></legend>
        <label className="block text-xs text-slate-400">Direction<select aria-label="MACD direction" className={`${control} mt-1`} value={rules.macd.direction} onChange={e => changeRule("macd", { direction: e.target.value as AlertRules["macd"]["direction"] })}>
          <option value="both">Bullish and bearish</option><option value="bullish">Bullish only</option><option value="bearish">Bearish only</option></select></label>
        <label className="block text-xs text-slate-400">Confirmed within (sessions)<input aria-label="MACD recent sessions" className={`${control} mt-1`} type="number" min="1" max="20" required
          value={rules.macd.recentSessions || ""} onChange={e => changeRule("macd", { recentSessions: Number(e.target.value) })} /></label>
        <dl className="space-y-2 text-xs text-slate-400"><div className="flex justify-between"><dt>MACD</dt><dd>12 / 26 / 9</dd></div><div className="flex justify-between"><dt>Pivot confirmation</dt><dd>3 sessions each side</dd></div></dl>
      </fieldset>
      {(["pe", "ps"] as const).map(kind => <fieldset key={kind} disabled={busy} className="min-w-0 space-y-3">
        <legend className="mb-3 font-medium"><label className="flex items-center gap-2"><input type="checkbox" disabled={busy} checked={rules[kind].enabled} onChange={e => changeRule(kind, { enabled: e.target.checked })} />{LABELS[kind]}</label></legend>
        <label className="block text-xs text-slate-400">Condition<select aria-label={`${LABELS[kind]} condition`} className={`${control} mt-1`} value={rules[kind].operator} onChange={e => changeRule(kind, { operator: e.target.value as "below" | "above" })}>
          <option value="below">At or below</option><option value="above">At or above</option></select></label>
        <label className="block text-xs text-slate-400">Threshold (x)<input aria-label={`${LABELS[kind]} threshold`} className={`${control} mt-1`} type="number" min="0.01" max="10000" step="0.01" required
          value={rules[kind].threshold || ""} onChange={e => changeRule(kind, { threshold: Number(e.target.value) })} /></label>
        <span className="text-xs text-slate-500">Trailing twelve months</span>
      </fieldset>)}
    </form>

    <section aria-label="Watchlist conditions" className="pt-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div aria-live="polite" className="text-sm text-slate-300">{busy ? `Scanning ${progress}/${selected?.tickers.length || 0}` : `${rows.length}/${selected?.tickers.length || 0} evaluated`}
          <span className="ml-3 text-amber-300">{active} active</span><span className="ml-3 text-rose-300">{missing} unavailable checks</span></div>
        <div className="flex min-w-0 flex-wrap gap-2">
          <input aria-label="Filter alert tickers" placeholder="Ticker" value={query} onChange={e => setQuery(e.target.value)} className={`${control} !w-28`} />
          <select aria-label="Condition status" value={filter} onChange={e => setFilter(e.target.value)} className={`${control} !w-40`}><option value="all">All conditions</option><option value="triggered">Active only</option><option value="unavailable">Unavailable only</option></select>
        </div>
      </div>
      <p className="mt-2 text-xs text-slate-500">{scannedAt ? `Last scan ${stamp(scannedAt)} · Latest completed session ${expected}` : "Not scanned with these rules"}</p>
      {error && <p role="alert" className="mt-3 rounded-md border border-rose-800 p-3 text-sm text-rose-300">{error}</p>}
      <div className="mt-4 hidden grid-cols-[8rem_repeat(4,minmax(0,1fr))_2rem] gap-4 border-b border-slate-700 pb-2 text-xs text-slate-500 lg:grid"><span>Stock / daily close</span>{KINDS.map(kind => <span key={kind}>{LABELS[kind]}</span>)}<span /></div>
      {visible.map(row => <article key={row.ticker} className="border-b border-slate-800 py-3">
        <div className="grid grid-cols-2 items-start gap-x-4 lg:grid-cols-[8rem_repeat(4,minmax(0,1fr))_2rem]">
          <div className="col-span-2 flex items-center justify-between py-2 lg:col-span-1 lg:block"><div><Link href={`/research/${row.ticker}`} className="font-mono font-semibold text-sky-300">{row.ticker}</Link>
            <div className="mt-1 text-sm text-slate-200">{money(row.price)}</div><div className="mt-1 text-xs text-slate-500">{row.priceAsOf || "No daily close"}</div></div>
            <button aria-label={`Details for ${row.ticker}`} aria-expanded={expanded === row.ticker} onClick={() => setExpanded(expanded === row.ticker ? "" : row.ticker)} className="p-2 lg:hidden">{expanded === row.ticker ? <ChevronUp size={18} /> : <ChevronDown size={18} />}</button></div>
          {KINDS.map(kind => <CheckValue key={kind} kind={kind} check={row.checks[kind]} />)}
          <button aria-label={`Details for ${row.ticker}`} title="Alert evidence" aria-expanded={expanded === row.ticker} onClick={() => setExpanded(expanded === row.ticker ? "" : row.ticker)} className="hidden p-2 lg:block">{expanded === row.ticker ? <ChevronUp size={18} /> : <ChevronDown size={18} />}</button>
        </div>
        {expanded === row.ticker && <div className="grid gap-5 border-t border-slate-800 py-4 lg:grid-cols-2">
          <div className="min-w-0"><h3 className="text-sm font-medium">{row.ticker} · Adjusted daily closes</h3>
            {row.series.length > 0 && <div className="mt-3 h-52" role="img" aria-label={`${row.ticker} price and Fibonacci levels`}><ResponsiveContainer width="100%" height="100%"><LineChart data={row.series} margin={{ top: 10, right: 45, left: 0, bottom: 0 }}>
              <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#94a3b8" }} minTickGap={60} tickFormatter={value => value.slice(5)} /><YAxis domain={["auto", "auto"]} tick={{ fontSize: 10, fill: "#94a3b8" }} width={55} />
              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 12 }} /><Line type="linear" dataKey="close" stroke="#38bdf8" dot={false} strokeWidth={2} isAnimationActive={false} />
              {row.checks.fibonacci.levels?.map(level => <ReferenceLine key={level.percent} y={level.price} stroke={level.matched ? "#fcd34d" : "#64748b"} strokeDasharray="4 4" label={{ value: `${level.percent}%`, position: "right", fill: "#94a3b8", fontSize: 10 }} />)}
            </LineChart></ResponsiveContainer></div>}
            <p className="mt-2 text-xs text-slate-500">Completed daily closes, not live quotes. Historical prices rescaled to the latest raw close.</p>
          </div>
          <div className="min-w-0 space-y-3 text-xs text-slate-400">
            {row.checks.fibonacci.high != null && <p>High-to-low retracement anchors: {money(row.checks.fibonacci.high)} ({row.checks.fibonacci.highDate}) / {money(row.checks.fibonacci.low)} ({row.checks.fibonacci.lowDate}). Window {row.checks.fibonacci.windowStart} to {row.checks.fibonacci.windowEnd}.</p>}
            {row.checks.macd.line != null && <p>MACD {row.checks.macd.line} · Signal {row.checks.macd.signal} · Histogram {row.checks.macd.histogram}</p>}
            {row.checks.macd.events?.map(event => <p key={event.direction}>{event.direction} pivots: {event.firstPivot} {money(event.firstPrice)} / MACD {event.firstMacd} → {event.secondPivot} {money(event.secondPrice)} / MACD {event.secondMacd}. Confirmed {event.confirmedAt}.</p>)}
            {(["pe", "ps"] as const).map(kind => <p key={kind}>{LABELS[kind]}: {row.checks[kind].source || "Source unavailable"} · Retrieved {stamp(row.checks[kind].retrievedAt)}. Underlying report date unavailable.</p>)}
            <p>Prices: Yahoo Finance fallback daily feed. No validated predictive edge or calibrated probability.</p>
            <p className="break-all">Data version: {row.dataVersion}<br />Feature version: {row.featureVersion}</p>
          </div>
        </div>}
      </article>)}
      {!busy && !visible.length && <p className="py-8 text-sm text-slate-400">{rows.length ? "No stocks match this filter." : "No evaluated stocks yet."}</p>}
    </section>

    <section aria-label="Recent alert history" className="mt-8">
      <div className="flex items-center justify-between border-b border-slate-700 pb-3"><h2 className="text-base font-semibold">Recent alerts</h2>
        <span className="text-xs text-slate-500">{events.filter(event => !event.acknowledged).length} unread · This browser</span></div>
      {!events.length && <p className="py-5 text-sm text-slate-500">No recorded alerts for this watchlist.</p>}
      <ul className="divide-y divide-slate-800">{events.slice(0, historyLimit).map(event => <li key={event.id} className="flex items-start justify-between gap-4 py-3">
        <div className="min-w-0"><p className={`text-sm ${event.acknowledged ? "text-slate-500" : "text-amber-200"}`}><Link href={`/research/${event.ticker}`} className="font-mono font-semibold">{event.ticker}</Link> · {LABELS[event.kind]}</p>
          <p className="mt-1 break-words text-xs text-slate-400">{event.reason}</p><p className="mt-1 text-xs text-slate-500">Observed {stamp(event.at)}</p></div>
        <button disabled={busy || event.acknowledged} aria-label={`Acknowledge ${event.ticker} ${LABELS[event.kind]}`} title={event.acknowledged ? "Acknowledged" : "Mark as read"}
          onClick={() => { const next = events.map(item => item.id === event.id ? { ...item, acknowledged: true } : item); setEvents(next); persist(rules, next); }} className="shrink-0 rounded-md border border-slate-700 p-2 disabled:opacity-30"><Check size={16} /></button>
      </li>)}</ul>
      {events.length > historyLimit && <button onClick={() => setHistoryLimit(value => value + 30)} className="mt-3 inline-flex items-center gap-2 text-sm text-sky-300"><ChevronDown size={16} />Older alerts</button>}
    </section>
    <p className="mt-5 text-xs text-slate-500">In-app observations only. No alerts run when this page is closed.</p>
  </div>;
}
