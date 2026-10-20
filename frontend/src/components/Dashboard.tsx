"use client";

import { useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import clsx from "clsx";
import { RefreshCw } from "lucide-react";

import { fetchMovers, fetchCrossovers, fetchWeeklyMaWatch, fetchOversold, fetchOverbought, fetchDailyOversold, fetchDailyOverbought, fetchConstituents, apiBaseUrl, type Market, type DashboardScope } from "@/lib/api";
import { addDays, toLocalISODate, startOfYear } from "@/lib/date";
import { formatPct } from "@/lib/format";
import { getOptionSuggestionShort } from "@/lib/optionSuggestions";
import type { MoversResponse, CrossoversResponse, OversoldResponse, OverboughtResponse, WeeklyMaWatchResponse } from "@/lib/types";

const MoversTable = dynamic(() => import("@/components/MoversTable"), { ssr: false });
const CrossoverTable = dynamic(() => import("@/components/CrossoverTable"), { ssr: false });
const WeeklyMaWatchTable = dynamic(() => import("@/components/WeeklyMaWatchTable"), { ssr: false });
const OversoldTable = dynamic(() => import("@/components/OversoldTable"), { ssr: false });
const OverboughtTable = dynamic(() => import("@/components/OverboughtTable"), { ssr: false });
const SectorSummary = dynamic(() => import("@/components/SectorSummary"), { ssr: false });
const MoversBarChart = dynamic(() => import("@/components/MoversBarChart"), { ssr: false });
const Heatmap = dynamic(() => import("@/components/Heatmap"), { ssr: false });

type Preset = "ytd" | "1w" | "1m" | "3m" | "custom";

const presetToDays: Record<Exclude<Preset, "custom" | "ytd">, number> = {
  "1w": 7,
  "1m": 30,
  "3m": 90
};

function getErrorMessage(e: unknown): string {
  return e instanceof Error ? e.message : "Unknown error";
}

export default function Dashboard({ market = "sp500", tickers, name }: { market?: Market; tickers?: string[]; name?: string }) {
  const label = name || (market === "nasdaq100" ? "Nasdaq-100" : market === "custom" ? "Custom list" : "S&P 500");
  const controller = useRef(new AbortController());
  const moverSequence = useRef(0);
  const today = useMemo(() => toLocalISODate(new Date()), []);

  const [preset, setPreset] = useState<Preset>("ytd");
  const [end, setEnd] = useState<string>(today);
  const [start, setStart] = useState<string>(startOfYear(today));
  const [limit, setLimit] = useState<number>(50);

  const [search, setSearch] = useState<string>("");
  const [autoRefresh, setAutoRefresh] = useState<boolean>(false);
  const [refreshEverySec, setRefreshEverySec] = useState<number>(300);

  const [data, setData] = useState<MoversResponse | null>(null);
  const [crossoverData, setCrossoverData] = useState<CrossoversResponse | null>(null);
  const [weeklyMaData, setWeeklyMaData] = useState<WeeklyMaWatchResponse | null>(null);
  const [oversoldData, setOversoldData] = useState<OversoldResponse | null>(null);
  const [overboughtData, setOverboughtData] = useState<OverboughtResponse | null>(null);
  const [dailyOversoldData, setDailyOversoldData] = useState<OversoldResponse | null>(null);
  const [dailyOverboughtData, setDailyOverboughtData] = useState<OverboughtResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [crossoverLoading, setCrossoverLoading] = useState<boolean>(false);
  const [weeklyMaLoading, setWeeklyMaLoading] = useState<boolean>(false);
  const [oversoldLoading, setOversoldLoading] = useState<boolean>(false);
  const [overboughtLoading, setOverboughtLoading] = useState<boolean>(false);
  const [dailyOversoldLoading, setDailyOversoldLoading] = useState<boolean>(false);
  const [dailyOverboughtLoading, setDailyOverboughtLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [scanErrors, setScanErrors] = useState<Record<string, string>>({});

  const [leapsWeeklyExpanded, setLeapsWeeklyExpanded] = useState(false);
  const [leapsDailyExpanded, setLeapsDailyExpanded] = useState(false);
  const [leapsWeeklyOverboughtExpanded, setLeapsWeeklyOverboughtExpanded] = useState(false);
  const [leapsDailyOverboughtExpanded, setLeapsDailyOverboughtExpanded] = useState(false);

  const intervalRef = useRef<number | null>(null);

  const includeAll = true;

  useEffect(() => {
    if (preset === "custom") return;
    if (preset === "ytd") {
      setStart(startOfYear(end));
      return;
    }
    const days = presetToDays[preset];
    setStart(addDays(end, -days));
  }, [preset, end]);

  const runFetch = async (opts?: { refresh?: boolean }) => {
    const sequence = ++moverSequence.current;
    const signal = controller.current.signal;
    setLoading(true);
    setError(null);
    try {
      const payload = await fetchMovers({
        start,
        end,
        limit,
        includeAll,
        refresh: opts?.refresh === true,
        market, tickers, signal,
      });
      if (!signal.aborted && sequence === moverSequence.current) setData(payload);
    } catch (e) {
      if (!signal.aborted && sequence === moverSequence.current) { setData(null); setError(getErrorMessage(e)); }
    } finally {
      if (!signal.aborted && sequence === moverSequence.current) setLoading(false);
    }
  };

  async function loadScan<T>(key: string, fetcher: (scope: DashboardScope & { refresh?: boolean }) => Promise<T>,
    setResult: Dispatch<SetStateAction<T | null>>, setBusy: Dispatch<SetStateAction<boolean>>, opts?: { refresh?: boolean }) {
    const signal = controller.current.signal;
    setBusy(true);
    setScanErrors(previous => ({ ...previous, [key]: "" }));
    try {
      const payload = await fetcher({ market, tickers, signal, refresh: opts?.refresh });
      if (!signal.aborted) setResult(payload);
    } catch (e) {
      if (!signal.aborted) { setResult(null); setScanErrors(previous => ({ ...previous, [key]: getErrorMessage(e) })); }
    } finally { if (!signal.aborted) setBusy(false); }
  }
  const runCrossoverFetch = (opts?: { refresh?: boolean }) => loadScan("crossovers", fetchCrossovers, setCrossoverData, setCrossoverLoading, opts);
  const runWeeklyMaFetch = (opts?: { refresh?: boolean }) => loadScan("weeklyMa", fetchWeeklyMaWatch, setWeeklyMaData, setWeeklyMaLoading, opts);
  const runOversoldFetch = (opts?: { refresh?: boolean }) => loadScan("weeklyOversold", fetchOversold, setOversoldData, setOversoldLoading, opts);
  const runOverboughtFetch = (opts?: { refresh?: boolean }) => loadScan("weeklyOverbought", fetchOverbought, setOverboughtData, setOverboughtLoading, opts);
  const runDailyOversoldFetch = (opts?: { refresh?: boolean }) => loadScan("dailyOversold", fetchDailyOversold, setDailyOversoldData, setDailyOversoldLoading, opts);
  const runDailyOverboughtFetch = (opts?: { refresh?: boolean }) => loadScan("dailyOverbought", fetchDailyOverbought, setDailyOverboughtData, setDailyOverboughtLoading, opts);

  const refreshAll = async () => {
    setLoading(true);
    try { await fetchConstituents(controller.current.signal, { market, tickers, refresh: true }); }
    catch (e) {
      if (!controller.current.signal.aborted) {
        const message = getErrorMessage(e);
        setData(null); setCrossoverData(null); setWeeklyMaData(null); setOversoldData(null);
        setOverboughtData(null); setDailyOversoldData(null); setDailyOverboughtData(null);
        setScanErrors(Object.fromEntries(["crossovers", "weeklyMa", "weeklyOversold", "weeklyOverbought", "dailyOversold", "dailyOverbought"].map(key => [key, message])));
        setError(message); setLoading(false);
      }
      return;
    }
    // Load the widest history first; the backend reuses that validated frame
    // for every shorter dashboard calculation in this refresh cycle.
    await runWeeklyMaFetch({ refresh: true });
    await Promise.all([
      runFetch({ refresh: true }),
      runCrossoverFetch({ refresh: true }),
      runOversoldFetch({ refresh: true }),
      runOverboughtFetch({ refresh: true }),
      runDailyOversoldFetch({ refresh: true }),
      runDailyOverboughtFetch({ refresh: true }),
    ]);
  };

  // Date and row-count filters only affect movers, not current RSI/MA scans.
  useEffect(() => {
    controller.current = new AbortController();
    void runWeeklyMaFetch();
    void runCrossoverFetch();
    void runOversoldFetch();
    void runOverboughtFetch();
    void runDailyOversoldFetch();
    void runDailyOverboughtFetch();
    return () => controller.current.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    void runFetch();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [start, end, limit]);

  useEffect(() => {
    if (!autoRefresh) {
      if (intervalRef.current) window.clearInterval(intervalRef.current);
      intervalRef.current = null;
      return;
    }

    if (intervalRef.current) window.clearInterval(intervalRef.current);
    intervalRef.current = window.setInterval(() => void runFetch(), refreshEverySec * 1000);
    return () => {
      if (intervalRef.current) window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoRefresh, refreshEverySec, start, end, limit]);

  const allRows = data?.all ?? [];

  const matches = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return allRows;
    return allRows.filter(
      (r) => r.ticker.toLowerCase().includes(q) || r.companyName.toLowerCase().includes(q)
    );
  }, [allRows, search]);

  const downloadCsvUrl = useMemo(() => {
    const base = apiBaseUrl();
    const url = new URL(`${base}/api/movers.csv`);
    url.searchParams.set("start", start);
    url.searchParams.set("end", end);
    url.searchParams.set("market", market);
    if (tickers?.length) url.searchParams.set("tickers", tickers.join(","));
    return url.toString();
  }, [start, end, market, tickers]);

  const hasWeeklyLeapsCandidates = useMemo(
    () => (oversoldData?.stocks?.length ?? 0) > 0,
    [oversoldData],
  );

  const hasDailyLeapsCandidates = useMemo(
    () => (dailyOversoldData?.stocks?.length ?? 0) > 0,
    [dailyOversoldData],
  );

  const hasWeeklyOverbought = useMemo(
    () => (overboughtData?.stocks?.length ?? 0) > 0,
    [overboughtData],
  );

  const hasDailyOverbought = useMemo(
    () => (dailyOverboughtData?.stocks?.length ?? 0) > 0,
    [dailyOverboughtData],
  );

  const hasAnyRadarCandidates = hasWeeklyLeapsCandidates || hasDailyLeapsCandidates || hasWeeklyOverbought || hasDailyOverbought;
  const refreshingAny = loading || crossoverLoading || weeklyMaLoading || oversoldLoading || overboughtLoading || dailyOversoldLoading || dailyOverboughtLoading;

  const scanFailure = (title: string, key: string, retry: () => Promise<void>) => (
    <section className="mt-8 border-t border-slate-800 py-4" aria-label={title}>
      <h2 className="text-lg font-semibold text-slate-100">{title}</h2>
      <div className="mt-3 flex items-start justify-between gap-3 text-sm text-amber-200" role="alert">
        <p className="min-w-0 break-words">{scanErrors[key] ?? "Scan not loaded."}</p>
        <button type="button" onClick={() => void retry()} aria-label={`Retry ${title}`} title={`Retry ${title}`}
          className="shrink-0 rounded-md border border-slate-700 p-2 hover:bg-slate-800"><RefreshCw size={16} /></button>
      </div>
    </section>
  );

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="min-w-0">
          <h1 className="break-words text-2xl font-semibold">
            {label} {market === "custom" ? "Dashboard" : "Monthly Movers Analyzer"}
          </h1>
          <p className="text-sm text-slate-400">
            Range: <span className="text-slate-200">{start}</span> →{" "}
            <span className="text-slate-200">{end}</span>
            {data?.asOf ? (
              <>
                {" "}
                · As of <span className="text-slate-200">{new Date(data.asOf).toLocaleString()}</span>
              </>
            ) : null}
          </p>
          {data?.meta.membershipSource && <p className="mt-2 text-xs text-slate-500">
            {data.meta.membershipSource.startsWith("https://") ? <a href={data.meta.membershipSource} target="_blank" rel="noreferrer" className="text-sky-300">Current constituent source</a> : data.meta.membershipSource}
            {" · "}{data.meta.sectorClassification}{" · Current membership, not historical index returns"}
          </p>}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            className="rounded-md bg-slate-800 px-3 py-2 text-sm font-medium text-slate-100 hover:bg-slate-700"
            href={downloadCsvUrl}
          >
            Download CSV
          </a>
          <button
            className={clsx(
              "inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-semibold transition-colors",
              refreshingAny
                ? "bg-amber-500/20 text-amber-300 border border-amber-500/30 cursor-wait"
                : "bg-emerald-600 text-white hover:bg-emerald-500"
            )}
            disabled={refreshingAny}
            onClick={() => void refreshAll()}
          >
            {refreshingAny ? (
              <>
                <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-amber-400/40 border-t-amber-400" />
                Refreshing...
              </>
            ) : (
              <>
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="currentColor" className="h-4 w-4">
                  <path fillRule="evenodd" d="M15.312 11.424a5.5 5.5 0 01-9.201 2.466l-.312-.311h2.433a.75.75 0 000-1.5H4.28a.75.75 0 00-.75.75v3.955a.75.75 0 001.5 0v-2.134l.246.245A7 7 0 0016.732 11.5a.75.75 0 10-1.42-.076zm-10.624-2.85A5.5 5.5 0 0113.89 6.11l.311.31h-2.432a.75.75 0 000 1.5h3.955a.75.75 0 00.75-.75V3.214a.75.75 0 10-1.5 0v2.134l-.246-.245A7 7 0 003.268 8.5a.75.75 0 001.42.074z" clipRule="evenodd" />
                </svg>
                Refresh All Data
              </>
            )}
          </button>
        </div>
      </header>

      <nav aria-label="Dashboard sections" className="mt-5 flex flex-wrap gap-x-5 gap-y-2 border-b border-slate-800 pb-3 text-sm text-sky-300">
        <a href="#stocks" className="hover:text-sky-200">All stocks</a>
        <a href="#rsi" className="hover:text-sky-200">RSI</a>
        <a href="#moving-averages" className="hover:text-sky-200">Moving averages</a>
        <a href="#movers" className="hover:text-sky-200">Gainers & losers</a>
        <a href="#heatmap" className="hover:text-sky-200">Heatmap & sectors</a>
      </nav>

      <section className="mt-6 grid grid-cols-1 gap-3 rounded-xl border border-slate-800 bg-slate-900/30 p-4 md:grid-cols-12">
        <div className="md:col-span-8">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs uppercase tracking-wide text-slate-400">Date range</span>
            {(["ytd", "1w", "1m", "3m", "custom"] as Preset[]).map((p) => (
              <button
                key={p}
                className={clsx(
                  "rounded-md px-3 py-2 text-sm font-medium",
                  preset === p
                    ? "bg-slate-100 text-slate-900"
                    : "bg-slate-800 text-slate-100 hover:bg-slate-700"
                )}
                onClick={() => setPreset(p)}
              >
                {p === "ytd" ? "YTD" : p === "1w" ? "1W" : p === "1m" ? "1M" : p === "3m" ? "3M" : "Custom"}
              </button>
            ))}

            <div className="grid w-full grid-cols-[auto_minmax(0,1fr)] items-center gap-2 sm:ml-2 sm:flex sm:w-auto">
              <label htmlFor="dashboard-start" className="text-xs text-slate-400">Start</label>
              <input
                id="dashboard-start"
                type="date"
                className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-sm"
                value={start}
                onChange={(e) => {
                  setPreset("custom");
                  setStart(e.target.value);
                }}
              />
              <label htmlFor="dashboard-end" className="text-xs text-slate-400">End</label>
              <input
                id="dashboard-end"
                type="date"
                className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-sm"
                value={end}
                onChange={(e) => setEnd(e.target.value)}
              />
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-2">
              <label className="text-xs uppercase tracking-wide text-slate-400">Top N</label>
              <select
                className="rounded-md border border-slate-700 bg-slate-950 px-2 py-2 text-sm"
                value={limit}
                onChange={(e) => setLimit(Number(e.target.value))}
              >
                {[25, 50, 100].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex min-w-0 basis-full items-center gap-2 sm:flex-1">
              <label htmlFor="dashboard-search" className="text-xs uppercase tracking-wide text-slate-400">Search</label>
              <input
                id="dashboard-search"
                placeholder="Ticker or company name…"
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
          </div>
        </div>

        <div className="md:col-span-4">
          <div className="flex h-full flex-col justify-between gap-3">
            <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
              <div className="flex items-center justify-between">
                <span className="text-xs uppercase tracking-wide text-slate-400">Auto-refresh</span>
                <button
                  className={clsx(
                    "rounded-md px-3 py-2 text-sm font-medium",
                    autoRefresh ? "bg-emerald-400 text-slate-900" : "bg-slate-800 hover:bg-slate-700"
                  )}
                  onClick={() => setAutoRefresh((v) => !v)}
                >
                  {autoRefresh ? "On" : "Off"}
                </button>
              </div>
              <div className="mt-2 flex items-center gap-2">
                <label className="text-xs text-slate-400">Every</label>
                <select
                  className="rounded-md border border-slate-700 bg-slate-950 px-2 py-2 text-sm"
                  value={refreshEverySec}
                  onChange={(e) => setRefreshEverySec(Number(e.target.value))}
                  disabled={!autoRefresh}
                >
                  <option value={60}>1 min</option>
                  <option value={300}>5 min</option>
                  <option value={900}>15 min</option>
                </select>
              </div>
            </div>

            <div className="space-y-3">
              <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                <div className="text-xs uppercase tracking-wide text-slate-400">Coverage</div>
                <div className="mt-1 text-sm text-slate-200">
                  {data ? (
                    <>
                      Computed for{" "}
                      <span className="font-semibold">{data.meta.computed}</span> /{" "}
                      <span className="font-semibold">{data.meta.total}</span> tickers
                      {data.meta.missingCount ? (
                        <span className="text-slate-400">
                          {" "}
                          ({data.meta.missingCount} missing)
                        </span>
                      ) : null}
                    </>
                  ) : (
                    <span className="text-slate-400">—</span>
                  )}
                </div>
              </div>

              <div className="rounded-lg border border-emerald-700/60 bg-emerald-950/20 p-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs uppercase tracking-wide text-emerald-300">
                      LEAPS setup radar
                    </div>
                    <p className="mt-1 text-xs text-emerald-200/80">
                      Oversold and overbought scans — expand each list for tickers worth a deeper LEAPS checklist review.
                    </p>
                  </div>
                  <div
                    className={clsx(
                      "inline-flex items-center gap-1 rounded-full px-3 py-1 text-xs font-medium",
                      hasAnyRadarCandidates
                        ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/60"
                        : "bg-slate-800 text-slate-300 ring-1 ring-slate-700",
                    )}
                  >
                    <span
                      className={clsx(
                        "h-1.5 w-1.5 rounded-full",
                        hasAnyRadarCandidates
                          ? "bg-emerald-400 animate-pulse"
                          : "bg-slate-500",
                      )}
                    />
                    {hasAnyRadarCandidates
                      ? "Candidates detected"
                      : "No candidates"}
                  </div>
                </div>

                <div className="mt-2 space-y-1">
                  <button
                    type="button"
                    onClick={() => setLeapsWeeklyExpanded((v) => !v)}
                    className={clsx(
                      "flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-left text-[11px] transition-colors",
                      hasWeeklyLeapsCandidates
                        ? "border-emerald-400/70 bg-emerald-500/10 text-emerald-100 hover:bg-emerald-500/20"
                        : "border-slate-700 bg-slate-900/40 text-slate-300 hover:bg-slate-800/60",
                    )}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                      Weekly RSI oversold
                      <span className="font-semibold">
                        {(oversoldData?.stocks?.length ?? 0).toLocaleString()}
                      </span>
                    </span>
                    <svg
                      xmlns="http://www.w3.org/2000/svg"
                      viewBox="0 0 20 20"
                      fill="currentColor"
                      className={clsx("h-3.5 w-3.5 flex-shrink-0 transition-transform", leapsWeeklyExpanded && "rotate-180")}
                    >
                      <path fillRule="evenodd" d="M5.22 8.22a.75.75 0 0 1 1.06 0L10 11.94l3.72-3.72a.75.75 0 1 1 1.06 1.06l-4.25 4.25a.75.75 0 0 1-1.06 0L5.22 9.28a.75.75 0 0 1 0-1.06Z" clipRule="evenodd" />
                    </svg>
                  </button>
                  {leapsWeeklyExpanded && (
                    <div className="max-h-40 overflow-y-auto rounded-md border border-slate-700/60 bg-slate-950/60 py-1">
                      {(oversoldData?.stocks?.length ?? 0) > 0 ? (
                        <ul className="space-y-0.5 px-2 text-[11px]">
                          {oversoldData!.stocks.map((s) => {
                            const suggestion = getOptionSuggestionShort("weekly_oversold", s.weeklyRSI, s.currentPrice);
                            return (
                              <li key={s.ticker} className="rounded px-1.5 py-1 hover:bg-slate-800/40">
                                <Link
                                  href={`/research/${encodeURIComponent(s.ticker)}`}
                                  className="flex items-center justify-between gap-2 text-emerald-200 hover:text-emerald-100"
                                >
                                  <span className="font-medium">{s.ticker}</span>
                                  {s.weeklyRSI != null && (
                                    <span className="text-slate-400">RSI {s.weeklyRSI.toFixed(1)}</span>
                                  )}
                                </Link>
                                {suggestion && (
                                  <p className="mt-0.5 pl-0.5 text-[10px] text-slate-500 leading-tight">
                                    {suggestion}
                                  </p>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      ) : (
                        <p className="px-2 py-2 text-[11px] text-slate-500">No weekly oversold candidates.</p>
                      )}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => setLeapsDailyExpanded((v) => !v)}
                    className={clsx(
                      "flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-left text-[11px] transition-colors",
                      hasDailyLeapsCandidates
                        ? "border-emerald-400/70 bg-emerald-500/10 text-emerald-100 hover:bg-emerald-500/20"
                        : "border-slate-700 bg-slate-900/40 text-slate-300 hover:bg-slate-800/60",
                    )}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                      Daily RSI oversold
                      <span className="font-semibold">
                        {(dailyOversoldData?.stocks?.length ?? 0).toLocaleString()}
                      </span>
                    </span>
                    <svg
                      xmlns="http://www.w3.org/2000/svg"
                      viewBox="0 0 20 20"
                      fill="currentColor"
                      className={clsx("h-3.5 w-3.5 flex-shrink-0 transition-transform", leapsDailyExpanded && "rotate-180")}
                    >
                      <path fillRule="evenodd" d="M5.22 8.22a.75.75 0 0 1 1.06 0L10 11.94l3.72-3.72a.75.75 0 1 1 1.06 1.06l-4.25 4.25a.75.75 0 0 1-1.06 0L5.22 9.28a.75.75 0 0 1 0-1.06Z" clipRule="evenodd" />
                    </svg>
                  </button>
                  {leapsDailyExpanded && (
                    <div className="max-h-40 overflow-y-auto rounded-md border border-slate-700/60 bg-slate-950/60 py-1">
                      {(dailyOversoldData?.stocks?.length ?? 0) > 0 ? (
                        <ul className="space-y-0.5 px-2 text-[11px]">
                          {dailyOversoldData!.stocks.map((s) => {
                            const suggestion = getOptionSuggestionShort("daily_oversold", s.dailyRSI, s.currentPrice);
                            return (
                              <li key={s.ticker} className="rounded px-1.5 py-1 hover:bg-slate-800/40">
                                <Link
                                  href={`/research/${encodeURIComponent(s.ticker)}`}
                                  className="flex items-center justify-between gap-2 text-emerald-200 hover:text-emerald-100"
                                >
                                  <span className="font-medium">{s.ticker}</span>
                                  {s.dailyRSI != null && (
                                    <span className="text-slate-400">RSI {s.dailyRSI.toFixed(1)}</span>
                                  )}
                                </Link>
                                {suggestion && (
                                  <p className="mt-0.5 pl-0.5 text-[10px] text-slate-500 leading-tight">
                                    {suggestion}
                                  </p>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      ) : (
                        <p className="px-2 py-2 text-[11px] text-slate-500">No daily oversold candidates.</p>
                      )}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => setLeapsWeeklyOverboughtExpanded((v) => !v)}
                    className={clsx(
                      "flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-left text-[11px] transition-colors",
                      hasWeeklyOverbought
                        ? "border-rose-400/70 bg-rose-500/10 text-rose-100 hover:bg-rose-500/20"
                        : "border-slate-700 bg-slate-900/40 text-slate-300 hover:bg-slate-800/60",
                    )}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
                      Weekly RSI overbought
                      <span className="font-semibold">
                        {(overboughtData?.stocks?.length ?? 0).toLocaleString()}
                      </span>
                    </span>
                    <svg
                      xmlns="http://www.w3.org/2000/svg"
                      viewBox="0 0 20 20"
                      fill="currentColor"
                      className={clsx("h-3.5 w-3.5 flex-shrink-0 transition-transform", leapsWeeklyOverboughtExpanded && "rotate-180")}
                    >
                      <path fillRule="evenodd" d="M5.22 8.22a.75.75 0 0 1 1.06 0L10 11.94l3.72-3.72a.75.75 0 1 1 1.06 1.06l-4.25 4.25a.75.75 0 0 1-1.06 0L5.22 9.28a.75.75 0 0 1 0-1.06Z" clipRule="evenodd" />
                    </svg>
                  </button>
                  {leapsWeeklyOverboughtExpanded && (
                    <div className="max-h-40 overflow-y-auto rounded-md border border-slate-700/60 bg-slate-950/60 py-1">
                      {(overboughtData?.stocks?.length ?? 0) > 0 ? (
                        <ul className="space-y-0.5 px-2 text-[11px]">
                          {overboughtData!.stocks.map((s) => {
                            const suggestion = getOptionSuggestionShort("weekly_overbought", s.weeklyRSI, s.currentPrice);
                            return (
                              <li key={s.ticker} className="rounded px-1.5 py-1 hover:bg-slate-800/40">
                                <Link
                                  href={`/research/${encodeURIComponent(s.ticker)}`}
                                  className="flex items-center justify-between gap-2 text-rose-200 hover:text-rose-100"
                                >
                                  <span className="font-medium">{s.ticker}</span>
                                  {s.weeklyRSI != null && (
                                    <span className="text-slate-400">RSI {s.weeklyRSI.toFixed(1)}</span>
                                  )}
                                </Link>
                                {suggestion && (
                                  <p className="mt-0.5 pl-0.5 text-[10px] text-slate-500 leading-tight">
                                    {suggestion}
                                  </p>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      ) : (
                        <p className="px-2 py-2 text-[11px] text-slate-500">No weekly overbought candidates.</p>
                      )}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => setLeapsDailyOverboughtExpanded((v) => !v)}
                    className={clsx(
                      "flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1.5 text-left text-[11px] transition-colors",
                      hasDailyOverbought
                        ? "border-rose-400/70 bg-rose-500/10 text-rose-100 hover:bg-rose-500/20"
                        : "border-slate-700 bg-slate-900/40 text-slate-300 hover:bg-slate-800/60",
                    )}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-1.5 w-1.5 rounded-full bg-rose-400" />
                      Daily RSI overbought
                      <span className="font-semibold">
                        {(dailyOverboughtData?.stocks?.length ?? 0).toLocaleString()}
                      </span>
                    </span>
                    <svg
                      xmlns="http://www.w3.org/2000/svg"
                      viewBox="0 0 20 20"
                      fill="currentColor"
                      className={clsx("h-3.5 w-3.5 flex-shrink-0 transition-transform", leapsDailyOverboughtExpanded && "rotate-180")}
                    >
                      <path fillRule="evenodd" d="M5.22 8.22a.75.75 0 0 1 1.06 0L10 11.94l3.72-3.72a.75.75 0 1 1 1.06 1.06l-4.25 4.25a.75.75 0 0 1-1.06 0L5.22 9.28a.75.75 0 0 1 0-1.06Z" clipRule="evenodd" />
                    </svg>
                  </button>
                  {leapsDailyOverboughtExpanded && (
                    <div className="max-h-40 overflow-y-auto rounded-md border border-slate-700/60 bg-slate-950/60 py-1">
                      {(dailyOverboughtData?.stocks?.length ?? 0) > 0 ? (
                        <ul className="space-y-0.5 px-2 text-[11px]">
                          {dailyOverboughtData!.stocks.map((s) => {
                            const suggestion = getOptionSuggestionShort("daily_overbought", s.dailyRSI, s.currentPrice);
                            return (
                              <li key={s.ticker} className="rounded px-1.5 py-1 hover:bg-slate-800/40">
                                <Link
                                  href={`/research/${encodeURIComponent(s.ticker)}`}
                                  className="flex items-center justify-between gap-2 text-rose-200 hover:text-rose-100"
                                >
                                  <span className="font-medium">{s.ticker}</span>
                                  {s.dailyRSI != null && (
                                    <span className="text-slate-400">RSI {s.dailyRSI.toFixed(1)}</span>
                                  )}
                                </Link>
                                {suggestion && (
                                  <p className="mt-0.5 pl-0.5 text-[10px] text-slate-500 leading-tight">
                                    {suggestion}
                                  </p>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      ) : (
                        <p className="px-2 py-2 text-[11px] text-slate-500">No daily overbought candidates.</p>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {error ? (
        <div className="mt-4 rounded-lg border border-rose-900/60 bg-rose-950/30 p-3 text-sm text-rose-200">
          {error}
        </div>
      ) : null}

      {loading && !data ? (
        <div className="mt-8 flex items-center gap-3 text-sm text-slate-400">
          <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-700 border-t-amber-400" />
          Loading market data...
        </div>
      ) : null}

      {data && (
        <section id="stocks" aria-label={`All ${label} stocks`} className="mt-8 min-w-0 scroll-mt-44 sm:scroll-mt-28">
          <MoversTable title={`All ${label} stocks`} rows={matches} variant="neutral"
            defaultSort={{ key: "ticker", dir: "asc" }} pageSize={50}
            subtitle={`${data.meta.computed} / ${data.meta.total} constituents with price data`}
            footerNote={search.trim() ? `${matches.length} matches across the full constituent list.` : undefined} />
        </section>
      )}

      {/* ─── Golden Cross / Death Cross Section ─── */}
      {crossoverData ? (
        <section className="mt-8">
          <div className="mb-4">
            <h2 className="text-lg font-semibold tracking-tight text-slate-100">
              Moving Average Crossover Signals
            </h2>
            <p className="text-sm text-slate-400">
              Stocks where the 50-DMA and 200-DMA are within{" "}
              <span className="font-medium text-slate-200">{crossoverData.thresholdPct}%</span> of
              each other and converging over the last five sessions.
            </p>
          </div>
          <div className="space-y-4">
            <CrossoverTable
              title="Near Golden Cross"
              subtitle="50-DMA approaching 200-DMA from below — bullish signal."
              rows={crossoverData.nearGoldenCross}
              variant="golden"
            />
            <CrossoverTable
              title="Near Death Cross"
              subtitle="50-DMA approaching 200-DMA from above — bearish signal."
              rows={crossoverData.nearDeathCross}
              variant="death"
            />
          </div>
        </section>
      ) : crossoverLoading ? (
        <div className="mt-8 flex items-center gap-3 text-sm text-slate-400">
          <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-700 border-t-amber-400" />
          Computing crossover signals...
        </div>
      ) : scanFailure("Moving Average Crossover Signals", "crossovers", () => runCrossoverFetch({ refresh: true }))}

      {/* ─── 200-Week Moving Average Watch ─── */}
      <section id="moving-averages" className="mt-8 scroll-mt-44 sm:scroll-mt-28">
        <div className="mb-4">
          <h2 className="text-lg font-semibold tracking-tight text-slate-100">
            200-Week Moving Average Watch
          </h2>
          <p className="text-sm text-slate-400">
            Compare each stock&apos;s 200-day SMA and 200-week SMA. The list includes names at, below, or within 2% above the weekly level, plus fresh dip and reclaim signals.
          </p>
        </div>
        {weeklyMaData ? (
          <WeeklyMaWatchTable data={weeklyMaData} />
        ) : weeklyMaLoading ? (
          <div className="flex items-center gap-3 rounded-lg border border-cyan-500/30 bg-slate-900/30 px-4 py-6 text-sm text-slate-400">
            <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-700 border-t-cyan-400" />
            Scanning 200 weeks of price history...
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3 rounded-lg border border-cyan-500/30 bg-slate-900/30 px-4 py-6 text-sm text-slate-400">
            <span>{scanErrors.weeklyMa || "Could not load the 200-week moving-average scan."}</span>
            <button
              type="button"
              className="rounded-md bg-cyan-700 px-3 py-2 text-sm font-medium text-white hover:bg-cyan-600"
              onClick={() => void runWeeklyMaFetch({ refresh: true })}
            >
              Retry
            </button>
          </div>
        )}
      </section>

      {/* ─── Weekly RSI Overbought Section ─── */}
      <section id="rsi" className="mt-8 scroll-mt-44 sm:scroll-mt-28">
        <div className="mb-4">
          <h2 className="text-lg font-semibold tracking-tight text-slate-100">
            Weekly RSI Overbought Stocks
          </h2>
          <p className="text-sm text-slate-400">
            {label} stocks where the 14-period weekly RSI is above{" "}
            <span className="font-medium text-rose-300">70</span>{" "}
            — overbought territory where buying pressure may be exhausted and a pullback could occur.
          </p>
        </div>
        {overboughtData ? (
          <OverboughtTable
            title="Weekly RSI Above 70"
            subtitle="Stocks with extreme weekly overbought conditions — sorted by most overbought first."
            rows={overboughtData.stocks}
          />
        ) : overboughtLoading ? (
          <div className="flex items-center gap-3 rounded-xl border border-rose-500/30 bg-slate-900/30 px-4 py-6 text-sm text-slate-400">
            <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-700 border-t-rose-400" />
            Scanning weekly RSI...
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3 rounded-xl border border-rose-500/30 bg-slate-900/30 px-4 py-6 text-sm text-slate-400">
            <span>{scanErrors.weeklyOverbought || "Could not load overbought data."}</span>
            <button
              type="button"
              className="rounded-md bg-rose-600 px-3 py-2 text-sm font-medium text-white hover:bg-rose-500"
              onClick={() => void runOverboughtFetch({ refresh: true })}
            >
              Retry
            </button>
          </div>
        )}
      </section>

      {/* ─── Weekly RSI Oversold Section ─── */}
      {oversoldData ? (
        <section className="mt-8">
          <div className="mb-4">
            <h2 className="text-lg font-semibold tracking-tight text-slate-100">
              Weekly RSI Oversold Stocks
            </h2>
            <p className="text-sm text-slate-400">
              {label} stocks where the 14-period weekly RSI is below{" "}
              <span className="font-medium text-emerald-300">{oversoldData.rsiThreshold}</span>{" "}
              — potential buying opportunities as selling pressure may be exhausted.
            </p>
          </div>
          <OversoldTable
            title="Weekly RSI Below 30"
            subtitle="Stocks with extreme weekly oversold conditions — sorted by most oversold first."
            rows={oversoldData.stocks}
          />
        </section>
      ) : oversoldLoading ? (
        <div className="mt-8 flex items-center gap-3 text-sm text-slate-400">
          <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-700 border-t-emerald-400" />
          Scanning weekly RSI...
        </div>
      ) : scanFailure("Weekly RSI Oversold Stocks", "weeklyOversold", () => runOversoldFetch({ refresh: true }))}

      {/* ─── Daily RSI Oversold Section ─── */}
      {dailyOversoldData ? (
        <section className="mt-8">
          <div className="mb-4">
            <h2 className="text-lg font-semibold tracking-tight text-slate-100">
              Daily RSI Oversold Stocks
            </h2>
            <p className="text-sm text-slate-400">
              {label} stocks where the 14-period daily RSI is below{" "}
              <span className="font-medium text-emerald-300">{dailyOversoldData.rsiThreshold}</span>{" "}
              — short-term oversold conditions.
            </p>
          </div>
          <OversoldTable
            title="Daily RSI Below 30"
            subtitle="Stocks with daily oversold conditions — sorted by most oversold first."
            rows={dailyOversoldData.stocks}
            initialSortKey="dailyRSI"
          />
        </section>
      ) : dailyOversoldLoading ? (
        <div className="mt-8 flex items-center gap-3 text-sm text-slate-400">
          <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-700 border-t-emerald-400" />
          Scanning daily RSI...
        </div>
      ) : scanFailure("Daily RSI Oversold Stocks", "dailyOversold", () => runDailyOversoldFetch({ refresh: true }))}

      {/* ─── Daily RSI Overbought Section ─── */}
      {dailyOverboughtData ? (
        <section className="mt-8">
          <div className="mb-4">
            <h2 className="text-lg font-semibold tracking-tight text-slate-100">
              Daily RSI Overbought Stocks
            </h2>
            <p className="text-sm text-slate-400">
              {label} stocks where the 14-period daily RSI is above{" "}
              <span className="font-medium text-rose-300">{dailyOverboughtData.rsiThreshold}</span>{" "}
              — short-term overbought conditions.
            </p>
          </div>
          <OverboughtTable
            title="Daily RSI Above 70"
            subtitle="Stocks with daily overbought conditions — sorted by most overbought first."
            rows={dailyOverboughtData.stocks}
            initialSortKey="dailyRSI"
          />
        </section>
      ) : dailyOverboughtLoading ? (
        <div className="mt-8 flex items-center gap-3 text-sm text-slate-400">
          <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-700 border-t-rose-400" />
          Scanning daily RSI...
        </div>
      ) : scanFailure("Daily RSI Overbought Stocks", "dailyOverbought", () => runDailyOverboughtFetch({ refresh: true }))}

      {data ? (
        <>
          <section id="movers" className="mt-8 grid scroll-mt-44 grid-cols-1 gap-4 sm:scroll-mt-28 lg:grid-cols-2">
            <MoversTable
              title="📈 Top Gainers"
              rows={data.gainers}
              variant="gainers"
              defaultSort={{ key: "pctChange", dir: "desc" }}
              subtitle={`Sorted by % change (${formatPct(data.gainers[0]?.pctChange ?? 0)} top).`}
            />
            <MoversTable
              title="📉 Top Losers"
              rows={data.losers}
              variant="losers"
              defaultSort={{ key: "pctChange", dir: "asc" }}
              subtitle={`Sorted by % change (${formatPct(data.losers[0]?.pctChange ?? 0)} bottom).`}
            />
          </section>

          <section id="heatmap" className="mt-8 grid scroll-mt-44 grid-cols-1 gap-4 sm:scroll-mt-28 lg:grid-cols-3">
            <div className="lg:col-span-2">
              <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-4">
                <div className="flex items-end justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-200">Top movers chart</h2>
                    <p className="text-xs text-slate-400">
                      Visualizes top {Math.min(10, data.gainers.length)} gainers and top{" "}
                      {Math.min(10, data.losers.length)} losers.
                    </p>
                  </div>
                </div>
                <div className="mt-3 h-80">
                  <MoversBarChart gainers={data.gainers.slice(0, 10)} losers={data.losers.slice(0, 10)} />
                </div>
              </div>
            </div>
            <div className="lg:col-span-1">
              <SectorSummary rows={data.sectorSummary} allStocks={allRows} />
            </div>
          </section>

          <section className="mt-8">
            <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-4">
              <div className="flex items-end justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-slate-200">{label} heatmap</h2>
                  <p className="text-xs text-slate-400">
                    Each square is a constituent colored by % change for the selected range.
                  </p>
                </div>
              </div>
              <div className="mt-4">
                <Heatmap rows={allRows} />
              </div>
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}
