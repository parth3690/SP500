"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, ChevronDown, RefreshCw, Search } from "lucide-react";
import { fetchConstituents } from "@/lib/api";
import type { Constituent } from "@/lib/types";
import ResearchTabs from "@/components/ResearchTabs";

export default function ResearchSearchPage() {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [stocks, setStocks] = useState<Constituent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [visible, setVisible] = useState(30);
  const [market, setMarket] = useState<"sp500" | "nasdaq100">("sp500");
  const marketLabel = market === "sp500" ? "S&P 500" : "Nasdaq-100";
  const ticker = query.trim().toUpperCase();
  const validTicker = /^[A-Z0-9][A-Z0-9.-]{0,19}$/.test(ticker);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    setStocks([]);
    fetchConstituents(controller.signal, { market }).then(result => { if (!controller.signal.aborted) setStocks(result); }).catch(e => {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Directory unavailable");
    }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [attempt, market]);

  const matches = useMemo(() => stocks.filter(stock =>
    stock.ticker.toUpperCase().includes(ticker) || stock.companyName.toUpperCase().includes(ticker)
  ).sort((a, b) => a.ticker.localeCompare(b.ticker)), [stocks, ticker]);

  return (
    <main className="mx-auto max-w-5xl px-4 py-8">
      <ResearchTabs active="stocks" />
      <h1 className="text-2xl font-semibold">Stock Research</h1>
      <form className="mt-6 flex items-end gap-2" onSubmit={event => {
        event.preventDefault();
        if (validTicker) router.push(`/research/${encodeURIComponent(ticker)}`);
      }}>
        <div className="min-w-0 flex-1">
          <label htmlFor="research-search" className="mb-2 block text-sm text-slate-300">Ticker or company</label>
          <div className="relative">
            <Search aria-hidden="true" size={18} className="absolute left-3 top-3 text-slate-500" />
            <input id="research-search" type="search" autoComplete="off" spellCheck={false}
              placeholder="AAPL, MSFT, or company name" value={query}
              onChange={e => { setQuery(e.target.value); setVisible(30); }}
              className="w-full rounded-md border border-slate-700 bg-slate-900 py-2.5 pl-10 pr-3 text-sm outline-none focus:border-sky-400" />
          </div>
        </div>
        <button type="submit" disabled={!validTicker}
          className="inline-flex shrink-0 items-center gap-2 rounded-md bg-sky-400 px-3 py-2.5 text-sm font-semibold text-slate-950 hover:bg-sky-300 disabled:cursor-not-allowed disabled:opacity-40">
          Analyze <ArrowRight size={16} aria-hidden="true" />
        </button>
      </form>

      <section className="mt-8" aria-labelledby="directory-title">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-700 pb-3">
          <h2 id="directory-title" className="text-sm font-semibold">{marketLabel} directory</h2>
          <select aria-label="Stock directory" className="rounded-md border border-slate-700 bg-slate-900 px-2 py-2 text-sm" value={market}
            onChange={event => { setMarket(event.target.value as typeof market); setVisible(30); }}>
            <option value="sp500">S&P 500</option><option value="nasdaq100">Nasdaq-100</option>
          </select>
          {!loading && !error && <span className="text-xs text-slate-400">{matches.length} stocks</span>}
        </div>
        {loading ? <p role="status" className="py-6 text-sm text-slate-400">Loading constituents...</p> : error ? (
          <div role="alert" className="flex items-start justify-between gap-3 py-6 text-sm text-amber-200">
            <p className="min-w-0 break-words">Stock directory unavailable: {error}. Ticker research remains available.</p>
            <button type="button" onClick={() => setAttempt(value => value + 1)} title="Retry stock directory" aria-label="Retry stock directory"
              className="shrink-0 rounded-md border border-slate-700 p-2 hover:bg-slate-800"><RefreshCw size={16} /></button>
          </div>
        ) : matches.length === 0 ? (
          <p role="status" className="py-6 text-sm text-slate-400">No matching {marketLabel} constituents.</p>
        ) : (
          <ul className="divide-y divide-slate-800">
            {matches.slice(0, visible).map(stock => (
              <li key={stock.ticker}>
                <Link href={`/research/${encodeURIComponent(stock.ticker)}`} prefetch={false}
                  aria-label={`Research ${stock.ticker}: ${stock.companyName}`}
                  className="grid grid-cols-[5rem_minmax(0,1fr)_1rem] items-center gap-3 py-3 hover:bg-slate-900 sm:grid-cols-[6rem_minmax(0,1fr)_12rem_1rem]">
                  <span className="font-mono text-sm font-semibold text-sky-300">{stock.ticker}</span>
                  <span className="min-w-0 break-words text-sm text-slate-200">{stock.companyName}
                    <span className="mt-1 block text-xs text-slate-500 sm:hidden">{stock.sector}</span>
                  </span>
                  <span className="hidden text-xs text-slate-400 sm:block">{stock.sector}</span>
                  <ArrowRight size={16} aria-hidden="true" className="text-slate-500" />
                </Link>
              </li>
            ))}
          </ul>
        )}
        {!loading && !error && matches.length > visible && (
          <button type="button" onClick={() => setVisible(value => value + 30)}
            className="mt-4 inline-flex items-center gap-2 text-sm text-sky-300 hover:text-sky-200">
            <ChevronDown size={16} aria-hidden="true" /> Show more
          </button>
        )}
      </section>
    </main>
  );
}
