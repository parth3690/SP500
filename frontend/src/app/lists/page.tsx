"use client";

import { Suspense, useEffect, useState } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Check, ListPlus, Pencil, Plus, Trash2, X } from "lucide-react";
import { loadStockLists, saveStockLists, STOCK_LISTS_KEY, MAX_STOCK_LIST_SIZE, type StockWatchlist } from "@/lib/watchlists";

const Dashboard = dynamic(() => import("@/components/Dashboard"), { ssr: false });
const AlphaCandidates = dynamic(() => import("@/components/AlphaCandidates"), { ssr: false });
const WatchlistAlerts = dynamic(() => import("@/components/WatchlistAlerts"), { ssr: false });
const EvidenceWorkspace = dynamic(() => import("@/components/EvidenceWorkspace"), { ssr: false });
const tabs = [{ id: "overview", label: "Overview" }, { id: "rankings", label: "Alpha Rankings" },
  { id: "alerts", label: "Alerts" }, { id: "journal", label: "All Journal" }];
const input = "min-w-0 rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-sm";
const icon = "inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-md border border-slate-700 hover:bg-slate-800 disabled:opacity-40";

function CustomLists() {
  const router = useRouter();
  const params = useSearchParams();
  const [lists, setLists] = useState<StockWatchlist[]>([]);
  const [ready, setReady] = useState(false);
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState("");
  const [newName, setNewName] = useState("");
  const [symbols, setSymbols] = useState("");
  const [error, setError] = useState("");
  const tab = tabs.some(item => item.id === params.get("tab")) ? params.get("tab")! : "overview";
  const selected = lists.find(list => list.id === params.get("list")) || lists[0];
  const selectedId = selected?.id || "";
  const contentKey = `${selectedId}:${selected?.tickers.join(",")}`;
  const href = (nextTab: string, id = selectedId) => `/lists?${new URLSearchParams({ tab: nextTab, list: id })}`;

  useEffect(() => {
    const sync = () => { setLists(loadStockLists()); setReady(true); };
    const storage = (event: StorageEvent) => { if (event.key === STOCK_LISTS_KEY) sync(); };
    sync();
    window.addEventListener("storage", storage);
    return () => window.removeEventListener("storage", storage);
  }, []);
  useEffect(() => { setName(selected?.name || ""); setSymbols(""); }, [selectedId, selected?.name]);

  function persist(next: StockWatchlist[]) {
    try { saveStockLists(next); setLists(next); setError(""); return true; }
    catch { setError("Browser storage is unavailable. Your changes have not been saved."); return false; }
  }
  function createList() {
    if (!newName.trim()) return;
    const list = { id: crypto.randomUUID(), name: newName.trim().slice(0, 80), tickers: [] };
    if (persist([...lists, list])) { router.push(href("overview", list.id)); setNewName(""); setEditing(true); }
  }
  function updateList(patch: Partial<StockWatchlist>) {
    return persist(lists.map(list => list.id === selectedId ? { ...list, ...patch } : list));
  }
  function addSymbols() {
    if (!selected) return;
    const incoming = symbols.toUpperCase().split(/[\s,;]+/).filter(Boolean);
    if (!incoming.length) return;
    const invalid = incoming.filter(ticker => !/^[A-Z0-9][A-Z0-9.-]{0,19}$/.test(ticker));
    if (invalid.length) { setError(`Invalid ticker: ${invalid.join(", ")}`); return; }
    const tickers = [...new Set([...selected.tickers, ...incoming])];
    if (tickers.length > MAX_STOCK_LIST_SIZE) { setError(`A watchlist supports up to ${MAX_STOCK_LIST_SIZE} stocks. No tickers were added.`); return; }
    if (updateList({ tickers })) setSymbols("");
  }

  return <main>
    <section className="mx-auto max-w-[1600px] px-4 pt-6 sm:px-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <h1 className="text-2xl font-semibold">Custom Lists</h1>
        <span className="text-xs text-slate-400">{lists.length} lists · Saved in this browser</span>
      </header>
      <div className="mt-5 grid grid-cols-[minmax(0,1fr)_2.5rem] items-end gap-3 sm:flex sm:flex-wrap">
        <label className="min-w-0 flex-1 text-xs text-slate-400 sm:max-w-sm">Watchlist
          <select aria-label="Watchlist" className={`${input} mt-1 w-full`} value={selectedId} disabled={!ready}
            onChange={event => { router.push(href(tab, event.target.value)); setError(""); }}>
            {lists.map(list => <option key={list.id} value={list.id}>{list.name} ({list.tickers.length})</option>)}
          </select>
        </label>
        <button className={icon} title="Edit watchlist" aria-label="Edit watchlist" aria-expanded={editing} onClick={() => setEditing(!editing)}><Pencil size={17} /></button>
        <form className="col-span-2 flex min-w-0 gap-2" onSubmit={event => { event.preventDefault(); createList(); }}>
          <input aria-label="New list name" placeholder="New list name" className={`${input} w-full sm:w-44`} value={newName} maxLength={80} onChange={event => setNewName(event.target.value)} />
          <button className={icon} title="Create watchlist" aria-label="Create watchlist" disabled={!ready || !newName.trim()}><ListPlus size={18} /></button>
        </form>
      </div>
      {error && <p role="alert" className="mt-3 break-words text-sm text-rose-300">{error}</p>}
      {editing && selected && <div className="mt-4 space-y-4 border-y border-slate-800 py-4">
        <div className="grid gap-4 md:grid-cols-[auto_minmax(0,1fr)]">
          <form className="flex min-w-0 gap-2" onSubmit={event => { event.preventDefault(); if (name.trim()) updateList({ name: name.trim() }); }}>
            <input aria-label="List name" className={`${input} w-44`} value={name} maxLength={80} onChange={event => setName(event.target.value)} />
            <button className={icon} title="Save list name" aria-label="Save list name" disabled={!name.trim()}><Check size={17} /></button>
            <button type="button" className={`${icon} text-rose-300`} title="Delete watchlist" aria-label="Delete watchlist" disabled={lists.length < 2} onClick={() => {
              if (!window.confirm(`Delete "${selected.name}"?`)) return;
              const next = lists.filter(list => list.id !== selectedId);
              if (persist(next)) router.push(href(tab, next[0].id));
            }}><Trash2 size={17} /></button>
          </form>
          <form className="flex min-w-0 flex-1 gap-2" onSubmit={event => { event.preventDefault(); addSymbols(); }}>
            <input aria-label="Add tickers" placeholder="AAPL, MSFT, NVDA" className={`${input} w-full font-mono uppercase`} value={symbols} onChange={event => setSymbols(event.target.value)} />
            <button className={icon} title="Add tickers" aria-label="Add tickers" disabled={!symbols.trim()}><Plus size={17} /></button>
          </form>
        </div>
        <div className="flex max-h-48 flex-wrap items-center gap-2 overflow-auto">
          <span className="mr-2 text-xs text-slate-400">{selected.tickers.length} / {MAX_STOCK_LIST_SIZE}</span>
          {selected.tickers.map(ticker => <span key={ticker} className="inline-flex items-center gap-1 rounded border border-slate-700 pl-2 font-mono text-xs">
            <Link href={`/research/${encodeURIComponent(ticker)}`} className="text-sky-300">{ticker}</Link>
            <button title={`Remove ${ticker}`} aria-label={`Remove ${ticker}`} className="p-2 hover:text-rose-300" onClick={() => updateList({ tickers: selected.tickers.filter(value => value !== ticker) })}><X size={12} /></button>
          </span>)}
        </div>
      </div>}
      <nav aria-label="List views" className="mt-5 flex flex-wrap gap-x-6 border-b border-slate-800 text-sm">
        {tabs.map(item => <Link key={item.id} href={href(item.id)} prefetch={false} aria-current={tab === item.id ? "page" : undefined}
          className={`border-b-2 py-3 ${tab === item.id ? "border-sky-400 text-sky-300" : "border-transparent text-slate-400 hover:text-white"}`}>{item.label}</Link>)}
      </nav>
    </section>
    {(tab === "overview" || tab === "rankings") && <p className="mx-auto max-w-[1600px] border-b border-amber-800/50 px-4 py-2 text-xs text-amber-200">
      Research scores, targets and option ideas are unvalidated heuristics, not trade approvals.
    </p>}
    {!ready ? <p role="status" className="p-6 text-sm text-slate-400">Loading watchlists...</p>
      : tab === "journal" ? <EvidenceWorkspace view="journal" />
      : !selected?.tickers.length ? <p role="status" className="mx-auto max-w-[1600px] px-6 py-10 text-sm text-slate-400">This watchlist has no stocks.</p>
      : tab === "rankings" ? <AlphaCandidates key={contentKey} stockList={selected} />
      : tab === "alerts" ? <WatchlistAlerts key={contentKey} stockList={selected} />
      : <Dashboard key={contentKey} market="custom" tickers={selected.tickers} name={selected.name} />}
  </main>;
}

export default function ListsPage() {
  return <Suspense fallback={<p className="p-6">Loading watchlists...</p>}><CustomLists /></Suspense>;
}
