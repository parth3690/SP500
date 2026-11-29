"use client";
import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { apiBaseUrl } from "@/lib/api";

type Result = { asOf: string; source: string; candidates: { ticker: string; name: string; price: number; changePct: number; volume: number; score: number }[]; meta: { totalFetched: number; qualified: number } };
export default function LegacyMoveFinder() {
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const controller = useRef<AbortController>();
  useEffect(() => () => controller.current?.abort(), []);
  async function scan() {
    controller.current?.abort(); const abort = new AbortController(); controller.current = abort;
    setBusy(true); setError(""); setResult(null);
    try {
      const response = await fetch(`${apiBaseUrl()}/api/move-finder?limit=25`, { signal: abort.signal, cache: "no-store" });
      const body = await response.json();
      if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Move finder unavailable.");
      if (!abort.signal.aborted) setResult(body);
    } catch (e) { if (!abort.signal.aborted) setError(e instanceof Error ? e.message : "Move finder unavailable."); }
    finally { if (!abort.signal.aborted) setBusy(false); }
  }
  return <section id="move-finder" className="mt-8 rounded-lg border border-slate-800 p-4" aria-labelledby="move-finder-title">
    <h2 id="move-finder-title" className="text-lg font-semibold">Explosive Move Finder</h2>
    <p className="mt-2 text-sm text-slate-400">Existing backend workflow, newly exposed here. Requires FMP biggest-gainers and quote endpoint access. Runs only when requested.</p>
    <details className="my-3 text-xs text-slate-400"><summary className="cursor-pointer">Info: Move Finder</summary>
      <p className="mt-2">Purpose: inspect large current gainers. Method: existing percentage-change, volume, moving-average and range heuristic. Defaults: at least 15% change, 200,000 shares, $1–$150; at most 25 displayed. Source: FMP. Timestamp is retrieval time, not guaranteed real-time market data. Validation: unvalidated score; no calibrated probability or net-of-cost forecast. No trade approval is implied by a runner/watch label.</p>
    </details>
    <button className="rounded-md border border-slate-700 px-3 py-2 text-sm hover:bg-slate-800 disabled:opacity-40" onClick={() => void scan()} disabled={busy}>{busy ? "Scanning…" : "Run move finder"}</button>
    {busy && <p role="status" className="mt-3 text-sm">Loading provider gainers and quotes…</p>}
    {error && <p role="alert" className="mt-3 text-sm text-amber-200">{error}</p>}
    {result && <><p className="mt-3 text-xs text-slate-400">{result.source} · retrieved {result.asOf} · {result.meta.totalFetched} fetched · {result.meta.qualified} qualified</p>
      {result.candidates.length ? <div className="mt-3 overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr>{["Ticker", "Price", "Change", "Volume", "Heuristic score"].map(label => <th key={label} className="p-2">{label}</th>)}</tr></thead><tbody>{result.candidates.map(row => <tr key={row.ticker} className="border-t border-slate-800"><td className="p-2"><Link href={`/research/${encodeURIComponent(row.ticker)}`} className="text-sky-300">{row.ticker}</Link></td><td className="p-2">{row.price}</td><td className="p-2">{row.changePct}%</td><td className="p-2">{row.volume.toLocaleString()}</td><td className="p-2">{row.score}</td></tr>)}</tbody></table></div> : <p className="mt-3 text-sm text-slate-400">No qualifying candidates in this provider response. This does not prove that no market opportunities exist.</p>}</>}
  </section>;
}
