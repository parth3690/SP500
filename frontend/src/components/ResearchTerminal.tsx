"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import dynamic from "next/dynamic";
import { ArrowLeft, ArrowRight, Download, Play, RefreshCw, Search } from "lucide-react";
import TerminalInfo from "./TerminalInfo";
import DecisionDetails, { money } from "./DecisionDetails";
import { pct, type Forecast, type Lineage } from "@/lib/evidence";
import { terminalRequest, type Fundamentals, type StudyParams, type TerminalContext, type TerminalStudy, type TerminalTicker } from "@/lib/terminal";
import { loadStockLists, type StockWatchlist } from "@/lib/watchlists";
import { fundMoney, type FundCatalog } from "@/lib/funds";
import { Rotation, Company, OptionsDesk, Workspace, InsiderReceipts, MacroContext, PublicActivity, CorporateActions } from "./TerminalModules";

const PriceChart = dynamic(() => import("./TerminalCharts").then(module => module.PriceChart), { ssr: false });
const IndicatorCharts = dynamic(() => import("./TerminalCharts").then(module => module.IndicatorCharts), { ssr: false });
const StudyCharts = dynamic(() => import("./TerminalCharts").then(module => module.StudyCharts), { ssr: false });
const PathsChart = dynamic(() => import("./TerminalCharts").then(module => module.PathsChart), { ssr: false });
const field = "min-w-0 rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-sky-400";
const button = "inline-flex items-center justify-center gap-2 rounded-md border border-slate-700 px-3 py-2 text-sm hover:bg-slate-800 disabled:opacity-40";
const tabs = [{ id: "market", label: "Market & Ranks" }, { id: "ticker", label: "Ticker" }, { id: "history", label: "History Lab" },
  { id: "options", label: "Options" }, { id: "disclosures", label: "Disclosures" }, { id: "workspace", label: "Workspace & Alerts" }, { id: "journal", label: "Journal & Health" }];
const when = (value: string) => new Date(value).toLocaleString();
const message = (error: unknown) => error instanceof Error ? error.message : "Research request failed";

function Receipt({ context }: { context: TerminalContext }) {
  return <details className="mt-3 text-xs text-slate-400"><summary className="cursor-pointer">Snapshot receipt and glossary</summary>
    <p className="mt-3 break-all">{context.snapshot?.source ?? "No source loaded"} · {context.snapshot?.id ?? "No data version"} · retrieved {context.snapshot ? when(context.snapshot.createdAt) : "never"}</p>
    <ul className="mt-2 space-y-1">{context.snapshot?.limitations.map(item => <li key={item}>{item}</li>)}</ul>
    <dl className="mt-4 grid gap-2 sm:grid-cols-[8rem_minmax(0,1fr)]">{Object.entries(context.glossary).map(([name, value]) => <div className="contents" key={name}><dt className="font-medium text-slate-300">{name}</dt><dd>{value}</dd></div>)}</dl>
  </details>;
}

function Market({ context, select }: { context: TerminalContext; select: (ticker: string) => void }) {
  const [search, setSearch] = useState("");
  const [sector, setSector] = useState("");
  const [page, setPage] = useState(0);
  const rows = context.ranks.filter(row => (!sector || row.sector === sector) && `${row.ticker} ${row.name}`.toLowerCase().includes(search.toLowerCase()));
  const receipt = `${context.snapshot?.source ?? "Unavailable"}; session ${context.snapshot?.asOf ?? "unknown"}; version ${context.snapshot?.id ?? "none"}`;
  return <>
    <section aria-labelledby="terminal-market-title" className="border-b border-slate-800 pb-5">
      <h2 id="terminal-market-title" className="text-lg font-semibold">Market context</h2>
      <TerminalInfo method={context.methods.market} receipt={receipt} />
      <div className="grid grid-cols-2 gap-5 sm:grid-cols-4">
        {[ ["SPY trend regime", context.regime.replaceAll("_", " ")], ["Trend participation", pct(context.trendParticipationPct, 1)],
          ["Evaluated / selected", `${context.evaluated} / ${context.requested}`], ["Live action", "NO TRADE"] ].map(([label, value]) =>
          <div key={label}><p className="text-xs text-slate-400">{label}</p><p className="mt-1 text-lg font-semibold capitalize">{value}</p></div>)}
      </div>
    </section>
    <section className="mt-6" aria-labelledby="terminal-ranks-title">
      <h2 id="terminal-ranks-title" className="text-lg font-semibold">Relative-strength ranks</h2>
      <TerminalInfo method={context.methods.ranks} receipt={receipt} />
      <div className="mb-4 flex flex-wrap gap-2">
        <input aria-label="Search terminal ranks" type="search" placeholder="Ticker or company" className={`${field} flex-1`} value={search} onChange={e => { setSearch(e.target.value); setPage(0); }} />
        <select aria-label="Terminal sector" className={field} value={sector} onChange={e => { setSector(e.target.value); setPage(0); }}>
          <option value="">All sectors</option>{context.sectors.map(row => <option key={row.sector}>{row.sector}</option>)}
        </select>
      </div>
      <div className="overflow-x-auto"><table className="w-full min-w-[680px] text-left text-sm">
        <thead className="border-b border-slate-700 text-xs text-slate-400"><tr>{["Rank", "Ticker / sector", "Daily close", "63-session excess / SPY", "Volatility", "Paper classification"].map(label => <th className="px-2 py-3 font-medium" key={label}>{label}</th>)}</tr></thead>
        <tbody className="divide-y divide-slate-800">{rows.slice(page * 30, page * 30 + 30).map(row => <tr key={row.ticker}>
          <td className="px-2 py-3 text-slate-400">{row.scopeRank ?? "N/A"}</td>
          <td className="px-2"><button className="font-mono font-semibold text-sky-300" onClick={() => select(row.ticker)}>{row.ticker}</button><span className="mt-1 block text-xs text-slate-500">{row.sector}</span></td>
          <td className="px-2 tabular-nums">{money(row.price)}</td><td className="px-2 tabular-nums">{pct(row.relativeStrengthPct)}</td><td className="px-2 tabular-nums">{pct(row.volatilityPct)}</td><td className="px-2 text-xs" title={row.reason}>{row.action}</td>
        </tr>)}</tbody></table></div>
      {!rows.length && <p role="status" className="py-6 text-sm text-slate-400">No evaluated names match this selection.</p>}
      <div className="mt-3 flex justify-end gap-3 text-xs text-slate-400"><button className={button} title="Previous rank page" aria-label="Previous rank page" disabled={!page} onClick={() => setPage(page - 1)}><ArrowLeft size={14} /></button>
        <span className="self-center">{rows.length} names · page {page + 1}</span><button className={button} title="Next rank page" aria-label="Next rank page" disabled={(page + 1) * 30 >= rows.length} onClick={() => setPage(page + 1)}><ArrowRight size={14} /></button></div>
      <div className="mt-5 divide-y divide-slate-800">{context.sectors.map(row => <details key={row.sector} className="py-3 text-sm"><summary className="cursor-pointer">{row.sector} · {row.evaluated}/{row.members.length} evaluated · mean excess {pct(row.meanExcessPct)}</summary>
        <div className="mt-3 flex flex-wrap gap-3">{row.members.map(ticker => <button key={ticker} className="font-mono text-sky-300" onClick={() => select(ticker)}>{ticker}</button>)}</div>
      </details>)}</div>
    </section>
    <Rotation context={context} select={select} /><MacroContext context={context} />
  </>;
}

function Ticker({ data, context, lookback, setLookback }: { data: TerminalTicker; context: TerminalContext; lookback: number; setLookback: (n: number) => void }) {
  const [fundamentals, setFundamentals] = useState(data.fundamentals);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const controller = useRef<AbortController>();
  useEffect(() => () => controller.current?.abort(), []);
  async function refresh() {
    controller.current?.abort(); const abort = new AbortController(); controller.current = abort;
    setBusy(true); setError("");
    try { const result = await terminalRequest<Fundamentals>(`/fundamentals/${data.ticker}`, abort.signal, {}); if (!abort.signal.aborted) setFundamentals(result); }
    catch (e) { if (!abort.signal.aborted) setError(message(e)); }
    finally { if (!abort.signal.aborted) setBusy(false); }
  }
  return <>
    <section aria-labelledby="terminal-ticker-title"><div className="flex flex-wrap items-center justify-between gap-3"><h2 id="terminal-ticker-title" className="text-lg font-semibold">{data.ticker} · {money(data.price)} <span className="text-xs font-normal text-slate-400">daily close {data.asOf}</span></h2>
      <select aria-label="Price chart history" className={field} value={lookback} onChange={e => setLookback(Number(e.target.value))}><option value={126}>6 months</option><option value={252}>1 year</option><option value={756}>3 years</option></select></div>
      <TerminalInfo method={context.methods.ticker} receipt={`${context.snapshot?.source}; ${data.asOf}; ${data.dataVersion}`} />
      {data.chart.length ? <PriceChart data={data.chart} rules={data.chartRules} /> : <p className="py-6 text-sm text-amber-200">No stored prices for this symbol.</p>}
      <div className="my-4 rounded-lg border border-slate-800 p-3" aria-label="200-week moving average tracker">
        <h3 className="text-sm font-semibold text-pink-300">200-week MA tracker</h3>
        <p className="mt-2 text-sm">{data.indicators?.weeklySma200 == null ? "Unavailable · requires 200 complete weekly closes." : <>Adjusted level <strong>{money(data.indicators.weeklySma200)}</strong> · adjusted price distance <strong>{pct(data.indicators.weeklySma200DistancePct ?? null)}</strong> · week completed {data.indicators.weeklySma200AsOf}</>}</p>
        <p className="mt-2 text-xs text-slate-400">Simple average of 200 completed exchange-week adjusted closes, updated after the last session of each week. The pink line follows the selected chart range; the full stored history supplies its warmup. Distance uses adjusted close, while the header shows raw close. Descriptive trend context, not a trade signal.</p>
      </div>
      <section className="my-4 rounded-lg border border-slate-800 p-3" aria-labelledby="chart-user-rules-title">
        <h3 id="chart-user-rules-title" className="text-sm font-semibold">Your buy / sell indicators</h3>
        <div className="mt-3 grid gap-4 sm:grid-cols-2">
          <div><p className="font-medium text-emerald-300">Buy · at or below 200-week MA</p><p className="mt-1 text-sm">Level {money(data.chartRules?.buyLevel ?? null)} · {data.chartRules?.buyMet == null ? "Unavailable — needs 200 complete weeks" : data.chartRules.buyMet ? "BUY condition met" : "Above buy level — wait"}</p></div>
          <div><p className="font-medium text-rose-300">Sell · at or above Fib 2.618</p><p className="mt-1 text-sm">Level {money(data.chartRules?.sellLevel ?? null)} · {data.chartRules?.sellMet == null ? "Unavailable — no rising swing in this period" : data.chartRules.sellMet ? "SELL condition met" : "Below sell level — wait"}</p></div>
        </div>
        <details className="mt-3 text-xs text-slate-400"><summary className="cursor-pointer">Info: Your chart rules</summary>
          <p className="mt-2">Automatic selected-period adjusted-close anchors: low {money(data.chartRules?.swingLow ?? null)} ({data.chartRules?.lowSession ?? "unavailable"}), then subsequent confirmed swing high {money(data.chartRules?.swingHigh ?? null)} ({data.chartRules?.highSession ?? "unavailable"}). Sell level = low + 2.618 × (high − low). The high requires three observed sessions on each side. Changing the chart period or a newly confirmed higher peak recalculates the anchors. The dashed line is the current reference level, not a past-known target or backtest.</p>
          <p className="mt-2">User-defined, unvalidated conditions for snapshot {data.dataVersion}, session {data.asOf}, status {data.status}; {data.chartRules?.version ?? "unavailable"}. Uses adjusted closes, not raw header quotes. Stale snapshots are historical readings. These conditions do not override NO TRADE gates or produce orders, calibrated probabilities, or net-of-cost forecasts.</p>
        </details>
      </section>
      {!!data.chart.length && <IndicatorCharts data={data.chart} />}
      <div className="mt-4" aria-labelledby="ticker-indicators-title">
        <h3 id="ticker-indicators-title" className="text-sm font-semibold">Liquidity, MACD & RSI</h3>
        <div className="mt-2 overflow-x-auto"><table className="w-full text-left text-sm">
          <thead className="text-xs text-slate-400"><tr>{["Indicator", "Latest value", "Definition"].map(label => <th key={label} className="px-3 py-2 font-medium">{label}</th>)}</tr></thead>
          <tbody className="divide-y divide-slate-800">
            <tr><th className="px-3 py-3 font-medium">Liquidity · 20-day dollar volume</th><td className="px-3 py-3 font-mono">{data.indicators?.liquidityDollarVolume20 == null ? "Unavailable" : fundMoney(data.indicators.liquidityDollarVolume20)}</td><td className="px-3 py-3 text-slate-400">Mean daily raw close × shares traded; ticker liquidity proxy.</td></tr>
            <tr><th className="px-3 py-3 font-medium">MACD (12, 26, 9)</th><td className="px-3 py-3 font-mono">{data.indicators?.macd == null ? "Unavailable" : data.indicators.macd.toFixed(3)}<span className="block text-xs text-slate-400">Signal {data.indicators?.signal?.toFixed(3) ?? "Unavailable"} · histogram {data.indicators?.histogram?.toFixed(3) ?? "Unavailable"}</span></td><td className="px-3 py-3 text-slate-400">EMA12 − EMA26; signal = EMA9 of MACD.</td></tr>
            <tr><th className="px-3 py-3 font-medium">RSI (14)</th><td className="px-3 py-3 font-mono">{data.indicators?.rsi?.toFixed(2) ?? "Unavailable"}</td><td className="px-3 py-3 text-slate-400">Wilder RSI, 0–100; conventional reference levels 30 / 70.</td></tr>
          </tbody>
        </table></div>
        <p className="mt-2 break-all text-xs text-slate-500">Session {data.indicators?.asOf ?? "unavailable"} · {data.status} · data {data.dataVersion} · {data.indicators?.version ?? "indicator data unavailable"}. MACD and RSI use adjusted closes. Descriptive only; liquidity excludes spreads and market depth.</p>
      </div>
      {data.decision && <div className="mt-5"><DecisionDetails row={data.decision} /></div>}
    </section>
    <section className="mt-8 border-t border-slate-800 pt-5" aria-labelledby="terminal-fundamentals-title">
      <div className="flex items-center justify-between gap-3"><h2 id="terminal-fundamentals-title" className="text-lg font-semibold">Current fundamentals</h2>
        <button onClick={() => void refresh()} disabled={busy} className={button} title="Fetch current fundamentals" aria-label="Fetch current fundamentals"><RefreshCw size={16} className={busy ? "animate-spin" : ""} /></button></div>
      <TerminalInfo method={context.methods.fundamentals} receipt={fundamentals ? `Retrieved ${fundamentals.createdAt}; version ${fundamentals.id}; source publication time unknown` : "Not loaded"} />
      {error && <p role="alert" className="my-3 text-sm text-amber-200">{error}</p>}
      {busy && <p role="status" className="py-3 text-sm text-sky-300">Fetching provider fundamentals...</p>}
      {fundamentals ? <><p className="mb-3 text-xs text-slate-400">{fundamentals.stale ? "Stale retrieval" : "Retrieved"} {when(fundamentals.createdAt)} · display-only · publication time unknown</p>
        <div className="grid grid-cols-2 gap-5 sm:grid-cols-5">{Object.entries(fundamentals.fields).map(([name, item]) => <div key={name}><p className="text-xs text-slate-400">{{ trailingPE: "Trailing P/E", forwardPE: "Forward P/E", priceToSales: "P/S", marketCap: "Market cap", beta: "Provider beta" }[name]}</p>
          <p className="mt-1 text-lg font-medium">{item.value == null ? "Unavailable" : name === "marketCap" ? fundMoney(item.value) : item.value.toFixed(2)}</p><p className="mt-1 text-xs text-slate-500">{item.source}</p></div>)}</div></> : <p className="py-4 text-sm text-slate-400">No fundamental snapshot stored for {data.ticker}.</p>}
    </section>
    <Company context={context} ticker={data.ticker} /><CorporateActions ticker={data.ticker} context={context} /><PublicActivity ticker={data.ticker} context={context} />
  </>;
}

function HistoryLab({ context, ticker }: { context: TerminalContext; ticker: string }) {
  const [horizon, setHorizon] = useState(21);
  const [rule, setRule] = useState("rsi_oversold");
  const [threshold, setThreshold] = useState(30);
  const [cost, setCost] = useState(25);
  const [windowSize, setWindowSize] = useState(5);
  const [gap, setGap] = useState(5);
  const [mode, setMode] = useState("rules");
  const [target, setTarget] = useState(ticker);
  const [excluded, setExcluded] = useState("");
  const [parity, setParity] = useState("all");
  const [grouping, setGrouping] = useState("month");
  const [study, setStudy] = useState<TerminalStudy | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [lineage, setLineage] = useState<Lineage | null>(null);
  const [visible, setVisible] = useState(15);
  const controller = useRef<AbortController>();
  useEffect(() => () => controller.current?.abort(), []);
  const definition = context.rules.find(item => item.id === rule);
  const params: StudyParams = { dataVersion: context.snapshot?.id ?? "", ticker, horizon, rule, threshold, costBps: cost,
    window: windowSize, minGap: gap, targetTicker: target, mode, excludedYears: Array.from(new Set(excluded.split(/[\s,]+/).filter(Boolean).map(Number))).sort((a,b)=>a-b), parity, grouping };
  const changed = !!study && Object.entries(params).some(([key, value]) => JSON.stringify(study.params[key as keyof StudyParams]) !== JSON.stringify(value));
  async function run() {
    controller.current?.abort(); const abort = new AbortController(); controller.current = abort;
    setBusy(true); setError(""); setLineage(null);
    try { const result = await terminalRequest<TerminalStudy>("/studies", abort.signal, params); if (!abort.signal.aborted) { setStudy(result); setVisible(15); } }
    catch (e) { if (!abort.signal.aborted) setError(message(e)); }
    finally { if (!abort.signal.aborted) setBusy(false); }
  }
  async function showLineage() {
    if (!study) return;
    try { const result = await terminalRequest<Lineage>(`/lineage/${study.id}`, controller.current?.signal, undefined, "/api/v1/evidence"); setLineage(result); }
    catch (e) { setError(message(e)); }
  }
  function download() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(study, null, 2)], { type: "application/json" }));
    const anchor = document.createElement("a"); anchor.href = url; anchor.download = `alpha-study-${study?.id}.json`; anchor.click(); URL.revokeObjectURL(url);
  }
  return <>
    <h2 className="text-lg font-semibold">History Lab · {ticker}</h2>
    <TerminalInfo method={context.methods.distribution} receipt={`${context.snapshot?.source}; data ${context.snapshot?.id}; holdout starts ${context.holdoutStart}`} />
    <form onSubmit={e => { e.preventDefault(); void run(); }} className="my-5 flex flex-wrap items-end gap-3">
      <label className="text-xs text-slate-400">Study mode<select aria-label="Study mode" className={`${field} mt-1 block`} value={mode} onChange={e => { setMode(e.target.value); if (e.target.value === "patterns") setWindowSize(20); }}><option value="rules">Setup rule / cross asset</option><option value="patterns">Matched paths (Fractals)</option></select></label>
      {mode === "rules" && <label className="min-w-0 text-xs text-slate-400">Rule<select aria-label="Historical rule" className={`${field} mt-1 block max-w-full`} value={rule} onChange={e => { const spec = context.rules.find(item => item.id === e.target.value)!; setRule(spec.id); setThreshold(spec.threshold); setWindowSize(spec.window); }}>
        {context.rules.map(spec => <option key={spec.id} value={spec.id}>{spec.title}</option>)}</select></label>}
      {mode === "rules" && definition?.parameters.includes("threshold") && <label className="text-xs text-slate-400">Threshold<input aria-label="Rule threshold" type="number" min={0.01} max={1000} step={0.01} required className={`${field} mt-1 block w-24`} value={threshold} onChange={e => setThreshold(Number(e.target.value))} /></label>}
      {(mode === "patterns" || definition?.parameters.includes("window")) && <label className="text-xs text-slate-400">Window (sessions)<input aria-label="Rule window" type="number" min={2} max={252} required className={`${field} mt-1 block w-28`} value={windowSize} onChange={e => setWindowSize(Number(e.target.value))} /></label>}
      <label className="text-xs text-slate-400">Minimum gap<input aria-label="Minimum event gap" type="number" min={1} max={504} required className={`${field} mt-1 block w-24`} value={gap} onChange={e => setGap(Number(e.target.value))} /></label>
      <label className="text-xs text-slate-400">Outcome ticker<input aria-label="Cross asset target" required pattern="[A-Z][A-Z0-9-]{0,9}" className={`${field} mt-1 block w-24`} value={target} onChange={e => setTarget(e.target.value.toUpperCase())} /></label>
      <label className="text-xs text-slate-400">Forward sessions<select aria-label="Study horizon" className={`${field} mt-1 block`} value={horizon} onChange={e => setHorizon(Number(e.target.value))}>{[5, 21, 63].map(value => <option key={value} value={value}>{value} sessions</option>)}</select></label>
      <label className="text-xs text-slate-400">Round-trip cost (bps)<input aria-label="Study cost basis points" type="number" min={0} max={500} step={1} required className={`${field} mt-1 block w-32`} value={cost} onChange={e => setCost(Number(e.target.value))} /></label>
      <button type="submit" className={`${button} text-sky-300`} disabled={busy || !context.snapshot}><Play size={15} />Run study</button>
      <div className="flex basis-full flex-wrap gap-3"><label className="text-xs text-slate-400">Exclude years<input aria-label="Exclude study years" pattern="[0-9, ]*" className={`${field} mt-1 block w-40`} value={excluded} onChange={e => setExcluded(e.target.value)} placeholder="2020, 2022" /></label>
        <label className="text-xs text-slate-400">Calendar years<select aria-label="Study year parity" value={parity} onChange={e => setParity(e.target.value)} className={`${field} mt-1 block`}><option value="all">All years</option><option value="odd">Odd years</option><option value="even">Even years</option></select></label>
        <label className="text-xs text-slate-400">Seasonal grouping<select aria-label="Seasonality grouping" value={grouping} onChange={e => setGrouping(e.target.value)} className={`${field} mt-1 block`}><option value="month">Calendar month</option><option value="half_month">Half-month</option></select></label></div>
    </form>
    {definition && mode === "rules" && <TerminalInfo method={{...context.methods.analogues, title: definition.title, formula: definition.formula, interpretation: definition.example,
      version: definition.version, inputs: `${definition.fields.join(", ")}; window=${windowSize} sessions; threshold=${threshold}; policy=${definition.mode}; target=${target}`,
      limitations: [definition.limitations], validation: definition.validation}} receipt={`Pinned ${context.snapshot?.id}; source ${ticker}; actual parameters above`} />}
    {mode === "patterns" && <TerminalInfo method={context.methods.patterns} receipt={`Query and all candidates end before ${context.holdoutStart}`} />}
    <p className="text-xs text-slate-400">Reserved holdout: {context.holdoutStart} onward, excluded. Historical recalculation, not an original forecast.</p>
    {busy && <p role="status" className="my-4 text-sm text-sky-300">Computing and storing research...</p>}
    {error && <p role="alert" className="my-4 text-sm text-amber-200">{error}</p>}
    {changed && <p role="status" className="my-4 text-sm text-amber-200">Parameters changed. Results below still use the saved {study?.params.horizon}-session, {study?.params.costBps}-bps study.</p>}
    {study && <>
      <div className="my-5 flex flex-wrap items-center justify-between gap-3 border-y border-slate-800 py-3 text-xs text-slate-400">
        <span>{study.rangeStart} to {study.rangeEnd} · {study.params.horizon} sessions · {study.params.costBps} bps</span>
        <div className="flex gap-2"><button type="button" className={button} onClick={() => void showLineage()}>Lineage</button><button type="button" className={button} onClick={download} title="Export stored study JSON" aria-label="Export stored study JSON"><Download size={15} /></button></div>
      </div>
      <StudyCharts study={study} />
      <section className="mt-7 border-t border-slate-800 pt-5" aria-labelledby="analogue-title"><h3 id="analogue-title" className="text-base font-semibold">Rule evidence · {study.params.rule.replaceAll("_", " ")}</h3>
        <TerminalInfo method={context.methods.analogues} receipt={`Study ${study.id}; ${study.params.version}; threshold ${study.params.threshold}`} />
        <div className="grid grid-cols-2 gap-5 sm:grid-cols-4">{[["Completed events", String(study.conditional.samples)], ["Mean net return", pct(study.conditional.netMeanPct)],
          ["Net excess / SPY", pct(study.conditional.netExcessPct)], ["Versus unconditional mean", pct(study.upliftPct)]].map(([label, value]) => <div key={label}><p className="text-xs text-slate-400">{label}</p><p className="mt-1 text-lg font-medium">{value}</p></div>)}</div>
        <p className="my-4 text-xs text-slate-400">{study.rawEvents} raw events · {study.overlapRemoved} overlapping events removed · {study.pending} not settled before cutoff · {study.skipped} incomplete paths. Effective independent sample size: unknown.</p>
        <div className="overflow-x-auto"><table className="w-full min-w-[560px] text-left text-sm"><thead className="text-xs text-slate-400"><tr>{["Signal", "Next-open entry", "Exit", "Gross", "Net", "Net excess"].map(label => <th key={label} className="p-2 font-medium">{label}</th>)}</tr></thead>
          <tbody className="divide-y divide-slate-800">{study.periods.slice(-visible).reverse().map(row => <tr key={row.signalSession}>{[row.signalSession, row.entrySession, row.exitSession, pct(row.grossPct), pct(row.netPct), pct(row.netExcessPct)].map((value, i) => <td key={i} className="p-2 text-xs tabular-nums">{value}</td>)}</tr>)}</tbody></table></div>
        {!study.periods.length && <p role="status" className="py-4 text-sm text-slate-400">No complete non-overlapping events for this rule. No edge inferred.</p>}
        {study.periods.length > visible && <button className={`${button} mt-3`} onClick={() => setVisible(visible + 30)}>More occurrences</button>}
      </section>
      <section className="mt-7 border-t border-slate-800 pt-5" aria-labelledby="seasonality-title"><h3 id="seasonality-title" className="text-base font-semibold">Complete-month seasonality</h3>
        <TerminalInfo method={context.methods.seasonality} receipt={`Same stored study ${study.id}; ending ${study.rangeEnd}`} />
        <div className="grid grid-cols-3 gap-4 sm:grid-cols-6">{study.seasonality.map(row => <div key={`${row.month}:${row.half}`} className="border-b border-slate-800 py-3"><p className="text-xs text-slate-400">{["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][row.month - 1]}{row.half ? ` H${row.half}` : ""}</p><p className="mt-1 text-sm tabular-nums">Mean {pct(row.netMeanPct)}</p><p className="mt-1 text-xs text-slate-400">Median {pct(row.netMedianPct)}</p><p className="mt-1 text-xs text-slate-500">{row.samples} periods</p></div>)}</div>
      </section>
      <section className="mt-7 border-t border-slate-800 pt-5"><h3 className="font-semibold">Matched continuations & annual paths</h3><TerminalInfo method={context.methods.patterns} receipt={`${study.id}; historical only; target ${study.params.targetTicker}`} />
        {study.matches && <p className="my-3 text-xs text-slate-400">Query {study.matches.queryStart} to {study.matches.queryEnd}; {study.matches.candidateCount ?? 0} candidates. {study.matches.reason}</p>}
        {!!study.matchedPaths.length && <PathsChart paths={study.matchedPaths.map(row => ({ name: row.signalSession, values: row.values }))} label="Matched gross historical continuations" />}
        {!!study.historicalYears.length && <PathsChart paths={study.historicalYears.map(row => ({ name: String(row.year), values: row.path }))} label="Complete-year historical paths" />}
        <p className="text-xs text-slate-400">{study.targetMissingSessions} unmatched target sessions. {study.uncertainty}</p>
      </section>
      <section className="mt-7 border-t border-slate-800 pt-5"><h3 className="font-semibold">Quant rule feed · before holdout</h3><TerminalInfo method={context.methods.analogues} receipt={`All 43 default definitions; ending ${study.quant.asOf}; not live signals`} />
        <div className="max-h-72 overflow-auto"><table className="w-full text-left text-xs"><tbody>{study.quant.rows.map(row => <tr key={`${row.session}:${row.rule}`} className="border-b border-slate-800"><td className="whitespace-nowrap p-2">{row.session}</td><td className="p-2">{row.title}</td></tr>)}</tbody></table></div>
      </section>
      <ul className="mt-5 space-y-1 text-xs text-slate-400">{study.limitations.map(item => <li key={item}>{item}</li>)}</ul>
      {lineage && <section className="mt-5 break-all text-xs" aria-label="Study lineage"><h3 className="font-medium">Stored lineage</h3>{lineage.edges.map(edge => <p key={edge.id} className="mt-2 text-slate-400">{edge.from_type} {edge.from_id} → {edge.relation} → {edge.to_type} {edge.to_id}</p>)}</section>}
    </>}
  </>;
}

function Disclosures({ context }: { context: TerminalContext }) {
  const [catalog, setCatalog] = useState<FundCatalog | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { const abort = new AbortController(); terminalRequest<FundCatalog>("", abort.signal, undefined, "/api/funds").then(setCatalog).catch(e => { if (!abort.signal.aborted) setError(message(e)); }); return () => abort.abort(); }, []);
  return <section><h2 className="text-lg font-semibold">Institutional disclosures</h2><TerminalInfo method={context.methods.disclosures} receipt="Shared fund filing store; each manager link opens its own report dates and source receipt." />
    <p className="my-4 text-sm text-amber-200">On-demand SEC / FMP insider collection is available below. Licensed off-exchange block tape remains unavailable. No buying or selling direction is inferred.</p>
    {error && <p role="alert" className="text-sm text-amber-200">{error}</p>}
    <ul className="grid gap-x-6 divide-y divide-slate-800 md:grid-cols-2">{catalog?.funds.map(fund => <li key={fund.cik} className="py-3"><Link href={`/research/funds?cik=${fund.cik}`} prefetch={false} className="flex items-center justify-between gap-3 text-sm text-sky-300"><span>{fund.name}<span className="mt-1 block text-xs text-slate-500">{fund.filings[0]?.reportDate ?? "Not loaded"}</span></span><span className="text-xs text-slate-300">{fundMoney(fund.summary?.reportedValue)} <ArrowRight size={14} className="ml-2 inline" /></span></Link></li>)}</ul>
    <InsiderReceipts context={context} />
  </section>;
}

function Journal({ context, ticker }: { context: TerminalContext; ticker: string }) {
  const [journal, setJournal] = useState<{ total: number; rows: Forecast[] } | null>(null);
  const [selected, setSelected] = useState("");
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [revision, setRevision] = useState(0);
  const controller = useRef<AbortController>();
  useEffect(() => {
    const abort = new AbortController(); controller.current = abort;
    terminalRequest<{ total: number; rows: Forecast[] }>(`/journal?ticker=${ticker}&limit=100`, abort.signal, undefined, "/api/v1/evidence")
      .then(result => { if (!abort.signal.aborted) { setJournal(result); setSelected(result.rows[0]?.id ?? ""); } }).catch(e => { if (!abort.signal.aborted) setError(message(e)); });
    return () => abort.abort();
  }, [ticker, revision]);
  async function save() {
    setSaving(true); setError(""); const signal = controller.current?.signal;
    try { await terminalRequest("/journal", signal, { forecastId: selected, note, decision: "watch" }, "/api/v1/evidence"); if (!signal?.aborted) { setNote(""); setRevision(revision + 1); } }
    catch (e) { if (!signal?.aborted) setError(message(e)); }
    finally { if (!signal?.aborted) setSaving(false); }
  }
  return <>
    <section><h2 className="text-lg font-semibold">Model & data health</h2><TerminalInfo method={context.methods.health} receipt={`Snapshot ${context.snapshot?.id ?? "none"}; policy ${context.modelHealth.modelVersion}; policy-wide forward outcomes`} />
      <div className="grid grid-cols-2 gap-5 sm:grid-cols-4">{[["Data status", context.status], ["Recorded forecasts", String(context.modelHealth.forecastCount)], ["Scored", String(context.modelHealth.scoredCount)], ["Promoted models", String(context.modelHealth.promotedModels)]].map(([label, value]) => <div key={label}><p className="text-xs text-slate-400">{label}</p><p className="mt-1 text-lg font-medium">{value}</p></div>)}</div>
      <p className="my-4 text-xs text-slate-400">{context.modelHealth.note}</p>
      <div className="overflow-x-auto"><table className="w-full min-w-[500px] text-left text-xs"><thead><tr>{["Horizon", "Scored", "Thinned blocks", "Net excess"].map(label => <th className="p-2 font-medium text-slate-400" key={label}>{label}</th>)}</tr></thead><tbody>{context.modelHealth.horizons.map(row => <tr className="border-t border-slate-800" key={row.horizonDays}><td className="p-2">{row.horizonDays} sessions</td><td className="p-2">{row.scored}</td><td className="p-2">{row.independentBlocks}</td><td className="p-2">{pct(row.netExcessPct)}</td></tr>)}</tbody></table></div>
      <details className="mt-4 text-sm text-slate-400"><summary className="cursor-pointer">Selected data quality ({context.quality.length} symbols)</summary><ul className="mt-3 max-h-64 space-y-2 overflow-y-auto text-xs">{context.quality.map(row => <li key={row.ticker}><strong>{row.ticker}</strong> · {row.status} · {row.asOf ?? "no data"} {row.issues.join("; ")}</li>)}</ul></details>
    </section>
    <section className="mt-8 border-t border-slate-800 pt-5"><h2 className="text-lg font-semibold">{ticker} forward journal</h2><TerminalInfo method={context.methods.journal} receipt="Existing immutable forecast ledger; newest 100 records for the selected ticker." />
      {error && <p role="alert" className="my-3 text-sm text-amber-200">{error}</p>}
      {journal && !journal.rows.length && <p className="py-4 text-sm text-slate-400">No recorded forecasts for {ticker}. Historical studies are not backfilled forecasts.</p>}
      {!!journal?.rows.length && <><p className="my-3 text-xs text-slate-400">Showing {journal.rows.length} of {journal.total} records.</p>
        <form onSubmit={e => { e.preventDefault(); void save(); }} className="flex flex-wrap gap-3"><select aria-label="Journal forecast" className={`${field} max-w-full`} value={selected} onChange={e => setSelected(e.target.value)}>{journal.rows.map(row => <option key={row.id} value={row.id}>{row.asOf} · {row.horizonDays} sessions · {row.action}</option>)}</select>
          <input aria-label="Terminal journal note" required maxLength={2000} className={`${field} min-w-[180px] flex-1`} value={note} onChange={e => setNote(e.target.value)} placeholder="Research note" /><button disabled={saving || !note.trim()} className={button}>Add note</button></form>
        <ul className="mt-5 divide-y divide-slate-800">{journal.rows.slice(0, 20).map(row => <li className="py-3 text-sm" key={row.id}><p>{row.asOf} · {row.horizonDays} sessions · {row.outcome ? `Net excess ${pct(row.outcome.netExcessPct)}` : "Pending outcome"}</p>{row.notes.map(item => <p key={item.id} className="mt-2 text-xs text-sky-200">{item.note}</p>)}</li>)}</ul></>}
      <Link href="/?view=journal" className="mt-4 inline-flex items-center gap-2 text-sm text-sky-300">Full portfolio & journal <ArrowRight size={14} /></Link>
    </section>
  </>;
}

export default function ResearchTerminal() {
  const router = useRouter(); const params = useSearchParams();
  const tab = tabs.some(item => item.id === params.get("tab")) ? params.get("tab")! : "market";
  const ticker = (params.get("ticker") || "AAPL").toUpperCase().replaceAll(".", "-");
  const [draft, setDraft] = useState(ticker);
  const [lists, setLists] = useState<StockWatchlist[]>([]);
  const [scope, setScope] = useState(params.get("scope") || "active");
  const [version, setVersion] = useState(params.get("dataVersion") || "");
  const [context, setContext] = useState<TerminalContext | null>(null);
  const [data, setData] = useState<TerminalTicker | null>(null);
  const [tickerLoading, setTickerLoading] = useState(false);
  const [lookback, setLookback] = useState(252);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [job, setJob] = useState("");
  const [revision, setRevision] = useState(0);
  const refreshController = useRef<AbortController>();
  const selectedList = lists.find(list => list.id === scope);
  const selection = scope === "active" ? undefined : selectedList?.tickers.join(",") ?? "";
  const query = useMemo(() => { const q = new URLSearchParams(); if (version) q.set("dataVersion", version); if (selection !== undefined) q.set("tickers", selection); return q.toString(); }, [version, selection]);
  const href = (view: string, symbol = ticker) => `/terminal?${new URLSearchParams({ tab: view, ticker: symbol, scope, ...(version ? {dataVersion:version} : {}) })}`;
  const navigate = (view: string, symbol = ticker) => router.push(href(view,symbol), { scroll: false });
  useEffect(() => { const a = new AbortController(); setLists(loadStockLists()); terminalRequest<{revision:number;lists:StockWatchlist[]}>("/workspace",a.signal).then(r=>{if(!a.signal.aborted && r.revision>0)setLists(r.lists);}).catch(()=>{}); return () => {a.abort();refreshController.current?.abort();}; }, []);
  useEffect(() => { setScope(params.get("scope") || "active"); setVersion(params.get("dataVersion") || ""); }, [params]);
  useEffect(() => { setDraft(ticker); }, [ticker]);
  useEffect(() => {
    const abort = new AbortController(); setLoading(true); setError(""); setContext(null); setData(null);
    terminalRequest<TerminalContext>(query ? `?${query}` : "", abort.signal).then(result => { if (!abort.signal.aborted) setContext(result); })
      .catch(e => { if (!abort.signal.aborted) setError(message(e)); }).finally(() => { if (!abort.signal.aborted) setLoading(false); });
    return () => abort.abort();
  }, [query, revision]);
  useEffect(() => {
    const abort = new AbortController(); setData(null); setTickerLoading(false); setError("");
    if (context?.snapshot && ["ticker", "options"].includes(tab)) {
      setTickerLoading(true);
      terminalRequest<TerminalTicker>(`/ticker/${encodeURIComponent(ticker)}?dataVersion=${context.snapshot.id}&lookback=${lookback}`, abort.signal)
        .then(result => { if (!abort.signal.aborted) setData(result); }).catch(e => { if (!abort.signal.aborted) setError(message(e)); })
        .finally(() => { if (!abort.signal.aborted) setTickerLoading(false); });
    }
    return () => abort.abort();
  }, [context?.snapshot?.id, ticker, lookback, tab]);

  async function refresh(onlyTicker = false) {
    refreshController.current?.abort(); const abort = new AbortController(); refreshController.current = abort;
    setRefreshing(true); setError(""); setJob("Queued");
    try {
      const result = await terminalRequest<{ id: string }>("/commands", abort.signal,
        onlyTicker ? { command: "refresh", tickers: [ticker] } : selectedList ? { command: "refresh", tickers: selectedList.tickers } : { command: "refresh", useActiveUniverse: true }, "/api/v1/evidence");
      for (let attempt = 0; attempt < 300 && !abort.signal.aborted; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 2000));
        if (abort.signal.aborted) break;
        const status = await terminalRequest<TerminalContext>("", abort.signal);
        const running = status.jobs.find(item => item.id === result.id);
        if (!running) continue;
        setJob(running.detail);
        if (running.status === "failed") throw new Error(running.detail);
        if (running.status === "completed") { if (onlyTicker) setScope("active"); setVersion(""); const q=new URLSearchParams(params);q.delete("dataVersion");if(onlyTicker)q.set("scope","active");router.replace(`/terminal?${q}`,{scroll:false});setRevision(n => n + 1); return; }
      }
      if (!abort.signal.aborted) throw new Error("The job is still running. Check Data Health for progress.");
    } catch (e) { if (!abort.signal.aborted) setError(message(e)); }
    finally { if (!abort.signal.aborted) { setRefreshing(false); setJob(""); } }
  }
  return <main className="mx-auto max-w-[1500px] px-4 py-6">
    <div className="flex flex-wrap items-center justify-between gap-4"><div><h1 className="text-2xl font-semibold">Research Terminal</h1><p className="mt-1 text-xs text-slate-400">Daily evidence · independent Alpha methods · research only</p></div>
      <form className="flex min-w-0 gap-2" onSubmit={e => { e.preventDefault(); if (/^[A-Z][A-Z0-9.-]{0,9}$/i.test(draft)) navigate("ticker", draft.toUpperCase()); }}>
        <input aria-label="Terminal ticker" placeholder="Ticker" value={draft} onChange={e => setDraft(e.target.value)} maxLength={10} className={`${field} w-36`} />
        <button className={button} type="submit" title="Research ticker" aria-label="Research ticker"><Search size={16} /></button>
      </form>
    </div>
    <div className="mt-5 flex flex-wrap items-end gap-3 border-y border-slate-800 py-4">
      <label className="min-w-0 text-xs text-slate-400">Universe<select aria-label="Terminal universe" className={`${field} mt-1 block max-w-full`} value={scope} disabled={refreshing} onChange={e => {setScope(e.target.value); const q=new URLSearchParams(params);q.set("scope",e.target.value);router.replace(`/terminal?${q}`,{scroll:false});}}><option value="active">Active stored universe</option>{lists.map(list => <option value={list.id} key={list.id}>{list.name} ({list.tickers.length})</option>)}</select></label>
      <label className="min-w-0 text-xs text-slate-400">Snapshot<select aria-label="Terminal snapshot" className={`${field} mt-1 block max-w-full`} value={version} onChange={e => {setVersion(e.target.value);const q=new URLSearchParams(params);if(e.target.value)q.set("dataVersion",e.target.value);else q.delete("dataVersion");router.replace(`/terminal?${q}`,{scroll:false});}} disabled={refreshing}><option value="">Latest stored</option>{context?.snapshots.map(row => <option key={row.id} value={row.id}>{row.asOf} · {row.id.slice(0, 8)}</option>)}</select></label>
      <span className="py-2 text-xs text-slate-500">1D · SPY benchmark · no intraday feed</span>
      <button className={`${button} ml-auto text-sky-300`} title="Refresh selected universe through the shared evidence pipeline" aria-label="Refresh terminal data" disabled={refreshing || (!!selectedList && !selectedList.tickers.length)} onClick={() => void refresh()}><RefreshCw size={16} className={refreshing ? "animate-spin" : ""} />Refresh data</button>
    </div>
    {error && <div role="alert" className="my-4 border-l-2 border-amber-400 p-3 text-sm text-amber-200">{error}<button className="ml-3 underline" onClick={() => setRevision(n => n + 1)}>Retry stored data</button></div>}
    {(loading || refreshing) && <p role="status" className="my-4 text-sm text-sky-300">{refreshing ? job : "Loading stored evidence..."}</p>}
    {context && <><div className="my-4 flex flex-wrap gap-x-5 gap-y-2 text-xs text-slate-400"><span className={context.status === "ready" ? "text-emerald-300" : "text-amber-300"}>{context.status.toUpperCase()}</span><span>Snapshot: {context.snapshot?.asOf ?? "none"}</span><span>Expected session: {context.expectedSession}</span><span>{context.evaluated}/{context.requested} evaluated</span><span className="text-amber-200">Live: NO TRADE</span></div>
      <Receipt context={context} />
      {!!context.missing.length && <p className="mt-3 text-sm text-amber-200">Missing from snapshot: {context.missing.join(", ")}</p>}
      {!["market", "disclosures"].includes(tab) && !context.universe.includes(ticker) && <div className="mt-3 flex flex-wrap items-center gap-3 text-sm text-amber-200"><span>{ticker} is outside the selected universe.</span><button className={button} disabled={refreshing || !/^[A-Z][A-Z0-9-]{0,9}$/.test(ticker)} onClick={() => void refresh(true)}>Load {ticker} + SPY</button></div>}
      {!context.snapshot && <p className="my-5 text-sm text-slate-300">No evidence snapshot is stored. A selected custom list limits the refresh; otherwise the shared pipeline loads the active universe or current S&P 500.</p>}
    </>}
    <nav aria-label="Terminal sections" className="my-6 flex flex-wrap gap-x-5 gap-y-3 border-b border-slate-800 text-sm">{tabs.map(item => <Link key={item.id} href={href(item.id)} scroll={false} prefetch={false} aria-current={tab === item.id ? "page" : undefined} className={`border-b-2 pb-3 ${tab === item.id ? "border-sky-400 text-sky-300" : "border-transparent text-slate-400"}`}>{item.label}</Link>)}</nav>
    {context && <div key={`${context.snapshot?.id}:${scope}:${ticker}`}>
      {tab === "market" && <Market context={context} select={symbol => navigate("ticker", symbol)} />}
      {tab === "ticker" && (data ? <Ticker key={`${data.ticker}:${data.dataVersion}:${lookback}`} data={data} context={context} lookback={lookback} setLookback={setLookback} /> : <><p role="status" className="text-sm text-slate-400">{tickerLoading ? "Loading ticker evidence..." : "Ticker price evidence unavailable. Load a valid symbol in the stored snapshot; independent dated company sources remain available below."}</p>{!tickerLoading&&<><Company key={`company:${ticker}`} context={context} ticker={ticker}/><CorporateActions key={`actions:${ticker}`} context={context} ticker={ticker}/><PublicActivity key={`activity:${ticker}`} context={context} ticker={ticker}/></>}</>)}
      {tab === "history" && <HistoryLab context={context} ticker={ticker} />}
      {tab === "options" && <OptionsDesk context={context} ticker={ticker} realizedVol={data?.options.realizedVolatilityPct} />}
      {tab === "disclosures" && <Disclosures context={context} />}
      {tab === "workspace" && <Workspace context={context} onLists={setLists} />}
      {tab === "journal" && <Journal context={context} ticker={ticker} />}
    </div>}
  </main>;
}
