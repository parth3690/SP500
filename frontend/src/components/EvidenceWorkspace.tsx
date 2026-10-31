"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import DecisionDetails, { decisionColor, money } from "@/components/DecisionDetails";
import { useEvidenceSync } from "@/lib/useEvidenceSync";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  Database,
  FlaskConical,
  GitBranch,
  LoaderCircle,
  RefreshCw,
  Save,
  Search,
  X,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  evidenceRequest,
  pct,
  type Evidence,
  type EvidenceView,
  type Forecast,
  type Lineage,
  type Trial,
  type Observation,
} from "@/lib/evidence";

const inputClass =
  "min-w-0 rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none";
const buttonClass =
  "inline-flex min-h-10 items-center justify-center gap-2 rounded-md border border-slate-700 px-3 py-2 text-sm text-slate-100 hover:bg-slate-800 disabled:cursor-wait disabled:opacity-50";
const titles: Record<EvidenceView, string> = {
  today: "Today",
  journal: "Portfolio & Journal",
  models: "Model Health",
  data: "Data Health",
};

function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="border-y border-slate-800 py-12 text-center text-sm text-slate-400">
      {children}
    </div>
  );
}

function Stat({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div className="min-w-0 border-l border-slate-700 pl-4">
      <div className="text-xs text-slate-400">{label}</div>
      <div className="mt-1 break-words text-xl font-semibold">{children}</div>
    </div>
  );
}

export default function EvidenceWorkspace({ view }: { view: EvidenceView }) {
  const [data, setData] = useState<Evidence | null>(null);
  const loadRequest = useRef(0);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [scope, setScope] = useState("sp500");
  const [symbols, setSymbols] = useState("");
  const [search, setSearch] = useState("");
  const [actionFilter, setActionFilter] = useState("all");
  const [setup, setSetup] = useState<Observation | null>(null);
  const [page, setPage] = useState(0);
  const [issuesOnly, setIssuesOnly] = useState(true);
  const [journal, setJournal] = useState<{ rows: Forecast[]; total: number }>({
    rows: [],
    total: 0,
  });
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<Forecast | null>(null);
  const [note, setNote] = useState("");
  const [decision, setDecision] = useState("watch");
  const [lineage, setLineage] = useState<Lineage | null>(null);
  const [trial, setTrial] = useState<Trial | null>(null);
  const [topK, setTopK] = useState(10);
  const [costs, setCosts] = useState({
    spreadBps: 10,
    slippageBps: 10,
    feesBps: 5,
  });

  const load = useCallback(async () => {
    const id = ++loadRequest.current;
    try {
      const result = await evidenceRequest<Evidence>();
      if (id === loadRequest.current) {
        setData(result);
        setError("");
      }
    } catch (e) {
      if (id === loadRequest.current) setError(
        e instanceof Error ? e.message : "Unable to load stored evidence",
      );
    }
  }, []);
  const sync = useEvidenceSync(load);
  const loadJournal = useCallback(async () => {
    try {
      setJournal(await evidenceRequest(`/journal?offset=${offset}&limit=50`));
    } catch (e) {
      setError(String(e));
    }
  }, [offset]);
  useEffect(() => {
    void load();
    return () => { loadRequest.current += 1; };
  }, [load]);
  useEffect(() => {
    if (view === "journal") void loadJournal();
  }, [view, loadJournal, data?.modelHealth.scoredCount]);
  const activeJob = data?.jobs.find(
    (j) => j.status === "queued" || j.status === "running",
  );
  useEffect(() => {
    if (activeJob) sync.check();
  }, [activeJob?.id, sync.check]);

  async function run(command: string) {
    setPending(true);
    setError("");
    try {
      const tickers =
        command !== "repair-data" && scope === "custom" ? symbols.split(/[\s,;]+/).filter(Boolean) : [];
      if (command === "refresh" && scope === "custom" && !tickers.length)
        throw new Error("Enter at least one ticker for a custom universe");
      if (tickers.length > 100)
        throw new Error("A custom universe supports up to 100 tickers");
      await evidenceRequest("/commands", { command, tickers, topK, ...costs });
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }

  async function inspect(id: string) {
    try {
      setLineage(await evidenceRequest(`/lineage/${id}`));
    } catch (e) {
      setError(String(e));
    }
  }
  async function openTrial(id: string) {
    try {
      setTrial(await evidenceRequest(`/trials/${id}`));
    } catch (e) {
      setError(String(e));
    }
  }
  async function reviewSetup(ticker: string) {
    setPending(true);
    try {
      const result = await evidenceRequest<{ observation: Observation | null }>(`/ticker/${encodeURIComponent(ticker)}`);
      if (!result.observation) throw new Error("This setup is no longer in the active snapshot. Reload results.");
      setSetup(result.observation);
    } catch (e) {
      setError(String(e));
    } finally {
      setPending(false);
    }
  }
  async function saveNote() {
    if (!selected) return;
    setPending(true);
    try {
      await evidenceRequest("/journal", {
        forecastId: selected.id,
        note,
        decision,
      });
      setSelected(null);
      setNote("");
      await loadJournal();
    } catch (e) {
      setError(String(e));
    } finally {
      setPending(false);
    }
  }
  const busy = pending || Boolean(activeJob) || sync.busy;
  const snapshot = data?.dataHealth.snapshot;
  const filtered =
    data?.today.filter((r) =>
      `${r.ticker} ${r.name} ${r.sector}`
        .toLowerCase()
        .includes(search.toLowerCase()) && (actionFilter === "all" || r.action === actionFilter),
    ) ?? [];
  useEffect(() => {
    setPage(0);
  }, [search, actionFilter, snapshot?.id]);

  return (
    <section className="mx-auto max-w-[1600px] px-4 py-6 sm:px-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="text-xs font-medium uppercase tracking-wide text-cyan-300">
            S&P 500 Analyzer / Evidence
          </div>
          <h1 className="mt-2 text-2xl font-semibold">{titles[view]}</h1>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span>
            {snapshot ? `Prices: ${snapshot.asOf}` : "No stored prices"}
          </span>
          <button
            onClick={() => void sync.refresh()}
            disabled={busy}
            className={buttonClass}
            title="Refresh market data and decisions"
            aria-label="Refresh market data and decisions"
          >
            <RefreshCw size={16} />
          </button>
        </div>
      </header>
      {(error || sync.error) && (
        <div
          role="alert"
          className="my-4 border-l-2 border-rose-500 bg-rose-950/20 p-3 text-sm text-rose-200"
        >
          {error || sync.error}
        </div>
      )}
      {(activeJob || sync.state?.status === "running") && (
        <div
          role="status"
          className="my-4 flex items-center gap-3 border-l-2 border-cyan-400 bg-cyan-950/20 p-3 text-sm"
        >
          <LoaderCircle className="shrink-0 animate-spin" size={16} />
          {sync.state?.status === "running" ? sync.state.detail : activeJob?.detail}
        </div>
      )}
      {sync.state?.status === "cooldown" && (
        <p role="status" className="my-4 border-l-2 border-amber-400 pl-3 text-sm text-amber-200">{sync.state.detail}</p>
      )}
      {data?.jobs[0]?.status === "failed" && !activeJob && (
        <div
          role="alert"
          className="mt-4 border-l-2 border-rose-400 p-3 text-sm text-rose-200"
        >
          Last job failed: {data.jobs[0].detail}
        </div>
      )}
      {!data ? (
        <Empty>
          {error
            ? "The evidence service is unavailable."
            : "Loading stored evidence..."}
        </Empty>
      ) : (
        <>
          {view === "today" && (
            <>
              <div className="my-6 flex flex-col items-start gap-4 border-y border-slate-700 py-5 sm:flex-row sm:items-center sm:gap-5">
                <div className="flex items-center gap-3 text-emerald-300">
                  <Activity size={22} />
                  <strong className="text-lg">{data.dataHealth.status === "stale" ? sync.busy ? "Updating market data" : "Prices need refresh" : `${data.decisions.counts["LONG SETUP"]} long setups`}</strong>
                </div>
                <div className="min-w-0 text-sm text-slate-300 sm:flex-1">
                  SPY regime: {data.decisions.regime.replaceAll("_", " ")}. Paper research only.<br />
                  <span className="text-slate-400">Live approval withheld: {data.reasons[0].toLowerCase()}.</span>
                </div>
                <span className="text-xs uppercase text-slate-400">
                  {data.decisions.version}
                </span>
              </div>
              <div className="mb-6 grid grid-cols-2 gap-5 md:grid-cols-4">
                <Stat label="Ready data">
                  {snapshot ? pct(snapshot.coveragePct, 1) : "Unavailable"}
                </Stat>
                <Stat label="Watch / wait">
                  {data.decisions.counts.WATCH + data.decisions.counts.WAIT}
                </Stat>
                <Stat label="Avoid">
                  {data.decisions.counts.AVOID}
                </Stat>
                <Stat label="Data blocked">
                  {data.decisions.counts["DATA BLOCKED"]}
                </Stat>
              </div>
              {data.dataHealth.status === "stale" && (
                <p className="mb-4 text-sm text-amber-300">
                  Stored prices are stale. Expected completed session:{" "}
                  {data.dataHealth.expectedSession}. New observations are
                  blocked until updated prices pass data-quality checks.
                </p>
              )}
              <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-base font-semibold">
                  Ranked setups{" "}
                  <span className="font-normal text-slate-400">
                    / risk-adjusted strength
                  </span>
                </h2>
                <div className="flex flex-wrap items-center gap-2">
                <button disabled={busy || !snapshot} className={buttonClass} onClick={() => void run("analyze")}>
                  <Activity size={16} /> {data.dataHealth.status === "stale" ? "Refresh & evaluate" : "Evaluate setups"}
                </button>
                <select aria-label="Decision filter" value={actionFilter} onChange={(e) => setActionFilter(e.target.value)} className={inputClass}>
                  <option value="all">All decisions</option>
                  {["LONG SETUP", "WATCH", "WAIT", "AVOID", "DATA BLOCKED"].map((a) => <option key={a} value={a}>{a}</option>)}
                </select>
                <label className="flex items-center gap-2">
                  <Search size={16} className="text-slate-400" />
                  <input
                    aria-label="Filter observations"
                    placeholder="Ticker, company or sector"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    className={inputClass}
                  />
                </label>
                </div>
              </div>
              {!filtered.length ? (
                <Empty>
                  {snapshot
                    ? data.decisions.status === "not_evaluated" ? "Stored snapshot has no assessment for this policy. Evaluate setups to begin." : "No stocks match the current decision and search filters."
                    : "No market snapshot yet. Open Data Health to load a universe."}
                </Empty>
              ) : (
                <div className="overflow-x-auto">
                  <table className="evidence-table">
                    <thead>
                      <tr>
                        <th>Rank</th>
                        <th>Stock</th>
                        <th>Close</th>
                        <th>63-session excess / SPY</th>
                        <th>Historical excess / 21 sessions</th>
                        <th>Decision</th>
                        <th>Entry / stop / target 2</th>
                        <th>Assessment</th>
                        <th>Source</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filtered.slice(page * 50, (page + 1) * 50).map((r) => (
                        <tr key={r.ticker}>
                          <td className="text-slate-500">{r.rank}</td>
                          <td>
                            <Link
                              className="font-semibold text-cyan-300 hover:underline"
                              href={`/research/${r.ticker}`}
                            >
                              {r.ticker}
                            </Link>
                            <div
                              className="max-w-56 truncate text-xs text-slate-400"
                              title={r.name}
                            >
                              {r.name}
                            </div>
                          </td>
                          <td>{money(r.price)}</td>
                          <td>{pct(r.relativeStrengthPct)}</td>
                          <td>
                            {pct(r.history?.netExcessPct)}
                            <div className="text-xs text-slate-500">{r.history ? `${r.history.samples} periods / ${r.history.status}` : "No diagnostic"}</div>
                            {r.history && <div className="text-xs text-slate-500">Net of costs vs SPY</div>}
                          </td>
                          <td className="max-w-64 whitespace-normal">
                            <strong className={`text-xs ${decisionColor(r.action)}`}>{r.action}</strong>
                            <div className="mt-1 text-xs text-slate-400">{r.reason}</div>
                          </td>
                          <td className="text-xs">
                            {r.plan ? <><div>{money(r.plan.entryLow)} to {money(r.plan.entryHigh)}</div><div className="mt-1 text-slate-400">{money(r.plan.stop)} / {money(r.plan.target2)}</div></> : "Not applicable"}
                          </td>
                          <td><button disabled={pending} className={buttonClass} title={`Review ${r.ticker} decision`} aria-label={`Review ${r.ticker} decision`} onClick={() => void reviewSetup(r.ticker)}><ArrowRight size={16} /></button></td>
                          <td>
                            <button
                              className={buttonClass}
                              title={`Data lineage for ${r.ticker}`}
                              aria-label={`Data lineage for ${r.ticker}`}
                              onClick={() => void inspect(r.decisionId)}
                            >
                              <GitBranch size={16} />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {filtered.length > 50 && (
                <div className="mt-4 flex items-center justify-between gap-3">
                  <button
                    className={buttonClass}
                    disabled={page === 0}
                    onClick={() => setPage(page - 1)}
                  >
                    Previous
                  </button>
                  <span className="text-xs text-slate-400">
                    {page * 50 + 1}-{Math.min((page + 1) * 50, filtered.length)}{" "}
                    of {filtered.length}
                  </span>
                  <button
                    className={buttonClass}
                    disabled={(page + 1) * 50 >= filtered.length}
                    onClick={() => setPage(page + 1)}
                  >
                    Next
                  </button>
                </div>
              )}
            </>
          )}

          {view === "data" && (
            <>
              <form
                className="my-6 flex flex-wrap items-end gap-3 border-y border-slate-800 py-5"
                onSubmit={(e) => {
                  e.preventDefault();
                  void run("refresh");
                }}
              >
                <label className="grid gap-1 text-xs text-slate-400">
                  Universe
                  <select
                    className={inputClass}
                    value={scope}
                    onChange={(e) => setScope(e.target.value)}
                  >
                    <option value="sp500">Current S&P 500</option>
                    <option value="custom">Custom, up to 100 stocks</option>
                  </select>
                </label>
                {scope === "custom" && (
                  <label className="grid min-w-0 flex-1 gap-1 text-xs text-slate-400">
                    Tickers
                    <input
                      className={inputClass}
                      placeholder="AAPL, MSFT, NVDA"
                      value={symbols}
                      onChange={(e) => setSymbols(e.target.value)}
                    />
                  </label>
                )}
                <button disabled={busy} className={buttonClass}>
                  <Database size={16} />
                  Refresh data
                </button>
                <button
                  type="button"
                  disabled={busy || !snapshot}
                  className={buttonClass}
                  onClick={() => void run("audit")}
                >
                  <Activity size={16} />
                  Audit data
                </button>
                <button type="button" disabled={busy || !snapshot || snapshot.asOf !== data.dataHealth.expectedSession} className={buttonClass} onClick={() => void run("repair-data")} aria-label="Repair failed price histories"><RefreshCw size={16}/>Repair failed histories (max 60)</button>
              </form>
              <details className="mb-5 border-l-2 border-slate-700 pl-3 text-xs text-slate-400"><summary className="cursor-pointer text-sky-300">Info: Targeted source repair</summary><p className="mt-3">Purpose: repair failed daily histories in the active stored universe. The backend retries public Yahoo history for at most 60 failed symbols, then tries paired raw/dividend-adjusted FMP series where needed. It replaces a whole series only when every existing session, OHLCV, adjustment and history-length check passes. Example: a valid replacement for one missing session can clear that gate; a newly listed stock still cannot gain invented pre-listing history.</p><p className="mt-2">Scope and originals are preserved. New fetch work stops at a ten-minute deadline; bounded in-flight requests can finish afterward. Another repair job has a ten-minute cooldown. Provider denial/rate limits back off without bypass. Each attempted ticker has dated source versions, prior/candidate quality and an adoption receipt. Source repairs are not forecasts, model validation or trade approval. Refresh stale prices before repairing.</p></details>
              {!!data.dataHealth.repairReceipts?.length&&<details className="mb-5 text-xs text-slate-400"><summary className="cursor-pointer text-sky-300">Dated repair receipts ({data.dataHealth.repairReceipts.length})</summary><div className="mt-3 max-h-96 overflow-auto"><table className="evidence-table"><thead><tr><th>Ticker</th><th>Original flags</th><th>Public / FMP checks</th><th>Source captures</th><th>Outcome</th></tr></thead><tbody>{data.dataHealth.repairReceipts.map(r=><tr key={r.id}><td>{r.ticker}</td><td>{r.classification.join(", ")}</td><td>{r.checks.map((c,i)=><p key={i}>{c.provider}: {c.quality?`${c.quality.status}; as of ${c.quality.asOf??"unknown"}; ${c.quality.rows} rows; ${c.quality.issues.join("; ")}`:c.reason}</p>)}</td><td>{r.sources.map(s=><p key={s.id}><a className="text-cyan-300 underline" href={s.sourceUrl} target="_blank" rel="noreferrer">{s.provider} source</a> · {new Date(s.createdAt).toLocaleString()} · {s.status}{s.reason?` · ${s.reason}`:""}</p>)}</td><td>{r.adopted?"Whole series adopted; all quality checks passed":r.reason}</td></tr>)}</tbody></table></div></details>}
              <div className="mb-6 grid grid-cols-2 gap-5 md:grid-cols-4">
                <Stat label="Data status">{data.dataHealth.status}</Stat>
                <Stat label="Ready / requested">
                  {snapshot
                    ? `${snapshot.ready} / ${snapshot.requested}`
                    : "Unavailable"}
                </Stat>
                <Stat label="Stored bars">
                  {snapshot?.barCount.toLocaleString() ?? 0}
                </Stat>
                <Stat label="Expected session">
                  {data.dataHealth.expectedSession}
                </Stat>
              </div>
              {snapshot && (
                <div className="mb-6 border-l-2 border-amber-500 pl-4 text-sm text-slate-400">
                  <div className="mb-2 text-slate-200">{snapshot.source}</div>
                  <ul className="list-inside list-disc space-y-1">
                    {snapshot.limitations.map((l) => (
                      <li key={l}>{l}</li>
                    ))}
                  </ul>
                  <button
                    className={`${buttonClass} mt-3`}
                    onClick={() => void inspect(snapshot.id)}
                  >
                    <GitBranch size={16} />
                    Snapshot lineage
                  </button>
                </div>
              )}
              <label className="my-4 flex items-center gap-2 text-sm text-slate-300">
                <input type="checkbox" checked={issuesOnly} onChange={(e) => setIssuesOnly(e.target.checked)} />
                Only symbols needing attention
              </label>
              {!snapshot ? (
                <Empty>
                  No stored data. Last-good snapshots will remain available
                  after a failed fetch.
                </Empty>
              ) : issuesOnly && snapshot.ready === snapshot.requested ? (
                <Empty>No symbols need attention in this snapshot.</Empty>
              ) : (
                <div className="overflow-x-auto">
                  <table className="evidence-table">
                    <thead>
                      <tr>
                        <th>Symbol</th>
                        <th>Status</th>
                        <th>Last session</th>
                        <th>Bars</th>
                        <th>Quality findings</th>
                      </tr>
                    </thead>
                    <tbody>
                      {snapshot.symbols
                        .filter((s) => !issuesOnly || s.status !== "ready")
                        .map((s) => (
                          <tr key={s.ticker}>
                            <td>{s.ticker}</td>
                            <td
                              className={
                                s.status === "ready"
                                  ? "text-emerald-300"
                                  : "text-amber-300"
                              }
                            >
                              {s.status}
                            </td>
                            <td>{s.asOf ?? "Missing"}</td>
                            <td>{s.rows}</td>
                            <td className="whitespace-normal text-slate-400">
                              {s.issues.join("; ") || "Checks passed"}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              )}
              <h2 className="mb-3 mt-8 text-base font-semibold">
                Command history
              </h2>
              <div className="space-y-2">
                {data.jobs.map((j) => (
                  <details
                    key={j.id}
                    className="border-b border-slate-800 py-2 text-sm"
                  >
                    <summary className="cursor-pointer break-words text-slate-300">
                      {j.command} / {j.status} /{" "}
                      {new Date(j.created_at).toLocaleString()}
                    </summary>
                    <p className="py-2 text-slate-400">{j.detail}</p>
                    {j.result && (
                      <pre className="max-h-64 overflow-auto text-xs text-slate-400">
                        {JSON.stringify(j.result, null, 2)}
                      </pre>
                    )}
                  </details>
                ))}
              </div>
            </>
          )}

          {view === "models" && (
            <>
              <div className="my-6 grid grid-cols-2 gap-5 md:grid-cols-4">
                <Stat label="Approved models">{data.modelHealth.promotedModels}</Stat>
                <Stat label="Registered trials">{data.trialCount}</Stat>
                <Stat label="Holdout starts">{data.holdoutStart}</Stat>
                <Stat label="Holdout access">Reserved</Stat>
              </div>
              <p className="mb-4 text-sm text-slate-400">
                {data.modelHealth.modelVersion}: {data.modelHealth.note}
              </p>
              <div className="overflow-x-auto">
                <table className="evidence-table">
                  <thead>
                    <tr>
                      <th>Horizon</th>
                      <th>Scored observations</th>
                      <th>Non-overlapping date blocks</th>
                      <th>Net excess / SPY</th>
                      <th>Hit rate</th>
                      <th>95% interval</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.modelHealth.horizons.map((h) => (
                      <tr key={h.horizonDays}>
                        <td>{h.horizonDays} sessions</td>
                        <td>{h.scored}</td>
                        <td>{h.independentBlocks}</td>
                        <td>{pct(h.netExcessPct)}</td>
                        <td>{pct(h.hitRatePct)}</td>
                        <td>
                          {h.hitRateInterval
                            ? h.hitRateInterval
                                .map((v) => pct(v, 1))
                                .join(" to ")
                            : "Unavailable"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-8 flex flex-wrap items-end gap-3 border-y border-slate-800 py-4">
                <label className="grid gap-1 text-xs text-slate-400">
                  Top stocks
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className={`${inputClass} w-24`}
                  />
                </label>
                {(Object.keys(costs) as (keyof typeof costs)[]).map((k) => (
                  <label key={k} className="grid gap-1 text-xs text-slate-400">
                    {k.replace("Bps", " (bps, round trip)")}
                    <input
                      type="number"
                      min={0}
                      max={500}
                      step={1}
                      value={costs[k]}
                      onChange={(e) =>
                        setCosts({ ...costs, [k]: Number(e.target.value) })
                      }
                      className={`${inputClass} w-32`}
                    />
                  </label>
                ))}
                <button
                  disabled={busy || !snapshot}
                  className={buttonClass}
                  onClick={() => void run("validate")}
                >
                  <FlaskConical size={16} />
                  Run baseline diagnostics
                </button>
              </div>
              <h2 className="mb-3 mt-6 text-base font-semibold">
                Experiment registry
              </h2>
              {!data.trials.length ? (
                <Empty>No experiments have been run.</Empty>
              ) : (
                <div className="overflow-x-auto">
                  <table className="evidence-table">
                    <thead>
                      <tr>
                        <th>Baseline</th>
                        <th>Horizon</th>
                        <th>Universe</th>
                        <th>Periods</th>
                        <th>Gross / period</th>
                        <th>Net / period</th>
                        <th>Net excess / SPY</th>
                        <th>Verdict</th>
                        <th>Report</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.trials.map((t) => (
                        <tr key={t.id}>
                          <td>{t.name}</td>
                          <td>{t.params.horizonDays}</td>
                          <td>{t.dataset.universeSize} stocks</td>
                          <td>{t.metrics.samples}</td>
                          <td>{pct(t.metrics.grossReturnPct)}</td>
                          <td>{pct(t.metrics.netReturnPct)}</td>
                          <td>{pct(t.metrics.netExcessPct)}</td>
                          <td className="text-xs text-amber-300">
                            {t.verdict}
                          </td>
                          <td>
                            <button
                              className={buttonClass}
                              title={`Open ${t.name} report for ${t.params.horizonDays} sessions`}
                              aria-label={`Open ${t.name} report for ${t.params.horizonDays} sessions`}
                              onClick={() => void openTrial(t.id)}
                            >
                              <ArrowRight size={16} />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}

          {view === "journal" && (
            <>
              <div className="my-6 flex flex-wrap items-center justify-between gap-3 border-y border-slate-800 py-4">
                <p className="text-sm text-slate-400">
                  Shadow research journal. No brokerage account or live
                  positions connected.
                </p>
                <button
                  className={buttonClass}
                  disabled={busy || !snapshot}
                  onClick={() => void run("learn-forward")}
                >
                  <Activity size={16} />
                  Score matured observations
                </button>
              </div>
              {!journal.rows.length ? (
                <Empty>
                  No forward observations yet. A fresh, sufficiently complete
                  market snapshot starts the journal.
                </Empty>
              ) : (
                <>
                  <div className="overflow-x-auto">
                    <table className="evidence-table">
                      <thead>
                        <tr>
                          <th>Stock</th>
                          <th>Policy / observation</th>
                          <th>Recorded</th>
                          <th>Horizon</th>
                          <th>Planned entry</th>
                          <th>Matures</th>
                          <th>Net excess / SPY</th>
                          <th>Journal</th>
                          <th>Lineage</th>
                        </tr>
                      </thead>
                      <tbody>
                        {journal.rows.map((f) => (
                          <tr key={f.id}>
                            <td>
                              <Link
                                className="text-cyan-300"
                                href={`/research/${f.ticker}`}
                              >
                                {f.ticker}
                              </Link>
                            </td>
                            <td className="text-xs text-slate-400">{f.modelVersion}<div className={decisionColor(f.action)}>{f.action}</div></td>
                            <td>
                              {new Date(f.createdAt).toLocaleDateString()}
                            </td>
                            <td>{f.horizonDays}</td>
                            <td>{f.entrySession}</td>
                            <td>{f.exitSession}</td>
                            <td>
                              {f.outcome
                                ? pct(f.outcome.netExcessPct)
                                : "Awaiting outcome"}
                            </td>
                            <td>
                              <button
                                className={buttonClass}
                                onClick={() => {
                                  setSelected(f);
                                  setNote(f.notes[0]?.note ?? "");
                                  setDecision(f.notes[0]?.decision ?? "watch");
                                }}
                              >
                                {f.notes.length ? "View note" : "Add note"}
                              </button>
                            </td>
                            <td>
                              <button
                                className={buttonClass}
                                aria-label={`Trace ${f.ticker} ${f.horizonDays}-session observation`}
                                title="Forecast lineage"
                                onClick={() => void inspect(f.id)}
                              >
                                <GitBranch size={16} />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="mt-4 flex items-center justify-between">
                    <button
                      className={buttonClass}
                      disabled={offset === 0}
                      onClick={() => setOffset(Math.max(0, offset - 50))}
                    >
                      Previous
                    </button>
                    <span className="text-xs text-slate-400">
                      {offset + 1}-{Math.min(offset + 50, journal.total)} of{" "}
                      {journal.total}
                    </span>
                    <button
                      className={buttonClass}
                      disabled={offset + 50 >= journal.total}
                      onClick={() => setOffset(offset + 50)}
                    >
                      Next
                    </button>
                  </div>
                </>
              )}
            </>
          )}
        </>
      )}

      {setup && (
        <Modal title={`${setup.ticker} decision`} onClose={() => setSetup(null)}>
          <DecisionDetails row={setup} />
        </Modal>
      )}
      {selected && (
        <Modal
          title={`${selected.ticker} / ${selected.horizonDays} sessions`}
          onClose={() => setSelected(null)}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void saveNote();
            }}
            className="space-y-4"
          >
            <p className="text-sm text-slate-400">
              Recorded {new Date(selected.createdAt).toLocaleString()} / shadow
              observation
            </p>
            <label className="grid gap-1 text-sm">
              Decision
              <select
                value={decision}
                onChange={(e) => setDecision(e.target.value)}
                className={inputClass}
              >
                <option value="watch">Watch</option>
                <option value="paper">Paper idea</option>
                <option value="skip">Skip</option>
              </select>
            </label>
            <label className="grid gap-1 text-sm">
              Thesis / journal note
              <textarea
                required
                maxLength={2000}
                rows={5}
                className={inputClass}
                value={note}
                onChange={(e) => setNote(e.target.value)}
              />
            </label>
            {selected.outcome && (
              <div className="text-sm text-slate-300">
                Net: {pct(selected.outcome.netReturnPct)} / MAE:{" "}
                {pct(selected.outcome.maePct)} / MFE:{" "}
                {pct(selected.outcome.mfePct)}
              </div>
            )}
            <button disabled={pending || !note.trim()} className={buttonClass}>
              <Save size={16} />
              Save note
            </button>
          </form>
        </Modal>
      )}
      {lineage && (
        <Modal title="Evidence lineage" onClose={() => setLineage(null)}>
          <div className="space-y-3">
            {lineage.edges.map((e) => (
              <div
                key={e.id}
                className="border-l-2 border-cyan-700 pl-3 text-sm"
              >
                <div className="break-all text-slate-400">
                  {e.from_type}: {e.from_id}
                </div>
                <div className="my-1 flex items-center gap-2 text-cyan-300">
                  <ArrowRight size={14} />
                  {e.relation.replaceAll("_", " ")}
                </div>
                <div className="break-all">
                  {e.to_type}: {e.to_id}
                </div>
                {Object.keys(e.metadata).length > 0 && (
                  <details className="mt-2 text-xs text-slate-400">
                    <summary className="cursor-pointer">Evidence</summary>
                    <pre className="overflow-auto py-2">
                      {JSON.stringify(e.metadata, null, 2)}
                    </pre>
                  </details>
                )}
              </div>
            ))}
          </div>
        </Modal>
      )}
      {trial && (
        <Modal
          title={`${trial.name} / ${trial.params.horizonDays} sessions`}
          onClose={() => setTrial(null)}
        >
          <p className="mb-3 text-sm text-slate-400">
            {trial.dataset.universeSize} stocks / top {trial.params.topK} /
            snapshot {trial.dataset.asOf}
          </p>
          <p className="mb-3 break-all text-xs text-slate-500">
            Data version: {trial.params.dataVersion}
          </p>
          <div className="mb-4 text-sm text-amber-300">
            INCONCLUSIVE / final holdout untouched
          </div>
          {trial.periods?.length ? (
            <div className="h-64 w-full">
              <ResponsiveContainer>
                <LineChart data={trial.periods}>
                  <CartesianGrid stroke="#334155" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="entrySession"
                    minTickGap={60}
                    tick={{ fontSize: 10 }}
                  />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Line
                    dataKey="gross"
                    name="Gross return (fraction)"
                    stroke="#34d399"
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    dataKey="net"
                    name="Net return (fraction)"
                    stroke="#22d3ee"
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    dataKey="benchmark"
                    name="SPY (fraction)"
                    stroke="#fbbf24"
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : null}
          <ul className="my-4 list-inside list-disc space-y-2 text-sm text-slate-400">
            {trial.limitations.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
          <a
            className={buttonClass}
            href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(trial, null, 2))}`}
            download={`experiment-${trial.id}.json`}
          >
            <ArrowDownToLine size={16} />
            Download report
          </a>
        </Modal>
      )}
    </section>
  );
}

function Modal({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  const dialog = useRef<HTMLDivElement>(null);
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    const previousFocus = document.activeElement as HTMLElement | null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") close.current();
      if (event.key !== "Tab") return;
      const items = dialog.current?.querySelectorAll<HTMLElement>(
        "button:not(:disabled),a[href],input,select,textarea,summary",
      );
      if (!items?.length) return;
      const first = items[0],
        last = items[items.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      }
      if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("keydown", key);
      document.body.style.overflow = previousOverflow;
      previousFocus?.focus();
    };
  }, []);
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-3"
      onClick={onClose}
    >
      <div
        ref={dialog}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className="max-h-[90dvh] w-full max-w-3xl overflow-y-auto rounded-lg border border-slate-600 bg-slate-950 p-5 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="mb-5 flex items-center justify-between gap-3">
          <h2 className="text-lg font-semibold">{title}</h2>
          <button
            autoFocus
            className={buttonClass}
            onClick={onClose}
            aria-label="Close dialog"
            title="Close dialog"
          >
            <X size={18} />
          </button>
        </header>
        {children}
      </div>
    </div>
  );
}
