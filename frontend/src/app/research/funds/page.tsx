"use client";

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowRight, ExternalLink, RefreshCw, Search, Upload } from "lucide-react";
import ResearchTabs from "@/components/ResearchTabs";
import { fundRequest, fundMoney, instrumentLabel } from "@/lib/funds";
import type { FundCatalog, FundDetail, FundReport, Instrument } from "@/lib/funds";

const inputClass = "min-w-0 rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-sky-400";
const buttonClass = "inline-flex shrink-0 items-center justify-center gap-2 rounded-md border border-slate-700 p-2 text-sm hover:bg-slate-800 disabled:opacity-40";
const colors = { NON_OPTION: "bg-sky-400", CALL: "bg-emerald-400", PUT: "bg-amber-400" };
const timestamp = (value: string | null) => value ? new Date(value).toLocaleString() : "Never";

function Holdings({ report }: { report: FundReport }) {
  const [query, setQuery] = useState("");
  const [instrument, setInstrument] = useState<Instrument | "ALL">("ALL");
  const [page, setPage] = useState(0);
  const rows = useMemo(() => report.positions.filter(row => (instrument === "ALL" || row.instrument === instrument) &&
    `${row.issuer} ${row.cusip} ${row.title}`.toLowerCase().includes(query.toLowerCase().trim())), [report, query, instrument]);
  const pages = Math.max(1, Math.ceil(rows.length / 50));
  return <section aria-labelledby="holdings-title" className="mt-8">
    <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
      <h2 id="holdings-title" className="text-base font-semibold">Reported holdings <span className="text-sm font-normal text-slate-400">{rows.length}</span></h2>
      <div className="flex w-full flex-wrap gap-2 sm:w-auto">
        <input type="search" aria-label="Search holdings" placeholder="Issuer or CUSIP" value={query} onChange={e => { setQuery(e.target.value); setPage(0); }} className={`${inputClass} w-full sm:w-52`} />
        <select aria-label="Holding type" value={instrument} onChange={e => { setInstrument(e.target.value as typeof instrument); setPage(0); }} className={inputClass}>
          <option value="ALL">All securities</option><option value="NON_OPTION">Non-option</option><option value="CALL">Calls</option><option value="PUT">Puts</option>
        </select>
      </div>
    </div>
    <div className="overflow-x-auto">
      <table className="w-full min-w-[650px] text-left text-sm">
        <thead className="text-xs text-slate-400"><tr>
          <th className="py-3 pr-3 font-medium">Issuer / class / CUSIP</th><th className="px-3 font-medium">Type</th>
          <th className="px-3 text-right font-medium">Reported value</th><th className="px-3 text-right font-medium">Weight</th>
          <th className="pl-3 text-right font-medium" title="Options report underlying shares, not the number of contracts">Shares / principal</th>
        </tr></thead>
        <tbody className="divide-y divide-slate-800">{rows.slice(page * 50, (page + 1) * 50).map(row => <tr key={row.id}>
          <td className="max-w-80 py-3 pr-3"><span className="block break-words font-medium text-slate-100">{row.issuer}</span>
            <span className="text-xs text-slate-500">{row.title} · {row.cusip}</span></td>
          <td className="whitespace-nowrap px-3"><span className={`mr-2 inline-block h-2 w-2 rounded-full ${colors[row.instrument]}`} />{instrumentLabel(row.instrument)}</td>
          <td className="px-3 text-right tabular-nums" title={fundMoney(row.value, false)}>{fundMoney(row.value)}</td>
          <td className="px-3 text-right tabular-nums">{row.weightPct == null ? "Unavailable" : `${row.weightPct.toFixed(2)}%`}</td>
          <td className="whitespace-nowrap pl-3 text-right tabular-nums">{row.amount.toLocaleString()} <span className="text-xs text-slate-500">{row.unit}</span></td>
        </tr>)}</tbody>
      </table>
    </div>
    {!rows.length && <p role="status" className="py-5 text-sm text-slate-400">No holdings match these filters.</p>}
    <div className="mt-3 flex items-center justify-between gap-2 text-xs text-slate-400">
      <span>{report.entryCount.toLocaleString()} filing rows · {report.positionCount.toLocaleString()} aggregated positions</span>
      <div className="flex items-center gap-3">
        <button className={buttonClass} aria-label="Previous holdings page" title="Previous holdings page" disabled={page === 0} onClick={() => setPage(page - 1)}><ArrowLeft size={15} /></button>
        <span>{page + 1} / {pages}</span>
        <button className={buttonClass} aria-label="Next holdings page" title="Next holdings page" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}><ArrowRight size={15} /></button>
      </div>
    </div>
  </section>;
}

function Report({ report }: { report: FundReport }) {
  return <>
    <div className="mt-6 grid grid-cols-2 gap-5 border-y border-slate-800 py-5 sm:grid-cols-4">
      <div><p className="text-xs text-slate-400">Reported 13F value</p><p data-testid="reported-value" className="mt-1 text-xl font-semibold tabular-nums" title={fundMoney(report.reportedValue, false)}>{fundMoney(report.reportedValue)}</p><p className="mt-1 text-xs text-slate-500">Not assets under management</p></div>
      {report.breakdown.map(item => <div key={item.instrument}><p className="text-xs text-slate-400">{instrumentLabel(item.instrument)}{item.instrument !== "NON_OPTION" ? " · underlying value" : " securities"}</p>
        <p className="mt-1 text-xl font-semibold tabular-nums">{fundMoney(item.value)}</p><p className="mt-1 text-xs text-slate-500">{item.weightPct == null ? "Weight unavailable" : `${item.weightPct.toFixed(2)}% of filing`}</p></div>)}
    </div>
    <div className="mt-4 flex flex-wrap gap-x-4 gap-y-1 text-xs">
      <span className={report.source === "sec" ? "text-emerald-300" : "text-amber-300"}>{report.source === "sec" ? "Downloaded from SEC" : "User import · not SEC-authenticated"}</span>
      <span className={report.reconciled ? "text-emerald-300" : "text-amber-300"}>{report.reconciled ? "Cover totals reconciled" : "Totals not reconciled"}</span>
      <span className="text-slate-400">Loaded {timestamp(report.createdAt)}</span>
    </div>
    <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-400">{report.warnings.map(warning => <li key={warning}>{warning}</li>)}</ul>
    {!!report.topPositions.length && <section className="mt-7" aria-labelledby="top-positions-title">
      <h2 id="top-positions-title" className="mb-4 text-base font-semibold">Top five disclosed positions</h2>
      <div className="space-y-3">{report.topPositions.map(row => <div key={row.id} className="grid grid-cols-[minmax(0,1fr)_4.5rem] items-center gap-x-3 gap-y-1 text-xs">
        <span className="min-w-0 break-words text-slate-300">{row.issuer} <span className="text-slate-500">· {instrumentLabel(row.instrument)} · {row.title}</span></span>
        <span className="text-right tabular-nums">{row.weightPct == null ? "N/A" : `${row.weightPct.toFixed(2)}%`}</span>
        <div className="col-span-2 h-2 overflow-hidden rounded-sm bg-slate-800" role="img" aria-label={`${row.issuer} ${instrumentLabel(row.instrument)}: ${row.weightPct == null ? "weight unavailable" : `${row.weightPct.toFixed(2)} percent of filing`}`}>
          <div data-testid="holding-bar" className={`h-full ${colors[row.instrument]}`} style={{ width: `${Math.min(100, row.weightPct ?? 0)}%` }} />
        </div>
      </div>)}</div>
    </section>}
    <Holdings report={report} key={report.id} />
    <details className="mt-7 border-t border-slate-800 pt-4 text-xs text-slate-400">
      <summary className="cursor-pointer">Filing provenance</summary>
      <dl className="mt-3 grid grid-cols-[6rem_minmax(0,1fr)] gap-2 break-all">
        <dt>Data version</dt><dd>{report.dataVersion}</dd><dt>Parser</dt><dd>{report.parserVersion}</dd>
        <dt>Accession</dt><dd>{report.filing.accession}</dd><dt>Cover total</dt><dd>{fundMoney(report.reportedValue, false)}</dd>
        <dt>Table total</dt><dd>{fundMoney(report.tableValue, false)}</dd><dt>Report type</dt><dd>{report.reportType || "Not specified"}</dd>
      </dl>
    </details>
  </>;
}

function FundFilings() {
  const params = useSearchParams();
  const router = useRouter();
  const cik = params.get("cik") || "0002045724";
  const accession = params.get("accession");
  const [catalog, setCatalog] = useState<FundCatalog | null>(null);
  const [catalogError, setCatalogError] = useState("");
  const [detail, setDetail] = useState<FundDetail | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [query, setQuery] = useState("");
  const [sizeFilter, setSizeFilter] = useState(false);
  const [group, setGroup] = useState("all");
  const controller = useRef<AbortController | null>(null);
  const catalogSequence = useRef(0);
  const fileInput = useRef<HTMLInputElement>(null);

  const loadCatalog = useCallback(async (signal: AbortSignal) => {
    const sequence = ++catalogSequence.current;
    try {
      const result = await fundRequest<FundCatalog>("", signal);
      if (!signal.aborted && sequence === catalogSequence.current) { setCatalog(result); setCatalogError(""); }
    } catch (e) {
      if (!signal.aborted && sequence === catalogSequence.current) setCatalogError(e instanceof Error ? e.message : "Fund directory unavailable");
    }
  }, []);

  const load = useCallback(async (target: string, selected: string | null, mode: "read" | "refresh" | "import", content?: string) => {
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    const timeout = window.setTimeout(() => abort.abort("timeout"), 120_000);
    setLoading(true); setError("");
    try {
      const suffix = selected ? `?accession=${encodeURIComponent(selected)}` : "";
      let result = mode === "read" ? await fundRequest<FundDetail>(`/${target}${suffix}`, abort.signal) :
        await fundRequest<FundDetail>(`/${target}/${mode}`, abort.signal, mode === "import" ? { content } : { accession: selected });
      if (mode === "read" && ((!result.checkedAt && !result.lastAttemptAt && !result.report) || (selected && !result.report))) {
        result = await fundRequest<FundDetail>(`/${target}/refresh`, abort.signal, { accession: selected });
      }
      if (!abort.signal.aborted) {
        setDetail(result);
        await loadCatalog(abort.signal);
      }
    } catch (e) {
      if (!abort.signal.aborted || abort.signal.reason === "timeout") setError(abort.signal.reason === "timeout" ? "SEC request timed out. Previously loaded data is unchanged." : e instanceof Error ? e.message : "Filing unavailable");
    } finally {
      window.clearTimeout(timeout);
      if (controller.current === abort) setLoading(false);
    }
  }, [loadCatalog]);

  useEffect(() => {
    const abort = new AbortController();
    void loadCatalog(abort.signal);
    return () => abort.abort();
  }, [loadCatalog]);
  useEffect(() => {
    setDetail(null);
    void load(cik, accession, "read");
    return () => controller.current?.abort();
  }, [cik, accession, load]);

  const funds = useMemo(() => (catalog?.funds ?? []).filter(fund =>
    `${fund.name} ${fund.legalName} ${fund.cik}`.toLowerCase().includes(query.toLowerCase().trim()) &&
    (group === "all" || fund.group === group) && (!sizeFilter || (fund.summary?.comparableValue != null &&
      fund.summary.comparableValue >= 10e9 && fund.summary.comparableValue <= 40e9))), [catalog, query, group, sizeFilter]);
  const current = detail?.fund.cik === cik ? detail : null;
  const fund = current?.fund ?? catalog?.funds.find(row => row.cik === cik);
  const filing = current?.filings.find(row => row.accession === current.selectedAccession);
  const navigate = (target: string, selected?: string) => router.push(`/research/funds?cik=${target}${selected ? `&accession=${encodeURIComponent(selected)}` : ""}`, { scroll: false });

  async function importFile(file?: File) {
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) { setError("Submission exceeds the 20 MiB limit."); return; }
    // Read failures must not clear the previously loaded report.
    const selection = controller.current;
    try {
      const content = await file.text();
      if (controller.current === selection) await load(cik, null, "import", content);
    }
    catch { setError("The submission file could not be read."); }
  }

  return <main className="mx-auto max-w-[1500px] px-4 py-6">
    <ResearchTabs active="funds" />
    <header className="mb-6"><h1 className="text-2xl font-semibold">Fund Filings</h1><p className="mt-2 text-sm text-slate-400">Quarter-end 13F disclosures · 25-manager shortlist + VARA reference</p></header>
    <div className="grid min-w-0 gap-6 lg:grid-cols-[250px_minmax(0,1fr)]">
      <aside aria-label="Fund shortlist" className="min-w-0 lg:border-r lg:border-slate-800 lg:pr-5">
        <div className="relative"><Search size={16} className="absolute left-3 top-3 text-slate-500" aria-hidden="true" />
          <input aria-label="Search funds" type="search" placeholder="Fund or CIK" className={`${inputClass} w-full pl-9`} value={query} onChange={e => setQuery(e.target.value)} />
        </div>
        <select aria-label="Fund group" className={`${inputClass} mt-2 w-full`} value={group} onChange={e => setGroup(e.target.value)}>
          <option value="all">All managers</option><option value="focus">Focus shortlist (1-12)</option><option value="broader">Broader shortlist (13-25)</option><option value="reference">VARA reference</option>
        </select>
        <label className="my-3 flex items-start gap-2 text-xs text-slate-300"><input type="checkbox" checked={sizeFilter} onChange={e => setSizeFilter(e.target.checked)} className="mt-0.5 accent-sky-400" />$10B-$40B in loaded, reconciled filings</label>
        <p className="mb-3 text-xs text-slate-500">{funds.length} shown · {catalog?.funds.filter(row => row.summary).length ?? 0}/26 filings loaded</p>
        {catalogError && <p role="alert" className="my-3 break-words text-xs text-amber-300">{catalogError}</p>}
        <select aria-label="Select fund" value={funds.some(row => row.cik === cik) ? cik : ""} onChange={e => navigate(e.target.value)} className={`${inputClass} w-full lg:hidden`}>
          <option value="" disabled>Select a manager</option>{funds.map(row => <option key={row.cik} value={row.cik}>{row.name}</option>)}
        </select>
        <ul className="hidden max-h-[800px] overflow-y-auto lg:block">{funds.map(row => <li key={row.cik}>
          <Link href={`/research/funds?cik=${row.cik}`} prefetch={false} scroll={false} aria-current={row.cik === cik ? "page" : undefined}
            className={`block border-l-2 px-3 py-3 ${row.cik === cik ? "border-sky-400 bg-slate-900 text-sky-200" : "border-transparent text-slate-300 hover:bg-slate-900"}`}>
            <span className="block text-sm font-medium">{row.name}</span><span className="mt-1 block text-xs text-slate-500">{row.summary ? `${fundMoney(row.summary.reportedValue)} · ${row.summary.filing.reportDate}` : row.filings[0] ? `${row.filings[0].reportDate} · holdings unavailable` : "Not loaded"}</span>
          </Link>
        </li>)}</ul>
        {!funds.length && catalog && <p className="py-3 text-sm text-slate-400">No managers match. Missing filing values are excluded from size filters.</p>}
      </aside>
      <article className="min-w-0" aria-label="Selected fund filing" aria-busy={loading}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0"><h2 className="break-words text-xl font-semibold">{fund?.name ?? "Fund"}</h2><p className="mt-1 break-words text-xs text-slate-400">{current?.report?.legalName ?? fund?.legalName} · CIK {cik}</p></div>
          <div className="flex items-center gap-2">
            {fund && <a href={fund.secUrl} target="_blank" rel="noreferrer" className={buttonClass} title="Open manager on SEC" aria-label="Open manager on SEC"><ExternalLink size={16} /></a>}
            <button className={buttonClass} disabled={loading} onClick={() => void load(cik, accession, "refresh")} title="Refresh fund filings" aria-label="Refresh fund filings"><RefreshCw size={16} className={loading ? "animate-spin" : ""} /></button>
            <button className={buttonClass} disabled={loading} onClick={() => fileInput.current?.click()} title="Import SEC complete-submission TXT" aria-label="Import SEC submission"><Upload size={16} /></button>
            <input ref={fileInput} aria-label="SEC submission file" type="file" accept=".txt,text/plain" className="hidden" disabled={loading} onChange={e => { const file = e.target.files?.[0]; e.target.value = ""; void importFile(file); }} />
          </div>
        </div>
        {loading && <p role="status" className="mt-4 text-sm text-sky-300">Loading SEC filing...</p>}
        {(error || current?.error) && <div role="alert" className="mt-4 border-l-2 border-amber-400 bg-amber-400/5 p-3 text-sm leading-relaxed text-amber-200">{error || current?.error}{current?.report && <p className="mt-2">Showing the previously stored filing dated {current.report.filing.filedAt}; this is not a successful live refresh.</p>}</div>}
        {current && <p className="mt-3 text-xs text-slate-500">SEC filing index checked: {timestamp(current.checkedAt)}</p>}
        {!!current?.filings.length && <div className="mt-5 flex flex-wrap items-end gap-3">
          <label className="min-w-0 basis-full text-xs text-slate-400 sm:flex-1 sm:basis-0">Reporting period / filing
            <select aria-label="Filing period" className={`${inputClass} mt-1 w-full`} value={current.selectedAccession ?? ""} disabled={loading}
              onChange={e => navigate(cik, e.target.value)}>{current.filings.map(row => <option value={row.accession} key={row.accession}>{row.reportDate} · {row.form} · filed {row.filedAt} · {row.accession.slice(-6)}</option>)}</select>
          </label>
          {filing && <><a className={`${buttonClass} text-sky-300`} href={filing.url} target="_blank" rel="noreferrer">SEC filing <ExternalLink size={14} /></a>
            <a className={`${buttonClass} text-slate-300`} href={filing.submissionUrl} target="_blank" rel="noreferrer" title="Original complete submission, including cover and holdings XML">Full submission <ExternalLink size={14} /></a></>}
        </div>}
        {current?.report ? <Report report={current.report} /> : !loading && <section className="mt-8 border-y border-slate-800 py-8">
          <h3 className="font-medium">Holdings unavailable</h3><p className="mt-2 text-sm leading-relaxed text-slate-400">No complete filing has been loaded for this selection. Values and holdings are withheld until a submission is available.</p>
          {current && !current.contactConfigured && <p className="mt-3 text-sm text-amber-200">SEC contact configuration missing: <code>SEC_USER_AGENT</code> in <code>backend/.env</code> requires an app name and contact email.</p>}
        </section>}
      </article>
    </div>
  </main>;
}

export default function FundFilingsPage() {
  return <Suspense fallback={<main className="p-6 text-sm text-slate-400">Loading fund filings...</main>}><FundFilings /></Suspense>;
}
