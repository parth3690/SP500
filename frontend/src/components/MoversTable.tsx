"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import clsx from "clsx";
import { ChevronLeft, ChevronRight } from "lucide-react";

import { formatMoney, formatNumber, formatPct } from "@/lib/format";
import type { MoverRow } from "@/lib/types";

type SortKey = "rank" | "ticker" | "companyName" | "sector" | "currentPrice" | "pastPrice" | "pctChange" | "trailingPE" | "forwardPE";
type SortDir = "asc" | "desc";

function compare(a: unknown, b: unknown): number {
  if (a == null && b == null) return 0;
  if (a == null) return 1;
  if (b == null) return -1;
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b));
}

export default function MoversTable(props: {
  title: string;
  subtitle?: string;
  footerNote?: string;
  rows: MoverRow[];
  variant: "gainers" | "losers" | "neutral";
  defaultSort: { key: SortKey; dir: SortDir };
  pageSize?: number;
}) {
  const [sortKey, setSortKey] = useState<SortKey>(props.defaultSort.key);
  const [sortDir, setSortDir] = useState<SortDir>(props.defaultSort.dir);
  const [page, setPage] = useState(0);
  useEffect(() => setPage(0), [props.rows, sortKey, sortDir]);

  const sorted = useMemo(() => {
    const copy = [...props.rows];
    copy.sort((r1, r2) => {
      const v1 = r1[sortKey];
      const v2 = r2[sortKey];
      const c = compare(v1, v2);
      return sortDir === "asc" ? c : -c;
    });
    return copy;
  }, [props.rows, sortKey, sortDir]);

  const pageSize = props.pageSize ?? Math.max(1, sorted.length);
  const pages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const currentPage = Math.min(page, pages - 1);
  const visibleRows = sorted.slice(currentPage * pageSize, (currentPage + 1) * pageSize);

  const pctClass = (v: number) =>
    v > 0 ? "text-emerald-300" : v < 0 ? "text-rose-300" : "text-slate-200";
  const valuationRow = props.rows.find((row) => row.valuationSource);
  const valuationNote = valuationRow
    ? `P/E values are current ${valuationRow.valuationSource} fundamentals, not historical values for the selected price range.`
    : "P/E values are unavailable when the fundamentals provider has no usable positive ratio.";

  const headerCell = (key: SortKey, label: string, alignRight?: boolean) => (
    <button
      className={clsx(
        "flex w-full items-center gap-1 px-3 py-2 text-left text-xs font-semibold text-slate-300 hover:text-slate-100",
        alignRight && "justify-end text-right"
      )}
      onClick={() => {
        if (sortKey === key) {
          setSortDir((d) => (d === "asc" ? "desc" : "asc"));
        } else {
          setSortKey(key);
          setSortDir(key === "pctChange" ? props.defaultSort.dir : "asc");
        }
      }}
    >
      <span>{label}</span>
      {sortKey === key ? <span className="text-[10px] text-slate-400">{sortDir === "asc" ? "▲" : "▼"}</span> : null}
    </button>
  );

  return (
    <div className="min-w-0 rounded-lg border border-slate-800 bg-slate-900/30">
      {(props.title || props.subtitle) && (
        <div className="border-b border-slate-800 px-4 py-3">
          {props.title ? <h2 className="text-sm font-semibold text-slate-200">{props.title}</h2> : null}
          {props.subtitle ? <p className="mt-1 text-xs text-slate-400">{props.subtitle}</p> : null}
        </div>
      )}

      <div className="overflow-auto">
        <table className="w-full min-w-[920px]">
          <thead className="bg-slate-950/40">
            <tr className="border-b border-slate-800">
              <th className="w-14">{headerCell("rank", "Rank")}</th>
              <th className="w-24">{headerCell("ticker", "Ticker")}</th>
              <th>{headerCell("companyName", "Company")}</th>
              <th className="w-64">{headerCell("sector", "Sector")}</th>
              <th className="w-28">{headerCell("currentPrice", "Current", true)}</th>
              <th className="w-28">{headerCell("pastPrice", "Past", true)}</th>
              <th className="w-24">{headerCell("trailingPE", "Trailing P/E", true)}</th>
              <th className="w-24">{headerCell("forwardPE", "Forward P/E", true)}</th>
              <th className="w-28">{headerCell("pctChange", "% Change", true)}</th>
            </tr>
          </thead>
          <tbody>
            {visibleRows.map((r) => (
              <tr key={`${r.ticker}-${r.rank}`} className="border-b border-slate-900/60 hover:bg-slate-950/30">
                <td className="px-3 py-2 text-sm text-slate-300">{r.rank}</td>
                <td className="px-3 py-2 text-sm font-semibold">
                  <Link
                    href={`/research/${encodeURIComponent(r.ticker)}`}
                    prefetch={false}
                    className="text-sky-300 underline decoration-dotted underline-offset-2 hover:text-sky-200 transition-colors"
                  >
                    {r.ticker}
                  </Link>
                </td>
                <td className="px-3 py-2 text-sm text-slate-200">{r.companyName}</td>
                <td className="px-3 py-2 text-sm text-slate-300">{r.sector}</td>
                <td className="px-3 py-2 text-right text-sm text-slate-200 tabular-nums">
                  {formatMoney(r.currentPrice)}
                  <div className="text-[10px] text-slate-500">{r.currentPriceDate}</div>
                </td>
                <td className="px-3 py-2 text-right text-sm text-slate-200 tabular-nums">
                  {formatMoney(r.pastPrice)}
                  <div className="text-[10px] text-slate-500">{r.pastPriceDate}</div>
                </td>
                <td className="px-3 py-2 text-right text-sm text-slate-300 tabular-nums">
                  {r.trailingPE == null ? "N/A" : formatNumber(r.trailingPE, 2)}
                </td>
                <td className="px-3 py-2 text-right text-sm text-slate-300 tabular-nums">
                  {r.forwardPE == null ? "N/A" : formatNumber(r.forwardPE, 2)}
                </td>
                <td className={clsx("px-3 py-2 text-right text-sm font-semibold tabular-nums", pctClass(r.pctChange))}>
                  {formatPct(r.pctChange)}
                </td>
              </tr>
            ))}
            {sorted.length === 0 ? (
              <tr>
                <td colSpan={9} className="px-4 py-6 text-sm text-slate-400">
                  No rows.
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>

      {props.pageSize && sorted.length > 0 ? (
        <div className="flex items-center justify-between gap-2 border-t border-slate-800 px-4 py-2 text-xs text-slate-400">
          <span aria-live="polite">{currentPage * pageSize + 1}-{Math.min((currentPage + 1) * pageSize, sorted.length)} of {sorted.length} stocks</span>
          <div className="flex items-center gap-2">
            <button type="button" aria-label="Previous stocks" title="Previous stocks" disabled={currentPage === 0}
              className="rounded-md p-2 hover:bg-slate-800 disabled:opacity-30" onClick={() => setPage(currentPage - 1)}><ChevronLeft size={16} /></button>
            <span>{currentPage + 1} / {pages}</span>
            <button type="button" aria-label="Next stocks" title="Next stocks" disabled={currentPage === pages - 1}
              className="rounded-md p-2 hover:bg-slate-800 disabled:opacity-30" onClick={() => setPage(currentPage + 1)}><ChevronRight size={16} /></button>
          </div>
        </div>
      ) : null}

      <div className="border-t border-slate-800 px-4 py-3 text-xs text-slate-400">
        {[props.footerNote, valuationNote].filter(Boolean).join(" ")}
      </div>
    </div>
  );
}
