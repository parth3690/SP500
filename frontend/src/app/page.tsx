"use client";

import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import clsx from "clsx";
import type { EvidenceView } from "@/lib/evidence";

const EvidenceWorkspace = dynamic(
  () => import("@/components/EvidenceWorkspace"),
  { ssr: false },
);

const Dashboard = dynamic(() => import("@/components/Dashboard"), {
  ssr: false,
});
const MarketIndicators = dynamic(
  () => import("@/components/MarketIndicators"),
  { ssr: false },
);
const MultibaggerScanner = dynamic(
  () => import("@/components/MultibaggerScanner"),
  { ssr: false },
);
const AlphaCandidates = dynamic(() => import("@/components/AlphaCandidates"), {
  ssr: false,
});
const AgentBot = dynamic(() => import("@/components/AgentBot"), { ssr: false });
const InstitutionalScanner = dynamic(
  () => import("@/components/InstitutionalScanner"),
  { ssr: false },
);
const NyseSmidAgent = dynamic(() => import("@/components/NyseSmidAgent"), {
  ssr: false,
});

type AppTab =
  | "agent"
  | "institutional"
  | "nyse_smid"
  | "alpha"
  | "sp500"
  | "indicators"
  | "multibagger";

const TABS: { id: AppTab; label: string }[] = [
  { id: "agent", label: "Agent Bot" },
  { id: "institutional", label: "Institutional Scanner" },
  { id: "nyse_smid", label: "NYSE SMID Agent" },
  { id: "alpha", label: "Alpha Candidates" },
  { id: "sp500", label: "S&P 500 Dashboard" },
  { id: "indicators", label: "Market Indicators" },
  { id: "multibagger", label: "US Multibagger Scanner" },
];

export default function Page() {
  const [tab, setTab] = useState<AppTab>("alpha");
  const [view, setView] = useState<EvidenceView | "legacy">("today");
  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get("view");
    if (
      ["today", "journal", "models", "data", "legacy"].includes(requested ?? "")
    ) {
      setView(requested as EvidenceView | "legacy");
    }
  }, []);

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <nav className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-2 px-4 py-3">
          {(
            [
              { id: "today", label: "Today" },
              { id: "journal", label: "Portfolio & Journal" },
              { id: "models", label: "Model Health" },
              { id: "data", label: "Data Health" },
            ] as { id: EvidenceView; label: string }[]
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setView(t.id)}
              aria-current={view === t.id ? "page" : undefined}
              className={clsx(
                "rounded-md px-3 py-2 text-sm font-medium transition-colors",
                view === t.id
                  ? "bg-slate-100 text-slate-900"
                  : "text-slate-300 hover:bg-slate-800 hover:text-slate-100",
              )}
            >
              {t.label}
            </button>
          ))}
          <label className="ml-auto flex min-w-0 items-center gap-2 text-xs text-slate-400">
            Market tools
            <select
              aria-label="Market tools"
              value={view === "legacy" ? tab : ""}
              onChange={(e) => {
                if (e.target.value) {
                  setTab(e.target.value as AppTab);
                  setView("legacy");
                }
              }}
              className="max-w-[200px] rounded-md border border-slate-700 bg-slate-900 px-2 py-2 text-sm text-slate-200"
            >
              <option value="" disabled>
                Select view
              </option>
              {TABS.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      </nav>

      {view !== "legacy" ? (
        <EvidenceWorkspace view={view} />
      ) : (
        <>
          <div className="mx-auto max-w-[1600px] border-b border-amber-800/50 px-4 py-3 text-xs text-amber-200">
            Legacy research tools. Scores, targets and option ideas are
            unvalidated heuristics. These views do not approve trades.
          </div>
          {tab === "agent" ? <AgentBot /> : null}
          {tab === "institutional" ? <InstitutionalScanner /> : null}
          {tab === "nyse_smid" ? <NyseSmidAgent /> : null}
          {tab === "alpha" ? <AlphaCandidates /> : null}
          {tab === "sp500" ? <Dashboard /> : null}
          {tab === "indicators" ? <MarketIndicators /> : null}
          {tab === "multibagger" ? <MultibaggerScanner /> : null}
        </>
      )}
    </main>
  );
}
