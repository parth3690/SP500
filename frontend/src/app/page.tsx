"use client";

import { Suspense } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import clsx from "clsx";
import { homeView } from "@/lib/navigation";
import MarketTabs from "@/components/MarketTabs";

const EvidenceWorkspace = dynamic(() => import("@/components/EvidenceWorkspace"), { ssr: false });
const Dashboard = dynamic(() => import("@/components/Dashboard"), { ssr: false });
const MarketIndicators = dynamic(() => import("@/components/MarketIndicators"), { ssr: false });
const MultibaggerScanner = dynamic(() => import("@/components/MultibaggerScanner"), { ssr: false });
const AlphaCandidates = dynamic(() => import("@/components/AlphaCandidates"), { ssr: false });
const AgentBot = dynamic(() => import("@/components/AgentBot"), { ssr: false });
const InstitutionalScanner = dynamic(() => import("@/components/InstitutionalScanner"), { ssr: false });
const NyseSmidAgent = dynamic(() => import("@/components/NyseSmidAgent"), { ssr: false });

function HomeWorkspace() {
  const view = homeView(useSearchParams());
  const report = view === "models" || view === "data";
  const evidence = view === "today" || view === "journal" || report;

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      {report && (
        <div className="mx-auto max-w-[1600px] border-b border-slate-800 px-4 py-3">
          <div className="mb-2 flex items-center gap-2 text-xs text-slate-400">
            <Link href="/" className="hover:text-white">S&P 500</Link>
            <span aria-hidden="true">/</span><span>System reports</span>
          </div>
          <nav aria-label="System reports" className="flex gap-4 text-sm">
            {([{ id: "models", label: "Model Health" }, { id: "data", label: "Data Health" }] as const).map(item => (
              <Link key={item.id} href={`/?view=${item.id}`} prefetch={false}
                aria-current={view === item.id ? "page" : undefined}
                className={clsx("border-b-2 py-1", view === item.id ? "border-sky-400 text-white" : "border-transparent text-slate-400 hover:text-white")}>
                {item.label}
              </Link>
            ))}
          </nav>
        </div>
      )}
      {evidence ? <EvidenceWorkspace view={view as "today" | "journal" | "models" | "data"} /> : (
        <>
          <div className="mx-auto max-w-[1600px] border-b border-amber-800/50 px-4 py-2 text-xs text-amber-200">
            Research scores, targets and option ideas are unvalidated heuristics, not trade approvals.
          </div>
          {view === "sp500" && <><MarketTabs market="sp500" /><Dashboard key="sp500" /></>}
          {view === "alpha" && <AlphaCandidates />}
          {view === "agent" && <AgentBot />}
          {view === "institutional" && <InstitutionalScanner />}
          {view === "nyse_smid" && <NyseSmidAgent />}
          {view === "indicators" && <MarketIndicators />}
          {view === "multibagger" && <MultibaggerScanner />}
        </>
      )}
    </main>
  );
}

export default function Page() {
  return <Suspense fallback={<div className="p-4 text-sm text-slate-400" role="status">Loading workspace...</div>}><HomeWorkspace /></Suspense>;
}
