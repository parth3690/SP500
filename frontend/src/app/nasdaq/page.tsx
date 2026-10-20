"use client";

import dynamic from "next/dynamic";
import MarketTabs from "@/components/MarketTabs";
const Dashboard = dynamic(() => import("@/components/Dashboard"), { ssr: false });

export default function NasdaqPage() {
  return <main className="min-h-screen">
    <p className="mx-auto max-w-[1600px] border-b border-amber-800/50 px-4 py-2 text-xs text-amber-200">
      Research scores, targets and option ideas are unvalidated heuristics, not trade approvals.
    </p>
    <MarketTabs market="nasdaq100" /><Dashboard key="nasdaq100" market="nasdaq100" />
  </main>;
}
