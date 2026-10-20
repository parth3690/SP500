import { Suspense } from "react";
import ResearchTerminal from "@/components/ResearchTerminal";

export default function TerminalPage() {
  return <Suspense fallback={<main className="p-6 text-sm text-slate-400">Loading research terminal...</main>}><ResearchTerminal /></Suspense>;
}
