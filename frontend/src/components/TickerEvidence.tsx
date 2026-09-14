"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { RefreshCw } from "lucide-react";
import DecisionDetails from "@/components/DecisionDetails";
import { useEvidenceSync } from "@/lib/useEvidenceSync";
import {
  evidenceRequest,
  type Observation,
  type Quality,
} from "@/lib/evidence";

type TickerEvidenceData = {
  action: string;
  observation: Observation | null;
  dataQuality: Quality | null;
  stale: boolean;
  reasons: string[];
};

export default function TickerEvidence({ ticker }: { ticker: string }) {
  const [data, setData] = useState<TickerEvidenceData | null>(null);
  const [error, setError] = useState("");
  const request = useRef(0);
  const load = useCallback(async () => {
    const id = ++request.current;
    try {
      const result = await evidenceRequest<TickerEvidenceData>(`/ticker/${encodeURIComponent(ticker)}`);
      if (id === request.current) {
        setData(result);
        setError("");
      }
    } catch {
      if (id === request.current) setError("Stored evidence is unavailable");
    }
  }, [ticker]);
  const sync = useEvidenceSync(load);
  useEffect(() => {
    setData(null);
    setError("");
    void load();
    return () => { request.current += 1; };
  }, [load]);
  return (
    <section className="mt-5 border-y border-slate-700 py-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold">Decision evidence</h2>
        <button disabled={sync.busy} onClick={() => void sync.refresh()} title="Refresh decision data" aria-label="Refresh decision data"
          className="rounded-md border border-slate-700 p-2 text-slate-300 hover:bg-slate-800 disabled:opacity-50">
          <RefreshCw size={16} className={sync.busy ? "animate-spin" : ""} />
        </button>
      </div>
      {(error || sync.error) && <p role="alert" className="mt-2 text-sm text-rose-300">{error || sync.error}</p>}
      {sync.state && ["running", "cooldown"].includes(sync.state.status) && (
        <p role="status" className="mt-2 text-sm text-amber-300">{sync.state.detail}</p>
      )}
      {!data?.observation && <p className="mt-2 text-sm text-slate-400">
        {error ||
          (data ? data.reasons.join(". ") + "." : "Loading stored evidence...")}
      </p>}
      {data?.observation && (
        <div className="mt-4"><DecisionDetails row={data.observation} /></div>
      )}
      {data && !data.observation && (
        <p className="mt-2 text-sm text-slate-400">
          {data.dataQuality?.issues.join("; ") ||
            "This ticker has no eligible stored observation."}
        </p>
      )}
      <div className="mt-3 flex gap-5 text-sm">
        <Link className="text-cyan-300 hover:underline" href="/?view=models">
          Model Health
        </Link>
        <Link className="text-cyan-300 hover:underline" href="/?view=data">
          Data Health
        </Link>
      </div>
    </section>
  );
}
