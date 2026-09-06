"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  evidenceRequest,
  pct,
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
  useEffect(() => {
    let cancelled = false;
    setData(null);
    setError("");
    evidenceRequest<TickerEvidenceData>(`/ticker/${encodeURIComponent(ticker)}`)
      .then((result) => {
        if (!cancelled) setData(result);
      })
      .catch(() => {
        if (!cancelled) setError("Stored evidence is unavailable");
      });
    return () => {
      cancelled = true;
    };
  }, [ticker]);
  return (
    <section className="mt-5 border-y border-slate-700 py-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold">Forecast evidence</h2>
        <strong className="text-sm text-amber-300">NO TRADE</strong>
      </div>
      <p className="mt-2 text-sm text-slate-400">
        {error ||
          (data ? data.reasons.join(". ") + "." : "Loading stored evidence...")}
      </p>
      {data?.observation && (
        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm">
          <span>
            Snapshot: {data.observation.asOf}
            {data.stale ? " (stale)" : ""}
          </span>
          <span>
            12-1 momentum: {pct(data.observation.features.momentum_12_1 * 100)}
          </span>
          <span>Rank: {data.observation.rank}</span>
        </div>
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
