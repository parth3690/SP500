"use client";

import { useState } from "react";

import { formatNumber, formatPercent, formatPrice } from "@/lib/format";
import type { InstitutionalCandidate } from "@/lib/types";

function nullablePercent(value: number | null): string {
  return value == null ? "N/A" : formatPercent(value);
}

export default function InstitutionalCandidateCard({ candidate }: { candidate: InstitutionalCandidate }) {
  const [expanded, setExpanded] = useState(false);
  const isTake = candidate.tradeGate.decision === "TAKE";

  return (
    <article
      className={`rounded-lg border p-4 transition-colors ${
        isTake ? "border-emerald-700 bg-emerald-950/20" : "border-slate-700 bg-slate-800/30"
      }`}
    >
      <div className="mb-3 flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-lg font-bold text-slate-100">{candidate.ticker}</h3>
            <span className={`rounded px-2 py-1 text-xs font-bold ${isTake ? "bg-emerald-600 text-white" : "bg-slate-700 text-slate-300"}`}>
              {candidate.tradeGate.decision}
            </span>
          </div>
          <p className="text-sm text-slate-400">{candidate.companyName}</p>
          <p className="text-xs text-slate-500">{candidate.sector} · Price date {candidate.priceDate}</p>
        </div>
        <div className="text-right">
          <p className="text-2xl font-bold text-slate-100">{formatPrice(candidate.currentPrice)}</p>
          <p className="text-sm text-slate-400">Alpha score {formatNumber(candidate.alphaScore)}</p>
        </div>
      </div>

      <div className="mb-3 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <Metric label="Evidence score" value={`${formatNumber(candidate.confidence.confidence)}%`} accent={candidate.confidence.trustworthy} />
        <Metric label="Backtest win rate" value={nullablePercent(candidate.backtest.winRate)} />
        <Metric label="Alpha vs SPY" value={nullablePercent(candidate.backtest.alphaAvgReturn)} accent={(candidate.backtest.alphaAvgReturn ?? 0) > 0} />
        <Metric label="Independent samples" value={String(candidate.backtest.sampleSize)} />
      </div>

      <div className="mb-3 rounded-md bg-slate-900/50 p-3">
        <p className="mb-2 text-xs font-bold text-slate-400">Trade plan</p>
        <div className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-4">
          <PlanValue label="Action" value={candidate.tradePlan.action} />
          <PlanValue label="Entry" value={formatPrice(candidate.tradePlan.entry)} />
          {candidate.tradePlan.stop != null ? <PlanValue label="Stop" value={formatPrice(candidate.tradePlan.stop)} tone="risk" /> : null}
          {candidate.tradePlan.target1 != null ? <PlanValue label="Target" value={formatPrice(candidate.tradePlan.target1)} tone="reward" /> : null}
        </div>
      </div>

      <div className="mb-3">
        <p className="mb-1 text-xs font-bold text-slate-400">Gate decision</p>
        <ul className="space-y-1">
          {candidate.tradeGate.reasons.map((reason) => (
            <li key={reason} className="text-xs text-slate-300">{reason}</li>
          ))}
        </ul>
      </div>

      <button
        type="button"
        onClick={() => setExpanded((value) => !value)}
        className="text-xs font-medium text-slate-400 hover:text-slate-200"
        aria-expanded={expanded}
      >
        {expanded ? "Hide details" : "Show details"}
      </button>

      {expanded ? (
        <div className="mt-4 space-y-4 border-t border-slate-700 pt-4">
          <div>
            <h4 className="mb-2 text-sm font-bold text-slate-300">Backtest evidence</h4>
            <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
              <Detail label="Average return" value={nullablePercent(candidate.backtest.avgReturn)} />
              <Detail label="Median return" value={nullablePercent(candidate.backtest.medianReturn)} />
              <Detail label="Benchmark average" value={nullablePercent(candidate.backtest.benchmarkAvgReturn)} />
              <Detail label="Alpha dispersion" value={nullablePercent(candidate.backtest.alphaStd)} />
              <Detail label="Max drawdown" value={nullablePercent(candidate.backtest.maxDrawdown)} tone="risk" />
              <Detail label="Sampling" value={candidate.backtest.overlappingSamples ? "Overlapping" : "Non-overlapping"} />
            </div>
          </div>

          <div>
            <h4 className="mb-2 text-sm font-bold text-slate-300">Stress scenarios</h4>
            <div className="space-y-2">
              {Object.entries(candidate.simulation.scenarios).map(([name, scenario]) => (
                <div key={name} className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="capitalize text-slate-400">{name.replace("_", " ")}</span>
                  <span className="text-slate-100">Win {formatNumber(scenario.winRate)}% · Avg alpha {formatPercent(scenario.avgReturn)}</span>
                  <span className={scenario.survives ? "text-emerald-400" : "text-red-400"}>
                    {scenario.survives ? "Survives" : "Fails"}
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div>
            <h4 className="mb-2 text-sm font-bold text-slate-300">Evidence assessment</h4>
            <p className="text-xs text-slate-400">{candidate.confidence.reason}</p>
          </div>
        </div>
      ) : null}
    </article>
  );
}

function Metric({ label, value, accent = false }: { label: string; value: string; accent?: boolean }) {
  return (
    <div>
      <p className="text-xs text-slate-400">{label}</p>
      <p className={`text-sm font-bold ${accent ? "text-emerald-400" : "text-slate-100"}`}>{value}</p>
    </div>
  );
}

function PlanValue({ label, value, tone }: { label: string; value: string; tone?: "risk" | "reward" }) {
  const color = tone === "risk" ? "text-red-400" : tone === "reward" ? "text-emerald-400" : "text-slate-100";
  return <div><span className="text-slate-500">{label}:</span> <span className={`font-medium ${color}`}>{value}</span></div>;
}

function Detail({ label, value, tone }: { label: string; value: string; tone?: "risk" }) {
  return <div><span className="text-slate-500">{label}:</span> <span className={tone === "risk" ? "text-red-400" : "text-slate-100"}>{value}</span></div>;
}
