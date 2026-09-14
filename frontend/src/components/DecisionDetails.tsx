import { Check, Minus } from "lucide-react";
import { pct, type Observation } from "@/lib/evidence";

export function decisionColor(action: string) {
  return action === "LONG SETUP" ? "text-emerald-300" :
    action === "AVOID" || action === "DATA BLOCKED" ? "text-rose-300" : "text-amber-300";
}

export function money(value: number | null | undefined) {
  return value == null ? "Unavailable" : `$${value.toFixed(2)}`;
}

export default function DecisionDetails({ row }: { row: Observation }) {
  return (
    <div className="space-y-5 text-sm">
      <div>
        <strong className={decisionColor(row.action)}>{row.action}</strong>
        <span className="ml-3 text-xs text-slate-400">Paper research / {row.asOf ?? "Missing prices"}</span>
        <p className="mt-2 text-slate-300">{row.reason}</p>
      </div>
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <div><div className="text-xs text-slate-400">63-session excess / SPY</div>{pct(row.relativeStrengthPct)}</div>
        <div><div className="text-xs text-slate-400">Annualized volatility</div>{pct(row.volatilityPct)}</div>
        <div><div className="text-xs text-slate-400">Daily ATR</div>{pct(row.atrPct)}</div>
        <div><div className="text-xs text-slate-400">Risk-adjusted strength rank</div>{row.strengthRank ?? "Unavailable"}</div>
      </div>
      <ul className="space-y-2 border-y border-slate-800 py-4">
        {row.checks.map((check) => (
          <li key={check.key} className="flex items-start gap-2">
            {check.passed ? <Check size={16} className="mt-0.5 shrink-0 text-emerald-300" aria-label="Passed" /> :
              <Minus size={16} className="mt-0.5 shrink-0 text-amber-300" aria-label="Not met" />}
            <span className="text-slate-300">{check.label}</span>
          </li>
        ))}
      </ul>
      {row.plan && (
        <div>
          <h3 className="mb-3 font-medium">Paper entry scenario / {row.plan.horizonDays} sessions</h3>
          <p className="mb-3 text-xs text-slate-400">Based on {row.asOf} close {money(row.plan.referencePrice)}, not a live quote.</p>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div><div className="text-xs text-slate-400">Entry range</div>{money(row.plan.entryLow)} to {money(row.plan.entryHigh)}</div>
            <div><div className="text-xs text-slate-400">Stop reference</div>{money(row.plan.stop)}</div>
            <div><div className="text-xs text-slate-400">Target 1 / 2</div>{money(row.plan.target1)} / {money(row.plan.target2)}</div>
            <div><div className="text-xs text-slate-400">Net reward / risk at target 2</div>{row.plan.netRewardRisk.toFixed(2)}R</div>
          </div>
          <p className="mt-3 text-xs text-slate-400">Planned risk {pct(row.plan.riskPct)} at the entry ceiling; {row.plan.costBps} bps estimated round-trip costs.</p>
          <ul className="mt-2 list-inside list-disc space-y-1 text-xs text-slate-400">{row.plan.conditions.map((c) => <li key={c}>{c}</li>)}</ul>
        </div>
      )}
      {row.history && (
        <div className="border-t border-slate-800 pt-4">
          <h3 className="font-medium">Historical setup diagnostic / {row.history.status}</h3>
          <div className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div><div className="text-xs text-slate-400">Non-overlapping observations</div>{row.history.samples}</div>
            <div><div className="text-xs text-slate-400">Average net return / 21 sessions</div>{pct(row.history.netReturnPct)}</div>
            <div><div className="text-xs text-slate-400">Average net excess / SPY</div>{pct(row.history.netExcessPct)}</div>
            <div><div className="text-xs text-slate-400">Historical SPY beat rate</div>{pct(row.history.hitRatePct)}</div>
          </div>
          <p className="mt-3 text-xs text-slate-400">Before {row.history.holdoutStart ?? "reserved holdout"}. {row.history.skipped} incomplete outcome windows skipped. Not a calibrated probability.</p>
          <details className="mt-2 text-xs text-slate-400"><summary className="cursor-pointer">Diagnostic limitations</summary>
            <ul className="mt-2 list-inside list-disc space-y-1">{row.history.limitations?.map((l) => <li key={l}>{l}</li>)}</ul>
          </details>
        </div>
      )}
      <p className="border-l-2 border-amber-600 pl-3 text-xs text-amber-200">Live approval withheld: {row.liveBlockers.join(". ")}.</p>
    </div>
  );
}
