"use client";

import { useState, useEffect } from "react";
import { fetchInstitutionalScanner } from "@/lib/api";
import type { InstitutionalScannerResponse } from "@/lib/types";
import { formatNumber, formatPercent, formatPrice } from "@/lib/format";
import InstitutionalCandidateCard from "@/components/InstitutionalCandidateCard";

export default function InstitutionalScanner() {
  const [data, setData] = useState<InstitutionalScannerResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [limit, setLimit] = useState(20);
  const [minScore, setMinScore] = useState(65);
  const [riskMode, setRiskMode] = useState<"balanced" | "aggressive" | "defensive">("balanced");
  const [regime, setRegime] = useState<"auto" | "risk_on" | "neutral" | "risk_off">("auto");

  const load = async (refresh = false) => {
    setLoading(true);
    setError(null);
    try {
      const result = await fetchInstitutionalScanner({
        limit,
        minScore,
        riskMode,
        regime,
        refresh,
      });
      setData(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [limit, minScore, riskMode, regime]);

  const takeCandidates = data?.candidates.filter((c) => c.tradeGate.decision === "TAKE") ?? [];
  const passCandidates = data?.candidates.filter((c) => c.tradeGate.decision === "PASS") ?? [];

  return (
    <div className="mx-auto max-w-[1600px] space-y-6 px-4 py-6">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">Institutional-Grade Scanner</h1>
          <p className="mt-1 text-sm text-slate-400">
            Non-overlapping backtests • Parametric stress tests • Evidence score • Hard trade gate
          </p>
        </div>
        <button
          onClick={() => load(true)}
          disabled={loading}
          className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-emerald-700 disabled:opacity-50"
        >
          {loading ? "Loading..." : "Refresh"}
        </button>
      </div>

      {/* Convexity Alerts */}
      {data && data.convexityAlerts.length > 0 && (
        <div className="rounded-lg border-2 border-amber-500 bg-amber-950/50 p-4">
          <div className="mb-2 flex items-center gap-2">
            <h2 className="text-lg font-bold text-amber-400">High-Convexity Opportunities Detected</h2>
          </div>
          <div className="space-y-3">
            {data.convexityAlerts.map((alert) => (
              <div key={alert.ticker} className="rounded-md bg-slate-900/50 p-3">
                <div className="mb-1 flex items-start justify-between">
                  <div>
                    <span className="font-bold text-amber-400">{alert.ticker}</span>
                    <span className="ml-2 text-sm text-slate-400">{alert.type}</span>
                  </div>
                  <div className="text-right">
                    <div className="text-lg font-bold text-amber-400">{alert.probability}% probability</div>
                    <div className="text-xs text-slate-400">{alert.expectedReturn} return potential</div>
                  </div>
                </div>
                <p className="text-sm text-slate-300">{alert.message}</p>
                <div className="mt-2 flex flex-wrap gap-4 text-xs text-slate-400">
                  <span>Stock Move Required: {formatPercent(alert.requiredStockMove)}</span>
                  <span>Current Price: {formatPrice(alert.currentPrice)}</span>
                  <span>Volatility: {formatPercent(alert.volatility)}</span>
                  <span>Alpha Score: {formatNumber(alert.alphaScore)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Controls */}
      <div className="grid grid-cols-1 gap-4 rounded-lg border border-slate-800 bg-slate-900/50 p-4 sm:grid-cols-4">
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-400">Limit</label>
          <input
            type="number"
            min={5}
            max={50}
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            className="w-full rounded border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-100"
          />
        </div>
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-400">Min Alpha Score</label>
          <input
            type="number"
            min={0}
            max={100}
            step={5}
            value={minScore}
            onChange={(e) => setMinScore(Number(e.target.value))}
            className="w-full rounded border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-100"
          />
        </div>
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-400">Risk Mode</label>
          <select
            value={riskMode}
            onChange={(e) => setRiskMode(e.target.value as typeof riskMode)}
            className="w-full rounded border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-100"
          >
            <option value="balanced">Balanced</option>
            <option value="aggressive">Aggressive</option>
            <option value="defensive">Defensive</option>
          </select>
        </div>
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-400">Market Regime</label>
          <select
            value={regime}
            onChange={(e) => setRegime(e.target.value as typeof regime)}
            className="w-full rounded border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-100"
          >
            <option value="auto">Auto</option>
            <option value="risk_on">Risk On</option>
            <option value="neutral">Neutral</option>
            <option value="risk_off">Risk Off</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-800 bg-red-950/50 p-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {loading && !data && (
        <div className="py-12 text-center">
          <p className="text-slate-400">Loading institutional scanner...</p>
        </div>
      )}

      {data && (
        <>
          {/* Market Regime Summary */}
          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
            <h2 className="mb-3 text-lg font-bold text-slate-100">Market Regime</h2>
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <div>
                <p className="text-xs text-slate-400">State</p>
                <p className="text-sm font-medium text-slate-100">{data.marketRegime.effectiveState.replace("_", " ")}</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">SPY Trend</p>
                <p className="text-sm font-medium text-slate-100">{data.marketRegime.spyTrend.replace("_", " ")}</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">SPY Drawdown</p>
                <p className="text-sm font-medium text-slate-100">
                  {data.marketRegime.spyDrawdownPct != null ? formatPercent(data.marketRegime.spyDrawdownPct) : "N/A"}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Risk Mode</p>
                <p className="text-sm font-medium text-slate-100">{data.marketRegime.riskMode}</p>
              </div>
            </div>
          </div>

          {/* Trade Gate Summary */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className="rounded-lg border border-emerald-800 bg-emerald-950/30 p-4">
              <h3 className="mb-2 text-lg font-bold text-emerald-400">TAKE ({takeCandidates.length})</h3>
              <p className="text-sm text-slate-300">
                Candidates that pass every evidence threshold. Always confirm the current quote and liquidity
                before acting.
              </p>
            </div>
            <div className="rounded-lg border border-slate-700 bg-slate-800/30 p-4">
              <h3 className="mb-2 text-lg font-bold text-slate-400">PASS ({passCandidates.length})</h3>
              <p className="text-sm text-slate-300">
                Ideas that don't meet the institutional-grade threshold. May have weak backtests,
                insufficient samples, or failed simulation validation.
              </p>
            </div>
          </div>

          {/* TAKE Candidates */}
          {takeCandidates.length > 0 && (
            <div>
              <h2 className="mb-4 text-xl font-bold text-emerald-400">TAKE - High-Confidence Trades</h2>
              <div className="space-y-4">
                {takeCandidates.map((candidate) => (
                  <InstitutionalCandidateCard key={candidate.ticker} candidate={candidate} />
                ))}
              </div>
            </div>
          )}

          {/* PASS Candidates */}
          {passCandidates.length > 0 && (
            <div>
              <h2 className="mb-4 text-xl font-bold text-slate-400">PASS - Below Threshold</h2>
              <div className="space-y-4">
                {passCandidates.map((candidate) => (
                  <InstitutionalCandidateCard key={candidate.ticker} candidate={candidate} />
                ))}
              </div>
            </div>
          )}

          {/* Meta Info */}
          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
            <h3 className="mb-2 text-sm font-bold text-slate-400">Scanner Metadata</h3>
            <div className="space-y-1 text-xs text-slate-500">
              <p>Version: {data.meta.scannerVersion}</p>
              <p>Backtest: {data.meta.backtestHorizon}</p>
              <p>Sampling: {data.meta.backtestSampling ?? "Non-overlapping 20-session outcomes"}</p>
              <p>Scenarios: {data.meta.simulationScenarios?.join(", ") || "N/A"}</p>
              {data.meta.tradeGate ? (
                <p>
                  Gate: Evidence ≥ {data.meta.tradeGate.minConfidence}%, Win Rate ≥{" "}
                  {data.meta.tradeGate.minWinRate}%, Sample ≥ {data.meta.tradeGate.minSampleSize}, Alpha ≥{" "}
                  {data.meta.tradeGate.minAlphaVsBenchmark}%
                </p>
              ) : null}
              {data.meta.convexityAlert?.enabled ? (
                <p>
                  Convexity Alert: P ≥ {data.meta.convexityAlert.minProbability}%, Return ≥{" "}
                  {data.meta.convexityAlert.minReturn}
                </p>
              ) : (
                <p>Options convexity: Disabled until a live options-chain source is available.</p>
              )}
              <p>Returned: {data.meta.returned ?? 0} of {data.meta.computed ?? 0} computed</p>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
