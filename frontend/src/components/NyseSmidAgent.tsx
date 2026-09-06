"use client";

import { useState } from "react";
import { fetchNyseSmidAgent } from "@/lib/api";
import type { InstitutionalScannerResponse } from "@/lib/types";
import { formatPercent } from "@/lib/format";
import InstitutionalCandidateCard from "@/components/InstitutionalCandidateCard";

export default function NyseSmidAgent() {
  const [data, setData] = useState<InstitutionalScannerResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [limit, setLimit] = useState(20);
  const [minScore, setMinScore] = useState(65);
  const [riskMode, setRiskMode] = useState<"balanced" | "aggressive" | "defensive">("balanced");
  const [regime, setRegime] = useState<"auto" | "risk_on" | "neutral" | "risk_off">("auto");
  const [tickerInput, setTickerInput] = useState("");

  const load = async (refresh = false) => {
    setLoading(true);
    setError(null);
    try {
      const tickers = tickerInput.trim() 
        ? tickerInput.split(/[,\s]+/).filter(t => t.length > 0)
        : undefined;
      
      const result = await fetchNyseSmidAgent({
        tickers,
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

  const takeCandidates = data?.candidates.filter((c) => c.tradeGate.decision === "TAKE") ?? [];
  const passCandidates = data?.candidates.filter((c) => c.tradeGate.decision === "PASS") ?? [];

  return (
    <div className="mx-auto max-w-[1600px] space-y-6 px-4 py-6">
      {/* Header */}
      <div className="flex flex-col gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-100">NYSE SMID Agent</h1>
          <p className="mt-1 text-sm text-slate-400">
            Institutional scanner for NYSE-listed small-mid cap stocks ($100M-$2B market cap)
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Exchange: NYSE • Cap Range: $100M-$2B • Reuses S&P 500 data pipeline
          </p>
        </div>
      </div>

      {/* Controls */}
      <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
        <div className="mb-4">
          <label className="mb-2 block text-sm font-medium text-slate-300">
            Ticker List (optional)
          </label>
          <div className="flex gap-2">
            <input
              type="text"
              value={tickerInput}
              onChange={(e) => setTickerInput(e.target.value)}
              placeholder="e.g., AAPL, MSFT, GOOGL (leave empty to scan all)"
              className="flex-1 rounded border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-100 placeholder-slate-500"
            />
            <button
              onClick={() => load(true)}
              disabled={loading}
              className="rounded-md bg-emerald-600 px-6 py-2 text-sm font-medium text-white transition-colors hover:bg-emerald-700 disabled:opacity-50"
            >
              {loading ? "Running..." : "Run Agent"}
            </button>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Enter specific tickers or leave empty to scan the entire NYSE SMID universe
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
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
      </div>

      {error && (
        <div className="rounded-lg border border-red-800 bg-red-950/50 p-4">
          <p className="text-sm text-red-400">{error}</p>
        </div>
      )}

      {data?.meta.status === "error" && (
        <div className="rounded-lg border border-red-800 bg-red-950/50 p-4">
          <p className="text-sm font-medium text-red-300">{data.meta.error ?? "The scan could not be completed."}</p>
          {(data.meta.warnings ?? []).map((warning) => (
            <p key={warning} className="mt-1 text-xs text-red-400">{warning}</p>
          ))}
        </div>
      )}

      {data && (
        <>
          {/* Universe Info */}
          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
            <h2 className="mb-3 text-lg font-bold text-slate-100">Universe Info</h2>
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <div>
                <p className="text-xs text-slate-400">Universe</p>
                <p className="text-sm font-medium text-slate-100">{String(data.meta.universe ?? "NYSE SMID")}</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Exchange</p>
                <p className="text-sm font-medium text-slate-100">NYSE</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Cap Range</p>
                <p className="text-sm font-medium text-slate-100">$100M - $2B</p>
              </div>
              <div>
                <p className="text-xs text-slate-400">Names Scanned</p>
                <p className="text-sm font-medium text-slate-100">{data.meta.computed || 0}</p>
              </div>
            </div>
          </div>

          {/* Market Regime */}
          <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
            <h2 className="mb-3 text-lg font-bold text-slate-100">Market Regime</h2>
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <div>
                <p className="text-xs text-slate-400">State</p>
                <p className="text-sm font-medium text-slate-100">
                  {data.marketRegime.effectiveState?.replace("_", " ")}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-400">SPY Trend</p>
                <p className="text-sm font-medium text-slate-100">
                  {data.marketRegime.spyTrend?.replace("_", " ")}
                </p>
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
                Candidates that pass all evidence gates; verify the live quote and liquidity before acting.
              </p>
            </div>
            <div className="rounded-lg border border-slate-700 bg-slate-800/30 p-4">
              <h3 className="mb-2 text-lg font-bold text-slate-400">PASS ({passCandidates.length})</h3>
              <p className="text-sm text-slate-300">
                Ideas below the institutional-grade threshold.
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
        </>
      )}

      {!data && !loading && !error && (
        <div className="py-12 text-center">
          <p className="text-slate-400">Click "Run Agent" to scan NYSE SMID stocks</p>
        </div>
      )}
    </div>
  );
}
