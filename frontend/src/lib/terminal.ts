import { apiBaseUrl } from "./api";
import type { Evidence, Observation, Quality, Snapshot } from "./evidence";

export type Method = { title: string; version: string; measures: string; why: string; inputs: string; formula: string;
  interpretation: string; limitations: string[]; dependencies: string[]; validation: string; references: { label: string; url: string }[] };
export type TerminalContext = {
  schemaVersion: string; generatedAt: string; snapshot: (Snapshot & { universe: string[] }) | null; expectedSession: string;
  universe: string[]; ranks: (Pick<Observation, "ticker" | "name" | "sector" | "price" | "asOf" | "strengthRank" | "relativeStrengthPct" | "volatilityPct" | "action" | "reason"> & { scopeRank: number | null })[];
  sectors: { sector: string; members: string[]; evaluated: number; meanExcessPct: number | null }[]; quality: Quality[];
  regime: string; trendParticipationPct: number | null; evaluated: number; requested: number; missing: string[];
  status: string; tradeAction: string; probability: null; reasons: string[]; modelHealth: Evidence["modelHealth"];
  methods: Record<string, Method>; glossary: Record<string, string>; costs: Record<string, number>;
  holdoutStart: string; holdoutTouched: boolean; studyCount: number; jobs: Evidence["jobs"];
  snapshots: { id: string; asOf: string; createdAt: string; scope: string; coveragePct: number }[];
  rules: SetupRule[];
};
export type SetupRule = { id: string; title: string; formula: string; window: number; threshold: number; mode: string; fields: string[]; parameters: string[]; example: string; limitations: string; version: string; validation: string };
export type Fundamentals = { id: string; ticker: string; createdAt: string; status: string; stale: boolean;
  fields: Record<string, { value: number | null; source: string; sourceAsOf: null; availableAt: null }> };
export type TerminalTicker = { ticker: string; dataVersion: string; asOf: string | null; status: string; price: number | null;
  chart: { session: string; close: number | null; sma50: number | null; sma200: number | null; weeklySma200?: number | null; rsi: number | null; macd?: number | null; signal?: number | null; histogram?: number | null; liquidityDollarVolume20?: number | null }[];
  chartRules?: { version: string; buyLevel: number | null; buyMet: boolean | null; sellLevel: number | null; sellMet: boolean | null; swingLow: number | null; swingHigh: number | null; lowSession: string | null; highSession: string | null };
  indicators?: { weeklySma200?: number | null; weeklySma200DistancePct?: number | null; weeklySma200AsOf?: string | null; version: string; asOf: string | null; rsi: number | null; macd: number | null; signal: number | null; histogram: number | null; liquidityDollarVolume20: number | null };
  decision: Observation | null; quality: Quality | null; fundamentals: Fundamentals | null;
  options: { status: string; contracts: never[]; missing: string[]; realizedVolatilityPct: number | null } };
export type StudyParams = { dataVersion: string; ticker: string; horizon: number; rule: string; threshold: number; costBps: number;
  window?: number; minGap?: number; targetTicker?: string; mode?: string; excludedYears?: number[]; parity?: string; grouping?: string };
export type StudySummary = { samples: number; grossMeanPct: number | null; netMeanPct: number | null; netMedianPct: number | null; netExcessPct: number | null;
  histogram: { low: number; high: number; count: number }[] };
export type TerminalStudy = { id: string; createdAt: string; params: StudyParams & { holdoutStart: string; version: string };
  status: string; holdoutTouched: boolean; rangeStart: string; rangeEnd: string; baseline: StudySummary; conditional: StudySummary;
  rawEvents: number; pending: number; skipped: number; overlapRemoved: number; upliftPct: number | null;
  periods: { signalSession: string; entrySession: string; exitSession: string; grossPct: number; netPct: number; netExcessPct: number }[];
  seasonality: { month: number; half?: number; samples: number; netMeanPct: number | null; netMedianPct?: number | null }[];
  ruleDefinition: SetupRule; matches: { status: string; queryStart?: string; queryEnd?: string; reason?: string; candidateCount?: number; matches: {signalSession: string; distance: number}[] } | null;
  matchedPaths: { signalSession: string; values: number[] }[]; historicalYears: {year: number; sessions: number; path: number[]}[];
  quant: { asOf: string; rows: {session: string; rule: string; title: string}[] }; targetMissingSessions: number; uncertainty: string;
  bootstrap: { paths: number; blockSessions: number; sourceBlocks: number; startingValue: number;
    cone: { session: number; p10: number; p25: number; p50: number; p75: number; p90: number }[] }; limitations: string[] };

export async function terminalRequest<T>(path: string, signal?: AbortSignal, body?: unknown, prefix = "/api/v1/terminal"): Promise<T> {
  const response = await fetch(`${apiBaseUrl()}${prefix}${path}`, { signal, cache: "no-store", method: body === undefined ? "GET" : "POST",
    ...(body === undefined ? {} : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `Research request failed (${response.status})`);
  if (!data) throw new Error("Research service returned an invalid response");
  return data as T;
}
