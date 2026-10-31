import { apiBaseUrl } from "@/lib/api";

export type EvidenceView = "today" | "journal" | "models" | "data";
export type Observation = {
  ticker: string;
  name: string;
  sector: string;
  price: number | null;
  rank: number;
  asOf: string | null;
  features: {
    momentum_12_1: number;
    reversal_21: number;
    high_252: number;
    trend_63_vol: number;
  } | null;
  dataVersion: string;
  action: string;
  reason: string;
  decisionId: string;
  decisionVersion: string;
  strengthRank: number | null;
  relativeStrengthPct: number | null;
  volatilityPct: number | null;
  atrPct: number | null;
  liveBlockers: string[];
  checks: { key: string; label: string; passed: boolean }[];
  history: {
    status: string;
    samples: number;
    netReturnPct: number | null;
    netExcessPct: number | null;
    hitRatePct: number | null;
    holdoutStart?: string;
    limitations?: string[];
    skipped: number;
  } | null;
  plan: {
    referencePrice: number;
    entryLow: number;
    entryHigh: number;
    stop: number;
    target1: number;
    target2: number;
    riskPct: number;
    netRewardRisk: number;
    costBps: number;
    horizonDays: number;
    conditions: string[];
  } | null;
};
export type Quality = {
  ticker: string;
  status: string;
  rows: number;
  asOf: string | null;
  issues: string[];
};
export type DecisionSummary = Pick<Observation,
  "ticker" | "name" | "sector" | "price" | "rank" | "asOf" | "dataVersion" |
  "action" | "reason" | "decisionId" | "relativeStrengthPct"
> & {
  history: Pick<NonNullable<Observation["history"]>, "status" | "samples" | "netExcessPct"> | null;
  plan: Pick<NonNullable<Observation["plan"]>, "entryLow" | "entryHigh" | "stop" | "target2"> | null;
};
export type Snapshot = {
  id: string;
  createdAt: string;
  asOf: string;
  source: string;
  coveragePct: number;
  scope: string;
  requested: number;
  available: number;
  ready: number;
  barCount: number;
  symbols: Quality[];
  limitations: string[];
};
export type Trial = {
  id: string;
  createdAt: string;
  name: string;
  verdict: string;
  params: {
    horizonDays: number;
    dataVersion: string;
    topK: number;
    costs: Record<string, number>;
  };
  metrics: {
    samples: number;
    grossReturnPct: number | null;
    netReturnPct: number | null;
    netExcessPct: number | null;
    hitRatePct: number | null;
    hitRateInterval: number[] | null;
    netSharpe: number | null;
    maxDrawdownPct: number | null;
  };
  limitations: string[];
  dataset: { universeSize: number; scope: string; asOf: string; id: string };
  periods?: {
    entrySession: string;
    exitSession: string;
    gross: number;
    net: number;
    benchmark: number;
  }[];
};
export type Evidence = {
  action: string;
  reasons: string[];
  decisions: {
    status: string;
    counts: Record<string, number>;
    regime: string;
    version: string;
    evaluatedAt: string | null;
  };
  today: DecisionSummary[];
  dataHealth: {
    status: string;
    expectedSession: string;
    snapshot: Snapshot | null;
    repairReceipts?: {id:string;ticker:string;createdAt:string;classification:string[];adopted:boolean;reason:string|null;
      checks:{provider:string;quality?:{status:string;asOf:string|null;rows:number;issues:string[]};reason?:string}[];
      sources:{id:string;provider:string;sourceUrl:string;createdAt:string;status:string;reason:string|null}[]}[];
  };
  modelHealth: {
    forecastCount: number;
    scoredCount: number;
    pendingCount: number;
    promotedModels: number;
    note: string;
    modelVersion: string;
    horizons: {
      horizonDays: number;
      scored: number;
      independentBlocks: number;
      netExcessPct: number | null;
      hitRatePct: number | null;
      hitRateInterval: number[] | null;
    }[];
  };
  jobs: {
    id: string;
    command: string;
    status: string;
    detail: string;
    created_at: string;
    result: Record<string, unknown> | null;
  }[];
  trials: Trial[];
  trialCount: number;
  holdoutStart: string;
  holdoutTouched: boolean;
};
export type Forecast = {
  id: string;
  ticker: string;
  createdAt: string;
  asOf: string;
  horizonDays: number;
  entrySession: string;
  exitSession: string;
  action: string;
  dataVersion: string;
  modelVersion: string;
  notes: { id: string; note: string; decision: string; createdAt: string }[];
  outcome: {
    netExcessPct: number;
    netReturnPct: number;
    entryPrice: number;
    exitPrice: number;
    maePct: number;
    mfePct: number;
  } | null;
};
export type Lineage = {
  id: string;
  edges: {
    id: string;
    from_type: string;
    from_id: string;
    relation: string;
    to_type: string;
    to_id: string;
    metadata: Record<string, unknown>;
  }[];
};

export async function evidenceRequest<T>(
  path = "",
  body?: unknown,
): Promise<T> {
  const response = await fetch(`${apiBaseUrl()}/api/v1/evidence${path}`, {
    cache: "no-store",
    method: body === undefined ? "GET" : "POST",
    headers:
      body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail;
    throw new Error(
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail
              .map((d: { msg?: string }) => d.msg ?? "Invalid input")
              .join("; ")
          : `Evidence service unavailable (${response.status})`,
    );
  }
  return payload as T;
}

export function pct(value: number | null | undefined, digits = 2): string {
  return value == null ? "Unavailable" : `${value.toFixed(digits)}%`;
}
