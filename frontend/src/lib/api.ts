import type { MoversResponse, CrossoversResponse, OversoldResponse, OverboughtResponse, WeeklyMaWatchResponse, ResearchData, MultibaggerResponse, MarketConditionsFetchResponse, AlphaCandidatesResponse, AgentBotRunResponse, InstitutionalScannerResponse } from "@/lib/types";

const DEFAULT_BASE_URL = "http://localhost:8000";
export type Market = "sp500" | "nasdaq100" | "custom";
export type DashboardScope = { market?: Market; tickers?: string[]; signal?: AbortSignal };

function dashboardUrl(path: string, scope?: DashboardScope): URL {
  const url = new URL(`${apiBaseUrl()}${path}`);
  if (scope?.market) url.searchParams.set("market", scope.market);
  if (scope?.tickers?.length) url.searchParams.set("tickers", scope.tickers.join(","));
  return url;
}

export async function fetchConstituents(signal?: AbortSignal, scope?: DashboardScope & { refresh?: boolean }): Promise<import("@/lib/types").Constituent[]> {
  const url = dashboardUrl("/api/constituents", scope);
  if (scope?.refresh) url.searchParams.set("refresh", "true");
  const response = await fetch(url, { cache: "no-store", signal });
  const text = await response.text();
  if (!response.ok) throw apiError(text, response.status);
  return parseJson(text, response.status);
}

export function apiBaseUrl(): string {
  return process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ?? DEFAULT_BASE_URL;
}

function parseJson<T>(text: string, status: number): T {
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new Error(`Invalid JSON response (${status})`);
  }
}

function apiError(text: string, status: number): Error {
  try {
    const payload = JSON.parse(text) as { detail?: unknown };
    if (typeof payload.detail === "string") return new Error(payload.detail);
  } catch {
    // Use the raw response below when the server did not return JSON.
  }
  return new Error(text || `API error ${status}`);
}

async function fetchApi(url: string, signal?: AbortSignal): Promise<string> {
  const res = await fetch(url, { cache: "no-store", signal });
  const text = await res.text().catch(() => "");
  if (!res.ok) {
    throw apiError(text, res.status);
  }
  return text;
}

async function fetchApiJson(url: string, body: unknown): Promise<string> {
  const res = await fetch(url, {
    method: "POST",
    cache: "no-store",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const text = await res.text().catch(() => "");
  if (!res.ok) {
    throw apiError(text, res.status);
  }
  return text;
}

export async function fetchMovers(params: DashboardScope & {
  start: string;
  end: string;
  limit: number;
  includeAll: boolean;
  refresh?: boolean;
}): Promise<MoversResponse> {
  const url = dashboardUrl("/api/movers", params);
  url.searchParams.set("start", params.start);
  url.searchParams.set("end", params.end);
  url.searchParams.set("limit", String(params.limit));
  url.searchParams.set("includeAll", String(params.includeAll));
  if (params.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString(), params.signal);
  return parseJson<MoversResponse>(text, 200);
}

export async function fetchCrossovers(params?: DashboardScope & {
  threshold?: number;
  refresh?: boolean;
}): Promise<CrossoversResponse> {
  const url = dashboardUrl("/api/crossovers", params);
  if (params?.threshold != null) url.searchParams.set("threshold", String(params.threshold));
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString(), params?.signal);
  return parseJson<CrossoversResponse>(text, 200);
}

export async function fetchWeeklyMaWatch(params?: DashboardScope & {
  length?: number;
  nearPct?: number;
  refresh?: boolean;
}): Promise<WeeklyMaWatchResponse> {
  const url = dashboardUrl("/api/weekly-ma-watch", params);
  if (params?.length != null) url.searchParams.set("length", String(params.length));
  if (params?.nearPct != null) url.searchParams.set("nearPct", String(params.nearPct));
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString(), params?.signal);
  return parseJson<WeeklyMaWatchResponse>(text, 200);
}

export async function fetchOversold(params?: DashboardScope & {
  threshold?: number;
  refresh?: boolean;
}): Promise<OversoldResponse> {
  const url = dashboardUrl("/api/rsi-oversold", params);
  if (params?.threshold != null) url.searchParams.set("threshold", String(params.threshold));
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString(), params?.signal);
  return parseJson<OversoldResponse>(text, 200);
}

export async function fetchOverbought(params?: DashboardScope & {
  threshold?: number;
  refresh?: boolean;
}): Promise<OverboughtResponse> {
  const url = dashboardUrl("/api/rsi-overbought", params);
  if (params?.threshold != null) url.searchParams.set("threshold", String(params.threshold));
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString(), params?.signal);
  return parseJson<OverboughtResponse>(text, 200);
}

export async function fetchDailyOversold(params?: DashboardScope & {
  threshold?: number;
  refresh?: boolean;
}): Promise<OversoldResponse> {
  const url = dashboardUrl("/api/rsi-daily-oversold", params);
  if (params?.threshold != null) url.searchParams.set("threshold", String(params.threshold));
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString(), params?.signal);
  return parseJson<OversoldResponse>(text, 200);
}

export async function fetchDailyOverbought(params?: DashboardScope & {
  threshold?: number;
  refresh?: boolean;
}): Promise<OverboughtResponse> {
  const url = dashboardUrl("/api/rsi-daily-overbought", params);
  if (params?.threshold != null) url.searchParams.set("threshold", String(params.threshold));
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString(), params?.signal);
  return parseJson<OverboughtResponse>(text, 200);
}

export async function fetchResearch(
  ticker: string,
  params?: { start?: string; end?: string; refresh?: boolean },
): Promise<ResearchData> {
  const base = apiBaseUrl();
  const url = new URL(`${base}/api/research/${encodeURIComponent(ticker.trim().toUpperCase())}`);
  if (params?.start) url.searchParams.set("start", params.start);
  if (params?.end) url.searchParams.set("end", params.end);
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString());
  return parseJson<ResearchData>(text, 200);
}

export async function fetchMultibagger(
  ticker: string,
  params?: { deep?: boolean; refresh?: boolean },
): Promise<MultibaggerResponse> {
  const base = apiBaseUrl();
  const sym = ticker.trim().toUpperCase();
  const url = new URL(`${base}/api/multibagger/${encodeURIComponent(sym)}`);
  if (params?.deep === true) url.searchParams.set("deep", "true");
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString());
  return parseJson<MultibaggerResponse>(text, 200);
}

export async function fetchMarketConditions(params?: { refresh?: boolean }): Promise<MarketConditionsFetchResponse> {
  const base = apiBaseUrl();
  const url = new URL(`${base}/api/market-conditions/fetch`);
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString());
  return parseJson<MarketConditionsFetchResponse>(text, 200);
}

export async function fetchAlphaCandidates(params?: {
  limit?: number;
  minScore?: number;
  sector?: string;
  maxBeta?: number;
  riskMode?: "balanced" | "aggressive" | "defensive";
  regime?: "auto" | "risk_on" | "neutral" | "risk_off";
  enrichTop?: number;
  refresh?: boolean;
}): Promise<AlphaCandidatesResponse> {
  const base = apiBaseUrl();
  const url = new URL(`${base}/api/alpha-candidates`);
  if (params?.limit != null) url.searchParams.set("limit", String(params.limit));
  if (params?.minScore != null) url.searchParams.set("minScore", String(params.minScore));
  if (params?.sector) url.searchParams.set("sector", params.sector);
  if (params?.maxBeta != null) url.searchParams.set("maxBeta", String(params.maxBeta));
  if (params?.riskMode) url.searchParams.set("riskMode", params.riskMode);
  if (params?.regime) url.searchParams.set("regime", params.regime);
  if (params?.enrichTop != null) url.searchParams.set("enrichTop", String(params.enrichTop));
  if (params?.refresh === true) url.searchParams.set("refresh", "true");

  const text = await fetchApi(url.toString());
  return parseJson<AlphaCandidatesResponse>(text, 200);
}

export async function fetchAlphaWatchlist(params: {
  tickers: string[];
  limit?: number;
  minScore?: number;
  maxBeta?: number;
  riskMode?: "balanced" | "aggressive" | "defensive";
  regime?: "auto" | "risk_on" | "neutral" | "risk_off";
  enrichTop?: number;
  refresh?: boolean;
}): Promise<AlphaCandidatesResponse> {
  const base = apiBaseUrl();
  const url = new URL(`${base}/api/alpha-watchlist`);
  const text = await fetchApiJson(url.toString(), {
    tickers: params.tickers,
    limit: params.limit ?? 50,
    minScore: params.minScore ?? 0,
    maxBeta: params.maxBeta,
    riskMode: params.riskMode ?? "balanced",
    regime: params.regime ?? "auto",
    enrichTop: params.enrichTop ?? 8,
    refresh: params.refresh === true,
  });
  return parseJson<AlphaCandidatesResponse>(text, 200);
}

export type AgentBotHistoryItem = {
  id?: string;
  ticker: string;
  action: string;
  entryPrice: number;
  recommendedAt: string;
  closed?: boolean;
  closedAt?: string;
  exitPrice?: number;
};

export async function fetchAgentBotRun(params: {
  mode: "sp500" | "watchlist";
  tickers: string[];
  riskMode?: "balanced" | "aggressive" | "defensive";
  regime?: "auto" | "risk_on" | "neutral" | "risk_off";
  topN?: number;
  minScore?: number;
  history?: AgentBotHistoryItem[];
  refresh?: boolean;
}): Promise<AgentBotRunResponse> {
  const base = apiBaseUrl();
  const url = new URL(`${base}/api/agent-bot/run`);
  const text = await fetchApiJson(url.toString(), {
    mode: params.mode,
    tickers: params.tickers,
    riskMode: params.riskMode ?? "balanced",
    regime: params.regime ?? "auto",
    topN: params.topN ?? 10,
    minScore: params.minScore ?? 55,
    history: params.history ?? [],
    refresh: params.refresh === true,
  });
  return parseJson<AgentBotRunResponse>(text, 200);
}

export async function fetchInstitutionalScanner(params: {
  universe?: "sp500" | "nyse_smid";
  limit?: number;
  minScore?: number;
  sector?: string;
  maxBeta?: number;
  riskMode?: "balanced" | "aggressive" | "defensive";
  regime?: "auto" | "risk_on" | "neutral" | "risk_off";
  refresh?: boolean;
}): Promise<InstitutionalScannerResponse> {
  const base = apiBaseUrl();
  const url = new URL(`${base}/api/institutional-scanner`);
  if (params.universe) url.searchParams.set("universe", params.universe);
  if (params.limit) url.searchParams.set("limit", String(params.limit));
  if (params.minScore !== undefined) url.searchParams.set("minScore", String(params.minScore));
  if (params.sector) url.searchParams.set("sector", params.sector);
  if (params.maxBeta) url.searchParams.set("maxBeta", String(params.maxBeta));
  if (params.riskMode) url.searchParams.set("riskMode", params.riskMode);
  if (params.regime) url.searchParams.set("regime", params.regime);
  if (params.refresh === true) url.searchParams.set("refresh", "true");
  const text = await fetchApi(url.toString());
  return parseJson<InstitutionalScannerResponse>(text, 200);
}

export async function fetchNyseSmidAgent(params: {
  tickers?: string[];
  limit?: number;
  minScore?: number;
  riskMode?: "balanced" | "aggressive" | "defensive";
  regime?: "auto" | "risk_on" | "neutral" | "risk_off";
  refresh?: boolean;
}): Promise<InstitutionalScannerResponse> {
  const base = apiBaseUrl();
  const url = new URL(`${base}/api/nyse-smid-agent`);
  if (params.tickers && params.tickers.length > 0) {
    url.searchParams.set("tickers", params.tickers.join(","));
  }
  if (params.limit) url.searchParams.set("limit", String(params.limit));
  if (params.minScore !== undefined) url.searchParams.set("minScore", String(params.minScore));
  if (params.riskMode) url.searchParams.set("riskMode", params.riskMode);
  if (params.regime) url.searchParams.set("regime", params.regime);
  if (params.refresh === true) url.searchParams.set("refresh", "true");
  const text = await fetchApi(url.toString());
  return parseJson<InstitutionalScannerResponse>(text, 200);
}
