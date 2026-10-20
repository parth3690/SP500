import { apiBaseUrl } from "@/lib/api";

export type RatioRule = { enabled: boolean; operator: "below" | "above"; threshold: number };
export type AlertRules = {
  fibonacci: { enabled: boolean; lookback: 63 | 126 | 252; levels: number[]; tolerancePct: number; mode: "near" | "cross_above" | "cross_below" };
  macd: { enabled: boolean; direction: "both" | "bullish" | "bearish"; recentSessions: number };
  pe: RatioRule;
  ps: RatioRule;
};
export type AlertKind = keyof AlertRules;
export const KINDS: AlertKind[] = ["fibonacci", "macd", "pe", "ps"];
export const LABELS = { fibonacci: "Fibonacci", macd: "MACD divergence", pe: "P/E (TTM)", ps: "P/S (TTM)" };
export const DEFAULT_RULES: AlertRules = {
  fibonacci: { enabled: true, lookback: 126, levels: [38.2, 50, 61.8], tolerancePct: 1, mode: "near" },
  macd: { enabled: true, direction: "both", recentSessions: 5 },
  pe: { enabled: true, operator: "below", threshold: 25 },
  ps: { enabled: true, operator: "below", threshold: 5 },
};
export type Check = {
  status: "triggered" | "clear" | "unavailable" | "disabled"; reason: string;
  value?: number | null; source?: string | null; retrievedAt?: string | null;
  levels?: { percent: number; price: number; distancePct: number; matched: boolean }[];
  high?: number; low?: number; highDate?: string; lowDate?: string; windowStart?: string; windowEnd?: string;
  line?: number; signal?: number; histogram?: number; trend?: string;
  events?: { direction: string; firstPivot: string; secondPivot: string; confirmedAt: string; ageSessions: number;
    firstPrice: number; secondPrice: number; firstMacd: number; secondMacd: number }[];
};
export type AlertRow = {
  id: string; ticker: string; price: number | null; priceAsOf: string | null; createdAt: string;
  dataVersion: string; featureVersion: string; checks: Record<AlertKind, Check>;
  quality: { status: string; issues: string[] }; series: { date: string; close: number }[];
};
export type AlertResponse = { rows: AlertRow[]; expectedSession: string; scannedAt: string; ruleVersion: string };
export type AlertEvent = { id: string; ticker: string; kind: AlertKind; reason: string; at: string; dataVersion: string; acknowledged: boolean };
export type SavedAlerts = { rules: AlertRules; events: AlertEvent[] };
const KEY = "alpha-alerts-v1:";

export function loadAlerts(listId: string): SavedAlerts {
  try {
    const parsed = JSON.parse(localStorage.getItem(KEY + listId) || "null");
    if (parsed?.rules && KINDS.every(kind => parsed.rules[kind] && typeof parsed.rules[kind].enabled === "boolean") &&
      Array.isArray(parsed.rules.fibonacci.levels) && Array.isArray(parsed.events)) return parsed;
  } catch { /* Invalid browser state must not prevent opening alerts. */ }
  return { rules: structuredClone(DEFAULT_RULES), events: [] };
}
export function saveAlerts(listId: string, settings: SavedAlerts) {
  localStorage.setItem(KEY + listId, JSON.stringify(settings));
}

export async function scanAlerts(tickers: string[], rules: AlertRules, refresh: boolean, signal: AbortSignal): Promise<AlertResponse> {
  const response = await fetch(`${apiBaseUrl()}/api/watchlist-alerts/scan`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify({ tickers, rules, refresh }),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Invalid alert settings or scan request");
  return payload;
}
