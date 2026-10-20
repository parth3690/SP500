import { apiBaseUrl } from "./api";

export type Filing = { accession: string; form: string; filedAt: string; reportDate: string; url: string; submissionUrl: string };
export type Instrument = "NON_OPTION" | "CALL" | "PUT";
export type Position = { id: string; issuer: string; title: string; cusip: string; instrument: Instrument;
  unit: "SH" | "PRN"; amount: number; value: number; weightPct: number | null; entries: number };
export type FundReport = { id: string; cik: string; filing: Filing; legalName: string; positions: Position[];
  topPositions: Position[]; breakdown: { instrument: Instrument; value: number; weightPct: number | null }[];
  reportedValue: number | null; tableValue: number | null; comparableValue: number | null;
  entryCount: number; expectedEntryCount?: number; positionCount: number; reconciled: boolean;
  amendmentType: string; reportType: string; warnings: string[]; source: "sec" | "import";
  dataVersion: string; parserVersion: string; createdAt: string };
export type Fund = { cik: string; name: string; legalName: string; group: "focus" | "broader" | "reference";
  secUrl: string; identitySource: string };
export type FundState = { filings: Filing[]; checkedAt: string | null; lastAttemptAt: string | null;
  error: string | null; summary: Omit<FundReport, "positions" | "warnings"> | null };
export type FundCatalog = { funds: (Fund & FundState)[]; contactConfigured: boolean };
export type FundDetail = FundState & { fund: Fund; report: FundReport | null; selectedAccession: string | null; contactConfigured: boolean };

export async function fundRequest<T>(path: string, signal: AbortSignal, body?: unknown): Promise<T> {
  const response = await fetch(`${apiBaseUrl()}/api/funds${path}`, {
    signal, cache: "no-store", method: body === undefined ? "GET" : "POST",
    ...(body === undefined ? {} : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  });
  const result = await response.json().catch(() => { throw new Error(`Invalid filing response (${response.status})`); });
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : `Filing request failed (${response.status})`);
  return result as T;
}

export const instrumentLabel = (instrument: Instrument) => ({ NON_OPTION: "Non-option", CALL: "Calls", PUT: "Puts" })[instrument];
export const fundMoney = (value: number | null | undefined, compact = true) => value == null ? "Not loaded" : new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", notation: compact ? "compact" : "standard", maximumFractionDigits: compact ? 2 : 0,
}).format(value);
