export type StockWatchlist = { id: string; name: string; tickers: string[] };
export const STOCK_LISTS_KEY = "alpha-stock-lists-v1";
export const MAX_STOCK_LIST_SIZE = 100;

export function normalizeTickerList(raw: string[]): string[] {
  return Array.from(new Set(raw.filter(item => typeof item === "string")
    .map(item => item.trim().toUpperCase().replace(/\s+/g, ""))
    .filter(Boolean))).slice(0, MAX_STOCK_LIST_SIZE);
}

export function defaultStockLists(): StockWatchlist[] {
  return [{ id: "core-growth", name: "Core Growth", tickers: ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA"] }];
}

export function loadStockLists(): StockWatchlist[] {
  if (typeof window === "undefined") return [];
  try {
    const parsed = JSON.parse(window.localStorage.getItem(STOCK_LISTS_KEY) || "[]");
    if (!Array.isArray(parsed)) return defaultStockLists();
    const lists = parsed.filter(list => list && typeof list === "object").map(list => ({
      id: String(list.id || crypto.randomUUID()), name: String(list.name || "Watchlist"),
      tickers: normalizeTickerList(Array.isArray(list.tickers) ? list.tickers : []),
    }));
    return lists.length ? lists : defaultStockLists();
  } catch { return defaultStockLists(); }
}

export function saveStockLists(items: StockWatchlist[]) {
  if (typeof window !== "undefined") window.localStorage.setItem(STOCK_LISTS_KEY, JSON.stringify(items));
}
