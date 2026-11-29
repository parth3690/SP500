export const PRIMARY_VIEWS = [
  { id: "markets", label: "Markets", href: "/" },
  { id: "lists", label: "Custom Lists", href: "/lists" },
  { id: "research", label: "Stock Research", href: "/research" },
  { id: "legacy", label: "Legacy", href: "/legacy" },
  { id: "terminal", label: "Research Terminal", href: "/terminal" },
] as const;

export const MARKET_TOOLS = [
  { id: "agent", label: "Agent Bot" },
  { id: "institutional", label: "Institutional Scanner" },
  { id: "nyse_smid", label: "NYSE SMID Agent" },
  { id: "indicators", label: "Market Indicators" },
  { id: "multibagger", label: "US Multibagger Scanner" },
] as const;

export type HomeView = "sp500" | "today" | "alpha" | "journal" | "models" | "data" | typeof MARKET_TOOLS[number]["id"];

export function homeView(params: { get(name: string): string | null }): HomeView {
  const requested = params.get("view");
  // Preserve links to the former legacy-tool container.
  const view = requested === "legacy" ? params.get("tab") ?? "alpha" : requested;
  const allowed = ["sp500", "today", "alpha", "journal", "models", "data", ...MARKET_TOOLS.map(t => t.id)];
  return allowed.includes(view ?? "") ? view as HomeView : "sp500";
}
